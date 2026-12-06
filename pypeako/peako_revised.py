"""PEAKO revised: hand-marking of peaks and training of the peakTree peak
finding parameters on the extracted MIRA spectra slices.

Adaptation of pyPEAKO (``TrainingData.mark_random_spectra_jupyter`` and
``Peako.train_peako``) to the files written by ``extract_single_spectra.py``
and to the peak finding of peakTree. Each file holds a small (time x range x
doppler) slice of ``Z``/``Zcx`` (linear, noise subtracted, as from
``peakTree.load_znc``) around one center spectrum; only the center spectrum
is marked and scored, the neighbours are used for averaging.

Marking (``SpectraMarker``)
    The marked peaks are stored directly in the spectra file:

    - ``peaks(time, range, peak)``   Doppler velocity of the marked peaks [m s-1]
    - ``peaks_Z(time, range, peak)`` clicked reflectivity [dBZ]

    Both are NaN everywhere except at the center spectrum (same layout as the
    ``marked_peaks_*.nc`` training files of pyPEAKO). The global attributes
    ``peaks_marked`` (1 once saved), ``peaks_n`` and ``peaks_marked_at``
    record the marking status. Center panel: left click adds a peak, right
    click removes the closest one; keys (mouse over the figure): n = save &
    next, u = undo, s = skip.

Training (``PeakoTraining``)
    Loop over all parameter combinations (``optimization_method='loop'`` of
    pyPEAKO):

    1. average the slices with ``.rolling`` over time (``t_avg``) and range
       (``h_avg``), take the center spectrum, smooth it along doppler with
       ``peakTree.smooth_doppler`` (``smooth``: kernel, window, polyorder;
       in the log domain with fill=1.0) and apply the noise mask
       ``Z < noise_factor * noise`` (as in run_multiple_jobs.py)
    2. detect peaks with ``peakTree.ds_to_tree`` (``width_thres=width``,
       ``prom_thres=prom``); the maximum within each leaf is the detected peak
    3. score with the original PEAKO overlap-area similarity against the
       marked peaks

    peakTree returns the nodes of a tree with *bounds* (bin indices of the
    separating minima / noise edges), while the PEAKO similarity works on
    peak *maxima* and derives the peak extent itself (``find_edges``). To
    stay comparable with the original, the marked and the detected maxima
    are both converted to edges by the same ``find_edges``. The similarity
    is computed on the averaged, noise masked spectrum used for detection
    (``score_on='averaged'``) or, as in the original PEAKO, on the raw center
    spectrum (``score_on='raw'``). As the maximum similarity (marked vs.
    marked) then depends on the averaging, parameter combinations are ranked
    by the similarity relative to it. No Savitzky-Golay smoothing (``span``,
    ``polyorder``), as it is not part of the peakTree processing.

The similarity measure (``find_edges``, ``area_above_floor``,
``overlapping_area``) is taken unchanged from ``pypeako.peako``.

Requires ``peakTree`` to be importable (installed, or its repository on
``sys.path``).

Usage in a notebook::

    %matplotlib ipympl
    from pypeako.peako_revised import SpectraMarker, PeakoTraining
    marker = SpectraMarker(files)
    marker.widget()

    P = PeakoTraining(files, training_params={...})
    P.train()
"""

import itertools
import json
import logging
import random
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import netCDF4
import numpy as np
import xarray as xr

from pypeako import utils
from pypeako.peako import area_above_floor, find_edges, overlapping_area

# peakTree.print_tree sets matplotlib.use('Agg') on import, which would
# break the ipympl widget and inline plots in notebooks -> restore it
_backend = matplotlib.get_backend()
try:
    import peakTree
except ImportError as e:
    raise ImportError(
        'pypeako.peako_revised requires peakTree, install it or add the '
        "peakTree repository to sys.path (e.g. sys.path.append('../peakTree'))") from e
finally:
    matplotlib.use(_backend)


# --- helpers and file access ----------------------------------------------

def lin2z(array):
    """linear to dB, non-positive values -> NaN"""
    array = np.asarray(array, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(array > 0, 10 * np.log10(array), np.nan)


def center_indices(attrs):
    """(time, range) index of the center spectrum within the slice, from the
    global attributes written by extract_single_spectra.py"""
    return (int(attrs['center_time_index']) - int(attrs['time_index_start']),
            int(attrs['center_range_index']) - int(attrs['range_index_start']))


def read_marked_peaks(filename):
    """return (velocities, dBZ) of the marked peaks of the center spectrum,
    or None if the file has not been marked yet"""
    with xr.open_dataset(filename) as ds:
        if 'peaks' not in ds or not int(ds.attrs.get('peaks_marked', 0)):
            return None
        it, ir = center_indices(ds.attrs)
        vel, z = ds['peaks'].values[it, ir], ds['peaks_Z'].values[it, ir]
    keep = np.isfinite(vel)
    return vel[keep], z[keep]


def write_marked_peaks(filename, vels, zs, max_peaks=5):
    """store the marked peaks of the center spectrum in the netcdf file"""
    order = np.argsort(vels)
    vels = np.asarray(vels, dtype='f4')[order]
    zs = np.asarray(zs, dtype='f4')[order]

    with netCDF4.Dataset(filename, 'a') as nc:
        it, ir = center_indices(nc.__dict__)
        if 'peak' not in nc.dimensions:
            nc.createDimension('peak', max_peaks)
        n_peak = len(nc.dimensions['peak'])
        if len(vels) > n_peak:
            raise ValueError(f'{len(vels)} peaks marked, file allows {n_peak}')

        for name, values, units, long_name in [
                ('peaks', vels, 'm s-1', 'Doppler velocity of hand-marked peaks'),
                ('peaks_Z', zs, 'dBZ', 'reflectivity at the hand-marked peak position')]:
            if name not in nc.variables:
                v = nc.createVariable(name, 'f4', ('time', 'range', 'peak'),
                                      fill_value=np.float32(np.nan))
                v.units = units
                v.long_name = long_name
                v.comment = ('only the center spectrum is marked, NaN elsewhere; '
                             'peaks sorted by velocity')
            nc[name][it, ir, :] = np.pad(values, (0, n_peak - len(values)),
                                         constant_values=np.nan)

        nc.peaks_marked = np.int8(1)
        nc.peaks_n = np.int16(len(vels))
        nc.peaks_marked_at = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


# --- marking ----------------------------------------------------------------

class SpectraMarker:
    """step through extracted spectra files and mark peaks in the center
    spectrum by clicking

    Parameters
    ----------
    files : list of Path
    max_peaks : int
        maximum number of peaks per spectrum
    remark : bool
        also show files that are already marked (existing marks are shown
        and can be edited)
    neighbours : int
        number of neighbouring spectra shown in each direction
        (1 -> 3x3 panels, 2 -> 5x5 panels; the slices are 5x5)
    smooth_bins : int or None
        additionally show a running mean over this many doppler bins in the
        center panel (processing uses 5)
    show_cx : bool
        show the cross-polarized spectrum Zcx as well
    shuffle : bool
        random order of the files
    """

    def __init__(self, files, max_peaks=5, remark=False, neighbours=1,
                 smooth_bins=5, show_cx=True, shuffle=True, seed=None,
                 figsize=(9, 8)):
        files = sorted(Path(f) for f in files)
        if not remark:
            files = [f for f in files if read_marked_peaks(f) is None]
        if shuffle:
            random.Random(seed).shuffle(files)
        self.files = files
        self.max_peaks = max_peaks
        self.neighbours = neighbours
        self.smooth_bins = smooth_bins
        self.show_cx = show_cx
        self.figsize = figsize

        self.index = 0
        self.marks = []   # [(vel, dBZ), ...] of the current file
        self._mark_artists = []
        self.n_saved = 0

    # ------------------------------------------------------------------
    def widget(self):
        """build the figure + buttons, to be displayed in the notebook"""
        from ipywidgets import Button, HBox, VBox, HTML, Layout

        n = 2 * self.neighbours + 1
        with plt.ioff():
            self.fig, self.ax = plt.subplots(
                n, n, figsize=self.figsize, sharex=True, sharey=True, squeeze=False)
        self.fig.canvas.toolbar_visible = False
        self.fig.canvas.header_visible = False
        self.fig.canvas.footer_visible = False

        self.status = HTML()
        buttons = []
        for desc, icon, cb, tip in [
                ('Back', 'backward', self._on_back, 'previous file'),
                ('Undo', 'undo', self._on_undo, 'remove last mark (u)'),
                ('Clear', 'eraser', self._on_clear, 'remove all marks'),
                ('Skip', 'step-forward', self._on_skip, 'next file without saving (s)'),
                ('Save & next', 'check', self._on_save, 'save marks to file, next file (n)')]:
            b = Button(description=desc, icon=icon, tooltip=tip,
                       layout=Layout(width='auto'))
            b.on_click(cb)
            buttons.append(b)
        buttons[-1].button_style = 'success'

        self.fig.canvas.mpl_connect('button_press_event', self._on_click)
        self.fig.canvas.mpl_connect('key_press_event', self._on_key)

        self._show_file()
        return VBox([self.status, self.fig.canvas, HBox(buttons)])

    # ------------------------------------------------------------------
    @property
    def center_ax(self):
        return self.ax[self.neighbours, self.neighbours]

    def _set_status(self, msg=''):
        if self.index >= len(self.files):
            head = f'<b>done</b> - {self.n_saved} spectra saved in this session'
        else:
            f = self.files[self.index]
            head = (f'<b>File {self.index + 1} of {len(self.files)}</b>: {f.name} '
                    f'&nbsp; | &nbsp; {len(self.marks)}/{self.max_peaks} peaks marked')
        self.status.value = head + (f'<br><span style="color:#c05000">{msg}</span>' if msg else '')

    def _show_file(self, msg=''):
        for a in self.ax.flat:
            a.clear()
        if self.index >= len(self.files):
            self.fig.suptitle('All files done')
            self.fig.canvas.draw_idle()
            self._set_status(msg)
            return

        f = self.files[self.index]
        ds = xr.load_dataset(f)
        it_c, ir_c = center_indices(ds.attrs)
        vel = ds['doppler'].values
        nb = self.neighbours

        existing = read_marked_peaks(f)
        self.marks = list(zip(*existing)) if existing is not None else []

        # x limits from the bins with signal in all shown spectra
        sub = ds['Z'].isel(time=slice(max(it_c - nb, 0), it_c + nb + 1),
                           range=slice(max(ir_c - nb, 0), ir_c + nb + 1)).values
        has_signal = np.any(sub > 0, axis=(0, 1))
        if has_signal.any():
            xlim = vel[has_signal][[0, -1]] + np.array([-1, 1])
        else:
            xlim = vel[[0, -1]]

        n = 2 * nb + 1
        for row in range(n):
            for col in range(n):
                a = self.ax[row, col]
                ir = ir_c + nb - row     # highest range at the top
                it = it_c - nb + col     # time increases to the right
                is_center = (row == nb and col == nb)
                if not (0 <= ir < ds.sizes['range'] and 0 <= it < ds.sizes['time']):
                    a.set_title('outside slice', fontsize=8)
                    continue
                cell = ds.isel(time=it, range=ir)
                # steps centered on the doppler bins; Z/Zcx are noise subtracted
                # (noise bins are 0 -> NaN in dB), so no noise level is drawn
                a.step(vel, lin2z(cell['Z']), where='mid', color='r' if is_center else 'C0',
                       lw=1.2 if is_center else 0.9, label='Z')
                if self.show_cx:
                    a.step(vel, lin2z(cell['Zcx']), where='mid', color='0.6', lw=0.7, label='Zcx')
                t =cell['time'].values.astype('datetime64[ms]').astype('O')
                a.set_title(f'{cell["range"].values:.0f} m, {t:%H:%M:%S.%f}'[:-3],
                            fontsize=8, color='r' if is_center else 'b',
                            fontweight='semibold' if is_center else 'normal')
                a.grid(True, lw=0.4)
                if is_center and (self.smooth_bins or 0) > 1:
                    smoothed = cell['Z'].rolling(
                        doppler=self.smooth_bins, center=True, min_periods=1).mean()
                    a.step(vel, lin2z(smoothed), where='mid', color='midnightblue', lw=1,
                           label=f'smoothed ({self.smooth_bins} bins)')
        self.center_ax.set_xlim(xlim)
        # legend (handles of the center panel) in the lower left panel
        handles, labels = self.center_ax.get_legend_handles_labels()
        self.ax[-1, 0].legend(handles, labels, fontsize=7, loc='lower left')
        for a in self.ax[-1, :]:
            a.set_xlabel('Doppler velocity [m s$^{-1}$]', fontsize=8)
        for a in self.ax[:, 0]:
            a.set_ylabel('Z [dBZ]', fontsize=8)
        self.fig.suptitle('Mark peaks in the center (red) spectrum', fontsize=11,
                          fontweight='semibold')
        self.fig.tight_layout()
        # freeze the limits, so that adding marks does not rescale the axes
        for a in self.ax.flat:
            a.autoscale(False)

        self._mark_artists = []
        self._draw_marks()
        if existing is not None and not msg:
            msg = 'already marked - existing marks loaded'
        self._set_status(msg)

    def _draw_marks(self):
        for art in self._mark_artists:
            art.remove()
        self._mark_artists = []
        for v, z in self.marks:
            self._mark_artists += [
                self.center_ax.axvline(v, color='k', lw=0.8, alpha=0.6),
                self.center_ax.scatter([v], [z], color='k', marker='x', s=50, zorder=3)]
        self.fig.canvas.draw_idle()

    # --- callbacks ----------------------------------------------------
    def _on_click(self, event):
        if self.index >= len(self.files) or event.inaxes is not self.center_ax:
            return
        if event.button == 1:
            if len(self.marks) >= self.max_peaks:
                self._set_status(f'maximum of {self.max_peaks} peaks reached')
                return
            self.marks.append((float(event.xdata), float(event.ydata)))
        elif event.button == 3 and self.marks:
            i = int(np.argmin([abs(v - event.xdata) for v, _ in self.marks]))
            self.marks.pop(i)
        else:
            return
        self._draw_marks()
        self._set_status()

    def _on_key(self, event):
        actions = {'n': self._on_save, 'u': self._on_undo, 's': self._on_skip}
        if event.key in actions:
            actions[event.key](None)

    def _on_undo(self, _):
        if self.marks:
            self.marks.pop()
            self._draw_marks()
        self._set_status()

    def _on_clear(self, _):
        self.marks = []
        self._draw_marks()
        self._set_status()

    def _on_skip(self, _):
        if self.index < len(self.files):
            self.index += 1
            self._show_file('previous file skipped (not saved)')

    def _on_back(self, _):
        if self.index > 0:
            self.index -= 1
            self._show_file()

    def _on_save(self, _):
        if self.index >= len(self.files):
            return
        f = self.files[self.index]
        vels, zs = np.reshape(self.marks, (-1, 2)).T
        try:
            write_marked_peaks(f, vels, zs, self.max_peaks)
        except Exception as e:  # keep the widget alive
            self._set_status(f'error saving {f.name}: {e}')
            return
        self.n_saved += 1
        self.index += 1
        self._show_file(f'saved {len(vels)} peaks to {f.name}')


def summary(files):
    """overview of the marking status as a list of dicts"""
    out = []
    for f in sorted(Path(p) for p in files):
        res = read_marked_peaks(f)
        out.append({'file': f.name,
                    'marked': res is not None,
                    'n_peaks': None if res is None else len(res[0]),
                    'peak_velocities': None if res is None else [round(float(v), 2) for v in res[0]]})
    return out


# --- PEAKO similarity (functions from pypeako.peako) ------------------------
# find_edges modifies the spectrum in place (NaN -> -999), always pass a copy;
# area_above_floor sums [left:right], i.e. excludes the right edge bin

def spectrum_similarity(spectrum, user_peaks, alg_peaks, velbins, fill_value=np.nan):
    """PEAKO similarity of one spectrum (loop body of
    ``pypeako.Peako.area_peaks_similarity``)

    Parameters
    ----------
    spectrum : array
        raw spectrum, linear units, NaN below noise
    user_peaks, alg_peaks : array of int
        bin indices of the marked / detected peak maxima
    velbins : array
        Doppler velocity of the bins

    Returns
    -------
    float
        sum of the overlapping areas of matched peaks minus the
        non-overlapping parts and the areas of unmatched peaks [dB m s-1]
    """
    user_peaks = np.unique(np.asarray(user_peaks, dtype=int))
    alg_peaks = np.asarray(alg_peaks, dtype=int)
    # as in the original, index 0 is dropped (there it served to remove the
    # NaN -> int fill values)
    alg_peaks = np.unique(alg_peaks[alg_peaks > 0])

    spectrum_db = utils.lin2z(spectrum)
    spectrum_db[np.isnan(spectrum_db)] = 0.0
    noise_floor = np.nanmin(spectrum_db)

    le_user, re_user = find_edges(np.array(spectrum, dtype=float), fill_value, user_peaks)
    le_alg, re_alg = find_edges(np.array(spectrum, dtype=float), fill_value, alg_peaks)

    similarity = 0
    overlap_area = np.inf
    while (len(alg_peaks) > 0) & (len(user_peaks) > 0) & (overlap_area > 0):
        user_ind, alg_ind, overlap_area = overlapping_area(
            [le_user, re_user], [le_alg, re_alg], spectrum_db, noise_floor, velbins)
        similarity = similarity + overlap_area
        if user_ind is not None:
            user_peaks = np.delete(user_peaks, user_ind)
            le_user = np.delete(le_user, user_ind)
            re_user = np.delete(re_user, user_ind)
        if alg_ind is not None:
            alg_peaks = np.delete(alg_peaks, alg_ind)
            le_alg = np.delete(le_alg, alg_ind)
            re_alg = np.delete(re_alg, alg_ind)

    for i in range(len(le_alg)):
        similarity = similarity - area_above_floor(le_alg[i], re_alg[i], spectrum_db, noise_floor, velbins)
    for i in range(len(le_user)):
        similarity = similarity - area_above_floor(le_user[i], re_user[i], spectrum_db, noise_floor, velbins)
    return similarity


# --- peakTree leaves (bounds) to peak maxima ------------------------------

def peaktree_masked_spectrum(spectrum, mask):
    """the spectrum as seen by ``peakTree.generate_tree.spectrum_to_tree``:
    masked bins filled with half the minimum of the unmasked bins, in dB"""
    filled = np.array(spectrum, dtype=float)
    filled[mask] = filled[~mask].min() / 2
    return utils.lin2z(filled)


def leaf_maxima(spectrum, mask, bounds_left, bounds_right, is_leaf):
    """bin index of the maximum within each peakTree leaf

    The leaf bounds are the find_peaks bases (separating minimum or the
    first masked bin next to a noise separated peak); the find_peaks peak
    is the maximum within these bounds. For plateaus the middle bin is
    returned, as scipy.signal.find_peaks does.
    """
    if mask.all():
        return np.array([], dtype=int)
    x = peaktree_masked_spectrum(spectrum, mask)
    locs = []
    for bl, br, leaf in zip(bounds_left, bounds_right, is_leaf):
        if not leaf or bl < 0:
            continue
        seg = x[bl:br + 1]
        top = np.flatnonzero(seg == seg.max())
        run_end = top[0]
        while run_end + 1 < len(seg) and seg[run_end + 1] == seg[top[0]]:
            run_end += 1
        locs.append(bl + (top[0] + run_end) // 2)
    return np.array(sorted(locs), dtype=int)


# --- training --------------------------------------------------------------

DEFAULT_TRAINING_PARAMS = {
    't_avg': [0, 1], 'h_avg': [0, 1], 'smooth': {'none': None},
    'width': np.arange(0., 1, 0.5), 'prom': np.arange(0, 2.5, 1)}

# fixed settings of peakTree.smooth_doppler, can be overridden per smoothing
SMOOTH_DEFAULTS = {'domain': 'log', 'fill': 1.0}


def _as_sample(ds):
    """``open_mfdataset`` preprocess: one extracted slice -> one ``sample``

    time and range become plain dimensions (the slices of different files
    have different coordinates), the position of the center spectrum is kept
    as ``it``/``ir`` and ``center_time``/``center_range``
    """
    it, ir = center_indices(ds.attrs)
    return (ds[['Z', 'noise', 'peaks']].astype(float)
            .assign(it=it, ir=ir,
                    center_time=ds['time'].values[it],
                    center_range=ds['range'].values[ir])
            .drop_vars(['time', 'range'])
            .expand_dims(sample=[Path(ds.encoding['source']).name]))


def open_marked(files, include_empty=False):
    """all marked slices in one dataset (sample, time, range, doppler)

    Requires slices of equal size and identical doppler axes.
    """
    files = [f for f in sorted(Path(p) for p in files)
             if (m := read_marked_peaks(f)) is not None and (len(m[0]) or include_empty)]
    if not files:
        raise ValueError('no marked spectra found')
    with xr.open_mfdataset(files, preprocess=_as_sample, combine='nested',
                           concat_dim='sample', join='exact') as ds:
        return ds.load()


class PeakoTraining:
    """train the peakTree peak finding parameters on the hand-marked center
    spectra

    Parameters
    ----------
    files : list of Path
        extracted spectra files; only the ones with marked peaks are used
    training_params : dict
        lists of values for
        't_avg', 'h_avg': number of neighbours averaged on each side in
        time / range, i.e. rolling windows of 2*n+1 (max. 2 for the 5x5
        slices),
        'width' (``width_thres``: min. peak width at half prominence
        [m s-1]) and 'prom' (``prom_thres``: min. prominence [dB]);
        'smooth' is a dict ``{label: kwargs}`` of doppler smoothings, the
        kwargs (e.g. ``{'kernel': 'savgol', 'window': 7, 'polyorder': 2}``)
        are passed to ``peakTree.smooth_doppler`` on top of
        ``SMOOTH_DEFAULTS``, ``None`` means no smoothing (optional, default
        ``{'none': None}``)
    noise_factor : float
        bins with ``Z < noise_factor * noise`` are treated as noise
        (``noise_mask`` as in run_multiple_jobs.py), applied after averaging
    include_empty : bool
        also use spectra marked with zero peaks (PEAKO ignores them)
    score_on : {'averaged', 'raw'}
        spectrum the similarity is computed on: the averaged, noise masked
        spectrum used for detection (default) or the raw center spectrum
        (original PEAKO)

    Attributes
    ----------
    ds : xr.Dataset
        the marked slices (sample, time, range, doppler)
    user_idx : list of arrays
        doppler bin indices of the marked peaks of each sample
    smoothing : dict
        label -> ``smooth_doppler`` kwargs of the 'smooth' parameter
    similarities, max_similarity, marked_in_noise : xr.DataArray
        results of ``compute_similarities``
    """

    PARAM_NAMES = ['t_avg', 'h_avg', 'smooth', 'width', 'prom']
    PRE_NAMES = ['t_avg', 'h_avg', 'smooth']   # preprocessing parameters

    def __init__(self, files, training_params=None, noise_factor=0.3,
                 include_empty=False, score_on='averaged', verbosity=0):
        tp = {'smooth': {'none': None}, **(training_params or DEFAULT_TRAINING_PARAMS)}
        if set(tp) != set(self.PARAM_NAMES):
            raise ValueError(f'training_params needs the keys {self.PARAM_NAMES}')
        if not isinstance(tp['smooth'], dict):
            raise ValueError("training_params['smooth'] must be a dict {label: kwargs or None}")
        if score_on not in ('averaged', 'raw'):
            raise ValueError("score_on must be 'averaged' or 'raw'")
        self.smoothing = dict(tp['smooth'])
        tp['smooth'] = list(self.smoothing)   # the labels are the coordinate
        self.training_params = {k: list(np.atleast_1d(tp[k])) for k in self.PARAM_NAMES}
        self.noise_factor = noise_factor
        self.score_on = score_on
        self.verbosity = verbosity

        self.ds = open_marked(files, include_empty)
        self.vel = self.ds['doppler'].values.astype(float)
        marked = self.ds['peaks'].isel(time=self.ds['it'], range=self.ds['ir']).values
        index = self.ds.indexes['doppler']
        self.user_idx = [np.unique(index.get_indexer(v[np.isfinite(v)], method='nearest'))
                         for v in marked]
        self.raw = self.preprocess(0, 0)

        self.similarities = None
        self.max_similarity = None
        self.marked_in_noise = None
        self.result = None

    @property
    def n_samples(self):
        return self.ds.sizes['sample']

    # --- preprocessing -------------------------------------------------
    def preprocess(self, t_avg, h_avg, smooth=None):
        """averaged and smoothed center spectra and their noise mask

        Rolling mean over (2*t_avg+1) time x (2*h_avg+1) range neighbours
        (``Z`` linear and noise subtracted, ``noise`` averaged the same way),
        ``peakTree.smooth_doppler`` with the smoothing ``smooth`` (a label of
        ``self.smoothing``; None: no smoothing), then ``noise_mask = Z <
        noise_factor * noise``.

        Returns
        -------
        xr.Dataset
            ``Z``, ``noise`` and ``noise_mask`` of the center spectra
            (sample, doppler), the input for ``peakTree.ds_to_tree``
        """
        t_avg, h_avg = int(t_avg), int(h_avg)
        pre = (self.ds[['Z', 'noise']]
               .rolling(time=2 * t_avg + 1, range=2 * h_avg + 1, center=True).mean()
               .isel(time=self.ds['it'], range=self.ds['ir']))
        if pre['noise'].isnull().any():
            raise ValueError(f't_avg={t_avg}/h_avg={h_avg} exceeds the slices')
        if smooth is not None and self.smoothing[smooth] is not None:
            pre['Z'] = peakTree.smooth_doppler(
                pre['Z'], pre['noise'], **{**SMOOTH_DEFAULTS, **self.smoothing[smooth]})
        pre['noise_mask'] = pre['Z'] < pre['noise'] * self.noise_factor
        return pre

    @staticmethod
    def above_noise(pre):
        """``Z`` of preprocessed spectra with NaN in noise-masked bins"""
        return pre['Z'].where(~pre['noise_mask'])

    def scoring_spectrum(self, pre):
        """spectra used for the similarity (linear, NaN = noise): the
        averaged ``pre`` or the raw center spectra"""
        return self.above_noise(self.raw if self.score_on == 'raw' else pre)

    # --- detection -----------------------------------------------------
    def detect(self, pre, width, prom):
        """peakTree peak detection for the preprocessed spectra

        Returns
        -------
        peaks : list of arrays
            bin indices of the maxima of the peakTree leaves
        trees : list of (bounds_left, bounds_right, is_leaf)
        """
        # ds_to_tree logs a warning per call for the equally-high-peaks fix
        level = peakTree.log.level
        peakTree.log.setLevel(max(level, logging.ERROR))
        try:
            rect = peakTree.ds_to_tree(
                pre, {'width_thres': float(width), 'prom_thres': float(prom)}, {'Z': ['M0']})
        finally:
            peakTree.log.setLevel(level)
        trees = list(zip(rect['bounds_left'].values, rect['bounds_right'].values,
                         rect['is_leaf'].values))
        peaks = [leaf_maxima(z, m, *tree) for z, m, tree in
                 zip(pre['Z'].values, pre['noise_mask'].values, trees)]
        return peaks, trees

    # --- training ------------------------------------------------------
    def compute_similarities(self):
        """similarity for each parameter combination and marked spectrum
        (``self.similarities``: parameters x sample), the maximum similarity
        (marked vs. marked on the same scoring spectrum,
        ``self.max_similarity``: t_avg x h_avg x smooth x sample) and the
        number of marked peaks in noise-masked bins (``self.marked_in_noise``)"""
        tp = self.training_params
        pre_params = {k: tp[k] for k in self.PRE_NAMES}
        sample = {'sample': self.ds['sample'].values}

        def empty(coords, name, fill=np.nan):
            return xr.DataArray(fill, coords=coords, dims=list(coords), name=name)

        sim = empty({**tp, **sample}, 'similarities')
        max_sim = empty({**pre_params, **sample}, 'max_similarity')
        in_noise = empty(pre_params, 'marked_in_noise', fill=0)

        for values in itertools.product(*pre_params.values()):
            loc = dict(zip(pre_params, values))
            pre = self.preprocess(*values)
            score = self.scoring_spectrum(pre).values
            max_sim.loc[loc] = [spectrum_similarity(sc, u, u, self.vel)
                                for sc, u in zip(score, self.user_idx)]
            in_noise.loc[loc] = sum(np.isnan(sc[u]).sum() for sc, u in zip(score, self.user_idx))
            for w, pr in itertools.product(tp['width'], tp['prom']):
                peaks, _ = self.detect(pre, w, pr)
                params = {**loc, 'width': w, 'prom': pr}
                sim.loc[params] = [spectrum_similarity(sc, u, alg, self.vel)
                                   for sc, u, alg in zip(score, self.user_idx, peaks)]
                if self.verbosity > 0:
                    print(f'{100 * sim.loc[params].sum().item() / max_sim.loc[loc].sum().item():5.1f}% '
                          f'of max. similarity, {params}')

        self.similarities, self.max_similarity, self.marked_in_noise = sim, max_sim, in_noise
        if in_noise.any():
            print(f'warning: {int(in_noise.min())}-{int(in_noise.max())} marked peaks '
                  f'(depending on the preprocessing) are in noise-masked bins of the scoring '
                  f'spectrum (noise_factor={self.noise_factor}) and cannot be matched, '
                  f'see marked_in_noise')
        return sim

    def _max(self, params, index=None):
        """maximum similarity per sample for the preprocessing in ``params``"""
        m = self.max_similarity.sel({k: params[k] for k in self.PRE_NAMES}).values
        return m if index is None else m[index]

    def totals(self, index=None):
        """summed similarity, maximum similarity and percentage for every
        parameter combination (xr.Dataset), using the spectra in ``index``;
        computes the similarities on first use"""
        if self.similarities is None:
            self.compute_similarities()
        index = np.arange(self.n_samples) if index is None else index
        total = self.similarities.isel(sample=index).sum('sample')
        max_total = self.max_similarity.isel(sample=index).sum('sample')
        return xr.Dataset({'similarity': total,
                           'max_similarity': max_total.broadcast_like(total),
                           'similarity_percent': 100 * total / max_total})

    def _best(self, index=None, n=3):
        """n best parameter combinations using the spectra in ``index``,
        ranked by the percentage of the maximum similarity (with
        score_on='raw' identical to ranking by the similarity itself)"""
        return (self.totals(index).to_dataframe(dim_order=self.PARAM_NAMES)
                .nlargest(n, 'similarity_percent').reset_index().to_dict('records'))

    @property
    def best(self):
        """best parameter combination using all spectra"""
        return self._best(n=1)[0]

    def train(self, k=0, seed=42):
        """loop over all parameter combinations (``optimization_method='loop'``)

        Parameters
        ----------
        k : int
            0: use all marked spectra; >1: k-fold cross-validation, the best
            parameters of each fold are evaluated on the left-out spectra

        Returns
        -------
        dict or list
            ``{'training result': [3 best parameter combinations]}`` for
            k=0, a list with one entry per fold (incl. 'validation_result')
            otherwise
        """
        all_idx = np.arange(self.n_samples)
        if k == 0:
            self.result = {'training result': self._best()}
            return self.result

        folds = np.array_split(np.random.default_rng(seed).permutation(all_idx), k)
        results = []
        for f, val_idx in enumerate(folds):
            best = self._best(np.setdiff1d(all_idx, val_idx), n=1)[0]
            params = {key: best[key] for key in self.PARAM_NAMES}
            val_sim = float(self.similarities.sel(params).isel(sample=val_idx).sum())
            val_max = float(self._max(params, val_idx).sum())
            best['validation_result'] = {
                'similarity': val_sim,
                'maximum similarity': val_max,
                'percent': 100 * val_sim / val_max}
            results.append(best)
            if self.verbosity > 0:
                print(f'validation similarity k={f}: {best["validation_result"]["percent"]:.1f}%')
        self.result = results
        return results

    def training_stats(self):
        """print the best parameters (as ``Peako.training_stats``)"""
        best = self.best
        print(f'{self.n_samples} marked spectra, '
              f'{sum(len(u) for u in self.user_idx)} marked peaks, '
              f'scored on the {self.score_on} spectrum')
        print(f'similarity is {best["similarity_percent"]:.2f}% of maximum possible similarity')
        print(', '.join(f'{key}: {best[key]}' for key in self.PARAM_NAMES),
              f'({self.smoothing[best["smooth"]]})')
        return best

    def per_spectrum(self, params=None):
        """similarity of each spectrum for one parameter set (default: best)"""
        params = params or self.best
        if self.similarities is None:
            self.compute_similarities()
        sel = self.similarities.sel({key: params[key] for key in self.PARAM_NAMES})
        return [{'file': name, 'similarity': float(v), 'max_similarity': float(m),
                 'n_marked': len(u)}
                for name, v, m, u in zip(self.ds['sample'].values, sel.values,
                                         self._max(params), self.user_idx)]

    def save_similarities(self, filename):
        ds = xr.merge([self.similarities, self.max_similarity, self.marked_in_noise])
        ds.attrs.update(score_on=self.score_on, noise_factor=self.noise_factor,
                        smoothing=json.dumps({k: v and {**SMOOTH_DEFAULTS, **v}
                                              for k, v in self.smoothing.items()}))
        ds.to_netcdf(filename)

    # --- plotting ------------------------------------------------------
    def plot_spectrum(self, i, params=None, ax=None):
        """raw and preprocessed center spectrum with marked (black) and
        detected (red) peaks and their PEAKO edges on the scoring spectrum,
        peakTree leaf bounds in orange"""
        params = params or self.best
        pre = self.preprocess(*(params[k] for k in self.PRE_NAMES)).isel(sample=[i])
        peaks, trees = self.detect(pre, params['width'], params['prom'])
        alg, user = peaks[0], self.user_idx[i]
        pre, raw = pre.isel(sample=0), self.raw.isel(sample=i)
        score = self.above_noise(raw if self.score_on == 'raw' else pre).values
        sim = spectrum_similarity(score, user, alg, self.vel)
        max_sim = spectrum_similarity(score, user, user, self.vel)

        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4))
        v = self.vel
        ax.plot(v, lin2z(raw['Z']), color='0.7', lw=0.8, label='Z raw')
        ax.plot(v, lin2z(self.above_noise(raw)), color='0.3', lw=1, label='Z raw > noise')
        ax.plot(v, lin2z(self.above_noise(pre)), color='C0', lw=1.2,
                label=f'averaged, smoothed ({params["smooth"]}) > noise')

        for idx, color, yfrac, lab in [(user, 'k', 0.06, 'marked'),
                                       (alg, 'r', 0.02, 'detected')]:
            # both are sorted and unique
            le, re = find_edges(score.copy(), np.nan, idx)
            for n, (p, l, r) in enumerate(zip(idx, le, re)):
                ax.axvline(v[p], color=color, ls='--', lw=0.9,
                           label=f'{lab} peak / edges' if n == 0 else None)
                if l <= r:
                    ax.axvspan(v[l], v[r], ymin=yfrac, ymax=yfrac + 0.03, color=color, alpha=0.6)
        bl, br, leaf = trees[0]
        for n, (l, r) in enumerate((l, r) for l, r, lf in zip(bl, br, leaf) if lf and l >= 0):
            ax.axvspan(v[l], v[r], ymin=0.10, ymax=0.13, color='C1', alpha=0.6,
                       label='peakTree leaf bounds' if n == 0 else None)

        sig = ~(raw['noise_mask'].values & pre['noise_mask'].values)
        if sig.any():
            ax.set_xlim(v[sig][0] - 1, v[sig][-1] + 1)
        ax.set_title(f'{raw["sample"].values}  similarity {sim:.2f} / {max_sim:.2f}', fontsize=9)
        ax.set_xlabel('Doppler velocity [m s$^{-1}$]')
        ax.set_ylabel('Z [dBZ]')
        ax.grid(True, lw=0.4)
        return ax

    def plot_all(self, params=None, ncols=4):
        """``plot_spectrum`` for all marked spectra"""
        nrows = int(np.ceil(self.n_samples / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
        for i, ax in enumerate(axes.flat):
            if i < self.n_samples:
                self.plot_spectrum(i, params, ax=ax)
                ax.set_xlabel('')
                ax.title.set_fontsize(7)
            else:
                ax.axis('off')
        axes.flat[0].legend(fontsize=6)
        fig.tight_layout()
        return fig, axes
