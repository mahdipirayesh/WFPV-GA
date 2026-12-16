"""1 Hz ECG reference and protocol labels for one GalaxyPPG subject.

Steps 1-3 and 5 of the original per-subject processing, unchanged (the PPG algorithms of
step 4 are run separately by scripts/run_benchmarks.py):
  1. residual Polar -> watch clock offset from chest/wrist motion envelopes (alignment.py);
  2. a 1 Hz grid on the watch clock, 4 s inside the overlap of watch and ECG data;
  3. ECG heart rate: NeuroKit2 R-peaks on the whole recording, RR cleaning, 8 s centred windows
     (ecg_reference.py); seconds where it disagrees with the Polar device HR by > 15 BPM are
     marked invalid;
  5. session / category labels from Event.csv and the protocol period.
"""
import numpy as np
import pandas as pd

from . import alignment, activity, ecg_reference as ecgref, DEV
from .data_io import load_subject

REF_DISAGREE_BPM = 15   # NeuroKit ECG HR vs Polar device HR: mark reference unreliable


def to_grid(t_est, y_est, grid, max_gap=1.5):
    """Linear interpolation that never bridges gaps or NaNs.

    A grid point gets a value only if both bracketing estimates exist, are
    non-NaN and are at most `max_gap` seconds apart.
    """
    t_est = np.asarray(t_est, float)
    y_est = np.asarray(y_est, float)
    out = np.full(len(grid), np.nan)
    if len(t_est) < 2:
        return out
    o = np.argsort(t_est)
    t_est, y_est = t_est[o], y_est[o]
    j = np.searchsorted(t_est, grid, 'right')
    ok = (j > 0) & (j < len(t_est))
    jl, jr = j[ok] - 1, j[ok]
    tl, tr, yl, yr = t_est[jl], t_est[jr], y_est[jl], y_est[jr]
    good = (tr - tl <= max_gap) & ~np.isnan(yl) & ~np.isnan(yr)
    w = np.where(tr > tl, (grid[ok] - tl) / np.where(tr > tl, tr - tl, 1), 0)
    val = yl + w * (yr - yl)
    tmp = np.full(ok.sum(), np.nan)
    tmp[good] = val[good]
    out[ok] = tmp
    return out


def build(dataset_dir, sid):
    """Returns (DataFrame on the 1 Hz grid, meta dict) or (None, None) without watch data."""
    subj = load_subject(dataset_dir, sid)
    if subj is None:
        return None, None
    meta = {'subject': sid, **{k: v for k, v in subj.meta.items() if k != 'segment_durations_s'}}

    al = alignment.estimate_polar_offset(subj.watch_acc_t, subj.watch_acc, subj.polar_acc_t, subj.polar_acc)
    off = al['offset_s']
    meta |= {'polar_offset_s': off, 'polar_offset_raw_s': al['raw_best_lag_s'], 'align_r': al['r'],
             'align_r_at_zero': al['r_at_zero'], 'align_accepted': al['accepted']}
    ecg_t = subj.ecg_t + off
    polar_hr_t = subj.polar_hr.t.to_numpy() + off

    w0 = min(s.t0 for s in subj.segments)
    w1 = max(s.t[-1] for s in subj.segments)
    g0 = np.ceil(max(w0, ecg_t[0]) + 4)
    g1 = np.floor(min(w1, ecg_t[-1]) - 4)
    grid = np.arange(g0, g1 + 1, 1.0)

    beat_t, fs_ecg = ecgref.detect_rpeaks(ecg_t, subj.ecg)
    rr_t, rr = ecgref.clean_rr(beat_t)
    ecg_hr = ecgref.windowed_hr(rr_t, rr, grid)
    polar_dev_hr = to_grid(polar_hr_t, subj.polar_hr.hr.to_numpy(), grid, max_gap=2.5)
    ref_ok = ~np.isnan(ecg_hr) & ~(np.abs(ecg_hr - polar_dev_hr) > REF_DISAGREE_BPM)
    meta |= {'ecg_fs_nominal': fs_ecg, 'n_beats': len(beat_t),
             'ref_disagree_excluded_s': int((~np.isnan(ecg_hr) & ~ref_ok).sum())}

    df = pd.DataFrame({'t_unix': grid})
    df['ecg_hr'] = ecg_hr
    df['ecg_hr_valid'] = ref_ok
    df['polar_device_hr'] = polar_dev_hr
    df['watch_embedded_hr'] = (to_grid(subj.watch_hr.t, subj.watch_hr.hr, grid, max_gap=2.5)
                               if subj.watch_hr is not None else np.nan)
    sess, cat = activity.label_grid(grid, subj.events)
    df['session'] = sess
    df['category'] = cat
    df['treadmill_label'] = np.isin(sess, activity.TREADMILL_SESSIONS)
    if subj.events is not None and len(subj.events):
        p0, p1 = subj.events.start.min(), subj.events.end.max()
        df['in_protocol'] = (grid >= p0) & (grid < p1)
    else:
        df['in_protocol'] = True
    df['split'] = 'dev' if sid in DEV else 'test'
    return df, meta
