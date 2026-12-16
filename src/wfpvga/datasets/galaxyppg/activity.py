"""
Activity context: protocol labels (Event.csv) and accelerometer-based
locomotion (treadmill) detection from the wrist.

In the GalaxyPPG protocol, walking / jogging / running were performed on a
treadmill (Park et al., Sci. Data 2025); all other tasks were at a desk or
standing. We therefore mark the treadmill block from the labels, and also
detect it independently from the wrist accelerometer (energy + periodicity),
so the two can be compared and the motion can be inspected where labels are
missing.
"""
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

CATEGORY = {
    'adaptation': 'Rest', 'baseline': 'Rest',
    'meditation-1': 'Rest', 'meditation-2': 'Rest',
    'rest-1': 'Rest', 'rest-2': 'Rest', 'rest-3': 'Rest', 'rest-4': 'Rest', 'rest-5': 'Rest',
    'tsst-prep': 'Stress/Cognitive', 'tsst-speech': 'Stress/Cognitive',
    'ssst-prep': 'Stress/Cognitive', 'ssst-sing': 'Stress/Cognitive',
    'screen-reading': 'Stress/Cognitive',
    'keyboard-typing': 'Typing', 'mobile-typing': 'Typing',
    'standing': 'Standing',
    'walking': 'Treadmill', 'jogging': 'Treadmill', 'running': 'Treadmill',
}
CATEGORY_ORDER = ['Rest', 'Stress/Cognitive', 'Typing', 'Standing', 'Treadmill', 'Transition']
TREADMILL_SESSIONS = ['walking', 'jogging', 'running']


def label_grid(grid, events):
    """Per-second session and category labels ('transition' between sessions)."""
    sess = np.full(len(grid), 'transition', dtype=object)
    if events is not None:
        for _, e in events.iterrows():
            sess[(grid >= e.start) & (grid < e.end)] = e.session
    cat = np.array([CATEGORY.get(s, 'Transition') for s in sess], dtype=object)
    return sess, cat


def wrist_motion_features(segments, grid, fs=25, win_s=8.0):
    """Per-second wrist features over a centred 8 s window.

    activity  : std of |acc| (m/s^2)
    periodicity: max normalised autocorrelation of |acc| at lags 0.25-1.25 s
    acc_freq_bpm: dominant frequency of |acc| in 0.7-4 Hz, x60 (same units as HR,
                  used to show cadence/arm-swing lock-in)
    """
    act = np.full(len(grid), np.nan)
    per = np.full(len(grid), np.nan)
    fdom = np.full(len(grid), np.nan)
    half = int(win_s * fs / 2)
    lag_lo, lag_hi = int(0.25 * fs), int(1.25 * fs)
    nfft = 1024
    freqs = np.fft.rfftfreq(nfft, 1 / fs)
    band = (freqs >= 0.7) & (freqs <= 4.0)
    for seg in segments:
        mag = np.linalg.norm(seg.sig[:, 1:4], axis=1)
        st = seg.t0
        idx = np.round((grid - st) * fs).astype(int)
        valid = np.where((idx - half >= 0) & (idx + half <= len(mag)))[0]
        for g in valid:
            w = mag[idx[g] - half: idx[g] + half]
            w = w - w.mean()
            sd = w.std()
            act[g] = sd
            if sd < 1e-6:
                per[g] = 0
                continue
            ac = np.correlate(w, w, 'full')[len(w) - 1:] / (sd ** 2 * len(w))
            per[g] = ac[lag_lo:lag_hi].max()
            spec = np.abs(np.fft.rfft(w * np.hanning(len(w)), nfft))
            fdom[g] = freqs[band][np.argmax(spec[band])] * 60
    return act, per, fdom


def detect_locomotion(act, per, act_thr=1.0, per_thr=0.35, smooth_s=15, min_run_s=30):
    """Boolean per-second locomotion mask from wrist motion."""
    raw = (np.nan_to_num(act) > act_thr) & (np.nan_to_num(per) > per_thr)
    sm = median_filter(raw.astype(float), size=smooth_s, mode='nearest') > 0.5
    # drop short runs
    out = sm.copy()
    d = np.diff(np.concatenate([[0], sm.astype(int), [0]]))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    for s, e in zip(starts, ends):
        if e - s < min_run_s:
            out[s:e] = False
    return out


def runs(mask, grid):
    """List of (t_start, t_end) for True runs."""
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    return [(grid[a], grid[b - 1] + 1) for a, b in zip(s, e)]


def session_table(events):
    if events is None:
        return pd.DataFrame(columns=['session', 'start', 'end', 'category'])
    t = events.copy()
    t['category'] = t.session.map(CATEGORY).fillna('Transition')
    return t
