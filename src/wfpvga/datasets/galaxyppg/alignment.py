"""
Residual clock-offset estimation between Polar H10 (chest) and Galaxy Watch
(wrist).

After removing the +9 h timezone shift, the two logging phones can still
disagree by a few seconds. Both devices carry accelerometers, and body motion
(posture changes, treadmill onset/offset, stepping) is seen by both at the
same instant. We cross-correlate 5 Hz motion envelopes (|high-passed accel
magnitude|) and take the lag with maximum Pearson correlation.
"""
import numpy as np
from scipy.signal import butter, filtfilt

RES_S = 0.2          # envelope resolution
MAX_LAG_S = 30.0     # search range
MIN_R = 0.5          # accept the estimate only if correlation is convincing


def _envelope(t, xyz, fs, grid):
    mag = np.linalg.norm(xyz, axis=1)
    b, a = butter(2, 0.5 / (fs / 2), 'high')
    h = np.abs(filtfilt(b, a, mag))
    idx = np.clip(np.searchsorted(grid, t, 'right') - 1, 0, len(grid) - 1)
    s = np.bincount(idx, h, minlength=len(grid))
    c = np.bincount(idx, minlength=len(grid))
    out = np.full(len(grid), np.nan)
    out[c > 0] = s[c > 0] / c[c > 0]
    return out


def _xcorr(a, b, max_lag):
    """Pearson r for lags -max_lag..max_lag (in samples); a[i+l] vs b[i]."""
    lags = np.arange(-max_lag, max_lag + 1)
    r = np.full(len(lags), np.nan)
    for k, l in enumerate(lags):
        x = a[max(0, l):len(a) + min(0, l)]
        y = b[max(0, -l):len(b) - max(0, l)]
        m = ~(np.isnan(x) | np.isnan(y))
        if m.sum() > 100:
            r[k] = np.corrcoef(x[m], y[m])[0, 1]
    return lags, r


def estimate_polar_offset(watch_t, watch_acc, polar_t, polar_acc, fs_watch=25, fs_polar=200):
    """Return dict(offset_s, r, r_at_zero, accepted).

    `offset_s` must be ADDED to Polar timestamps to put them on the watch clock.
    """
    t0 = max(watch_t[0], polar_t[0])
    t1 = min(watch_t[-1], polar_t[-1])
    grid = np.arange(t0, t1, RES_S)
    a = _envelope(watch_t, watch_acc, fs_watch, grid)
    b = _envelope(polar_t, polar_acc.astype(float), fs_polar, grid)
    max_lag = int(MAX_LAG_S / RES_S)
    lags, r = _xcorr(a, b, max_lag)
    k = int(np.nanargmax(r))
    best = lags[k] * RES_S
    accepted = bool(r[k] >= MIN_R and abs(best) < MAX_LAG_S - 1)
    return {'offset_s': float(best) if accepted else 0.0,
            'raw_best_lag_s': float(best),
            'r': float(r[k]), 'r_at_zero': float(r[max_lag]), 'accepted': accepted,
            'lags_s': lags * RES_S, 'r_curve': r}
