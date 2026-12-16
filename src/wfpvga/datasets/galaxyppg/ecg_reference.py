"""
ECG ground-truth HR (Polar H10) with NeuroKit2.

Same definition as the notebooks (NeuroKit2 R-peaks, 8 s window, 1 s step,
HR = 60 / mean(RR) of beats in the window, window centred on the output time),
with three robustness changes:
  1. R-peaks are detected once on the full recording instead of on each 8 s
     snippet (no filter edge effects at every window border; ~50x faster).
  2. Beat times come from the actual timestamps (Polar H10 runs at ~130.3-130.6 Hz,
     not exactly 130 Hz).
  3. NeuroKit2 artifact correction + physiological RR gating (0.27-2.0 s and
     within 30% of the local median RR) to drop missed/extra beats.
"""
import numpy as np
import neurokit2 as nk
from scipy.ndimage import median_filter

WIN_S = 8.0


def detect_rpeaks(ecg_t, ecg):
    fs = int(round((len(ecg_t) - 1) / (ecg_t[-1] - ecg_t[0])))
    cleaned = nk.ecg_clean(ecg, sampling_rate=fs, method='neurokit')
    _, info = nk.ecg_peaks(cleaned, sampling_rate=fs, correct_artifacts=True)
    pk = np.asarray(info['ECG_R_Peaks'], dtype=int)
    return ecg_t[pk], fs


def clean_rr(beat_t):
    rr = np.diff(beat_t)
    rr_t = beat_t[1:]
    ok = (rr > 0.27) & (rr < 2.0)
    med = median_filter(rr, size=11, mode='nearest')
    ok &= np.abs(rr - med) < 0.3 * med
    return rr_t[ok], rr[ok]


def windowed_hr(rr_t, rr, grid, win_s=WIN_S, min_rr=3):
    """HR on `grid` from RR intervals whose end-beat lies in [t-win/2, t+win/2)."""
    lo = np.searchsorted(rr_t, grid - win_s / 2, 'left')
    hi = np.searchsorted(rr_t, grid + win_s / 2, 'left')
    cs = np.concatenate([[0.0], np.cumsum(rr)])
    n = hi - lo
    hr = np.full(len(grid), np.nan)
    ok = n >= min_rr
    hr[ok] = 60.0 / ((cs[hi[ok]] - cs[lo[ok]]) / n[ok])
    return hr
