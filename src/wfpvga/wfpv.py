"""
WFPV (Wiener filter + phase vocoder) PPG heart-rate estimation (after Temko, IEEE TBME 2017).

The per-window loop lives once in `_wfpv_core`; the two variants that differ are thin front ends:

  * `wfpv_original` - Butterworth(2) 0.4-4 Hz band-pass, HR range 40-200 BPM, NFFT 512.
  * `wfpv_v2`       - FIR(201) 0.8-4 Hz pre-filter, FIR(201) 0.4-4 Hz band-pass, HR range 60-180 BPM,
                      NFFT 1024, followed by the causal rejection gate `detect_outliers_exact`
                      (windows whose estimate jumps by more than 5/10/15 BPM over 1/2/3 s are set to NaN).

This file is kept byte-for-byte equal to the research code that produced every reported number,
apart from this docstring. WFPV-GA (`wfpvga.algorithm`) hooks into `_wfpv_core` through `hr_hook`.
"""

import numpy as np
from scipy.signal import butter, filtfilt, firwin
from scipy.ndimage import uniform_filter1d

EPS = np.finfo(float).eps


def _wfpv_core(ppg_filtered, acc_filtered, fs, hr_range, n_fft,
               window_length=8, window_shift=1, C=15, hr_hook=None):
    """Shared WFPV per-window loop (identical across all notebook versions).

    Parameters
    ----------
    ppg_filtered : (N,) band-passed PPG
    acc_filtered : (N, 3) band-passed accelerometer
    fs           : sampling rate of the inputs (Hz)
    hr_range     : (lo, hi) BPM search range
    n_fft        : FFT length

    Returns
    -------
    hr_estimates : (W,) BPM, one per window (after final 3-tap smoothing)
    time_vector  : (W,) window "centre" in seconds from first sample, using
                   the notebooks' convention (start+end)/(2*fs).

    hr_hook      : optional callable hook(i, start, end, hr) -> hr. Called once
                   per window with WFPV's spectral estimate (after phase-vocoder
                   refinement, before history/smoothing); its return value is
                   used instead, so an external module (e.g. the gait-aware
                   tracker) can take over while WFPV's tracking state follows.
                   With hr_hook=None the algorithm is unchanged.
    """
    hr_range = np.asarray(hr_range, dtype=float)
    win = int(np.round(window_length * fs))
    shift = int(np.round(window_shift * fs))
    n_samples = len(ppg_filtered)
    n_windows = int(np.floor((n_samples - win) / shift)) + 1
    if n_windows <= 0:
        return np.array([]), np.array([])

    hr_est = np.zeros(n_windows)
    t_vec = np.zeros(n_windows)

    nbin = n_fft // 2 + 1
    bpm = np.arange(nbin) * fs / n_fft * 60
    hr_idx_range = np.where((bpm >= hr_range[0]) & (bpm <= hr_range[1]))[0]

    hr_history = []
    max_hr_diff = 25
    prev_phase = None
    clean2 = None
    hist = None
    done = 0

    for i in range(n_windows):
        s = i * shift
        e = s + win
        if e > n_samples:
            break
        t_vec[i] = (s + e) / (2 * fs)

        w = ppg_filtered[s:e]
        w = (w - np.mean(w)) / (np.std(w) + 1e-10)
        ppg_fft = np.fft.fft(w, n_fft)
        ppg_spec = np.abs(ppg_fft[:nbin])
        noise_spec = np.abs(np.fft.fft(acc_filtered[s:e, :], n_fft, axis=0))[:nbin].mean(axis=1)

        if len(hr_idx_range) == 0:          # never happens for valid configs
            hr_est[i] = 60.0
            done = i + 1
            continue

        # Wiener filtering ---------------------------------------------------
        p_norm = ppg_spec ** 2
        p_norm = p_norm / (np.max(p_norm) + 1e-10)
        n_norm = noise_spec ** 2
        n_norm = n_norm / (np.max(n_norm) + 1e-10)

        if i == 0:
            hist = p_norm.reshape(-1, 1)
        else:
            hist = np.column_stack([hist, p_norm])
            if hist.shape[1] > C:
                hist = hist[:, -C:]

        clean1 = np.maximum(0, hist.mean(axis=1) - n_norm)
        w1 = clean1 / (clean1 + n_norm + EPS)
        clean2 = p_norm.copy() if i == 0 else 0.9 * clean2 + 0.1 * p_norm
        w2 = clean2 / (clean2 + n_norm + EPS)
        filt_spec = ppg_spec * ((w1 + w2) / 2)

        # Peak search (adaptive range) --------------------------------------
        if len(hr_history) >= 2:
            r = hr_history[-1]
            search_idx = np.where((bpm >= max(hr_range[0], r - max_hr_diff)) &
                                  (bpm <= min(hr_range[1], r + max_hr_diff)))[0]
        else:
            search_idx = hr_idx_range
        if len(search_idx) == 0:
            search_idx = hr_idx_range
        hr = bpm[search_idx[np.argmax(filt_spec[search_idx])]]

        # Phase-vocoder refinement --------------------------------------------
        if i > 0 and prev_phase is not None:
            cur_phase = np.angle(ppg_fft[:nbin])
            k = np.argmin(np.abs(bpm - hr))
            if 0 < k < len(cur_phase) - 1:
                dphi = cur_phase[k] - prev_phase[k]
                best, mind = hr, np.inf
                for n in range(-3, 4):
                    ref = np.abs(dphi + 2 * np.pi * n) / (2 * np.pi * window_shift) * 60
                    if hr_range[0] <= ref <= hr_range[1]:
                        d = np.abs(ref - hr)
                        if d < mind:
                            mind, best = d, ref
                if mind < 15:
                    hr = best
        prev_phase = np.angle(ppg_fft[:nbin])

        if hr_hook is not None:
            hr = float(hr_hook(i, s, e, hr))

        # Post-processing -------------------------------------------------------
        hr_history.append(hr)
        if len(hr_history) >= 2:
            max_hr_diff = float(np.clip(np.max(np.abs(np.diff(hr_history))), 5, 40))
        if len(hr_history) >= 6 and np.abs(hr - hr_history[-2]) > 5:
            p = np.polyfit(np.arange(1, 7), np.array(hr_history[-6:]), 1)
            hr = 0.8 * hr + 0.2 * np.polyval(p, 7)

        hr_est[i] = hr
        done = i + 1

    hr_est = hr_est[:done]
    t_vec = t_vec[:done]
    if len(hr_est) > 3:
        hr_est = uniform_filter1d(hr_est, size=3, mode='nearest')
    return hr_est, t_vec


# ─────────────────────────────────────────────────────────────────────────────
# Variant A: original WFPV (as applied to GalaxyPPG in OnlineData notebook)
# ─────────────────────────────────────────────────────────────────────────────
def wfpv_original(sig, fs):
    """sig: (N,4) [PPG, AccX, AccY, AccZ] at fs (25 Hz for GalaxyPPG)."""
    if sig.shape[1] != 4:
        raise ValueError('Input signal must have 4 channels [PPG, AccX, AccY, AccZ]')
    nyq = fs / 2
    b, a = butter(2, [0.4 / nyq, 4 / nyq], btype='bandpass')
    ppg_f = filtfilt(b, a, sig[:, 0])
    acc_f = np.column_stack([filtfilt(b, a, sig[:, 1 + k]) for k in range(3)])
    return _wfpv_core(ppg_f, acc_f, fs, hr_range=(40, 200), n_fft=512)


# ─────────────────────────────────────────────────────────────────────────────
# Variant B: v2 / embedded-exact pipeline (HR_with_embedded_one, cell 4)
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_exact(sig, fs, target_fs=25):
    """FIR(200) band-pass 0.8-4 Hz, then integer down-sampling to target_fs.

    In the notebook fs was 100 Hz (factor 4). GalaxyPPG is already 25 Hz, so
    the band-pass is applied at 25 Hz and the decimation factor is 1.
    """
    nyq = fs / 2
    b = firwin(201, [0.8 / nyq, 4.0 / nyq], pass_zero=False)
    out = np.column_stack([filtfilt(b, 1, sig[:, k]) for k in range(sig.shape[1])])
    factor = int(round(fs / target_fs))
    return out[::factor, :], fs / factor


def detect_outliers_exact(hr_estimates):
    """Causal NaN-handling from MATLAB (verbatim logic from notebook)."""
    hr = hr_estimates.copy()
    for i in range(1, len(hr_estimates)):
        if abs(hr_estimates[i] - hr_estimates[i - 1]) > 5:
            hr[i] = np.nan
    for i in range(2, len(hr_estimates)):
        if abs(hr_estimates[i] - hr_estimates[i - 2]) > 10:
            hr[i] = np.nan
    for i in range(3, len(hr_estimates)):
        if abs(hr_estimates[i] - hr_estimates[i - 3]) > 15:
            hr[i] = np.nan

    it, changed = 0, True
    while changed and it < 10:
        it += 1
        changed = False
        nan_idx = np.where(np.isnan(hr))[0]
        if len(nan_idx) > 1:
            for curr in nan_idx:
                prev = nan_idx[(nan_idx >= max(0, curr - 10)) & (nan_idx < curr)]
                if len(prev) > 0:
                    closest = prev[-1]
                    if 0 < curr - closest - 1 < 10:
                        hr[closest + 1:curr] = np.nan
                        changed = True
    return hr


def wfpv_v2(sig, fs, hr_hook=None):
    """Full v2 pipeline: exact preprocessing -> WFPV v2 -> outlier rejection.

    Returns (hr_clean_with_nans, time_vector, hr_raw_before_rejection).
    `hr_hook` is passed to the core loop (see _wfpv_core); None = original v2.
    """
    if sig.shape[1] != 4:
        raise ValueError('Input signal must have 4 channels [PPG, AccX, AccY, AccZ]')
    sig_p, fs_p = preprocess_exact(sig, fs)
    nyq = fs_p / 2
    b = firwin(201, [0.4 / nyq, 4.0 / nyq], pass_zero=False)
    ppg_f = filtfilt(b, 1, sig_p[:, 0])
    acc_f = np.column_stack([filtfilt(b, 1, sig_p[:, 1 + k]) for k in range(3)])
    hr_raw, t = _wfpv_core(ppg_f, acc_f, fs_p, hr_range=(60, 180), n_fft=1024, hr_hook=hr_hook)
    return detect_outliers_exact(hr_raw), t, hr_raw


ALGORITHMS = {
    # key: (pretty name, min segment length in samples needed by filtfilt)
    'wfpv_original': ('WFPV original (A)', 8 * 25 + 10),
    'wfpv_v2': ('WFPV v2 + outlier rejection (B)', 3 * 201 + 1),
}
