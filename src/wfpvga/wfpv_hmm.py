"""
WFPV-HMM: a probabilistic tracker on WFPV's Wiener spectrum, evaluated as an alternative to WFPV-GA.
It was designed on 7 PPG-DaLiA subjects (DALIA_DEV) and is used here unchanged on every cohort.

Front end (signals only, no tracked state):
  * PPG-ACC lag: estimated without labels from |xcorr(PPG, ACC)| over clearly moving minutes (median);
    ACC is delayed by it (the Empatica E4 in DaLiA lags ~1.3 s; Galaxy Watch and SPC are ~0.1 s).
  * WFPV v2's own Wiener-filtered spectrum per 8 s window (1 s step), re-implemented from _wfpv_core.
  * The gait module's contrast emission (phase-locked harmonic cancellation) during detected gait.
Tracker: causal forward HMM over 40-200 BPM (1 BPM states): Laplace transition (scale 1.0 BPM/s) + 1e-5
  jump probability; emission = normalised Wiener spectrum ** 0.5 + 0.02, times (contrast ** 0.5 + 0.02) ** 0.5
  during gait. Output = posterior mean within +-5 BPM of the mode; confidence = posterior mass within +-5 BPM.
Frozen design (all chosen on 7 DaLiA dev subjects): HMM settings below and the rejection threshold 0.895.
"""
import numpy as np
from scipy.signal import firwin, filtfilt

from .wfpv import detect_outliers_exact
from .gait import step_frequency_track, gait_phase, harmonic_cancel
from .tracker import window_spectrum, contrast, GRID

FS = 25
N_FFT, WIN, C = 1024, 8 * FS, 15
EPS = np.finfo(float).eps
LO, HI = 40, 200
HMM = dict(scale=1.0, eps=1e-5, gamma=0.5, w_gait=0.5)    # frozen on DaLiA dev
THR = 0.895                                                # confidence threshold, frozen on DaLiA dev
DALIA_DEV = ['S1', 'S3', 'S6', 'S9', 'S10', 'S12', 'S14']  # RandomState(42) split of the original study
DALIA_TEST = ['S2', 'S4', 'S5', 'S7', 'S8', 'S11', 'S13', 'S15']
_b = firwin(201, [0.5 / 12.5, 6 / 12.5], pass_zero=False)


# ───────────── PPG-ACC lag ─────────────
def lag_minutes(sig, max_s=3.0, min_sd=1.0, win_s=60):
    """Per moving minute: lag (s, positive = PPG late) maximising summed |xcorr(PPG, ACC axis)|."""
    if len(sig) < 3 * 201 + 1:
        return []
    p = filtfilt(_b, 1, sig[:, 0])
    a = np.column_stack([filtfilt(_b, 1, sig[:, k]) for k in (1, 2, 3)])
    W, M = int(win_s * FS), int(max_s * FS)
    lags = []
    for s in range(0, len(p) - W, W):
        if np.linalg.norm(sig[s:s + W, 1:4], axis=1).std() < min_sd:
            continue
        pa, aa = p[s:s + W], a[s:s + W]
        pz = (pa - pa.mean()) / (pa.std() + 1e-9)
        best, bl_ = 0.0, 0
        for L in range(-M, M + 1):
            x, y = (pz[L:], aa[:W - L]) if L >= 0 else (pz[:W + L], aa[-L:])
            y = (y - y.mean(0)) / (y.std(0) + 1e-9)
            c = np.abs((x[:, None] * y).mean(0)).sum()
            if c > best:
                best, bl_ = c, L
        lags.append(bl_ / FS)
    return lags


def align_acc(sig, lag_s):
    """Delay ACC by lag_s so that ACC[t] describes the motion that affects PPG[t]."""
    L = int(round(lag_s * FS))
    if L == 0:
        return sig
    out = sig.copy()
    acc = sig[:, 1:4]
    if L > 0:
        out[:, 1:4] = np.vstack([np.repeat(acc[:1], L, 0), acc[:-L]])
    else:
        out[:, 1:4] = np.vstack([acc[-L:], np.repeat(acc[-1:], -L, 0)])
    return out


# ───────────── evidence ─────────────
def wiener_spectra(sig, pre_lo=0.8):
    nyq = FS / 2
    b = firwin(201, [pre_lo / nyq, 4.0 / nyq], pass_zero=False)
    sp = np.column_stack([filtfilt(b, 1, sig[:, k]) for k in range(4)])
    b = firwin(201, [0.4 / nyq, 4.0 / nyq], pass_zero=False)
    ppg = filtfilt(b, 1, sp[:, 0])
    acc = np.column_stack([filtfilt(b, 1, sp[:, 1 + k]) for k in range(3)])
    nbin = N_FFT // 2 + 1
    bpm = np.arange(nbin) * FS / N_FFT * 60
    W = (len(ppg) - WIN) // FS + 1
    out = np.zeros((W, len(GRID)))
    hist, clean2 = [], None
    for i in range(W):
        s = i * FS
        w = ppg[s:s + WIN]
        w = (w - w.mean()) / (w.std() + 1e-10)
        ps = np.abs(np.fft.fft(w, N_FFT)[:nbin])
        ns = np.abs(np.fft.fft(acc[s:s + WIN], N_FFT, axis=0))[:nbin].mean(axis=1)
        p_n = ps ** 2 / (np.max(ps ** 2) + 1e-10)
        n_n = ns ** 2 / (np.max(ns ** 2) + 1e-10)
        hist = (hist + [p_n])[-C:]
        clean1 = np.maximum(0, np.mean(hist, axis=0) - n_n)
        w1 = clean1 / (clean1 + n_n + EPS)
        clean2 = p_n.copy() if clean2 is None else 0.9 * clean2 + 0.1 * p_n
        w2 = clean2 / (clean2 + n_n + EPS)
        out[i] = np.interp(GRID, bpm, ps * (w1 + w2) / 2)
    return out


def gait_evidence(sig, W, spec_win=12):
    b = firwin(201, [0.5 / (FS / 2), 4.0 / (FS / 2)], pass_zero=False)
    ppg = filtfilt(b, 1, sig[:, 0])
    ppg = ppg / (ppg.std() + 1e-12)
    mag = filtfilt(b, 1, np.linalg.norm(sig[:, 1:4], axis=1))
    f_step, gate = step_frequency_track(mag, FS)
    clean = harmonic_cancel(ppg, gait_phase(mag, f_step, FS), gate)
    half = int(spec_win * FS // 2)
    hann = np.hanning(2 * half)
    gait = np.zeros(W, bool)
    E = np.zeros((W, len(GRID)))
    for i in range(W):
        c = i * FS + WIN // 2
        if c - half < 0 or c + half > len(ppg):
            continue
        gait[i] = gate[c]
        E[i] = contrast(window_spectrum(clean, c, half, hann, FS))
    return gait, E


# ───────────── tracker ─────────────
def _norm(S):
    m = (GRID >= LO) & (GRID <= HI)
    S = np.where(m, np.maximum(S, 0), 0)
    return S / (S.max() + 1e-12)


def _laplace(scale, span=40):
    d = np.arange(-span, span + 1)
    k = np.exp(-np.abs(d) / scale)
    return k / k.sum()


def track(F, E, gait, scale=1.0, eps=1e-5, gamma=0.5, floor=0.02, w_gait=0.5):
    W, M = F.shape
    K = _laplace(scale)
    b = np.ones(M) / M
    hr, conf, sd = np.zeros(W), np.zeros(W), np.zeros(W)
    for i in range(W):
        p = np.convolve(b, K, 'same')
        p = (1 - eps) * p + eps / M
        e = _norm(_norm(F[i])) ** gamma
        if gait[i] and E[i].max() > 0:
            e = e * (_norm(E[i]) ** gamma + floor) ** w_gait
        b = p * (e + floor)
        b /= b.sum()
        k = int(np.argmax(b))
        lo, hi = max(0, k - 5), min(M, k + 6)
        hr[i] = (GRID[lo:hi] * b[lo:hi]).sum() / b[lo:hi].sum()
        conf[i] = b[lo:hi].sum()
        mu = (b * GRID).sum()
        sd[i] = np.sqrt((b * (GRID - mu) ** 2).sum())
    return hr, conf, sd


def run(sig, lag):
    """sig: (N,4) at 25 Hz, ACC in m/s^2; lag (s) from lag_of. Same output keys as wfpvga.algorithm.wfpv_ga."""
    s = align_acc(sig, lag)
    F = wiener_spectra(s)
    gait, E = gait_evidence(s, len(F))
    hr, conf, sd = track(F, E, gait, **HMM)
    return {'t': np.arange(len(hr)) + 4.0, 'hr': detect_outliers_exact(hr), 'hr_raw': hr, 'gait': gait,
            'conf': conf, 'conf_map': conf, 'post_sd': sd, 'hmm_hr': hr}


def lag_of(sigs):
    m = [x for s in sigs for x in lag_minutes(s)]
    return (float(np.median(m)) if m else 0.0), len(m)

