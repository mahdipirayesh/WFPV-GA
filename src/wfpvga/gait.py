"""
Gait analysis from the wrist accelerometer and gait-phase-locked adaptive
cancellation of periodic motion artefacts in the PPG.

Why this is needed (see README): during walking / jogging / running the
dominant PPG components are the arm-swing frequency (= 1/2 step rate) and the
step rate itself, not the heart rate. In the accelerometer the arm-swing line is
weak (10-30 % of the step line), so a spectral Wiener filter that scales the ACC
noise spectrum by its maximum (WFPV) barely suppresses it.

Here the step frequency is measured from |acc|, integrated into a gait phase
phi(t), and synthetic references cos/sin(k*phi), k = 1/2, 1, 3/2, 2 are fed to
an LMS canceller. The LMS weights learn the artefact amplitude/phase *from the
PPG itself*, so a weak accelerometer line does not matter, and each harmonic
gets its own adaptation rate (= notch bandwidth):
  - arm swing (k=1/2): fast, wide notch (HR is never near 1/2 step rate),
  - step rate (k=1):  slow, very narrow notch (HR often runs within a few BPM of
                       the step rate while running; a wide notch would delete it).
"""
import math
import numpy as np
from scipy.ndimage import uniform_filter1d

NFFT = 2048
HARMONICS = (0.5, 1.0, 1.5, 2.0)
MU = (0.08, 0.005, 0.02, 0.02)      # per-harmonic LMS step size (see README sweep)


def step_frequency_track(mag, fs, win_s=8, min_sd=0.5, min_conc=0.3):
    """Per-sample step frequency (Hz) and periodic-gait gate from band-passed |acc|.

    Every second, an 8 s Hann-windowed spectrum of |acc| is computed. The window
    is declared 'gait' when |acc| is energetic (SD > min_sd m/s^2) and >= 30 % of
    the 70-220 /min power sits within +-6 /min of the dominant line.
    """
    n = len(mag)
    half = int(win_s * fs // 2)
    hw = np.hanning(2 * half)
    f = np.fft.rfftfreq(NFFT, 1 / fs)
    band = (f >= 70 / 60) & (f <= 220 / 60)
    step = int(fs)
    centers = np.arange(half, n - half, step)
    fst = np.full(len(centers), np.nan)
    gate = np.zeros(len(centers), bool)
    for j, c in enumerate(centers):
        w = mag[c - half:c + half]
        if w.std() < min_sd:
            continue
        P = np.abs(np.fft.rfft((w - w.mean()) * hw, NFFT)) ** 2
        k = int(np.argmax(P * band))
        if 0 < k < len(P) - 1:                       # parabolic peak interpolation
            a, b, c2 = P[k - 1], P[k], P[k + 1]
            d = 0.5 * (a - c2) / (a - 2 * b + c2 + 1e-12)
        else:
            d = 0.0
        fst[j] = (k + d) * fs / NFFT
        near = band & (np.abs(f - f[k]) < 0.1)
        gate[j] = P[near].sum() > min_conc * P[band].sum()
    if len(centers) == 0:
        return np.zeros(n), np.zeros(n, bool)
    idx = np.arange(n)
    f_s = np.interp(idx, centers, np.nan_to_num(fst, nan=0.0))
    g_s = np.interp(idx, centers, gate.astype(float)) > 0.5
    f_s[~g_s] = 0.0
    return f_s, g_s


def gait_phase(mag, f_step, fs, demod_s=1.0):
    """Gait (step) phase: integrated step frequency + demodulated phase correction."""
    theta = 2 * np.pi * np.cumsum(f_step) / fs
    z = mag * np.exp(-1j * theta)
    L = max(3, int(demod_s * fs))
    z = uniform_filter1d(z.real, L) + 1j * uniform_filter1d(z.imag, L)
    return theta + np.unwrap(np.angle(z))


def harmonic_cancel(ppg, phi, gate, harmonics=HARMONICS, mu=MU):
    """Causal LMS cancellation of gait harmonics; active only while `gate` is True."""
    n = len(ppg)
    m = 2 * len(harmonics)
    R = np.empty((n, m))
    for j, k in enumerate(harmonics):
        R[:, 2 * j] = np.cos(k * phi)
        R[:, 2 * j + 1] = np.sin(k * phi)
    mus = [mu[j // 2] for j in range(m)]
    w = [0.0] * m
    out = np.array(ppg, dtype=float)
    Rl, dl, gl = R.tolist(), out.tolist(), gate.tolist()
    for i in range(n):                       # plain-Python loop: ~1 s per hour of data
        if not gl[i]:
            if w[0] != 0.0:
                w = [0.0] * m
            continue
        r = Rl[i]
        y = 0.0
        for j in range(m):
            y += w[j] * r[j]
        err = dl[i] - y
        out[i] = err
        for j in range(m):
            w[j] += mus[j] * err * r[j]
    return out
