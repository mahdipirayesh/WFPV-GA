"""
Spectral emission and gait-aware HMM heart-rate tracker.

Emission (per 1 s step, 12 s Hann window of the artefact-cancelled PPG):
  P(f)  : power spectrum on a 1 BPM grid (40-220 BPM), normalised to max 1,
          soft high-pass below 48 BPM (respiration / baseline wander).
  During gait the clutter left after cancellation is *broadband*, while the
  heart rate is a *narrow* line, so the emission is the geometric mean of
    - subtractive contrast  max(P - localmedian(P), 0)       (keeps absolute power)
    - ratio contrast        max(P / localmedian(P) - 1, 0)   (scale-free line detector)
  over a +-15 BPM neighbourhood.

Tracker: causal forward HMM on the BPM grid.
  - outside gait: symmetric Laplace transition (scale 2 BPM/s)
  - during gait : asymmetric Laplace "exercise prior" - HR may rise quickly
                  (scale 3 BPM/s) but falls only slowly (0.7 BPM/s) while the
                  person keeps moving at a steady cadence; much lower jump
                  probability. This stops the estimate from sliding down into
                  residual motion clutter / the arm-swing band.
  - the belief can be re-seeded from an external estimate (WFPV at rest), so the
    tracker enters each gait bout already locked on the heart rate.
"""
import numpy as np
from scipy.ndimage import median_filter

GRID = np.arange(40, 221, 1.0)
NFFT = 2048
LOWCUT_BPM = 48.0
CONTRAST_HALF = 15


def window_spectrum(x, center, half, hann, fs):
    w = x[center - half:center + half]
    w = (w - w.mean()) / (w.std() + 1e-12)
    P = np.abs(np.fft.rfft(w * hann, NFFT)) ** 2
    f = np.fft.rfftfreq(NFFT, 1 / fs) * 60
    P = np.interp(GRID, f, P)
    P = P / (1 + (LOWCUT_BPM / GRID) ** 8)
    return P / (P.max() + 1e-12)


def contrast(P, half=CONTRAST_HALF):
    bg = median_filter(P, size=2 * half + 1, mode='nearest')
    sub = np.clip(P - bg, 0, None)
    rat = np.clip(P / (bg + 1e-9) - 1, 0, None)
    sub /= sub.max() + 1e-12
    rat /= rat.max() + 1e-12
    return np.sqrt(sub * rat)


def _kernel(kind, scale=2.0, up=3.0, down=0.7, span=60):
    d = np.arange(-span, span + 1)          # d = new - old (BPM per step)
    if kind == 'sym':
        k = np.exp(-np.abs(d) / scale)
    else:
        k = np.where(d >= 0, np.exp(-d / up), np.exp(d / down))
    return k / k.sum()


class GaitAwareHMM:
    def __init__(self, scale=2.0, up=3.0, down=0.7, eps=1e-3, eps_gait=1e-5, floor=0.02):
        self.Ks = _kernel('sym', scale)
        self.Ka = _kernel('asym', up=up, down=down)
        self.eps, self.eps_gait, self.floor = eps, eps_gait, floor
        self.m = len(GRID)
        self.reset()

    def reset(self):
        self.b = np.ones(self.m) / self.m

    def seed(self, hr, sigma=3.0):
        self.b = np.exp(-0.5 * ((GRID - hr) / sigma) ** 2)
        self.b /= self.b.sum()

    def step(self, emission, gait):
        K = self.Ka if gait else self.Ks
        ep = self.eps_gait if gait else self.eps
        p = np.convolve(self.b, K, 'same')
        p = (1 - ep) * p + ep / self.m
        b = p * (emission + self.floor)
        self.b = b / b.sum()
        k = int(np.argmax(self.b))
        conf = float(self.b[max(0, k - 5):k + 6].sum())   # posterior mass within +-5 BPM
        return float(GRID[k]), conf
