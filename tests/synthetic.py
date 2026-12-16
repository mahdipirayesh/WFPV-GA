"""A deterministic synthetic wrist recording: 10 min, 25 Hz, rest -> running -> recovery.

PPG = cardiac waveform (fundamental + 2nd harmonic) + arm-swing and step artefacts during running + noise.
ACC (m/s^2) = gravity + step-rate oscillation (strong) + arm-swing oscillation (weak) during running.
It exercises every part of WFPV-GA (gait detection, cancellation, contrast tracking, confidence).
"""
import numpy as np

FS = 25


def synthetic(seed=0, minutes=10):
    rng = np.random.default_rng(seed)
    n = int(minutes * 60 * FS)
    t = np.arange(n) / FS
    run = (t >= 180) & (t < 480)
    hr = np.where(t < 180, 72.0, np.where(run, 95 + 60 * np.clip((t - 180) / 240, 0, 1), 0))
    rec = t >= 480
    hr[rec] = 155 - 45 * (1 - np.exp(-(t[rec] - 480) / 40))
    f_step = 2.6                                   # 156 steps / min, arm swing at half of it
    ph = 2 * np.pi * np.cumsum(hr / 60) / FS
    ppg = np.sin(ph) + 0.35 * np.sin(2 * ph + 0.4)
    ppg += run * (2.2 * np.sin(2 * np.pi * f_step / 2 * t + 0.3) + 1.2 * np.sin(2 * np.pi * f_step * t + 1.1))
    ppg += 0.25 * rng.standard_normal(n)
    acc = np.column_stack([
        9.81 + run * 3.0 * np.sin(2 * np.pi * f_step * t) + 0.05 * rng.standard_normal(n),
        run * 0.6 * np.sin(2 * np.pi * f_step / 2 * t + 0.5) + 0.05 * rng.standard_normal(n),
        0.3 + 0.05 * rng.standard_normal(n)])
    return np.column_stack([ppg, acc]), hr
