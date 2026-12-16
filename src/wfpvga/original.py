"""
WFPV-GA: gait-aware WFPV - the original research entry point, kept unchanged as the
reference that `wfpvga.algorithm.wfpv_ga` is tested against (tests/test_algorithm.py).
All reported numbers use seed_mode='free' (the default 'seed' is NOT what was evaluated).

    rest / desk / non-rhythmic motion  ->  WFPV v2, unchanged
    rhythmic gait (walk / jog / run)   ->  gait module:
                                             gait-phase-locked harmonic cancellation
                                             -> contrast emission
                                             -> HMM with exercise prior
The two hand over state in both directions:
  * at every non-gait window the HMM belief is re-seeded on WFPV's estimate, so
    the gait tracker starts each walking/running bout locked on the heart rate;
  * during gait the HMM estimate is written into WFPV's history (via the core
    loop hook), so WFPV's adaptive search continues from the right place when
    the person stops.
The output then goes through WFPV v2's unchanged smoothing and causal outlier
rejection (NaN = rejected window).
"""
import numpy as np
from scipy.signal import firwin, filtfilt

from .wfpv import wfpv_v2
from .gait import step_frequency_track, gait_phase, harmonic_cancel
from .tracker import GaitAwareHMM, window_spectrum, contrast

SPEC_WIN_S = 12


class GaitModule:
    def __init__(self, sig, fs, seed_mode='seed'):
        self.fs = fs
        self.seed_mode = seed_mode
        b = firwin(201, [0.5 / (fs / 2), 4.0 / (fs / 2)], pass_zero=False)
        ppg = filtfilt(b, 1, sig[:, 0])
        ppg = ppg / (ppg.std() + 1e-12)
        mag = filtfilt(b, 1, np.linalg.norm(sig[:, 1:4], axis=1))
        self.f_step, self.gate = step_frequency_track(mag, fs)
        phi = gait_phase(mag, self.f_step, fs)
        self.clean = harmonic_cancel(ppg, phi, self.gate)
        self.half = int(SPEC_WIN_S * fs // 2)
        self.hann = np.hanning(2 * self.half)
        self.hmm = GaitAwareHMM()
        self.n = len(ppg)
        self.log = {}          # window index -> (gait, hr_gait, conf, f_step_bpm)

    def hook(self, i, start, end, hr_wfpv):
        c = (start + end) // 2
        if c - self.half < 0 or c + self.half > self.n:
            self.log[i] = (False, np.nan, np.nan, np.nan)
            if self.seed_mode == 'seed':
                self.hmm.seed(hr_wfpv)
            return hr_wfpv
        gait = bool(self.gate[c])
        P = window_spectrum(self.clean, c, self.half, self.hann, self.fs)
        if gait:
            hr, conf = self.hmm.step(contrast(P), True)
            self.log[i] = (True, hr, conf, self.f_step[c] * 60)
            return hr
        if self.seed_mode == 'seed':
            self.hmm.seed(hr_wfpv)
        else:
            self.hmm.step(P, False)
        self.log[i] = (False, np.nan, np.nan, np.nan)
        return hr_wfpv


def wfpv_gait_aware(sig, fs=25, seed_mode='seed'):
    """sig: (N,4) [PPG, AccX, AccY, AccZ] contiguous, uniformly sampled.

    Returns dict with
      hr      : final estimate with WFPV v2 outlier rejection (NaN = rejected)
      hr_raw  : before outlier rejection
      t       : window centre (s from first sample, notebook convention)
      gait    : bool per window, gait module active
      conf    : HMM posterior mass within +-5 BPM (gait windows only)
      f_step  : step rate (per min) during gait
    """
    gm = GaitModule(sig, fs, seed_mode)
    hr, t, hr_raw = wfpv_v2(sig, fs, hr_hook=gm.hook)
    W = len(t)
    log = [gm.log.get(i, (False, np.nan, np.nan, np.nan)) for i in range(W)]
    return {'hr': hr, 'hr_raw': hr_raw, 't': t,
            'gait': np.array([l[0] for l in log]),
            'hr_gait': np.array([l[1] for l in log]),
            'conf': np.array([l[2] for l in log]),
            'f_step': np.array([l[3] for l in log])}
