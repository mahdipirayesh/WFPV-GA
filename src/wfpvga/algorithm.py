"""
WFPV-GA: gait-aware WFPV with a per-second confidence score.

    wfpv_ga(sig)  ->  dict(t, hr, hr_raw, gait, conf, conf_map, post_sd, hmm_hr)

`sig` is an (N, 4) array [PPG, AccX, AccY, AccZ] sampled at 25 Hz, contiguous, with the
accelerometer in m/s^2 (the gait detector's 0.5 m/s^2 threshold assumes SI units).
One estimate is produced per second (8 s windows, 1 s step; window j covers [j, j + 8] s).

Outputs
  hr_raw   heart rate (BPM) for every window, before the rejection gate
  hr       hr_raw with WFPV v2's causal rejection gate applied (NaN = withheld)
  gait     True where the gait module produced the estimate
  conf     posterior probability mass of the gait-aware HMM within +-5 BPM of hr_raw:
           the model's own probability that the true heart rate is within 5 BPM of what it
           reports. Available every second (NaN only where the 12 s spectrum window does not fit,
           i.e. the first and last 2 s of a recording).
  conf_map the same mass around the HMM's own arg-max (the definition used during design)
  post_sd  posterior standard deviation (BPM)
  hmm_hr   arg-max of the HMM posterior

The algorithm is WFPV v2 (`wfpvga.wfpv`) with a gait module hooked into its per-window loop
(gait detection, gait-phase-locked LMS harmonic cancellation, spectral-contrast emission and
an HMM with an asymmetric exercise prior; `wfpvga.gait`, `wfpvga.tracker`). The HMM runs in
'free' mode: it is updated at every window, with the contrast emission and the exercise kernel
during gait (its arg-max is then the output) and with the raw 12 s spectrum and a symmetric
kernel outside gait (WFPV's estimate is then the output). With the default settings the
estimates are identical to `wfpvga.original.wfpv_gait_aware(sig, 25, seed_mode='free')`,
the configuration behind every reported number (tests/test_algorithm.py).

Six constants are exposed so that the subject-wise cross-validated setting used on PPG-DaLiA
can be expressed:
  pre_lo    low cut (Hz) of WFPV v2's FIR pre-filter
  hr_lo     lower end of WFPV's BPM search range
  gait_sd   SD threshold of |acc| (m/s^2) for gait detection
  hmm_up    gait transition kernel, rise scale (BPM per second)
  hmm_down  gait transition kernel, fall scale (BPM per second)
  spec_win  gait-tracker spectrum window (s)
"""
import numpy as np
from scipy.signal import firwin, filtfilt

from .wfpv import _wfpv_core, detect_outliers_exact, wfpv_v2
from .gait import step_frequency_track, gait_phase, harmonic_cancel
from .tracker import GRID, GaitAwareHMM, window_spectrum, contrast

FS = 25              # operating rate (Hz)
HR_HI = 180          # upper end of WFPV's search range

# Main setting: designed on GalaxyPPG P02-P12 and used unchanged on every other cohort.
MAIN = dict(pre_lo=0.8, hr_lo=60, gait_sd=0.5, hmm_up=3.0, hmm_down=0.7, spec_win=12)
# Setting chosen by 3-fold subject-wise cross-validation on PPG-DaLiA (every fold chose it).
DALIA_CV = dict(pre_lo=0.8, hr_lo=40, gait_sd=0.3, hmm_up=2.0, hmm_down=1.5, spec_win=12)


def cfg_id(c):
    return (f"pre{c['pre_lo']}_lo{c['hr_lo']}_sd{c['gait_sd']}_up{c['hmm_up']}"
            f"_dn{c['hmm_down']}_sw{c['spec_win']}")


class GaitModuleCfg:
    """The gait module, seed_mode='free', constants exposed, posterior kept.

    The posterior after each HMM update is stored; the original code computed it too but
    discarded it outside gait.
    """

    def __init__(self, sig, fs, gait_sd, hmm_up, hmm_down, spec_win, keep_posterior=True):
        self.fs = fs
        b = firwin(201, [0.5 / (fs / 2), 4.0 / (fs / 2)], pass_zero=False)
        ppg = filtfilt(b, 1, sig[:, 0])
        ppg = ppg / (ppg.std() + 1e-12)
        mag = filtfilt(b, 1, np.linalg.norm(sig[:, 1:4], axis=1))
        self.f_step, self.gate = step_frequency_track(mag, fs, min_sd=gait_sd)
        phi = gait_phase(mag, self.f_step, fs)
        self.clean = harmonic_cancel(ppg, phi, self.gate)
        self.half = int(spec_win * fs // 2)
        self.hann = np.hanning(2 * self.half)
        self.hmm = GaitAwareHMM(up=hmm_up, down=hmm_down)
        self.n = len(ppg)
        self.keep = keep_posterior
        self.gait, self.post = {}, {}

    def hook(self, i, start, end, hr_wfpv):
        c = (start + end) // 2
        if c - self.half < 0 or c + self.half > self.n:        # 12 s spectrum window does not fit
            self.gait[i] = False
            return hr_wfpv
        gait = bool(self.gate[c])
        P = window_spectrum(self.clean, c, self.half, self.hann, self.fs)
        self.gait[i] = gait
        if gait:
            hr = self.hmm.step(contrast(P), True)[0]
        else:
            self.hmm.step(P, False)
            hr = hr_wfpv
        if self.keep:
            self.post[i] = self.hmm.b.astype(np.float32)
        return hr


def posterior_scores(post, hr_raw):
    """Per window: conf = posterior mass within +-5 BPM of the REPORTED estimate (after WFPV's
    smoothing), conf_map = mass within +-5 BPM of the HMM's own arg-max, post_sd = posterior SD
    (BPM), hmm_hr = HMM arg-max. NaN where no posterior exists."""
    W = len(hr_raw)
    out = {k: np.full(W, np.nan) for k in ('conf', 'conf_map', 'post_sd', 'hmm_hr')}
    for i, b in post.items():
        if i >= W:
            continue
        b = b.astype(float)
        k = int(np.argmin(np.abs(GRID - hr_raw[i])))
        k0 = int(np.argmax(b))
        mu = float((b * GRID).sum())
        out['conf'][i] = b[max(0, k - 5):k + 6].sum()
        out['conf_map'][i] = b[max(0, k0 - 5):k0 + 6].sum()
        out['post_sd'][i] = np.sqrt((b * (GRID - mu) ** 2).sum())
        out['hmm_hr'][i] = GRID[k0]
    return out


def _prefilter(sig, fs, pre_lo):
    """WFPV v2 preprocessing: FIR(201) pre_lo-4 Hz, then FIR(201) 0.4-4 Hz."""
    nyq = fs / 2
    b = firwin(201, [pre_lo / nyq, 4.0 / nyq], pass_zero=False)
    sig_p = np.column_stack([filtfilt(b, 1, sig[:, k]) for k in range(4)])
    b = firwin(201, [0.4 / nyq, 4.0 / nyq], pass_zero=False)
    return filtfilt(b, 1, sig_p[:, 0]), np.column_stack([filtfilt(b, 1, sig_p[:, 1 + k]) for k in range(3)])


def wfpv_ga(sig, fs=FS, keep_posterior=True, **cfg):
    """WFPV-GA. sig: (N, 4) [PPG, ACC xyz in m/s^2] at 25 Hz. cfg overrides MAIN.
    Returns dict t, hr (rejection gate applied, NaN = withheld), hr_raw, gait, conf, conf_map,
    post_sd, hmm_hr. Needs at least 604 samples (filtfilt padding of the 201-tap FIR)."""
    c = {**MAIN, **cfg}
    ppg_f, acc_f = _prefilter(sig, fs, c['pre_lo'])
    gm = GaitModuleCfg(sig, fs, c['gait_sd'], c['hmm_up'], c['hmm_down'], c['spec_win'], keep_posterior)
    hr_raw, t = _wfpv_core(ppg_f, acc_f, fs, hr_range=(c['hr_lo'], HR_HI), n_fft=1024, hr_hook=gm.hook)
    W = len(t)
    out = {'t': t, 'hr': detect_outliers_exact(hr_raw), 'hr_raw': hr_raw,
           'gait': np.array([gm.gait.get(i, False) for i in range(W)])}
    out.update(posterior_scores(gm.post, hr_raw))
    return out


def wfpv_nogait(sig, fs=FS, pre_lo=0.8, hr_lo=60, **_):
    """WFPV v2 alone (gait module disabled). With defaults identical to wfpvga.wfpv.wfpv_v2."""
    ppg_f, acc_f = _prefilter(sig, fs, pre_lo)
    hr_raw, t = _wfpv_core(ppg_f, acc_f, fs, hr_range=(hr_lo, HR_HI), n_fft=1024)
    return {'t': t, 'hr': detect_outliers_exact(hr_raw), 'hr_raw': hr_raw}


def select(out, tau=0.5):
    """The recommended reporting rule: rejection gate AND confidence >= tau (tau fixed at 0.5
    before any result was seen). Returns hr with withheld windows set to NaN."""
    keep = ~np.isnan(out['hr']) & (np.nan_to_num(out['conf'], nan=-1.0) >= tau)
    return np.where(keep, out['hr'], np.nan)


def _same(a, b):
    return bool(np.array_equal(a, b, equal_nan=True))


def check_identical(sig25):
    """wfpv_ga(MAIN) must equal the original wfpv_gait_aware(seed_mode='free'), and wfpv_nogait the
    original wfpv_v2: same estimates, same rejections, same gait flags, same conf on gait windows."""
    from .original import wfpv_gait_aware
    a = wfpv_gait_aware(sig25, FS, seed_mode='free')
    b = wfpv_ga(sig25)
    g = a['gait']
    hr2, _, raw2 = wfpv_v2(sig25, FS)
    c = wfpv_nogait(sig25)
    return {'ga_hr_raw_identical': _same(a['hr_raw'], b['hr_raw']),
            'ga_hr_gated_identical': _same(a['hr'], b['hr']),
            'ga_gait_flags_identical': _same(a['gait'], b['gait']),
            'ga_conf_on_gait_windows_identical': bool(np.allclose(a['conf'][g], b['conf_map'][g], atol=1e-6)),
            'nogait_identical_to_wfpv_v2': _same(raw2, c['hr_raw']) and _same(hr2, c['hr'])}
