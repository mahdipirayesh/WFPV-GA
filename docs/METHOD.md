# Method

WFPV-GA estimates heart rate (HR) from one wrist PPG channel and a 3-axis accelerometer, once per second.
At rest and during non-rhythmic motion it is WFPV v2, a Wiener-filter and phase-vocoder estimator
after Temko (IEEE TBME 2017). While the accelerometer shows rhythmic gait (walking, jogging, running), a gait
module takes over. The gait module's tracker is a hidden Markov model (HMM). Its posterior gives a confidence
for every second, which this work uses to decide which estimates to report.

**Names.** The paper calls the WFPV path simply "WFPV". The code and the extended results call it "WFPV v2"
(`wfpv_v2`, `wfpv_nogait`, method `nogait`). In the paper, "WFPV-GA" always means the final model: the rejection
gate AND confidence >= 0.5 (`select(out)`).

Code: [`src/wfpvga/wfpv.py`](../src/wfpvga/wfpv.py) (WFPV v2, rejection gate),
[`gait.py`](../src/wfpvga/gait.py) (gait detection, gait phase, cancellation),
[`tracker.py`](../src/wfpvga/tracker.py) (emission, HMM),
[`algorithm.py`](../src/wfpvga/algorithm.py) (integration, confidence, reporting rule).

## Input and output

- **Input:** an `(N, 4)` array `[PPG, AccX, AccY, AccZ]` at 25 Hz, contiguous, with acceleration in m/s².
  Other rates are resampled to 25 Hz first; the datasets' loaders show how.
- **Output:** one row per 8 s window with a 1 s step. Window `j` covers `[j, j + 8]` s.
  - `hr_raw`: the estimate for every window.
  - `hr`: the estimate after the rejection gate, NaN where withheld.
  - `conf`: the confidence.
  - `gait`: whether the gait module was active.

## 1. WFPV v2 path

| Step | Detail |
|---|---|
| Filtering | FIR (201 taps) band-pass 0.8–4 Hz, then FIR (201 taps) 0.4–4 Hz, both zero-phase (`filtfilt`), on all four channels |
| Spectra | 8 s window, PPG z-scored, 1024-point FFT magnitude; noise spectrum = mean over the three ACC axes |
| Wiener gains | Spectra normalised to their maximum power. Gain 1 uses the mean of the last 15 PPG spectra minus the noise; gain 2 uses an exponential average (0.9 / 0.1). The filtered spectrum is the PPG magnitude times the mean of the two gains |
| Peak search | 60–180 BPM at first. Later, ±*d* BPM around the previous estimate, where *d* is the largest recent change, clipped to 5–40 |
| Phase vocoder | Refines the peak from the phase advance of that bin over 1 s; a candidate within 15 BPM replaces the spectral peak |
| Smoothing | A jump > 5 BPM is pulled toward a linear prediction from the last 6 estimates (0.8 / 0.2), then a 3-tap moving average |
| Rejection gate | An estimate is withheld if it differs from the estimate 1, 2 or 3 s earlier by more than 5, 10 or 15 BPM. Short runs (< 10 s) between withheld estimates are also withheld |

## 2. Gait module

| Step | Detail |
|---|---|
| Gait detection | Every 1 s, from an 8 s Hann spectrum of the band-passed acceleration magnitude \|acc\| (2048 points). Gait is declared when the SD of \|acc\| exceeds 0.5 m/s² and at least 30% of the 70–220 /min power lies within ±6 /min of the dominant line (the step rate) |
| Gait phase | The integral of the step frequency, corrected by 1 s complex demodulation of \|acc\| (a phase-locked loop in effect) |
| Harmonic cancellation | LMS adaptive canceller on the PPG with synthetic references cos/sin(*k*·φ), *k* = ½, 1, 3⁄2, 2, and one step size per harmonic: 0.08, 0.005, 0.02, 0.02. The arm-swing line (*k* = ½) gets a wide notch. The step rate, which heart rate often runs close to while running, gets a very narrow one. The references come from the gait phase, so a weak arm-swing line in the accelerometer does not matter. Active only during gait |
| Emission | 12 s Hann spectrum of the cleaned PPG (2048 points) on a 1 BPM grid from 40 to 220 BPM (181 states). A soft low cut at 48 BPM is applied. During gait the emission is the spectral contrast: the geometric mean of subtractive and ratio contrast against a ±15 BPM running median. Residual clutter is broadband, the heartbeat is a narrow line |
| Tracker | A causal forward HMM. Outside gait it uses a symmetric Laplace transition (scale 2 BPM/s) and a jump probability of 10⁻³. During gait it uses an asymmetric exercise prior: rises have scale 3 BPM/s, falls 0.7 BPM/s, and the jump probability is 10⁻⁵. The emission floor is 0.02 |

## 3. Integration and confidence

The gait module is a hook inside WFPV's per-window loop (`hr_hook` of `_wfpv_core`). The HMM is updated at
every window; this is the `seed_mode='free'` of the original code, and every reported number uses it.

- **During gait,** the HMM's maximum a posteriori estimate replaces WFPV's estimate and enters WFPV's history.
  When the person stops, WFPV therefore resumes from the right place.
- **Outside gait,** WFPV's estimate is the output. The HMM is updated with the raw 12 s spectrum and the symmetric
  kernel, so its posterior stays meaningful.
- **Smoothing and the gate:** WFPV's smoothing and rejection gate are then applied unchanged.
- **Confidence:** `conf[i]` is the HMM posterior mass within ±5 BPM of the reported estimate `hr_raw[i]`. It is
  the model's own probability that the true heart rate is within 5 BPM of what it reports. It is defined every
  second except the first and last 2 s of a recording, where the 12 s spectrum does not fit.

**Reporting rule (recommended):** report an estimate if it passes the rejection gate **and** `conf >= 0.5`
(`wfpvga.select`). The threshold 0.5 was fixed before any result was computed. It is the same on every dataset.

The two criteria catch different failures:
- **The gate** catches jumps.
- **The confidence** catches stable but wrong locks. A typical case is a track that settles on the second
  harmonic at rest: it is smooth, so the gate passes it, but the posterior is split between hypotheses.

## 4. Settings

| | Main setting | PPG-DaLiA CV setting |
|---|---|---|
| How chosen | Designed on GalaxyPPG P02–P12 | 3-fold subject-wise CV over 36 settings ([`scripts/tune_dalia.py`](../scripts/tune_dalia.py)); every fold chose it |
| WFPV pre-filter low cut | 0.8 Hz | 0.8 Hz |
| HR search range | 60–180 BPM | 40–180 BPM |
| Gait threshold (SD of \|acc\|) | 0.5 m/s² | 0.3 m/s² |
| Gait kernel, rise / fall | 3.0 / 0.7 BPM/s | 2.0 / 1.5 BPM/s |
| Gait spectrum window | 12 s | 12 s |

In code these are `wfpvga.MAIN` and `wfpvga.DALIA_CV`; pass a setting as `wfpv_ga(sig, **wfpvga.DALIA_CV)`.

## 5. Comparison methods

- **WFPV v2** (`wfpv_nogait`): WFPV-GA with the gait module disabled. With the main setting it is
  identical to `wfpvga.wfpv.wfpv_v2`.
- **WFPV-HMM** ([`src/wfpvga/wfpv_hmm.py`](../src/wfpvga/wfpv_hmm.py)): a single HMM over 40–200 BPM, with
  WFPV's Wiener-filtered spectrum as emission. During gait, the gait module's contrast is multiplied in.
  - Before the spectra are computed, the accelerometer is delayed by the PPG–ACC lag of each recording. The lag
    is estimated without labels, by cross-correlating moving minutes. It is about +1.3 s on the Empatica E4
    of PPG-DaLiA and about 0.1 s on the other devices.
  - Laplace transition with scale 1 BPM/s, jump probability 10⁻⁵ and emission exponent 0.5.
  - The output is the posterior mean near the mode; the confidence is the mass within ±5 BPM.
  - Its settings and its reporting threshold of 0.895 were fixed on 7 PPG-DaLiA subjects (S1 S3 S6 S9 S10 S12
    S14). It is included as the alternative probabilistic design that was considered.
- **Galaxy Watch native HR** (GalaxyPPG only): the watch's own HR, kept where `hrStatus == 1`.
- **Empatica E4 native HR** (PPG-DaLiA only): the HR the E4 computes itself, from `HR.csv`
  (`scripts/dalia_e4_native.py`; alignment in EVALUATION.md).

## 6. Causality and latency

- **Causal parts:** the HMM, the LMS canceller and the rejection gate.
- **Non-causal parts:** the band-pass filters are zero-phase, and the final 3-tap smoothing and the 12 s
  spectrum window are centred. An on-device version needs causal filters, which add a few seconds of latency.
- **Compute cost:** about 8 multiply-adds per sample for the canceller, plus one 181-state HMM step per second.
  `scripts/timing.py` measures the run time.
