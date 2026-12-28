# Evaluation protocol

## Units

- **PPG-DaLiA and IEEE SPC:** the datasets' 8 s reference windows with a 2 s shift. Label `i` is compared with
  algorithm window `2i`, which covers the same 8 s.
- **GalaxyPPG:** seconds on the 1 Hz ECG grid, only those inside the protocol with a valid reference.

## Which estimates count

Methods that withhold estimates are scored on what they report, so every MAE comes with its coverage.

| Name | Estimates scored |
|---|---|
| Every window | `hr_raw`, all windows (coverage 100%) |
| Gate | `hr`: windows that pass WFPV v2's causal rejection gate |
| Gate + conf (recommended) | gate AND `conf >= 0.5`; the threshold was fixed before any result was computed |
| Confidence only, same coverage | the same number of windows as the gate, chosen as the most confident |
| conf ≥ 0.895 | WFPV-HMM's own rule, frozen on 7 PPG-DaLiA design subjects |
| Native | Galaxy Watch HR where the watch reports one (`hrStatus == 1`) |
| E4 native | PPG-DaLiA: the Empatica E4's own HR (`HR.csv`), every window; see below |

## The Empatica E4's own heart rate (PPG-DaLiA)

`scripts/dalia_e4_native.py` compares WFPV-GA with the HR the E4 computes itself.

- **Alignment.** `HR.csv` and `BVP.csv` in each `SX_E4.zip` share a UTC start time. The dataset's BVP is a
  slice of `BVP.csv`. The slice start is found every 5 minutes by exact matching of 10 s of BVP; a straight
  line through the matches absorbs a slow drift of at most 1.5 s per recording, seen in 5 subjects (S3, S5, S9, S10, S14)
  (`results/tables/dalia_e4_alignment.csv`).
- **Value per window.** `HR.csv` (1 Hz) is linearly interpolated at the window centre, 2i + 4 s.
- **Lag.** Empatica does not document how its HR is averaged. Its error falls as it is shifted earlier, down to
  a minimum at about 40 s (`dalia_e4_lag_sweep.csv`). The device's timestamps (no shift) are the primary
  comparison; the best shift, chosen with the reference, is reported as an optimistic bound for the E4.
- **Paired comparisons.** Every window against every window, and WFPV-GA gate + conf against the E4 on exactly
  the windows WFPV-GA reports. Per-subject MAE, subject bootstrap CI, Wilcoxon signed-rank test
  (`dalia_e4_tests.csv`, extended tables T11 and T12; Table III of the paper).

## Metrics

- **MAE (headline):** mean absolute error per subject or recording, then mean ± SD over subjects; medians are
  in the CSV files. This is the convention of the PPG-DaLiA and IEEE SPC literature.
- **Coverage:** the share of reference windows that receive an estimate, averaged over subjects.
- **Useful output:** the share of *all* reference windows that receive an estimate within 10 BPM of the
  reference. It combines accuracy and coverage in one number, and cannot be improved by withholding alone.
- **Pooled metrics** (all windows together): MAE, RMSE, Pearson r, bias and Bland–Altman 95% limits of
  agreement (`results/tables/benchmark_summary.csv`).

## Quality of the confidence

These metrics are computed on every window, before the gate (`src/wfpvga/evaluation.py`).

- **Risk–coverage curve:** windows ranked by confidence, then the pooled MAE of the *k* most confident against
  *k*/N.
  - **AURC:** the mean of the curve.
  - **E-AURC:** AURC minus the AURC of an oracle that ranks by the true error.
- **AUROC:** the probability that a window with error ≤ *t* BPM gets a higher confidence than one with
  error > *t*, for *t* = 5, 10, 20. The same is computed for the gate (a binary score), for comparison.
- **Calibration:** the confidence read as P(|error| ≤ 5 BPM). The reliability diagram has 10 equal-width bins,
  and the expected calibration error (ECE) is weighted by bin size.

## Statistics

- **Paired comparisons:** per subject or recording, with the two-sided Wilcoxon signed-rank test, plus the
  number of subjects that improve.
- **Multiple cohorts:** the four cohort-level tests of "gate + conf vs gate" are Holm-adjusted.
- **Uncertainty:** 95% CIs of mean MAE and of mean paired differences come from a percentile bootstrap over
  subjects (10,000 resamples, fixed seed).

## What was tuned on what

| Component | Tuned on | Evaluated on |
|---|---|---|
| WFPV-GA main setting | GalaxyPPG P02–P12 | GalaxyPPG P13–P24 (headline), IEEE SPC (never tuned), PPG-DaLiA (as a "main setting" row) |
| WFPV-GA PPG-DaLiA setting | PPG-DaLiA, 3-fold subject-wise CV (each subject scored by a fold that did not see it) | PPG-DaLiA |
| Reporting threshold `conf ≥ 0.5` | nothing (fixed a priori) | all cohorts |
| WFPV-HMM and its threshold 0.895 | PPG-DaLiA S1 S3 S6 S9 S10 S12 S14 | all cohorts; DaLiA held-out 8 reported separately |

The WFPV-HMM design subjects overlap the CV folds. WFPV-HMM's PPG-DaLiA numbers over all 15 subjects are
therefore partly in-sample. Its fair PPG-DaLiA comparison is the 8 held-out subjects.
