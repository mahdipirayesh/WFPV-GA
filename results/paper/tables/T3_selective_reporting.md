**T3_selective_reporting.** Adding the confidence to the rejection gate. MAE (BPM) mean $\pm$ SD over subjects (share reported). Confidence only: the same share of windows chosen by confidence alone [subjects better than the gate]. Change: mean per-subject MAE change vs the gate with a subject bootstrap 95\% CI; p: two-sided Wilcoxon signed-rank, Holm-adjusted over the four cohorts. Useful output: share of all windows reported within 10 BPM of the reference.

| Cohort | Gate | Confidence only, same coverage | Gate + conf >= 0.5 | Change vs gate [95% CI] | Subjects better | p (Holm) | Useful output, gate -> gate + conf |
|---|---|---|---|---|---|---|---|
| PPG-DaLiA | 5.81 ± 2.37 (72%) | 5.95 ± 2.94 (72%) [6/15] | 5.06 ± 2.35 (67%) | -0.74 [-1.13, -0.42] | 15/15 | 6.1e-05 (2.4e-04) | 63.6% -> 60.3% |
| IEEE SPC train | 2.11 ± 1.08 (97%) | 2.58 ± 1.72 (97%) [2/12] | 2.05 ± 1.05 (94%) | -0.07 [-0.12, -0.02] | 8/12 | 0.052 (0.104) | 94.4% -> 92.1% |
| IEEE SPC test | 3.06 ± 1.53 (69%) | 5.24 ± 3.56 (68%) [3/10] | 2.47 ± 0.70 (63%) | -0.60 [-1.51, -0.01] | 6/10 | 0.193 (0.193) | 65.6% -> 60.7% |
| GalaxyPPG, held-out P13-P24 | 2.68 ± 1.45 (86%) | 3.12 ± 1.82 (86%) [1/12] | 2.19 ± 1.10 (81%) | -0.49 [-0.75, -0.28] | 12/12 | 4.9e-04 (0.001) | 81.7% -> 78.4% |

The threshold 0.5 was fixed before any result was computed and is the same on every cohort.
