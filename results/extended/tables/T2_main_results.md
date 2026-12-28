**T2_main_results.** Heart-rate error (BPM) per cohort: mean $\pm$ SD over subjects of the per-subject MAE; share of reference windows reported in parentheses. Gate = WFPV v2 causal rejection gate; gate + conf = gate AND confidence $\geq$ 0.5. Every-window columns report 100\%.

| Cohort | WFPV v2, every window | WFPV v2, gate | WFPV-GA, every window | WFPV-GA, gate | WFPV-GA, gate + conf | WFPV-HMM, every window |
|---|---|---|---|---|---|---|
| PPG-DaLiA | 11.32 ± 4.42 | 7.97 ± 3.25 (69%) | 8.91 ± 3.65 | 5.81 ± 2.37 (72%) | 5.06 ± 2.35 (67%) | 7.75 ± 2.86 |
| IEEE SPC train | 1.59 ± 1.27 | 1.49 ± 1.15 (99%) | 3.20 ± 2.40 | 2.11 ± 1.08 (97%) | 2.05 ± 1.05 (94%) | 2.21 ± 0.75 |
| IEEE SPC test | 8.16 ± 8.93 | 6.98 ± 8.49 (84%) | 9.06 ± 5.81 | 3.06 ± 1.53 (69%) | 2.47 ± 0.70 (63%) | 6.28 ± 4.53 |
| GalaxyPPG, held-out P13-P24 | 7.64 ± 3.88 | 5.84 ± 3.18 (87%) | 4.88 ± 2.79 | 2.68 ± 1.45 (86%) | 2.19 ± 1.10 (81%) | 7.19 ± 4.74 |
| PPG-DaLiA, main setting | 11.32 ± 4.42 | 7.97 ± 3.25 (69%) | 9.98 ± 3.23 | 6.82 ± 2.26 (72%) | 5.02 ± 2.23 (63%) | 7.75 ± 2.86 |
| GalaxyPPG, all 23 | 7.43 ± 3.61 | 5.94 ± 3.24 (88%) | 4.32 ± 2.38 | 2.57 ± 1.29 (88%) | 2.02 ± 0.93 (82%) | 6.52 ± 3.81 |

PPG-DaLiA: WFPV-GA setting chosen by 3-fold subject-wise CV (each subject scored with a setting not tuned on it). IEEE SPC and GalaxyPPG: main setting, designed on GalaxyPPG P02-P12. WFPV v2 is WFPV-GA with the gait module disabled. WFPV-HMM: alternative probabilistic tracker (Sec. ...).
