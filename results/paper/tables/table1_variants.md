**Table I. The final model and its variants: MAE in BPM, mean ± SD over participants, with the share of windows reported in parentheses.**

| Variant | Gait module | Rejection | GalaxyPPG test (12) | PPG-DaLiA (15) | IEEE SPC training (12) | IEEE SPC test (10) |
|---|---|---|---|---|---|---|
| WFPV | no | none | 7.64 ± 3.88 (100%) | 11.32 ± 4.42 (100%) | 1.59 ± 1.27 (100%) | 8.16 ± 8.93 (100%) |
| WFPV | no | gate | 5.84 ± 3.18 (87%) | 7.97 ± 3.25 (69%) | 1.49 ± 1.15 (99%) | 6.98 ± 8.49 (84%) |
| WFPV-HMM | single HMM | none | 7.19 ± 4.74 (100%) | 7.75 ± 2.86 (100%) | 2.21 ± 0.75 (100%) | 6.28 ± 4.53 (100%) |
| WFPV-HMM | single HMM | confidence ≥ 0.895 | 5.20 ± 3.91 (79%) | 6.02 ± 2.72 (71%) | 1.93 ± 0.49 (93%) | 3.78 ± 2.69 (76%) |
| WFPV-GA | yes | none | 4.88 ± 2.79 (100%) | 8.91 ± 3.65 (100%) | 3.20 ± 2.40 (100%) | 9.06 ± 5.81 (100%) |
| WFPV-GA | yes | gate | 2.68 ± 1.45 (86%) | 5.81 ± 2.37 (72%) | 2.11 ± 1.08 (97%) | 3.06 ± 1.53 (69%) |
| **WFPV-GA, final model** | **yes** | **gate and confidence ≥ 0.5** | **2.19 ± 1.10 (81%)** | **5.06 ± 2.35 (67%)** | **2.05 ± 1.05 (94%)** | **2.47 ± 0.70 (63%)** |

Gate: the WFPV rejection gate. Confidence: posterior confidence of at least 0.5 for WFPV-GA and at least 0.895 for WFPV-HMM (designed on seven of the 15 PPG-DaLiA participants). On PPG-DaLiA, WFPV-GA uses the setting chosen by cross validation (with the main setting, the final model gives 5.02 ± 2.23 BPM at 63%); everywhere else it uses the main setting designed on GalaxyPPG P02 to P12.
