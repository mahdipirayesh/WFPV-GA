**T10_dalia_cv.** PPG-DaLiA, 3-fold subject-wise cross-validation of six WFPV-GA constants (36 settings, objective = every-window MAE on the 10 training subjects). MAE (BPM) on the held-out subjects, mean $\pm$ SD over the 15 subjects.

| Setting | Every window | Gate |
|---|---|---|
| Main setting (no tuning on DaLiA) | 9.98 ± 3.23 | 6.82 ± 2.26 (72%) |
| Main setting, HR floor 40 BPM | 9.51 ± 3.84 | 5.98 ± 2.32 (70%) |
| CV-chosen setting (each fold) | 8.91 ± 3.65 | 5.81 ± 2.37 (72%) |

fold 1: test S1 S2 S3 S8 S10 -> pre0.8_lo40_sd0.3_up2.0_dn1.5_sw12; fold 2: test S6 S7 S12 S14 S15 -> pre0.8_lo40_sd0.3_up2.0_dn1.5_sw12; fold 3: test S4 S5 S9 S11 S13 -> pre0.8_lo40_sd0.3_up2.0_dn1.5_sw12
