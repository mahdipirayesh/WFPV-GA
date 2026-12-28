**T11_dalia_e4.** PPG-DaLiA: WFPV-GA against the heart rate the Empatica E4 computes itself (HR.csv), on the same 8 s ECG windows. MAE (BPM) mean $\pm$ SD and median over the 15 subjects; Within 10 BPM: share of all windows reported within 10 BPM of ECG. Change: mean per-subject MAE difference to the E4 row the method is compared with (negative = lower error than the E4), subject bootstrap 95\% CI, subjects with lower MAE than the E4, two-sided Wilcoxon signed-rank p.

| Method | MAE | Median | Reported | Within 10 BPM | Change vs E4 [95% CI]; better; p |
|---|---|---|---|---|---|
| Empatica E4 HR, device timestamps | 9.65 ± 3.23 | 8.52 | 100% | 69% | - |
| Empatica E4 HR, best shift (+41 s) * | 8.28 ± 3.38 | 7.35 | 100% | 76% | - |
| WFPV v2, every window | 11.32 ± 4.42 | 10.27 | 100% | 71% | +1.67 [+0.56, +2.71]; 4/15; p 0.012 |
| WFPV-GA, main setting, every window | 9.98 ± 3.23 | 9.09 | 100% | 73% | +0.32 [-1.10, +1.68]; 5/15; p 0.639 |
| WFPV-GA, every window | 8.91 ± 3.65 | 8.59 | 100% | 76% | -0.75 [-2.07, +0.55]; 8/15; p 0.389 (vs best shift: +0.62; 5/15; p 0.303) |
| WFPV-HMM, every window | 7.75 ± 2.86 | 7.54 | 100% | 80% | -1.90 [-3.51, -0.38]; 11/15; p 0.022 |
| Empatica E4 HR, device timestamps, same windows as next row | 9.14 ± 3.34 | 8.14 | 67% | 49% | - |
| Empatica E4 HR, best shift *, same windows as next row | 7.47 ± 3.16 | 6.64 | 67% | 55% | - |
| WFPV-GA, gate + conf >= 0.5 | 5.06 ± 2.35 | 3.99 | 67% | 60% | -4.07 [-5.77, -2.59]; 14/15; p 1.8e-04 (vs best shift: -2.41; 13/15; p 0.002) |

E4 HR is placed on the PPG-DaLiA time axis by matching its raw BVP sample for sample to the dataset BVP; each window takes the E4 value at its centre. * The E4 output lags the ECG: its error is lowest when it is shifted 41 s earlier, a shift chosen with the reference and therefore an optimistic bound for the E4. WFPV-GA uses the PPG-DaLiA CV setting unless marked main setting.
