**Table III. WFPV-GA against the Empatica E4's own heart rate, PPG-DaLiA (15 participants).**

| Method | Rep. | MAE (BPM) | Correct | Useful |
|---|---|---|---|---|
| **WFPV-GA** | 67% | **5.06 ± 2.35** | **88%** | 60% |
| Empatica E4 own HR | 100% | 9.65 ± 3.23 | 69% | 69% |
| Empatica E4 own HR, shifted 41 s * | 100% | 8.28 ± 3.38 | 77% | 76% |
| *On the windows WFPV-GA reports:* Empatica E4 own HR | 67% | 9.14 ± 3.34 | 72% | 49% |
| *On the windows WFPV-GA reports:* Empatica E4 own HR, shifted 41 s * | 67% | 7.47 ± 3.16 | 81% | 55% |

Mean over participants (± SD for the MAE). Rep.: share of windows reported. Correct: share of reported values within 10 BPM of the ECG. Useful: share of all windows that received a value within 10 BPM of the ECG. * The shift was chosen with the reference and is an optimistic bound for the E4. On the same windows WFPV-GA had the lower MAE for 14 of 15 participants (p = 1.8e-04), 13 of 15 against the shifted E4 (p = 0.002); a higher share correct for 15 of 15 (p = 6.1e-05).
