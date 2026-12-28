**Table IV. WFPV-GA against published results: MAE in BPM, with the share of windows reported.**

| Method | Type | Parameters | PPG-DaLiA MAE | PPG-DaLiA rep. | IEEE SPC training MAE | IEEE SPC training rep. | IEEE SPC test MAE | IEEE SPC test rep. |
|---|---|---|---|---|---|---|---|---|
| **WFPV-GA (ours)** | SP | one setting | **5.06 ± 2.35** | 67% | **2.05 ± 1.05** | 94% | **2.47 ± 0.70** | 63% |
| WFPV, published | SP | tuned on SPC | 10.7 ± 3.8 | 100% | 1.02 | 100% | 2.95 | 100% |
| SpaMaPlus | SP | cross validated | 11.06 ± 4.8 | 100% | 4.25 ± 5.9 | 100% | 12.31 ± 15.5 | 100% |
| CurToSS | SP | tuned on data | 5.04 ± 2.81 | 100% | 2.2 | 100% | 4.5 | 100% |
| TAPIR | SP | tuned on data | 4.57 ± 1.44 | 100% | 2.5 ± 1.2 | 100% | 5.9 ± 3.5 | 100% |
| Crepaldi et al. | SP | one setting | 6.2 ± 2.0 | 100% | 6.5 ± 3.6 | 100% | 10.8 ± 9.6 | 100% |
| Deep PPG | DL | LOSO | 7.65 ± 4.2 | 100% | 4.0 ± 5.4 | 100% | 16.51 ± 16.1 | 100% |
| MH Conv-LSTM | DL | LOSO | 6.28 ± 3.5 | 100% |  |  |  |  |
| Q-PPG | DL | 4 folds | 4.36 | 100% |  |  |  |  |
| PULSE | DL | 4 folds | 4.03 | 100% |  |  |  |  |
| BeliefPPG | DL | LOSO | 3.57 ± 1.4 | 100% | 1.75 ± 0.8 | 100% | 3.78 ± 2.2 | 100% |
| EnhancePPG | DL | 4 folds | 3.54 | 100% |  |  |  |  |
| KID-PPG | DL | LOSO | 2.85 ± 1.07 | 84% |  |  |  |  |

MAE as published (mean, ± SD where available); values and sources in paper_inputs/literature.csv. SP: signal processing. DL: deep learning. LOSO: each participant left out in turn. 4 folds: fourfold cross validation across participants. Empty cells: not reported. The PPG-DaLiA value of WFPV is the public WFPV code run by Huang and Selvaraj; the other WFPV values are Temko's own. KID-PPG gives 3.70 ± 2.09 BPM on all windows.
