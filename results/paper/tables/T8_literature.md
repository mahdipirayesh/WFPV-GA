**T8_literature.** Comparison with published results. Literature values are transcribed from the thesis-proposal slides and must be checked against each paper (protocol, subject split, averaging). Published methods report every window; the last column gives the largest share of windows WFPV-GA can report (gate AND confidence $\geq$ t, or confidence $\geq$ t, t swept) with a mean per-subject MAE no higher than the method's.

| Dataset | Method | Family | MAE | Windows reported | WFPV-GA share at this MAE |
|---|---|---|---|---|---|
| PPG-DaLiA | WFPV-GA (ours), every window | this work | 8.91 ± 3.65 | 100% | - |
| PPG-DaLiA | WFPV-GA (ours), gate | this work | 5.81 ± 2.37 | 72% | - |
| PPG-DaLiA | WFPV-GA (ours), gate + conf >= 0.5 | this work | 5.06 ± 2.35 | 67% | - |
| PPG-DaLiA | WFPV-HMM (ours), every window | this work | 7.75 ± 2.86 | 100% | - |
| PPG-DaLiA | TAPIR (2020) | signal processing | 7.57 ± 1.44 | all (assumed) | 92% |
| PPG-DaLiA | CurToSS (2020) | signal processing | 5.04 ± 2.80 | all (assumed) | 67% |
| PPG-DaLiA | SpaMa (2016) | signal processing | 15.56 ± 7.50 | all (assumed) | 100% |
| PPG-DaLiA | Schaeck et al. (2017) | signal processing | 20.45 ± 7.10 | all (assumed) | 100% |
| PPG-DaLiA | WFPV (Temko) (2017) | signal processing | 11.00 | all (assumed) | 100% |
| PPG-DaLiA | KID-PPG (2024) | deep learning | 2.85 ± 1.07 | all (assumed) | not reached |
| PPG-DaLiA | EnhancePPG (2024) | deep learning | 3.54 | all (assumed) | not reached |
| PPG-DaLiA | BeliefPPG (2023) | deep learning | 3.57 ± 1.40 | all (assumed) | not reached |
| PPG-DaLiA | KID-PPG (adaptive + attention) (2024) | deep learning | 3.70 ± 2.09 | all (assumed) | not reached |
| PPG-DaLiA | Q-PPG / TEMPONet (2021) | deep learning | 4.36 | all (assumed) | 55% |
| PPG-DaLiA | MH Conv-LSTM (2021) | deep learning | 6.28 ± 3.50 | all (assumed) | 77% |
| PPG-DaLiA | Deep PPG (2019) | deep learning | 7.65 ± 4.20 | all (assumed) | 93% |
| IEEE SPC train | WFPV-GA (ours), every window | this work | 3.20 ± 2.40 | 100% | - |
| IEEE SPC train | WFPV-GA (ours), gate | this work | 2.11 ± 1.08 | 97% | - |
| IEEE SPC train | WFPV-GA (ours), gate + conf >= 0.5 | this work | 2.05 ± 1.05 | 94% | - |
| IEEE SPC train | WFPV-HMM (ours), every window | this work | 2.21 ± 0.75 | 100% | - |
| IEEE SPC train | CurToSS (2020) | signal processing | 2.20 | all (assumed) | 96% |
| IEEE SPC train | TAPIR (2020) | signal processing | 2.50 ± 1.20 | all (assumed) | 96% |
| IEEE SPC train | BeliefPPG (2023) | deep learning | 1.75 ± 0.80 | all (assumed) | not reached |
| IEEE SPC train | Deep PPG (2019) | deep learning | 4.00 ± 5.40 | all (assumed) | 99% |
| IEEE SPC test | WFPV-GA (ours), every window | this work | 9.06 ± 5.81 | 100% | - |
| IEEE SPC test | WFPV-GA (ours), gate | this work | 3.06 ± 1.53 | 69% | - |
| IEEE SPC test | WFPV-GA (ours), gate + conf >= 0.5 | this work | 2.47 ± 0.70 | 63% | - |
| IEEE SPC test | WFPV-HMM (ours), every window | this work | 6.28 ± 4.53 | 100% | - |
| IEEE SPC test | CurToSS (2020) | signal processing | 4.50 | all (assumed) | 67% |
| IEEE SPC test | TAPIR (2020) | signal processing | 5.90 ± 3.50 | all (assumed) | 74% |
| IEEE SPC test | WFPV (Temko) (2017) | signal processing | 2.00 | all (assumed) | 50% |
| IEEE SPC test | BeliefPPG (2023) | deep learning | 3.78 ± 2.20 | all (assumed) | 67% |
| IEEE SPC test | Deep PPG (2019) | deep learning | 16.51 ± 16.10 | all (assumed) | 98% |
