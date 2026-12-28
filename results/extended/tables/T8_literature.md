**T8_literature.** Comparison with published results, as reported in each paper (the values of Table IV of the arXiv paper, paper_inputs/literature.csv). Published methods report every window except KID-PPG (84%); the last column gives the largest share of windows WFPV-GA can report (gate AND confidence $\geq$ t, or confidence $\geq$ t, t swept) with a mean per-subject MAE no higher than the method's.

| Dataset | Method | Family | MAE | Windows reported | WFPV-GA share at this MAE |
|---|---|---|---|---|---|
| PPG-DaLiA | WFPV-GA (ours), every window | this work | 8.91 ± 3.65 | 100% | - |
| PPG-DaLiA | WFPV-GA (ours), gate | this work | 5.81 ± 2.37 | 72% | - |
| PPG-DaLiA | WFPV-GA (ours), gate + conf >= 0.5 | this work | 5.06 ± 2.35 | 67% | - |
| PPG-DaLiA | WFPV-HMM (ours), every window | this work | 7.75 ± 2.86 | 100% | - |
| PPG-DaLiA | WFPV, published (2017) | signal processing | 10.70 ± 3.80 | 100% | 100% |
| PPG-DaLiA | SpaMaPlus (2019) | signal processing | 11.06 ± 4.80 | 100% | 100% |
| PPG-DaLiA | CurToSS (2020) | signal processing | 5.04 ± 2.81 | 100% | 67% |
| PPG-DaLiA | TAPIR (2020) | signal processing | 4.57 ± 1.44 | 100% | 59% |
| PPG-DaLiA | Crepaldi et al. (2025) | signal processing | 6.20 ± 2.00 | 100% | 76% |
| PPG-DaLiA | Deep PPG (2019) | deep learning | 7.65 ± 4.20 | 100% | 93% |
| PPG-DaLiA | MH Conv-LSTM (2021) | deep learning | 6.28 ± 3.50 | 100% | 77% |
| PPG-DaLiA | Q-PPG (2021) | deep learning | 4.36 | 100% | 55% |
| PPG-DaLiA | PULSE (2022) | deep learning | 4.03 | 100% | 47% |
| PPG-DaLiA | BeliefPPG (2023) | deep learning | 3.57 ± 1.40 | 100% | not reached |
| PPG-DaLiA | EnhancePPG (2025) | deep learning | 3.54 | 100% | not reached |
| PPG-DaLiA | KID-PPG (2024) | deep learning | 2.85 ± 1.07 | 84% | not reached |
| IEEE SPC train | WFPV-GA (ours), every window | this work | 3.20 ± 2.40 | 100% | - |
| IEEE SPC train | WFPV-GA (ours), gate | this work | 2.11 ± 1.08 | 97% | - |
| IEEE SPC train | WFPV-GA (ours), gate + conf >= 0.5 | this work | 2.05 ± 1.05 | 94% | - |
| IEEE SPC train | WFPV-HMM (ours), every window | this work | 2.21 ± 0.75 | 100% | - |
| IEEE SPC train | WFPV, published (2017) | signal processing | 1.02 | 100% | not reached |
| IEEE SPC train | SpaMaPlus (2019) | signal processing | 4.25 ± 5.90 | 100% | 99% |
| IEEE SPC train | CurToSS (2020) | signal processing | 2.20 | 100% | 96% |
| IEEE SPC train | TAPIR (2020) | signal processing | 2.50 ± 1.20 | 100% | 96% |
| IEEE SPC train | Crepaldi et al. (2025) | signal processing | 6.50 ± 3.60 | 100% | 99% |
| IEEE SPC train | Deep PPG (2019) | deep learning | 4.00 ± 5.40 | 100% | 99% |
| IEEE SPC train | BeliefPPG (2023) | deep learning | 1.75 ± 0.80 | 100% | not reached |
| IEEE SPC test | WFPV-GA (ours), every window | this work | 9.06 ± 5.81 | 100% | - |
| IEEE SPC test | WFPV-GA (ours), gate | this work | 3.06 ± 1.53 | 69% | - |
| IEEE SPC test | WFPV-GA (ours), gate + conf >= 0.5 | this work | 2.47 ± 0.70 | 63% | - |
| IEEE SPC test | WFPV-HMM (ours), every window | this work | 6.28 ± 4.53 | 100% | - |
| IEEE SPC test | WFPV, published (2017) | signal processing | 2.95 | 100% | 67% |
| IEEE SPC test | SpaMaPlus (2019) | signal processing | 12.31 ± 15.50 | 100% | 98% |
| IEEE SPC test | CurToSS (2020) | signal processing | 4.50 | 100% | 67% |
| IEEE SPC test | TAPIR (2020) | signal processing | 5.90 ± 3.50 | 100% | 74% |
| IEEE SPC test | Crepaldi et al. (2025) | signal processing | 10.80 ± 9.60 | 100% | 98% |
| IEEE SPC test | Deep PPG (2019) | deep learning | 16.51 ± 16.10 | 100% | 98% |
| IEEE SPC test | BeliefPPG (2023) | deep learning | 3.78 ± 2.20 | 100% | 67% |
