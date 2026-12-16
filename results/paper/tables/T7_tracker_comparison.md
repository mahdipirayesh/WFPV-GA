**T7_tracker_comparison.** WFPV-GA against WFPV-HMM, a probabilistic tracker on the WFPV Wiener spectrum designed on 7 PPG-DaLiA subjects. MAE (BPM), mean over subjects (share reported); [subjects where WFPV-HMM is better, Wilcoxon p].

| Cohort | WFPV-GA, every window | WFPV-HMM, every window | WFPV-GA, gate + conf | WFPV-HMM, conf >= 0.895 |
|---|---|---|---|---|
| PPG-DaLiA | 8.91 | 7.75 [11/15, p 0.041] | 5.06 (67%) | 6.02 (71%) [2/15, p 0.012] |
| IEEE SPC train | 3.20 | 2.21 [6/12, p 0.622] | 2.05 (94%) | 1.93 (93%) [5/12, p 0.470] |
| IEEE SPC test | 9.06 | 6.28 [9/10, p 0.014] | 2.47 (63%) | 3.78 (76%) [3/10, p 0.160] |
| GalaxyPPG, held-out P13-P24 | 4.88 | 7.19 [3/12, p 0.016] | 2.19 (81%) | 5.20 (79%) [0/12, p 4.9e-04] |
| PPG-DaLiA, 8 subjects not used for WFPV-HMM | 9.30 | 8.07 [5/8, p 0.461] | 5.31 (68%) | 6.03 (70%) [2/8, p 0.250] |
| GalaxyPPG treadmill, held-out | 13.19 | 27.76 [5/12, p 0.064] | 9.21 (81%) | 25.30 (76%) [5/12, p 0.129] |
