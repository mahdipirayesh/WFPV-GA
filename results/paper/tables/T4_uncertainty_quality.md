**T4_uncertainty_quality.** Quality of the confidence score (every window, before the gate). AURC: area under the risk-coverage curve (pooled MAE in BPM, windows ranked by confidence); E-AURC: AURC minus that of an oracle ranking by true error. AUROC: probability that a window with error $\leq$ 10 BPM is ranked above one with error $>$ 10 BPM. ECE: expected calibration error of the confidence read as P(error $\leq$ 5 BPM), 10 bins.

| Cohort | Method | AURC | E-AURC | AUROC conf (err > 10) | AUROC gate (err > 10) | Mean conf | Observed within 5 BPM | ECE |
|---|---|---|---|---|---|---|---|---|
| PPG-DaLiA | WFPV-GA | 5.00 | 3.27 | 0.793 | 0.737 | 0.74 | 0.64 | 0.145 |
| PPG-DaLiA | WFPV-HMM | 4.88 | 3.14 | 0.732 | 0.561 | 0.90 | 0.65 | 0.251 |
| IEEE SPC train | WFPV-GA | 1.75 | 0.98 | 0.824 | 0.716 | 0.95 | 0.92 | 0.029 |
| IEEE SPC train | WFPV-HMM | 1.36 | 0.63 | 0.834 | 0.558 | 0.96 | 0.94 | 0.034 |
| IEEE SPC test | WFPV-GA | 4.30 | 2.68 | 0.834 | 0.842 | 0.72 | 0.69 | 0.114 |
| IEEE SPC test | WFPV-HMM | 2.85 | 1.59 | 0.786 | 0.601 | 0.90 | 0.75 | 0.163 |
| GalaxyPPG, held-out P13-P24 | WFPV-GA | 2.33 | 1.74 | 0.855 | 0.785 | 0.82 | 0.81 | 0.044 |
| GalaxyPPG, held-out P13-P24 | WFPV-HMM | 3.41 | 2.35 | 0.821 | 0.580 | 0.93 | 0.77 | 0.153 |
