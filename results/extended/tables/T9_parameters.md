**T9_parameters.** Parameters of WFPV-GA. The main setting was designed on GalaxyPPG P02-P12; the PPG-DaLiA setting was chosen by 3-fold subject-wise cross-validation over 36 settings (all folds chose it).

| Stage | Parameter | Main setting | PPG-DaLiA CV setting |
|---|---|---|---|
| WFPV path | pre-filter; band-pass | FIR(201) 0.8-4 Hz; FIR(201) 0.4-4 Hz | same |
| WFPV path | window / step; FFT; spectral history | 8 s / 1 s; 1024; 15 windows | same |
| WFPV path | HR search range | 60-180 BPM | 40-180 BPM |
| Rejection gate | max change over 1 / 2 / 3 s | 5 / 10 / 15 BPM | same |
| Gait detection | window; cadence band; |acc| SD threshold; line concentration | 8 s; 70-220 /min; 0.5 m/s^2; 30% within 6 /min | SD threshold 0.3 m/s^2 |
| Gait phase | demodulation smoothing | 1 s | same |
| Cancellation | harmonics of the step phase; LMS rates | 1/2, 1, 3/2, 2; 0.08, 0.005, 0.02, 0.02 | same |
| Contrast emission | window; FFT; grid; low cut; neighbourhood | 12 s Hann; 2048; 40-220 BPM by 1; 48 BPM; +-15 BPM | same |
| Tracker (HMM) | symmetric scale; gait rise / fall scales | 2; 3 / 0.7 BPM per s | gait rise / fall 2.0 / 1.5 |
| Tracker (HMM) | jump probability (rest / gait); emission floor | 1e-3 / 1e-5; 0.02 | same |
| Confidence | definition; reporting threshold | posterior mass within +-5 BPM of the output; 0.5 | same |
