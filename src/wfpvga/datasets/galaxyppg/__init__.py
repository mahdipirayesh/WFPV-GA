"""GalaxyPPG (Park et al., Sci. Data 2025; Zenodo 10.5281/zenodo.14635823, CC BY 4.0).

Galaxy Watch 5 PPG + ACC at 25 Hz, Polar H10 chest ECG at ~130 Hz, protocol events.
`reference.build` puts the ECG heart rate, the Polar device HR, the watch's own HR and the
protocol labels on one 1 Hz grid on the watch clock. P01 has no watch data; P02-P12 were the
design subjects of WFPV-GA, P13-P24 were held out.
"""
DEV = [f'P{i:02d}' for i in range(2, 13)]
TEST = [f'P{i:02d}' for i in range(13, 25)]
