# Datasets and preprocessing

All three datasets are public under CC BY 4.0. `scripts/download_data.sh` fetches them, and `data/README.md`
shows the folder layout.

`expected/data_checksums.sha256` lists the SHA-256 of every input file used for the published results.
`scripts/prepare_data.py checksums` compares your copy against it.

## PPG-DaLiA

- **Source:** Reiss et al., *Sensors* 19(14):3079, 2019. UCI id 495, doi:10.24432/C53890.
- **Recordings:** 15 subjects, about 2.5 h each.
- **Activities:** sitting, ascending and descending stairs, table soccer, cycling, driving, lunch break, walking,
  working, plus transient periods. There is no treadmill.
- **Signals used:** Empatica E4 wrist BVP (64 Hz) and ACC (32 Hz, in 1/64 g). The E4's own heart rate
  (`HR.csv` in `SX_E4.zip`, 1 Hz) is used only as a comparison method (EVALUATION.md).
- **Reference:** ECG heart rate on 8 s windows with a 2 s shift, as provided.
- **Preprocessing:**
  - The pickles are read with a restricted unpickler that can only rebuild numpy arrays.
  - BVP is resampled 64 → 25 Hz and ACC 32 → 25 Hz (`scipy.signal.resample_poly`). ACC is converted to m/s².
  - Label `i` covers `[2i, 2i + 8]` s and is compared with algorithm window `j = 2i`.
  - The activity of a label is the activity code at its centre, `2i + 4` s.
- **Protocol:** 3-fold subject-wise CV for the WFPV-GA setting. The folds come from
  `np.random.RandomState(0).permutation(S1..S15)`, split as `[k::3]`:
  - S1 S2 S3 S8 S10
  - S6 S7 S12 S14 S15
  - S4 S5 S9 S11 S13

  Every subject is scored with a setting chosen on the other ten. The main setting, with no tuning on PPG-DaLiA,
  is reported alongside.
- **Device lag:** the E4's PPG lags its accelerometer by about 1.3 s. WFPV-GA does not correct this.
  WFPV-HMM estimates the lag without labels and corrects it.

## IEEE Signal Processing Cup 2015

- **Source:** Zhang et al., *IEEE TBME* 2015, distributed as "IEEEPPG" in the Monash time-series extrinsic
  regression archive (Tan et al. 2021), doi:10.5281/zenodo.3902710.
- **Format:** each `.ts` row is one 8 s window with 5 channels at 125 Hz (PPG1, PPG2, AccX, AccY, AccZ in g) and
  its ECG heart rate. Consecutive windows overlap by 6 s.
- **Recordings:** `scripts/run_benchmarks.py` stitches the windows back into continuous recordings.
  - **Train:** 1,768 windows → 12 recordings of the treadmill walk / run protocol.
  - **Test:** 1,328 windows → 10 recordings, the competition's test set, which includes forearm and upper-arm
    exercise.

  A recording breaks wherever a window does not continue the previous one; the stitched recordings have the
  lengths of the original recordings.
- **Preprocessing:** PPG is the mean of the two channels; all channels are resampled 125 → 25 Hz and ACC is
  converted to m/s².
- **Protocol:** no tuning on this dataset. The main setting is used on both splits. The CV setting chosen on
  PPG-DaLiA is also reported as a transfer check.

## GalaxyPPG

- **Source:** Park, Zheng and Lee, *Scientific Data* 12:892, 2025, doi:10.5281/zenodo.14635823.
- **Subjects:** 24 participants. P01 has no watch data, so 23 are used.
- **Protocol:** about 1 h:
  - rest, meditation, and stress or cognitive tasks (TSST, SSST, reading);
  - typing and standing;
  - treadmill walking (4–6 km/h), jogging (6–8 km/h) and running (8–10 km/h).
- **Signals used:** Galaxy Watch 5 PPG (green, 25 Hz) and ACC (25 Hz, m/s²).
- **Reference:** Polar H10 chest ECG, about 130 Hz.
- **Watch signal:** PPG rows with a non-zero status are treated as missing. Gaps longer than 0.5 s split the
  recording into segments, and each segment is put on an exact 25 Hz grid.
- **Clock alignment:** the Polar clock is the phone's UTC+9 time; 9 h is removed. A remaining offset of a few
  seconds is estimated by cross-correlating chest and wrist motion envelopes.
- **ECG reference:** NeuroKit2 R-peaks on the whole recording, with artifact correction. RR intervals are kept
  if they are 0.27–2.0 s and within 30% of the local median. HR is 60 / mean RR over a centred 8 s window, on
  a 1 Hz grid.
- **Evaluated seconds:** in-protocol seconds where the ECG HR exists and agrees with the Polar device's own HR
  to within 15 BPM.
- **Matching estimates to the grid:** estimates are put on the grid by linear interpolation that never bridges
  gaps longer than 1.5 s.
- **Protocol:** WFPV-GA was designed on P02–P12. P13–P24 were held out and are the headline cohort. Numbers on
  all 23 subjects are reported as secondary results.
- **Reference caveat:** in 8 of 69 treadmill sessions the ECG HR and the Polar device HR disagree by
  14–47 BPM on average. The worst cases are the running sessions of P15, P19 and P22. The 15 BPM rule removes
  the worst seconds, but the treadmill reference is less certain than the rest of the protocol.

`src/wfpvga/datasets/galaxyppg/` keeps the original loading, alignment and reference code unchanged.
`scripts/prepare_data.py galaxy` writes the 1 Hz reference to `cache/galaxyppg/` and needs `neurokit2`; the
published numbers used version 0.3.0.
