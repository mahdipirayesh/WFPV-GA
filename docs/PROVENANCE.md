# Provenance

## Code

The algorithm files are copies of the research code that produced every reported number. Only their import
lines and module docstrings were changed:

| File | Content |
|---|---|
| `src/wfpvga/wfpv.py` | WFPV v2 core loop, pre-processing and rejection gate |
| `src/wfpvga/gait.py` | gait detector, gait phase, LMS canceller |
| `src/wfpvga/tracker.py` | emission, contrast, gait-aware HMM |
| `src/wfpvga/original.py` | the original WFPV-GA entry point `wfpv_gait_aware` |
| `src/wfpvga/datasets/galaxyppg/{data_io,alignment,ecg_reference,activity}.py` | GalaxyPPG loading, clock alignment, ECG reference, labels |

The packaged entry point is `wfpvga.algorithm.wfpv_ga`. It re-assembles the same blocks, exposes six constants
and keeps the HMM posterior so that the confidence is available every second. With the main setting it is
identical to `original.wfpv_gait_aware(sig, 25, seed_mode='free')`. This is checked in three places:
- **On PPG-DaLiA S5:** by `scripts/run_benchmarks.py dalia`, recorded in `results/run_meta_dalia.json`.
- **On IEEE SPC train recording 1:** by `scripts/run_benchmarks.py ieee`, recorded in `results/run_meta_ieee.json`.
- **On a synthetic recording:** by `tests/test_algorithm.py`.

The checks cover the estimates before and after the gate, the gait flags, and the confidence on gait windows.

**`seed_mode`.** The original entry point defaults to `seed_mode='seed'`. In that mode the HMM is re-seeded on
WFPV's estimate at every non-gait window and gives different numbers. **Every reported WFPV-GA number used
`seed_mode='free'`,** and the package uses free mode only.

## Numbers reported before this repository

`scripts/analyze.py` and `scripts/group_tables.py` check the numbers that were reported for WFPV-GA before this
repository existed. `scripts/verify.py` fails if any of them is not reproduced.

- `results/tables/replication_check.csv`: PPG-DaLiA, IEEE SPC 2015, and the WFPV-HMM and GalaxyPPG summaries.
- `results/tables/reported_galaxyppg_check.csv`: the GalaxyPPG tables of the WFPV-GA technical report, held-out
  and design subjects.

Settings behind those numbers:

- **PPG-DaLiA 5.81 ± 2.37 BPM (gate) and 8.91 (every window):** 3-fold subject-wise cross-validation of six
  constants. Every fold chose the same setting, `wfpvga.DALIA_CV`. This is not leave-one-subject-out. The main
  setting, with no tuning on PPG-DaLiA, gives 6.82 ± 2.26 and 9.98 ± 3.23.
- **IEEE SPC 2015 train 2.11 ± 1.08 and test 3.06 ± 1.53 BPM (gate), test 9.06 every window:** main setting,
  PPG = mean of the two channels, no tuning on this dataset.
- **GalaxyPPG held-out treadmill 9.4 ± 7.9 BPM (83% reported), outside the treadmill 2.1 ± 1.1:** main setting.

### Known differences

`scripts/verify.py` lists these and accepts them. Every other reported number is reproduced.

- **WFPV v2 SD on PPG-DaLiA (gate).** It was published to 1 decimal as 3.3; the run gives 3.25.
- **GalaxyPPG design subjects (P02-P12), treadmill, gate.** The report gives 4.5 ± 4.0 BPM; the run gives
  4.49 ± 4.07. Only subject P02 differs: MAE 12.69 BPM on 285 reported seconds here, 12.54 on 284 in the
  report's run. That run treated a few seconds of P02's PPG as missing that the released loader keeps. The
  report's per-subject file gives 4.47 ± 4.04, so its 4.0 is 4.04 rounded down. The other ten design
  subjects agree to 0.001 BPM. The held-out subjects (P13-P24) behind every headline number are not affected.
- **Galaxy Watch native HR of P17.** The watch's own HR series has duplicate timestamps. Re-building the
  reference from the raw files moves P17's resampled watch HR by up to 0.98 BPM on single seconds, most likely
  through the order in which tied timestamps are sorted. No WFPV-GA, WFPV v2 or WFPV-HMM number depends on it.

## Per-window outputs

The per-window outputs of this release are identical to those of the research pipeline, for every method,
second and recording of the three datasets (checked once, when the repository was made).

## Environment

The results in `results/` were produced with Python 3.14.5 and the versions in `requirements.txt`, on Linux
x86-64 (UC Davis Hive cluster). `results/run_meta_*.json` records the inputs of each run.
`results/data_checksums.sha256` records the SHA-256 of every input file.
