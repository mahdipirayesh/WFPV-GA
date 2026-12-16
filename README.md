# WFPV-GA: gait-aware wrist-PPG heart rate with a per-second confidence

WFPV-GA estimates heart rate once per second from a wrist photoplethysmogram (PPG) and a 3-axis
accelerometer. At rest it is WFPV v2, a Wiener-filter and phase-vocoder estimator. During walking, jogging
and running a gait module takes over: it cancels the step-locked motion artefact and tracks the heart rate
with a hidden Markov model (HMM). The HMM posterior gives a confidence for every second. Reporting only the
seconds that pass WFPV's rejection gate **and** have confidence ≥ 0.5 lowers the mean error on every dataset
tested, significantly on two of the four.

This repository holds the algorithm, the evaluation on three public datasets, every per-window output, and
the scripts that rebuild every table and figure from the raw data. `scripts/verify.py` checks a fresh run
against the published numbers.

## Results at a glance

MAE in BPM: mean ± SD over subjects of the per-subject MAE against ECG. The share of windows reported is in
parentheses; "every window" columns report 100%.

| Cohort | WFPV v2, gate | WFPV-GA, every window | WFPV-GA, gate | **WFPV-GA, gate + conf ≥ 0.5** | WFPV-HMM, every window |
|---|---|---|---|---|---|
| PPG-DaLiA (15 subjects) ¹ | 7.97 ± 3.25 (69%) | 8.91 ± 3.65 | 5.81 ± 2.37 (72%) | **5.06 ± 2.35 (67%)** | 7.75 ± 2.86 |
| IEEE SPC 2015 train (12) | 1.49 ± 1.15 (99%) | 3.20 ± 2.40 | 2.11 ± 1.08 (97%) | **2.05 ± 1.05 (94%)** | 2.21 ± 0.75 |
| IEEE SPC 2015 test (10) | 6.98 ± 8.49 (84%) | 9.06 ± 5.81 | 3.06 ± 1.53 (69%) | **2.47 ± 0.70 (63%)** | 6.28 ± 4.53 |
| GalaxyPPG, held-out P13-P24 (12) ² | 5.84 ± 3.18 (87%) | 4.88 ± 2.79 | 2.68 ± 1.45 (86%) | **2.19 ± 1.10 (81%)** | 7.19 ± 4.74 |

¹ Setting chosen by 3-fold subject-wise cross-validation; each subject is scored with a setting not tuned
on it. With the main setting and no tuning on PPG-DaLiA: 9.98 / 6.82 / 5.02 BPM.
² WFPV-GA was designed on GalaxyPPG P02-P12. P13-P24 were not used for any design decision.

**Main findings**

- **Gait module.** On the GalaxyPPG treadmill, held-out subjects, it brings the gated error from
  40.2 BPM (WFPV v2) to 9.4 BPM, with 83% of seconds reported. The watch's own HR gives 12.6 BPM on the 37%
  of seconds it reports.
- **Against the wearables' own heart rate.** On PPG-DaLiA, WFPV-GA every window is level with the Empatica
  E4's own HR (8.91 vs 9.65 BPM, p = 0.39). On the windows WFPV-GA chooses to report it has 5.06 BPM, against
  9.14 for the E4 on the same windows (14/15 subjects, p = 2e-4); 7.47 even if the E4's output is shifted
  to remove its ~40 s delay (13/15, p = 0.002). On the GalaxyPPG treadmill the Galaxy Watch reports 37% of
  seconds, WFPV-GA 83%.
- **Confidence.** Adding confidence ≥ 0.5 to the gate lowers the MAE for 15/15 PPG-DaLiA subjects
  (−0.74 BPM, Holm p = 2.4e-4) and 12/12 held-out GalaxyPPG subjects (−0.49 BPM, Holm p = 0.001). It costs
  3-5 points of coverage. It mainly catches stable locks on a harmonic at rest, which the gate cannot see:
  PPG-DaLiA sitting goes from 6.31 to 2.77 BPM.
- **Ranking.** The confidence separates errors above 10 BPM with AUROC 0.79-0.86. It is well calibrated
  on GalaxyPPG and IEEE train (ECE 0.03-0.04) and over-confident on PPG-DaLiA (ECE 0.15).
- **Limits.** On the IEEE SPC 2015 training set, WFPV v2 alone is more accurate than WFPV-GA (1.49 vs 2.11 BPM
  with the gate). On the IEEE test set the every-window error is 9.06 BPM; the low gated error comes from
  withholding 31% of windows. On PPG-DaLiA, recent deep-learning methods report 2.9-3.7 BPM on every window.
  WFPV-GA reaches that range only by withholding windows.
- **Cost.** About 1 s of one CPU core per hour of signal; no training data and no GPU.

![Risk-coverage curves](results/paper/figures/F1_risk_coverage.png)

*Pooled MAE of the reported windows as windows are withheld in order of confidence. The dot is the rejection
gate alone; the diamond is gate + confidence ≥ 0.5.*

All tables: [`results/paper/tables/`](results/paper/tables/) (Markdown, CSV and LaTeX). All figures:
[`results/paper/figures/`](results/paper/figures/). Every number in them:
[`results/paper/headline_numbers.json`](results/paper/headline_numbers.json).

## Use it on your own data

```bash
pip install -e .          # needs numpy and scipy only
```

```python
import numpy as np
from wfpvga import wfpv_ga, select, DALIA_CV

# sig: (N, 4) array [PPG, AccX, AccY, AccZ] at 25 Hz, contiguous, acceleration in m/s^2
out = wfpv_ga(sig)                    # main setting; wfpv_ga(sig, **DALIA_CV) for the PPG-DaLiA setting
out['t']                              # window start (s); window j covers [j, j + 8] s
out['hr_raw']                         # estimate for every window (BPM)
out['hr']                             # after the rejection gate, NaN = withheld
out['conf']                           # P(true HR within 5 BPM of hr_raw), from the HMM posterior
hr = select(out)                      # recommended output: gate AND conf >= 0.5, NaN = withheld
```

Other sampling rates must be resampled to 25 Hz first; `src/wfpvga/datasets/` shows how for each dataset.
The method is described in [`docs/METHOD.md`](docs/METHOD.md).

## Reproduce every number

```bash
git clone https://github.com/<user>/wfpv-ga.git && cd wfpv-ga
bash scripts/setup_env.sh && source .venv/bin/activate   # exact package versions (requirements.txt)
bash scripts/download_data.sh                            # about 3.4 GB, checks the published MD5s
bash scripts/run_all.sh                                  # about 25 min on 8 cores
python scripts/verify.py                                 # prints VERIFIED or lists every difference
```

On a Slurm cluster, use `sbatch slurm/run_all.sbatch` after setting the account and partition.

To rebuild only the tables and figures from the committed per-window outputs (no raw data needed):

```bash
python scripts/analyze.py && python scripts/group_tables.py && python scripts/paper_assets.py
```

Details, run times and what `verify.py` checks: [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Repository layout

```
src/wfpvga/            the package
  algorithm.py           WFPV-GA entry point, settings, confidence, reporting rule (select)
  wfpv.py gait.py tracker.py   the algorithm's blocks (verbatim research code)
  original.py            the original research entry point, kept for the identity checks
  wfpv_hmm.py            WFPV-HMM, the comparison tracker
  evaluation.py          metrics, risk-coverage, calibration, paired tests, bootstrap
  benchmark.py           method names and settings used by the scripts
  datasets/              loaders for PPG-DaLiA, IEEE SPC 2015 and GalaxyPPG (incl. ECG reference)
scripts/               download, prepare, tune, run, analyse, draw, time, verify
results/
  windows_*.csv.gz       every method's output for every second of every recording
  tables/ figures/       analysis tables and diagnostic figures
  paper/                 the paper's tables (T1-T10, S1), figures (F1-F5) and headline_numbers.json
  tuning_dalia/          the PPG-DaLiA cross-validation
  run_meta_*.json        inputs, settings and identity checks of each run
expected/              reference outputs that verify.py compares against
paper_inputs/          literature values used in the comparison table (to be checked per paper)
tests/                 unit tests, including identity with the original code on a synthetic signal
docs/                  method, datasets, evaluation protocol, reproduction, provenance
slurm/                 example batch script
```

## Datasets

The datasets are not redistributed. `scripts/download_data.sh` fetches them from the original sources.
All three are released under CC BY 4.0; please cite the original papers when you use them.

| Dataset | Source | Used as |
|---|---|---|
| PPG-DaLiA (Reiss et al., 2019) | [UCI ML Repository 495](https://doi.org/10.24432/C53890) | 15 subjects, daily-life activities |
| IEEE Signal Processing Cup 2015 (Zhang et al., 2015), as "IEEEPPG" in the Monash TSER archive | [Zenodo 3902710](https://doi.org/10.5281/zenodo.3902710) | 12 training and 10 test recordings |
| GalaxyPPG (Park, Zheng and Lee, 2025) | [Zenodo 14635823](https://doi.org/10.5281/zenodo.14635823) | 23 subjects; P02-P12 design, P13-P24 held out |

Preprocessing, references and labels: [`docs/DATASETS.md`](docs/DATASETS.md).

## Documentation

- [`docs/METHOD.md`](docs/METHOD.md): the algorithm, every parameter, and the comparison methods.
- [`docs/DATASETS.md`](docs/DATASETS.md): data, references, resampling and activity labels.
- [`docs/EVALUATION.md`](docs/EVALUATION.md): metrics, reporting policies, statistics, and what was tuned on what.
- [`docs/REPRODUCE.md`](docs/REPRODUCE.md): environment, data, run, verification.
- [`docs/PROVENANCE.md`](docs/PROVENANCE.md): how the code relates to the research code, and the known
  differences from earlier reported numbers.

## Citation

If you use this code or these results, please cite:

```
<citation to be added on publication>
```

[`CITATION.cff`](CITATION.cff) has the same information in machine-readable form.

## License

The code is released under the [MIT License](LICENSE). The datasets are not included and keep their own licences; see [`docs/DATASETS.md`](docs/DATASETS.md).
