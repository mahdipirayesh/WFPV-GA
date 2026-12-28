# Reproducing every number

The pipeline is deterministic. On the same platform and package versions it reproduces the published
per-window outputs exactly. `scripts/verify.py` checks a fresh run against every number in the arXiv paper
(`expected/paper_numbers.json`), in the extended analysis (`expected/headline_numbers.json`) and against the numbers
reported before this repository.

## 1. Environment

The published results used Python 3.14.5 on Linux x86-64, with the exact versions in `requirements.txt`
(numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, matplotlib 3.11.2, neurokit2 0.3.0).

```bash
bash scripts/setup_env.sh          # creates .venv from requirements.txt and installs this package (editable)
source .venv/bin/activate
python tests/test_evaluation.py && python tests/test_algorithm.py   # or, with pytest installed: pytest tests
```

The algorithm itself needs only numpy and scipy (`pip install -e .`). neurokit2 is only needed to build the
GalaxyPPG ECG reference.

## 2. Data (about 3.4 GB)

```bash
bash scripts/download_data.sh     # PPG-DaLiA (UCI), IEEEPPG (Zenodo), GalaxyPPG (Zenodo); checks published MD5s
```

To use copies you already have, point `WFPVGA_DATA` at a folder with the layout of `data/README.md`, or link the
folders into `data/`.

## 3. Run

```bash
bash scripts/run_all.sh                 # about 25 min on 8 cores
TUNE=0 bash scripts/run_all.sh          # reuse the committed PPG-DaLiA CV results; about 10 min
```

On a Slurm cluster: `sbatch slurm/run_all.sbatch` from the repository root. Set `--account` and `--partition`
for your cluster.

| Step | Script | Output | Time (8 cores) |
|---|---|---|---|
| Derived inputs, checksums | `prepare_data.py all` | `cache/`, `results/data_checksums.sha256` | 2 min |
| PPG-DaLiA CV over 36 settings | `tune_dalia.py` | `results/tuning_dalia/` | 13 min |
| Every method, every window | `run_benchmarks.py {dalia,ieee,galaxy}` | `results/windows_*.csv`, `run_meta_*.json` | 4 min |
| PPG-DaLiA vs the E4's own HR | `dalia_e4_native.py` | `results/tables/dalia_e4_*.csv` | 1 min |
| Tables, rejection analysis | `analyze.py`, `group_tables.py` | `results/tables/`, `results/figures/` | 2 min |
| Run time | `timing.py` | `results/timing.csv` | 2 min |
| Extended tables and figures | `extended_results.py` | `results/extended/` (T1-T12, S1, F1-F5) | 2 min |
| The arXiv paper's tables and figures | `paper_results.py` | `results/paper/` (Fig. 2-5, Tables I-IV) | 30 s |
| Check | `verify.py` | prints a verdict, exit status 1 on any difference | seconds |

## 4. What `verify.py` checks

1. Every number in `results/extended/headline_numbers.json` against `expected/headline_numbers.json` (tolerance 0.005).
2. `results/tables/replication_check.csv`: the PPG-DaLiA, IEEE SPC, WFPV-HMM and GalaxyPPG numbers reported
   before this repository, to the decimals they were reported with.
3. `results/tables/reported_galaxyppg_check.csv`: the GalaxyPPG tables of the WFPV-GA technical report, to 1 decimal.
4. The identity checks: the packaged WFPV-GA equals the original research entry point (`wfpvga.original`,
   `seed_mode='free'`) on PPG-DaLiA S5 and IEEE train recording 1.
5. Every number in the arXiv paper's figures and tables (`results/paper/paper_numbers.json`) against
   `expected/paper_numbers.json` (tolerance 0.005).

## Where each figure and table of the paper comes from

| Paper | File in `results/paper/` | Script |
|---|---|---|
| Fig. 1 | `figures/fig1_overview.png`, rendered from the arXiv PDF; source `figures/fig1_overview.tex` | LaTeX (`pdflatex fig1_overview.tex`) |
| Fig. 2 | `figures/fig2_p24_treadmill.{pdf,png}` | `paper_results.py` |
| Fig. 3 | `figures/fig3_treadmill_speed.{pdf,png}` | `paper_results.py` |
| Fig. 4 | `figures/fig4_harmonic_lock.{pdf,png}` | `extended_results.py` (F5), copied by `paper_results.py` |
| Fig. 5 | `figures/fig5_threshold.{pdf,png}` | `paper_results.py`, from `extended/tables/S1_tau_sweep.csv` |
| Table I | `tables/table1_variants.{md,csv}` | `paper_results.py`, from `extended/headline_numbers.json` |
| Table II | `tables/table2_galaxy_watch.{md,csv}` | `paper_results.py`, from `windows_galaxy.csv.gz` |
| Table III | `tables/table3_empatica_e4.{md,csv}` | `paper_results.py`, from `tables/dalia_e4_per_subject.csv` |
| Table IV | `tables/table4_literature.{md,csv}` | `paper_results.py`, published values from `paper_inputs/literature.csv` |

The figures use Helvetica Neue where it is installed and DejaVu Sans otherwise; this changes only the font.

## Notes

- **Other platforms or package versions:** these can change the last floating-point digits. Headline numbers
  should still agree to 2 decimals; please open an issue if they do not.
- **Rebuilt GalaxyPPG reference:** it matches the one the published numbers used, for all 23 subjects.
  - Identical: the ECG HR, the validity flags and the protocol labels.
  - The one difference is the watch's own HR for P17 (the baseline column), which differs by up to 1 BPM in a few
    seconds. The likely cause is numpy's non-stable sort of duplicate timestamps, which differs between
    versions.
- **Compressed per-window outputs:** `results/windows_*.csv.gz` are the committed outputs. `scripts/*` reads
  either `.csv` or `.csv.gz`, so tables and figures can be rebuilt without the raw data:
  `python scripts/analyze.py && python scripts/group_tables.py && python scripts/extended_results.py && python scripts/paper_results.py`.
