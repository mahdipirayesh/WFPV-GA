# Reproducing every number

The pipeline is deterministic. On the same platform and package versions it reproduces the published
per-window outputs exactly. `scripts/verify.py` checks a fresh run against `expected/headline_numbers.json`
and against the numbers reported before this repository.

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
| Paper tables and figures | `paper_assets.py` | `results/paper/` | 2 min |
| Check | `verify.py` | prints a verdict, exit status 1 on any difference | seconds |

## 4. What `verify.py` checks

1. Every number in `results/paper/headline_numbers.json` against `expected/headline_numbers.json` (tolerance 0.005).
2. `results/tables/replication_check.csv`: the PPG-DaLiA, IEEE SPC, WFPV-HMM and GalaxyPPG numbers reported
   before this repository, to the decimals they were reported with.
3. `results/tables/reported_galaxyppg_check.csv`: the GalaxyPPG tables of the WFPV-GA technical report, to 1 decimal.
4. The identity checks: the packaged WFPV-GA equals the original research entry point (`wfpvga.original`,
   `seed_mode='free'`) on PPG-DaLiA S5 and IEEE train recording 1.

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
  `python scripts/analyze.py && python scripts/group_tables.py && python scripts/paper_assets.py`.
