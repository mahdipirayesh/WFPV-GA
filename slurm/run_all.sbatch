#!/bin/bash
# Full reproduction as one Slurm job. Example for the UC Davis Hive cluster (free tier); change
# --account and --partition for your cluster, or override them: sbatch -A ACCOUNT -p PARTITION slurm/run_all.sbatch
# Submit from the repository root (after scripts/setup_env.sh and scripts/download_data.sh).
#SBATCH --job-name=wfpvga-all
#SBATCH --account=publicgrp          # Hive free tier
#SBATCH --partition=low              # preemptible; the pipeline restarts cleanly from the top
#SBATCH --time=01:30:00              # ~25 min on 8 CPUs, with margin
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8            # one algorithm run per worker process
#SBATCH --mem=64G                    # DaLiA pickles are ~1.5 GB each while being read in parallel
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
set -euo pipefail
source /etc/profile.d/modules.sh 2>/dev/null || true
module load python/3.14.5 2>/dev/null || true       # Hive; elsewhere use any Python 3.14 (see requirements.txt)
cd "$SLURM_SUBMIT_DIR"
PYTHON=".venv/bin/python -I" WORKERS="$SLURM_CPUS_PER_TASK" bash scripts/run_all.sh
