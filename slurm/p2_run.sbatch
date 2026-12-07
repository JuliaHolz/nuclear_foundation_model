#!/bin/bash
#SBATCH --job-name=p2run
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/p2run_%x_%j.out
# P2 study run, GPU stages (scripts/p2_run.py main|null). Resumable: per-predictor stats and null batches of 10 shuffles
# are cached under results/p2/<section>/ and skipped on requeue.
# Usage: sbatch -J <name> slurm/p2_run.sbatch main SECTION
#        sbatch -J <name> slurm/p2_run.sbatch null SECTION --spec SPEC [--n-null 200]
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
export MPLCONFIGDIR=$PWD/scratch/mplconfig NUMBA_CACHE_DIR=$PWD/scratch/numba_cache OMP_NUM_THREADS=16
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
nvidia-smi --query-gpu=name --format=csv,noheader || true
.env/bin/python -m scripts.p2_run "$@"
