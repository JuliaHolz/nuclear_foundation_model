#!/bin/bash
#SBATCH --job-name=p1run
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/p1run_%x_%j.out
# Usage: sbatch -J <section> slurm/p1_run.sbatch SECTION
# P1 study run with the reviewed labels (scripts/p1_run.py). Resumable: finished embeddings are skipped on requeue.
#
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
export MPLCONFIGDIR=$PWD/scratch/mplconfig NUMBA_CACHE_DIR=$PWD/scratch/numba_cache OMP_NUM_THREADS=16
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
nvidia-smi --query-gpu=name --format=csv,noheader || true
.env/bin/python -m scripts.p1_run "$@"
