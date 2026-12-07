#!/bin/bash
#SBATCH --job-name=p2fine
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/p2fine_%x_%j.out
# EXPLORATORY fine-cluster P2 gene models (scripts/p2_fine_explore.py). Resumable via the per-predictor stats cache.
# Usage: sbatch -J p2fine_<sec> slurm/p2_fine_explore.sbatch SECTION
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
export MPLCONFIGDIR=$PWD/scratch/mplconfig NUMBA_CACHE_DIR=$PWD/scratch/numba_cache OMP_NUM_THREADS=16
.env/bin/python -m scripts.p2_fine_explore "$1"
