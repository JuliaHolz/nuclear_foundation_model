#!/bin/bash
#SBATCH --job-name=p1calib
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/p1calib_%j.out
# Usage: sbatch slurm/p1_calibration.sbatch SECTION EMBEDDING K N_DRAWS [--probe]   (restarts from scratch if requeued)
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
export MPLCONFIGDIR=$PWD/scratch/mplconfig NUMBA_CACHE_DIR=$PWD/scratch/numba_cache OMP_NUM_THREADS=16
.env/bin/python -m scripts.p1_calibration "$@"
