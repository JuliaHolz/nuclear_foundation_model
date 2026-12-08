#!/bin/bash
#SBATCH --job-name=ageseg
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/ageseg_%x_%j.out
# AGE SIDE PROJECT: Cellpose nucleus segmentation of one MERSCOPE region (scripts/age/segment.py). Resumable per block.
# Usage: sbatch -J ageseg_<tag> slurm/age_segment.sbatch EXPERIMENT_DIR REGION
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
export MPLCONFIGDIR=$PWD/scratch/mplconfig OMP_NUM_THREADS=8
nvidia-smi --query-gpu=name --format=csv,noheader || true
.cellpose_env/bin/python -I scripts/age/segment.py "$1" "$2" --gpu
