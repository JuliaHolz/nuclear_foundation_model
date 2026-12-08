#!/bin/bash
#SBATCH --job-name=agecrop
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/agecrop_%x_%j.out
# AGE SIDE PROJECT: segmented region -> crops h5 (scripts/age/crops.py). Idempotent: reruns from the saved labels;
# the h5 is written to a temp name and renamed.
# Usage: sbatch -J agecrop_<tag> slurm/age_crops.sbatch EXPERIMENT_DIR REGION
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
.env/bin/python scripts/age/crops.py "$1" "$2"
