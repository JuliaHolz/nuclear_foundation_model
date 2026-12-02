#!/bin/bash
#SBATCH --job-name=boxsize
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/boxsize_%j.out
# Short (minutes); idempotent, so a requeue simply reruns it.
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
echo "git $(git rev-parse --short HEAD)"
.env/bin/python -m src.boxsize
