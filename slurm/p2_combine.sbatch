#!/bin/bash
#SBATCH --job-name=p2comb
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/p2comb_%x_%j.out
# P2 combine (CPU only; reads the cached stats and null batches; rerunning it from scratch is safe).
# Usage: sbatch -J <name> slurm/p2_combine.sbatch combine SECTION [--n-null 200]
#        sbatch -J p2collect slurm/p2_combine.sbatch collect
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
export OMP_NUM_THREADS=8
.env/bin/python -m scripts.p2_run "$@"
