#!/bin/bash
#SBATCH --job-name=p3run
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/p3run_%x_%j.out
# Usage: sbatch -J <section> slurm/p3_run.sbatch SECTION [--out-root DIR] [--n-boot N]
# P3 study run (scripts/p3_run.py). Resumable: finished embeddings are skipped on requeue.
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
.env/bin/python -m scripts.p3_run "$@"
