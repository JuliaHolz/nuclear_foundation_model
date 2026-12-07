#!/bin/bash
#SBATCH --job-name=secid
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/secid_%j.out
# Section-identity probe (scripts/section_id.py). Resumable per panel group.
# Usage: sbatch [--dependency=afterok:<embed_val job>] slurm/section_id.sbatch
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
.env/bin/python -m scripts.section_id
