#!/bin/bash
#SBATCH --job-name=secid_p
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/secid_%x_%j.out
# One section-ID panel per job (scripts/section_id.py --panel). Resumable: a finished panel is skipped.
# Usage: sbatch --job-name=secid_P1 slurm/section_id_panel.sbatch P1 ; combine: section_id.py --combine
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
.env/bin/python -m scripts.section_id --panel "$1" --workers 4
