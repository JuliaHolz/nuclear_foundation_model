#!/bin/bash
#SBATCH --job-name=fig1
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=2
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/fig1_%A_%a.out
# Figure 1 inputs (scripts/fig1_section.py) for line $SLURM_ARRAY_TASK_ID of results/fig1/sections.txt.
# Resumable: the script skips outputs that already exist (R info json, crops index.csv).
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
export MPLCONFIGDIR=$PWD/scratch/mplconfig
S=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" results/fig1/sections.txt)
echo "== $S $(hostname)"
.env/bin/python scripts/fig1_section.py "$S" 2>&1 | grep -vi warning
