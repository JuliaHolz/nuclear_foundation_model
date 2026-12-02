#!/bin/bash
#SBATCH --job-name=extract
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/extract_%x_%j.out
# One section per job: sbatch slurm/extract.sbatch SECTION [extra args for src.extract]
# Restart-safe: output is written to <out>.tmp and renamed only when complete, so a preempted job simply reruns.
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
echo "git $(git rev-parse --short HEAD) host $(hostname)"
.env/bin/python -m src.extract "$@"
