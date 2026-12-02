#!/bin/bash
#SBATCH --job-name=labels
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/labels_%x_%j.out
# sbatch slurm/labels.sbatch SECTION HALF. Resumable: each stage (pca, neighbors, leiden, umap, markers) is cached under
# results/labels/<section>/<half>/ and skipped on rerun, so a preempted/requeued job continues.
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
echo "git $(git rev-parse --short HEAD) host $(hostname)"
.env/bin/python -m src.eval.labels "$@"
