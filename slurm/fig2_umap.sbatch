#!/bin/bash
#SBATCH --job-name=fig2umap
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/fig2umap_%j.out
# Fig 2 panel b UMAP layouts (scripts/fig2_umap.py, configs/fig2_umap.yaml). Resumable per output file.
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
export NUMBA_CACHE_DIR=$PWD/scratch/numba MPLCONFIGDIR=$PWD/scratch/mplconfig
.env/bin/python -m scripts.fig2_umap
echo "all done"
