#!/bin/bash
#SBATCH --job-name=leakage
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/leakage_%x_%j.out
# sbatch -J leak_<sec> slurm/leakage.sbatch SECTION. Resumable via caches in results/leakage/<section>/.
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
export MPLCONFIGDIR=$PWD/scratch/mplcache NUMBA_CACHE_DIR=$PWD/scratch/numba_cache
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
echo "git $(git rev-parse --short HEAD) host $(hostname)"
.env/bin/python scripts/leakage.py "$1"
