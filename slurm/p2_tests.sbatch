#!/bin/bash
#SBATCH --job-name=p2test
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/p2test_%j.out
# P2 pipeline tests on non-study labels (scripts/p2_tests.py). Resumable: per-predictor statistics and null repeats are
# cached under results/p2_tests/<section>/<tag>/{stats,null}/ and skipped on requeue.
# Usage: sbatch -J <name> slurm/p2_tests.sbatch SECTION --test {random,planted} [--n-null N] [--tag TAG]
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
nvidia-smi --query-gpu=name --format=csv,noheader
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
.env/bin/python -m scripts.p2_tests "$@"
