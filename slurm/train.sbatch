#!/bin/bash
#SBATCH --job-name=train
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@300
#SBATCH --output=slurm/logs/train_%x_%j.out
# Usage: sbatch -J <name> [--gres=gpu:h100:1] slurm/train.sbatch configs/<run>.yaml
# Resumable: src/train.py saves state on SIGTERM (preemption or 5 min before the time limit) and resumes from
# results/runs/<name>/state.pt when the job is requeued or resubmitted.
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
.env/bin/python -m src.train "$1" &
PID=$!
trap 'kill -TERM $PID; wait $PID' TERM
wait $PID
