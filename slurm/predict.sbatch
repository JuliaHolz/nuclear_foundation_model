#!/bin/bash
#SBATCH --job-name=predict
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/predict_%j.out
# Model B's expression head on the held-out sections (src/predict.py), from the saved full_expr pooled embeddings.
# Resumable: an existing output is skipped; outputs are written to a temp name then renamed.
# Usage: sbatch slurm/predict.sbatch
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
SECTIONS="Human_heart_nondis_xenium Mouse_brain_coronal_xenium_57 Human_tonsil_xenium_2 Human_breast_idc_xenium_rep2"
for s in $SECTIONS; do
  out=results/predict/$s/full_expr.npz
  [ -f "$out" ] && { echo "skip $out"; continue; }
  mkdir -p results/predict/$s
  tmp=results/predict/$s/.full_expr.tmp.npz
  .env/bin/python -m src.predict --section "$s" --out "$tmp"
  mv "$tmp" "$out"
done
echo "all done"
