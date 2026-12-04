#!/bin/bash
#SBATCH --job-name=embed
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/embed_%j.out
# Embed the held-out sections with each frozen encoder (src/embed.py: nuclei passing the load-time filters; mean-pooled
# and CLS saved). Resumable: an existing output file is skipped, and outputs are written to a temp name then renamed,
# so a preempted job never leaves a partial .npz behind.
# Usage: sbatch slurm/embed.sbatch
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
SECTIONS="Human_heart_nondis_xenium Mouse_brain_coronal_xenium_57 Human_tonsil_xenium_2 Human_breast_idc_xenium_rep2"
nvidia-smi --query-gpu=name --format=csv,noheader
for s in $SECTIONS; do
  for e in full_mae full_expr random_init0; do
    out=results/embed/$s/$e.npz
    [ -f "$out" ] && { echo "skip $out"; continue; }
    mkdir -p results/embed/$s
    tmp=results/embed/$s/.$e.tmp.npz
    if [ "$e" = random_init0 ]; then src=(--random-init 0); else src=(--encoder results/runs/$e/encoder.pt); fi
    .env/bin/python -m src.embed --section "$s" "${src[@]}" --out "$tmp"
    mv "$tmp" "$out"
  done
done
echo "all done"
