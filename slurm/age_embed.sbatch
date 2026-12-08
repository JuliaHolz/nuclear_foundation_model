#!/bin/bash
#SBATCH --job-name=ageemb
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/ageemb_%j.out
# AGE SIDE PROJECT: embed every data/age/h5/*.h5 with A (full_mae), B (full_expr) and random-init (src/embed.py --h5;
# load-time filters of configs/data.yaml). Resumable: existing outputs skipped; temp name then rename.
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
nvidia-smi --query-gpu=name --format=csv,noheader || true
for h in data/age/h5/*.h5; do
  s=$(basename "$h" .h5)
  for e in full_mae full_expr random_init0; do
    out=results/age/embed/$s/$e.npz
    [ -f "$out" ] && { echo "skip $out"; continue; }
    mkdir -p results/age/embed/$s
    tmp=results/age/embed/$s/.$e.tmp.npz
    if [ "$e" = random_init0 ]; then src=(--random-init 0); else src=(--encoder results/runs/$e/encoder.pt); fi
    .env/bin/python -m src.embed --section "$s" --h5 "$h" "${src[@]}" --out "$tmp"
    mv "$tmp" "$out"
  done
done
echo "all done"
