#!/bin/bash
#SBATCH --job-name=embedval
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/embedval_%j.out
# Embed the training runs' validation nuclei (scripts/val_rows.py) of every training section that shares its panel with
# at least one other training section (section-identity shortcut check), with full_mae, full_expr and random_init0.
# Resumable: existing outputs are skipped; each output is written to a temp name and renamed.
# Usage: sbatch slurm/embed_val.sbatch
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
V=results/shortcuts/section_id/val_rows
SECTIONS=$(.env/bin/python -c "
import pandas as pd; d=pd.read_csv('$V/summary.csv'); n=d.groupby('panel').section.transform('size')
print(' '.join(d.loc[n>=2,'section']))")
nvidia-smi --query-gpu=name --format=csv,noheader
for s in $SECTIONS; do
  for e in full_mae full_expr random_init0; do
    out=results/shortcuts/section_id/embed/$s/$e.npz
    [ -f "$out" ] && { echo "skip $out"; continue; }
    mkdir -p results/shortcuts/section_id/embed/$s
    tmp=results/shortcuts/section_id/embed/$s/.$e.tmp.npz
    if [ "$e" = random_init0 ]; then src=(--random-init 0); else src=(--encoder results/runs/$e/encoder.pt); fi
    .env/bin/python -m src.embed --section "$s" "${src[@]}" --rows $V/${s}_rows.npy --out "$tmp"
    mv "$tmp" "$out"
  done
done
echo "all done"
