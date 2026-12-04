#!/bin/bash
#SBATCH --job-name=feat
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --array=0-34
#SBATCH --output=slurm/logs/features_%A_%a.out
# Handcrafted features (src/features.py), one array task per (section, chunk); a finished chunk is skipped on requeue.
# Usage: sbatch slurm/features.sbatch [kind]   (kind: handcrafted [default] or cellprofiler -> src/cp_features.py)
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
export MPLCONFIGDIR=$PWD/scratch/mpl
KIND=${1:-handcrafted}
# section:n_chunks, in array order
PLAN=(Human_heart_nondis_xenium:1 Mouse_brain_coronal_xenium_57:2 Human_tonsil_xenium_2:16 Human_breast_idc_xenium_rep2:16)
t=$SLURM_ARRAY_TASK_ID
for p in "${PLAN[@]}"; do s=${p%%:*}; n=${p##*:}; if [ $t -lt $n ]; then break; fi; t=$((t - n)); done
echo "task $SLURM_ARRAY_TASK_ID -> $s chunk $t/$n ($KIND)"
if [ "$KIND" = handcrafted ]; then
  .env/bin/python -m src.features "$s" --chunk $t --n-chunks $n
else
  envs/cellprofiler/bin/python src/cp_features.py "$s" --chunk $t --n-chunks $n
fi
