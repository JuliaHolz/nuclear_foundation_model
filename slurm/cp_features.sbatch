#!/bin/bash
#SBATCH --job-name=cpfeat
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --array=0-165
#SBATCH --output=slurm/logs/cpfeat_%A_%a.out
# CellProfiler features (src/cp_features.py, env envs/cellprofiler), one array task per (section, ~10k-nucleus chunk).
# A finished chunk is skipped on requeue. Merge afterwards with src.features --merge --kind cellprofiler.
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
export MPLCONFIGDIR=$PWD/scratch/mpl
PLAN=(Human_heart_nondis_xenium:3 Mouse_brain_coronal_xenium_57:6 Human_tonsil_xenium_2:78 Human_breast_idc_xenium_rep2:79)
t=$SLURM_ARRAY_TASK_ID
for p in "${PLAN[@]}"; do s=${p%%:*}; n=${p##*:}; if [ $t -lt $n ]; then break; fi; t=$((t - n)); done
echo "task $SLURM_ARRAY_TASK_ID -> $s chunk $t/$n"
envs/cellprofiler/bin/python src/cp_features.py "$s" --chunk $t --n-chunks $n
