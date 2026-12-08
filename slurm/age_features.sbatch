#!/bin/bash
#SBATCH --job-name=agefeat
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/agefeat_%A_%a.out
# AGE SIDE PROJECT: handcrafted (src/features.py) and CellProfiler (src/cp_features.py) features for one age crop set
# (array index = position in the sorted list of data/age/h5/*.h5 that have embeddings). Rows = the embedded rows.
# 8 chunks per kind run in parallel; finished chunks are skipped on requeue; then merged.
# Usage: sbatch --array=0-11 slurm/age_features.sbatch
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
export MPLCONFIGDIR=$PWD/scratch/mpl NFM_H5_DIR=$PWD/data/age/h5 NFM_EMBED_DIR=$PWD/results/age/embed NFM_FEAT_DIR=$PWD/results/age/features
mapfile -t S < <(ls results/age/embed/*/full_mae.npz | xargs -n1 dirname | xargs -n1 basename | sort)
s=${S[$SLURM_ARRAY_TASK_ID]}; N=8
echo "task $SLURM_ARRAY_TASK_ID -> $s"
seq 0 $((N - 1)) | xargs -P 8 -I{} .env/bin/python -m src.features "$s" --chunk {} --n-chunks $N
[ -f results/age/features/$s/handcrafted.parquet ] || .env/bin/python -m src.features "$s" --n-chunks $N --merge
seq 0 $((N - 1)) | xargs -P 8 -I{} envs/cellprofiler/bin/python src/cp_features.py "$s" --chunk {} --n-chunks $N
[ -f results/age/features/$s/cellprofiler.parquet ] || .env/bin/python -m src.features "$s" --n-chunks $N --merge --kind cellprofiler
