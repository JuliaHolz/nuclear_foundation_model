#!/bin/bash
#SBATCH --job-name=agewait
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/agewait_%j.out
# AGE SIDE PROJECT: wait for a Globus task, then submit segment -> crops per region and one embed job after all crops.
# Idempotent on requeue: regions with SEG_DONE are not resegmented (segment.py resumes per block anyway), and the
# submission is recorded in data/age/SUBMITTED_<task>.
# Usage: sbatch slurm/age_after_globus.sbatch GLOBUS_TASK_ID EXPERIMENT_FOLDER...
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
T=$1; shift
mkdir -p data/age
[ -f data/age/SUBMITTED_$T ] && { echo "already submitted"; cat data/age/SUBMITTED_$T; exit 0; }
.globus_env/bin/globus task wait "$T" --timeout 39600 --polling-interval 120
st=$(.globus_env/bin/globus task show "$T" -F unix --jmespath status)
echo "globus status: $st"
[ "$st" = SUCCEEDED ] || { echo "transfer did not succeed"; exit 1; }
crops=""
for EXP in "$@"; do
  D=$PWD/data/merfish_mousebrain/$EXP
  for R in $(ls "$D" | grep -E '^region_[0-9]+$'); do
    tag=$(echo "$EXP" | sed -E 's/.*VS62-([^_]*)-BW.*/\1/')_${R#region_}
    s=$(sbatch --parsable -J ageseg_$tag slurm/age_segment.sbatch "$D" "$R")
    c=$(sbatch --parsable --dependency=afterok:$s -J agecrop_$tag slurm/age_crops.sbatch "$D" "$R")
    crops="$crops:$c"; echo "$EXP $R seg=$s crops=$c" | tee -a data/age/SUBMITTED_$T
  done
done
e=$(sbatch --parsable --dependency=afterany$crops slurm/age_embed.sbatch); echo "embed=$e" | tee -a data/age/SUBMITTED_$T
