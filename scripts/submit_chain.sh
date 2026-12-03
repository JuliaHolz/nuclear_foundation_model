#!/bin/bash
# Submit a training run as N chained jobs; each starts after the previous ends (any state) and resumes from state.pt.
# Usage: scripts/submit_chain.sh CONFIG N PARTITION [extra sbatch args...]
#   mit_normal_gpu: 6 h limit per job (train.py saves state on the TERM sent 5 min before the limit).
#   mit_preemptable: 24 h limit, requeued automatically on preemption.
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
CFG=$1; N=$2; PART=$3; shift 3
NAME=$(awk '/^name:/{print $2; exit}' "$CFG")
case $PART in
  mit_normal_gpu) T=06:00:00 ;;
  *) T=24:00:00 ;;
esac
dep=""
for i in $(seq 1 "$N"); do
  id=$(sbatch --parsable -J "$NAME" -p "$PART" -t "$T" --mem=256G --cpus-per-task=16 $dep "$@" slurm/train.sbatch "$CFG")
  echo "$NAME part $i/$N: job $id ($PART)"
  dep="--dependency=afterany:$id"
done
