#!/bin/bash
#SBATCH --job-name=spotcheck
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/spotcheck_%j.out
# Spot-check figures (src.spotcheck) for the sections given: results/extract/<section>/{spotcheck.png,area_hist.png,checks.json}.
# Sections whose checks.json is newer than their h5 are skipped, so a requeued job continues.
set -uo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
for s in "$@"; do
  o=results/extract/$s; h=data/h5/$s.h5
  if [ -f "$o/checks.json" ] && [ "$o/checks.json" -nt "$h" ]; then echo "skip $s"; continue; fi
  echo "== $s"; .env/bin/python -m src.spotcheck "$h" "$o" 2>&1 | grep -vi warn | tail -3
done
echo DONE
