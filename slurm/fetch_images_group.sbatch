#!/bin/bash
#SBATCH --job-name=xen_fetch
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/fetch_images_%j.out
# Fetch image/matrix/transcript members for the sections given as arguments (one group per job; groups
# are disjoint so parallel jobs never write the same file). Resumable: finished members are skipped.
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
scripts/fetch_sections.sh images "$@"
echo DONE
