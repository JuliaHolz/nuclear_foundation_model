#!/bin/bash
#SBATCH --job-name=xen_fetch
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/fetch_group_%x_%j.out
# Both fetch phases (boundaries, then images) for the sections given as arguments. Groups are disjoint, so parallel jobs never
# write the same file. Resumable: finished members are skipped (size + CRC), stored members resume from .part.
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
scripts/fetch_sections.sh boundaries "$@"
scripts/fetch_sections.sh images "$@"
echo DONE
