#!/bin/bash
#SBATCH --job-name=xen_fetch
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/fetch_images_%j.out
# Fetch the image/matrix/transcript members of each tier-1 bundle (~37 GB total).
# Resumable: finished members (size + CRC match) are skipped, so a preempted/requeued job continues where it stopped.
# Order: pilot sections, then the held-out time-course section, then the rest.
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
FIRST="Mouse_brain_coronal_xenium_25 Human_tonsil_xenium_1 Human_lung_cancer_xenium Human_breast_idc_xenium_rep1 Mouse_brain_coronal_xenium_57"
REST=$(awk -F, 'NR>1 && $4=="outs_zip"{print $1}' data/meta/url_map.csv | grep -vxF -f <(tr ' ' '\n' <<<"$FIRST"))
scripts/fetch_sections.sh images $FIRST $REST
echo DONE
