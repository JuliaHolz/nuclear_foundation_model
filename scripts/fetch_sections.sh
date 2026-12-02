#!/bin/bash
# Fetch selected members of each tier-1 outs.zip into data/raw/<section>/ (resumable, CRC-checked).
# Usage: scripts/fetch_sections.sh <phase: boundaries|images> [section ...]   (default: all sections in url_map.csv)
set -euo pipefail
ROOT=/orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
cd "$ROOT"
PHASE=$1; shift
case $PHASE in
  boundaries) MEMBERS="experiment.xenium gene_panel.json metrics_summary.csv cells.parquet nucleus_boundaries.parquet" ;;
  images)     MEMBERS="cell_feature_matrix.h5 cells.zarr.zip transcripts.parquet morphology_focus.ome.tif" ;;
  *) echo "unknown phase $PHASE"; exit 1 ;;
esac
SECTIONS=("$@")
if [ ${#SECTIONS[@]} -eq 0 ]; then
  mapfile -t SECTIONS < <(awk -F, 'NR>1 && $4=="outs_zip"{print $1}' data/meta/url_map.csv)
fi
for s in "${SECTIONS[@]}"; do
  url=$(awk -F, -v s="$s" 'NR>1 && $1==s && $4=="outs_zip"{print $NF}' data/meta/url_map.csv)
  [ -n "$url" ] || { echo "no url for $s"; exit 1; }
  echo "== $s"
  "$ROOT/.env/bin/python" -I scripts/remote_zip.py fetch "$url" "data/raw/$s" $MEMBERS --log data/meta/downloads.log
done
