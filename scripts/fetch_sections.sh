#!/bin/bash
# Fetch selected members of each outs.zip into data/raw/<section>/ (resumable, CRC-checked).
# Usage: scripts/fetch_sections.sh <phase: boundaries|images> [section ...]   (default: all sections in the url maps)
# URL maps: data/meta/url_map.csv (tier 1) and data/meta/url_map_tier2.csv (tier 2); only rows with action=candidate.
# XOA >= 2.0 bundles store focus images as morphology_focus/morphology_focus_NNNN.ome.tif (one file per channel); channel
# 0000 is fetched there and extraction checks from its OME metadata that it is DAPI.
set -euo pipefail
ROOT=/orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
cd "$ROOT"
PHASE=$1; shift
MAPS="data/meta/url_map.csv data/meta/url_map_tier2.csv"
SECTIONS=("$@")
if [ ${#SECTIONS[@]} -eq 0 ]; then
  mapfile -t SECTIONS < <(awk -F, 'FNR>1 && $4=="outs_zip" && $5=="candidate" && $1!="UNMAPPED"{print $1}' $MAPS)
fi
for s in "${SECTIONS[@]}"; do
  url=$(awk -F, -v s="$s" 'FNR>1 && $1==s && $4=="outs_zip" && $5=="candidate"{print $NF}' $MAPS)
  [ "$(echo "$url" | grep -c .)" = 1 ] || { echo "need exactly one url for $s, got: $url"; exit 1; }
  ver=$(echo "$url" | awk -F/ '{print $(NF-2)}')
  case $PHASE in
    boundaries) MEMBERS="experiment.xenium gene_panel.json metrics_summary.csv cells.parquet nucleus_boundaries.parquet" ;;
    images)
      if [[ $ver == 1.* ]]; then FOCUS=morphology_focus.ome.tif; else FOCUS=morphology_focus/morphology_focus_0000.ome.tif; fi
      MEMBERS="cell_feature_matrix.h5 cells.zarr.zip transcripts.parquet $FOCUS" ;;
    *) echo "unknown phase $PHASE"; exit 1 ;;
  esac
  echo "== $s ($ver)"
  "$ROOT/.env/bin/python" -I scripts/remote_zip.py fetch "$url" "data/raw/$s" $MEMBERS --log data/meta/downloads.log
done
