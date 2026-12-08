#!/bin/bash
# Download only what the age analysis needs from the "MERFISH brain aging dataset 1" Globus collection
# (Nature 2024, s41586-024-08334-8). Per experiment folder and per region_*:
#   images/mosaic_DAPI_z${Z}.tif                     DAPI mosaic, one z-plane (~7-8.5 GB per region)
#   images/manifest.json, micron_to_mosaic_pixel_transform.csv   pixel size + micron->pixel affine
#   Cellpose_DAPI_polyT/cellpose_micron_space.parquet  cell boundaries (~50-75 MB)
#   Cellpose_DAPI_polyT/cellpose_cell_metadata.csv     cell centroids/volume (~20-35 MB)
#   Cellpose_DAPI_polyT/cellpose_cell_by_gene.csv      counts, for cell typing (~70-105 MB)
#   summary.png                                         QC
# plus experiment.json at the top. Skips the other stains, other z-planes, detected_transcripts.csv and the .vzg files.
#
# Usage:
#   SRC=<source collection UUID> DST=<ORCD collection UUID> Z=3 \
#     bash scripts/globus_merfish_batch.sh EXPERIMENT_FOLDER [EXPERIMENT_FOLDER ...]
# Needs the Globus CLI, logged in (globus login). Regions are listed with `globus ls`, so folders with any number of
# regions work. The batch file is written to data/merfish_mousebrain/globus_batch.txt for inspection before submit.
set -euo pipefail
export PATH="$(cd "$(dirname "$0")/.." && pwd)/.globus_env/bin:$PATH"   # Globus CLI lives in the project venv .globus_env
SRC="${SRC:-ccc7987e-7a52-443d-a8c1-e286f4c2186b}"   # "MERFISH brain aging dataset 1" (from the student's Globus URL)
DST="${DST:-ec54b570-cac5-47f7-b2a1-100c2078686f}"   # MIT ORCD Engaging Collection
Z="${Z:-3}"
DEST_ROOT="${DEST_ROOT:-/orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model/data/merfish_mousebrain}"
BATCH="$DEST_ROOT/globus_batch.txt"
: > "$BATCH"
for EXP in "$@"; do
  TOP=$(globus ls "$SRC:/$EXP/")
  # optional files (experiment.json, summary.png) are absent in some folders; Globus retries a missing file forever
  echo "$TOP" | grep -qx experiment.json && echo "/$EXP/experiment.json $DEST_ROOT/$EXP/experiment.json" >> "$BATCH"
  for R in $(echo "$TOP" | grep -E '^region_[0-9]+/?$' | tr -d '/'); do
    RL=$(globus ls "$SRC:/$EXP/$R/")
    for f in "images/mosaic_DAPI_z${Z}.tif" images/manifest.json images/micron_to_mosaic_pixel_transform.csv \
             Cellpose_DAPI_polyT/cellpose_micron_space.parquet Cellpose_DAPI_polyT/cellpose_cell_metadata.csv \
             Cellpose_DAPI_polyT/cellpose_cell_by_gene.csv; do
      echo "/$EXP/$R/$f $DEST_ROOT/$EXP/$R/$f" >> "$BATCH"
    done
    echo "$RL" | grep -qx summary.png && echo "/$EXP/$R/summary.png $DEST_ROOT/$EXP/$R/summary.png" >> "$BATCH"
  done
done
echo "wrote $(wc -l < "$BATCH") transfers to $BATCH"
[ "${DRY_RUN:-0}" = 1 ] && { echo "DRY_RUN=1: not submitted"; exit 0; }
globus transfer "$SRC" "$DST" --batch "$BATCH" --sync-level checksum --label "merfish_aging_dapi_z${Z}"
