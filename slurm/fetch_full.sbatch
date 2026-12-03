#!/bin/bash
#SBATCH --job-name=xen_full
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/fetch_full_%x_%j.out
# Whole-bundle download for outs.zip files the CDN will not serve by range while uncached (a range near the end of an uncached
# bundle returns no bytes until the CDN has pulled the whole file). Usage: sbatch slurm/fetch_full.sbatch SECTION URL
# Resumable (curl -C -); after the size check, the needed members are extracted locally (zipfile verifies each CRC32).
set -euo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
SEC=$1; URL=$2; OUT=data/raw/$SEC; ZIP=$OUT/full/$(basename "$URL")
mkdir -p "$OUT/full"
SIZE=$(curl -sIL -A xenium-fetch/0.1 --max-time 60 "$URL" | grep -i '^content-length' | tail -1 | tr -dc 0-9)
for i in 1 2 3 4 5 6; do
  [ -f "$ZIP" ] && [ "$(stat -c %s "$ZIP")" = "$SIZE" ] && break
  curl -fsSL -A xenium-fetch/0.1 --retry 10 --retry-delay 30 -C - -o "$ZIP" "$URL" || sleep 60
done
[ "$(stat -c %s "$ZIP")" = "$SIZE" ] || { echo "size mismatch"; exit 1; }
echo "$(date -Is)	$URL	full	$SIZE	downloaded	$ZIP" >> data/meta/downloads.log
.env/bin/python -I - "$ZIP" "$OUT" <<'PY'
import os, shutil, sys, zipfile
zp, out = sys.argv[1], sys.argv[2]
want = ["experiment.xenium", "gene_panel.json", "metrics_summary.csv", "cells.parquet", "nucleus_boundaries.parquet",
        "cell_feature_matrix.h5", "cells.zarr.zip", "transcripts.parquet", "morphology_focus.ome.tif"]
z = zipfile.ZipFile(zp)
by = {}
for zi in z.infolist():
    b = zi.filename.rstrip("/").split("/")[-1]
    if b in want and not zi.is_dir():
        by.setdefault(b, []).append(zi)
missing = [w for w in want if w not in by]
print("missing members:", missing)
for w, zis in by.items():
    assert len(zis) == 1, (w, [zi.filename for zi in zis])
    zi, dst = zis[0], os.path.join(out, w)
    if os.path.exists(dst) and os.path.getsize(dst) == zi.file_size:
        print("skip", w); continue
    with z.open(zi) as src, open(dst + ".part", "wb") as f:  # z.open checks CRC32 at EOF
        shutil.copyfileobj(src, f, 16 << 20)
    os.replace(dst + ".part", dst)
    print(f"extracted {w} {zi.file_size} crc32={zi.CRC:08x}")
PY
echo DONE
