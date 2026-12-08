"""AGE SIDE PROJECT (student request 2026-12-07; outside PLAN.md). Nucleus segmentation of one MERSCOPE region.

Input: <exp>/<region>/images/mosaic_DAPI_z<Z>.tif (0.108 um/px, uint16, one focal plane; z3 = mid-section, chosen by eye
on slide A1: z0 is covered in ring artefacts that fool a Laplacian focus metric, z3 nuclei are in focus).
1. Bin 2x2 (mean) -> 0.216 um/px, close to Xenium's 0.2125 um/px DAPI from which the training crops were sampled.
   Saved as data/age/<exp>/<region>/dapi_z<Z>_bin2.npy (uint16).
2. Cellpose 3 'nuclei', diameter 37 px (8 um), default flow/cellprob thresholds, on blocks of BLOCK px with MARGIN px
   overlap; a mask is kept by the block whose core contains its centroid, written where the label image is still 0.
   Prototype (A1 region_0, 332 um tile): every clearly visible nucleus segmented; 51% of cells with >= 20 transcripts get
   exactly one nucleus in z3 (MIP z1-6 57%, CLAHE 58%); most misses are cells with no in-plane nucleus or very dim
   (neuronal-looking) nuclei. Coverage is reported per region by the crops step.
   Labels: data/age/<exp>/<region>/nuclei_z<Z>_bin2.npy (uint32, block_index * 100000 + local id).
Resumable: blocks done are listed in blocks_done.txt; the label and binned arrays are memory-mapped .npy files.
Usage: .cellpose_env/bin/python -I scripts/age/segment.py EXPERIMENT_DIR REGION [--z 3] [--gpu]
"""
import argparse
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../.."))
os.environ.setdefault("CELLPOSE_LOCAL_MODELS_PATH", os.path.join(ROOT, "data/models/cellpose"))

import numpy as np
import tifffile
from scipy import ndimage

BLOCK, MARGIN, DIAM = 2048, 96, 37.0


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def binned(src, dst, rows=4096):
    img = tifffile.memmap(src)
    H, W = (img.shape[0] // 2) * 2, (img.shape[1] // 2) * 2
    if os.path.exists(dst):
        return np.load(dst, mmap_mode="r")
    tmp = dst + ".tmp.npy"
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint16, shape=(H // 2, W // 2))
    for y0 in range(0, H, rows):
        y1 = min(H, y0 + rows)
        a = np.asarray(img[y0:y1, :W], dtype=np.float32)
        out[y0 // 2:y1 // 2] = np.round(a.reshape((y1 - y0) // 2, 2, W // 2, 2).mean((1, 3))).astype(np.uint16)
    out.flush()
    del out
    os.replace(tmp, dst)
    return np.load(dst, mmap_mode="r")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("region")
    ap.add_argument("--z", type=int, default=3)
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    exp = os.path.basename(a.exp.rstrip("/"))
    out = os.path.join(ROOT, "data/age", exp, a.region)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    b = binned(os.path.join(a.exp, a.region, "images", f"mosaic_DAPI_z{a.z}.tif"),
               os.path.join(out, f"dapi_z{a.z}_bin2.npy"))
    H, W = b.shape
    log(f"{exp}/{a.region}: binned {H}x{W} ({time.time() - t0:.0f}s)")
    lab_path = os.path.join(out, f"nuclei_z{a.z}_bin2.npy")
    lab = (np.load(lab_path, mmap_mode="r+") if os.path.exists(lab_path)
           else np.lib.format.open_memmap(lab_path, mode="w+", dtype=np.uint32, shape=(H, W)))
    done_path = os.path.join(out, "blocks_done.txt")
    done = set(open(done_path).read().split()) if os.path.exists(done_path) else set()
    # tissue test: a block is skipped if < 0.5% of a subsample is above background + 10% of the dynamic range
    sub = np.asarray(b[::16, ::16], dtype=np.float32)
    lo, hi = np.percentile(sub, [5, 99.9])
    thr = lo + 0.1 * (hi - lo)
    from cellpose import models
    model = models.Cellpose(gpu=a.gpu, model_type="nuclei")
    blocks = [(by, bx) for by in range(0, H, BLOCK) for bx in range(0, W, BLOCK)]
    n_new = 0
    for i, (by, bx) in enumerate(blocks):
        key = f"{by}_{bx}"
        if key in done:
            continue
        y0, x0 = max(0, by - MARGIN), max(0, bx - MARGIN)
        y1, x1 = min(H, by + BLOCK + MARGIN), min(W, bx + BLOCK + MARGIN)
        win = np.asarray(b[y0:y1, x0:x1], dtype=np.float32)
        if (win[::4, ::4] > thr).mean() >= 0.005:
            m, _, _, _ = model.eval(win, diameter=DIAM, channels=[0, 0])
            if m.max() > 0:
                idx = np.arange(1, m.max() + 1)
                cy, cx = np.array(ndimage.center_of_mass(np.ones_like(m), m, idx)).T
                core = ((cy + y0 >= by) & (cy + y0 < min(H, by + BLOCK)) &
                        (cx + x0 >= bx) & (cx + x0 < min(W, bx + BLOCK)))
                keep = np.zeros(m.max() + 1, bool)
                keep[idx[core]] = True
                sel = keep[m]
                cur = np.asarray(lab[y0:y1, x0:x1])
                put = sel & (cur == 0)
                cur[put] = np.uint32(i) * np.uint32(100000) + m[put].astype(np.uint32)
                lab[y0:y1, x0:x1] = cur
                n_new += int(core.sum())
        lab.flush()
        with open(done_path, "a") as fh:
            fh.write(key + "\n")
        if i % 20 == 0:
            log(f"block {i + 1}/{len(blocks)}; nuclei so far this run {n_new}")
    open(os.path.join(out, f"SEG_DONE_z{a.z}"), "w").write(f"{n_new} nuclei added in last run; {time.time() - t0:.0f}s\n")
    log(f"done: {len(blocks)} blocks in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
