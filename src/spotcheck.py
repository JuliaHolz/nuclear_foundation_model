"""Spot check of an extracted section (brief: "spot check of 20 crops" before deleting raw data).

Figure: for 20 random stored nuclei, row 1 = raw DAPI around the nucleus (native px, contrast by section scale) with the
20 um box in red; row 2 = the stored zeroed 112 px crop with the mask outline. Also prints consistency checks on the
counts and saves a histogram of nucleus mask area (used to choose the min-area filter).

Usage: .env/bin/python -m src.spotcheck data/h5/SECTION.h5 OUT_DIR
"""
import json
import os
import sys

import h5py
import matplotlib
import numpy as np
import tifffile

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.extract import find_dapi  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(h5path, out):
    os.makedirs(out, exist_ok=True)
    f = h5py.File(h5path, "r")
    a = dict(f.attrs)
    sec, px, scale = a["section"], a["pixel_size_um"], a["norm_dapi"]
    n = f["images/dapi"].shape[0]
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(n, min(20, n), replace=False))
    imgs, masks = f["images/dapi"][pick], f["masks/nucleus"][pick]
    org = f["meta/crop_origin_px"][pick]
    cid = [c.decode() for c in f["meta/cell_id"][pick]]
    raw = tifffile.imread(find_dapi(os.path.join(ROOT, "data/raw", sec))[0], level=0)
    box = 20.0 / px
    fig, ax = plt.subplots(4, 10, figsize=(20, 8.6))
    for j, i in enumerate(range(len(pick))):
        r, c = divmod(j, 10)
        x0, y0 = org[i]
        pad = 20
        ys, xs = int(y0) - pad, int(x0) - pad
        w = raw[ys:ys + int(box) + 2 * pad, xs:xs + int(box) + 2 * pad]
        a0 = ax[2 * r, c]
        a0.imshow(np.clip(w / scale, 0, 1), cmap="gray", vmin=0, vmax=1)
        a0.add_patch(plt.Rectangle((x0 - xs, y0 - ys), box, box, fill=False, ec="red", lw=0.8))
        a0.set_title(cid[i], fontsize=6)
        a1 = ax[2 * r + 1, c]
        a1.imshow(imgs[i], cmap="gray", vmin=0, vmax=255)
        a1.contour(masks[i], levels=[0.5], colors="cyan", linewidths=0.5)
        for aa in (a0, a1):
            aa.set_xticks([]), aa.set_yticks([])
    fig.suptitle(f"{sec}: raw DAPI with 20 um box (rows 1, 3) and stored crop + mask (rows 2, 4); scale = {scale}",
                 fontsize=10)
    fig.savefig(os.path.join(out, "spotcheck.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)

    area = f["meta/mask_area_um2"][:]
    fig, axh = plt.subplots(figsize=(5, 3))
    axh.hist(area, bins=200, range=(0, np.percentile(area, 99.9)))
    axh.set_xlabel("nucleus mask area (um^2)"), axh.set_ylabel("nuclei"), axh.set_title(sec, fontsize=9)
    fig.savefig(os.path.join(out, "area_hist.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    cc, cn = f["expr/counts_cell"][:], f["expr/counts_nucleus"][:]
    ims = f["images/dapi"][: min(n, 5000)]
    mks = f["masks/nucleus"][: min(n, 5000)]
    checks = {
        "n": int(n),
        "row sums == total_counts_cell": bool((cc.sum(1) == f["meta/total_counts_cell"][:]).all()),
        "min total counts": int(cc.sum(1).min()),
        "frac (cell,gene) with nucleus > cell counts": float((cn > cc).mean()),
        "median nucleus/cell count fraction": float(np.median(cn.sum(1) / cc.sum(1))),
        "pixels outside mask all zero": bool((ims[mks == 0] == 0).all()),
        "frac in-mask pixels saturated (255)": float((ims[mks == 1] == 255).mean()),
        "median mask area um2 (crop, dilated)": float(np.median(mks.sum((1, 2)) * (20 / 112) ** 2)),
        "median mask area um2 (native, undilated)": float(np.median(area)),
        "median XOA nucleus_area um2": float(np.median(f["meta/nucleus_area_um2_xoa"][:])),
        "mask touches crop edge": int(f["meta/mask_touches_crop_edge"][:].sum()),
        "funnel": json.loads(a["funnel"]),
    }
    json.dump(checks, open(os.path.join(out, "checks.json"), "w"), indent=1)
    for k, v in checks.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
