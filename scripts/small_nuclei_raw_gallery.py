"""Diagnostic: are the smallest nuclei real, or segmentation fragments? (student request, 2026-12-02)

Per section, 12 random stored nuclei (8 with mask area < 5 um^2, 4 with 5-8 um^2). For each, three panels:
  1. raw DAPI, 30 um window at the section scale (what the model sees), XOA nucleus outlines: this nucleus cyan,
     other nuclei yellow;
  2. the same window contrast-stretched to its own 0.5-99.5th percentile (to judge faint nuclei), same outlines;
  3. the stored, background-zeroed crop (central 10 um of the 20 um crop, same physical scale as panels 1-2 centre).

Usage: .env/bin/python -I scripts/small_nuclei_raw_gallery.py OUT_DIR SECTION [SECTION ...]
"""
import os
import sys

import h5py
import matplotlib
import numpy as np
import tifffile

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.extract import load_cells  # noqa: E402

WIN_UM = 30.0


def main(out, sections):
    os.makedirs(out, exist_ok=True)
    for sec in sections:
        f = h5py.File(os.path.join(ROOT, "data/h5", f"{sec}.h5"), "r")
        px, scale = f.attrs["pixel_size_um"], f.attrs["norm_dapi"]
        area = f["meta/mask_area_um2"][:]
        rng = np.random.default_rng(0)
        pick = np.r_[rng.choice(np.flatnonzero(area < 5), 8, replace=False),
                     rng.choice(np.flatnonzero((area >= 5) & (area < 8)), 4, replace=False)]
        cells, mask_z = load_cells(os.path.join(ROOT, "data/raw", sec))
        labels = cells["label"].to_numpy()[f["meta/row_in_cells_parquet"][:][pick]]
        cen = f["meta/centroid_px"][:][pick]  # (x, y) native px
        crops = f["images/dapi"][np.sort(pick)]
        crops = crops[np.argsort(np.argsort(pick))]  # back to pick order
        img = tifffile.imread(os.path.join(ROOT, "data/raw", sec, "morphology_focus.ome.tif"), level=0)
        h = int(WIN_UM / 2 / px)
        fig, ax = plt.subplots(3, 12, figsize=(19, 5.6))
        for k in range(len(pick)):
            r, c = divmod(k, 4)
            x, y = int(round(cen[k][0])), int(round(cen[k][1]))
            w = img[y - h:y + h, x - h:x + h].astype(np.float32)
            lab = mask_z[y - h:y + h, x - h:x + h]
            own = lab == labels[k]
            other = (lab > 0) & ~own
            lo, hi = np.percentile(w, [0.5, 99.5])
            panels = [np.clip(w / scale, 0, 1), np.clip((w - lo) / max(hi - lo, 1), 0, 1)]
            for j, p in enumerate(panels):
                a = ax[r, 3 * c + j]
                a.imshow(p, cmap="gray", vmin=0, vmax=1)
                a.contour(other, levels=[0.5], colors="yellow", linewidths=0.4)
                a.contour(own, levels=[0.5], colors="cyan", linewidths=0.6)
            a = ax[r, 3 * c + 2]
            a.imshow(crops[k][28:84, 28:84], cmap="gray", vmin=0, vmax=255,
                     extent=(h - 5 / px, h + 5 / px, h + 5 / px, h - 5 / px))
            a.set_xlim(0, 2 * h), a.set_ylim(2 * h, 0)
            ax[r, 3 * c].set_title(f"{area[pick[k]]:.1f} µm²  n={f['meta/total_counts_cell'][pick[k]]}", fontsize=7, loc="left")
            for j in range(3):
                ax[r, 3 * c + j].set_xticks([]), ax[r, 3 * c + j].set_yticks([])
        for j, t in enumerate(["raw, section scale", "raw, stretched", "stored crop"]):
            ax[0, j].set_xlabel(t, fontsize=7), ax[0, j].xaxis.set_label_position("top")
        fig.suptitle(f"{sec}: small nuclei (first 8 < 5 µm², last 4 5–8 µm²). Window 30 µm; cyan = this nucleus, "
                     f"yellow = other XOA nuclei", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"small_nuclei_raw_{sec}.png"), dpi=120)
        plt.close(fig)
        del img
        print("done", sec, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
