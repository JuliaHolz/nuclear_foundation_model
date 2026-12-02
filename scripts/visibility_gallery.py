"""Diagnostic for choosing the min `dapi_stretched` threshold (student request, 2026-12-02).

dapi_stretched = median raw DAPI inside the nucleus mask, stretched to its 30 um context window:
(median - p0.5) / (p99.5 - p0.5). ~0 = the mask sits on background; high = a nucleus visible against its surroundings.

Per section, among nuclei with mask area >= MIN_AREA: rows = bins of dapi_stretched, 4 random nuclei per bin, each shown as
(raw at section scale | raw stretched to the 30 um window | stored crop), with XOA outlines (cyan = this nucleus,
yellow = others). Also writes a histogram of dapi_stretched per section and a table of the fraction below each candidate.

Usage: .env/bin/python -I scripts/visibility_gallery.py OUT_DIR SECTION [SECTION ...]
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

MIN_AREA = 8.0
BINS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 1.01]
CANDIDATES = [0.05, 0.10, 0.15, 0.20]
WIN_UM = 30.0
PER_BIN = 4


def main(out, sections):
    os.makedirs(out, exist_ok=True)
    table = []
    hist = {}
    for sec in sections:
        f = h5py.File(os.path.join(ROOT, "data/h5", f"{sec}.h5"), "r")
        px, scale = f.attrs["pixel_size_um"], f.attrs["norm_dapi"]
        area = f["meta/mask_area_um2"][:]
        vis = f["meta/dapi_stretched"][:]
        keep = area >= MIN_AREA
        hist[sec] = vis[keep]
        table.append((sec, int(keep.sum()), [float(np.mean(vis[keep] < t)) for t in CANDIDATES]))
        rng = np.random.default_rng(0)
        picks, rows = [], []
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            idx = np.flatnonzero(keep & (vis >= lo) & (vis < hi))
            sel = rng.choice(idx, min(PER_BIN, len(idx)), replace=False) if len(idx) else []
            picks += list(sel)
            rows += [(lo, hi)] * len(sel)
        picks = np.array(picks)
        cells, mask_z = load_cells(os.path.join(ROOT, "data/raw", sec))
        labels = cells["label"].to_numpy()[f["meta/row_in_cells_parquet"][:][picks]]
        cen = f["meta/centroid_px"][:][picks]
        order = np.argsort(picks)
        crops = np.empty((len(picks), 112, 112), np.uint8)
        crops[order] = f["images/dapi"][picks[order]]
        img = tifffile.imread(os.path.join(ROOT, "data/raw", sec, "morphology_focus.ome.tif"), level=0)
        h = int(WIN_UM / 2 / px)
        nrow = len(BINS) - 1
        fig, ax = plt.subplots(nrow, 3 * PER_BIN, figsize=(19, 1.75 * nrow + 0.6))
        for a in ax.flat:
            a.set_xticks([]), a.set_yticks([])
        slot = {}
        for k in range(len(picks)):
            r = BINS.index(rows[k][0])
            c = slot.get(r, 0)
            slot[r] = c + 1
            x, y = int(round(cen[k][0])), int(round(cen[k][1]))
            ys, xs = max(0, y - h), max(0, x - h)
            w = img[ys:y + h, xs:x + h].astype(np.float32)
            lab = mask_z[ys:y + h, xs:x + h]
            own, other = lab == labels[k], (lab > 0) & (lab != labels[k])
            lo, hi = np.percentile(w, [0.5, 99.5])
            for j, p in enumerate([np.clip(w / scale, 0, 1), np.clip((w - lo) / max(hi - lo, 1), 0, 1)]):
                a = ax[r, 3 * c + j]
                a.imshow(p, cmap="gray", vmin=0, vmax=1)
                a.contour(other, levels=[0.5], colors="yellow", linewidths=0.4)
                a.contour(own, levels=[0.5], colors="cyan", linewidths=0.6)
            ax[r, 3 * c + 2].imshow(crops[k], cmap="gray", vmin=0, vmax=255)
            ax[r, 3 * c].set_title(f"s={vis[picks[k]]:.2f} {area[picks[k]]:.0f}µm² n={f['meta/total_counts_cell'][picks[k]]}",
                                   fontsize=6.5, loc="left")
        for r in range(nrow):
            ax[r, 0].set_ylabel(f"{BINS[r]:.2f}–{min(BINS[r + 1], 1):.2f}", fontsize=8)
        fig.suptitle(f"{sec}: nuclei ≥ {MIN_AREA} µm² by dapi_stretched (rows). Each: raw (section scale) | raw stretched "
                     f"(30 µm window) | stored crop (20 µm). Cyan = this nucleus, yellow = others", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"visibility_{sec}.png"), dpi=110)
        plt.close(fig)
        del img
        print("done", sec, flush=True)
    fig, axs = plt.subplots(len(hist), 1, figsize=(6, 1.6 * len(hist)), sharex=True)
    for a, (sec, v) in zip(np.atleast_1d(axs), hist.items()):
        a.hist(v, bins=100, range=(-0.05, 1))
        for t in CANDIDATES:
            a.axvline(t, color="r", ls="--", lw=0.6)
        a.set_title(sec, fontsize=8)
    np.atleast_1d(axs)[-1].set_xlabel(f"dapi_stretched (nuclei ≥ {MIN_AREA} µm²); red = candidate thresholds")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "dapi_stretched_hist.png"), dpi=120)
    with open(os.path.join(out, "frac_below.tsv"), "w") as fo:
        fo.write("section\tn_area_ok\t" + "\t".join(f"frac<{t}" for t in CANDIDATES) + "\n")
        for sec, n, fr in table:
            fo.write(f"{sec}\t{n}\t" + "\t".join(f"{x:.4f}" for x in fr) + "\n")
            print(sec, n, " ".join(f"<{t}: {x:.2%}" for t, x in zip(CANDIDATES, fr)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
