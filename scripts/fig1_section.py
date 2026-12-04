"""Figure 1 inputs for one section: nucleus radius R (panel b) and a pool of example nuclei (panel a).

R (only for sections without results/boxsize/R_<section>.parquet, i.e. Tier 2): same definition and code as src/boxsize.py
(polygon_stats: R = max distance from the polygon's area centroid to a boundary vertex) and the same nucleus population that
src/extract.py applies the R filter to: one polygon per cell; in XOA 2.0 (zarr v6) bundles, only cells with exactly one
nucleus (cells with 0 or 2+ nuclei are removed by the separate "single_nucleus" criterion). For v6 bundles that have
label_id, R is also computed per nucleus polygon over ALL nuclei (R_allnuc_*), for reference only.
  -> results/fig1/R/R_<section>.parquet (cell_id, R_um, area_um2), results/fig1/R/info_<section>.json

Crop pool: 24 nuclei drawn at random (seed 0) among stored nuclei that pass the load-time filters (src.filters.keep_mask,
configs/data.yaml), i.e. nuclei the models train on / are evaluated on. Per nucleus:
  raw_NN.png         native-resolution DAPI, 40 um window centred on the mask centroid, contrast = raw / norm_dapi clipped
                     to [0, 1] (the same scale as the stored crop), with the 20 um crop box in red
  crop_NN.png        the stored 112 x 112 zeroed crop (images/dapi from the h5, unchanged)
  crop_outline_NN.png  the same crop with the stored (dilated) mask outline in cyan
  contact_sheet.png  all 24 pairs with cell ids;  index.csv  one row per nucleus
  -> results/fig1/crops/<section>/

Usage: .env/bin/python scripts/fig1_section.py SECTION
"""
import csv
import json
import os
import sys

import h5py
import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.boxsize import polygon_stats, tissue_of  # noqa: E402
from src.extract import as_str, find_dapi, load_cells, open_image  # noqa: E402
from src.filters import keep_mask  # noqa: E402

N_PICK, SEED, WIN_UM, CROP_UM = 24, 0, 40.0, 20.0


def radius(sec):
    out = os.path.join(ROOT, "results/fig1/R")
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(ROOT, "results/boxsize", f"R_{sec}.parquet")) or \
            os.path.exists(os.path.join(out, f"info_{sec}.json")):
        return
    raw = os.path.join(ROOT, "data/raw", sec)
    cells, _ = load_cells(raw)
    nb_all = pd.read_parquet(os.path.join(raw, "nucleus_boundaries.parquet"))
    nb_all = nb_all.assign(cell_id=as_str(nb_all["cell_id"]))
    single = cells["n_nuclei"].to_numpy() == 1
    info = dict(section=sec, tissue=tissue_of(sec), n_cells=len(cells), n_single_nucleus=int(single.sum()),
                v6=bool(not single.all()))
    nb = nb_all
    if not single.all():
        nb = nb_all[nb_all["cell_id"].isin(set(cells["cell_id"].to_numpy()[single]))]
        if "label_id" in nb_all.columns:  # reference: R over every nucleus polygon (multi-nucleus cells included)
            a = polygon_stats(nb_all.assign(cell_id=nb_all["label_id"].to_numpy()))
            info.update(R_allnuc_n=len(a), R_allnuc_frac_excluded=float((a["R_um"] > 10).mean()))
    st = polygon_stats(nb)
    st[["cell_id", "R_um", "area_um2"]].to_parquet(os.path.join(out, f"R_{sec}.parquet"), index=False)
    info.update(population="one polygon per cell" + ("; single-nucleus cells only (zarr v6)" if info["v6"] else ""),
                n_nuclei=len(st), n_excluded=int((st["R_um"] > 10).sum()),
                frac_excluded=float((st["R_um"] > 10).mean()), R_median=float(st["R_um"].median()))
    json.dump(info, open(os.path.join(out, f"info_{sec}.json"), "w"), indent=1)
    print("R:", info)


def to_rgb(g):
    return np.repeat(g[..., None], 3, -1)


def crops(sec):
    from PIL import Image
    from scipy.ndimage import binary_erosion
    out = os.path.join(ROOT, "results/fig1/crops", sec)
    if os.path.exists(os.path.join(out, "index.csv")):
        return
    os.makedirs(out, exist_ok=True)
    fcfg = yaml.safe_load(open(os.path.join(ROOT, "configs/data.yaml")))
    meta = {r["section_name"]: r for r in csv.DictReader(open(os.path.join(ROOT, "data/meta/sections.csv")))}[sec]
    with h5py.File(os.path.join(ROOT, "data/h5", f"{sec}.h5"), "r") as f:
        a = dict(f.attrs)
        keep = np.flatnonzero(keep_mask(f["meta"], fcfg))
        pick = np.sort(np.random.default_rng(SEED).choice(keep, min(N_PICK, len(keep)), replace=False))
        imgs, masks = f["images/dapi"][pick], f["masks/nucleus"][pick]
        org, cen = f["meta/crop_origin_px"][pick], f["meta/centroid_px"][pick]
        cid = [c.decode() for c in f["meta/cell_id"][pick]]
        area, dstr = f["meta/mask_area_um2"][pick], f["meta/dapi_stretched"][pick]
    px, scale = float(a["pixel_size_um"]), float(a["norm_dapi"])
    img = open_image(find_dapi(os.path.join(ROOT, "data/raw", sec))[0])
    H, W = img.shape
    hw, box = int(round(WIN_UM / 2 / px)), CROP_UM / px
    rows, pairs = [], []
    for j, i in enumerate(pick):
        cx, cy = int(round(cen[j][0])), int(round(cen[j][1]))
        y0, x0 = cy - hw, cx - hw
        win = np.zeros((2 * hw + 1, 2 * hw + 1), np.float32)  # zero-padded where the window leaves the image
        ya, yb, xa, xb = max(0, y0), min(H, y0 + 2 * hw + 1), max(0, x0), min(W, x0 + 2 * hw + 1)
        win[ya - y0:yb - y0, xa - x0:xb - x0] = img[ya:yb, xa:xb]
        g = (np.clip(win / scale, 0, 1) * 255).round().astype(np.uint8)
        rgb = to_rgb(g)
        bx0, by0 = org[j][0] - x0, org[j][1] - y0  # crop box, window coords
        r0, r1 = int(round(by0)), int(round(by0 + box))
        c0, c1 = int(round(bx0)), int(round(bx0 + box))
        for t in (0, 1):  # 2 px red outline
            rgb[np.clip([r0 + t, r1 - t], 0, rgb.shape[0] - 1), max(0, c0):min(rgb.shape[1], c1 + 1)] = (255, 0, 0)
            rgb[max(0, r0):min(rgb.shape[0], r1 + 1), np.clip([c0 + t, c1 - t], 0, rgb.shape[1] - 1)] = (255, 0, 0)
        crop = imgs[j]
        edge = (masks[j] > 0) & ~binary_erosion(masks[j] > 0)
        co = to_rgb(crop.copy())
        co[edge] = (0, 255, 255)
        fr, fc, fo = f"raw_{j:02d}.png", f"crop_{j:02d}.png", f"crop_outline_{j:02d}.png"
        Image.fromarray(rgb).save(os.path.join(out, fr))
        Image.fromarray(crop).save(os.path.join(out, fc))
        Image.fromarray(co).save(os.path.join(out, fo))
        pairs.append((rgb, crop, cid[j]))
        rows.append(dict(section=sec, tissue=tissue_of(sec), species=meta["species"], panel=meta["panel_id"],
                         role=meta["role"], h5_row=int(i), cell_id=cid[j], mask_area_um2=float(area[j]),
                         dapi_stretched=float(dstr[j]), raw_png=f"results/fig1/crops/{sec}/{fr}",
                         crop_png=f"results/fig1/crops/{sec}/{fc}", crop_outline_png=f"results/fig1/crops/{sec}/{fo}",
                         raw_window_um=WIN_UM, pixel_size_um=px, norm_dapi=scale))
    del img
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(6, 8, figsize=(16, 13))
    for k, (rgb, crop, c) in enumerate(pairs):
        r, q = divmod(k, 4)
        ax[r, 2 * q].imshow(rgb)
        ax[r, 2 * q].set_title(c, fontsize=7)
        ax[r, 2 * q + 1].imshow(crop, cmap="gray", vmin=0, vmax=255)
    for x in ax.flat:
        x.set_xticks([]), x.set_yticks([])
    fig.suptitle(f"{sec} ({meta['role']}): raw DAPI, 40 um window, red = 20 um crop | stored zeroed 112 px crop; "
                 f"contrast = raw / {scale:g}", fontsize=10)
    fig.savefig(os.path.join(out, "contact_sheet.png"), dpi=80, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(out, "index.csv"), index=False)  # written last = section done
    print(f"crops: {len(rows)} nuclei -> {out}")


def funnel(sec):
    """Sequential nucleus funnel for the filter panel. Extraction-time criteria are recomputed exactly as in src/extract.py
    (each cell is attributed to the FIRST criterion it fails, in the order below) over all cells of the section; the
    independent pass counts are checked against the h5 'funnel' attr. Load-time filters are counted on the stored rows
    (a seeded random sample of eligible nuclei for capped training sections; all eligible nuclei for held-out sections).
      -> results/fig1/funnel/<section>.json"""
    from src.extract import load_matrix
    out = os.path.join(ROOT, "results/fig1/funnel")
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, f"{sec}.json")
    if os.path.exists(p):
        return
    raw = os.path.join(ROOT, "data/raw", sec)
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs/extract.yaml")))
    fcfg = yaml.safe_load(open(os.path.join(ROOT, "configs/data.yaml")))
    cells, _ = load_cells(raw)
    X, _, _ = load_matrix(raw, cells["cell_id"].to_numpy())
    total = np.asarray(X.sum(1)).ravel()
    del X
    nb = pd.read_parquet(os.path.join(raw, "nucleus_boundaries.parquet"))
    single = cells["n_nuclei"].to_numpy() == 1
    if not single.all():
        nb = nb.assign(cell_id=as_str(nb["cell_id"]))
        nb = nb[nb["cell_id"].isin(set(cells["cell_id"].to_numpy()[single]))]
    st = polygon_stats(nb)
    st["cell_id"] = as_str(st["cell_id"])
    st = st.set_index("cell_id").reindex(cells["cell_id"])
    has_nuc = st["R_um"].notna().to_numpy() & (cells["nucleus_area"].fillna(0).to_numpy() > 0)
    crit = {"has_nucleus": has_nuc, "single_nucleus": single, "counts>=min": total >= cfg["min_counts"],
            "R<=R_max": st["R_um"].fillna(np.inf).to_numpy() <= cfg["R_max_um"]}
    with h5py.File(os.path.join(ROOT, "data/h5", f"{sec}.h5"), "r") as f:
        stored_f = json.loads(f.attrs["funnel"])
        area = f["meta/mask_area_um2"][:]
        dstr = f["meta/dapi_stretched"][:]
    for k, v in crit.items():  # reproduces extraction?
        if k in stored_f and int(v.sum()) != stored_f[k]:
            raise ValueError(f"{sec}: recomputed {k} = {int(v.sum())} != stored funnel {stored_f[k]}")
    # sequential attribution: 2+ nuclei first (XOA 2.0; those cells have no polygon in the single-nucleus set, so they would
    # otherwise be counted as "no nucleus"), then no nucleus (0 nuclei / no polygon / area 0), low counts, R
    order = {"single_nucleus": cells["n_nuclei"].to_numpy() < 2, "has_nucleus": has_nuc,
             "counts>=min": crit["counts>=min"], "R<=R_max": crit["R<=R_max"]}
    alive = np.ones(len(cells), bool)
    seq = {}
    for k, v in order.items():
        seq[f"fail_{k}"] = int((alive & ~v).sum())
        alive &= v
    small = area < fcfg["min_mask_area_um2"]
    dim = ~small & (dstr < fcfg["min_dapi_stretched"])
    res = dict(section=sec, tissue=tissue_of(sec), n_cells=len(cells), **seq, eligible=int(alive.sum()),
               candidates=stored_f["candidates"], edge_or_no_mask=stored_f["edge"] + stored_f["no_mask"],
               stored=stored_f["stored"], load_small_area=int(small.sum()), load_dim=int(dim.sum()),
               load_kept=int((~small & ~dim).sum()), capped=stored_f["candidates"] < stored_f["eligible"])
    json.dump(res, open(p, "w"), indent=1)
    print("funnel:", res)


if __name__ == "__main__":
    s = sys.argv[1]
    funnel(s)
    if "--funnel-only" in sys.argv:
        sys.exit(0)
    radius(s)
    crops(s)
