"""AGE SIDE PROJECT (student request 2026-12-07; outside PLAN.md). Segmented MERSCOPE region -> h5 of nucleus crops in the
same format and recipe as src/extract.py, plus a per-row annotation table.

Inputs: data/age/<exp>/<region>/{dapi_z3_bin2.npy, nuclei_z3_bin2.npy} (scripts/age/segment.py), the region's provided
Cellpose whole-cell polygons and cell_by_gene, and the authors' processed AnnData (Zenodo 13883177; obs index
"<EntityID>-<mouse_id>", with mouse_id, age, cohort, slide_id, celltype, region, subregion).
1. Nuclei: relabel sequentially; centroid, area, R (max distance from the mask centroid to a boundary pixel; the Xenium
   R used polygon vertices) from the binned label image (0.216 um/px).
2. Cell assignment: a nucleus belongs to the provided cell polygon (same z) containing its centroid. Kept: cells with
   exactly one nucleus (as Xenium's single-nucleus rule) that are in the authors' AnnData (their QC + annotation).
   The region's mouse = the mouse of the matched AnnData cells; refuses if < 99% agree.
3. Crops: src.extract.Cropper (20 um window -> 112 px, mask dilated 2 output px, zero outside), scale = 99.5th
   percentile of all within-nucleus pixels of the region (the per-section rule), dapi_stretched on a 30 um window.
   R > R_max is excluded here; area and dim filters are applied at load time (configs/data.yaml), as for Xenium.
Outputs: data/age/h5/<slide>_<region>_m<mouse>.h5 (images/dapi, masks/nucleus, expr/counts_cell, expr/genes, meta/*)
and <same>.cells.parquet (row, cell_id, mouse_id, age, cohort, slide_id, celltype, region, subregion), funnel json.
Usage: .env/bin/python -I -m scripts.age.crops EXPERIMENT_DIR REGION [--z 3]
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
sys.path.insert(0, ROOT)
import anndata as ad
import h5py
import numpy as np
import pandas as pd
import shapely
import yaml
from scipy import ndimage
from skimage.segmentation import find_boundaries, relabel_sequential

from src.extract import Cropper

H5AD = [os.path.join(ROOT, "data/merfish_mousebrain/zenodo_13883177", f) for f in ("aging_coronal.h5ad", "exercise.h5ad")]


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("region")
    ap.add_argument("--z", type=int, default=3)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs/extract.yaml")))
    exp = os.path.basename(a.exp.rstrip("/"))
    rd = os.path.join(a.exp, a.region)
    wd = os.path.join(ROOT, "data/age", exp, a.region)
    if not os.path.exists(os.path.join(wd, f"SEG_DONE_z{a.z}")):
        raise SystemExit("segmentation not finished")
    A = np.loadtxt(os.path.join(rd, "images/micron_to_mosaic_pixel_transform.csv"))
    px = 2.0 / A[0, 0]  # um per binned px
    if abs(A[0, 0] - A[1, 1]) / A[0, 0] > 1e-3 or A[0, 1] or A[1, 0]:
        raise ValueError("transform is not a pure scale + shift")
    img = np.load(os.path.join(wd, f"dapi_z{a.z}_bin2.npy"))
    lab, _, _ = relabel_sequential(np.load(os.path.join(wd, f"nuclei_z{a.z}_bin2.npy")))
    n = int(lab.max())
    log(f"{exp}/{a.region}: {n} nuclei, image {img.shape}, {px:.4f} um/px")
    objs = ndimage.find_objects(lab)
    cy = np.empty(n); cx = np.empty(n); area = np.empty(n, np.int64); R = np.empty(n)
    for i, sl in enumerate(objs):
        m = lab[sl] == i + 1
        yy, xx = np.nonzero(m)
        cy[i], cx[i], area[i] = yy.mean() + sl[0].start, xx.mean() + sl[1].start, len(yy)
        # pad by 1 px so pixels on the bounding-box edge count as boundary (and boxes the mask fills are not empty)
        by, bx = np.nonzero(find_boundaries(np.pad(m, 1), mode="inner"))
        R[i] = np.sqrt(((by - 1 + sl[0].start - cy[i]) ** 2 + (bx - 1 + sl[1].start - cx[i]) ** 2).max()) * px
    # nucleus centroid -> micron space: mosaic px = A @ [um, 1]; binned px = mosaic px / 2
    um_x = (cx * 2 - A[0, 2]) / A[0, 0]
    um_y = (cy * 2 - A[1, 2]) / A[1, 1]
    cells = pd.read_parquet(os.path.join(rd, "Cellpose_DAPI_polyT/cellpose_micron_space.parquet"),
                            columns=["EntityID", "ZIndex", "Geometry"])
    cells = cells[cells.ZIndex == a.z].reset_index(drop=True)
    geom = shapely.from_wkb(cells.Geometry.to_numpy())
    ci, ni = shapely.STRtree(geom).query(shapely.points(um_x, um_y), predicate="within")
    # ci: index into points (nuclei), ni: index into polygons -> query(points, within) returns (point idx, poly idx)
    nuc_cell = pd.DataFrame({"nuc": ci, "ent": cells.EntityID.to_numpy()[ni]}).drop_duplicates("nuc")
    per_cell = nuc_cell.groupby("ent").size()
    single = nuc_cell[nuc_cell.ent.map(per_cell).eq(1)]
    funnel = dict(nuclei=n, nuclei_in_a_cell=int(nuc_cell.nuc.nunique()), cells_at_z=int(len(cells)),
                  cells_with_1_nucleus=int((per_cell == 1).sum()), cells_with_2plus=int((per_cell > 1).sum()))
    # authors' annotation
    obs = []
    for f in H5AD:
        if os.path.exists(f + ".md5ok"):  # written only after the md5 matched the Zenodo record
            o = ad.read_h5ad(f, backed="r").obs[["mouse_id", "age", "cohort", "slide_id", "celltype", "region",
                                                   "subregion", "center_x", "center_y"]].copy()
            o["ent"] = o.index.str.rsplit("-", n=1).str[0].astype(np.int64)
            o["source"] = os.path.basename(f)
            obs.append(o)
    obs = pd.concat(obs)
    # EntityIDs are not unique across regions/slides: match on EntityID AND position (authors' center_x/y vs this
    # region's cell metadata, < 1 um). Checked on A10 r0 (100% of the right mouse, 0 others) and A6 r0 / A8 r1.
    meta = pd.read_csv(os.path.join(rd, "Cellpose_DAPI_polyT/cellpose_cell_metadata.csv"),
                       usecols=["EntityID", "center_x", "center_y"])
    hit = obs.reset_index().merge(meta, left_on="ent", right_on="EntityID", suffixes=("", "_m"))
    hit = hit[np.hypot(hit.center_x - hit.center_x_m, hit.center_y - hit.center_y_m) < 1.0]
    hit = hit[hit.ent.isin(cells.EntityID)].set_index(obs.index.name or "index")
    funnel["annotated_rejected_by_position"] = int(obs.ent.isin(cells.EntityID).sum() - len(hit))
    mice = hit.mouse_id.astype(str).value_counts()
    if len(mice) == 0 or mice.iloc[0] / mice.sum() < 0.99:
        raise SystemExit(f"region does not map to one mouse: {mice.head().to_dict()}")
    mouse = mice.index[0]
    hit = hit[hit.mouse_id.astype(str) == mouse].drop_duplicates("ent").set_index("ent")
    keep = single[single.ent.isin(hit.index)].copy()
    keep = keep[R[keep.nuc.to_numpy()] <= cfg["R_max_um"]]
    funnel.update(mouse=mouse, annotated_cells_in_region=int(len(hit)),
                  annotated_cells_with_1_nucleus=int(single.ent.isin(hit.index).sum()), kept_R=int(len(keep)),
                  frac_annotated_with_nucleus=float(single.ent.isin(hit.index).sum() / max(len(hit), 1)))
    log(f"funnel so far {funnel}")
    # per-region scale: 99.5th percentile of within-nucleus pixels
    hist = np.bincount(img[lab > 0].ravel(), minlength=65536)
    scale = int(np.searchsorted(np.cumsum(hist) / hist.sum(), cfg["norm_percentile"] / 100))
    cropper = Cropper(cfg, px)
    N = len(keep)
    out_px = cfg["out_px"]
    imgs = np.zeros((N, out_px, out_px), np.uint8); masks = np.zeros_like(imgs)
    cen = np.full((N, 2), np.nan); npx = np.zeros(N, np.int32); clipped = np.zeros(N, bool)
    vis = np.full((N, 3), np.nan, np.float32); ok = np.zeros(N, bool)
    for k, nuc in enumerate(keep.nuc.to_numpy()):
        res, why = cropper.crop(img, lab, nuc + 1, cy[nuc], cx[nuc], scale)
        if res is None:
            continue
        imgs[k], masks[k] = res["img"], res["mask"]
        cen[k] = (res["cx"], res["cy"]); npx[k], clipped[k] = res["npx"], res["clipped"]
        vis[k] = (res["dapi_med"], res["win_lo"], res["win_hi"]); ok[k] = True
    funnel.update(stored=int(ok.sum()), edge_or_no_mask=int((~ok).sum()), scale=scale)
    keep = keep[ok].reset_index(drop=True)
    ann = hit.loc[keep.ent.to_numpy()].reset_index()
    slide = str(ann.slide_id.iloc[0])
    name = f"{slide}_{a.region}_m{mouse}"
    od = os.path.join(ROOT, "data/age/h5")
    os.makedirs(od, exist_ok=True)
    out = os.path.join(od, f"{name}.h5")
    # whole-cell counts (provided cell_by_gene), for later expression controls
    cbg = pd.read_csv(os.path.join(rd, "Cellpose_DAPI_polyT/cellpose_cell_by_gene.csv"), index_col=0)
    genes = [g for g in cbg.columns if not g.startswith("Blank")]
    X = cbg.loc[keep.ent.to_numpy(), genes].to_numpy(np.int32)
    v = vis[ok]
    with h5py.File(out + ".tmp", "w") as f:
        kw = dict(compression="gzip", compression_opts=4)
        f.create_dataset("images/dapi", data=imgs[ok], chunks=(64, out_px, out_px), **kw)
        f.create_dataset("masks/nucleus", data=masks[ok], chunks=(64, out_px, out_px), **kw)
        f.create_dataset("expr/counts_cell", data=X, chunks=(1024, len(genes)), **kw)
        f.create_dataset("expr/genes", data=np.array(genes, dtype="S"))
        mg = f.create_group("meta")
        mg["cell_id"] = np.array(keep.ent.astype(str).to_numpy(), dtype="S")
        mg["centroid_px"] = cen[ok].astype(np.float32)
        mg["centroid_um"] = np.c_[um_x[keep.nuc], um_y[keep.nuc]].astype(np.float32)
        mg["R_um"] = R[keep.nuc].astype(np.float32)
        mg["mask_area_px_native"] = npx[ok]
        mg["mask_area_um2"] = (npx[ok] * px * px).astype(np.float32)
        mg["mask_touches_crop_edge"] = clipped[ok]
        mg["dapi_median_raw"] = v[:, 0]
        mg["dapi_median_rel"] = (v[:, 0] / scale).astype(np.float32)
        mg["context_p005_raw"], mg["context_p995_raw"] = v[:, 1], v[:, 2]
        mg["dapi_stretched"] = ((v[:, 0] - v[:, 1]) / np.maximum(v[:, 2] - v[:, 1], 1)).astype(np.float32)
        f.attrs.update(dict(section=name, experiment=exp, region=a.region, z=a.z, pixel_size_um=px, scale=scale,
                            mouse_id=mouse, platform="MERSCOPE", note="age side project; binned 2x2, Cellpose nuclei"))
    os.replace(out + ".tmp", out)
    ann.insert(0, "row", np.arange(len(ann)))
    ann = ann.rename(columns={"ent": "cell_id"})
    ann["cell_id"] = ann["cell_id"].astype(str)
    for c in ann.columns:
        if str(ann[c].dtype) == "category":
            ann[c] = ann[c].astype(str)
    ann.to_parquet(os.path.join(od, f"{name}.cells.parquet"), index=False)
    json.dump(funnel, open(os.path.join(od, f"{name}.funnel.json"), "w"), indent=1)
    log(f"wrote {out}: {len(ann)} nuclei; funnel {funnel}")


if __name__ == "__main__":
    main()
