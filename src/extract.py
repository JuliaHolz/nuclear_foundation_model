"""One Xenium bundle -> one HDF5 of zeroed, fixed-scale nucleus crops + masks + counts + metadata.

Pipeline for a section (brief: Preprocessing 1-7):
  1. Cells: cells.parquet order; nucleus label in cells.zarr mask; polygon centroid and R from nucleus_boundaries.
  2. Counts: whole-cell counts from cell_feature_matrix.h5 (Gene Expression features only, i.e. no control probes or
     codewords); nucleus-only counts rebuilt from transcripts.parquet (overlaps_nucleus == 1, qv >= 20).
  3. Eligible: total panel counts >= min_counts, has a nucleus, R <= R_max_um, crop window inside the image.
     Eligible nuclei are put in a random order (seed from config + section name); training sections keep the first
     max_nuclei_train, held-out sections keep all.
  4. Normalisation (pass 1 over the image): histogram of DAPI values over all pixels inside any nucleus mask, at native
     resolution -> 99.5th percentile = this section's scale.
  5. Crops (pass 2, image read in horizontal strips): centre = centroid of this nucleus's mask pixels. A 20 um square
     around it is resampled to 112 x 112 (image bilinear, masks nearest neighbour). Sampling the output grid directly
     from the native image is the same as "crop natively, then resize", but keeps the centre and scale exact
     (sub-pixel). The nucleus mask is dilated by dilation_px, minus any pixel belonging to another nucleus; the image is
     zeroed outside it, divided by the section scale, clipped to [0, 1] and stored as uint8.
  6. Store: data/h5/<section>.h5 (rows in random order). The min-area filter is applied at load time (see config).

Coordinates: a pixel index i in the full-resolution image corresponds to i * pixel_size um (checked: mask centroids
match nucleus_boundaries polygon centroids to < 0.3 px). Mask label of a cell: cells.zarr `seg_mask_value` when
present (zarr v5); else, with polygon_sets (zarr v6, XOA 2.0), nucleus index + 1 for cells with exactly one nucleus (cells
with 2+ nuclei are ineligible: a crop is centred on one nucleus); else the integer cell_id (zarr v4, XOA 1.0.2). Every
section is also verified on 200 random cells (polygon majority label).

Usage: .env/bin/python -m src.extract SECTION [--config configs/extract.yaml] [--max N]
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import time

import h5py
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import scipy.sparse as sp
import tifffile
import yaml
import zarr
from scipy.ndimage import binary_dilation, map_coordinates
from skimage.morphology import disk

from src.boxsize import polygon_stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def as_str(values):
    return np.array([v.decode() if isinstance(v, bytes) else str(v) for v in values], dtype=object)


def decode_xoa_ids(arr):
    """cells.zarr v5 cell_id (N,2) uint32 -> 'aaaaiiag-1' (each hex digit of the prefix -> letter a..p)."""
    return np.array(["".join(chr(97 + int(h, 16)) for h in f"{a:08x}") + f"-{b}" for a, b in arr], dtype=object)


def section_seed(seed, section):
    return int(hashlib.sha256(f"{seed}:{section}".encode()).hexdigest()[:8], 16)


def git_hash():
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True).stdout.strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------- cells, labels, counts
def load_cells(raw):
    cells = pd.read_parquet(os.path.join(raw, "cells.parquet"))
    cells["cell_id"] = as_str(cells["cell_id"])
    z = zarr.open(zarr.storage.ZipStore(os.path.join(raw, "cells.zarr.zip"), mode="r"), mode="r")
    zid = z["cell_id"][:]
    n_nuc = np.ones(len(zid), np.int64)
    if zid.ndim == 2 and "seg_mask_value" in z:  # zarr v5
        zid_str = decode_xoa_ids(zid)
        labels = z["seg_mask_value"][:]
    elif zid.ndim == 2:  # zarr v6 (XOA 2.0): nucleus polygons are their own list (a cell can have 0, 1 or more);
        # masks/0 label of nucleus j = j + 1 (= label_id in nucleus_boundaries.parquet; checked on all rows in main()).
        # Only single-nucleus cells get a label; others are made ineligible (funnel "single_nucleus").
        zid_str = decode_xoa_ids(zid)
        ci = z["polygon_sets/0/cell_index"][:].astype(np.int64)
        n_nuc = np.bincount(ci, minlength=len(zid))
        labels = np.zeros(len(zid), np.uint32)
        one = n_nuc[ci] == 1
        labels[ci[one]] = np.flatnonzero(one).astype(np.uint32) + 1
    else:  # zarr v4 (XOA 1.0.2): integer ids, mask label = id
        zid_str = as_str(zid)
        labels = zid.astype(np.uint32)
    if not np.array_equal(zid_str, cells["cell_id"].to_numpy()):
        raise ValueError("cells.zarr cell order != cells.parquet order")
    cells["label"] = labels
    cells["n_nuclei"] = n_nuc
    return cells, z["masks/0"]


def load_matrix(raw, cell_ids):
    with h5py.File(os.path.join(raw, "cell_feature_matrix.h5"), "r") as f:
        m = f["matrix"]
        ftype = as_str(m["features/feature_type"][:])
        names = as_str(m["features/name"][:])
        shape = tuple(m["shape"][:])  # (features, cells)
        X = sp.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=shape).T.tocsr()  # cells x features
        barcodes = as_str(m["barcodes"][:])
    keep = np.flatnonzero(ftype == "Gene Expression")
    genes = names[keep]
    pos = pd.Index(barcodes).get_indexer(cell_ids)
    if (pos < 0).any():
        raise ValueError(f"{(pos < 0).sum()} cells missing from matrix")
    other_types = sorted(set(ftype) - {"Gene Expression"})
    return X[pos][:, keep].astype(np.int32), genes, other_types


def nucleus_counts(raw, cell_ids, genes, qv_min):
    t = pq.read_table(os.path.join(raw, "transcripts.parquet"),
                      columns=["cell_id", "overlaps_nucleus", "feature_name", "qv"])
    t = t.filter(pc.and_(pc.equal(t["overlaps_nucleus"], 1), pc.greater_equal(t["qv"], qv_min)))
    out = []
    for col, ref in (("cell_id", cell_ids), ("feature_name", genes)):
        enc = t[col].combine_chunks().dictionary_encode()
        lut = pd.Index(ref).get_indexer(as_str(enc.dictionary.to_pylist()))
        out.append(lut[enc.indices.to_numpy(zero_copy_only=False)])
    ci, gi = out
    ok = (ci >= 0) & (gi >= 0)  # drop unassigned transcripts and non-gene codewords
    return sp.csr_matrix((np.ones(ok.sum(), np.int32), (ci[ok], gi[ok])),
                         shape=(len(cell_ids), len(genes))), int(t.num_rows), int(ok.sum())


# ---------------------------------------------------------------- image access
def open_image(path):
    # Full-resolution level read into memory (breast: 11 GB). tifffile's lazy zarr view needs zarr>=3, while the
    # cells.zarr.zip masks are read with zarr 2; the mask is still read lazily, in strips.
    # is_ome=False: read this file's own pages only. For XOA 2.0 per-channel files the OME series spans all channel files
    # (tifffile would return [channels, H, W] with zeros for files not present).
    with tifffile.TiffFile(path, is_ome=False) as t:
        a = t.series[0].levels[0].asarray()
    if a.ndim != 2:
        raise ValueError(f"{path}: expected a 2-D single-channel image, got {a.shape}")
    return a


def find_dapi(raw):
    """DAPI focus image of a bundle -> (path, description). XOA 1.x: morphology_focus.ome.tif (DAPI only). XOA >= 2.0:
    morphology_focus/morphology_focus_NNNN.ome.tif, one file per channel; the file used must say DAPI in its OME
    channel name (10x documents channel 0000 as DAPI; checked here rather than assumed)."""
    p1 = os.path.join(raw, "morphology_focus.ome.tif")
    if os.path.exists(p1):
        return p1, "morphology_focus.ome.tif (level 0)"
    p2 = os.path.join(raw, "morphology_focus", "morphology_focus_0000.ome.tif")
    if not os.path.exists(p2):
        raise FileNotFoundError(f"no DAPI focus image in {raw}")
    import re
    with tifffile.TiffFile(p2) as t:
        x = t.ome_metadata or ""
    # The OME-XML in each file describes the whole multi-file set: channel names, and TiffData entries mapping each
    # channel (FirstC) to a file. The channel stored in this file must be named DAPI.
    names = re.findall(r'<Channel [^>]*Name="([^"]*)"', x)
    td = re.findall(r'<TiffData[^>]*FirstC="(\d+)"[^>]*>\s*<UUID[^>]*FileName="([^"]+)"', x)
    mine = [int(c) for c, fn in td if fn == os.path.basename(p2)]
    if len(mine) != 1 or mine[0] >= len(names) or "dapi" not in names[mine[0]].lower():
        raise ValueError(f"{p2}: channels {names}, file->channel {td}: this file is not the DAPI channel")
    return p2, f"morphology_focus/morphology_focus_0000.ome.tif (level 0; OME channel {mine[0]} '{names[mine[0]]}')"


def strips(height, rows):
    for y0 in range(0, height, rows):
        yield y0, min(height, y0 + rows)


def norm_constant(img, mask, rows, q):
    hist = np.zeros(65536, np.int64)
    for y0, y1 in strips(img.shape[0], rows):
        a, m = img[y0:y1], mask[y0:y1]
        hist += np.bincount(a[m > 0].ravel(), minlength=65536)
    cdf = np.cumsum(hist) / hist.sum()
    return int(np.searchsorted(cdf, q / 100.0)), int(hist.sum())


# ---------------------------------------------------------------- crops
class Cropper:
    def __init__(self, cfg, px_um):
        self.out = cfg["out_px"]
        self.step = cfg["crop_um"] / cfg["out_px"] / px_um  # native px per output px
        off = (np.arange(self.out) + 0.5) * self.step - cfg["crop_um"] / 2 / px_um
        self.oy, self.ox = np.meshgrid(off, off, indexing="ij")
        self.half = int(np.ceil(cfg["crop_um"] / 2 / px_um)) + 3  # window half-width (native px)
        self.selem = disk(cfg["dilation_px"])
        self.ctx = int(round(cfg["context_um"] / 2 / px_um))  # half-width of the context window for intensity stats

    def crop(self, img, lab, label, cy_guess, cx_guess, scale):
        """img, lab: 2D windows (native px) whose [0,0] is at absolute (wy0, wx0) folded into cy/cx guesses already."""
        h = self.half
        r0, c0 = int(round(cy_guess)) - h, int(round(cx_guess)) - h
        if r0 < 0 or c0 < 0 or r0 + 2 * h + 1 > lab.shape[0] or c0 + 2 * h + 1 > lab.shape[1]:
            return None, "edge"
        wl = lab[r0:r0 + 2 * h + 1, c0:c0 + 2 * h + 1]
        yy, xx = np.nonzero(wl == label)
        if len(yy) == 0:
            return None, "no_mask"
        cy, cx = r0 + yy.mean(), c0 + xx.mean()  # mask centroid (window coords)
        r0, c0 = int(round(cy)) - h, int(round(cx)) - h
        if r0 < 0 or c0 < 0 or r0 + 2 * h + 1 > lab.shape[0] or c0 + 2 * h + 1 > lab.shape[1]:
            return None, "edge"
        wl = lab[r0:r0 + 2 * h + 1, c0:c0 + 2 * h + 1]
        wi = img[r0:r0 + 2 * h + 1, c0:c0 + 2 * h + 1].astype(np.float32)
        coords = np.stack([cy - r0 + self.oy, cx - c0 + self.ox])
        im = map_coordinates(wi, coords, order=1, mode="nearest")
        lab_o = map_coordinates(wl, coords, order=0, mode="nearest")
        own = lab_o == label
        other = (lab_o != label) & (lab_o != 0)
        m = binary_dilation(own, structure=self.selem) & ~other
        im = np.clip(im / scale, 0, 1) * m
        # Visibility stats at native resolution, on a context window (30 um) clipped to the image: median raw DAPI inside
        # this nucleus's (undilated) mask, and that median "stretched to the window" = (med - p0.5) / (p99.5 - p0.5)
        # of the window, i.e. its value in the contrast-stretched view (student, 2026-12-02).
        k = self.ctx
        ry, rx = int(round(cy)), int(round(cx))
        y0, y1 = max(0, ry - k), min(img.shape[0], ry + k + 1)
        x0, x1 = max(0, rx - k), min(img.shape[1], rx + k + 1)
        ci = img[y0:y1, x0:x1]
        med = float(np.median(ci[lab[y0:y1, x0:x1] == label]))
        lo, hi = np.percentile(ci, [0.5, 99.5])
        return dict(img=np.round(im * 255).astype(np.uint8), mask=m.astype(np.uint8), cy=cy, cx=cx,
                    npx=len(yy), clipped=bool(own[0].any() or own[-1].any() or own[:, 0].any() or own[:, -1].any()),
                    dapi_med=med, win_lo=float(lo), win_hi=float(hi)), "ok"


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("section")
    ap.add_argument("--config", default=os.path.join(ROOT, "configs/extract.yaml"))
    ap.add_argument("--max", type=int, default=None, help="override the nucleus cap (testing)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    sec = args.section
    raw = os.path.join(ROOT, "data/raw", sec)
    meta_rows = {r["section_name"]: r for r in csv.DictReader(open(os.path.join(ROOT, "data/meta/sections.csv")))}
    role = meta_rows[sec]["role"]
    exp = json.load(open(os.path.join(raw, "experiment.xenium")))
    px = float(exp["pixel_size"])
    t0 = time.time()

    cells, mask_z = load_cells(raw)
    n_all = len(cells)
    log(f"{sec}: {n_all} cells, role={role}, px={px}")
    X, genes, other_types = load_matrix(raw, cells["cell_id"].to_numpy())
    Xn, n_tx, n_tx_used = nucleus_counts(raw, cells["cell_id"].to_numpy(), genes, cfg["nucleus_qv_min"])
    log(f"{len(genes)} panel genes; nucleus counts from {n_tx_used}/{n_tx} nuclear qv>={cfg['nucleus_qv_min']} transcripts")

    nb = pd.read_parquet(os.path.join(raw, "nucleus_boundaries.parquet"))
    single = cells["n_nuclei"].to_numpy() == 1
    if not single.all():  # zarr v6: drop polygons of cells with 2+ nuclei (would merge into one shape); check labels
        nb = nb.assign(cell_id=as_str(nb["cell_id"]))
        nb = nb[nb["cell_id"].isin(set(cells["cell_id"].to_numpy()[single]))]
        lab_of = pd.Series(cells["label"].to_numpy(), index=cells["cell_id"].to_numpy())
        if "label_id" in nb.columns:
            if not np.array_equal(nb["label_id"].to_numpy(), lab_of.loc[nb["cell_id"].to_numpy()].to_numpy()):
                raise ValueError("zarr v6: nucleus_boundaries label_id != nucleus index + 1")
            how = f"label_id == nucleus index + 1 on all {len(nb)} polygon vertices"
        else:  # pre-release XOA 2.0.0.6: no label_id; the 200-cell polygon majority check below still applies
            how = "no label_id column; relying on the 200-cell polygon check"
        log(f"zarr v6: cells with 0/1/2+ nuclei = {int((cells['n_nuclei'] == 0).sum())}/{int(single.sum())}/"
            f"{int((cells['n_nuclei'] >= 2).sum())}; {how}")
    st = polygon_stats(nb)
    st["cell_id"] = as_str(st["cell_id"])
    st = st.set_index("cell_id").reindex(cells["cell_id"])
    total = np.asarray(X.sum(1)).ravel()
    has_nuc = st["R_um"].notna().to_numpy() & (cells["nucleus_area"].fillna(0).to_numpy() > 0)
    crit = {"has_nucleus": has_nuc,
            "single_nucleus": single,
            "counts>=min": total >= cfg["min_counts"],
            "R<=R_max": st["R_um"].fillna(np.inf).to_numpy() <= cfg["R_max_um"]}
    elig = np.logical_and.reduce(list(crit.values()))
    funnel = {"cells": n_all, **{k: int(v.sum()) for k, v in crit.items()}, "eligible": int(elig.sum())}
    log(f"funnel {funnel}")

    rng = np.random.default_rng(section_seed(cfg["seed"], sec))
    order = rng.permutation(np.flatnonzero(elig))
    cap = args.max or (None if role.startswith("heldout") else cfg["max_nuclei_train"])
    cand = order if cap is None else order[: int(cap * 1.02) + 200]  # spare for edge / mask failures

    dapi_path, dapi_desc = find_dapi(raw)
    log(f"DAPI: {dapi_desc}")
    img_z = open_image(dapi_path)
    if img_z.shape != mask_z.shape:
        raise ValueError(f"image {img_z.shape} != mask {mask_z.shape}")
    H, W = img_z.shape

    # Verify the mask label convention on 200 random cells: the label assigned to a cell must be the most common nonzero
    # mask label inside its rasterised boundary polygon. (A centroid-distance check was too strict: the simplified
    # polygon can spill onto a touching neighbour and shift its centroid by a few px while the label is still right.)
    from skimage.draw import polygon as raster_polygon
    nb_by_id = nb.assign(cell_id=as_str(nb["cell_id"])).groupby("cell_id", sort=False)
    chk = rng.choice(np.flatnonzero(elig), 200, replace=False)
    for i in chk:
        p = nb_by_id.get_group(cells["cell_id"].iat[i])
        vx, vy = p["vertex_x"].to_numpy() / px, p["vertex_y"].to_numpy() / px
        x0, y0 = max(0, int(vx.min()) - 2), max(0, int(vy.min()) - 2)
        w = mask_z[y0:int(vy.max()) + 3, x0:int(vx.max()) + 3]
        rr, cc = raster_polygon(vy - y0, vx - x0, w.shape)
        vals, cnt = np.unique(w[rr, cc][w[rr, cc] > 0], return_counts=True)
        if len(vals) == 0 or vals[np.argmax(cnt)] != cells["label"].iat[i]:
            raise ValueError(f"label check failed for {cells['cell_id'].iat[i]}: polygon majority label "
                             f"{vals[np.argmax(cnt)] if len(vals) else None} != {cells['label'].iat[i]}")
    log("mask label convention verified on 200 cells (polygon majority label)")

    scale, n_nuc_px = norm_constant(img_z, mask_z, cfg["strip_rows"], cfg["norm_percentile"])
    log(f"DAPI p{cfg['norm_percentile']} within nuclei = {scale} (from {n_nuc_px} px)")

    cropper = Cropper(cfg, px)
    h = cropper.half
    N = len(cand)
    imgs = np.zeros((N, cfg["out_px"], cfg["out_px"]), np.uint8)
    masks = np.zeros_like(imgs)
    cen = np.full((N, 2), np.nan)  # mask centroid, native px (x, y)
    npx = np.zeros(N, np.int32)
    clipped = np.zeros(N, bool)
    status = np.array(["todo"] * N, dtype=object)
    vis = np.full((N, 3), np.nan, np.float32)  # dapi_med, win_lo, win_hi (raw units)
    gy = st["cy_um"].to_numpy()[cand] / px
    gx = st["cx_um"].to_numpy()[cand] / px
    lab_c = cells["label"].to_numpy()[cand]
    rows = cfg["strip_rows"]
    for y0, y1 in strips(H, rows):
        sel = np.flatnonzero((gy >= y0) & (gy < y1))
        if len(sel) == 0:
            continue
        a0, a1 = max(0, y0 - 2 * h - 4), min(H, y1 + 2 * h + 4)
        a_img, a_lab = img_z[a0:a1], mask_z[a0:a1]
        edge_y = (a0 > 0, a1 < H)
        for k in sel:
            res, why = cropper.crop(a_img, a_lab, lab_c[k], gy[k] - a0, gx[k], scale)
            if res is None:
                status[k] = why
                continue
            # a window touching the strip boundary (but not the image edge) would be wrongly cut: never happens
            # because the strip carries a 2h+4 margin; the image edge is handled inside crop()
            imgs[k], masks[k] = res["img"], res["mask"]
            cen[k] = (res["cx"], res["cy"] + a0)
            npx[k], clipped[k], status[k] = res["npx"], res["clipped"], "ok"
            vis[k] = (res["dapi_med"], res["win_lo"], res["win_hi"])
        log(f"strip {y0}-{y1}: {len(sel)} nuclei")
    ok = np.flatnonzero(status == "ok")
    if cap is not None:
        ok = ok[:cap]  # first `cap` in random order
    funnel.update({"candidates": int(N), "edge": int((status == "edge").sum()),
                   "no_mask": int((status == "no_mask").sum()), "stored": int(len(ok)),
                   "mask_touches_crop_edge": int(clipped[ok].sum())})
    log(f"funnel {funnel}")

    idx = cand[ok]
    out = args.out or os.path.join(ROOT, "data/h5", f"{sec}.h5")
    tmp = out + ".tmp"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    half_px = cfg["crop_um"] / 2 / px
    G = len(genes)
    gl = json.dumps(list(genes))
    with h5py.File(tmp, "w") as f:
        kw = dict(compression="gzip", compression_opts=4)
        f.create_dataset("images/dapi", data=imgs[ok], chunks=(min(64, len(ok)), cfg["out_px"], cfg["out_px"]), **kw)
        f.create_dataset("masks/nucleus", data=masks[ok], chunks=(min(64, len(ok)), cfg["out_px"], cfg["out_px"]), **kw)
        f.create_dataset("expr/counts_cell", data=X[idx].toarray(), chunks=(min(1024, len(ok)), G), **kw)
        f.create_dataset("expr/counts_nucleus", data=Xn[idx].toarray(), chunks=(min(1024, len(ok)), G), **kw)
        f.create_dataset("expr/genes", data=np.array(genes, dtype="S"))
        mg = f.create_group("meta")
        c = cen[ok]
        mg["cell_id"] = np.array(cells["cell_id"].to_numpy()[idx], dtype="S")
        mg["row_in_cells_parquet"] = idx.astype(np.int64)
        mg["centroid_px"] = c.astype(np.float32)  # (x, y) native px, mask centroid
        mg["centroid_um"] = (c * px).astype(np.float32)
        mg["crop_origin_px"] = (c - half_px).astype(np.float32)  # (x, y) top-left of the 20 um box, native px
        mg["poly_centroid_um"] = st[["cx_um", "cy_um"]].to_numpy()[idx].astype(np.float32)
        mg["R_um"] = st["R_um"].to_numpy()[idx].astype(np.float32)
        mg["mask_area_px_native"] = npx[ok]
        mg["mask_area_um2"] = (npx[ok] * px * px).astype(np.float32)
        mg["nucleus_area_um2_xoa"] = cells["nucleus_area"].to_numpy()[idx].astype(np.float32)
        mg["total_counts_cell"] = total[idx].astype(np.int32)
        mg["total_counts_nucleus"] = np.asarray(Xn[idx].sum(1)).ravel().astype(np.int32)
        mg["mask_touches_crop_edge"] = clipped[ok]
        v = vis[ok]
        mg["dapi_median_raw"] = v[:, 0]
        mg["dapi_median_rel"] = (v[:, 0] / scale).astype(np.float32)  # on the section scale (what the model sees)
        mg["context_p005_raw"], mg["context_p995_raw"] = v[:, 1], v[:, 2]
        mg["dapi_stretched"] = ((v[:, 0] - v[:, 1]) / np.maximum(v[:, 2] - v[:, 1], 1)).astype(np.float32)
        f.attrs.update({
            "section": sec, "role": role, "species": meta_rows[sec]["species"],
            "panel_hash": hashlib.sha1(gl.encode()).hexdigest()[:12], "n_genes": G,
            "excluded_feature_types": json.dumps(other_types),
            "pixel_size_um": px, "software": exp.get("analysis_sw_version", ""), "panel_name": exp.get("panel_name", ""),
            "dapi_file": dapi_desc, "channels_available": json.dumps(["dapi"]),
            "norm_dapi": scale, "norm_percentile": cfg["norm_percentile"], "config": json.dumps(cfg),
            "seed": section_seed(cfg["seed"], sec), "funnel": json.dumps(funnel), "git": git_hash(),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S")})
    os.replace(tmp, out)
    os.makedirs(os.path.join(ROOT, "data/meta/norm"), exist_ok=True)
    json.dump({"dapi": scale}, open(os.path.join(ROOT, "data/meta/norm", f"{sec}.json"), "w"))
    log(f"wrote {out} ({os.path.getsize(out) / 1e9:.2f} GB) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
