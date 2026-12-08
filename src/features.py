"""Handcrafted nucleus features (brief: Evaluation -> embeddings compared: "Handcrafted features: area, perimeter,
eccentricity, solidity, mean and integrated DAPI intensity, GLCM texture"; used for P3 and as a baseline embedding).

Source: exactly the model input, i.e. the stored 112 x 112 crop (images/dapi, uint8 = section-normalised DAPI, clipped to
[0, 1], x 255) and its stored mask (masks/nucleus). The stored mask is the nucleus mask resampled to the crop grid
(nearest) and DILATED by 2 output px (~0.36 um), minus pixels of other nuclei (src/extract.py, Cropper.crop). So crop-based
area and perimeter include that rim (larger than the native nucleus), and mean intensity is diluted by the dimmer rim
pixels. The native, undilated area (meta/mask_area_um2) is given alongside as area_native_um2.

Rows: the row order of results/embed/<section>/full_mae.npz (nuclei passing the load-time filters), so features align
1:1 with the embeddings.

Features (crop px = 20/112 um = 0.1786 um):
  area_native_um2           meta/mask_area_um2 (native pixels, undilated)
  area_um2                  mask pixels x px^2 (dilated mask)
  perimeter_um              skimage regionprops perimeter (4-connectivity crofton-free estimate) x px
  eccentricity, solidity    skimage regionprops on the whole mask treated as one region
  intensity_mean            mean of crop/255 inside the mask (section-normalised units, 0..1)
  intensity_integrated      sum of crop/255 inside the mask x px^2 (normalised units x um^2)
  intensity_std             std of crop/255 inside the mask
  glcm_<prop>_d<d>          GLCM inside the mask: in-mask intensities quantised to 32 levels (floor(v/8) + 1, levels 1..32;
                            0 = outside mask); symmetric co-occurrence at distance d in {1, 2, 4} crop px, angles
                            0/45/90/135 deg; pairs involving an outside-mask pixel are dropped (row/column 0) and the
                            matrix renormalised; props contrast, dissimilarity, homogeneity, ASM, energy, correlation;
                            averaged over the 4 angles.

Usage: .env/bin/python -m src.features SECTION --chunk I --n-chunks K    (writes a chunk; resumable)
       .env/bin/python -m src.features SECTION --merge --n-chunks K
"""
import argparse
import os

import h5py
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import regionprops

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Directory overrides (default: the study layout). The age side project sets NFM_H5_DIR=data/age/h5,
# NFM_EMBED_DIR=results/age/embed, NFM_FEAT_DIR=results/age/features.
H5_DIR = os.environ.get("NFM_H5_DIR", os.path.join(ROOT, "data/h5"))
EMBED_DIR = os.environ.get("NFM_EMBED_DIR", os.path.join(ROOT, "results/embed"))
FEAT_DIR = os.environ.get("NFM_FEAT_DIR", os.path.join(ROOT, "results/features"))
PX = 20.0 / 112
DISTS = (1, 2, 4)
ANGLES = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
PROPS = ("contrast", "dissimilarity", "homogeneity", "ASM", "energy", "correlation")
NLEV = 32


def glcm_feats(img, m):
    q = np.zeros(img.shape, np.uint8)
    q[m] = (img[m] // (256 // NLEV)).astype(np.uint8) + 1
    ys, xs = np.nonzero(m)
    q = q[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    P = graycomatrix(q, distances=DISTS, angles=ANGLES, levels=NLEV + 1, symmetric=True, normed=False)
    P = P[1:, 1:].astype(np.float64)
    s = P.sum(axis=(0, 1), keepdims=True)
    P = np.divide(P, s, out=np.zeros_like(P), where=s > 0)
    out = {}
    for p in PROPS:
        v = graycoprops(P, p)  # [n_dist, n_angle]
        for i, d in enumerate(DISTS):
            out[f"glcm_{p}_d{d}"] = float(np.nanmean(v[i]))
    return out


def nucleus_feats(img, mask):
    m = mask.astype(bool)
    v = img[m].astype(np.float64) / 255.0
    rp = regionprops(m.astype(np.uint8))[0]
    f = dict(area_um2=m.sum() * PX * PX, perimeter_um=rp.perimeter * PX, eccentricity=rp.eccentricity,
             solidity=rp.solidity, intensity_mean=v.mean(), intensity_integrated=v.sum() * PX * PX, intensity_std=v.std())
    f.update(glcm_feats(img, m))
    return f


def section_rows(section):
    d = np.load(os.path.join(EMBED_DIR, section, "full_mae.npz"))
    return d["row"], d["cell_id"]


def read_rows(ds, rows, block=4096):
    """rows: increasing stored-row indices -> ds[rows], reading contiguous blocks."""
    out = np.empty((len(rows),) + ds.shape[1:], ds.dtype)
    i = 0
    while i < len(rows):
        lo = rows[i]
        j = np.searchsorted(rows, lo + block)
        out[i:j] = ds[lo:rows[j - 1] + 1][rows[i:j] - lo]
        i = j
    return out


def run_chunk(section, chunk, n_chunks):
    out_dir = os.path.join(FEAT_DIR, section, "handcrafted_chunks")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{chunk:03d}.parquet")
    if os.path.exists(path):
        print(f"skip {path}")
        return
    rows, cid = section_rows(section)
    assert np.all(np.diff(rows) > 0)
    sel = np.array_split(np.arange(len(rows)), n_chunks)[chunk]
    r = rows[sel]
    with h5py.File(os.path.join(H5_DIR, f"{section}.h5"), "r") as f:
        imgs = read_rows(f["images/dapi"], r)
        masks = read_rows(f["masks/nucleus"], r)
        area_nat = f["meta/mask_area_um2"][:][r]
    recs = [nucleus_feats(imgs[i], masks[i]) for i in range(len(r))]
    df = pd.DataFrame(recs)
    df.insert(0, "area_native_um2", area_nat.astype(np.float64))
    df.insert(0, "cell_id", [c.decode() if isinstance(c, bytes) else str(c) for c in cid[sel]])
    df.insert(0, "row", r)
    tmp = path + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    print(f"{section} chunk {chunk}/{n_chunks}: {len(df)} nuclei -> {path}")


def merge(section, n_chunks, kind="handcrafted"):
    d = os.path.join(FEAT_DIR, section)
    ext = "npz" if kind == "cellprofiler" else "parquet"  # cellprofiler chunks come from src/cp_features.py (no pandas there)
    parts = [os.path.join(d, f"{kind}_chunks", f"{c:03d}.{ext}") for c in range(n_chunks)]
    missing = [p for p in parts if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"{len(missing)} chunks missing, e.g. {missing[0]}")
    rows, cid = section_rows(section)
    if ext == "npz":
        dfs = []
        for p in parts:
            z = np.load(p)
            x = pd.DataFrame(z["values"], columns=[str(n) for n in z["names"]])
            x.insert(0, "row", z["row"])
            dfs.append(x)
        df = pd.concat(dfs, ignore_index=True)
        if np.array_equal(df["row"].to_numpy(), rows):
            df.insert(1, "cell_id", [c.decode() if isinstance(c, bytes) else str(c) for c in cid])
    else:
        df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    if not np.array_equal(df["row"].to_numpy(), rows):
        raise SystemExit("merged rows != embedding rows")
    df.to_parquet(os.path.join(d, f"{kind}.parquet"), index=False)
    print(f"{section}: {kind} {df.shape} -> {d}/{kind}.parquet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("section")
    ap.add_argument("--chunk", type=int)
    ap.add_argument("--n-chunks", type=int, required=True)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--kind", default="handcrafted")
    a = ap.parse_args()
    if a.merge:
        merge(a.section, a.n_chunks, a.kind)
    else:
        run_chunk(a.section, a.chunk, a.n_chunks)
