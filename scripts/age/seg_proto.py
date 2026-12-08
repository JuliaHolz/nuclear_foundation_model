"""AGE SIDE PROJECT, prototype (not a study run): Cellpose 'nuclei' on one 2x2-binned MERSCOPE DAPI tile.

Picks a tile centred on the median cell centre of a region, bins 2x2 (0.108 -> 0.216 um/px; Xenium crops are sampled
from 0.2125 um/px images), runs Cellpose 3 'nuclei' with an auto-estimated and a fixed diameter, and writes an overlay
PNG (nucleus masks + the provided whole-cell Cellpose polygons at the same z) and per-nucleus stats.
Usage: .cellpose_env/bin/python scripts/age/seg_proto.py EXPERIMENT_DIR REGION Z [TILE_PX_BINNED]
"""
import json
import os
import sys
import time

os.environ.setdefault("CELLPOSE_LOCAL_MODELS_PATH",
                      os.path.join(os.path.dirname(__file__), "../../data/models/cellpose"))
import numpy as np
import pandas as pd
import shapely
import tifffile
from cellpose import models
from skimage.measure import regionprops_table
from skimage.segmentation import find_boundaries

exp, region, z = sys.argv[1], sys.argv[2], int(sys.argv[3])
T = int(sys.argv[4]) if len(sys.argv) > 4 else 1536
rd = os.path.join(exp, region)
out = os.path.join("results/age/proto", os.path.basename(exp.rstrip("/")), region)
os.makedirs(out, exist_ok=True)
A = np.loadtxt(os.path.join(rd, "images/micron_to_mosaic_pixel_transform.csv"))
img = tifffile.memmap(os.path.join(rd, f"images/mosaic_DAPI_z{z}.tif"))
meta = pd.read_csv(os.path.join(rd, "Cellpose_DAPI_polyT/cellpose_cell_metadata.csv"))
cx, cy = meta.center_x.median(), meta.center_y.median()
px = A @ np.array([cx, cy, 1.0])  # (x, y) mosaic px
x0, y0 = int(px[0]) - T, int(px[1]) - T  # native window of 2T x 2T -> T x T binned
nat = np.asarray(img[y0:y0 + 2 * T, x0:x0 + 2 * T]).astype(np.float32)
b = nat.reshape(T, 2, T, 2).mean((1, 3))
um_per_px = 2 / A[0, 0]
print(f"tile {T}x{T} binned px = {T * um_per_px:.0f} um; um/px {um_per_px:.4f}")

model = models.Cellpose(gpu=False, model_type="nuclei")
res = {}
for name, diam in [("auto", 0), ("d8um", 8.0 / um_per_px), ("d6um", 6.0 / um_per_px)]:
    t0 = time.time()
    masks, flows, styles, d_est = model.eval(b, diameter=diam if diam else None, channels=[0, 0])
    p = pd.DataFrame(regionprops_table(masks, properties=("label", "area", "eccentricity", "solidity")))
    p["area_um2"] = p["area"] * um_per_px ** 2
    res[name] = dict(n=int(masks.max()), diam_px=float(d_est if np.isscalar(d_est) else np.mean(d_est)),
                     med_area_um2=float(p.area_um2.median()), frac_lt8um2=float((p.area_um2 < 8).mean()),
                     med_solidity=float(p.solidity.median()), sec=round(time.time() - t0, 1))
    np.save(os.path.join(out, f"masks_{name}.npy"), masks.astype(np.int32))
    print(name, res[name], flush=True)

# provided whole-cell polygons at this z, in binned tile coordinates
cells = pd.read_parquet(os.path.join(rd, "Cellpose_DAPI_polyT/cellpose_micron_space.parquet"),
                        columns=["EntityID", "ZIndex", "Geometry"])
cells = cells[cells.ZIndex == z]
g = shapely.from_wkb(cells.Geometry.to_numpy())
g = shapely.transform(g, lambda c: ((np.c_[c, np.ones(len(c))] @ A.T)[:, :2] - [x0, y0]) / 2)
box = shapely.box(0, 0, T, T)
g = g[shapely.intersects(g, box)]
cells_in = int(len(g))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
lo, hi = np.percentile(b, [1, 99.7])
fig, axes = plt.subplots(1, 2, figsize=(16, 8))
for ax, (name, sub) in zip(axes, [("auto", None), ("auto", (T // 2 - 150, T // 2 + 150))]):
    m = np.load(os.path.join(out, f"masks_{name}.npy"))
    v = np.clip((b - lo) / (hi - lo), 0, 1)
    rgb = np.dstack([v, v, v])
    rgb[find_boundaries(m, mode="inner")] = [1, 0.2, 0.2]
    ax.imshow(rgb, interpolation="nearest")
    for poly in g:
        for geom in getattr(poly, "geoms", [poly]):
            xy = np.asarray(geom.exterior.coords)
            ax.plot(xy[:, 0], xy[:, 1], color="cyan", lw=0.4)
    if sub:
        ax.set_xlim(sub); ax.set_ylim(sub[::-1])
    ax.set_title(f"{name}: red = Cellpose nuclei masks, cyan = provided whole-cell polygons (z{z})")
    ax.axis("off")
fig.tight_layout()
fig.savefig(os.path.join(out, f"overlay_z{z}.png"), dpi=130)
json.dump(dict(exp=exp, region=region, z=z, tile_binned_px=T, um_per_px=um_per_px, cells_in_tile=cells_in,
               runs=res), open(os.path.join(out, f"proto_z{z}.json"), "w"), indent=1)
print("cells (provided polygons) intersecting tile:", cells_in)
