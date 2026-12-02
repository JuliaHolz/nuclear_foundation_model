"""Nucleus radius statistics from nucleus_boundaries.parquet (brief: Preprocessing step 1).

For each nucleus: centroid = area centroid of its boundary polygon (shoelace formula), and
R = largest distance from that centroid to a boundary vertex (µm). A nucleus with R > R_MAX
(10 µm = half the 20 µm crop) would be clipped and is excluded.

Outputs:
  results/boxsize/R_<section>.parquet   per-nucleus cell_id, centroid (µm), area, R
  results/boxsize/summary.csv           per-section counts, excluded fraction, R quantiles
  results/boxsize/summary_tissue.csv    same, pooled per tissue
  results/boxsize/excluded_gallery.png  50 random excluded nuclei (outline + 20 µm box)
  results/boxsize/R_by_tissue.png       R distribution per tissue vs the 10 µm limit

Usage: .env/bin/python -m src.boxsize [--sections S1 S2 ...]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R_MAX = 10.0  # µm; crop is 20 µm wide
SEED = 0


def tissue_of(section):
    species, organ = section.split("_")[:2]
    return f"{species.lower()}_{organ}"


def polygon_stats(df):
    """df: rows of (cell_id, vertex_x, vertex_y) in file order, polygons closed or not.
    Returns DataFrame cell_id, cx, cy, area, R, n_vertices."""
    ids = df["cell_id"].to_numpy()
    x = df["vertex_x"].to_numpy(np.float64)
    y = df["vertex_y"].to_numpy(np.float64)
    # polygon boundaries = where cell_id changes (file stores each polygon contiguously)
    change = np.r_[True, ids[1:] != ids[:-1]]
    starts = np.flatnonzero(change)
    if len(np.unique(ids[starts])) != len(starts):
        raise ValueError("cell_id appears in non-contiguous blocks (multiple polygons per cell?)")
    group = np.cumsum(change) - 1
    # next vertex within the same polygon (wrap to the polygon's first vertex)
    nxt = np.arange(len(x)) + 1
    ends = np.r_[starts[1:], len(x)]
    nxt[ends - 1] = starts
    cross = x * y[nxt] - x[nxt] * y
    a2 = np.bincount(group, cross)  # 2 * signed area
    cx = np.bincount(group, (x + x[nxt]) * cross) / (3 * a2)
    cy = np.bincount(group, (y + y[nxt]) * cross) / (3 * a2)
    d = np.hypot(x - cx[group], y - cy[group])
    R = np.zeros(len(starts))
    np.maximum.at(R, group, d)
    return pd.DataFrame({"cell_id": ids[starts], "cx_um": cx, "cy_um": cy, "area_um2": np.abs(a2) / 2,
                         "R_um": R, "n_vertices": np.diff(np.r_[starts, len(x)])})


def run_section(section):
    raw = os.path.join(ROOT, "data/raw", section)
    nb = pd.read_parquet(os.path.join(raw, "nucleus_boundaries.parquet"))
    extra_cols = [c for c in nb.columns if c not in ("cell_id", "vertex_x", "vertex_y")]
    st = polygon_stats(nb)  # raw ids (bytes in XOA 1.x); decode only the unique ones
    if isinstance(st["cell_id"].iloc[0], bytes):
        st["cell_id"] = [c.decode("utf-8") for c in st["cell_id"]]
    cells = pd.read_parquet(os.path.join(raw, "cells.parquet"), columns=["cell_id", "nucleus_area"])
    if cells["cell_id"].dtype == object and isinstance(cells["cell_id"].iloc[0], bytes):
        cells["cell_id"] = cells["cell_id"].str.decode("utf-8")
    st = st.merge(cells, on="cell_id", how="left")
    st["excluded"] = st["R_um"] > R_MAX
    exp = json.load(open(os.path.join(raw, "experiment.xenium")))
    info = dict(section=section, tissue=tissue_of(section), n_cells_table=len(cells),
                n_nuclei=len(st), n_excluded=int(st["excluded"].sum()),
                frac_excluded=float(st["excluded"].mean()),
                R_median=st["R_um"].median(), R_p99=st["R_um"].quantile(0.99), R_max=st["R_um"].max(),
                area_vs_cells_table_median_ratio=float((st["area_um2"] / st["nucleus_area"]).median()),
                pixel_size_um=exp.get("pixel_size"), software=exp.get("analysis_sw_version"),
                boundary_extra_cols=";".join(extra_cols))
    return st, info


def gallery(section_dfs, out_png, n=50):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(SEED)
    pool = [(s, cid) for s, df in section_dfs.items() for cid in df.loc[df["excluded"], "cell_id"]]
    if not pool:
        return 0
    pick = [pool[i] for i in rng.choice(len(pool), min(n, len(pool)), replace=False)]
    boundaries = {}
    fig, axes = plt.subplots(5, 10, figsize=(20, 10.5))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (s, cid) in zip(axes.flat, pick):
        if s not in boundaries:
            nb = pd.read_parquet(os.path.join(ROOT, "data/raw", s, "nucleus_boundaries.parquet"))
            if isinstance(nb["cell_id"].iloc[0], bytes):
                nb["cell_id"] = nb["cell_id"].str.decode("utf-8")
            boundaries[s] = nb
        poly = boundaries[s][boundaries[s]["cell_id"] == cid]
        row = section_dfs[s].set_index("cell_id").loc[cid]
        ax.fill(poly["vertex_x"], poly["vertex_y"], color="0.6")
        ax.add_patch(plt.Rectangle((row.cx_um - R_MAX, row.cy_um - R_MAX), 2 * R_MAX, 2 * R_MAX,
                                   fill=False, ec="red", lw=1))
        ax.set_xlim(row.cx_um - 2 * R_MAX, row.cx_um + 2 * R_MAX)
        ax.set_ylim(row.cy_um + 2 * R_MAX, row.cy_um - 2 * R_MAX)
        ax.set_aspect("equal")
        ax.set_title(f"{tissue_of(s)}\nR={row.R_um:.1f}µm", fontsize=7)
    fig.suptitle("Excluded nuclei (R > 10 µm): outline from nucleus_boundaries, red = 20 µm crop", fontsize=11)
    fig.savefig(out_png, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return len(pick)


def r_plot(section_dfs, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    by_t = {}
    for s, df in section_dfs.items():
        by_t.setdefault(tissue_of(s), []).append(df["R_um"].to_numpy())
    tissues = sorted(by_t)
    fig, ax = plt.subplots(figsize=(1 + 0.8 * len(tissues), 4))
    ax.violinplot([np.clip(np.concatenate(by_t[t]), 0, 20) for t in tissues], showmedians=True)
    ax.axhline(R_MAX, color="red", ls="--", lw=1, label="10 µm (half of 20 µm crop)")
    ax.set_xticks(range(1, len(tissues) + 1), tissues, rotation=45, ha="right")
    ax.set_ylabel("nucleus radius R (µm, clipped at 20)")
    ax.legend(fontsize=8)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", nargs="*")
    args = ap.parse_args()
    secs = args.sections or sorted(d for d in os.listdir(os.path.join(ROOT, "data/raw"))
                                   if os.path.exists(os.path.join(ROOT, "data/raw", d, "nucleus_boundaries.parquet")))
    out = os.path.join(ROOT, "results/boxsize")
    os.makedirs(out, exist_ok=True)
    dfs, infos = {}, []
    for s in secs:
        st, info = run_section(s)
        st.to_parquet(os.path.join(out, f"R_{s}.parquet"), index=False)
        dfs[s] = st
        infos.append(info)
        print(f"{s:40s} n={info['n_nuclei']:>7d} excl={info['frac_excluded']:.4%} R_med={info['R_median']:.2f}")
    summ = pd.DataFrame(infos)
    summ.to_csv(os.path.join(out, "summary.csv"), index=False)
    t = summ.groupby("tissue")[["n_nuclei", "n_excluded"]].sum()
    t["frac_excluded"] = t["n_excluded"] / t["n_nuclei"]
    t.to_csv(os.path.join(out, "summary_tissue.csv"))
    print(t.to_string())
    print("gallery nuclei:", gallery(dfs, os.path.join(out, "excluded_gallery.png")))
    r_plot(dfs, os.path.join(out, "R_by_tissue.png"))


if __name__ == "__main__":
    main()
