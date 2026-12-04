"""Collate the per-section sequential nucleus funnels (results/fig1/funnel/<section>.json, from scripts/fig1_section.py) into
results/fig1/filter_funnel.csv: for each section, the fraction of ALL cells in the section removed at each step, in order,
and the fraction kept (seen by the models).

Each cell counts once, at the first step it fails:
  1. no_nucleus      no nucleus polygon / nucleus area 0                       (exact, all cells)
  2. multi_nucleus   cell has 2+ nuclei (XOA 2.0 bundles only)                  (exact, all cells)
  3. low_counts      < 10 counts over panel genes                               (exact, all cells)
  4. R_gt_10um       nucleus radius R > 10 um (would not fit the 20 um crop)    (exact, all cells)
  5. edge_or_no_mask crop window leaves the image / no mask pixels             (rate on extraction candidates, applied to
                                                                                 eligible cells; candidates = all eligible
                                                                                 unless the section is capped)
  6. small_area      mask area < 8 um^2 (load time)                             (rate on stored rows, applied to the rest)
  7. dim             dapi_stretched < 0.15 (load time; after the area filter)   (same)
  kept = the remainder.
Stored rows are a seeded random sample of eligible nuclei in capped (400k) training sections and all eligible nuclei in
the others, so steps 5-7 are estimates for capped sections and exact otherwise.

Usage: .env/bin/python scripts/fig1_filter_funnel.py
"""
import glob
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS = ["no_nucleus", "multi_nucleus", "low_counts", "R_gt_10um", "edge_or_no_mask", "small_area", "dim", "kept"]


def main():
    meta = pd.read_csv(os.path.join(ROOT, "results/fig1/sections.csv")).set_index("section")
    rows = []
    for p in sorted(glob.glob(os.path.join(ROOT, "results/fig1/funnel/*.json"))):
        d = json.load(open(p))
        n = d["n_cells"]
        el = d["eligible"]
        edge = el * d["edge_or_no_mask"] / max(d["candidates"], 1)
        rest = el - edge
        ns = max(d["stored"], 1)
        small = rest * d["load_small_area"] / ns
        dim = rest * d["load_dim"] / ns
        r = dict(section=d["section"], tissue=d["tissue"], role=meta.loc[d["section"], "role"], n_cells=n,
                 capped=d["candidates"] < d["eligible"], no_nucleus=d["fail_has_nucleus"] / n, multi_nucleus=d["fail_single_nucleus"] / n,
                 low_counts=d["fail_counts>=min"] / n, R_gt_10um=d["fail_R<=R_max"] / n, edge_or_no_mask=edge / n,
                 small_area=small / n, dim=dim / n, kept=(rest - small - dim) / n)
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "results/fig1/filter_funnel.csv"), index=False, float_format="%.6g")
    print(f"{len(df)} sections")
    print(df[["section"] + STEPS].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
