"""Required check (LOG.md, student 2026-12-02): fraction of nuclei removed per cell type and held-out section by each filter.

Population: cells with >= min_counts panel counts (the cells that have P1 "all" labels; cells below min_counts cannot be
typed and are reported only as a section total). Labels: P1 lineage (coarse) and fine names, as scripts/p1_run.py.
Filters, in the order the pipeline applies them:
  R      R > R_max_um (configs/extract.yaml; R from results/boxsize/R_<section>.parquet, src/boxsize.py definition)
  other  not stored for any other extraction reason (no/multiple nuclei, crop window outside image, no mask)
  area   load-time mask_area_um2 < min_mask_area_um2 (configs/data.yaml), among stored nuclei
  dim    load-time dapi_stretched < min_dapi_stretched, among stored nuclei that pass area
Each fraction is of the type's labelled cells. Flag (for the student, not a decision): a type with >= 50 cells whose total
removed fraction is >= 25% and >= 2x its section's overall rate.
Writes results/exclusion_by_type/{by_lineage.csv, by_fine.csv, summary.md}.
Usage: .env/bin/python -m scripts.exclusion_by_type
"""
import os

import h5py
import numpy as np
import pandas as pd
import yaml

from scripts.p1_run import make_labels
from src.eval.p1 import ROOT

SECTIONS = ["Human_heart_nondis_xenium", "Mouse_brain_coronal_xenium_57", "Human_tonsil_xenium_2",
            "Human_breast_idc_xenium_rep2"]
FLAG_MIN_N, FLAG_FRAC, FLAG_RATIO = 50, 0.25, 2.0


def per_cell(section, ext, dat):
    lab = make_labels(section)
    R = pd.read_parquet(os.path.join(ROOT, "results/boxsize", f"R_{section}.parquet"), columns=["cell_id", "R_um"])
    with h5py.File(os.path.join(ROOT, "data/h5", f"{section}.h5"), "r") as f:
        h = pd.DataFrame({"cell_id": np.asarray(f["meta/cell_id"]).astype(str),
                          "area": np.asarray(f["meta/mask_area_um2"]),
                          "dapi": np.asarray(f["meta/dapi_stretched"])})
    lab["cell_id"] = lab["cell_id"].astype(str)
    R["cell_id"] = R["cell_id"].astype(str)
    d = lab.merge(R, on="cell_id", how="left").merge(h, on="cell_id", how="left")
    stored = d["area"].notna()
    r_fail = d["R_um"].gt(ext["R_max_um"]) & ~stored
    d["reason"] = "kept"
    d.loc[~stored, "reason"] = "other"
    d.loc[r_fail, "reason"] = "R"
    small = stored & (d["area"] < dat["min_mask_area_um2"])
    dim = stored & ~small & (d["dapi"] < dat["min_dapi_stretched"])
    d.loc[small, "reason"] = "area"
    d.loc[dim, "reason"] = "dim"
    if (stored & d["R_um"].gt(ext["R_max_um"])).any():
        raise ValueError("stored nucleus with R > R_max: R table and extraction disagree")
    return d


def table(d, key):
    t = pd.crosstab(d[key], d["reason"])
    for c in ["kept", "R", "other", "area", "dim"]:
        if c not in t:
            t[c] = 0
    n = t.sum(1)
    out = pd.DataFrame({"n": n})
    for c in ["R", "other", "area", "dim"]:
        out[f"frac_{c}"] = t[c] / n
    out["frac_removed"] = 1 - t["kept"] / n
    return out.reset_index().rename(columns={key: "type"})


def main():
    ext = yaml.safe_load(open(os.path.join(ROOT, "configs/extract.yaml")))
    dat = yaml.safe_load(open(os.path.join(ROOT, "configs/data.yaml")))
    out = os.path.join(ROOT, "results/exclusion_by_type")
    os.makedirs(out, exist_ok=True)
    rows = {"lineage": [], "fine_name": []}
    md = ["# Nuclei removed per cell type (held-out sections)", "",
          f"Filters: R > {ext['R_max_um']} µm; other extraction reasons; mask area < {dat['min_mask_area_um2']} µm²; "
          f"dapi_stretched < {dat['min_dapi_stretched']}. Fractions of each type's labelled cells (>= min_counts).",
          f"Flag: n >= {FLAG_MIN_N}, removed >= {FLAG_FRAC:.0%} and >= {FLAG_RATIO}x the section rate.", ""]
    for sec in SECTIONS:
        d = per_cell(sec, ext, dat)
        overall = float((d["reason"] != "kept").mean())
        for key in rows:
            t = table(d, key)
            t.insert(0, "section", sec)
            t["section_removed"] = overall
            t["flag"] = (t["n"] >= FLAG_MIN_N) & (t["frac_removed"] >= FLAG_FRAC) & (
                t["frac_removed"] >= FLAG_RATIO * overall)
            rows[key].append(t)
        lin = rows["lineage"][-1].sort_values("frac_removed", ascending=False)
        md += [f"## {sec}: {len(d):,} labelled cells, {overall:.1%} removed", "",
               "| lineage | n | R | other | area | dim | removed | flag |", "|---|---|---|---|---|---|---|---|"]
        for _, r in lin.iterrows():
            md.append(f"| {r['type']} | {r['n']:,} | {r['frac_R']:.1%} | {r['frac_other']:.1%} | {r['frac_area']:.1%} | "
                      f"{r['frac_dim']:.1%} | {r['frac_removed']:.1%} | {'**FLAG**' if r['flag'] else ''} |")
        fl = rows["fine_name"][-1].query("flag")
        md += ["", "Flagged fine types: " + ("none" if fl.empty else "; ".join(
            f"{r['type']} (n={r['n']:,}, removed {r['frac_removed']:.0%}: R {r['frac_R']:.0%}, area {r['frac_area']:.0%}, "
            f"dim {r['frac_dim']:.0%})" for _, r in fl.sort_values("frac_removed", ascending=False).iterrows())), ""]
    pd.concat(rows["lineage"]).to_csv(os.path.join(out, "by_lineage.csv"), index=False)
    pd.concat(rows["fine_name"]).to_csv(os.path.join(out, "by_fine.csv"), index=False)
    open(os.path.join(out, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
