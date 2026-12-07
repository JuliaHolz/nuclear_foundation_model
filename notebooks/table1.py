"""Table 1: sections used, panels, nuclei per section, held-out status, excluded-nucleus fraction (PLAN.md, Deliverables).

Reads only metadata and results:
  data/meta/sections.csv, data/meta/panels.json   section roles, species, panel, cell counts
  results/fig1/filter_funnel.csv                   per-section filter funnel (fraction kept after all filters)
  results/runs/full_mae/splits.json                training pool and validation nuclei per training section
  results/embed/<section>/full_mae.npz             nuclei evaluated per held-out section
Writes results/tables/table1_full.{csv,md} (one row per section, incl. the 2 excluded sections) and
results/tables/table1_main.{csv,md} (one row per panel; the compact main-text version).
Usage: .env/bin/python -m notebooks.table1
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results/tables")


def to_md(df, path):
    """Plain markdown table (no tabulate dependency; the env is frozen)."""
    cell = lambda v: "" if (isinstance(v, float) and np.isnan(v)) else (f"{v:,}" if isinstance(v, (int, np.integer)) else str(v))
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    open(path, "w").write("\n".join(lines) + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    sec = pd.read_csv(os.path.join(ROOT, "data/meta/sections.csv"))
    panels = json.load(open(os.path.join(ROOT, "data/meta/panels.json")))
    funnel = pd.read_csv(os.path.join(ROOT, "results/fig1/filter_funnel.csv")).set_index("section")
    splits = json.load(open(os.path.join(ROOT, "results/runs/full_mae/splits.json")))

    rows = []
    for _, r in sec.iterrows():
        s = r.section_name
        pid = r.panel_id if isinstance(r.panel_id, str) else next((p for p, d in panels.items() if s in d["sections"]), "")
        row = dict(section=s, species=r.species, tissue=funnel.loc[s, "tissue"] if s in funnel.index else "",
                   role=r.role, panel=pid, panel_genes=panels[pid]["n_genes"] if pid in panels else np.nan,
                   cells=int(r.n_cells) if pd.notna(r.n_cells) else np.nan)
        if s in funnel.index:
            row["frac_excluded"] = round(1 - float(funnel.loc[s, "kept"]), 4)
            row["capped"] = bool(funnel.loc[s, "capped"])
        if r.role == "train":
            sp = splits[s]
            row["train_nuclei"] = sp["n_pool"] - sp["n_val"]
            row["val_nuclei"] = sp["n_val"]
        elif r.role == "heldout":
            row["heldout_nuclei"] = len(np.load(os.path.join(ROOT, "results/embed", s, "full_mae.npz"))["row"])
        else:
            row["note"] = str(r.notes)
        rows.append(row)
    full = pd.DataFrame(rows)
    order = {"heldout": 0, "train": 1, "excluded": 2}
    full = full.sort_values(["role", "panel", "section"], key=lambda c: c.map(order) if c.name == "role" else c)
    full.to_csv(os.path.join(OUT, "table1_full.csv"), index=False)
    to_md(full, os.path.join(OUT, "table1_full.md"))

    used = full[full.role != "excluded"]
    g = used.groupby("panel")
    main_t = pd.DataFrame({
        "species": g["species"].first(),
        "tissues": g["tissue"].apply(lambda x: ", ".join(sorted({t.split("_", 1)[-1].replace("_", " ") for t in x if t}))),
        "genes": g["panel_genes"].first().astype(int),
        "train_sections": g["role"].apply(lambda x: int((x == "train").sum())),
        "train_nuclei": g["train_nuclei"].sum().astype(int),
        "val_nuclei": g["val_nuclei"].sum().astype(int),
        "heldout_sections": g.apply(lambda d: ", ".join(d.loc[d.role == "heldout", "section"]) or "-", include_groups=False),
        "heldout_nuclei": g["heldout_nuclei"].sum().astype(int),
        "median_frac_excluded": g["frac_excluded"].median().round(3),
    }).reset_index()
    main_t = main_t.sort_values("panel", key=lambda c: c.str[1:].astype(int)).reset_index(drop=True)
    tot = dict(panel="Total", species="", tissues="", genes="", train_sections=main_t.train_sections.sum(),
               train_nuclei=main_t.train_nuclei.sum(), val_nuclei=main_t.val_nuclei.sum(), heldout_sections="4 sections",
               heldout_nuclei=main_t.heldout_nuclei.sum(), median_frac_excluded=round(used.frac_excluded.median(), 3))
    main_t = pd.concat([main_t, pd.DataFrame([tot])], ignore_index=True)
    main_t.to_csv(os.path.join(OUT, "table1_main.csv"), index=False)
    to_md(main_t, os.path.join(OUT, "table1_main.md"))
    print(main_t.to_string(index=False))
    print(f"\nsections: {full.role.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
