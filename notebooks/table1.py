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


# readable tissue names (funnel tissue = "<species>_<tissue>")
TISSUE = {"human_bone": "bone marrow", "mouse_bone": "bone", "human_lymph": "lymph node", "human_pancreatic": "pancreas",
          "human_ovarian": "ovary", "mouse_pup": "whole pup"}
HELDOUT = {"Human_breast_idc_xenium_rep2": "Human breast, invasive ductal carcinoma (replicate 2)",
           "Human_heart_nondis_xenium": "Human heart, non-diseased",
           "Human_tonsil_xenium_2": "Human tonsil, follicular lymphoid hyperplasia",
           "Mouse_brain_coronal_xenium_57": "Mouse brain, coronal (wild type, 5.7 months)"}
ROLE = {"heldout": "Held out", "train": "Training", "excluded": "Excluded"}


def tissue_name(t):
    return TISSUE.get(t, t.split("_", 1)[-1].replace("_", " ")) if isinstance(t, str) and t else ""


def fmt_int(v):
    return "" if pd.isna(v) else f"{int(v):,}"


def fmt_pct(v):
    return "" if pd.isna(v) else f"{100 * v:.1f}%"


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
        "tissues": g["tissue"].apply(lambda x: ", ".join(sorted({tissue_name(t) for t in x if t}))),
        "genes": g["panel_genes"].first().astype(int),
        "train_sections": g["role"].apply(lambda x: int((x == "train").sum())),
        "train_nuclei": g["train_nuclei"].sum().astype(int),
        "val_nuclei": g["val_nuclei"].sum().astype(int),
        "heldout_sections": g.apply(lambda d: "; ".join(HELDOUT[x] for x in d.loc[d.role == "heldout", "section"]) or "-",
                                    include_groups=False),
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
    write_readable(main_t, full)
    print(main_t.to_string(index=False))
    print(f"\nsections: {full.role.value_counts().to_dict()}")


def write_readable(main_t, full):
    """table1_readable.md (for reading; renders in any markdown preview) and table1_main.tex (for the paper)."""
    m = pd.DataFrame({
        "Panel": main_t.panel, "Species": main_t.species.str.capitalize(), "Tissues": main_t.tissues,
        "Genes": main_t.genes.map(lambda v: "" if v == "" else f"{int(v)}"),
        "Training sections": main_t.train_sections.map(fmt_int), "Training nuclei": main_t.train_nuclei.map(fmt_int),
        "Validation nuclei": main_t.val_nuclei.map(fmt_int), "Held-out section": main_t.heldout_sections.replace("-", "–"),
        "Held-out nuclei": main_t.heldout_nuclei.map(lambda v: fmt_int(v) if v else "–"),
        "Excluded (median)": main_t.median_frac_excluded.map(fmt_pct)})
    m.iloc[-1, 0] = "**Total**"
    ho = full[full.role == "heldout"]
    h = pd.DataFrame({"Held-out section": ho.section.map(HELDOUT), "Panel": ho.panel, "Genes": ho.panel_genes.map(fmt_int),
                      "Cells": ho.cells.map(fmt_int), "Excluded by filters": ho.frac_excluded.map(fmt_pct),
                      "Nuclei evaluated": ho.heldout_nuclei.map(fmt_int)})
    f = full.copy()
    f = pd.DataFrame({"Section": f.section.map(lambda x: HELDOUT.get(x, x.replace("_", " "))), "Role": f.role.map(ROLE),
                      "Tissue": f.tissue.map(tissue_name), "Panel": f.panel, "Genes": f.panel_genes.map(fmt_int),
                      "Cells": f.cells.map(fmt_int), "Excluded by filters": f.frac_excluded.map(fmt_pct),
                      "Training nuclei": f.train_nuclei.map(fmt_int), "Validation nuclei": f.val_nuclei.map(fmt_int),
                      "Held-out nuclei": f.heldout_nuclei.map(fmt_int), "Note": f.get("note", pd.Series(index=f.index)).fillna("")})
    path = os.path.join(OUT, "table1_readable.md")
    parts = ["# Table 1: Sections, panels and nuclei", "",
             "Nuclei are counted after all filters (Fig 1). *Excluded* is the fraction of a section's cells removed by "
             "the filters; per panel it is the median over that panel's sections. Generated by `notebooks/table1.py`.", "",
             "## Main text: one row per gene panel", ""]
    to_md(m, path + ".tmp1")
    to_md(h, path + ".tmp2")
    to_md(f, path + ".tmp3")
    parts += [open(path + ".tmp1").read(), "## Held-out sections", "", open(path + ".tmp2").read(),
              "## Supplementary: every section", "", open(path + ".tmp3").read()]
    for i in (1, 2, 3):
        os.remove(path + f".tmp{i}")
    open(path, "w").write("\n".join(parts))

    # LaTeX (booktabs) for the paper: the per-panel table
    def tex(v):
        return str(v).replace("&", "\\&").replace("%", "\\%").replace("**", "").replace("–", "--")
    cols = ["Panel", "Species", "Tissues", "Genes", "Training sections", "Training nuclei", "Validation nuclei",
            "Held-out nuclei", "Excluded (median)"]
    lines = ["\\begin{tabular}{lllrrrrrr}", "\\toprule", " & ".join(cols) + " \\\\", "\\midrule"]
    for i, r in m[cols].iterrows():
        if i == len(m) - 1:
            lines.append("\\midrule")
        lines.append(" & ".join(tex(v) for v in r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, "table1_main.tex"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
