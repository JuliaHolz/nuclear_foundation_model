"""EXPLORATORY (not pre-registered; no decision rule): which genes does the embedding predict beyond cell type?

Per section and gene, from results/p2/<sec>/per_gene.csv (held-out folds, x2 targets, ridge on PCA-256):
  R2_type      R2(M0)                      how much cell type alone explains
  dR2_type     R2(M2) - R2(M0)             what the embedding adds over cell type
  dR2_size     R2(M2s) - R2(M0s)           ... over cell type + nuclear area
  dR2_depth    R2(M2d) - R2(M0d)           ... over cell type + log total counts (x1)  <- ranking key (strictest)
for A (MAE), B (expression), random-init and handcrafted features; plus, from per_type_gene.csv, the median
within-type r / ceiling over the gene's types (types >= 50 cells, ceiling >= 0.1).
Writes results/p2/gene_ranking/<section>.csv (all detected genes) and top_genes.md (top 20 per section by B dR2_depth).
Usage: .env/bin/python -m notebooks.p2_gene_ranking
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SECTIONS = {"Human_heart_nondis_xenium": "Heart", "Mouse_brain_coronal_xenium_57": "Mouse brain",
            "Human_tonsil_xenium_2": "Tonsil", "Human_breast_idc_xenium_rep2": "Breast"}
EMB = {"B": "full_expr_pooled", "A": "full_mae_pooled", "rand": "random_init0_pooled", "hand": "features_handcrafted"}
OUT = os.path.join(ROOT, "results/p2/gene_ranking")


def main():
    os.makedirs(OUT, exist_ok=True)
    md = ["# EXPLORATORY: genes the embeddings predict beyond cell type", "",
          "Not pre-registered. Ranking key: B's dR2_depth = R2(type + log counts + embedding) - R2(type + log counts), "
          "held-out folds. R2_type = cell type alone. r/ceil = median within-type r / noise ceiling (B). "
          "No multiple-testing control on the ranking itself.", ""]
    for sec, name in SECTIONS.items():
        g = pd.read_csv(os.path.join(ROOT, "results/p2", sec, "per_gene.csv"))
        t = pd.read_csv(os.path.join(ROOT, "results/p2", sec, "per_type_gene.csv"))
        t = t[t.included__primary]
        d = pd.DataFrame({"gene": g.gene, "detect_frac": g.detect_frac, "top50": g.top50, "R2_type": g.R2__M0})
        for k, e in EMB.items():
            d[f"{k}_dR2_type"] = g[f"R2__M2__{e}"] - g.R2__M0
            d[f"{k}_dR2_size"] = g[f"R2__M2s__{e}"] - g.R2__M0s
            d[f"{k}_dR2_depth"] = g[f"R2__M2d__{e}"] - g.R2__M0d
            d[f"{k}_rw_over_ceil"] = d.gene.map((t[f"r_within__M1__{e}"] / t.ceiling).groupby(t.gene).median())
        d["B_minus_rand_dR2_depth"] = d.B_dR2_depth - d.rand_dR2_depth
        d = d.sort_values("B_dR2_depth", ascending=False)
        d.to_csv(os.path.join(OUT, f"{sec}.csv"), index=False)
        top = d.head(20)
        md += [f"## {name} ({len(d)} detected genes)", "",
               "| gene | R2_type | B dR2_type | B dR2_size | B dR2_depth | A dR2_depth | rand dR2_depth | B r/ceil |",
               "|---|---|---|---|---|---|---|---|"]
        md += [f"| {r.gene} | {r.R2_type:.3f} | {r.B_dR2_type:.3f} | {r.B_dR2_size:.3f} | {r.B_dR2_depth:.3f} | "
               f"{r.A_dR2_depth:.3f} | {r.rand_dR2_depth:.3f} | "
               f"{'' if np.isnan(r.B_rw_over_ceil) else f'{r.B_rw_over_ceil:.2f}'} |" for r in top.itertuples()]
        md.append("")
    open(os.path.join(OUT, "top_genes.md"), "w").write("\n".join(md))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
