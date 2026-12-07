"""EXPLORATORY (not pre-registered): compare the gene ranking with broad lineages vs fine Leiden clusters as the
cell-type control. Inputs: results/p2/gene_ranking/<sec>.csv (broad) and results/p2_fine_explore/<sec>/per_gene.csv
(fine; scripts/p2_fine_explore.py). Ranking key in both: B's dR2_depth = R2(type + log counts + embedding) -
R2(type + log counts). Writes results/p2_fine_explore/{<sec>_ranking.csv, comparison.md}.
Usage: .env/bin/python -m notebooks.p2_gene_ranking_fine
"""
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SECTIONS = {"Human_heart_nondis_xenium": "Heart", "Mouse_brain_coronal_xenium_57": "Mouse brain",
            "Human_tonsil_xenium_2": "Tonsil", "Human_breast_idc_xenium_rep2": "Breast"}
EMB = {"B": "full_expr_pooled", "A": "full_mae_pooled", "rand": "random_init0_pooled", "hand": "features_handcrafted"}
OUT = os.path.join(ROOT, "results/p2_fine_explore")


def main():
    md = ["# EXPLORATORY: genes predicted beyond cell type, broad lineages vs fine Leiden clusters", "",
          "Not pre-registered. Key: B dR2_depth (embedding over type + log counts), held-out folds, x2 targets. "
          "'broad' = P2 lineages; 'fine' = thin1 Leiden res 1.0 clusters (same cells). Top 20 by the fine ranking; "
          "broad rank shown for comparison. No significance testing.", ""]
    for sec, name in SECTIONS.items():
        f = os.path.join(OUT, sec, "per_gene.csv")
        if not os.path.exists(f):
            md += [f"## {name}: not finished", ""]
            continue
        g = pd.read_csv(f)
        meta = json.load(open(os.path.join(OUT, sec, "meta.json")))
        d = pd.DataFrame({"gene": g.gene, "R2_fine": g.R2__M0})
        for k, e in EMB.items():
            d[f"{k}_dR2_fine"] = g[f"R2__M2__{e}"] - g.R2__M0
            d[f"{k}_dR2_size_fine"] = g[f"R2__M2s__{e}"] - g.R2__M0s
            d[f"{k}_dR2_depth_fine"] = g[f"R2__M2d__{e}"] - g.R2__M0d
        b = pd.read_csv(os.path.join(ROOT, "results/p2/gene_ranking", f"{sec}.csv")).reset_index(drop=True)
        b["rank_broad"] = b.index + 1
        d = d.merge(b[["gene", "rank_broad", "R2_type", "B_dR2_depth", "A_dR2_depth"]].rename(
            columns={"R2_type": "R2_broad", "B_dR2_depth": "B_dR2_depth_broad", "A_dR2_depth": "A_dR2_depth_broad"}),
            on="gene", how="left")
        d = d.sort_values("B_dR2_depth_fine", ascending=False).reset_index(drop=True)
        d["rank_fine"] = d.index + 1
        d.to_csv(os.path.join(OUT, f"{sec}_ranking.csv"), index=False)
        tot_b, tot_f = d.B_dR2_depth_broad.clip(lower=0).sum(), d.B_dR2_depth_fine.clip(lower=0).sum()
        md += [f"## {name}: {meta['K_fine']} fine clusters, {meta['n']:,} nuclei, same rows as P2: "
               f"{meta['same_rows_as_p2']}", "",
               f"Sum over genes of B dR2_depth: broad {tot_b:.3f}, fine {tot_f:.3f} ({tot_f / tot_b:.0%} remains). "
               f"Median gene: broad {d.B_dR2_depth_broad.median():.4f}, fine {d.B_dR2_depth_fine.median():.4f}.", "",
               "| fine rank | gene | broad rank | R2 broad type | R2 fine type | B dR2_depth broad | B dR2_depth fine "
               "| A fine | rand fine | B dR2_size fine |", "|---|---|---|---|---|---|---|---|---|---|"]
        md += [f"| {r.rank_fine} | {r.gene} | {r.rank_broad} | {r.R2_broad:.3f} | {r.R2_fine:.3f} | "
               f"{r.B_dR2_depth_broad:.3f} | {r.B_dR2_depth_fine:.3f} | {r.A_dR2_depth_fine:.3f} | "
               f"{r.rand_dR2_depth_fine:.3f} | {r.B_dR2_size_fine:.3f} |" for r in d.head(20).itertuples()]
        top_b = b.head(20).gene
        moved = d.set_index("gene").loc[top_b, ["rank_broad", "rank_fine", "B_dR2_depth_broad", "B_dR2_depth_fine"]]
        md += ["", "Broad top 20 -> fine rank: " + ", ".join(f"{gname} {int(r.rank_broad)}->{int(r.rank_fine)} "
                                                           f"({r.B_dR2_depth_broad:.3f}->{r.B_dR2_depth_fine:.3f})"
                                                           for gname, r in moved.iterrows()), ""]
    open(os.path.join(OUT, "comparison.md"), "w").write("\n".join(md))
    print("wrote", os.path.join(OUT, "comparison.md"))


if __name__ == "__main__":
    main()
