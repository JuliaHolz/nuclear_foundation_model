"""Counts-per-cell QC for the held-out sections used for cell typing (student question, 2026-12-07: should cells be
quality-filtered by transcript count before clustering?). Diagnostic only: changes no labels.

For each section: total panel counts and detected genes per cell for ALL cells (before the min_counts filter), and
total counts of the thinned half x1 for the cells that were clustered (>= min_counts; same thinning as the P2 labels).
Also: what share of Unresolved / low-confidence cells sit in each count band.

Outputs: results/labels/qc/counts_per_cell.{png,pdf}, results/labels/qc/count_bands.csv
Usage: .env/bin/python -m scripts.count_qc
"""
import os

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.eval.labels import build_adata  # noqa: E402
from src.eval.thinning import thin  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results/labels/qc")
NAMES = {"Human_heart_nondis_xenium": "Heart", "Mouse_brain_coronal_xenium_57": "Mouse brain",
         "Human_tonsil_xenium_2": "Tonsil", "Human_breast_idc_xenium_rep2": "Breast IDC"}
BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b"
BANDS = [(0, 10), (10, 20), (20, 30), (30, 50), (50, np.inf)]


def band(n):
    return pd.cut(n, [b[0] for b in BANDS] + [np.inf], right=False,
                  labels=[f"{a}-{b - 1}" if np.isfinite(b) else f">={a}" for a, b in BANDS])


def main():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs/labels.yaml")))
    os.makedirs(OUT, exist_ok=True)
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
    rows = []
    bins = np.logspace(0, np.log10(5000), 70)
    for ax, sec in zip(axs.ravel(), NAMES):
        a = build_adata(sec, "all", dict(cfg, min_counts=0))
        X = a.X.tocsr()
        tot = np.asarray(X.sum(1)).ravel()
        ngen = np.diff(X.indptr)
        keep = tot >= cfg["min_counts"]
        x1, _ = thin(X[keep], sec)  # identical input to the P2 thin1 run -> identical x1
        tot1 = np.asarray(x1.sum(1)).ravel()
        ids = a.obs_names[keep]

        ax.hist(np.clip(tot, 1, None), bins=bins, histtype="step", lw=2, color=BLUE, label="all counts (all cells)")
        ax.hist(np.clip(tot1, 1, None), bins=bins, histtype="step", lw=2, color=ORANGE,
                label="x1 half (clustered cells; P2 types)")
        for t in (10, 20, 30):
            ax.axvline(t, color=INK2, lw=1, ls=":")
            ax.text(t, 1.0, f" {t}", transform=ax.get_xaxis_transform(), va="top", fontsize=8, color=INK2)
        ax.set_xscale("log")
        med, med1 = np.median(tot), np.median(tot1)
        txt = (f"n = {len(tot):,} cells\nmedian {med:.0f} counts, {np.median(ngen):.0f} genes\n"
               f"<10: {np.mean(tot < 10):.1%}   10-29: {np.mean((tot >= 10) & (tot < 30)):.1%}\n"
               f"x1 median {med1:.0f};  x1 <10: {np.mean(tot1 < 10):.1%}")
        ax.text(0.98, 0.97, txt, transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK)
        ax.set_title(NAMES[sec], loc="left", fontsize=11, color=INK)
        ax.set_xlabel("transcript counts per cell (log scale)", fontsize=9, color=INK2)
        ax.set_ylabel("cells", fontsize=9, color=INK2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=8, colors=INK2)

        # bands vs Unresolved / low confidence, for each label set
        for ls, n in (("all", tot[keep]), ("thin1", tot1)):
            lab = pd.read_parquet(os.path.join(ROOT, "results/labels", sec, ls, "labels.parquet"))
            pn = pd.read_csv(os.path.join(ROOT, "results/labels", sec, ls, "proposed_names.csv"))
            lab = lab.set_index("cell_id").loc[ids]
            m = pn.set_index("fine_cluster")
            unres = lab["fine"].map(m["coarse_proposed"]).eq("Unresolved").to_numpy()
            low = lab["fine"].map(m["confidence"]).eq("low").to_numpy()
            b = band(n)
            for bb in b.categories:
                sel = (b == bb)
                rows.append(dict(section=sec, label_set=ls, count_band=bb, n_cells=int(sel.sum()),
                                 frac_of_clustered=round(float(sel.mean()), 4),
                                 frac_unresolved=round(float(unres[sel].mean()), 4) if sel.any() else np.nan,
                                 frac_low_conf=round(float(low[sel].mean()), 4) if sel.any() else np.nan))
        print(sec, "done", flush=True)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Transcript counts per cell, held-out sections (dotted: candidate thresholds 10 / 20 / 30)",
                 fontsize=11, color=INK)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"counts_per_cell.{ext}"), dpi=150)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "count_bands.csv"), index=False)


if __name__ == "__main__":
    main()
