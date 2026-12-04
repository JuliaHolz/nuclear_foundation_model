"""DRAFT extra panel for Figure 1: where nuclei are removed, per section (stacked horizontal bars, grouped by tissue).

Reads results/fig1/filter_funnel.csv (scripts/fig1_filter_funnel.py). Per section, not per tissue: several tissues mix
sections with very different losses (e.g. segmentation variants, XOA 2.0 multi-nucleus cells), which pooling would hide.
Writes results/figures/fig1_extra_filters_draft.{pdf,png} and a per-tissue variant fig1_extra_filters_draft_tissue.{pdf,png}.

Usage: .env/bin/python notebooks/fig1_extra_filters.py
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS = [("no_nucleus", "no nucleus", "#8c8c8c"), ("multi_nucleus", "2+ nuclei (XOA 2.0)", "#b07aa1"),
         ("low_counts", "< 10 counts", "#edc948"), ("R_gt_10um", "R > 10 µm", "#e15759"),
         ("edge_or_no_mask", "image edge / no mask", "#ff9da7"), ("small_area", "area < 8 µm²", "#f28e2b"),
         ("dim", "dim (stretched DAPI < 0.15)", "#4e79a7")]
CAPTION = ("Fraction of all cells in each section removed at each step, in order (each cell counted at the first step it "
           "fails); the remainder (white) are the nuclei the models use. Steps up to R > 10 µm are exact over all cells. "
           "Edge/no-mask is the rate among extraction candidates; the two load-time filters (area, dim) are rates among "
           "stored nuclei, which for the 400k-capped training sections (†) are a random sample of the eligible nuclei.")


def bars(ax, df, labels):
    left = np.zeros(len(df))
    y = np.arange(len(df))[::-1]
    for k, name, col in STEPS:
        v = df[k].to_numpy()
        ax.barh(y, v, left=left, color=col, label=name, height=0.8, lw=0)
        left += v
    ax.barh(y, df["kept"].to_numpy(), left=left, color="white", edgecolor="0.7", lw=0.3, height=0.8, label="kept")
    for yi, k, rem in zip(y, df["kept"].to_numpy(), left):
        ax.text(1.005, yi, f"{100 * (1 - k):.1f}%", va="center", fontsize=5.5, transform=ax.get_yaxis_transform())
    ax.set_yticks(y, labels, fontsize=5.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("fraction of cells in the section")


def main():
    df = pd.read_csv(os.path.join(ROOT, "results/fig1/filter_funnel.csv"))
    df = df.sort_values(["tissue", "section"]).reset_index(drop=True)
    os.makedirs(os.path.join(ROOT, "results/figures"), exist_ok=True)
    labels = [f"{s}{' †' if c else ''}{' (held-out)' if r.startswith('heldout') else ''}"
              for s, c, r in zip(df["section"], df["capped"], df["role"])]
    fig, ax = plt.subplots(figsize=(7.5, 0.16 * len(df) + 1.5))
    bars(ax, df, labels)
    # tissue separators
    y = np.arange(len(df))[::-1]
    for i in range(1, len(df)):
        if df["tissue"].iat[i] != df["tissue"].iat[i - 1]:
            ax.axhline(y[i] + 0.5, color="0.5", lw=0.4)
    ax.set_title("DRAFT — nuclei removed per step (right: % removed in total)", fontsize=8)
    ax.set_ylim(-0.7, len(df) - 0.3)
    ax.legend(fontsize=6, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.6 / (0.16 * len(df) + 1.5) - 0.02),
              frameon=False)
    open(os.path.join(ROOT, "results/figures/fig1_extra_filters_draft_caption.txt"), "w").write(CAPTION + "\n")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(ROOT, f"results/figures/fig1_extra_filters_draft.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # per tissue: cell-weighted means of the per-section fractions
    cols = [k for k, _, _ in STEPS] + ["kept"]
    w = df[cols].multiply(df["n_cells"], axis=0)
    w["tissue"] = df["tissue"]
    t = w.groupby("tissue")[cols].sum()
    t = t.div(t.sum(1), axis=0).reset_index()
    fig, ax = plt.subplots(figsize=(7.5, 0.22 * len(t) + 1.5))
    bars(ax, t, list(t["tissue"]))
    ax.set_title("DRAFT — per tissue (cell-weighted over sections)", fontsize=8)
    ax.set_ylim(-0.7, len(t) - 0.3)
    ax.legend(fontsize=6, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(ROOT, f"results/figures/fig1_extra_filters_draft_tissue.{ext}"), dpi=200,
                    bbox_inches="tight")
    plt.close(fig)
    t.to_csv(os.path.join(ROOT, "results/fig1/filter_funnel_tissue.csv"), index=False, float_format="%.6g")
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
