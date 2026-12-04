"""Figure 1b: nucleus radius R per tissue against the 10 um limit of the 20 um crop (all 54 sections: 50 training + 4 held-out).

Reads only results/: results/boxsize/R_<section>.parquet (Tier 1, src/boxsize.py) and results/fig1/R/R_<section>.parquet
(Tier 2, scripts/fig1_section.py; same R definition and the same nucleus population as the extraction R filter).
Writes results/figures/fig1b_radius.{pdf,png} and results/figures/fig1b_radius_table.csv.

Usage: .env/bin/python notebooks/fig1b_radius.py
"""
import csv
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R_MAX = 10.0
LO, HI = 1, 99  # violins drawn over the 1st-99th percentile of each tissue's R (tails trimmed for display only)


DISPLAY = {"human_bone": "human bone marrow", "human_lymph": "human lymph node",
           "human_pancreatic": "human pancreatic cancer", "mouse_pup": "mouse pup (whole body)"}


def tissue_of(section):  # same grouping as src/boxsize.py
    species, organ = section.split("_")[:2]
    return f"{species.lower()}_{organ}"


def main():
    meta = list(csv.DictReader(open(os.path.join(ROOT, "results/fig1/sections.csv"))))  # 54 sections, role from sections.csv
    secs, roles = [r["section"] for r in meta], {r["section"]: r["role"] for r in meta}
    by_t, rows = {}, []
    for s in secs:
        p1 = os.path.join(ROOT, "results/boxsize", f"R_{s}.parquet")
        p2 = os.path.join(ROOT, "results/fig1/R", f"R_{s}.parquet")
        p = p1 if os.path.exists(p1) else p2
        if not os.path.exists(p):
            print("missing R:", s)
            continue
        R = pd.read_parquet(p, columns=["R_um"])["R_um"].to_numpy()
        t = tissue_of(s)
        by_t.setdefault(t, []).append(R)
        rows.append(dict(section=s, tissue=t, role=roles[s], n=len(R), n_excluded=int((R > R_MAX).sum()),
                         frac_excluded=float((R > R_MAX).mean()), R_median=float(np.median(R)),
                         source=os.path.relpath(p, ROOT)))
    tab = pd.DataFrame(rows)
    os.makedirs(os.path.join(ROOT, "results/figures"), exist_ok=True)
    tab.to_csv(os.path.join(ROOT, "results/figures/fig1b_radius_table.csv"), index=False)
    held = set(tab.loc[tab["role"].str.startswith("heldout"), "tissue"])
    tissues = sorted(by_t, key=lambda t: (t.split("_")[0], t))
    data = [np.concatenate(by_t[t]) for t in tissues]
    fig, ax = plt.subplots(figsize=(1.2 + 0.55 * len(tissues), 4.2))
    trimmed = [d[(d >= np.percentile(d, LO)) & (d <= np.percentile(d, HI))] for d in data]
    vp = ax.violinplot(trimmed, showextrema=False, showmedians=True, widths=0.8)
    for b in vp["bodies"]:
        b.set_facecolor("#7aa6c2"), b.set_alpha(0.7)
    ax.axhline(R_MAX, color="#c0392b", ls="--", lw=1)
    ax.text(len(tissues) + 0.45, R_MAX, "10 µm = half the 20 µm crop", color="#c0392b", fontsize=7, va="bottom", ha="right")
    for i, d in enumerate(data, 1):
        ax.text(i, 11.2, f"{100 * (d > R_MAX).mean():.2f}%", ha="center", fontsize=6.5, rotation=90, va="bottom")
    labels = [DISPLAY.get(t, t.replace("_", " ")) + (" *" if t in held else "") + f" ({len(by_t[t])})" for t in tissues]
    ax.set_xticks(range(1, len(tissues) + 1), labels, rotation=60, ha="right", fontsize=7)
    ax.set_ylim(0, 13)
    ax.set_ylabel("nucleus radius R (µm)")
    ax.set_title("% above each violin: nuclei excluded (R > 10 µm)", fontsize=8)
    cap = (f"Violins: {LO}st–{HI}th percentile of nucleus radius R per tissue, pooled over sections (n = sections; tails "
           "trimmed for display only); bar = median. Numbers: % of nuclei with R > 10 µm, which are excluded because they "
           "would not fit the 20 µm crop (dashed line = 10 µm). R = largest distance from the nucleus polygon's area centroid "
           "to its boundary; one nucleus per cell (XOA 2.0 sections: single-nucleus cells only, as in extraction). "
           f"* tissue includes a held-out section. {len(tab)} sections, {tab['n'].sum():,} nuclei, "
           f"{100 * tab['n_excluded'].sum() / tab['n'].sum():.2f}% excluded overall.")
    open(os.path.join(ROOT, "results/figures/fig1b_radius_caption.txt"), "w").write(cap + "\n")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(ROOT, f"results/figures/fig1b_radius.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    t = tab.groupby("tissue")[["n", "n_excluded"]].sum()
    t["pct"] = 100 * t["n_excluded"] / t["n"]
    print(t.sort_values("pct").to_string())
    print(f"{len(tab)} sections, {tab['n'].sum()} nuclei, excluded {100 * tab['n_excluded'].sum() / tab['n'].sum():.3f}%")


if __name__ == "__main__":
    main()
