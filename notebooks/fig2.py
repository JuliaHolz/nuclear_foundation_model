"""Figure 2 (P1): cell-type separation per embedding, plus UMAPs of the held-out mouse brain section.

Choices (LOG.md, "Figure decisions", Fig 2):
  - Main metrics: kNN accuracy and probe balanced accuracy. Macro-F1, silhouette, Leiden ARI/NMI and the CLS rows go to a
    supplementary table.
  - Panel a is drawn in two layouts for the student to choose from:
      layout 1: dot plot, x = label level, one dot per held-out section (mean +/- CI), with a B - A paired-difference panel;
      layout 2: one facet per section x level, x = embedding.
  - Chance lines: 1/K for balanced accuracy, majority-class rate for kNN accuracy (the `chance` column of the P1 output).
  - Panel b: UMAPs of Mouse_brain_coronal_xenium_57 for A (MAE), B (expression) and random-init.
  - NuSPIRe is a reference embedding; every figure is written with and without it. Until it is embedded its slot says so.

--source test (default) reads the P1 pipeline-test outputs in results/p1_tests/ (synthetic labels: area/DAPI tertiles,
random labels) and watermarks everything "TEST LABELS - NOT RESULTS"; panel b is coloured by nucleus area.
--source real reads results/p1/<section>/{metrics,pairs}.csv (same schema, label in {coarse, fine}) and colours panel b
by the reviewed all-gene labels. Do not run --source real before the annotation review is signed off.

Usage: .env/bin/python notebooks/fig2.py [--source test|real]
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = "results/figures"
MOUSE = "Mouse_brain_coronal_xenium_57"
EMB = [  # (key in P1 output, display name, colour)
    ("full_mae:pooled", "A: MAE", "#1f77b4"),
    ("full_expr:pooled", "B: expression", "#d62728"),
    ("random_init0:pooled", "Random init", "#7f7f7f"),
    ("nuspire:pooled", "NuSPIRe", "#9467bd"),
]
NUSPIRE = "nuspire:pooled"
A, B = "full_mae:pooled", "full_expr:pooled"
MAIN = [("knn", "accuracy", "kNN accuracy"), ("probe", "balanced_accuracy", "Probe balanced accuracy")]
SHORT = {"Human_heart_nondis_xenium": "Heart", "Mouse_brain_coronal_xenium_57": "Mouse brain",
         "Human_tonsil_xenium_2": "Tonsil", "Human_breast_idc_xenium_rep2": "Breast"}
MARKERS = {"Human_heart_nondis_xenium": "o", "Mouse_brain_coronal_xenium_57": "s",
           "Human_tonsil_xenium_2": "^", "Human_breast_idc_xenium_rep2": "D"}
WATERMARK = "TEST LABELS – NOT RESULTS"

# Test-mode inputs: which P1 test run stands in for each section's study run.
TEST_RUNS = {"Human_heart_nondis_xenium": "block", "Human_tonsil_xenium_2": "timing"}
TEST_LEVELS = ["area3", "dapi3", "rand5", "rand20"]
REAL_LEVELS = ["coarse", "fine"]


def load(source):
    mets, pairs = [], []
    if source == "test":
        for sec, run in TEST_RUNS.items():
            d = f"results/p1_tests/{sec}"
            mets.append(pd.read_csv(f"{d}/{run}_metrics.csv"))
            pairs.append(pd.read_csv(f"{d}/{run}_pairs.csv").assign(section=sec))
        levels = TEST_LEVELS
    else:
        for sec in SHORT:
            d = f"results/p1/{sec}"
            if not os.path.exists(f"{d}/metrics.csv"):
                print("missing", d); continue
            mets.append(pd.read_csv(f"{d}/metrics.csv"))
            pairs.append(pd.read_csv(f"{d}/pairs.csv").assign(section=sec))
        levels = REAL_LEVELS
        done = [sec for sec in SHORT if os.path.exists(f"results/p1/{sec}/metrics.csv")]
        if len(done) < len(SHORT):  # partial data: never write the final file names
            PARTIAL["tag"] = "_DRAFT_" + "_".join(SHORT[x] for x in done).replace(" ", "")
            PARTIAL["mark"] = "DRAFT – " + ", ".join(SHORT[x] for x in done).upper() + " ONLY"
    m, p = pd.concat(mets, ignore_index=True), pd.concat(pairs, ignore_index=True)
    levels = [l for l in levels if l in set(m["label"])]
    return m, p, levels


def embeddings(with_nuspire):
    return [e for e in EMB if with_nuspire or e[0] != NUSPIRE]


PARTIAL = {"tag": "", "mark": ""}  # set by load() when --source real has fewer than all 4 sections


def watermark(fig, source):
    if source == "test" or PARTIAL["mark"]:
        fig.text(0.5, 0.5, WATERMARK if source == "test" else PARTIAL["mark"], ha="center", va="center", rotation=25, fontsize=34, color="red",
                 alpha=0.18, weight="bold", zorder=100)


def save(fig, name, source, with_nuspire):
    tag = ("" if with_nuspire else "_noNuSPIRe") + ("_TEST" if source == "test" else PARTIAL["tag"])
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}{tag}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", f"{OUT}/{name}{tag}.pdf/png")


def pending_note(ax, x, y, text="not yet\nembedded"):
    ax.text(x, y, text, ha="center", va="center", fontsize=6, color="#9467bd", style="italic")


def layout1(m, p, levels, source, with_nuspire):
    embs = embeddings(with_nuspire)
    secs = [s for s in SHORT if s in set(m["section"])]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), gridspec_kw={"width_ratios": [3, 1, 3, 1]})
    w = 0.8 / len(embs)
    for j, (meth, metric, title) in enumerate(MAIN):
        ax, axd = axes[2 * j], axes[2 * j + 1]
        for li, lev in enumerate(levels):
            for s in secs:  # chance segment per section across the level group
                c = m.query("section == @s and label == @lev and method == @meth and metric == @metric")["chance"]
                if len(c):
                    ax.hlines(c.iloc[0], li - 0.42, li + 0.42, colors="k", linestyles=":", lw=0.8)
            for ei, (key, name, col) in enumerate(embs):
                x0 = li - 0.4 + w * (ei + 0.5)
                sub = m.query("label == @lev and embedding == @key and method == @meth and metric == @metric")
                if not len(sub):
                    if key == NUSPIRE:
                        pending_note(ax, x0, 0.1)
                    continue
                for si, s in enumerate(secs):
                    r = sub[sub["section"] == s]
                    if not len(r):
                        continue
                    r = r.iloc[0]
                    xs = x0 + (si - (len(secs) - 1) / 2) * w * 0.25
                    ax.errorbar(xs, r.value, yerr=[[r.value - r.ci_lo], [r.ci_hi - r.value]], fmt=MARKERS[s],
                                color=col, ms=4, lw=0.8, capsize=0)
                ax.hlines(sub["value"].mean(), x0 - w * 0.4, x0 + w * 0.4, colors=col, lw=1.6)
        ax.set_xticks(range(len(levels)), levels)
        ax.set_xlim(-0.5, len(levels) - 0.5); ax.set_ylim(0, 1.02)
        ax.set_title(title, fontsize=9); ax.set_ylabel(title if j == 0 else "")
        ax.spines[["top", "right"]].set_visible(False)
        # B - A paired difference (with block-bootstrap CI)
        dd = p.query("a == @A and b == @B and method == @meth and metric == @metric")
        for li, lev in enumerate(levels):
            for si, s in enumerate(secs):
                r = dd[(dd["label"] == lev) & (dd["section"] == s)]
                if not len(r):
                    continue
                r = r.iloc[0]
                xs = li + (si - (len(secs) - 1) / 2) * 0.18
                ax_col = "#d62728" if r.excludes_zero and r["diff"] > 0 else ("#1f77b4" if r.excludes_zero else "k")
                axd.errorbar(xs, r["diff"], yerr=[[r["diff"] - r.ci_lo], [r.ci_hi - r["diff"]]], fmt=MARKERS[s],
                             color=ax_col, ms=3.5, lw=0.8)
        axd.axhline(0, color="k", lw=0.6)
        axd.set_xticks(range(len(levels)), levels, rotation=90, fontsize=7)
        axd.set_xlim(-0.5, len(levels) - 0.5)
        axd.set_title("B − A\n(coloured if CI excludes 0)", fontsize=8); axd.tick_params(labelsize=7)
        axd.spines[["top", "right"]].set_visible(False)
    h = [plt.Line2D([], [], color=c, marker="o", ls="", label=n) for _, n, c in embs]
    h += [plt.Line2D([], [], color="k", marker=MARKERS[s], ls="", label=SHORT[s]) for s in secs]
    h += [plt.Line2D([], [], color="k", ls=":", label="chance")]
    fig.legend(handles=h, loc="lower center", ncol=len(h), fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    watermark(fig, source)
    save(fig, "fig2a_layout1", source, with_nuspire)


def layout2(m, levels, source, with_nuspire):
    embs = embeddings(with_nuspire)
    secs = [s for s in SHORT if s in set(m["section"])]
    fig, axes = plt.subplots(len(secs), len(levels), figsize=(2.3 * len(levels), 2.2 * len(secs)),
                             squeeze=False, sharey=True)
    mcol = {"knn": "#2ca02c", "probe": "#ff7f0e"}
    for i, s in enumerate(secs):
        for j, lev in enumerate(levels):
            ax = axes[i, j]
            for k, (meth, metric, title) in enumerate(MAIN):
                off = -0.15 if k == 0 else 0.15
                c = m.query("section == @s and label == @lev and method == @meth and metric == @metric")["chance"]
                if len(c):
                    ax.axhline(c.iloc[0], color=mcol[meth], ls=":", lw=0.8)
                for ei, (key, name, col) in enumerate(embs):
                    r = m.query("section == @s and label == @lev and embedding == @key and method == @meth "
                                "and metric == @metric")
                    if not len(r):
                        if key == NUSPIRE and k == 0:
                            pending_note(ax, ei, 0.1)
                        continue
                    r = r.iloc[0]
                    ax.errorbar(ei + off, r.value, yerr=[[r.value - r.ci_lo], [r.ci_hi - r.value]], fmt="o",
                                color=mcol[meth], ms=3.5, lw=0.8)
            if not len(m.query("section == @s and label == @lev")):
                ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center", fontsize=7, color="0.5")
            ax.set_xticks(range(len(embs)), [n for _, n, _ in embs], rotation=60, fontsize=7)
            ax.set_ylim(0, 1.02); ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title(lev, fontsize=9)
            if j == 0:
                ax.set_ylabel(SHORT[s], fontsize=9)
            if i < len(secs) - 1:
                ax.set_xticklabels([])
    h = [plt.Line2D([], [], color=mcol[me], marker="o", ls="", label=t) for me, _, t in MAIN]
    h += [plt.Line2D([], [], color="k", ls=":", label="chance (1/K for balanced acc.; majority rate for kNN acc.)")]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    watermark(fig, source)
    save(fig, "fig2a_layout2", source, with_nuspire)


def umap_panel(source, with_nuspire):
    embs = embeddings(with_nuspire)
    key2file = {"full_mae:pooled": "full_mae", "full_expr:pooled": "full_expr",
                "random_init0:pooled": "random_init0", NUSPIRE: "nuspire"}
    if source == "test":
        f = pd.read_parquet(f"results/features/{MOUSE}/handcrafted.parquet", columns=["row", "area_um2"])
        colour = f.set_index("row")["area_um2"]
        lo, hi = colour.quantile([0.01, 0.99])
        cat = None
    else:
        z = np.load(f"results/embed/{MOUSE}/full_mae.npz")
        emb_ids = pd.Series(z["cell_id"].astype(str))
        emb_rows = z["row"]  # h5 row of each embedding entry; the UMAP parquet's `row` is this h5 row
        lab = pd.read_parquet(f"results/labels/{MOUSE}/all/labels.parquet")
        names = pd.read_csv(f"results/labels/{MOUSE}/all/proposed_names.csv")  # reviewed names (review complete 2026-12-07)
        lab = lab.merge(names[["fine_cluster", "coarse_proposed"]], left_on="fine", right_on="fine_cluster")
        lab = pd.Series(lab["coarse_proposed"].values, index=lab["cell_id"].astype(str))
        cat = pd.Series(lab.reindex(emb_ids).values, index=emb_rows)  # indexed by h5 row (was positional: bug)
        cats = sorted(cat.dropna().unique())
        cmap = plt.get_cmap("tab20")
    fig, axes = plt.subplots(1, len(embs), figsize=(3.1 * len(embs), 3.3))
    sc = None
    for ax, (key, name, col) in zip(axes, embs):
        path = f"results/fig2/umap/{key2file[key]}.parquet"
        ax.set_title(name, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
        if not os.path.exists(path):
            ax.text(0.5, 0.5, "not yet embedded" if key == NUSPIRE else "UMAP pending", ha="center",
                    va="center", transform=ax.transAxes, fontsize=8, color="0.4", style="italic")
            continue
        u = pd.read_parquet(path)
        rng = np.random.default_rng(0)
        o = rng.permutation(len(u))  # random draw order so no group is systematically on top
        u = u.iloc[o]
        if cat is None:
            sc = ax.scatter(u.x, u.y, c=colour.reindex(u.row).values, s=0.3, lw=0, cmap="viridis",
                            vmin=lo, vmax=hi, rasterized=True)
        else:
            cc = cat.reindex(u.row.values).values
            for ci, cname in enumerate(cats):
                sel = cc == cname
                ax.scatter(u.x[sel], u.y[sel], s=0.3, lw=0, color=cmap(ci % 20), rasterized=True, label=cname)
    if cat is None and sc is not None:
        fig.colorbar(sc, ax=list(axes), shrink=0.7, label="Nucleus area (µm²)")
    elif cat is not None:
        h = [plt.Line2D([], [], color=cmap(i % 20), marker="o", ls="", label=c) for i, c in enumerate(cats)]
        fig.legend(handles=h, loc="lower center", ncol=min(6, len(h)), fontsize=7, frameon=False,
                   bbox_to_anchor=(0.5, -0.1))
    fig.suptitle(f"{SHORT[MOUSE]} (held out)", fontsize=9, y=1.04)
    if source == "test":
        watermark(fig, source)
    fig.text(0.5, -0.16, "Unresolved / unlabelled nuclei not shown" if cat is not None else "", ha="center", fontsize=7, color="0.4")
    keep = dict(PARTIAL); PARTIAL.update(tag="", mark="")  # mouse-brain UMAP is complete regardless of P1 progress
    save(fig, "fig2b_umap", source, with_nuspire)
    PARTIAL.update(keep)


def supp_table(m, source):
    t = m.copy()
    t["cell"] = t.apply(lambda r: f"{r.value:.3f}" + (f" [{r.ci_lo:.3f}, {r.ci_hi:.3f}]"
                                                       if pd.notna(r.ci_lo) else ""), axis=1)
    t["col"] = t["method"] + ":" + t["metric"]
    piv = t.pivot_table(index=["section", "label", "K", "embedding"], columns="col", values="cell", aggfunc="first")
    tag = "_TEST" if source == "test" else PARTIAL["tag"]
    piv.to_csv(f"{OUT}/fig2_supp_table{tag}.csv")
    with open(f"{OUT}/fig2_supp_table{tag}.md", "w") as f:
        if source == "test":
            f.write(f"**{WATERMARK}** (P1 pipeline tests on synthetic labels)\n\n")
        r = piv.reset_index().fillna("")
        f.write("| " + " | ".join(map(str, r.columns)) + " |\n|" + "---|" * r.shape[1] + "\n")
        for row in r.itertuples(index=False):
            f.write("| " + " | ".join(map(str, row)) + " |\n")
    print("wrote", f"{OUT}/fig2_supp_table{tag}.csv/md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["test", "real"], default="test")
    src = ap.parse_args().source
    os.makedirs(OUT, exist_ok=True)
    m, p, levels = load(src)
    for wn in (True, False):
        layout1(m, p, levels, src, wn)
        layout2(m, levels, src, wn)
        umap_panel(src, wn)
    supp_table(m, src)


if __name__ == "__main__":
    main()
