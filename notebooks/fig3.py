"""Figure 3 (P2): expression beyond cell type, measured against a noise ceiling.

PLAN.md deliverables: per-gene R²(M1) vs R²(M0) for A and B; within-type r as a fraction of the noise ceiling.
Design and thresholds: LOG.md, [Student] P2 decisions 2026-12-07 (Q1–Q8). Inputs are the combine-stage outputs of
scripts/p2_run.py (src/eval/p2.combine): summary.csv, per_gene.csv, per_type_gene.csv, dropped.csv, verdict.csv.

  a  per gene, R²(M1: embedding) vs R²(M0: type alone), one panel each for A (MAE) and B (expression); top-50 genes
     (by within-type variance) filled, other detected genes hollow; y = x line.
  b  within-type r / ceiling per (type, gene) pair, top-50 genes, primary inclusion (type >= 50 cells, ceiling >= 0.1):
     faint points = pairs, dot + bar = median with block-bootstrap CI (summary.csv). Dashed line: the rule's 0.5.
  c  the rule's second half (Q6): B − A in median overall r and in median within-type r (M1, top-50), per section,
     with the CI of Δ_overall − Δ_within.
  Supplementary (fig3_supp): median ΔR² over type (M2 − M0) per predictor, with the size-alone and depth controls, and
  the number of genes significant at FDR 0.05 against the within-type shuffle null.
  Caption facts (n analysed, types, genes, pairs dropped by each threshold, null repeats) go to fig3_caption.txt.

NuSPIRe is not part of P2 (Q5), so there is no with/without-NuSPIRe pair for this figure.
Usage: .env/bin/python notebooks/fig3.py [--root results/p2] [--sections SEC ...]
       (draft: --root results/p2_smoke, the heart smoke run with 20 shuffles)
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = "results/figures"
SECTIONS = ["Human_heart_nondis_xenium", "Mouse_brain_coronal_xenium_57", "Human_tonsil_xenium_2",
            "Human_breast_idc_xenium_rep2"]
SHORT = {"Human_heart_nondis_xenium": "Heart", "Mouse_brain_coronal_xenium_57": "Mouse brain",
         "Human_tonsil_xenium_2": "Tonsil", "Human_breast_idc_xenium_rep2": "Breast"}
MARKERS = {"Human_heart_nondis_xenium": "o", "Mouse_brain_coronal_xenium_57": "s",
           "Human_tonsil_xenium_2": "^", "Human_breast_idc_xenium_rep2": "D"}
# (tag in P2 outputs, display name, colour); colours shared with fig2/fig4
PRED = [("full_mae_pooled", "A: MAE", "#1f77b4"),
        ("full_expr_pooled", "B: expression", "#d62728"),
        ("head", "B: expression head", "#8c564b"),
        ("random_init0_pooled", "Random init", "#7f7f7f"),
        ("features_handcrafted", "Handcrafted", "#2ca02c")]
A, B = "full_mae_pooled", "full_expr_pooled"
INC = "primary"
SUFFIX = ""  # "_DRAFT" whenever the watermark is drawn, so drafts never overwrite final figures


def load(root, sections):
    D = {}
    for s in sections:
        d = os.path.join(root, s)
        if not os.path.exists(os.path.join(d, "verdict.csv")):
            print("missing", d)
            continue
        D[s] = {k: pd.read_csv(os.path.join(d, f"{k}.csv"))
                for k in ("summary", "per_gene", "per_type_gene", "dropped", "verdict")}
    if not D:
        raise SystemExit(f"no P2 outputs under {root}")
    return D


def draft_parts(root, secs):
    parts = []
    if len(secs) < 4:
        parts.append("HEART ONLY" if secs == ["Human_heart_nondis_xenium"] else "PARTIAL")
    if os.path.normpath(root) != os.path.normpath("results/p2"):
        parts.append("SMOKE RUN")
    return parts


def watermark(fig, root, secs):
    parts = draft_parts(root, secs)
    if parts:
        fig.text(0.5, 0.5, "DRAFT – " + " – ".join(parts), ha="center", va="center", rotation=20, fontsize=30,
                 color="red", alpha=0.16, weight="bold", zorder=100)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}{SUFFIX}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", f"{OUT}/{name}{SUFFIX}.pdf/png")


def summ(df, pred, metric, genes="top50", inc=INC):
    r = df.query("predictor == @pred and metric == @metric and genes == @genes and inclusion == @inc")
    return r.iloc[0] if len(r) else None


def panel_a(axes, D):
    lim = [0, 0]
    for ax, (tag, name, col) in zip(axes, PRED[:2]):
        for s, d in D.items():
            g = d["per_gene"]
            x, y, top = g["R2__M0"], g[f"R2__M1__{tag}"], g["top50"].astype(bool)
            ax.scatter(x[~top], y[~top], s=9, marker=MARKERS[s], facecolors="none", edgecolors="0.65", lw=0.5)
            ax.scatter(x[top], y[top], s=11, marker=MARKERS[s], color=col, lw=0, alpha=0.8)
            lim = [min(lim[0], np.nanmin(x), np.nanmin(y)), max(lim[1], np.nanmax(x), np.nanmax(y))]
        ax.set_title(name, fontsize=9, color=col)
        ax.set_ylabel("R²(M1): embedding alone", fontsize=8)
        ax.set_xlabel("R²(M0): cell type alone", fontsize=8)
        ax.tick_params(labelsize=7)
    pad = 0.03 * (lim[1] - lim[0])
    for ax in axes:
        ax.plot([lim[0] - pad, lim[1] + pad], [lim[0] - pad, lim[1] + pad], color="k", lw=0.6, ls="--")
        ax.set_xlim(lim[0] - pad, lim[1] + pad)
        ax.set_ylim(lim[0] - pad, lim[1] + pad)
        ax.set_aspect("equal")
    axes[0].text(-0.28, 1.12, "a   per-gene R², embedding vs cell type", transform=axes[0].transAxes, weight="bold",
                 fontsize=8, va="bottom", ha="left")


def panel_b(ax, D):
    secs = list(D)
    w = 0.8 / max(1, len(secs))
    rng = np.random.default_rng(0)
    for i, (tag, name, col) in enumerate(PRED):
        for j, s in enumerate(secs):
            x0 = i - 0.4 + w * (j + 0.5)
            t = D[s]["per_type_gene"]
            c = f"r_within__M1__{tag}" if tag != "head" else "r_within__head"
            if c not in t:
                continue
            sel = t["top50"].astype(bool) & t[f"included__{INC}"].astype(bool)
            v = (t.loc[sel, c] / t.loc[sel, "ceiling"]).to_numpy()
            ax.scatter(x0 + rng.uniform(-w * 0.3, w * 0.3, len(v)), v, s=2, color=col, alpha=0.18, lw=0)
            pred = f"M1__{tag}" if tag != "head" else "head"
            r = summ(D[s]["summary"], pred, "r_within_over_ceiling")
            if r is not None:
                ax.errorbar(x0, r["value"], yerr=[[r["value"] - r["ci_lo"]], [r["ci_hi"] - r["value"]]],
                            marker=MARKERS[s], color=col, mec="k", mew=0.5, ms=5, lw=1, capsize=0, zorder=5)
    ax.axhline(0.5, color="k", ls="--", lw=0.8)
    ax.text(-0.45, 0.5, "rule: 0.5 × ceiling", fontsize=7, va="bottom", ha="left",
            bbox=dict(fc="white", ec="none", pad=0.5))
    ax.axhline(0, color="0.6", lw=0.5)
    ax.set_xticks(range(len(PRED)), [p[1] for p in PRED], fontsize=7, rotation=20, ha="right")
    ax.set_ylabel("within-type r / noise ceiling\n(top-50 genes; type ≥ 50 cells, ceiling ≥ 0.1)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title("b   within-type r as a fraction of the noise ceiling", fontsize=8, loc="left", weight="bold")


def panel_c(ax, D):
    """Slope plot of B - A (overall vs within type), one line per section, labelled at the left with the verdict.
    The numeric Delta_overall - Delta_within [CI] values go in the caption (fig3_caption.txt), not on the axes."""
    secs = list(D)
    ys = [0.0]
    pts = []
    for s in secs:
        v = D[s]["verdict"].iloc[0]
        ax.plot([0, 1], [v["Delta_overall"], v["Delta_within"]], color="0.5", lw=0.8)
        ax.plot([0], [v["Delta_overall"]], marker=MARKERS[s], color="k", ms=5, ls="")
        ax.plot([1], [v["Delta_within"]], marker=MARKERS[s], color="k", mfc="white", ms=5, ls="")
        ys += [v["Delta_overall"], v["Delta_within"]]
        pts.append((v["Delta_overall"], f"{SHORT[s]} ({'holds' if v['half2_holds'] else 'fails'})"))
    lo, hi = min(ys), max(ys)
    span = max(hi - lo, 1e-3)
    ax.set_ylim(lo - 0.1 * span, hi + 0.1 * span)
    # label at the left of the overall points, nudged apart so labels never overlap
    pts.sort()
    gap = 0.075 * span
    ylab = []
    for y, _ in pts:
        ylab.append(max(y, ylab[-1] + gap) if ylab else y)
    for (y, t), yl in zip(pts, ylab):
        ax.annotate(t, (0, y), xytext=(-0.12, yl), fontsize=7, ha="right", va="center",
                    arrowprops=dict(arrowstyle="-", color="0.75", lw=0.5))
    ax.axhline(0, color="0.6", lw=0.5)
    ax.set_xlim(-1.25, 1.3)
    ax.set_xticks([0, 1], ["overall r", "within-type r"], fontsize=7)
    ax.set_ylabel("B − A in median r (M1, top-50 genes)", fontsize=8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
    ax.tick_params(labelsize=7)
    ax.set_title("c   B − A, overall vs within type\n(rule half 2: holds if the gap shrinks, CI > 0)",
                 fontsize=8, loc="left", weight="bold")


def main_fig(D, root):
    fig = plt.figure(figsize=(11, 8.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.25], height_ratios=[1, 1.05], wspace=0.45, hspace=0.55)
    axa = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    panel_a(axa, D)
    panel_c(fig.add_subplot(gs[0, 2]), D)
    panel_b(fig.add_subplot(gs[1, :]), D)
    h = [plt.Line2D([], [], color="k", marker=MARKERS[s], ls="", label=SHORT[s]) for s in D]
    h += [plt.Line2D([], [], color="0.3", marker="o", ls="", label="top-50 gene"),
          plt.Line2D([], [], color="0.65", marker="o", mfc="none", ls="", label="other detected gene")]
    fig.legend(handles=h, loc="lower center", ncol=len(h), fontsize=7, frameon=False, bbox_to_anchor=(0.5, 0.0))
    watermark(fig, root, list(D))
    save(fig, "fig3_p2")


def supp_fig(D, root):
    labs = [("dR2", "ΔR² over type\n(M2 − M0)"), ("dR2_size", "ΔR² | size\n(M2s − M0s)"),
            ("dR2_depth", "ΔR² | depth\n(M2d − M0d)")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), gridspec_kw={"width_ratios": [1, 1, 1, 1.1]})
    secs = list(D)
    w = 0.8 / max(1, len(secs))
    for ax, (metric, title) in zip(axes[:3], labs):
        for i, (tag, name, col) in enumerate(PRED):
            m = {"dR2": "M2", "dR2_size": "M2s", "dR2_depth": "M2d"}[metric]
            for j, s in enumerate(secs):
                r = summ(D[s]["summary"], f"{m}__{tag}", metric, inc="all")
                if r is None:
                    continue
                x0 = i - 0.4 + w * (j + 0.5)
                ax.errorbar(x0, r["value"], yerr=[[r["value"] - r["ci_lo"]], [r["ci_hi"] - r["value"]]],
                            marker=MARKERS[s], color=col, ms=4, lw=0.9, capsize=0)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(title, fontsize=8)
        ax.set_xticks(range(len(PRED)), [p[1] for p in PRED], fontsize=6.5, rotation=30, ha="right")
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("median over top-50 genes", fontsize=8)
    ax = axes[3]
    for i, (tag, name, col) in enumerate(PRED):
        for j, s in enumerate(secs):
            g = D[s]["per_gene"]
            c = f"sig_fdr05__{tag}"
            if c not in g:
                continue
            x0 = i - 0.4 + w * (j + 0.5)
            ax.bar(x0, g[c].astype(bool).sum(), width=w * 0.9, color=col, edgecolor="k", lw=0.3,
                   hatch={"o": "", "s": "//", "^": "..", "D": "xx"}[MARKERS[s]])
    ax.set_xticks(range(len(PRED)), [p[1] for p in PRED], fontsize=6.5, rotation=30, ha="right")
    ax.set_title("genes with ΔR² > shuffle null\n(BH FDR 0.05, detected genes; no null for the head)", fontsize=8)
    ax.tick_params(labelsize=7)
    h = [plt.Line2D([], [], color="k", marker=MARKERS[s], ls="", label=SHORT[s]) for s in secs]
    fig.legend(handles=h, loc="lower center", ncol=len(h), fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    watermark(fig, root, secs)
    save(fig, "fig3_supp_dR2")


def caption(D, root):
    lines = [f"Fig 3 caption facts (source: {root})"]
    for s, d in D.items():
        v = d["verdict"].iloc[0]
        dr = d["dropped"].query("inclusion == @INC")
        t50, det = (dr.query("genes == @g").iloc[0] for g in ("top50", "detected"))
        lines.append(
            f"{SHORT[s]}: {int(v['n_analysed']):,} nuclei, {int(v['K'])} types, {int(v['G'])} detected genes; "
            f"Unresolved excluded: {v.get('n_unresolved_embedded', 'n/a')} embedded nuclei. "
            f"Top-50 (type, gene) pairs: {int(t50['pairs_total'])} total, dropped {int(t50['dropped_small_type'])} "
            f"(type < 50 cells), {int(t50['dropped_undefined_ceiling'])} (undefined ceiling), "
            f"{int(t50['dropped_low_ceiling'])} (ceiling < 0.1); kept {int(t50['kept'])}. "
            f"All detected genes: kept {int(det['kept'])} of {int(det['pairs_total'])}. Null repeats: {v['null_repeats']}. "
            f"Rule: half 1 {'holds' if v['half1_holds'] else 'fails'} (A {v['half1_A_median_r_over_ceiling']:.3f}, "
            f"B {v['half1_B_median_r_over_ceiling']:.3f}); half 2 (Delta_overall - Delta_within {v['Delta_overall_minus_within']:+.4f} [{v['ci_lo']:+.4f}, {v['ci_hi']:+.4f}]) {'holds' if v['half2_holds'] else 'fails'}; "
            f"P2 rule {'holds' if v['p2_rule_holds'] else 'does not hold'}.")
    with open(f"{OUT}/fig3_caption{SUFFIX}.txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", f"{OUT}/fig3_caption{SUFFIX}.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/p2")
    ap.add_argument("--sections", nargs="+", default=SECTIONS)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    D = load(a.root, a.sections)
    global SUFFIX
    SUFFIX = "_DRAFT" if draft_parts(a.root, list(D)) else ""
    main_fig(D, a.root)
    supp_fig(D, a.root)
    caption(D, a.root)


if __name__ == "__main__":
    main()
