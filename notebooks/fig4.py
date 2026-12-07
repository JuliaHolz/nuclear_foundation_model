"""Figure 4 (P3 and shortcuts): what each objective keeps of classical nuclear morphology, and section identity.

Design: LOG.md "2026-12-07 [Student] P3 and section-identity design". Inputs:
  results/p3/<section>/{metrics,pairs,verdict}.csv   (scripts/p3_run.py)
  results/shortcuts/section_id/section_id.csv        (scripts/section_id.py; optional until it exists)

  a  ridge R² from each embedding to the three primary features (native area, integrated DAPI intensity,
     GLCM contrast at 1 px), across all nuclei; one marker per section, mean over sections as a tick.
  b  the same within cell type (P1 all-gene coarse lineages; training-fold type means subtracted).
  c  B − A paired differences (expression − MAE, pooled) with block-bootstrap CIs, overall and within type.
     The P3 rule needs A > B, i.e. B − A < 0 with CI excluding 0, for integrated intensity and GLCM contrast d1.
  d  section-ID probe balanced accuracy per panel group (training validation nuclei), chance = 1/n_sections.
  Supplementary (fig4_supp_heatmap + fig4_supp_table.csv): R² for every handcrafted feature x embedding.

Every figure is written with and without NuSPIRe (its slot reads "not yet embedded" until it exists).
Usage: .env/bin/python notebooks/fig4.py [--sections SEC ...]
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = "results/figures"
SECTIONS = ["Human_heart_nondis_xenium", "Mouse_brain_coronal_xenium_57", "Human_tonsil_xenium_2",
            "Human_breast_idc_xenium_rep2"]
SHORT = {"Human_heart_nondis_xenium": "Heart", "Mouse_brain_coronal_xenium_57": "Mouse brain",
         "Human_tonsil_xenium_2": "Tonsil", "Human_breast_idc_xenium_rep2": "Breast"}
MARKERS = {"Human_heart_nondis_xenium": "o", "Mouse_brain_coronal_xenium_57": "s",
           "Human_tonsil_xenium_2": "^", "Human_breast_idc_xenium_rep2": "D"}
EMB = [("full_mae:pooled", "A: MAE", "#1f77b4"),
       ("full_mae:cls", "A: MAE (CLS)", "#aec7e8"),
       ("full_expr:pooled", "B: expression", "#d62728"),
       ("random_init0:pooled", "Random init", "#7f7f7f"),
       ("nuspire:pooled", "NuSPIRe", "#9467bd")]
NUSPIRE = "nuspire:pooled"
A, B = "full_mae:pooled", "full_expr:pooled"
PRIMARY = [("area_native_um2", "Area\n(native)"), ("intensity_integrated", "Integrated\nintensity"),
           ("glcm_contrast_d1", "GLCM contrast\n(1 px)")]
TGTS = [t for t, _ in PRIMARY]
VARIANTS = [("overall", "all nuclei"), ("within_coarse", "within cell type")]
SUFFIX = ""


def load(sections):
    M, P, V = [], [], []
    for s in sections:
        d = f"results/p3/{s}"
        if not os.path.exists(f"{d}/verdict.csv"):
            print("missing", d)
            continue
        M.append(pd.read_csv(f"{d}/metrics.csv"))
        P.append(pd.read_csv(f"{d}/pairs.csv").assign(section=s))
        V.append(pd.read_csv(f"{d}/verdict.csv"))
    if not M:
        raise SystemExit("no P3 outputs")
    f = "results/shortcuts/section_id/section_id.csv"
    sid = pd.read_csv(f) if os.path.exists(f) else None
    return pd.concat(M, ignore_index=True), pd.concat(P, ignore_index=True), pd.concat(V, ignore_index=True), sid


def embeddings(with_nuspire):
    return [e for e in EMB if with_nuspire or e[0] != NUSPIRE]


def draft_parts(secs):
    if len(secs) == 4:
        return []
    return ["HEART ONLY" if secs == ["Human_heart_nondis_xenium"] else "PARTIAL"]


def watermark(fig, secs):
    parts = draft_parts(secs)
    if parts:
        fig.text(0.5, 0.5, "DRAFT – " + " – ".join(parts), ha="center", va="center", rotation=20, fontsize=30,
                 color="red", alpha=0.16, weight="bold", zorder=100)


def save(fig, name, with_nuspire):
    tag = ("" if with_nuspire else "_noNuSPIRe") + SUFFIX
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}{tag}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", f"{OUT}/{name}{tag}.pdf/png")


def r2_panel(ax, m, variant, embs, secs, title):
    w = 0.8 / len(embs)
    vals = m.query("variant == @variant and target in @TGTS")["ci_lo"]
    lo = max(0.0, np.floor((vals.min() - 0.03) * 20) / 20) if len(vals) else 0.0
    mid = (lo + 1.0) / 2
    for ti, (tgt, tname) in enumerate(PRIMARY):
        for ei, (spec, name, col) in enumerate(embs):
            x0 = ti - 0.4 + w * (ei + 0.5)
            sub = m.query("variant == @variant and embedding == @spec and target == @tgt")
            if sub.empty:
                if spec == NUSPIRE:
                    ax.text(x0, mid, "not yet\nembedded", ha="center", va="center", fontsize=5.5, color=col,
                            style="italic", rotation=90)
                continue
            for _, r in sub.iterrows():
                ax.errorbar(x0, r["r2"], yerr=[[r["r2"] - r["ci_lo"]], [r["ci_hi"] - r["r2"]]],
                            marker=MARKERS[r["section"]], color=col, ms=4, lw=0.8, capsize=0, ls="")
            ax.hlines(sub["r2"].mean(), x0 - w * 0.4, x0 + w * 0.4, colors=col, lw=1.6)
    ax.set_xticks(range(len(PRIMARY)), [t for _, t in PRIMARY], fontsize=7)
    ax.set_xlim(-0.5, len(PRIMARY) - 0.5)
    ax.set_ylim(lo, 1.01)
    ax.set_ylabel("ridge R² (5-fold spatial-block CV)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=8, loc="left", weight="bold")


def diff_panel(ax, p, secs):
    sub = p.query("a == @A and b == @B")
    xt = []
    for vi, (variant, vname) in enumerate(VARIANTS):
        for ti, (tgt, tname) in enumerate(PRIMARY):
            x = vi * (len(PRIMARY) + 0.8) + ti
            xt.append((x, tname.replace("\n", " ") + ("" if vi == 0 else " ")))
            for si, s in enumerate(secs):
                r = sub.query("section == @s and variant == @variant and target == @tgt")
                if r.empty:
                    continue
                r = r.iloc[0]
                col = ("#1f77b4" if r["diff"] < 0 else "#d62728") if r["excludes_zero"] else "k"
                xx = x + (si - (len(secs) - 1) / 2) * 0.12
                ax.errorbar(xx, r["diff"], yerr=[[r["diff"] - r["ci_lo"]], [r["ci_hi"] - r["diff"]]],
                            marker=MARKERS[s], color=col, ms=4, lw=0.8, capsize=0)
        xm = vi * (len(PRIMARY) + 0.8) + (len(PRIMARY) - 1) / 2
        ax.text(xm, 1.0, vname, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7.5)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks([x for x, _ in xt], [t for _, t in xt], fontsize=6.5, rotation=30, ha="right")
    ax.set_ylabel("B − A in R²\n(< 0: MAE keeps more)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title("c   expression − MAE", fontsize=8, loc="left", weight="bold", pad=14)


def sid_panel(ax, sid, embs):
    ax.set_title("d   section identity (training validation nuclei)", fontsize=8, loc="left", weight="bold")
    if sid is None:
        ax.text(0.5, 0.5, "section-ID probe pending\n(results/shortcuts/section_id/section_id.csv)",
                transform=ax.transAxes, ha="center", va="center", fontsize=8, color="0.45", style="italic")
        ax.set_xticks([])
        ax.set_yticks([])
        return
    d = sid.query("metric == 'balanced_accuracy'")
    panels = sorted(d["panel"].unique(), key=lambda x: (len(x), x))
    w = 0.8 / len(embs)
    for pi, pan in enumerate(panels):
        dp = d.query("panel == @pan")
        ch = dp["chance"].iloc[0]
        ax.hlines(ch, pi - 0.42, pi + 0.42, colors="k", linestyles=":", lw=0.8)
        for ei, (spec, name, col) in enumerate(embs):
            r = dp.query("embedding == @spec")
            if r.empty:
                continue
            r = r.iloc[0]
            x0 = pi - 0.4 + w * (ei + 0.5)
            ax.errorbar(x0, r["value"], yerr=[[r["value"] - r["ci_lo"]], [r["ci_hi"] - r["value"]]],
                        marker="o", color=col, ms=3.5, lw=0.8, capsize=0)
    labels = [f"{p}\n({int(d.query('panel == @p')['n_sections'].iloc[0])} sec.)" for p in panels]
    ax.set_xticks(range(len(panels)), labels, fontsize=6)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("probe balanced accuracy", fontsize=8)
    ax.set_xlabel("gene panel (sections sharing it)", fontsize=7)
    ax.tick_params(labelsize=7)


def main_fig(m, p, sid, with_nuspire):
    secs = [s for s in SECTIONS if s in set(m["section"])]
    embs = embeddings(with_nuspire)
    fig = plt.figure(figsize=(14, 7.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1], height_ratios=[1, 1], hspace=0.6, wspace=0.25)
    r2_panel(fig.add_subplot(gs[0, 0]), m, "overall", embs, secs, "a   R² from embedding, all nuclei")
    r2_panel(fig.add_subplot(gs[0, 1]), m, "within_coarse", embs, secs, "b   R² from embedding, within cell type")
    diff_panel(fig.add_subplot(gs[1, 0]), p, secs)
    sid_panel(fig.add_subplot(gs[1, 1]), sid, embs)
    h = [plt.Line2D([], [], color=c, marker="o", ls="", label=n) for _, n, c in embs]
    h += [plt.Line2D([], [], color="k", marker=MARKERS[s], ls="", label=SHORT[s]) for s in secs]
    h += [plt.Line2D([], [], color="k", ls=":", label="chance (1/n sections)")]
    fig.legend(handles=h, loc="lower center", ncol=len(h), fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.02))
    watermark(fig, secs)
    save(fig, "fig4_p3", with_nuspire)


def supp(m, with_nuspire):
    secs = [s for s in SECTIONS if s in set(m["section"])]
    embs = [e for e in embeddings(with_nuspire) if e[0] in set(m["embedding"])]
    tg = sorted(m["target"].unique(), key=lambda t: (not t.startswith(("area", "perim", "ecc", "solid")),
                                                      not t.startswith("intensity"), t))
    fig, axes = plt.subplots(1, len(secs) * 2, figsize=(3.2 * len(secs) * 2 / 1.4, 7.5), squeeze=False)
    axes = axes[0]
    im = None
    for si, s in enumerate(secs):
        for vi, (variant, vname) in enumerate(VARIANTS):
            ax = axes[si * 2 + vi]
            M = np.full((len(tg), len(embs)), np.nan)
            for ei, (spec, _, _) in enumerate(embs):
                sub = m.query("section == @s and variant == @variant and embedding == @spec").set_index("target")
                M[:, ei] = sub["r2"].reindex(tg).to_numpy()
            im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis", aspect="auto")
            for i in range(len(tg)):
                for j in range(len(embs)):
                    if np.isfinite(M[i, j]):
                        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=4.5,
                                color="w" if M[i, j] < 0.6 else "k")
            ax.set_xticks(range(len(embs)), [n for _, n, _ in embs], rotation=60, ha="right", fontsize=6)
            ax.set_yticks(range(len(tg)), tg if si * 2 + vi == 0 else [], fontsize=6)
            ax.set_title(f"{SHORT[s]}\n{vname}", fontsize=7)
    fig.colorbar(im, ax=list(axes), shrink=0.5, label="ridge R²")
    watermark(fig, secs)
    save(fig, "fig4_supp_heatmap", with_nuspire)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", nargs="+", default=SECTIONS)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    m, p, v, sid = load(a.sections)
    global SUFFIX
    SUFFIX = "_DRAFT" if draft_parts([s for s in SECTIONS if s in set(m["section"])]) else ""
    m.to_csv(f"{OUT}/fig4_supp_table{SUFFIX}.csv", index=False)
    v.to_csv(f"{OUT}/fig4_p3_verdict{SUFFIX}.csv", index=False)
    for with_n in (True, False):
        main_fig(m, p, sid, with_n)
        supp(m, with_n)


if __name__ == "__main__":
    main()
