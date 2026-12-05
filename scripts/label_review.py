"""Annotation review pages (⛔ student review before any metric) for the P1 labels ("all": every panel gene, full counts)
and the P2 broad types ("thin1": every panel gene, first binomial half of the counts).

Per section: results/labels/<section>/review.pdf
  page 1: UMAPs coloured by proposed fine name and by coarse (P1) / broad (P2) lineage, for "all" and "thin1"
  page 2-3: fine-cluster dot plots (all, thin1)
  page 4-5: the proposed-names tables (all, thin1)
plus results/labels/<section>/review_umap.png (page 1 alone).
Also results/labels/review_summary.csv (one row per section x label set) and, as a label-quality diagnostic only (not a
study metric), agreement between P1 coarse and P2 broad names on the same cells:
results/labels/agreement/p1coarse_vs_p2broad_<section>.csv (crosstab) and p1coarse_vs_p2broad_summary.csv.

Usage: .env/bin/python -I scripts/label_review.py
"""
import os
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SECTIONS = ["Human_heart_nondis_xenium", "Mouse_brain_coronal_xenium_57", "Human_tonsil_xenium_2",
            "Human_breast_idc_xenium_rep2"]
SETS = {"all": "P1 labels (all genes, full counts)", "thin1": "P2 broad types (all genes, thinned half x1)"}


def load(sec, h):
    d = os.path.join(ROOT, "results/labels", sec, h)
    lab = pd.read_parquet(os.path.join(d, "labels.parquet"))
    names = pd.read_csv(os.path.join(d, "proposed_names.csv")).set_index("fine_cluster")
    lab["fine_name"] = lab["fine"].map(lambda c: f"{c}: {names.loc[c, 'fine_proposed']}")
    lab["lineage"] = lab["fine"].map(names["coarse_proposed"])
    lab["confidence"] = lab["fine"].map(names["confidence"])
    u = np.load(os.path.join(d, "umap.npz"))
    return lab, names, u["idx"], u["emb"], d


def scatter(ax, emb, cats, title, legend):
    cs = sorted(pd.unique(cats), key=lambda s: (s.split(":")[0].isdigit() and int(s.split(":")[0])) if ":" in s else s)
    # distinct neighbouring colours: tab10 for <= 10 categories, else tab20 reordered so paired shades are far apart
    pal = list(plt.get_cmap("tab10").colors) if len(cs) <= 10 else \
        [plt.get_cmap("tab20").colors[i] for i in list(range(0, 20, 2)) + list(range(1, 20, 2))]
    col = {c: pal[i % len(pal)] for i, c in enumerate(cs)}
    ax.scatter(emb[:, 0], emb[:, 1], c=[col[c] for c in cats], s=1.2 if len(emb) <= 60000 else 0.4, linewidths=0,
               rasterized=True)
    for c in cs:
        m = np.median(emb[cats == c], 0)
        ax.text(m[0], m[1], c.split(":")[0] if ":" in c else c, fontsize=6.5, weight="bold", ha="center")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]), ax.set_yticks([])
    if legend:
        h = [plt.Line2D([], [], marker="o", ls="", color=col[c], markersize=4) for c in cs]
        ax.legend(h, [textwrap.shorten(c, 48) for c in cs], fontsize=5.5, loc="center left", bbox_to_anchor=(1.0, 0.5),
                  frameon=False)


def table_page(pdf, names, title):
    df = names.reset_index()[["fine_cluster", "n_cells", "coarse_proposed", "fine_proposed", "confidence",
                              "supporting_markers_half", "note"]].fillna("")
    df = df.rename(columns={"coarse_proposed": "lineage", "supporting_markers_half": "top markers"})
    cells = [[textwrap.fill(str(v), w) for v, w in zip(r, (4, 8, 16, 34, 6, 40, 52))] for r in df.itertuples(index=False)]
    fig, ax = plt.subplots(figsize=(17, 1.2 + 0.42 * len(df)))
    ax.axis("off")
    t = ax.table(cellText=cells, colLabels=list(df.columns), loc="upper center", cellLoc="left",
                 colWidths=[0.035, 0.05, 0.1, 0.2, 0.05, 0.23, 0.31])
    t.auto_set_font_size(False)
    t.set_fontsize(6.5)
    for (r, c), cell in t.get_celld().items():
        cell.set_height(0.9 / (len(df) + 1))
        if r > 0 and df.iloc[r - 1]["confidence"] == "low":
            cell.set_facecolor("#fde0dd")
    ax.set_title(title + "  (pink = low confidence)", fontsize=10)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def main():
    summ, agr = [], []
    for sec in SECTIONS:
        L = {h: load(sec, h) for h in SETS}
        fig, axs = plt.subplots(2, 2, figsize=(20, 15))
        for i, h in enumerate(SETS):
            lab, names, idx, emb, _ = L[h]
            scatter(axs[i, 0], emb, lab["fine_name"].to_numpy()[idx], f"{SETS[h]}: fine clusters (n={len(names)})", True)
            scatter(axs[i, 1], emb, lab["lineage"].to_numpy()[idx],
                    f"{SETS[h]}: {'coarse' if h == 'all' else 'broad'} lineage (n={lab['lineage'].nunique()})", True)
        fig.suptitle(f"{sec}: proposed names (AI draft, for student review). UMAP on a subsample; each set has its own UMAP",
                     fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(ROOT, "results/labels", sec, "review_umap.png"), dpi=110, bbox_inches="tight")
        with PdfPages(os.path.join(ROOT, "results/labels", sec, "review.pdf")) as pdf:
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
            for h in SETS:
                f = os.path.join(L[h][4], "dotplot_fine.png")
                im = mpimg.imread(f)
                fig, ax = plt.subplots(figsize=(min(22, im.shape[1] / 80), min(16, im.shape[0] / 80)))
                ax.imshow(im)
                ax.axis("off")
                ax.set_title(f"{sec} — {SETS[h]}: fine-cluster markers (dot plot)", fontsize=10)
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
            for h in SETS:
                table_page(pdf, L[h][1], f"{sec} — {SETS[h]}: proposed names")
        for h in SETS:
            lab, names = L[h][0], L[h][1]
            summ.append(dict(section=sec, label_set=h, purpose=SETS[h], n_cells=len(lab), n_fine=len(names),
                             n_lineages=lab["lineage"].nunique(),
                             frac_cells_unresolved=round(float((lab["lineage"] == "Unresolved").mean()), 4),
                             frac_cells_low_conf=round(float((lab["confidence"] == "low").mean()), 4)))
        a, b = L["all"][0].set_index("cell_id"), L["thin1"][0].set_index("cell_id")
        common = a.index.intersection(b.index)
        x, y = a.loc[common, "lineage"], b.loc[common, "lineage"]
        os.makedirs(os.path.join(ROOT, "results/labels/agreement"), exist_ok=True)
        pd.crosstab(x.rename("P1_coarse_all"), y.rename("P2_broad_thin1")).to_csv(
            os.path.join(ROOT, "results/labels/agreement", f"p1coarse_vs_p2broad_{sec}.csv"))
        agr.append(dict(section=sec, n_cells=len(common), frac_same_name=round(float((x.values == y.values).mean()), 4),
                        ari=round(float(adjusted_rand_score(x.values, y.values)), 4)))
    pd.DataFrame(summ).to_csv(os.path.join(ROOT, "results/labels/review_summary.csv"), index=False)
    pd.DataFrame(agr).to_csv(os.path.join(ROOT, "results/labels/agreement/p1coarse_vs_p2broad_summary.csv"), index=False)
    print(pd.DataFrame(summ).to_string(index=False))
    print(pd.DataFrame(agr).to_string(index=False))


if __name__ == "__main__":
    main()
