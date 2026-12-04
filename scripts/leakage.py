"""Label leakage measurement (design fixed in LOG.md, "2026-12-04 [Student] Measure label leakage before choosing the P2
label design", commit ae728ae).

Per held-out section: cells with >= 10 panel counts, all panel genes (src.eval.labels.build_adata(sec, "all")).
Thin counts x1 ~ Binomial(x, 0.5), x2 = x - x1 (seed stable_seed(0, "thin", section)). Cluster x1 -> L1 and x2 -> L2 with
the configs/labels.yaml pipeline (normalise x 1e4, log1p, no scaling, PCA 30, kNN 15 n_jobs=1, Leiden igraph 2 iter seed 0)
at resolutions 0.1 / 0.3 / 1.0. Evaluate on half h: y = log1p(x_h / total(x_h) x 1e4); R2 = between-type variance fraction.
  direction 1: evaluate on x2; indep = L1, same = L2.   direction 2: evaluate on x1; indep = L2, same = L1.
  leakage = R2_same - R2_indep, averaged over directions.
Gene sets: detected (>0 counts in full x) in >= 5% of cells; top 50 by within-type variance under the independent labels
(mean over directions, res-specific); top 20 by R2_indep (markers).

Caches per section under results/leakage/<section>/ (thinned halves, PCA, graph, labels) so a requeued job resumes.
Usage: .env/bin/python scripts/leakage.py SECTION        (one section; writes per-gene CSVs)
       .env/bin/python scripts/leakage.py --summarise    (summary.csv + leakage.png from all per-gene CSVs)
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results/leakage")
RES = [0.1, 0.3, 1.0]
SECTIONS = ["Human_heart_nondis_xenium", "Mouse_brain_coronal_xenium_57", "Human_tonsil_xenium_2",
            "Human_breast_idc_xenium_rep2"]


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def cluster(X, out, tag, cfg):
    """X: csr counts (cells x genes). Returns {res: int labels}. Same steps as src/eval/labels.py."""
    import anndata as ad
    import scanpy as sc
    f_lab = os.path.join(out, f"labels_{tag}.parquet")
    if os.path.exists(f_lab):
        lab = pd.read_parquet(f_lab)
        return {r: lab[f"res{r}"].to_numpy() for r in RES}
    a = ad.AnnData(X=X.astype(np.float32))
    sc.pp.normalize_total(a, target_sum=cfg["target_sum"])
    sc.pp.log1p(a)
    assert not cfg.get("scale", True)
    f_pca = os.path.join(out, f"pca_{tag}.npy")
    if os.path.exists(f_pca):
        a.obsm["X_pca"] = np.load(f_pca)
    else:
        sc.tl.pca(a, n_comps=cfg["n_pcs"], random_state=cfg["seed"])
        np.save(f_pca, a.obsm["X_pca"])
    log(f"{tag}: pca done")
    f_nn = os.path.join(out, f"conn_{tag}.npz")
    if os.path.exists(f_nn):
        conn = sp.load_npz(f_nn)
    else:
        from pynndescent import NNDescent
        from umap.umap_ import fuzzy_simplicial_set
        k = cfg["n_neighbors"]
        Xp = a.obsm["X_pca"].astype(np.float32)
        ind, dist = NNDescent(Xp, n_neighbors=k, metric="euclidean", random_state=cfg["seed"], n_jobs=1).neighbor_graph
        conn = sp.csr_matrix(fuzzy_simplicial_set(Xp, k, cfg["seed"], "euclidean", knn_indices=ind, knn_dists=dist)[0])
        sp.save_npz(f_nn, conn)
    a.obsp["connectivities"] = sp.csr_matrix(conn)
    a.uns["neighbors"] = {"connectivities_key": "connectivities", "params": {"n_neighbors": cfg["n_neighbors"], "method": "umap"}}
    log(f"{tag}: neighbors done")
    labs = {}
    for r in RES:
        sc.tl.leiden(a, resolution=r, key_added="l", flavor="igraph", n_iterations=2, directed=False,
                     random_state=cfg["seed"])
        labs[r] = a.obs["l"].astype(int).to_numpy()
        log(f"{tag}: res {r}: {len(np.unique(labs[r]))} clusters")
    pd.DataFrame({f"res{r}": v for r, v in labs.items()}).to_parquet(f_lab, index=False)
    return labs


def lognorm(X, target):
    tot = np.asarray(X.sum(1)).ravel().astype(np.float64)
    scale = np.divide(target, tot, out=np.zeros_like(tot), where=tot > 0)
    return np.log1p(X.multiply(scale[:, None]).toarray().astype(np.float32))


def r2_between(y, lab):
    """Between-type variance fraction per gene (in-sample type means). Also returns total variance per gene."""
    k = lab.max() + 1
    L = sp.csr_matrix((np.ones(len(lab), np.float32), (np.arange(len(lab)), lab)), shape=(len(lab), k))
    n = np.asarray(L.sum(0)).ravel().astype(np.float64)
    mu = y.mean(0, dtype=np.float64)
    means = (L.T @ y).astype(np.float64) / n[:, None]
    ss_b = (n[:, None] * (means - mu) ** 2).sum(0)
    ss_t = ((y.astype(np.float64) - mu) ** 2).sum(0)
    return np.divide(ss_b, ss_t, out=np.full_like(ss_t, np.nan), where=ss_t > 0), ss_t / len(lab)


def run_section(sec):
    from src.dataset import stable_seed
    from src.eval.labels import build_adata
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs/labels.yaml")))
    out = os.path.join(OUT, sec)
    os.makedirs(out, exist_ok=True)
    a = build_adata(sec, "all", cfg)
    X = sp.csr_matrix(a.X).astype(np.int64)
    genes = np.asarray(a.var_names)
    log(f"{sec}: {X.shape[0]} cells x {X.shape[1]} genes (panel {a.uns['panel']})")
    f_x1 = os.path.join(out, "x1.npz")
    if os.path.exists(f_x1):
        X1 = sp.load_npz(f_x1).astype(np.int64)
    else:
        if not np.array_equal(X.data, np.round(X.data)):
            raise ValueError("counts not integer")
        rng = np.random.default_rng(stable_seed(0, "thin", sec))
        X1 = X.copy()
        X1.data = rng.binomial(X.data, 0.5)
        sp.save_npz(f_x1, X1)
    X2 = (X - X1).tocsr()
    assert X2.data.min(initial=0) >= 0
    X1.eliminate_zeros(), X2.eliminate_zeros()
    L1 = cluster(X1, out, "x1", cfg)
    L2 = cluster(X2, out, "x2", cfg)
    det = np.asarray((X > 0).mean(0)).ravel()
    y2 = lognorm(X2, cfg["target_sum"])
    y1 = lognorm(X1, cfg["target_sum"])
    for r in RES:
        d1i, v2 = r2_between(y2, L1[r])
        d1s, _ = r2_between(y2, L2[r])
        d2i, v1 = r2_between(y1, L2[r])
        d2s, _ = r2_between(y1, L1[r])
        df = pd.DataFrame({
            "gene": genes, "detection": det,
            "R2_indep_d1": d1i, "R2_same_d1": d1s, "R2_indep_d2": d2i, "R2_same_d2": d2s,
            "wvar_indep_d1": v2 * (1 - d1i), "wvar_same_d1": v2 * (1 - d1s),
            "wvar_indep_d2": v1 * (1 - d2i), "wvar_same_d2": v1 * (1 - d2s)})
        df["R2_indep"] = (df.R2_indep_d1 + df.R2_indep_d2) / 2
        df["R2_same"] = (df.R2_same_d1 + df.R2_same_d2) / 2
        df["leakage"] = df.R2_same - df.R2_indep
        df["wvar_indep"] = (df.wvar_indep_d1 + df.wvar_indep_d2) / 2
        df["wvar_ratio_same_over_indep"] = ((df.wvar_same_d1 + df.wvar_same_d2) / 2) / df.wvar_indep
        df["n_clusters_L1"] = len(np.unique(L1[r]))
        df["n_clusters_L2"] = len(np.unique(L2[r]))
        df.to_csv(os.path.join(out, f"per_gene_res{r}.csv"), index=False)
        log(f"res {r}: L1 {df.n_clusters_L1[0]} / L2 {df.n_clusters_L2[0]} clusters; median leakage "
            f"{df.leakage.median():.4f}")
    open(os.path.join(out, "DONE"), "w").write("ok\n")


def gene_sets(df):
    s5 = df.detection >= 0.05
    top50 = df[s5].nlargest(50, "wvar_indep").index  # among the >= 5% detected genes (brief's P2 gene set)
    return {"all_det5": df.index[s5], "top50_wvar": top50, "top20_markers": df.nlargest(20, "R2_indep").index}


def summarise():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    fig, ax = plt.subplots(len(SECTIONS), len(RES), figsize=(4 * len(RES), 3.8 * len(SECTIONS)))
    for i, sec in enumerate(SECTIONS):
        for j, r in enumerate(RES):
            p = os.path.join(OUT, sec, f"per_gene_res{r}.csv")
            if not os.path.exists(p):
                continue
            df = pd.read_csv(p)
            gs = gene_sets(df)
            for name, idx in gs.items():
                d = df.loc[idx]
                rel = d.leakage / d.R2_indep
                row = dict(section=sec, res=r, gene_set=name, n_genes=len(d), n_clusters_L1=int(df.n_clusters_L1[0]),
                           n_clusters_L2=int(df.n_clusters_L2[0]))
                for k, v in (("R2_indep", d.R2_indep), ("R2_same", d.R2_same), ("leakage", d.leakage),
                             ("rel_leakage", rel), ("wvar_ratio", d.wvar_ratio_same_over_indep)):
                    row[f"{k}_median"] = v.median()
                    row[f"{k}_q25"] = v.quantile(0.25)
                    row[f"{k}_q75"] = v.quantile(0.75)
                rows.append(row)
            a = ax[i, j]
            a.scatter(df.R2_indep, df.R2_same, s=4, c="0.6", label="all genes")
            t = df.loc[gs["top50_wvar"]]
            a.scatter(t.R2_indep, t.R2_same, s=8, c="C3", label="top-50 within-type var")
            m = max(df.R2_indep.max(), df.R2_same.max()) * 1.05
            a.plot([0, m], [0, m], "k--", lw=0.7)
            a.set_title(f"{sec}\nres {r}: K = {df.n_clusters_L1[0]} / {df.n_clusters_L2[0]}", fontsize=8)
            a.set_xlabel("R2 type label, independent labels", fontsize=7)
            a.set_ylabel("R2 type label, same-counts labels", fontsize=7)
            a.tick_params(labelsize=6)
            if i == 0 and j == 0:
                a.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "leakage.png"), dpi=120)
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(s[["section", "res", "gene_set", "n_genes", "n_clusters_L1", "n_clusters_L2", "R2_indep_median",
             "R2_same_median", "leakage_median", "rel_leakage_median", "wvar_ratio_median"]].round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("section", nargs="?")
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args()
    summarise() if a.summarise else run_section(a.section)
