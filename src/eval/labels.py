"""Cluster held-out sections on one half of each panel's genes (brief: Evaluation -> Cell-type labels, gene split).

For a section and gene half H (A, B, or "all" = every panel gene; "all" labels are used for cell-type separation, P1;
"thin1" = every panel gene on the first binomial half of the counts, src/eval/thinning.py; P2 broad types): all cells with >= min_counts panel counts (from cell_feature_matrix.h5, Gene Expression only),
normalised to total over half-H genes x 1e4, log1p, scaled (clip), PCA, kNN graph, Leiden at a coarse and a fine
resolution. Display: UMAP on a random subsample; Wilcoxon marker genes (half H only) on a random subsample.
Each stage is cached under results/labels/<section>/<H>/ and skipped when present, so a preempted job resumes.

Outputs: labels.parquet (cell_id, coarse, fine), sizes.csv, markers_{coarse,fine}.csv, umap.png, dotplot_{coarse,fine}.png.
Naming the clusters is a separate, manual step (proposed_names.csv) reviewed by the student.

Usage: .env/bin/python -m src.eval.labels SECTION HALF [--config configs/labels.yaml]
"""
import argparse
import json
import os
import time

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.extract import as_str, load_matrix  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def build_adata(sec, half, cfg):
    raw = os.path.join(ROOT, "data/raw", sec)
    cells = pd.read_parquet(os.path.join(raw, "cells.parquet"), columns=["cell_id"])
    ids = as_str(cells["cell_id"])
    X, genes, _ = load_matrix(raw, ids)
    split = json.load(open(os.path.join(ROOT, "data/meta/gene_split.json")))
    panels = json.load(open(os.path.join(ROOT, "data/meta/panels.json")))
    pid = [p for p, d in panels.items() if sec in d["sections"]][0]
    if sorted(genes) != panels[pid]["genes"]:
        raise ValueError("section genes != panel genes")
    keep = np.asarray(X.sum(1)).ravel() >= cfg["min_counts"]
    hg = set(genes) if half in ("all", "thin1") else set(split[pid][half])
    gi = np.array([i for i, g in enumerate(genes) if g in hg])
    a = ad.AnnData(X=sp.csr_matrix(X[keep][:, gi], dtype=np.float32))
    a.obs_names = ids[keep]
    a.var_names = genes[gi]
    a.uns["panel"] = pid
    if half == "thin1":  # P2 labels: cluster the first binomial half of the counts (src/eval/thinning.py)
        from src.eval.thinning import thin
        x1, _ = thin(a.X, sec)
        a.X = sp.csr_matrix(x1, dtype=np.float32)
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("section")
    ap.add_argument("half", choices=["A", "B", "all", "thin1"])
    ap.add_argument("--config", default=os.path.join(ROOT, "configs/labels.yaml"))
    ap.add_argument("--out-root", default=os.path.join(ROOT, "results/labels"))
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    sec, half = args.section, args.half
    out = os.path.join(args.out_root, sec, half)
    os.makedirs(out, exist_ok=True)
    # cached stages are only reused if they were made with the same config (guards against stale caches)
    f_cfg = os.path.join(out, "config_used.json")
    if os.path.exists(f_cfg):
        if json.load(open(f_cfg)) != cfg:
            raise SystemExit(f"{out} was made with a different config; delete it or use --out-root")
    else:
        json.dump(cfg, open(f_cfg, "w"), indent=1)
    sc.settings.figdir = out
    rng = np.random.default_rng(cfg["seed"])

    a = build_adata(sec, half, cfg)
    log(f"{sec} {half}: {a.n_obs} cells x {a.n_vars} half-{half} genes (panel {a.uns['panel']})")
    a.layers["counts"] = a.X.copy()
    sc.pp.normalize_total(a, target_sum=cfg["target_sum"])
    sc.pp.log1p(a)
    a.raw = a  # log-normalised, unscaled: used for markers / dot plots

    f_pca = os.path.join(out, "pca.npy")
    if os.path.exists(f_pca):
        a.obsm["X_pca"] = np.load(f_pca)
    else:
        b = a.copy()
        if cfg.get("scale", True):
            sc.pp.scale(b, max_value=cfg["scale_clip"])
        sc.tl.pca(b, n_comps=cfg["n_pcs"], random_state=cfg["seed"])
        a.obsm["X_pca"] = b.obsm["X_pca"]
        np.save(f_pca, a.obsm["X_pca"])
        del b
    log("pca done")

    f_nn = os.path.join(out, "connectivities.npz")
    if os.path.exists(f_nn):
        a.obsp["connectivities"] = sp.csr_matrix(sp.load_npz(f_nn))
        a.obsp["distances"] = sp.csr_matrix(sp.load_npz(os.path.join(out, "distances.npz")))
        a.uns["neighbors"] = {"connectivities_key": "connectivities", "distances_key": "distances",
                              "params": {"n_neighbors": cfg["n_neighbors"], "method": "umap"}}
    else:
        # Same construction as scanpy's neighbors(method="umap"): approximate kNN (pynndescent, euclidean on PCs) ->
        # UMAP fuzzy simplicial set as connectivities. Done directly because scanpy 1.11.5 calls csr_array.getnnz,
        # which this scipy version no longer has.
        from pynndescent import NNDescent
        from umap.umap_ import fuzzy_simplicial_set
        k = cfg["n_neighbors"]
        X = a.obsm["X_pca"].astype(np.float32)
        ind, dist = NNDescent(X, n_neighbors=k, metric="euclidean", random_state=cfg["seed"], n_jobs=1).neighbor_graph  # n_jobs=1: deterministic
        conn = fuzzy_simplicial_set(X, k, cfg["seed"], "euclidean", knn_indices=ind, knn_dists=dist)[0]
        a.obsp["connectivities"] = sp.csr_matrix(conn)
        rows = np.repeat(np.arange(a.n_obs), k)
        a.obsp["distances"] = sp.csr_matrix((dist.ravel(), (rows, ind.ravel())), shape=(a.n_obs, a.n_obs))
        a.uns["neighbors"] = {"connectivities_key": "connectivities", "distances_key": "distances",
                              "params": {"n_neighbors": k, "method": "umap"}}
        sp.save_npz(f_nn, a.obsp["connectivities"])
        sp.save_npz(os.path.join(out, "distances.npz"), a.obsp["distances"])
    log("neighbors done")

    f_lab = os.path.join(out, "labels.parquet")
    if os.path.exists(f_lab):
        lab = pd.read_parquet(f_lab)
        a.obs["coarse"] = pd.Categorical(lab["coarse"].astype(str).values)
        a.obs["fine"] = pd.Categorical(lab["fine"].astype(str).values)
    else:
        for name, res in (("coarse", cfg["res_coarse"]), ("fine", cfg["res_fine"])):
            sc.tl.leiden(a, resolution=res, key_added=name, flavor="igraph", n_iterations=2,
                         directed=False, random_state=cfg["seed"])
        pd.DataFrame({"cell_id": a.obs_names, "coarse": a.obs["coarse"].astype(int),
                      "fine": a.obs["fine"].astype(int)}).to_parquet(f_lab, index=False)
    log(f"leiden done: coarse {a.obs['coarse'].nunique()}, fine {a.obs['fine'].nunique()}")
    sizes = pd.concat({k: a.obs[k].value_counts().sort_index(key=lambda s: s.astype(int)) for k in ("coarse", "fine")}, axis=1)
    sizes.to_csv(os.path.join(out, "sizes.csv"))
    pd.crosstab(a.obs["fine"], a.obs["coarse"]).to_csv(os.path.join(out, "fine_vs_coarse.csv"))

    f_umap = os.path.join(out, "umap.npz")
    if not os.path.exists(f_umap):
        import umap
        idx = np.sort(rng.choice(a.n_obs, min(a.n_obs, cfg["umap_max_cells"]), replace=False))
        emb = umap.UMAP(n_neighbors=cfg["n_neighbors"], random_state=cfg["seed"]).fit_transform(a.obsm["X_pca"][idx])
        np.savez(f_umap, idx=idx, emb=emb)
    u = np.load(f_umap)
    idx, emb = u["idx"], u["emb"]
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.5))
    for axx, k in zip(axs, ("coarse", "fine")):
        cats = a.obs[k].iloc[idx].astype(int).to_numpy()
        cmap = plt.get_cmap("tab20")
        axx.scatter(emb[:, 0], emb[:, 1], c=[cmap(c % 20) for c in cats], s=0.3, linewidths=0, rasterized=True)
        for c in np.unique(cats):
            m = np.median(emb[cats == c], 0)
            axx.text(m[0], m[1], str(c), fontsize=8, weight="bold", ha="center")
        axx.set_title(f"{sec} half {half}: {k} Leiden (n={len(np.unique(cats))}); UMAP on {len(idx)} cells", fontsize=9)
        axx.set_xticks([]), axx.set_yticks([])
    fig.savefig(os.path.join(out, "umap.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)
    log("umap done")

    for k in ("coarse", "fine"):
        f_m = os.path.join(out, f"markers_{k}.csv")
        sidx = np.sort(rng.choice(a.n_obs, min(a.n_obs, cfg["markers_max_cells"]), replace=False))
        s = a[sidx].copy()
        s.obs[k] = s.obs[k].astype(int).astype(str)
        s.obs[k] = pd.Categorical(s.obs[k], categories=sorted(s.obs[k].unique(), key=int))
        vc = s.obs[k].value_counts()
        s = s[np.asarray(s.obs[k].astype(str).map(vc.astype(int).to_dict()), dtype=int) >= 3].copy()
        s.obs[k] = s.obs[k].cat.remove_unused_categories()
        sc.tl.rank_genes_groups(s, k, method="wilcoxon", use_raw=True)
        if not os.path.exists(f_m):
            df = sc.get.rank_genes_groups_df(s, None)
            df = df.sort_values(["group", "scores"], ascending=[True, False]).groupby("group").head(10)
            df.to_csv(f_m, index=False)
        # scanpy writes figdir/"dotplot_" + save
        sc.pl.rank_genes_groups_dotplot(s, n_genes=3 if k == "fine" else 5, show=False, save=f"{k}.png",
                                        standard_scale="var", dendrogram=False)
    log("markers done")


if __name__ == "__main__":
    main()
