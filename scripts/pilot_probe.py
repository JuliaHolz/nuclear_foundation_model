"""Pilot check 4 (sanity only, never reported): quick kNN cell-type accuracy on 5,000 nuclei of the held-out
Mouse_brain_coronal_xenium_57, for each pilot encoder vs the random-init encoder.

Labels: rough Leiden clusters of these 5,000 cells' expression (all panel genes; normalise to 1e4, log1p, PCA 30, kNN 15,
Leiden resolution 0.5). These are NOT the evaluation labels (those use the gene split; see src/eval/labels.py).
kNN: k = 15, cosine, on mean-pooled embeddings; 5-fold CV over 500 um spatial blocks; balanced accuracy.

Usage: .env/bin/python -I scripts/pilot_probe.py OUT_DIR ENCODER_PT [ENCODER_PT ...]
"""
import json
import os
import sys

import h5py
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.embed import embed_rows, load_encoder  # noqa: E402
from src.filters import keep_mask  # noqa: E402

SECTION, N, SEED = "Mouse_brain_coronal_xenium_57", 5000, 0


def leiden_labels(counts):
    import anndata as ad
    import scanpy as sc
    a = ad.AnnData(counts.astype(np.float32))
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.pca(a, n_comps=30, random_state=SEED)
    # kNN graph built directly (sc.pp.neighbors fails with this scipy; same construction as src/eval/labels.py)
    import scipy.sparse as sp
    from pynndescent import NNDescent
    from umap.umap_ import fuzzy_simplicial_set
    X = a.obsm["X_pca"].astype(np.float32)
    ind, dist = NNDescent(X, n_neighbors=15, metric="euclidean", random_state=SEED, n_jobs=1).neighbor_graph
    a.obsp["connectivities"] = sp.csr_matrix(fuzzy_simplicial_set(X, 15, SEED, "euclidean", knn_indices=ind, knn_dists=dist)[0])
    a.uns["neighbors"] = {"connectivities_key": "connectivities", "params": {"n_neighbors": 15, "method": "umap"}}
    sc.tl.leiden(a, resolution=0.5, random_state=SEED, flavor="igraph", n_iterations=2, directed=False)
    return a.obs["leiden"].astype(int).to_numpy()


def knn_bal_acc(X, y, groups, k=15, folds=5):
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold
    from sklearn.neighbors import KNeighborsClassifier
    pred = np.empty_like(y)
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
        clf = KNeighborsClassifier(n_neighbors=k, metric="cosine").fit(X[tr], y[tr])
        pred[te] = clf.predict(X[te])
    return float(balanced_accuracy_score(y, pred))


def main(out, encoders):
    os.makedirs(out, exist_ok=True)
    h5 = os.path.join(ROOT, "data/h5", f"{SECTION}.h5")
    with h5py.File(h5, "r") as f:
        keep = np.flatnonzero(keep_mask(f["meta"], yaml.safe_load(open(os.path.join(ROOT, "configs/data.yaml")))))
        rows = np.sort(np.random.default_rng(SEED).choice(keep, N, replace=False))
        counts = f["expr/counts_cell"][:][rows]
        xy = f["meta/centroid_um"][:][rows]
    y = leiden_labels(counts)
    b = np.floor(xy / 500.0).astype(int)
    groups = b[:, 0] * 100000 + b[:, 1]
    res = {"n": N, "n_clusters": int(y.max() + 1), "n_blocks": int(len(np.unique(groups)))}
    srcs = [("random_init", None, 0)] + [(os.path.basename(os.path.dirname(e)) + "/" + os.path.basename(e)[:-3], e, None) for e in encoders]
    for name, path, ri in srcs:
        enc, src = load_encoder(path, ri)
        pooled, cls = embed_rows(enc, h5, rows)
        res[name] = {"knn_bal_acc_pooled": knn_bal_acc(pooled, y, groups), "knn_bal_acc_cls": knn_bal_acc(cls, y, groups),
                     "source": src}
        print(name, res[name], flush=True)
    res["chance_bal_acc"] = 1.0 / res["n_clusters"]
    json.dump(res, open(os.path.join(out, "pilot_probe.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
