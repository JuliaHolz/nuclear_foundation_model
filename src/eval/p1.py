"""P1 cell-type separation metrics for any embedding and any label column (brief: Evaluation -> 1. Cell-type separation).

All predictive metrics are out-of-fold under the spatial-block folds (results/folds/<section>.parquet):
  - kNN: k = 15, cosine; neighbours of a test-fold nucleus come only from the training folds; majority vote, ties broken by
    the larger summed cosine similarity of the tied classes. Reported: accuracy and balanced accuracy.
  - Logistic probe: features standardised on the training folds; multinomial L2 logistic regression (sklearn, lbfgs).
    C chosen per outer fold by inner leave-one-fold-out CV over the 4 training folds (spatial), grid C_GRID, on a seeded
    subsample of <= inner_max training nuclei (balanced accuracy); the final model is fit on all training nuclei.
    Reported: balanced accuracy and macro-F1.
  - Silhouette (cosine) of the labels, on a seeded subsample of <= 20,000 nuclei.
  - Leiden ARI/NMI (scib-style "optimal resolution"): exact cosine kNN graph (k = 15) -> UMAP fuzzy simplicial set
    -> Leiden (igraph, 2 iterations, seed 0) at resolutions 0.1, 0.2, ..., 2.0 on a seeded subsample of <= leiden_max
    nuclei; report the max NMI over resolutions and the ARI at that resolution. Clustering does not depend on the labels,
    so it is run once per embedding and scored against every label column.
Uncertainty: paired bootstrap over spatial blocks (n_boot draws, seeded): blocks are resampled with replacement and every
embedding's out-of-fold predictions are re-scored on the same draw (no refitting), giving per-embedding CIs and CIs of
paired differences. Chance: 1/K for balanced accuracy, the majority-class rate for accuracy, 1/K for macro-F1 (reference
only).

Library use (tests and the study driver):
    data = load_inputs(section, embeddings, labels_df, label_cols)
    res  = run_p1(data, ...)
Embedding specs: "<encoder>:pooled" / "<encoder>:cls" -> results/embed/<section>/<encoder>.npz; "features:<name>" ->
results/features/<section>/<name>.parquet (a `row` column = h5 row plus numeric feature columns; `cell_id` ignored).
"""
import os
import time

import numpy as np
import pandas as pd
import torch

from src.dataset import stable_seed

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
K_NN = 15
C_GRID = [1e-3, 1e-2, 1e-1, 1e0, 1e1]
LEIDEN_RES = [round(0.1 * i, 1) for i in range(1, 21)]


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ------------------------------------------------------------------ inputs
def load_embedding(section, spec):
    if spec.startswith("features:"):
        df = pd.read_parquet(os.path.join(ROOT, "results/features", section, spec.split(":", 1)[1] + ".parquet"))
        rows = df["row"].to_numpy()
        X = df.drop(columns=[c for c in ("row", "cell_id") if c in df]).select_dtypes("number").to_numpy(np.float32)
        return rows, X
    enc, kind = spec.split(":")
    d = np.load(os.path.join(ROOT, "results/embed", section, f"{enc}.npz"))
    return d["row"], d[kind].astype(np.float32)


def load_inputs(section, embeddings, labels, label_cols):
    """labels: DataFrame with a `row` (h5 row) or `cell_id` column plus label columns. Keeps nuclei that are in every
    embedding and have a non-null label in every label column; returns aligned arrays."""
    folds = pd.read_parquet(os.path.join(ROOT, "results/folds", f"{section}.parquet"))
    key = "row" if "row" in labels else "cell_id"
    lab = labels[[key] + list(label_cols)].dropna()
    df = folds.merge(lab, on=key, how="inner")
    embs = {}
    for spec in embeddings:
        rows, X = load_embedding(section, spec)
        embs[spec] = pd.Series(np.arange(len(rows)), index=rows)
        df = df[df["row"].isin(rows)]
        embs[spec] = (embs[spec], X)
    df = df.sort_values("row").reset_index(drop=True)
    out = {"section": section, "row": df["row"].to_numpy(), "fold": df["fold"].to_numpy(),
           "block": df["block"].to_numpy(), "labels": {}, "X": {}}
    for c in label_cols:
        codes, names = pd.factorize(df[c].astype(str), sort=True)
        out["labels"][c] = (codes, np.asarray(names))
    for spec, (idx, X) in embs.items():
        out["X"][spec] = X[idx.loc[out["row"]].to_numpy()]
    return out


# ------------------------------------------------------------------ kNN (exact, cosine, torch)
def _unit(X, device):
    t = torch.from_numpy(np.ascontiguousarray(X)).to(device, torch.float32)
    return torch.nn.functional.normalize(t, dim=1)


@torch.no_grad()
def topk_cosine(Q, R, k, device, chunk=None, exclude_self=False):
    """For each row of Q, the k most cosine-similar rows of R: (indices [n,k], sims [n,k]). Exact; ties by index.
    chunk defaults to a ~2 GB similarity block (8192 query rows x 620k refs needed 19 GB and OOMed on tonsil)."""
    q, r = _unit(Q, device), _unit(R, device)
    if chunk is None:
        chunk = int(max(256, min(8192, (1 << 29) // max(1, len(r)))))
    I, S = [], []
    for i in range(0, len(q), chunk):
        s = q[i:i + chunk] @ r.T
        if exclude_self:
            s[torch.arange(s.shape[0]), torch.arange(i, i + s.shape[0])] = -2.0
        v, j = torch.topk(s, k, dim=1)
        I.append(j.cpu()), S.append(v.cpu())
    return torch.cat(I).numpy(), torch.cat(S).numpy()


def knn_oof(X, y, fold, K, device, k=K_NN):
    pred = np.empty(len(y), np.int64)
    for f in np.unique(fold):
        te, tr = np.flatnonzero(fold == f), np.flatnonzero(fold != f)
        idx, sim = topk_cosine(X[te], X[tr], k, device)
        ny = y[tr][idx]  # [n, k]
        votes = np.zeros((len(te), K))
        simsum = np.zeros((len(te), K))
        np.add.at(votes, (np.arange(len(te))[:, None], ny), 1.0)
        np.add.at(simsum, (np.arange(len(te))[:, None], ny), sim)
        # majority vote; ties -> larger summed similarity (sim sums < k, so scaled by 1/(2k) cannot change a vote order)
        pred[te] = np.argmax(votes + simsum / (2.0 * k + 1.0), axis=1)
    return pred


# ------------------------------------------------------------------ logistic probe
def _fit_logreg(X, y, C, seed):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=C, max_iter=2000, random_state=seed)
    return m.fit(X, y)


def _bal_acc(y, p):
    from sklearn.metrics import balanced_accuracy_score
    return balanced_accuracy_score(y, p)


def logreg_oof(X, y, fold, seed, inner_max=30000, c_grid=C_GRID):
    from sklearn.preprocessing import StandardScaler
    pred = np.empty(len(y), np.int64)
    chosen = {}
    for f in np.unique(fold):
        te, tr = np.flatnonzero(fold == f), np.flatnonzero(fold != f)
        sc = StandardScaler().fit(X[tr])
        Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        # inner leave-one-fold-out over the training folds, on a seeded subsample
        rng = np.random.default_rng(stable_seed(seed, "inner", f))
        sub = np.sort(rng.choice(len(tr), min(inner_max, len(tr)), replace=False))
        fs = fold[tr][sub]
        scores = []
        for C in c_grid:
            s = []
            for g in np.unique(fs):
                a, b = sub[fs != g], sub[fs == g]
                if len(np.unique(y[tr][a])) < 2:
                    continue
                m = _fit_logreg(Xtr[a], y[tr][a], C, seed)
                s.append(_bal_acc(y[tr][b], m.predict(Xtr[b])))
            scores.append(np.mean(s))
        C = c_grid[int(np.argmax(scores))]  # ties -> smallest C (strongest regularisation)
        chosen[int(f)] = C
        pred[te] = _fit_logreg(Xtr, y[tr], C, seed).predict(Xte)
    return pred, chosen


# ------------------------------------------------------------------ clustering agreement
def leiden_partitions(X, device, seed, max_cells=200000, resolutions=LEIDEN_RES):
    """Exact cosine kNN graph on a seeded subsample -> fuzzy simplicial set -> Leiden at each resolution."""
    import scanpy as sc
    import anndata as ad
    import scipy.sparse as sp
    from umap.umap_ import fuzzy_simplicial_set
    rng = np.random.default_rng(stable_seed(seed, "leiden_sub"))
    sub = np.sort(rng.choice(len(X), min(max_cells, len(X)), replace=False))
    Xs = X[sub]
    idx, sim = topk_cosine(Xs, Xs, K_NN + 1, device)  # includes self at distance 0
    dist = np.clip(1.0 - sim, 0.0, None)
    conn = fuzzy_simplicial_set(Xs, K_NN + 1, seed, "cosine", knn_indices=idx, knn_dists=dist)[0]
    a = ad.AnnData(X=sp.csr_matrix((len(sub), 1), dtype=np.float32))
    a.obsp["connectivities"] = sp.csr_matrix(conn)
    a.uns["neighbors"] = {"connectivities_key": "connectivities", "params": {"method": "umap"}}
    parts = {}
    for r in resolutions:
        sc.tl.leiden(a, resolution=r, key_added="l", flavor="igraph", n_iterations=2, directed=False, random_state=seed)
        parts[r] = a.obs["l"].astype(int).to_numpy()
    return sub, parts


def cluster_scores(parts, y_sub):
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    nmi = {r: normalized_mutual_info_score(y_sub, p) for r, p in parts.items()}
    rbest = max(nmi, key=lambda r: (nmi[r], -r))
    return {"nmi": nmi[rbest], "ari": adjusted_rand_score(y_sub, parts[rbest]), "leiden_res": rbest,
            "n_clusters": int(len(np.unique(parts[rbest])))}


# ------------------------------------------------------------------ block bootstrap
def block_counts(y, p, block_codes, nb, K):
    """Per block and class: true count T, predicted count P, true positives TP -> arrays [nb, K]."""
    T = np.zeros((nb, K)); P = np.zeros((nb, K)); TP = np.zeros((nb, K))
    np.add.at(T, (block_codes, y), 1); np.add.at(P, (block_codes, p), 1)
    np.add.at(TP, (block_codes[y == p], y[y == p]), 1)
    return T, P, TP


def scores_from_counts(T, P, TP):
    """T, P, TP: [..., K] totals. accuracy, balanced accuracy (classes with T > 0, as sklearn), macro-F1 (classes with
    T + P > 0, as sklearn)."""
    acc = TP.sum(-1) / T.sum(-1)
    present = T > 0
    rec = np.where(present, TP / np.maximum(T, 1), 0.0)
    bal = rec.sum(-1) / present.sum(-1)
    lab = (T + P) > 0
    f1 = np.where(lab, 2 * TP / np.maximum(T + P, 1), 0.0)
    mf1 = f1.sum(-1) / lab.sum(-1)
    return {"accuracy": acc, "balanced_accuracy": bal, "macro_f1": mf1}


def bootstrap_weights(nb, n_boot, seed):
    rng = np.random.default_rng(stable_seed(seed, "block_bootstrap"))
    return rng.multinomial(nb, np.full(nb, 1.0 / nb), size=n_boot).astype(np.float64)  # [n_boot, nb]


# ------------------------------------------------------------------ driver
def run_p1(data, seed=0, n_boot=1000, inner_max=30000, leiden_max=200000, silhouette_max=20000, do_cluster=True,
           do_logreg=True, device=None, fold_override=None):
    """Returns (tidy DataFrame of metrics, dict of bootstrap draws). fold_override replaces the spatial folds (used only
    by the spatial-confound test)."""
    from sklearn.metrics import silhouette_score
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    fold = data["fold"] if fold_override is None else fold_override
    bcodes, binv = np.unique(data["block"], return_inverse=True)
    nb = len(bcodes)
    W = bootstrap_weights(nb, n_boot, seed)
    rows, draws = [], {}
    for spec, X in data["X"].items():
        t0 = time.time()
        parts = leiden_partitions(X, device, seed, leiden_max) if do_cluster else None
        t_cl = time.time() - t0
        for col, (y, names) in data["labels"].items():
            K = len(names)
            base = dict(section=data["section"], label=col, embedding=spec, n=len(y), K=K)
            chance = {"accuracy": np.bincount(y).max() / len(y), "balanced_accuracy": 1.0 / K, "macro_f1": 1.0 / K}
            t1 = time.time()
            preds = {"knn": knn_oof(X, y, fold, K, device)}
            t_knn = time.time() - t1
            t1 = time.time()
            if do_logreg:
                preds["probe"], chosen = logreg_oof(X, y, fold, seed, inner_max)
            t_lr = time.time() - t1
            for method, p in preds.items():
                T, P, TP = block_counts(y, p, binv, nb, K)
                point = scores_from_counts(T.sum(0), P.sum(0), TP.sum(0))
                boot = scores_from_counts(W @ T, W @ P, W @ TP)
                for metric in ("accuracy", "balanced_accuracy", "macro_f1"):
                    draws[(col, spec, method, metric)] = boot[metric]
                    lo, hi = np.percentile(boot[metric], [2.5, 97.5])
                    extra = {"C_by_fold": str(chosen)} if method == "probe" else {}
                    rows.append({**base, "method": method, "metric": metric, "value": float(point[metric]),
                                 "ci_lo": float(lo), "ci_hi": float(hi), "chance": float(chance[metric]), **extra})
            rng = np.random.default_rng(stable_seed(seed, "silhouette"))
            sub = np.sort(rng.choice(len(y), min(silhouette_max, len(y)), replace=False))
            sil = silhouette_score(X[sub], y[sub], metric="cosine") if len(np.unique(y[sub])) > 1 else np.nan
            rows.append({**base, "method": "silhouette", "metric": "silhouette", "value": float(sil), "chance": 0.0})
            if parts is not None:
                lsub, P_ = parts
                cs = cluster_scores(P_, y[lsub])
                for metric in ("nmi", "ari"):
                    rows.append({**base, "method": "leiden", "metric": metric, "value": float(cs[metric]), "chance": 0.0,
                                 "leiden_res": cs["leiden_res"], "n_clusters": cs["n_clusters"]})
            log(f"{data['section']} {col} {spec}: kNN {t_knn:.0f}s, probe {t_lr:.0f}s, leiden {t_cl:.0f}s (shared)")
    return pd.DataFrame(rows), draws


def paired_differences(draws, pairs, point_df):
    """pairs: list of (spec_a, spec_b); returns b - a with CIs for every (label, method, metric) in the draws."""
    out = []
    for a, b in pairs:
        for (col, spec, method, metric), v in draws.items():
            if spec != b or (col, a, method, metric) not in draws:
                continue
            d = v - draws[(col, a, method, metric)]
            pa = point_df.query("label == @col and embedding == @a and method == @method and metric == @metric")["value"]
            pb = point_df.query("label == @col and embedding == @b and method == @method and metric == @metric")["value"]
            lo, hi = np.percentile(d, [2.5, 97.5])
            out.append(dict(label=col, method=method, metric=metric, a=a, b=b, diff=float(pb.iloc[0] - pa.iloc[0]),
                            ci_lo=float(lo), ci_hi=float(hi), excludes_zero=bool(lo > 0 or hi < 0)))
    return pd.DataFrame(out)


def save(res_df, draws, out_dir, tag):
    os.makedirs(out_dir, exist_ok=True)
    res_df.to_csv(os.path.join(out_dir, f"{tag}_metrics.csv"), index=False)
    keys = ["|".join(k) for k in draws]
    np.savez_compressed(os.path.join(out_dir, f"{tag}_bootstrap.npz"), keys=np.array(keys),
                        draws=np.stack(list(draws.values())) if draws else np.zeros((0,)))
