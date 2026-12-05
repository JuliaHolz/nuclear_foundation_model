"""P2: expression beyond cell type, with a noise ceiling (brief: Evaluation 2 and 3; [Student] P2 design, LOG 2026-12-04).

Data (count splitting). Counts X = src.eval.labels.build_adata(section, "all") (cells >= min_counts, all panel genes).
x1, x2 = thin(X, section) (src/eval/thinning.py; bit-identical to the leakage run and to the thin1 labels). P2 types are
the broad lineages clustered on x1; EVERYTHING here uses x2 only:
  Y      = log1p(x2 / total(x2) * 1e4) over the panel (cells with total(x2) = 0 get Y = 0).
  genes  = detected (x2 > 0) in >= 5% of analysed cells; headline = top 50 by within-type variance of Y
           (pooled within-type variance over analysed cells; uses no embedding).
  ceiling: x2a ~ Binomial(x2, 0.5) with seed stable_seed(0, "thin2", section) (drawn over x2 of ALL cells >= min_counts,
           CSR order, so it does not depend on which cells are analysed), x2b = x2 - x2a; Ya, Yb log-normalised as Y.
           Within type: r_half = corr(Ya, Yb); r_full = 2 r_half / (1 + r_half) (Spearman-Brown to x2 depth);
           ceiling = sqrt(r_full) (NaN where r_full <= 0).

Models (all out-of-fold over the spatial-block folds of P1, results/folds/<section>.parquet):
  embedding features: standardise on the training folds, PCA (training folds) to min(256, d) dims.
  ridge: closed form with intercept; alpha by inner leave-one-fold-out CV over the 4 training folds (mean R^2 over the
         detected genes), grid ALPHAS, ties -> the larger alpha.
  M0   type means (training folds).                         M0s  type + nuclear area (common slope), OLS.
  M1   ridge(PCA(embedding)).
  M2   type + embedding: type effects unpenalised (Frisch-Waugh-Lovell: Y and the PCs are residualised on the type
       one-hot with an OLS fit on the training folds, then ridge on the residuals). dR2 = R2(M2) - R2(M0).
  M2s  as M2 with nuisance = type + area (shortcut check "size alone"): dR2_size = R2(M2s) - R2(M0s).
  M3   embedding -> type probabilities (logistic probe as in P1: standardised raw embedding, C by inner CV on <= 30k
       training nuclei, balanced accuracy) -> sum_k p_k * training-fold type mean_k.
  head Model B's own head (results/predict/<section>/full_expr.npz): log1p(rho * 1e4); no fitting.
  M4   within-type Pearson r per (type, gene) between Y and a model's prediction, centred within (type, fold) cells and
       pooled over folds (removes fold-to-fold offsets of OOF predictions). Computed for M1, M2 and the head.
  overall r per gene (for the B-A "within vs overall" rule): the same, centred within fold only.
R^2 per gene: 1 - SSE / SST over all analysed nuclei (OOF), SST about their mean.

Null: embeddings permuted among nuclei of the same type (whole section), n_null repeats (brief: 20); M1, M2 and M4(M1)
refit on each. Per gene: p_emp = (1 + #{null dR2 >= obs}) / (1 + n_null) and a normal-approximation p_z from the null
mean and sd; Benjamini-Hochberg q for both over the detected genes. (With 20 repeats p_emp >= 1/21 = 0.048, so BH at 0.05
over many genes cannot reject: see the LOG entry; both are reported, nothing is chosen here.)

Uncertainty: paired bootstrap over spatial blocks (P1's bootstrap_weights, same seed rule; no refit), applied to per-block
sufficient statistics, so every predictor is re-scored on the same draws. P1's student decision (2026-12-05): CIs are not
widened.

Resumable: per-predictor statistics, probe probabilities and null repeats are cached under out_dir and skipped if present.
"""
import os
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import yaml

from src.dataset import stable_seed
from src.eval.p1 import ROOT, bootstrap_weights, load_embedding, log
from src.eval.thinning import thin

TARGET_SUM = 1e4
ALPHAS = [1e5, 1e4, 1e3, 1e2, 1e1, 1e0, 1e-1]  # descending: ties -> stronger regularisation
N_PCS = 256
MIN_DETECT = 0.05
N_TOP = 50
AREA_COL = "area_native_um2"
DT = torch.float64


# ------------------------------------------------------------------ data
def lognorm(X, chunk=100000):
    """CSR counts -> dense float32 log1p(x / total * 1e4); zero-total rows -> 0."""
    X = sp.csr_matrix(X)
    out = np.zeros(X.shape, np.float32)
    tot = np.asarray(X.sum(1)).ravel().astype(np.float64)
    inv = np.where(tot > 0, TARGET_SUM / np.maximum(tot, 1), 0.0)
    for i in range(0, X.shape[0], chunk):
        b = sp.diags(inv[i:i + chunk]) @ X[i:i + chunk].astype(np.float64)
        b.data = np.log1p(b.data)
        out[i:i + chunk] = b.toarray()
    return out


def thin2(X2, section):
    """Second binomial thinning of x2 for the noise ceiling (seed tag "thin2")."""
    X2 = sp.csr_matrix(X2).astype(np.int64)
    rng = np.random.default_rng(stable_seed(0, "thin2", section))
    A = X2.copy()
    A.data = rng.binomial(X2.data, 0.5)
    B = (X2 - A).tocsr()
    A.eliminate_zeros(), B.eliminate_zeros()
    return A, B


def load_counts(section, labels_cfg=None):
    from src.eval.labels import build_adata
    cfg = yaml.safe_load(open(labels_cfg or os.path.join(ROOT, "configs/labels.yaml")))
    a = build_adata(section, "all", cfg)
    return np.asarray(a.obs_names), np.asarray(a.var_names), sp.csr_matrix(a.X)


def load_p2_inputs(section, embeddings, types, counts=None, head=True, area=True):
    """types: DataFrame (cell_id, type); rows with null type are dropped. counts: optional (cell_ids, genes, X) to use
    instead of the section's counts (tests only). Keeps nuclei present in the counts, folds, types, every embedding,
    the head predictions and the area table; returns aligned arrays (sorted by h5 row)."""
    cell_ids, genes, X = counts if counts is not None else load_counts(section)
    x1, x2 = thin(X, section)
    x2a, x2b = thin2(x2, section)
    folds = pd.read_parquet(os.path.join(ROOT, "results/folds", f"{section}.parquet"))[["row", "cell_id", "fold", "block"]]
    df = pd.DataFrame({"cell_id": cell_ids, "i": np.arange(len(cell_ids))}).merge(folds, on="cell_id")
    df = df.merge(types[["cell_id", "type"]].dropna(), on="cell_id")
    emb_rows = {}
    for spec in embeddings:
        rows, Z = load_embedding(section, spec)
        emb_rows[spec] = (pd.Series(np.arange(len(rows)), index=rows), Z)
        df = df[df["row"].isin(rows)]
    if head:
        h = np.load(os.path.join(ROOT, "results/predict", section, "full_expr.npz"))
        hrows = pd.Series(np.arange(len(h["row"])), index=h["row"])
        df = df[df["row"].isin(h["row"])]
    if area:
        ar = pd.read_parquet(os.path.join(ROOT, "results/features", section, "handcrafted.parquet"), columns=["row", AREA_COL])
        df = df.merge(ar, on="row")
    df = df.sort_values("row").reset_index(drop=True)
    idx = df["i"].to_numpy()
    X2 = x2[idx]
    det = np.asarray((X2 > 0).mean(0)).ravel() >= MIN_DETECT
    gsel = np.flatnonzero(det)
    Y = lognorm(X2)[:, gsel]
    Ya = lognorm(x2a[idx])[:, gsel]
    Yb = lognorm(x2b[idx])[:, gsel]
    tcodes, tnames = pd.factorize(df["type"].astype(str), sort=True)
    out = dict(section=section, row=df["row"].to_numpy(), cell_id=df["cell_id"].to_numpy(), fold=df["fold"].to_numpy(),
               block=df["block"].to_numpy(), type=tcodes, type_names=np.asarray(tnames), genes=np.asarray(genes)[gsel],
               detect_frac=np.asarray((X2 > 0).mean(0)).ravel()[gsel], Y=Y, Ya=Ya, Yb=Yb, X={},
               x2_total=np.asarray(X2.sum(1)).ravel())
    for spec, (ix, Z) in emb_rows.items():
        out["X"][spec] = Z[ix.loc[out["row"]].to_numpy()].astype(np.float32)
    if head:
        hg = pd.Series(np.arange(len(h["genes"])), index=h["genes"].astype(str))
        gpos = hg.reindex(out["genes"].astype(str)).to_numpy()  # NaN for genes the head does not predict (tests only)
        have = np.isfinite(gpos)
        rho = h["rho"][hrows.loc[out["row"]].to_numpy()][:, gpos[have].astype(int)]
        out["head"] = np.full(Y.shape, np.nan, np.float32)
        out["head"][:, have] = np.log1p(rho.astype(np.float64) * TARGET_SUM)
    if area:
        out["area"] = df[AREA_COL].to_numpy(np.float64)
    # within-type variance (pooled) -> headline genes
    K = len(tnames)
    cnt = np.bincount(tcodes, minlength=K).astype(np.float64)
    mean_t = np.zeros((K, Y.shape[1]))
    np.add.at(mean_t, tcodes, Y)
    mean_t /= np.maximum(cnt, 1)[:, None]
    out["within_var"] = ((Y - mean_t[tcodes]) ** 2).mean(0)
    out["top"] = np.argsort(-out["within_var"])[:N_TOP]
    return out


# ------------------------------------------------------------------ linear algebra (torch, float64)
def _t(a, device):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=DT, device=device)


def project(Z, tr, n_pcs=N_PCS):
    """Standardise on tr, PCA on tr; scores for every row. Z: torch [N, d]."""
    mu = Z[tr].mean(0)
    sd = Z[tr].std(0)
    sd = torch.where(sd > 0, sd, torch.ones_like(sd))
    Zs = (Z - mu) / sd
    C = Zs[tr].T @ Zs[tr] / tr.sum()
    ev, V = torch.linalg.eigh(C)
    k = min(n_pcs, Z.shape[1])
    return Zs @ V[:, torch.argsort(ev, descending=True)[:k]]


def nuisance_fit(D, Y, tr, eps=1e-3):
    """OLS of Y on D (column 0 = intercept; tiny ridge eps on the other columns so an absent type falls back to the
    intercept). Returns coefficients [q, G]."""
    Dt = D[tr]
    A = Dt.T @ Dt
    A[1:, 1:] += eps * torch.eye(A.shape[0] - 1, dtype=DT, device=A.device)
    return torch.linalg.solve(A, Dt.T @ Y[tr])


def _stats(Z, Y, m):
    z, y = Z[m], Y[m]
    return dict(n=float(m.sum()), sz=z.sum(0), sy=y.sum(0), zz=z.T @ z, zy=z.T @ y, yy=(y * y).sum(0))


def _add(a, b):
    return {k: a[k] + b[k] for k in a}


def _solve(S, alpha):
    n = S["n"]
    zzc = S["zz"] - torch.outer(S["sz"], S["sz"]) / n
    zyc = S["zy"] - torch.outer(S["sz"], S["sy"]) / n
    beta = torch.linalg.solve(zzc + alpha * torch.eye(zzc.shape[0], dtype=DT, device=zzc.device), zyc)
    b0 = (S["sy"] - S["sz"] @ beta) / n
    return beta, b0


def _r2_from_stats(S, beta, b0):
    sse = (S["yy"] - 2 * b0 * S["sy"] - 2 * (beta * S["zy"]).sum(0) + S["n"] * b0 ** 2 + 2 * b0 * (S["sz"] @ beta)
           + ((S["zz"] @ beta) * beta).sum(0))
    sst = S["yy"] - S["sy"] ** 2 / S["n"]
    return 1 - sse / sst


def ridge_cv(Z, Y, fold, tr_fold_ids, alphas=ALPHAS):
    """Fit on the union of tr_fold_ids; alpha by leave-one-fold-out within them. Returns (beta, b0, alpha)."""
    st = {g: _stats(Z, Y, fold == g) for g in tr_fold_ids}
    best, best_a = -np.inf, alphas[0]
    for a in alphas:
        s = []
        for g in tr_fold_ids:
            S = None
            for h in tr_fold_ids:
                if h != g:
                    S = st[h] if S is None else _add(S, st[h])
            beta, b0 = _solve(S, a)
            r2 = _r2_from_stats(st[g], beta, b0)
            s.append(torch.nanmean(r2).item())
        if np.mean(s) > best + 1e-12:
            best, best_a = np.mean(s), a
    S = None
    for g in tr_fold_ids:
        S = st[g] if S is None else _add(S, st[g])
    beta, b0 = _solve(S, best_a)
    return beta, b0, best_a


def logreg_proba_oof(X, y, fold, K, seed, inner_max=30000, c_grid=None, fixed_C=None):
    """P1's probe (src.eval.p1.logreg_oof) returning class probabilities [N, K] (classes absent from a training fold get
    probability 0)."""
    from sklearn.preprocessing import StandardScaler
    from src.eval.p1 import C_GRID, _bal_acc, _fit_logreg
    c_grid = c_grid or C_GRID
    P = np.zeros((len(y), K))
    chosen = {}
    for f in np.unique(fold):
        te, tr = np.flatnonzero(fold == f), np.flatnonzero(fold != f)
        sc = StandardScaler().fit(X[tr])
        Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        if fixed_C is None:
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
                    s.append(_bal_acc(y[tr][b], _fit_logreg(Xtr[a], y[tr][a], C, seed).predict(Xtr[b])))
                scores.append(np.mean(s))
            C = c_grid[int(np.argmax(scores))]
        else:
            C = fixed_C
        chosen[int(f)] = C
        m = _fit_logreg(Xtr, y[tr], C, seed)
        P[np.ix_(te, m.classes_)] = m.predict_proba(Xte)
    return P, chosen


# ------------------------------------------------------------------ out-of-fold predictors
def _onehot(t, K, device):
    D = torch.zeros((len(t), K + 1), dtype=DT, device=device)
    D[:, 0] = 1
    D[torch.arange(len(t), device=device), torch.as_tensor(t, device=device) + 1] = 1
    return D


def oof_type_models(data, device):
    """M0 and M0s (embedding-independent) OOF predictions."""
    Y = _t(data["Y"], device)
    K = len(data["type_names"])
    D = _onehot(data["type"], K, device)
    out = {"M0": torch.zeros_like(Y)}
    if "area" in data:
        a = _t(data["area"], device)
        Ds = torch.cat([D, ((a - a.mean()) / a.std())[:, None]], 1)
        out["M0s"] = torch.zeros_like(Y)
    fold = torch.as_tensor(data["fold"], device=device)
    for f in np.unique(data["fold"]):
        tr, te = fold != f, fold == f
        out["M0"][te] = D[te] @ nuisance_fit(D, Y, tr)
        if "area" in data:
            out["M0s"][te] = Ds[te] @ nuisance_fit(Ds, Y, tr)
    return {k: v.cpu().numpy().astype(np.float32) for k, v in out.items()}, {}


def oof_embedding_models(data, Z, device, which=("M1", "M2", "M2s")):
    """OOF predictions for M1 / M2 / M2s from one embedding (numpy [N, d]); returns (preds, chosen alphas)."""
    Y = _t(data["Y"], device)
    Zt = _t(Z, device)
    K = len(data["type_names"])
    D = _onehot(data["type"], K, device)
    nuis = {"M2": D}
    if "M2s" in which and "area" in data:
        a = _t(data["area"], device)
        nuis["M2s"] = torch.cat([D, ((a - a.mean()) / a.std())[:, None]], 1)
    fold_np = data["fold"]
    fold = torch.as_tensor(fold_np, device=device)
    folds = list(np.unique(fold_np))
    preds = {m: torch.zeros_like(Y) for m in which if m == "M1" or m in nuis}
    alphas = {m: {} for m in preds}
    for f in folds:
        tr, te = fold != f, fold == f
        trf = [g for g in folds if g != f]
        P = project(Zt, tr)
        if "M1" in preds:
            beta, b0, al = ridge_cv(P, Y, fold, trf)
            preds["M1"][te] = P[te] @ beta + b0
            alphas["M1"][int(f)] = al
        for m, Dm in nuis.items():
            if m not in preds:
                continue
            By = nuisance_fit(Dm, Y, tr)
            Bz = nuisance_fit(Dm, P, tr)
            Yr, Pr = Y - Dm @ By, P - Dm @ Bz
            beta, b0, al = ridge_cv(Pr, Yr, fold, trf)
            preds[m][te] = Dm[te] @ By + Pr[te] @ beta + b0
            alphas[m][int(f)] = al
        del P
    return {k: v.cpu().numpy().astype(np.float32) for k, v in preds.items()}, alphas


def oof_m3(data, Z, seed, fixed_C=None):
    K = len(data["type_names"])
    P, chosen = logreg_proba_oof(Z, data["type"], data["fold"], K, seed, fixed_C=fixed_C)
    pred = np.zeros_like(data["Y"])
    for f in np.unique(data["fold"]):
        tr, te = data["fold"] != f, data["fold"] == f
        mt = np.zeros((K, data["Y"].shape[1]))
        cnt = np.bincount(data["type"][tr], minlength=K)
        np.add.at(mt, data["type"][tr], data["Y"][tr])
        gm = data["Y"][tr].mean(0)
        mt = np.where(cnt[:, None] > 0, mt / np.maximum(cnt, 1)[:, None], gm[None])
        pred[te] = (P[te] @ mt).astype(np.float32)
    return pred, chosen


# ------------------------------------------------------------------ sufficient statistics per block
def block_stats(y, yhat, data, device):
    """Overall: [nb, G, 7] = n, sy, syy, sse, sh, shh, syh. Within type: [nb, K, G, 6] = n, sy, sh, syy, shh, syh."""
    bcodes, binv = np.unique(data["block"], return_inverse=True)
    nb, K, G = len(bcodes), len(data["type_names"]), y.shape[1]
    yt, ht = _t(y, device), _t(yhat, device)
    bi = torch.as_tensor(binv, device=device)
    gi = bi * K + torch.as_tensor(data["type"], device=device)
    ov = torch.zeros((nb, G, 7), dtype=DT, device=device)
    wt = torch.zeros((nb * K, G, 6), dtype=DT, device=device)
    one = torch.ones_like(yt)
    for j, v in enumerate([one, yt, yt * yt, (yt - ht) ** 2, ht, ht * ht, yt * ht]):
        ov[:, :, j].index_add_(0, bi, v)
    for j, v in enumerate([one, yt, ht, yt * yt, ht * ht, yt * ht]):
        wt[:, :, j].index_add_(0, gi, v)
    return ov.cpu().numpy(), wt.reshape(nb, K, G, 6).cpu().numpy()


def block_fold(data):
    bcodes, first = np.unique(data["block"], return_index=True)
    bf = data["fold"][first]
    chk = pd.DataFrame({"b": data["block"], "f": data["fold"]}).groupby("b")["f"].nunique()
    if (chk > 1).any():
        raise ValueError("a block spans several folds")
    return bf


def r2_from(ov, W):
    """ov [nb, G, 7], W [B, nb] -> R^2 [B, G]."""
    T = np.einsum("bn,ngk->bgk", W, ov)
    n, sy, syy, sse = T[..., 0], T[..., 1], T[..., 2], T[..., 3]
    return 1 - sse / (syy - sy ** 2 / n)


def centred_r(S, W, bf, cols=(0, 1, 2, 3, 4, 5)):
    """S [nb, ..., 6] (n, sx, sy, sxx, syy, sxy), centring within each fold (blocks -> fold bf), pooled over folds.
    Returns r [B, ...]."""
    i_n, i_x, i_y, i_xx, i_yy, i_xy = cols
    Sxx = Syy = Sxy = 0
    for f in np.unique(bf):
        Wf = W * (bf == f)[None]
        T = np.tensordot(Wf, S, axes=(1, 0))
        n = np.maximum(T[..., i_n], 1e-12)
        Sxx = Sxx + T[..., i_xx] - T[..., i_x] ** 2 / n
        Syy = Syy + T[..., i_yy] - T[..., i_y] ** 2 / n
        Sxy = Sxy + T[..., i_xy] - T[..., i_x] * T[..., i_y] / n
    with np.errstate(invalid="ignore", divide="ignore"):
        return Sxy / np.sqrt(Sxx * Syy)


def overall_r_from(ov, W, bf):
    # ov columns: n, sy, syy, sse, sh, shh, syh -> (n, sx=sy, sy=sh, sxx=syy, syy=shh, sxy=syh)
    return centred_r(ov, W, bf, cols=(0, 1, 4, 2, 5, 6))


def ceiling_from(r_half):
    r_full = 2 * r_half / (1 + r_half)
    with np.errstate(invalid="ignore"):
        return np.where(r_full > 0, np.sqrt(np.clip(r_full, 0, None)), np.nan), r_full


# ------------------------------------------------------------------ driver
def _bh(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    ps = p[ok]
    o = np.argsort(ps)
    r = ps[o] * len(ps) / (np.arange(len(ps)) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    qq = np.empty_like(ps)
    qq[o] = np.minimum(r, 1)
    q[ok] = qq
    return q


def _cached(path, fn):
    if os.path.exists(path):
        d = np.load(path, allow_pickle=True)
        return {k: d[k] for k in d.files}
    res = fn()
    tmp = path + ".tmp.npz"
    np.savez(tmp, **res)
    os.replace(tmp, path)
    return res


def run_p2(data, out_dir, seed=0, n_boot=1000, n_null=20, do_m3=True, m3_fixed_C=None, device=None,
           min_type_cells=0, min_ceiling=None, extra_predictors=None):
    """Computes and caches everything for one section and label set; writes per_gene.csv, per_type_gene.csv,
    summary.csv and pairs.csv under out_dir. extra_predictors: {name: OOF-free prediction [N, G]} (tests: oracle)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.join(out_dir, "stats"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "null"), exist_ok=True)
    bf = block_fold(data)
    nb = len(bf)
    K, G = len(data["type_names"]), data["Y"].shape[1]
    W = bootstrap_weights(nb, n_boot, seed)
    W1 = np.ones((1, nb))
    Y = data["Y"]

    # noise ceiling: within (type, fold) correlation of Ya and Yb
    def _ceil():
        _, wt = block_stats(data["Ya"], data["Yb"], data, device)
        return {"wt": wt}
    cst = _cached(os.path.join(out_dir, "stats", "ceiling.npz"), _ceil)["wt"]

    preds_stats = {}

    def _stats_for(name, make):
        def fn():
            p = make()
            ov, wt = block_stats(Y, p, data, device)
            return {"ov": ov, "wt": wt}
        preds_stats[name] = _cached(os.path.join(out_dir, "stats", f"{name}.npz"), fn)

    t0 = time.time()
    type_preds = None
    for m in ("M0", "M0s"):
        if m == "M0s" and "area" not in data:
            continue
        if not os.path.exists(os.path.join(out_dir, "stats", f"{m}.npz")) and type_preds is None:
            type_preds, _ = oof_type_models(data, device)
        _stats_for(m, lambda m=m: type_preds[m])
    log(f"type models {time.time() - t0:.0f}s")
    if "head" in data:
        _stats_for("head", lambda: data["head"])
    for name, p in (extra_predictors or {}).items():
        _stats_for(name, lambda p=p: p)

    alpha_log = {}
    for spec, Z in data["X"].items():
        tag = spec.replace(":", "_")
        t0 = time.time()
        lin = [m for m in ("M1", "M2", "M2s") if m != "M2s" or "area" in data]
        need = [m for m in lin if not os.path.exists(os.path.join(out_dir, "stats", f"{m}__{tag}.npz"))]
        if need:
            preds, al = oof_embedding_models(data, Z, device, which=tuple(need))
            alpha_log[spec] = al
            for m in need:
                _stats_for(f"{m}__{tag}", lambda m=m: preds[m])
            del preds
        for m in lin:  # load the ones cached by an earlier (preempted) run
            _stats_for(f"{m}__{tag}", lambda: None)
        t_lin = time.time() - t0
        t0 = time.time()
        if do_m3:
            _stats_for(f"M3__{tag}", lambda: oof_m3(data, Z, seed, m3_fixed_C)[0])
        t_m3 = time.time() - t0
        # null: within-type permutation of the embedding
        t0 = time.time()
        for r in range(n_null):
            def fn(r=r):
                rng = np.random.default_rng(stable_seed(seed, "p2null", data["section"], spec, r))
                perm = np.arange(len(Z))
                for k in range(K):
                    ix = np.flatnonzero(data["type"] == k)
                    perm[ix] = ix[rng.permutation(len(ix))]
                p, _ = oof_embedding_models(data, Z[perm], device, which=("M1", "M2"))
                ov1, wt1 = block_stats(Y, p["M1"], data, device)
                ov2, _ = block_stats(Y, p["M2"], data, device)
                return {"r2_M1": r2_from(ov1, W1)[0], "r2_M2": r2_from(ov2, W1)[0],
                        "rw_M1": centred_r(wt1, W1, bf)[0]}
            _cached(os.path.join(out_dir, "null", f"{tag}_rep{r:02d}.npz"), fn)
        log(f"{data['section']} {spec}: linear {t_lin:.0f}s, M3 {t_m3:.0f}s, null x{n_null} {time.time() - t0:.0f}s")

    # ---------------------------------------------------------- scoring
    ceil_r_half = centred_r(cst, np.vstack([W1, W]), bf)  # [1+B, K, G]
    ceil, r_full = ceiling_from(ceil_r_half)
    type_n = np.bincount(data["type"], minlength=K)
    mask_tg = np.ones((K, G), bool)
    mask_tg &= (type_n >= min_type_cells)[:, None]
    if min_ceiling is not None:
        mask_tg &= np.nan_to_num(ceil[0], nan=-1) >= min_ceiling
    top = data["top"]
    Wall = np.vstack([W1, W])
    r2 = {k: r2_from(v["ov"], Wall) for k, v in preds_stats.items()}
    rov = {k: overall_r_from(v["ov"], Wall, bf) for k, v in preds_stats.items()}
    rw = {k: centred_r(v["wt"], Wall, bf) for k, v in preds_stats.items()}

    def med_genes(a, genes):
        return np.nanmedian(a[:, genes], axis=1)

    def med_tg(a, genes):
        m = mask_tg[:, genes]
        return np.array([np.nanmedian(x[:, genes][m]) if m.any() else np.nan for x in a])

    summ = {}  # (predictor, metric, geneset) -> [1+B]
    for k in preds_stats:
        for gs, genes in (("top50", top), ("detected", np.arange(G))):
            summ[(k, "R2", gs)] = med_genes(r2[k], genes)
            summ[(k, "r_overall", gs)] = med_genes(rov[k], genes)
            if k.startswith(("M1", "M2__", "head")) or k in (extra_predictors or {}):
                summ[(k, "r_within", gs)] = med_tg(rw[k], genes)
                summ[(k, "r_within_over_ceiling", gs)] = med_tg(rw[k] / ceil, genes)
            if k.startswith("M2__"):
                summ[(k, "dR2", gs)] = med_genes(r2[k] - r2["M0"], genes)
            if k.startswith("M2s__"):
                summ[(k, "dR2_size", gs)] = med_genes(r2[k] - r2["M0s"], genes)
    for gs, genes in (("top50", top), ("detected", np.arange(G))):
        summ[("ceiling", "ceiling", gs)] = med_tg(ceil, genes)
    rows = []
    for (k, metric, gs), v in summ.items():
        lo, hi = np.nanpercentile(v[1:], [2.5, 97.5]) if np.isfinite(v[1:]).any() else (np.nan, np.nan)
        rows.append(dict(section=data["section"], predictor=k, metric=metric, genes=gs, value=float(v[0]),
                         ci_lo=float(lo), ci_hi=float(hi), n=len(Y), K=K, G=G))
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)

    # paired differences between embeddings (every ordered pair given by the caller via data["pairs"])
    prow = []
    for a, b in data.get("pairs", []):
        ta, tb = a.replace(":", "_"), b.replace(":", "_")
        for (k, metric, gs), v in summ.items():
            if "__" not in k or not k.endswith("__" + tb):
                continue
            ka = k[: -len(tb)] + ta
            if (ka, metric, gs) not in summ:
                continue
            d = v - summ[(ka, metric, gs)]
            lo, hi = np.nanpercentile(d[1:], [2.5, 97.5])
            prow.append(dict(section=data["section"], model=k.split("__")[0], metric=metric, genes=gs, a=a, b=b,
                             diff=float(d[0]), ci_lo=float(lo), ci_hi=float(hi), excludes_zero=bool(lo > 0 or hi < 0)))
        # within-vs-overall: (B - A within type) - (B - A overall), M1, r medians
        for gs in ("top50", "detected"):
            kA, kB = f"M1__{ta}", f"M1__{tb}"
            if (kA, "r_within", gs) in summ and (kB, "r_within", gs) in summ:
                d = ((summ[(kB, "r_within", gs)] - summ[(kA, "r_within", gs)])
                     - (summ[(kB, "r_overall", gs)] - summ[(kA, "r_overall", gs)]))
                lo, hi = np.nanpercentile(d[1:], [2.5, 97.5])
                prow.append(dict(section=data["section"], model="M1", metric="diff_within_minus_overall", genes=gs, a=a,
                                 b=b, diff=float(d[0]), ci_lo=float(lo), ci_hi=float(hi),
                                 excludes_zero=bool(lo > 0 or hi < 0)))
    pd.DataFrame(prow).to_csv(os.path.join(out_dir, "pairs.csv"), index=False)

    # per gene (point estimates) with the null
    from scipy.stats import norm
    pg = pd.DataFrame({"gene": data["genes"], "detect_frac": data["detect_frac"], "within_var": data["within_var"],
                       "top50": np.isin(np.arange(G), top)})
    for k in preds_stats:
        pg[f"R2__{k}"] = r2[k][0]
        pg[f"r_overall__{k}"] = rov[k][0]
    for spec in data["X"]:
        tag = spec.replace(":", "_")
        obs = r2[f"M2__{tag}"][0] - r2["M0"][0]
        pg[f"dR2__{tag}"] = obs
        files = [os.path.join(out_dir, "null", f"{tag}_rep{r:02d}.npz") for r in range(n_null)]
        if n_null and all(os.path.exists(f) for f in files):
            nd = np.stack([np.load(f)["r2_M2"] - r2["M0"][0] for f in files])  # [n_null, G]
            pg[f"null_dR2_mean__{tag}"] = nd.mean(0)
            pg[f"null_dR2_sd__{tag}"] = nd.std(0, ddof=1)
            pg[f"p_emp__{tag}"] = (1 + (nd >= obs[None]).sum(0)) / (1 + n_null)
            z = (obs - nd.mean(0)) / np.maximum(nd.std(0, ddof=1), 1e-12)
            pg[f"p_z__{tag}"] = norm.sf(z)
            pg[f"q_emp__{tag}"] = _bh(pg[f"p_emp__{tag}"])
            pg[f"q_z__{tag}"] = _bh(pg[f"p_z__{tag}"])
            nw = np.stack([np.load(f)["rw_M1"] for f in files])  # [n_null, K, G]
            pg[f"null_r_within_M1_median__{tag}"] = np.nanmedian(np.where(mask_tg[None], nw, np.nan), axis=1).mean(0)
    pg.to_csv(os.path.join(out_dir, "per_gene.csv"), index=False)

    # per (type, gene)
    tg = []
    for k in range(K):
        d = pd.DataFrame({"type": data["type_names"][k], "n_cells": type_n[k], "gene": data["genes"],
                          "top50": np.isin(np.arange(G), top), "r_half": ceil_r_half[0, k], "r_full": r_full[0, k],
                          "ceiling": ceil[0, k], "included": mask_tg[k]})
        for p in rw:
            if p.startswith(("M1", "M2__", "head")) or p in (extra_predictors or {}):
                d[f"r_within__{p}"] = rw[p][0, k]
        tg.append(d)
    pd.concat(tg).to_csv(os.path.join(out_dir, "per_type_gene.csv"), index=False)
    if alpha_log:
        pd.Series({k: str(v) for k, v in alpha_log.items()}).to_csv(os.path.join(out_dir, "alphas.csv"))
    return summary
