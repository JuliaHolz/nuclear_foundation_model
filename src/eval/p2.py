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
  M2d  as M2 with nuisance = type + log1p(total counts of x1) (Q3 depth control): dR2_depth = R2(M2d) - R2(M0d).
  head Model B's own head (results/predict/<section>/full_expr.npz), h = log1p(rho * 1e4). Q2: per-gene linear
       calibration fitted on the training folds: M1__head = a_g + b_g h; M2{,s,d}__head = nuisance + b_g * (h
       residualised on the nuisance). The uncalibrated row "head" is kept for its correlations.
  M4   within-type Pearson r per (type, gene) between Y and a model's prediction, centred within (type, fold) cells and
       pooled over folds (removes fold-to-fold offsets of OOF predictions). Computed for M1, M2 and the head.
  overall r per gene (for the B-A "within vs overall" rule): the same, centred within fold only.
R^2 per gene: 1 - SSE / SST over all analysed nuclei (OOF), SST about their mean.

Null (Q1): embeddings permuted among nuclei of the same type (whole section), 200 repeats, saved in batches; M1, M2 and
M4(M1) refit on each. Per gene: p_emp = (1 + #{null dR2 >= obs}) / (1 + n_null); Benjamini-Hochberg over the detected
genes, FDR 0.05.

Inclusion (Q4): a (type, gene) pair enters the within-type / fraction-of-ceiling summaries and the rule's medians only
if the type has >= 50 analysed cells and the (point-estimate) ceiling is >= 0.1; undefined ceilings (r_half <= 0) are
always excluded. Sensitivity: no ceiling threshold, and 0.2. Counts dropped -> dropped.csv.
Rule (PLAN.md; Q6, Q7), per section, M1, top-50 genes: half 1: median r_within / ceiling < 0.5 for A and B; half 2:
Delta_overall - Delta_within > 0 with its paired block-bootstrap CI excluding 0 (Delta = B - A of median r).

Uncertainty: paired bootstrap over spatial blocks (P1's bootstrap_weights, same seed rule; no refit), applied to per-block
sufficient statistics, so every predictor is re-scored on the same draws. P1's student decision (2026-12-05): CIs are not
widened.

Stages (scripts/p2_run.py): compute_main (all predictors; stats cached per predictor), null_batches (per embedding,
batches of 10 repeats), combine (bootstrap, null p/BH, inclusion, rule). Each stage resumes from its cache.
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


def nucleus_x2(X, x1, x2, cell_ids, genes, section):
    """ROBUSTNESS (PLAN.md: nucleus-only counts). The nuclear part of x2, drawn exactly.
    N = nucleus-only counts from the section h5 (transcripts.parquet, overlaps_nucleus == 1, qv >= 20; src/extract.py).
    If each of a cell's C transcripts went to half 1 or 2 independently, then given x1 the x2 = C - x1 half-2 transcripts
    are a uniform random subset, and the nuclear ones among them are Hypergeometric(ngood=N, nbad=C-N, nsample=x2).
    So x2_nuc depends on the labels (x1) only through the same thinning as x2, as in the main run. Entries with N > C
    (nuclear transcripts not counted in the cell matrix) are clipped to C and counted; cells absent from the h5 (not
    extracted) get zero nuclear counts and are never analysed (analysed nuclei must have embeddings, i.e. be in the h5).
    Returns (x2_nuc CSR, stats dict)."""
    import h5py
    with h5py.File(os.path.join(ROOT, "data/h5", f"{section}.h5"), "r") as f:
        hid = np.asarray(f["meta/cell_id"]).astype(str)
        hg = np.asarray(f["expr/genes"]).astype(str)
        Nh = np.asarray(f["expr/counts_nucleus"])
    gpos = pd.Series(np.arange(len(hg)), index=hg)
    if not set(genes) <= set(hg):
        raise ValueError("P2 genes missing from h5 expr/genes")
    rpos = pd.Series(np.arange(len(hid)), index=hid).reindex(np.asarray(cell_ids).astype(str))
    have = rpos.notna().to_numpy()
    N = np.zeros((len(cell_ids), len(genes)), np.int64)
    N[have] = Nh[rpos[have].astype(int).to_numpy()][:, gpos.loc[np.asarray(genes)].to_numpy()]
    C = sp.csr_matrix(X).astype(np.int64).toarray()
    over = N > C
    N = np.minimum(N, C)
    X2d = sp.csr_matrix(x2).astype(np.int64).toarray()
    rng = np.random.default_rng(stable_seed(0, "thin_nuc", section))
    nz = X2d > 0
    out = np.zeros_like(X2d)
    out[nz] = rng.hypergeometric(N[nz], (C - N)[nz], X2d[nz])
    stats = dict(n_cells=int(len(cell_ids)), n_cells_in_h5=int(have.sum()), n_entries_N_gt_C=int(over.sum()),
                 frac_counts_nuclear_in_h5_cells=float(N[have].sum() / max(C[have].sum(), 1)),
                 frac_x2_kept=float(out[have].sum() / max(X2d[have].sum(), 1)))
    return sp.csr_matrix(out), stats


def load_counts(section, labels_cfg=None):
    from src.eval.labels import build_adata
    cfg = yaml.safe_load(open(labels_cfg or os.path.join(ROOT, "configs/labels.yaml")))
    a = build_adata(section, "all", cfg)
    return np.asarray(a.obs_names), np.asarray(a.var_names), sp.csr_matrix(a.X)


def load_p2_inputs(section, embeddings, types, counts=None, head=True, area=True, target="cell"):
    """types: DataFrame (cell_id, type); rows with null type are dropped. counts: optional (cell_ids, genes, X) to use
    instead of the section's counts (tests only). Keeps nuclei present in the counts, folds, types, every embedding,
    the head predictions and the area table; returns aligned arrays (sorted by h5 row)."""
    cell_ids, genes, X = counts if counts is not None else load_counts(section)
    x1, x2 = thin(X, section)
    nuc_stats = None
    if target == "nucleus":  # robustness: evaluate on the nuclear part of x2 (labels and depth covariate unchanged)
        x2, nuc_stats = nucleus_x2(X, x1, x2, cell_ids, genes, section)
        log(f"nucleus target: {nuc_stats}")
    elif target != "cell":
        raise ValueError(target)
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
               x2_total=np.asarray(X2.sum(1)).ravel(),
               depth=np.log1p(np.asarray(x1[idx].sum(1)).ravel().astype(np.float64)),  # Q3: log total counts of x1
               target=target, nuc_stats=nuc_stats)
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
# Nuisance variants (suffix -> extra covariate with one common slope, unpenalised): "" = type only (M0 / M2),
# "s" = type + nuclear area (size alone), "d" = type + log total counts of x1 (Q3 depth control).
NUIS = {"": None, "s": "area", "d": "depth"}


def _onehot(t, K, device):
    D = torch.zeros((len(t), K + 1), dtype=DT, device=device)
    D[:, 0] = 1
    D[torch.arange(len(t), device=device), torch.as_tensor(t, device=device) + 1] = 1
    return D


def nuisance_design(data, suffix, device):
    D = _onehot(data["type"], len(data["type_names"]), device)
    cov = NUIS[suffix]
    if cov is None:
        return D
    a = _t(data[cov], device)
    return torch.cat([D, ((a - a.mean()) / a.std())[:, None]], 1)


def nuis_available(data):
    return [s for s, c in NUIS.items() if c is None or c in data]


def oof_type_models(data, device):
    """M0, M0s, M0d OOF predictions (embedding-independent)."""
    Y = _t(data["Y"], device)
    fold = torch.as_tensor(data["fold"], device=device)
    out = {}
    for sfx in nuis_available(data):
        D = nuisance_design(data, sfx, device)
        P = torch.zeros_like(Y)
        for f in np.unique(data["fold"]):
            tr, te = fold != f, fold == f
            P[te] = D[te] @ nuisance_fit(D, Y, tr)
        out["M0" + sfx] = P.cpu().numpy().astype(np.float32)
    return out


def oof_embedding_models(data, Z, device, which=("M1", "M2", "M2s", "M2d")):
    """OOF predictions for M1 and the M2 variants from one embedding (numpy [N, d]); returns (preds, alphas)."""
    Y = _t(data["Y"], device)
    Zt = _t(Z, device)
    avail = nuis_available(data)
    nuis = {"M2" + s: nuisance_design(data, s, device) for s in avail if "M2" + s in which}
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
            By = nuisance_fit(Dm, Y, tr)
            Bz = nuisance_fit(Dm, P, tr)
            Yr, Pr = Y - Dm @ By, P - Dm @ Bz
            beta, b0, al = ridge_cv(Pr, Yr, fold, trf)
            preds[m][te] = Dm[te] @ By + Pr[te] @ beta + b0
            alphas[m][int(f)] = al
        del P
    return {k: v.cpu().numpy().astype(np.float32) for k, v in preds.items()}, alphas


def oof_head_models(data, device):
    """Model B's head (Q2): per-gene linear calibration fitted on the training folds.
    M1__head: Y ~ a_g + b_g h_g.  M2{,s,d}__head: nuisance (OLS, training folds) + b_g * (h_g residualised on the
    nuisance), the single-feature analogue of M2. Genes without a head prediction (tests only) get NaN."""
    Y = _t(data["Y"], device)
    Hraw = data["head"]
    have = np.isfinite(Hraw).all(0)
    H = _t(np.nan_to_num(Hraw), device)
    fold = torch.as_tensor(data["fold"], device=device)
    out = {"M1": torch.zeros_like(Y)}
    designs = {"M2" + s: nuisance_design(data, s, device) for s in nuis_available(data)}
    out.update({m: torch.zeros_like(Y) for m in designs})
    for f in np.unique(data["fold"]):
        tr, te = fold != f, fold == f
        h, y = H[tr], Y[tr]
        hc, yc = h - h.mean(0), y - y.mean(0)
        b = (hc * yc).sum(0) / torch.clamp((hc * hc).sum(0), min=1e-12)
        out["M1"][te] = y.mean(0) + b * (H[te] - h.mean(0))
        for m, D in designs.items():
            By, Bh = nuisance_fit(D, Y, tr), nuisance_fit(D, H, tr)
            Yr, Hr = Y - D @ By, H - D @ Bh
            b = (Hr[tr] * Yr[tr]).sum(0) / torch.clamp((Hr[tr] ** 2).sum(0), min=1e-12)
            out[m][te] = (D @ By)[te] + b * Hr[te]
    res = {}
    for k, v in out.items():
        v = v.cpu().numpy().astype(np.float32)
        v[:, ~have] = np.nan
        res[k] = v
    return res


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
    """Load path if present, else compute fn() (a dict of arrays), write atomically and return it."""
    if os.path.exists(path):
        d = np.load(path, allow_pickle=True)
        return {k: d[k] for k in d.files}
    res = fn()
    tmp = path + ".tmp.npz"
    np.savez(tmp, **res)
    os.replace(tmp, path)
    return res


def tag_of(spec):
    return spec.replace(":", "_")


def rows_digest(data):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(data["row"]).tobytes()
                          + np.ascontiguousarray(data["type"]).tobytes()).hexdigest()[:16]


def save_meta(data, out_dir, extra=None):
    meta = dict(section=data["section"], genes=data["genes"], top=data["top"], type_names=data["type_names"],
                type_n=np.bincount(data["type"], minlength=len(data["type_names"])), bf=block_fold(data),
                within_var=data["within_var"], detect_frac=data["detect_frac"], n=len(data["Y"]),
                specs=np.array(list(data["X"])), digest=rows_digest(data), has_head="head" in data)
    meta.update(extra or {})
    tmp = os.path.join(out_dir, "meta.tmp.npz")
    np.savez(tmp, **meta)
    os.replace(tmp, os.path.join(out_dir, "meta.npz"))


def compute_main(data, out_dir, seed=0, do_m3=True, m3_fixed_C=None, device=None, extra_predictors=None):
    """Everything except the null: ceiling, M0*, the head rows, and M1/M2*/M3 for every embedding. Each predictor's
    block statistics are cached in out_dir/stats/<name>.npz, so a preempted job resumes at the next predictor."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sd = os.path.join(out_dir, "stats")
    os.makedirs(sd, exist_ok=True)
    Y = data["Y"]

    def have(name):
        return os.path.exists(os.path.join(sd, f"{name}.npz"))

    cached = sorted(f for f in os.listdir(sd) if f.endswith(".npz") and ".tmp" not in f)
    log(f"resume: {len(cached)} cached predictor files {cached}" if cached else "fresh start")

    def put(name, pred):
        def fn():
            ov, wt = block_stats(Y, pred() if callable(pred) else pred, data, device)
            return {"ov": ov, "wt": wt}
        _cached(os.path.join(sd, f"{name}.npz"), fn)

    t0 = time.time()
    if not have("ceiling"):
        _, wt = block_stats(data["Ya"], data["Yb"], data, device)
        _cached(os.path.join(sd, "ceiling.npz"), lambda: {"wt": wt})
    names0 = ["M0" + s for s in nuis_available(data)]
    if not all(have(n) for n in names0):
        tp = oof_type_models(data, device)
        for n in names0:
            put(n, tp[n])
    if "head" in data:
        put("head", data["head"])  # uncalibrated log1p(rho * 1e4): its r is reported; its R^2 is not meaningful
        hn = ["M1__head"] + [f"M2{s}__head" for s in nuis_available(data)]
        if not all(have(n) for n in hn):
            hp = oof_head_models(data, device)
            for m, v in hp.items():
                put(f"{m}__head", v)
    for name, p in (extra_predictors or {}).items():
        put(name, p)
    log(f"ceiling, type and head rows {time.time() - t0:.0f}s")
    for spec, Z in data["X"].items():
        tag = tag_of(spec)
        t0 = time.time()
        lin = ["M1"] + ["M2" + s for s in nuis_available(data)]
        need = [m for m in lin if not have(f"{m}__{tag}")]
        if need:
            preds, al = oof_embedding_models(data, Z, device, which=tuple(need))
            for m in need:
                put(f"{m}__{tag}", preds[m])
            pd.Series({k: str(v) for k, v in al.items()}).to_csv(os.path.join(sd, f"alphas__{tag}.csv"))
            del preds
        t_lin = time.time() - t0
        t0 = time.time()
        if do_m3 and not have(f"M3__{tag}"):
            pred, chosen = oof_m3(data, Z, seed, m3_fixed_C)
            put(f"M3__{tag}", pred)
            pd.Series(chosen).to_csv(os.path.join(sd, f"m3_C__{tag}.csv"))
        log(f"{data['section']} {spec}: linear {t_lin:.0f}s, M3 {time.time() - t0:.0f}s")


def null_perm(data, spec, r, seed=0):
    rng = np.random.default_rng(stable_seed(seed, "p2null", data["section"], spec, r))
    perm = np.arange(len(data["type"]))
    for k in range(len(data["type_names"])):
        ix = np.flatnonzero(data["type"] == k)
        perm[ix] = ix[rng.permutation(len(ix))]
    return perm


def null_batches(data, spec, out_dir, n_null, batch=10, seed=0, device=None):
    """Within-type shuffles of one embedding (Q1), saved in batches of `batch` repeats under out_dir/null/; a finished
    batch is skipped, so a preempted job resumes at the next batch. Each repeat's permutation depends only on
    (seed, section, spec, repeat), not on the batching."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    nd = os.path.join(out_dir, "null")
    os.makedirs(nd, exist_ok=True)
    tag = tag_of(spec)
    bf = block_fold(data)
    W1 = np.ones((1, len(bf)))
    Z = data["X"][spec]
    done = [s for s in range(0, n_null, batch) if os.path.exists(os.path.join(nd, f"{tag}_b{s:04d}.npz"))]
    log(f"null {spec}: {len(done)} of {len(range(0, n_null, batch))} batches cached")
    for start in range(0, n_null, batch):
        reps = list(range(start, min(start + batch, n_null)))
        path = os.path.join(nd, f"{tag}_b{start:04d}.npz")
        if os.path.exists(path):
            continue
        t0 = time.time()
        r2_1, r2_2, rw = [], [], []
        for r in reps:
            p, _ = oof_embedding_models(data, Z[null_perm(data, spec, r, seed)], device, which=("M1", "M2"))
            ov1, wt1 = block_stats(data["Y"], p["M1"], data, device)
            ov2, _ = block_stats(data["Y"], p["M2"], data, device)
            r2_1.append(r2_from(ov1, W1)[0]), r2_2.append(r2_from(ov2, W1)[0]), rw.append(centred_r(wt1, W1, bf)[0])
        _cached(path, lambda: {"reps": np.array(reps), "r2_M1": np.stack(r2_1), "r2_M2": np.stack(r2_2),
                               "rw_M1": np.stack(rw)})
        log(f"null {spec} reps {reps[0]}-{reps[-1]}: {time.time() - t0:.0f}s")


def load_null(out_dir, spec, n_null):
    nd = os.path.join(out_dir, "null")
    tag = tag_of(spec)
    parts = sorted(f for f in os.listdir(nd) if f.startswith(tag + "_b") and f.endswith(".npz") and ".tmp" not in f) \
        if os.path.isdir(nd) else []
    if not parts:
        return None
    zs = [np.load(os.path.join(nd, f)) for f in parts]
    reps = np.concatenate([z["reps"] for z in zs])
    if sorted(reps.tolist()) != list(range(n_null)):
        raise ValueError(f"null {spec}: have repeats {len(reps)}, expected 0..{n_null - 1}")
    return {k: np.concatenate([z[k] for z in zs]) for k in ("r2_M1", "r2_M2", "rw_M1")}


INCLUSIONS = {"primary": 0.1, "no_ceiling": None, "ceiling0.2": 0.2}  # Q4; min cells per type MIN_TYPE_CELLS always
MIN_TYPE_CELLS = 50


def combine(out_dir, n_null, pairs, rule_pair, n_boot=1000, seed=0, extra_names=()):
    """Scores the cached statistics: bootstrap CIs, inclusion-filtered within-type summaries (+ sensitivity), the null
    p-values with BH, paired differences, and the per-section P2 rule verdict. Writes summary.csv, pairs.csv,
    per_gene.csv, per_type_gene.csv, dropped.csv, verdict.csv."""
    meta = dict(np.load(os.path.join(out_dir, "meta.npz"), allow_pickle=True))
    sec = str(meta["section"])
    bf, top, G = meta["bf"], meta["top"], len(meta["genes"])
    K = len(meta["type_names"])
    type_n = meta["type_n"]
    specs = [str(s) for s in meta["specs"]]
    nb = len(bf)
    W = bootstrap_weights(nb, n_boot, seed)
    Wall = np.vstack([np.ones((1, nb)), W])
    sd = os.path.join(out_dir, "stats")
    cst = np.load(os.path.join(sd, "ceiling.npz"))["wt"]
    r_half = centred_r(cst, Wall, bf)
    ceil, r_full = ceiling_from(r_half)  # [1+B, K, G]
    names = sorted(f[:-4] for f in os.listdir(sd) if f.endswith(".npz") and f != "ceiling.npz" and ".tmp" not in f)
    st = {n: np.load(os.path.join(sd, f"{n}.npz")) for n in names}
    r2 = {n: r2_from(st[n]["ov"], Wall) for n in names}
    rov = {n: overall_r_from(st[n]["ov"], Wall, bf) for n in names}

    def is_within(n):
        return n.startswith(("M1", "M2", "head")) or n in extra_names

    rw = {n: centred_r(st[n]["wt"], Wall, bf) for n in names if is_within(n)}

    # Q4 inclusion masks on the point-estimate ceiling (pairs with undefined ceiling always excluded)
    big = (type_n >= MIN_TYPE_CELLS)[:, None] & np.ones((K, G), bool)
    defined = np.isfinite(ceil[0])
    masks, drows = {}, []
    for inc, thr in INCLUSIONS.items():
        m = big & defined
        if thr is not None:
            m = m & (np.nan_to_num(ceil[0], nan=-1) >= thr)
        masks[inc] = m
        for gs, genes in (("top50", top), ("detected", np.arange(G))):
            tot = K * len(genes)
            sm = ~big[:, genes]
            und = big[:, genes] & ~defined[:, genes]
            low = big[:, genes] & defined[:, genes] & ~m[:, genes]
            drows.append(dict(section=sec, inclusion=inc, min_type_cells=MIN_TYPE_CELLS, min_ceiling=thr, genes=gs,
                              pairs_total=tot, dropped_small_type=int(sm.sum()), dropped_undefined_ceiling=int(und.sum()),
                              dropped_low_ceiling=int(low.sum()), kept=int(m[:, genes].sum())))
    pd.DataFrame(drows).to_csv(os.path.join(out_dir, "dropped.csv"), index=False)

    def med_g(a, genes):
        return np.nanmedian(a[:, genes], axis=1)

    def med_tg(a, genes, inc):
        m = masks[inc][:, genes]
        if not m.any():
            return np.full(a.shape[0], np.nan)
        return np.nanmedian(a[:, :, genes][:, m], axis=1)

    GS = (("top50", top), ("detected", np.arange(G)))
    summ = {}  # (predictor, metric, genes, inclusion) -> [1+B]
    for n in names:
        for gs, genes in GS:
            summ[(n, "R2", gs, "all")] = med_g(r2[n], genes)
            summ[(n, "r_overall", gs, "all")] = med_g(rov[n], genes)
            for sfx, lab in (("", "dR2"), ("s", "dR2_size"), ("d", "dR2_depth")):
                if n.startswith(f"M2{sfx}__") and f"M0{sfx}" in r2:
                    summ[(n, lab, gs, "all")] = med_g(r2[n] - r2[f"M0{sfx}"], genes)
            if n in rw:
                for inc in INCLUSIONS:
                    summ[(n, "r_within", gs, inc)] = med_tg(rw[n], genes, inc)
                    summ[(n, "r_within_over_ceiling", gs, inc)] = med_tg(rw[n] / ceil, genes, inc)
    for gs, genes in GS:
        for inc in INCLUSIONS:
            summ[("ceiling", "ceiling", gs, inc)] = med_tg(ceil, genes, inc)

    def ci(v):
        v = v[1:]
        if not np.isfinite(v).any():
            return np.nan, np.nan
        return tuple(np.nanpercentile(v, [2.5, 97.5]))

    rows = []
    for (n, metric, gs, inc), v in summ.items():
        lo, hi = ci(v)
        rows.append(dict(section=sec, predictor=n, metric=metric, genes=gs, inclusion=inc, value=float(v[0]),
                         ci_lo=float(lo), ci_hi=float(hi), n=int(meta["n"]), K=K, G=G))
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "summary.csv"), index=False)

    # paired differences (b - a) for every model shared by both specs
    prow = []
    for a, b in pairs:
        ta, tb = tag_of(a), tag_of(b)
        for (n, metric, gs, inc), v in summ.items():
            if not n.endswith("__" + tb):
                continue
            na = n[: -len(tb)] + ta
            if (na, metric, gs, inc) not in summ:
                continue
            d = v - summ[(na, metric, gs, inc)]
            lo, hi = ci(d)
            prow.append(dict(section=sec, model=n.split("__")[0], metric=metric, genes=gs, inclusion=inc, a=a, b=b,
                             diff=float(d[0]), ci_lo=float(lo), ci_hi=float(hi),
                             excludes_zero=bool(lo > 0 or hi < 0)))
    # Q6: Delta_overall - Delta_within (M1, top-50 genes), per inclusion
    A, B = (tag_of(s) for s in rule_pair)
    q6 = {}
    for inc in INCLUSIONS:
        for gs, _ in GS:
            dw = summ[(f"M1__{B}", "r_within", gs, inc)] - summ[(f"M1__{A}", "r_within", gs, inc)]
            do = summ[(f"M1__{B}", "r_overall", gs, "all")] - summ[(f"M1__{A}", "r_overall", gs, "all")]
            d = do - dw
            lo, hi = ci(d)
            q6[(gs, inc)] = (dw, do, d, lo, hi)
            prow.append(dict(section=sec, model="M1", metric="Delta_overall_minus_Delta_within", genes=gs, inclusion=inc,
                             a=rule_pair[0], b=rule_pair[1], diff=float(d[0]), ci_lo=float(lo), ci_hi=float(hi),
                             excludes_zero=bool(lo > 0 or hi < 0)))
    pd.DataFrame(prow).to_csv(os.path.join(out_dir, "pairs.csv"), index=False)

    # per gene, with the null (Q1: empirical p, BH over the detected genes)
    pg = pd.DataFrame({"gene": meta["genes"], "detect_frac": meta["detect_frac"], "within_var": meta["within_var"],
                       "top50": np.isin(np.arange(G), top)})
    for n in names:
        pg[f"R2__{n}"] = r2[n][0]
        pg[f"r_overall__{n}"] = rov[n][0]
    null_status = {}
    for spec in specs:
        tag = tag_of(spec)
        for sfx, lab in (("", "dR2"), ("s", "dR2_size"), ("d", "dR2_depth")):
            if f"M2{sfx}__{tag}" in r2 and f"M0{sfx}" in r2:
                pg[f"{lab}__{tag}"] = r2[f"M2{sfx}__{tag}"][0] - r2[f"M0{sfx}"][0]
        nl = load_null(out_dir, spec, n_null) if n_null else None
        null_status[spec] = 0 if nl is None else len(nl["r2_M2"])
        if nl is not None:
            obs = pg[f"dR2__{tag}"].to_numpy()
            ndr = nl["r2_M2"] - r2["M0"][0][None]
            pg[f"null_dR2_mean__{tag}"] = ndr.mean(0)
            pg[f"null_dR2_q95__{tag}"] = np.quantile(ndr, 0.95, axis=0)
            pg[f"p_emp__{tag}"] = (1 + (ndr >= obs[None]).sum(0)) / (1 + len(ndr))
            pg[f"q_bh__{tag}"] = _bh(pg[f"p_emp__{tag}"])
            pg[f"sig_fdr05__{tag}"] = pg[f"q_bh__{tag}"] < 0.05
            m = masks["primary"]
            nw = np.array([np.nanmedian(x[:, top][m[:, top]]) if m[:, top].any() else np.nan for x in nl["rw_M1"]])
            obs_w = summ[(f"M1__{tag}", "r_within", "top50", "primary")][0]
            rows.append(dict(section=sec, predictor=f"null__M1__{tag}", metric="r_within", genes="top50",
                             inclusion="primary", value=float(np.mean(nw)), ci_lo=float(np.quantile(nw, 0.025)),
                             ci_hi=float(np.quantile(nw, 0.975)), n=int(meta["n"]), K=K, G=G,
                             note=f"null distribution over {len(nw)} shuffles (not a bootstrap CI); observed "
                                  f"{obs_w:.4f}, p_emp {(1 + (nw >= obs_w).sum()) / (1 + len(nw)):.4f}"))
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    pg.to_csv(os.path.join(out_dir, "per_gene.csv"), index=False)

    tg = []
    for k in range(K):
        d = pd.DataFrame({"type": meta["type_names"][k], "n_cells": type_n[k], "gene": meta["genes"],
                          "top50": np.isin(np.arange(G), top), "r_half": r_half[0, k], "r_full": r_full[0, k],
                          "ceiling": ceil[0, k]})
        for inc in INCLUSIONS:
            d[f"included__{inc}"] = masks[inc][k]
        for n in rw:
            d[f"r_within__{n}"] = rw[n][0, k]
        tg.append(d)
    pd.concat(tg).to_csv(os.path.join(out_dir, "per_type_gene.csv"), index=False)

    # P2 rule per section (PLAN.md; Q6, Q7). Half 1: median within-type r / ceiling < 0.5 for both A and B (M1, top-50,
    # primary inclusion), judged on the point estimate; the CI upper bound is reported alongside.
    v = dict(section=sec, n_analysed=int(meta["n"]), K=K, G=G, null_repeats=str(null_status))
    for k in ("n_unresolved_embedded", "n_unresolved_all"):
        if k in meta:
            v[k] = int(meta[k])
    h1 = True
    h1_ci = True
    for lab, t in (("A", A), ("B", B)):
        x = summ[(f"M1__{t}", "r_within_over_ceiling", "top50", "primary")]
        lo, hi = ci(x)
        v[f"half1_{lab}_median_r_over_ceiling"] = float(x[0])
        v[f"half1_{lab}_ci_lo"], v[f"half1_{lab}_ci_hi"] = float(lo), float(hi)
        h1 &= bool(x[0] < 0.5)
        h1_ci &= bool(hi < 0.5)
    dw, do, d, lo, hi = q6[("top50", "primary")]
    v.update(half1_holds=h1, half1_holds_ci_upper_below_0_5=h1_ci, Delta_within=float(dw[0]),
             Delta_overall=float(do[0]), Delta_overall_minus_within=float(d[0]), ci_lo=float(lo), ci_hi=float(hi),
             half2_holds=bool(d[0] > 0 and lo > 0))
    v["p2_rule_holds"] = bool(v["half1_holds"] and v["half2_holds"])
    for inc in ("no_ceiling", "ceiling0.2"):
        _, _, d2, lo2, hi2 = q6[("top50", inc)]
        v[f"sens_{inc}_half2_holds"] = bool(d2[0] > 0 and lo2 > 0)
        x = [summ[(f"M1__{t}", "r_within_over_ceiling", "top50", inc)][0] for t in (A, B)]
        v[f"sens_{inc}_half1_holds"] = bool(max(x) < 0.5)
    pd.DataFrame([v]).to_csv(os.path.join(out_dir, "verdict.csv"), index=False)
    return v


def run_p2(data, out_dir, seed=0, n_boot=1000, n_null=20, do_m3=True, m3_fixed_C=None, device=None,
           extra_predictors=None, pairs=(), rule_pair=("full_mae:pooled", "full_expr:pooled")):
    """All stages in one process (tests)."""
    os.makedirs(out_dir, exist_ok=True)
    save_meta(data, out_dir)
    compute_main(data, out_dir, seed, do_m3, m3_fixed_C, device, extra_predictors)
    for spec in data["X"]:
        null_batches(data, spec, out_dir, n_null, seed=seed, device=device)
    return combine(out_dir, n_null, list(pairs) or list(data.get("pairs", [])), rule_pair, n_boot, seed,
                   extra_names=tuple(extra_predictors or ()))
