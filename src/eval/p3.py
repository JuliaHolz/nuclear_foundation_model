"""P3 (what each objective discards): ridge probes from each embedding to each handcrafted feature, on one held-out
section (PLAN.md section 4; design fixed in LOG.md "2026-12-07 [Student] P3 and section-identity design").

Protocol
- Cells: embedded nuclei with a resolved P1 all-gene label (Unresolved excluded), the same set for every variant, so the
  overall and within-type probes are comparable.
- Targets: every numeric column of results/features/<section>/handcrafted.parquet, on its raw scale. Primary targets
  (the P3 rule): intensity_integrated and glcm_contrast_d1; area_native_um2 is reported alongside.
- Variants: "overall" (target as is) and "within_<level>" (target minus its training-fold mean in the cell's type, at
  level coarse = reviewed lineage, fine = reviewed fine cluster; the same subtraction is applied to held-out cells with
  the training-fold means). The embedding is never residualised.
- Ridge: 5 spatial-block folds (results/folds). Per outer fold the embedding is standardised on the training folds;
  closed-form ridge on the eigendecomposition of X'X (intercept unpenalised via centring); alpha per target chosen by
  inner leave-one-fold-out CV over the training folds (mean R^2; ties -> larger alpha), grid ALPHAS.
- Scores: out-of-fold R^2 = 1 - SSE / SST, SST around the pooled mean of the held-out target. Per-block sums
  (n, sum y, sum y^2, SSE) give the paired block bootstrap (src/eval/p1.bootstrap_weights, 1,000 draws, same seed
  scheme), so differences between embeddings are paired. CIs are percentile and uncorrected (student, 2026-12-05).
"""
import time

import numpy as np
import pandas as pd

from src.eval import p1

ALPHAS = np.logspace(-1, 5, 13)
PRIMARY = ["intensity_integrated", "glcm_contrast_d1"]
ALSO = ["area_native_um2"]


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _ridge_fit(X, Y, alphas):
    """X [n,d] standardised, Y [n,t]. Returns coef [A,d,t], intercept [A,t] for each alpha (intercept unpenalised)."""
    xm, ym = X.mean(0), Y.mean(0)
    Xc = X - xm
    G = Xc.T @ Xc
    s, V = np.linalg.eigh(G)
    s = np.clip(s, 0, None)
    VtXtY = V.T @ (Xc.T @ (Y - ym))
    coefs = np.stack([V @ (VtXtY / (s + a)[:, None]) for a in alphas])
    inter = ym[None, :] - np.einsum("d,adt->at", xm, coefs)
    return coefs, inter


def _r2(y, p):
    sst = ((y - y.mean(0)) ** 2).sum(0)
    return 1.0 - ((y - p) ** 2).sum(0) / np.where(sst > 0, sst, np.nan)


def ridge_oof(X, Y, fold, alphas=ALPHAS):
    """Out-of-fold predictions [n,t] and the alpha chosen per (outer fold, target)."""
    X = X.astype(np.float64)
    pred = np.empty_like(Y, dtype=np.float64)
    chosen = {}
    for f in np.unique(fold):
        te, tr = np.flatnonzero(fold == f), np.flatnonzero(fold != f)
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd = np.where(sd > 0, sd, 1.0)
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        ftr = fold[tr]
        inner = []
        for g in np.unique(ftr):
            a, b = ftr != g, ftr == g
            C, I = _ridge_fit(Xtr[a], Y[tr][a], alphas)
            inner.append(np.stack([_r2(Y[tr][b], Xtr[b] @ C[k] + I[k]) for k in range(len(alphas))]))
        score = np.nanmean(np.stack(inner), 0)  # [A, t]
        # ties -> larger alpha: take argmax over the reversed grid
        best = len(alphas) - 1 - np.argmax(score[::-1], axis=0)
        C, I = _ridge_fit(Xtr, Y[tr], alphas)
        for j in range(Y.shape[1]):
            pred[te, j] = Xte @ C[best[j], :, j] + I[best[j], j]
        chosen[int(f)] = alphas[best].tolist()
    return pred, chosen


def type_residual(Y, types, fold):
    """Y minus the training-fold mean of the cell's type (per outer fold; a type absent from the training folds -> the
    training-fold grand mean). Returns the residualised target, defined out of fold for every cell."""
    R = np.empty_like(Y, dtype=np.float64)
    for f in np.unique(fold):
        te, tr = fold == f, fold != f
        df = pd.DataFrame(Y[tr]).assign(t=types[tr]).groupby("t").mean()
        m = df.reindex(types[te]).to_numpy()
        m = np.where(np.isnan(m), Y[tr].mean(0), m)
        R[te] = Y[te] - m
    return R


def block_sums(y, p, binv, nb):
    """Per block: n, sum y, sum y^2, SSE -> arrays [nb, t]."""
    t = y.shape[1]
    out = np.zeros((4, nb, t))
    np.add.at(out[0], binv, 1.0)
    np.add.at(out[1], binv, y)
    np.add.at(out[2], binv, y ** 2)
    np.add.at(out[3], binv, (y - p) ** 2)
    return out


def r2_from_sums(S):
    """S [4, ..., t] summed over blocks (optionally weighted) -> R^2 [..., t]."""
    n, sy, syy, sse = S
    sst = syy - sy ** 2 / n
    return 1.0 - sse / sst


def run_p3(data, targets, Y, types_by_level, seed=0, n_boot=1000):
    """data from p1.load_inputs (row, fold, block, X); Y [n, t] raw targets. Returns (tidy metrics, draws dict
    {(variant, spec, target): [n_boot]})."""
    fold = data["fold"]
    bcodes, binv = np.unique(data["block"], return_inverse=True)
    nb = len(bcodes)
    W = p1.bootstrap_weights(nb, n_boot, seed)  # [n_boot, nb]
    variants = {"overall": Y.astype(np.float64)}
    for lvl, ty in types_by_level.items():
        variants[f"within_{lvl}"] = type_residual(Y.astype(np.float64), ty, fold)
    rows, draws = [], {}
    for spec, X in data["X"].items():
        for var, Yv in variants.items():
            t0 = time.time()
            pred, chosen = ridge_oof(X, Yv, fold)
            S = block_sums(Yv, pred, binv, nb)
            point = r2_from_sums(S.sum(1))
            boot = r2_from_sums(np.einsum("bk,skt->sbt", W, S))  # [n_boot, t]
            for j, tg in enumerate(targets):
                draws[(var, spec, tg)] = boot[:, j]
                lo, hi = np.percentile(boot[:, j], [2.5, 97.5])
                rows.append(dict(section=data["section"], variant=var, embedding=spec, target=tg, n=len(Yv),
                                 r2=float(point[j]), ci_lo=float(lo), ci_hi=float(hi),
                                 primary=tg in PRIMARY, alpha_by_fold=str({k: v[j] for k, v in chosen.items()})))
            log(f"{data['section']} {spec} {var}: {time.time() - t0:.0f}s")
    return pd.DataFrame(rows), draws


def paired(draws, point, pairs):
    """b - a for every (variant, target) in both; CIs from the paired draws."""
    out = []
    pt = point.set_index(["variant", "embedding", "target"])["r2"]
    for a, b in pairs:
        for (var, spec, tg), v in draws.items():
            if spec != b or (var, a, tg) not in draws:
                continue
            d = v - draws[(var, a, tg)]
            lo, hi = np.percentile(d, [2.5, 97.5])
            out.append(dict(variant=var, target=tg, a=a, b=b, diff=float(pt[(var, b, tg)] - pt[(var, a, tg)]),
                            ci_lo=float(lo), ci_hi=float(hi), excludes_zero=bool(lo > 0 or hi < 0),
                            primary=tg in PRIMARY))
    return pd.DataFrame(out)
