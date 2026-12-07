"""Section-identity shortcut check (PLAN.md section 5; design and fold rule in LOG.md, 2026-12-07 entries).

For each panel shared by >= 2 training sections: the training runs' validation nuclei of those sections
(scripts/val_rows.py), embedded by slurm/embed_val.sbatch; a logistic probe for section ID (src/eval/p1.logreg_oof:
standardisation on training folds, P1's C grid, inner CV), 5 folds over 200 um validation blocks (within each section,
blocks permuted with stable_seed(0, "secid_folds", section) and assigned round-robin). Balanced accuracy over sections,
chance 1/n_sections; percentile CIs from the block bootstrap over (section, block) units, 1,000 draws (P1 weights
scheme), uncorrected. Paired B - A (expression pooled - MAE pooled) from the same draws.

Resumable per panel: parts/<panel>.csv + parts/<panel>_draws.npz. Combine: results/shortcuts/section_id/section_id.csv,
section_id_pairs.csv.
Usage: .env/bin/python -m scripts.section_id [--panel P1] [--combine] [--workers 4]
  --panel: run only that panel (one Slurm job per panel, slurm/section_id_panel.sbatch); the 4 embeddings run in
  parallel processes (identical fits and seeds; parallelism only). --combine: combine existing parts only.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.dataset import stable_seed
from src.eval import p1

ROOT = p1.ROOT
D = os.path.join(ROOT, "results/shortcuts/section_id")
SPECS = ["full_mae:pooled", "full_mae:cls", "full_expr:pooled", "random_init0:pooled"]
PAIRS = [("full_mae:pooled", "full_expr:pooled"), ("random_init0:pooled", "full_mae:pooled"),
         ("random_init0:pooled", "full_expr:pooled")]


def load_group(sections):
    X = {s: [] for s in SPECS}
    y, fold, unit = [], [], []
    for i, sec in enumerate(sections):
        v = np.load(os.path.join(D, "val_rows", f"{sec}.npz"))
        rows, blk = v["row"], v["block"]
        for spec in SPECS:
            enc, kind = spec.split(":")
            e = np.load(os.path.join(D, "embed", sec, f"{enc}.npz"))
            if not np.array_equal(e["row"], rows):
                raise ValueError(f"{sec} {enc}: embedding rows != val rows")
            X[spec].append(e[kind].astype(np.float32))
        ub, inv = np.unique(blk, return_inverse=True)
        perm = np.random.default_rng(stable_seed(0, "secid_folds", sec)).permutation(len(ub))
        bf = np.empty(len(ub), np.int64)
        bf[perm] = np.arange(len(ub)) % 5
        y.append(np.full(len(rows), i))
        fold.append(bf[inv])
        unit.append([f"{sec}|{b}" for b in blk])
    return ({s: np.concatenate(v) for s, v in X.items()}, np.concatenate(y), np.concatenate(fold),
            np.concatenate(unit))


def _spec_oof(args):
    spec, X, y, fold, threads = args
    from threadpoolctl import threadpool_limits
    with threadpool_limits(threads):
        return spec, p1.logreg_oof(X, y, fold, 0)


def groups_df():
    summ = pd.read_csv(os.path.join(D, "val_rows", "summary.csv"))
    groups = summ.groupby("panel")["section"].apply(list)
    return groups[groups.apply(len) >= 2]


def run_panel(panel, secs, parts, workers, threads):
    t0 = time.time()
    X, y, fold, unit = load_group(secs)
    K = len(secs)
    ucodes, uinv = np.unique(unit, return_inverse=True)
    nb = len(ucodes)
    W = p1.bootstrap_weights(nb, 1000, 0)
    with ProcessPoolExecutor(workers) as ex:
        oof = dict(ex.map(_spec_oof, [(s, X[s], y, fold, threads) for s in SPECS]))
    rows, draws = [], {}
    for spec in SPECS:
        pred, chosen = oof[spec]
        T, P, TP = p1.block_counts(y, pred, uinv, nb, K)
        pt = p1.scores_from_counts(T.sum(0), P.sum(0), TP.sum(0))
        bt = p1.scores_from_counts(W @ T, W @ P, W @ TP)
        for m in ("balanced_accuracy", "accuracy", "macro_f1"):
            lo, hi = np.percentile(bt[m], [2.5, 97.5])
            draws[f"{spec}|{m}"] = bt[m]
            rows.append(dict(panel=panel, n_sections=K, n=len(y), n_units=nb, embedding=spec, metric=m,
                             value=float(pt[m]), ci_lo=float(lo), ci_hi=float(hi),
                             chance=1.0 / K if m != "accuracy" else float(np.bincount(y).max() / len(y)),
                             C_by_fold=str(chosen)))
    pd.DataFrame(rows).to_csv(os.path.join(parts, f"{panel}.csv"), index=False)
    np.savez(os.path.join(parts, f"{panel}_draws.npz"), keys=np.array(list(draws)),
             draws=np.stack(list(draws.values())))
    p1.log(f"{panel}: {K} sections, {len(y)} nuclei, {time.time() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel")
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    threads = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "16")) // a.workers)
    groups = groups_df()
    parts = os.path.join(D, "parts")
    os.makedirs(parts, exist_ok=True)
    todo = [] if a.combine else ([a.panel] if a.panel else list(groups.index))
    for panel in todo:
        if os.path.exists(os.path.join(parts, f"{panel}_draws.npz")):
            p1.log(f"skip {panel}")
            continue
        run_panel(panel, groups[panel], parts, a.workers, threads)
    if a.panel:
        return
    missing = [g for g in groups.index if not os.path.exists(os.path.join(parts, f"{g}_draws.npz"))]
    if missing:
        raise SystemExit(f"cannot combine; missing panels: {missing}")

    met, prs = [], []
    for panel in groups.index:
        m = pd.read_csv(os.path.join(parts, f"{panel}.csv"))
        met.append(m)
        z = np.load(os.path.join(parts, f"{panel}_draws.npz"))
        dr = dict(zip([str(k) for k in z["keys"]], z["draws"]))
        for a, b in PAIRS:
            for metric in ("balanced_accuracy",):
                d = dr[f"{b}|{metric}"] - dr[f"{a}|{metric}"]
                va = m.query("embedding == @a and metric == @metric")["value"].iloc[0]
                vb = m.query("embedding == @b and metric == @metric")["value"].iloc[0]
                lo, hi = np.percentile(d, [2.5, 97.5])
                prs.append(dict(panel=panel, metric=metric, a=a, b=b, diff=float(vb - va), ci_lo=float(lo),
                                ci_hi=float(hi), excludes_zero=bool(lo > 0 or hi < 0)))
    pd.concat(met).to_csv(os.path.join(D, "section_id.csv"), index=False)
    pd.DataFrame(prs).to_csv(os.path.join(D, "section_id_pairs.csv"), index=False)
    p1.log("combined")


if __name__ == "__main__":
    main()
