"""Calibration of the P1 block-bootstrap CIs under the null (non-study labels only).

For N_DRAWS independent random labellings (K classes, drawn per cell), run the out-of-fold kNN (and optionally the
probe) and the block bootstrap. If the CIs are calibrated, ~95% of them cover the true chance level, and the SD of the
point estimates across draws ~ the mean bootstrap SE. The bootstrap resamples blocks of the held-out predictions without
refitting, so it ignores the randomness of the training-fold labels; this test measures how much that matters.

Output: results/p1_tests/<section>/calibration_<embedding>_K<K>.csv (one row per draw).
Usage: .env/bin/python -m scripts.p1_calibration SECTION EMBEDDING K N_DRAWS [--probe]
"""
import argparse
import os

import numpy as np
import pandas as pd

from src.dataset import stable_seed
from src.eval import p1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("section"), ap.add_argument("embedding"), ap.add_argument("K", type=int), ap.add_argument("n", type=int)
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()
    folds = pd.read_parquet(os.path.join(p1.ROOT, "results/folds", f"{a.section}.parquet"))
    lab = folds.loc[folds.in_embed, ["row"]].copy()
    lab["dummy"] = "0"
    data = p1.load_inputs(a.section, [a.embedding], lab, ["dummy"])
    X, fold = data["X"][a.embedding], data["fold"]
    _, binv = np.unique(data["block"], return_inverse=True)
    nb = binv.max() + 1
    W = p1.bootstrap_weights(nb, 1000, 0)
    dev = "cuda" if p1.torch.cuda.is_available() else "cpu"
    rows = []
    for d in range(a.n):
        y = np.random.default_rng(stable_seed(0, "calib", a.section, a.K, d)).integers(0, a.K, len(fold))
        preds = {"knn": p1.knn_oof(X, y, fold, a.K, dev)}
        if a.probe:
            preds["probe"] = p1.logreg_oof(X, y, fold, 0)[0]
        for m, p in preds.items():
            T, P, TP = p1.block_counts(y, p, binv, nb, a.K)
            pt = p1.scores_from_counts(T.sum(0), P.sum(0), TP.sum(0))["balanced_accuracy"]
            bs = p1.scores_from_counts(W @ T, W @ P, W @ TP)["balanced_accuracy"]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rows.append(dict(draw=d, method=m, bal_acc=pt, boot_se=bs.std(), ci_lo=lo, ci_hi=hi,
                             covers=bool(lo <= 1 / a.K <= hi)))
        p1.log(f"draw {d}: " + ", ".join(f"{r['method']} {r['bal_acc']:.4f}" for r in rows[-len(preds):]))
    df = pd.DataFrame(rows)
    out = os.path.join(p1.ROOT, "results/p1_tests", a.section, f"calibration_{a.embedding.replace(':', '_')}_K{a.K}.csv")
    df.to_csv(out, index=False)
    for m, g in df.groupby("method"):
        print(f"{m}: mean {g.bal_acc.mean():.4f} (chance {1 / a.K:.4f}), SD across draws {g.bal_acc.std():.4f}, "
              f"mean boot SE {g.boot_se.mean():.4f}, coverage {g.covers.mean():.2f} ({len(g)} draws)")


if __name__ == "__main__":
    main()
