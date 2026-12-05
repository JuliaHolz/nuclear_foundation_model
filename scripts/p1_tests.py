"""Tests of the P1 pipeline (src/eval/p1.py) on NON-study labels only (the annotation review is not done).

Labels (per held-out nucleus in the embeddings):
  rand5 / rand20   random labels, K = 5 / 20, drawn per cell (seeded): every metric should sit at chance.
  area3 / dapi3    tertiles of meta/mask_area_um2 / meta/dapi_stretched: recoverable from the image (power check).
  parity           (bx + by) % 2 of the 500 um block: a purely spatial label. Under block CV it should be near chance;
                   the same label under random cell-level folds (kNN only) shows what non-spatial CV would report.
Outputs: results/p1_tests/<section>/{block,cellfolds}_metrics.csv, *_bootstrap.npz, block_pairs.csv.

Usage: .env/bin/python -m scripts.p1_tests SECTION [--fast]   (--fast: no Leiden, no logistic; for timing kNN only)
"""
import argparse
import os
import time

import h5py
import numpy as np
import pandas as pd

from src.dataset import stable_seed
from src.eval import p1

ROOT = p1.ROOT
EMB = ["full_mae:pooled", "full_mae:cls", "full_expr:pooled", "random_init0:pooled"]


def make_labels(section):
    folds = pd.read_parquet(os.path.join(ROOT, "results/folds", f"{section}.parquet"))
    f = folds[folds.in_embed].copy()
    with h5py.File(os.path.join(ROOT, "data/h5", f"{section}.h5"), "r") as h:
        area = h["meta/mask_area_um2"][:][f["row"].to_numpy()]
        dapi = h["meta/dapi_stretched"][:][f["row"].to_numpy()]
    rng = np.random.default_rng(stable_seed(0, "p1test", section))
    f["rand5"] = rng.integers(0, 5, len(f)).astype(str)
    f["rand20"] = rng.integers(0, 20, len(f)).astype(str)
    f["area3"] = pd.qcut(area, 3, labels=False).astype(str)
    f["dapi3"] = pd.qcut(dapi, 3, labels=False).astype(str)
    f["parity"] = ((f["bx"] + f["by"]) % 2).astype(str)
    return f[["row", "rand5", "rand20", "area3", "dapi3", "parity"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("section")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--labels", nargs="+", default=["rand5", "rand20", "area3", "dapi3", "parity"])
    ap.add_argument("--embeddings", nargs="+", default=EMB)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    out = os.path.join(ROOT, "results/p1_tests", a.section)
    labs = make_labels(a.section)
    t0 = time.time()
    data = p1.load_inputs(a.section, a.embeddings, labs, a.labels)
    p1.log(f"loaded {len(data['row'])} nuclei in {time.time() - t0:.0f}s")
    t0 = time.time()
    df, draws = p1.run_p1(data, do_cluster=not a.fast, do_logreg=not a.fast)
    p1.log(f"block-CV run: {time.time() - t0:.0f}s")
    tag = a.tag or ("block_fast" if a.fast else "block")
    p1.save(df, draws, out, tag)
    pairs = [p for p in [("full_mae:pooled", "full_expr:pooled"), ("random_init0:pooled", "full_mae:pooled"),
             ("random_init0:pooled", "full_expr:pooled")] if p[0] in a.embeddings and p[1] in a.embeddings]
    p1.paired_differences(draws, pairs, df).to_csv(os.path.join(out, f"{tag}_pairs.csv"), index=False)
    if "parity" not in a.labels:
        return
    # contrast: the spatial label under random cell-level folds (kNN only)
    rng = np.random.default_rng(stable_seed(0, "cellfolds", a.section))
    cf = rng.integers(0, 5, len(data["row"]))
    d2 = dict(data, labels={"parity": data["labels"]["parity"]})
    df2, dr2 = p1.run_p1(d2, do_cluster=False, do_logreg=False, fold_override=cf)
    p1.save(df2, dr2, out, tag + "_cellfolds")
    show = df[df.metric.isin(["balanced_accuracy", "accuracy"]) | df.method.isin(["silhouette", "leiden"])]
    print(show[["label", "embedding", "method", "metric", "value", "ci_lo", "ci_hi", "chance"]].to_string(index=False))
    print(df2[["label", "embedding", "method", "metric", "value", "ci_lo", "ci_hi", "chance"]].to_string(index=False))


if __name__ == "__main__":
    main()
