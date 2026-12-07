"""P1 study run (cell-type separation) on one held-out section, with the reviewed labels.

Labels: results/labels/<section>/all/{labels.parquet, proposed_names.csv} (P1 all-gene labels; the student completed the
annotation review 2026-12-07 and accepted the proposed names, with breast cluster 0 renamed Myeloid -> Immune).
  coarse = the reviewed lineage of each fine cluster; fine = the fine cluster.
  Cells whose lineage is Unresolved are excluded at both levels (student, 2026-12-07); their counts are written to
  results/p1/<section>/excluded.csv.
Embeddings (PLAN.md, Evaluation -> Embeddings compared): MAE pooled + CLS, expression pooled, random-init pooled,
handcrafted features, CellProfiler features (student addition). Feature tables are z-scored per column over the
section (no label information) because cosine kNN is not scale-invariant per dimension; embeddings are used as is,
exactly as in the tests (scripts/p1_tests.py).
Null (brief rule 7): labels permuted across cells (seeded; class frequencies kept), on MAE and expression pooled.

Resumable: each embedding (and each null) writes its own parts/<name>_{metrics.csv,bootstrap.npz}; existing parts are
skipped. All parts share one row set and one set of bootstrap weights (run_p1 seeds them from the block list), so paired
differences between parts are valid. The final combine writes metrics.csv, pairs.csv, excluded.csv.

Usage: .env/bin/python -m scripts.p1_run SECTION
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from src.dataset import stable_seed
from src.eval import p1

ROOT = p1.ROOT
SPECS = ["full_mae:pooled", "full_mae:cls", "full_expr:pooled", "random_init0:pooled",
         "features:handcrafted", "features:cellprofiler"]
NULL_SPECS = ["full_mae:pooled", "full_expr:pooled"]
PAIRS = [("full_mae:pooled", "full_expr:pooled"),        # primary: B - A
         ("full_mae:cls", "full_expr:pooled"),
         ("full_mae:pooled", "full_mae:cls"),
         ("random_init0:pooled", "full_mae:pooled"), ("random_init0:pooled", "full_expr:pooled"),
         ("features:handcrafted", "full_mae:pooled"), ("features:handcrafted", "full_expr:pooled"),
         ("features:cellprofiler", "full_mae:pooled"), ("features:cellprofiler", "full_expr:pooled"),
         ("features:handcrafted", "features:cellprofiler")]


def make_labels(section):
    d = os.path.join(ROOT, "results/labels", section, "all")
    lab = pd.read_parquet(os.path.join(d, "labels.parquet"))
    names = pd.read_csv(os.path.join(d, "proposed_names.csv")).set_index("fine_cluster")
    lab["lineage"] = lab["fine"].map(names["coarse_proposed"])
    lab["fine_name"] = lab["fine"].map(names["fine_proposed"])
    if lab["lineage"].isna().any():
        raise ValueError("fine cluster without a reviewed name")
    return lab


def safe(spec):
    return spec.replace(":", "__")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("section")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    sec = a.section
    out = os.path.join(ROOT, "results/p1", sec)
    parts = os.path.join(out, "parts")
    os.makedirs(parts, exist_ok=True)

    lab = make_labels(sec)
    folds = pd.read_parquet(os.path.join(ROOT, "results/folds", f"{sec}.parquet"))
    emb_ids = set(folds.loc[folds.in_embed, "cell_id"])
    ex = (lab.assign(in_embed=lab.cell_id.isin(emb_ids))
             .groupby(["lineage", "in_embed"]).size().unstack(fill_value=0).reset_index())
    ex["excluded_from_p1"] = ex["lineage"].eq("Unresolved")
    ex.to_csv(os.path.join(out, "excluded.csv"), index=False)
    keep = lab[~lab["lineage"].eq("Unresolved")].copy()
    keep["coarse"] = keep["lineage"]
    keep["fine"] = keep["fine_name"]
    p1.log(f"{sec}: {len(lab)} labelled cells, {(~lab.lineage.eq('Unresolved')).sum()} resolved")

    t0 = time.time()
    data = p1.load_inputs(sec, SPECS, keep[["cell_id", "coarse", "fine"]], ["coarse", "fine"])
    for spec in SPECS:
        if spec.startswith("features:"):
            X = data["X"][spec]
            sd = X.std(0)
            data["X"][spec] = ((X - X.mean(0)) / np.where(sd > 0, sd, 1)).astype(np.float32)
    p1.log(f"loaded {len(data['row'])} nuclei x {len(SPECS)} embeddings in {time.time() - t0:.0f}s; "
           f"coarse K={len(data['labels']['coarse'][1])}, fine K={len(data['labels']['fine'][1])}")
    pd.Series(data["row"]).to_frame("row").to_parquet(os.path.join(out, "rows.parquet"), index=False)

    jobs = [(safe(s), s, False) for s in SPECS] + [("null__" + safe(s), s, True) for s in NULL_SPECS]
    for name, spec, is_null in jobs:
        if os.path.exists(os.path.join(parts, f"{name}_bootstrap.npz")):  # p1.save writes this file last
            p1.log(f"skip {name} (done)")
            continue
        d = dict(data, X={spec: data["X"][spec]})
        if is_null:
            rng = np.random.default_rng(stable_seed(0, "p1null", sec))
            perm = rng.permutation(len(data["row"]))
            d["labels"] = {c: (y[perm], n) for c, (y, n) in data["labels"].items()}
        t0 = time.time()
        df, draws = p1.run_p1(d, n_boot=a.n_boot, do_cluster=not is_null)
        if is_null:
            df["embedding"] = "null:" + spec
            draws = {(c, "null:" + s, m, k): v for (c, s, m, k), v in draws.items()}
        p1.save(df, draws, parts, name)
        p1.log(f"{name}: {time.time() - t0:.0f}s")

    # combine
    mets, draws = [], {}
    for name, _, _ in jobs:
        mets.append(pd.read_csv(os.path.join(parts, f"{name}_metrics.csv")))
        z = np.load(os.path.join(parts, f"{name}_bootstrap.npz"))
        for k, v in zip(z["keys"], z["draws"]):
            draws[tuple(str(k).split("|"))] = v
    met = pd.concat(mets, ignore_index=True)
    met.to_csv(os.path.join(out, "metrics.csv"), index=False)
    pairs = p1.paired_differences(draws, PAIRS, met)
    pairs.to_csv(os.path.join(out, "pairs.csv"), index=False)
    p1.log("combined -> metrics.csv, pairs.csv")


if __name__ == "__main__":
    main()
