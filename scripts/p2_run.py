"""P2 study run (expression beyond cell type) on one held-out section, with the reviewed thin1 labels.

Design: src/eval/p2.py docstring and the [Student] P2 decisions in LOG.md (2026-12-04 count splitting; 2026-12-07 Q1-Q8).
Labels: results/labels/<section>/thin1/{labels.parquet, proposed_names.csv}; P2 type = the reviewed broad lineage
(`coarse_proposed`) of each fine cluster clustered on x1. Unresolved cells are excluded (student, 2026-12-07); counts in
results/p2/<section>/excluded.csv. Only nuclei with every embedding, the head prediction and handcrafted features
(i.e. embedded nuclei) are analysed.
Rows (Q5): MAE pooled, expression pooled, random-init pooled, handcrafted features (z-scored per column over the
analysed nuclei, as scripts/p1_run.py), and the head. The null runs for the four embedding rows.

Stages (each resumable; outputs under results/p2/<section>/):
  main     SECTION                       ceiling, M0*, head rows, M1/M2/M2s/M2d/M3 per embedding (stats/ cache)
  null     SECTION --spec S [--n-null]   within-type shuffles in batches of 10 (null/ cache)
  combine  SECTION [--n-null]            bootstrap, null p + BH, inclusion + sensitivity, Q6, verdict.csv
  collect                                results/p2/verdict.csv over the sections that have one
Every stage rebuilds the same analysed row set and checks it against meta.npz (written by main).

Usage: .env/bin/python -m scripts.p2_run {main,null,combine,collect} [SECTION] [--spec S] [--n-null 200]
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from src.eval import p2
from src.eval.p1 import ROOT, log

SPECS = ["full_mae:pooled", "full_expr:pooled", "random_init0:pooled", "features:handcrafted"]
RULE_PAIR = ("full_mae:pooled", "full_expr:pooled")  # (A, B)
PAIRS = [RULE_PAIR,
         ("random_init0:pooled", "full_mae:pooled"), ("random_init0:pooled", "full_expr:pooled"),
         ("features:handcrafted", "full_mae:pooled"), ("features:handcrafted", "full_expr:pooled"),
         ("full_expr:pooled", "head")]  # the head's calibrated rows vs the ridge on B's embedding
SECTIONS = ["Human_heart_nondis_xenium", "Mouse_brain_coronal_xenium_57", "Human_tonsil_xenium_2",
            "Human_breast_idc_xenium_rep2"]


def make_types(section):
    d = os.path.join(ROOT, "results/labels", section, "thin1")
    lab = pd.read_parquet(os.path.join(d, "labels.parquet"))
    names = pd.read_csv(os.path.join(d, "proposed_names.csv")).set_index("fine_cluster")
    lab["lineage"] = lab["fine"].map(names["coarse_proposed"])
    if lab["lineage"].isna().any():
        raise ValueError("fine cluster without a reviewed name")
    return lab


def prepare(section, out, write=False, target="cell"):
    lab = make_types(section)
    folds = pd.read_parquet(os.path.join(ROOT, "results/folds", f"{section}.parquet"))
    emb_ids = set(folds.loc[folds.in_embed, "cell_id"])
    lab["in_embed"] = lab.cell_id.isin(emb_ids)
    unres = lab["lineage"].eq("Unresolved")
    if write:
        ex = lab.groupby(["lineage", "in_embed"]).size().unstack(fill_value=0).reset_index()
        ex["excluded_from_p2"] = ex["lineage"].eq("Unresolved")
        ex.to_csv(os.path.join(out, "excluded.csv"), index=False)
    types = lab.loc[~unres, ["cell_id"]].assign(type=lab.loc[~unres, "lineage"].to_numpy())
    data = p2.load_p2_inputs(section, SPECS, types, target=target)
    X = data["X"]["features:handcrafted"]
    sd = X.std(0)
    data["X"]["features:handcrafted"] = ((X - X.mean(0)) / np.where(sd > 0, sd, 1)).astype(np.float32)
    data["pairs"] = PAIRS
    log(f"x1 total == 0 (depth covariate log1p(0) = 0) for {int((data['depth'] == 0).sum())} analysed nuclei")
    extra = dict(n_unresolved_all=int(unres.sum()), n_unresolved_embedded=int((unres & lab.in_embed).sum()))
    return data, extra


def _gpu_or_cpu(fn):
    """Run a stage on the GPU; on CUDA out-of-memory (any GPU type may be allocated) rerun it on the CPU. The stage
    resumes from its cache, and all maths is float64 on either device, so only the speed changes."""
    import torch
    if not torch.cuda.is_available():
        return fn("cpu")
    log(f"GPU {torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB")
    try:
        return fn("cuda")
    except torch.OutOfMemoryError as e:
        log(f"CUDA out of memory ({str(e).splitlines()[0]}); continuing on the CPU from the cache")
        torch.cuda.empty_cache()
        return fn("cpu")


def check_meta(data, out):
    meta = np.load(os.path.join(out, "meta.npz"), allow_pickle=True)
    if str(meta["digest"]) != p2.rows_digest(data):
        raise SystemExit("analysed rows/types differ from meta.npz (written by the main stage); refusing to continue")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["main", "null", "combine", "collect"])
    ap.add_argument("section", nargs="?")
    ap.add_argument("--spec")
    ap.add_argument("--n-null", type=int, default=200)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--target", choices=["cell", "nucleus"], default="cell",
                    help="nucleus = ROBUSTNESS run on nucleus-only x2 (PLAN.md); default out-root results/p2_nucleus")
    ap.add_argument("--out-root", default=None)
    a = ap.parse_args()
    a.out_root = a.out_root or os.path.join(ROOT, "results/p2" if a.target == "cell" else "results/p2_nucleus")
    if a.stage == "collect":
        vs = [pd.read_csv(os.path.join(a.out_root, s, "verdict.csv")) for s in SECTIONS
              if os.path.exists(os.path.join(a.out_root, s, "verdict.csv"))]
        v = pd.concat(vs, ignore_index=True)
        v.to_csv(os.path.join(a.out_root, "verdict.csv"), index=False)
        log(f"collected {len(v)} sections; P2 supported in all four: "
            f"{bool(len(v) == 4 and v['p2_rule_holds'].all())}")
        return
    sec = a.section
    out = os.path.join(a.out_root, sec)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    if a.stage == "combine":
        dig = str(np.load(os.path.join(out, "meta.npz"), allow_pickle=True)["digest"])
        for spec in SPECS:
            f = os.path.join(out, "null", f"digest__{p2.tag_of(spec)}.txt")
            if not os.path.exists(f) or open(f).read().strip() != dig:
                raise SystemExit(f"null rows for {spec} missing or differ from meta.npz")
        v = p2.combine(out, a.n_null, PAIRS, RULE_PAIR, a.n_boot)
        log(f"combined: {v}")
        return
    data, extra = prepare(sec, out, write=a.stage == "main", target=a.target)
    if data.get("nuc_stats"):
        extra = dict(extra, **{"nuc_" + k: v for k, v in data["nuc_stats"].items()})
    log(f"{sec}: {len(data['row'])} nuclei, K={len(data['type_names'])} {list(data['type_names'])}, "
        f"{len(data['genes'])} detected genes; loaded in {time.time() - t0:.0f}s")
    if a.stage == "main":
        if os.path.exists(os.path.join(out, "meta.npz")):
            check_meta(data, out)
        else:
            p2.save_meta(data, out, extra)
        _gpu_or_cpu(lambda dev: p2.compute_main(data, out, device=dev))
        log(f"main done in {time.time() - t0:.0f}s")
    else:
        if a.spec not in SPECS:
            raise SystemExit(f"--spec must be one of {SPECS}")
        if os.path.exists(os.path.join(out, "meta.npz")):
            check_meta(data, out)
        os.makedirs(os.path.join(out, "null"), exist_ok=True)
        with open(os.path.join(out, "null", f"digest__{p2.tag_of(a.spec)}.txt"), "w") as fh:
            fh.write(p2.rows_digest(data))
        _gpu_or_cpu(lambda dev: p2.null_batches(data, a.spec, out, a.n_null, batch=a.batch, device=dev))
        log(f"null {a.spec} done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
