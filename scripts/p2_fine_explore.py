"""EXPLORATORY (student request 2026-12-07; not pre-registered, no decision rule): P2's per-gene "beyond cell type"
models with the FINE thin1 Leiden clusters (res 1.0) as the cell-type control instead of the broad lineages.

Same cells as the P2 study run (Unresolved lineages excluded), same x2 targets, folds, embeddings and code
(src/eval/p2.py: M0/M0s/M0d and M1/M2/M2s/M2d per embedding); no head, no M3, no null, no bootstrap.
Writes results/p2_fine_explore/<section>/{stats/, per_gene.csv, meta.json}. Resumable per predictor (stats cache).
Usage: .env/bin/python -m scripts.p2_fine_explore SECTION
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from scripts.p2_run import SPECS, make_types
from src.eval import p2
from src.eval.p1 import ROOT, log


def main(section):
    out = os.path.join(ROOT, "results/p2_fine_explore", section)
    os.makedirs(out, exist_ok=True)
    lab = make_types(section)
    keep = ~lab["lineage"].eq("Unresolved")
    types = lab.loc[keep, ["cell_id"]].assign(type=("f" + lab.loc[keep, "fine"].astype(str)).to_numpy())
    data = p2.load_p2_inputs(section, SPECS, types, head=False)
    X = data["X"]["features:handcrafted"]
    sd = X.std(0)
    data["X"]["features:handcrafted"] = ((X - X.mean(0)) / np.where(sd > 0, sd, 1)).astype(np.float32)
    # same analysed rows as the main P2 run?
    meta = np.load(os.path.join(ROOT, "results/p2", section, "meta.npz"), allow_pickle=True)
    # rows_digest hashes rows + type codes; rebuild the P2 digest with the P2 (lineage) codes of the same rows
    lin = lab.set_index("cell_id").loc[data["cell_id"], "lineage"].astype(str).to_numpy()
    codes = np.searchsorted(np.asarray(meta["type_names"]).astype(str), lin)
    same = bool(int(meta["n"]) == len(data["row"])
                and str(meta["digest"]) == p2.rows_digest({"row": data["row"], "type": codes}))
    cnt = np.bincount(data["type"])
    json.dump(dict(section=section, n=int(len(data["row"])), K_fine=int(len(data["type_names"])),
                   fine_sizes=sorted(cnt.tolist()), same_rows_as_p2=same, genes=int(len(data["genes"]))),
              open(os.path.join(out, "meta.json"), "w"), indent=1)
    log(f"{section}: n={len(data['row'])}, fine types={len(data['type_names'])}, same rows as P2: {same}")
    p2.compute_main(data, out, do_m3=False)
    sd_ = os.path.join(out, "stats")
    W = None
    res = {"gene": data["genes"], "detect_frac": data["detect_frac"]}
    for f in sorted(os.listdir(sd_)):
        if not f.endswith(".npz") or f == "ceiling.npz" or ".tmp" in f:
            continue
        ov = np.load(os.path.join(sd_, f))["ov"]
        W = np.ones((1, ov.shape[0])) if W is None else W
        res["R2__" + f[:-4]] = p2.r2_from(ov, W)[0]
    pd.DataFrame(res).to_csv(os.path.join(out, "per_gene.csv"), index=False)
    log("wrote per_gene.csv")


if __name__ == "__main__":
    main(sys.argv[1])
