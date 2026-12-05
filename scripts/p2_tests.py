"""P2 pipeline tests on NON-STUDY labels only (the real P2 types await the student's annotation review).

  --test random  : types = K random labels (seeded). Expect M0 and M3 R^2 ~ 0, null dR2 ~ 0, within-type r ~ overall r,
                   0 < ceiling <= 1 for expressed genes.
  --test planted : random types plus synthetic genes appended to the real counts before thinning. For gene g and cell i
                   of type t: lambda_ig = depth_i * base_g * exp(beta_tg + gamma_g * u_i), counts ~ Poisson(lambda),
                   u_i = PC1 of the standardised full_mae pooled embedding, z-scored within type. gamma in
                   {0, 0.1, 0.2, 0.4, 0.8} (4 genes each). Oracle predictor = log(lambda) (within type: gamma * u).
                   Expect: oracle within-type r ~ ceiling (validates the ceiling); M1(full_mae) recovers the planted
                   genes as gamma grows; dR2 null rejects for large gamma, not for gamma = 0.

Usage: .env/bin/python -m scripts.p2_tests SECTION --test {random,planted} [--n-null 20] [--k 6] [--tag TAG]
Outputs: results/p2_tests/<section>/<tag>/ (summary.csv, pairs.csv, per_gene.csv, per_type_gene.csv, timing.json).
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.dataset import stable_seed
from src.eval import p2
from src.eval.p1 import ROOT, load_embedding, log

EMB = ["full_mae:pooled", "full_expr:pooled", "random_init0:pooled"]
GAMMAS = [0.0, 0.1, 0.2, 0.4, 0.8]


def random_types(cell_ids, k, section, tag):
    rng = np.random.default_rng(stable_seed(0, "p2test_types", section, tag))
    return pd.DataFrame({"cell_id": cell_ids, "type": [f"T{i}" for i in rng.integers(0, k, len(cell_ids))]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("section")
    ap.add_argument("--test", choices=["random", "planted"], required=True)
    ap.add_argument("--n-null", type=int, default=20)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--no-m3", action="store_true")
    ap.add_argument("--tag")
    a = ap.parse_args()
    tag = a.tag or a.test
    out = os.path.join(ROOT, "results/p2_tests", a.section, tag)
    os.makedirs(out, exist_ok=True)
    t_all = time.time()
    cell_ids, genes, X = p2.load_counts(a.section)
    types = random_types(cell_ids, a.k, a.section, tag)
    extra, planted = None, None
    if a.test == "planted":
        rows, Z = load_embedding(a.section, "full_mae:pooled")
        folds = pd.read_parquet(os.path.join(ROOT, "results/folds", f"{a.section}.parquet"))[["row", "cell_id"]]
        cid_row = pd.Series(folds["row"].to_numpy(), index=folds["cell_id"].to_numpy())
        r_of_cell = cid_row.reindex(cell_ids).to_numpy()
        zpos = pd.Series(np.arange(len(rows)), index=rows)
        has = np.isfinite(r_of_cell) & np.isin(np.nan_to_num(r_of_cell, nan=-1), rows)
        Zs = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1)
        _, _, Vt = np.linalg.svd(Zs[np.random.default_rng(0).choice(len(Zs), min(50000, len(Zs)), replace=False)],
                                 full_matrices=False)
        pc1 = Zs @ Vt[0]
        u = np.zeros(len(cell_ids))
        u[has] = pc1[zpos.loc[r_of_cell[has].astype(int)].to_numpy()]
        t = types.set_index("cell_id").loc[cell_ids, "type"].to_numpy()
        for k in np.unique(t):  # z-score within type
            m = (t == k) & has
            u[m] = (u[m] - u[m].mean()) / u[m].std()
        rng = np.random.default_rng(stable_seed(0, "p2test_planted", a.section))
        tot = np.asarray(X.sum(1)).ravel()
        depth = tot / np.median(tot)
        tk = pd.factorize(t, sort=True)[0]
        gam = np.repeat(GAMMAS, 4)
        beta = rng.normal(0, 0.5, (tk.max() + 1, len(gam)))
        base = 2.0
        loglam = np.log(depth)[:, None] + np.log(base) + beta[tk] + gam[None] * u[:, None]
        C = rng.poisson(np.exp(loglam))
        pg = np.array([f"PLANT_g{g:.1f}_{i}" for g in GAMMAS for i in range(4)])
        X = sp.hstack([X, sp.csr_matrix(C.astype(np.float32))]).tocsr()
        genes = np.concatenate([genes, pg])
        planted = dict(names=pg, gamma=gam, loglam=loglam, has=has)
        log(f"planted {len(pg)} genes; mean count {C.mean():.2f}; cells with an embedding {has.mean():.3f}")
    t0 = time.time()
    data = p2.load_p2_inputs(a.section, EMB, types, counts=(cell_ids, genes, X))
    data["pairs"] = [("full_mae:pooled", "full_expr:pooled"), ("random_init0:pooled", "full_mae:pooled"),
                     ("random_init0:pooled", "full_expr:pooled")]
    t_load = time.time() - t0
    log(f"loaded {len(data['row'])} nuclei, {len(data['genes'])} detected genes, K={len(data['type_names'])} "
        f"in {t_load:.0f}s")
    if planted is not None:
        pos = pd.Series(np.arange(len(cell_ids)), index=cell_ids).loc[data["cell_id"]].to_numpy()
        orc = np.zeros_like(data["Y"])
        gl = list(data["genes"])
        for j, g in enumerate(planted["names"]):
            if g in gl:
                orc[:, gl.index(g)] = planted["loglam"][pos, j]
        extra = {"oracle": orc}
    t0 = time.time()
    p2.run_p2(data, out, n_boot=a.n_boot, n_null=a.n_null, do_m3=not a.no_m3, extra_predictors=extra)
    timing = dict(section=a.section, test=a.test, n=int(len(data["row"])), G=int(len(data["genes"])),
                  load_s=round(t_load), run_s=round(time.time() - t0), total_s=round(time.time() - t_all),
                  n_null=a.n_null, n_boot=a.n_boot, m3=not a.no_m3)
    json.dump(timing, open(os.path.join(out, "timing.json"), "w"), indent=1)
    log(f"done: {timing}")


if __name__ == "__main__":
    main()
