"""P3 study run on one held-out section (src/eval/p3.py; design: LOG.md "2026-12-07 [Student] P3 and section-identity
design").

Embeddings: MAE pooled, MAE CLS, expression pooled, random-init pooled. Targets: all handcrafted features (primary:
intensity_integrated, glcm_contrast_d1; area_native_um2 alongside). Variants: overall, within coarse type (primary
within-type), within fine type (supplementary). Labels: P1 all-gene reviewed names, Unresolved excluded.

Resumable: each embedding writes parts/<spec>_{metrics.csv,bootstrap.npz} (npz last) and is skipped when present.
Combine: metrics.csv, pairs.csv, verdict.csv.
P3 rule (PLAN.md): A's R^2 exceeds B's for integrated intensity and for GLCM contrast (d = 1), CIs excluding 0.
verdict.csv evaluates it per section on the overall probe (the rule's probe) and, as a supplementary row, within
coarse type.

Usage: .env/bin/python -m scripts.p3_run SECTION
"""
import argparse
import os

import numpy as np
import pandas as pd

from scripts.p1_run import make_labels
from src.eval import p1, p3

ROOT = p1.ROOT
SPECS = ["full_mae:pooled", "full_mae:cls", "full_expr:pooled", "random_init0:pooled"]
A, B = "full_mae:pooled", "full_expr:pooled"
PAIRS = [(A, B), ("full_mae:cls", B), (A, "full_mae:cls"), ("random_init0:pooled", A), ("random_init0:pooled", B)]


def safe(s):
    return s.replace(":", "__")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("section")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out-root", default=os.path.join(ROOT, "results/p3"))
    a = ap.parse_args()
    sec = a.section
    out = os.path.join(a.out_root, sec)
    parts = os.path.join(out, "parts")
    os.makedirs(parts, exist_ok=True)

    lab = make_labels(sec)
    keep = lab[~lab["lineage"].eq("Unresolved")].copy()
    keep["coarse"] = keep["lineage"]
    keep["fine"] = keep["fine_name"]
    data = p1.load_inputs(sec, SPECS, keep[["cell_id", "coarse", "fine"]], ["coarse", "fine"])
    feats = pd.read_parquet(os.path.join(ROOT, "results/features", sec, "handcrafted.parquet"))
    targets = [c for c in feats.columns if c not in ("row", "cell_id")]
    Y = feats.set_index("row").loc[data["row"], targets].to_numpy(np.float64)
    if not np.isfinite(Y).all():
        raise ValueError("non-finite target")
    types = {lvl: data["labels"][lvl][1][data["labels"][lvl][0]] for lvl in ("coarse", "fine")}
    p3.log(f"{sec}: {len(data['row'])} nuclei, {len(targets)} targets, coarse K={len(np.unique(types['coarse']))}, "
           f"fine K={len(np.unique(types['fine']))}")

    for spec in SPECS:
        name = safe(spec)
        if os.path.exists(os.path.join(parts, f"{name}_bootstrap.npz")):
            p3.log(f"skip {name}")
            continue
        df, draws = p3.run_p3(dict(data, X={spec: data["X"][spec]}), targets, Y, types, n_boot=a.n_boot)
        df.to_csv(os.path.join(parts, f"{name}_metrics.csv"), index=False)
        np.savez_compressed(os.path.join(parts, f"{name}_bootstrap.npz"), keys=np.array(["|".join(k) for k in draws]),
                            draws=np.stack(list(draws.values())))

    mets, draws = [], {}
    for spec in SPECS:
        name = safe(spec)
        mets.append(pd.read_csv(os.path.join(parts, f"{name}_metrics.csv")))
        z = np.load(os.path.join(parts, f"{name}_bootstrap.npz"))
        for k, v in zip(z["keys"], z["draws"]):
            draws[tuple(str(k).split("|"))] = v
    met = pd.concat(mets, ignore_index=True)
    met.to_csv(os.path.join(out, "metrics.csv"), index=False)
    pairs = p3.paired(draws, met, PAIRS)
    pairs.to_csv(os.path.join(out, "pairs.csv"), index=False)

    # P3 rule: A - B > 0 with CI excluding 0, for both primary targets. pairs holds b - a for (A, B) = B - A.
    ver = []
    for var in ("overall", "within_coarse"):
        row = dict(section=sec, variant=var, role="rule" if var == "overall" else "supplementary")
        ok = True
        for tg in p3.PRIMARY:
            r = pairs.query("variant == @var and target == @tg and a == @A and b == @B").iloc[0]
            a_minus_b, lo, hi = -r["diff"], -r["ci_hi"], -r["ci_lo"]
            row.update({f"{tg}_A_minus_B": a_minus_b, f"{tg}_ci_lo": lo, f"{tg}_ci_hi": hi})
            ok &= bool(lo > 0)
        row["A_beats_B_on_both"] = ok
        ver.append(row)
    pd.DataFrame(ver).to_csv(os.path.join(out, "verdict.csv"), index=False)
    p3.log("combined -> metrics.csv, pairs.csv, verdict.csv")


if __name__ == "__main__":
    main()
