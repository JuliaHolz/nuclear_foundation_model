"""Reproduce the training runs' validation rows (src/dataset.py InMemoryData pass 1) for the section-identity check.

For each training section of results/runs/full_mae/config.yaml: rows passing the load-time filters (cap from the
config), then spatial_val_split(xy, val_frac, block_um, stable_seed(seed, "val", s)). The recomputed n_val and
val_blocks are checked against results/runs/full_mae/splits.json (identical for full_expr), and the job fails on any
mismatch. Outputs, under results/shortcuts/section_id/val_rows/: <section>.npz (row = stored h5 rows of the val
nuclei, block = 200 um val-block key per row), <section>_rows.npy (the rows alone, for src.embed --rows), and summary.csv (section, panel, n_val, n_val_blocks).

Usage: .env/bin/python -m scripts.val_rows
"""
import json
import os

import h5py
import numpy as np
import pandas as pd
import yaml

from src.dataset import spatial_val_split, stable_seed
from src.filters import keep_mask

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "results/runs/full_mae/config.yaml")))
    d = cfg["data"]
    splits = json.load(open(os.path.join(ROOT, "results/runs/full_mae/splits.json")))
    assert splits == json.load(open(os.path.join(ROOT, "results/runs/full_expr/splits.json")))
    panels = json.load(open(os.path.join(ROOT, "data/meta/panels.json")))
    sec_panel = {s: p for p, v in panels.items() for s in v["sections"]}
    fcfg = yaml.safe_load(open(os.path.join(ROOT, d["filters"])))
    out = os.path.join(ROOT, "results/shortcuts/section_id/val_rows")
    os.makedirs(out, exist_ok=True)
    rows = []
    for s in d["sections"]:
        with h5py.File(os.path.join(ROOT, "data/h5", f"{s}.h5"), "r") as f:
            keep = np.flatnonzero(keep_mask(f["meta"], fcfg))
            take = keep[:d["cap"]] if d["cap"] else keep
            xy = f["meta/centroid_um"][:][take]
        val, vb = spatial_val_split(xy, d["val_frac"], d["block_um"], stable_seed(cfg["seed"], "val", s))
        ref = splits[s]
        if not (int(val.sum()) == ref["n_val"] and len(take) == ref["n_pool"] and vb == ref["val_blocks"]):
            raise SystemExit(f"{s}: recomputed split does not match splits.json")
        b = np.floor(xy[val] / d["block_um"]).astype(np.int64)
        key = b[:, 0] * 1_000_003 + b[:, 1]
        np.savez(os.path.join(out, f"{s}.npz"), row=take[val], block=key)
        np.save(os.path.join(out, f"{s}_rows.npy"), take[val])  # for src.embed --rows
        rows.append(dict(section=s, panel=sec_panel[s], n_val=int(val.sum()), n_val_blocks=len(vb)))
        print(s, rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "summary.csv"), index=False)
    print("total val", df.n_val.sum())


if __name__ == "__main__":
    main()
