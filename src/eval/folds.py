"""Spatial-block 5-fold CV folds for the held-out sections (brief: Evaluation -> "Splits within a held-out section").

Rule (LOG.md, fixed before computing): 500 um square blocks over meta/centroid_um of every stored nucleus; non-empty
blocks are permuted with rng(stable_seed(0, "folds", section)) and assigned in that order, each to the fold with the
fewest filter-passing nuclei so far (ties -> lowest fold index).

Output: results/folds/<section>.parquet with row (h5 row), cell_id, x_um, y_um, block (int id), bx, by, fold,
in_embed (passes the load-time filters = present in results/embed/<section>/*.npz).

Usage: .env/bin/python -m src.eval.folds [SECTION ...]   (default: the 4 held-out sections)
"""
import os
import sys

import h5py
import numpy as np
import pandas as pd
import yaml

from src.dataset import stable_seed
from src.filters import keep_mask

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HELDOUT = ["Human_heart_nondis_xenium", "Mouse_brain_coronal_xenium_57", "Human_tonsil_xenium_2",
           "Human_breast_idc_xenium_rep2"]
BLOCK_UM, N_FOLDS = 500.0, 5


def make_folds(section, block_um=BLOCK_UM, n_folds=N_FOLDS):
    fcfg = yaml.safe_load(open(os.path.join(ROOT, "configs/data.yaml")))
    with h5py.File(os.path.join(ROOT, "data/h5", f"{section}.h5"), "r") as f:
        xy = f["meta/centroid_um"][:].astype(np.float64)
        cid = np.array([c.decode() for c in f["meta/cell_id"][:]])
        keep = keep_mask(f["meta"], fcfg)
    bxy = np.floor(xy / block_um).astype(np.int64)
    blocks, block = np.unique(bxy, axis=0, return_inverse=True)
    block = block.ravel()
    n_keep = np.bincount(block, weights=keep.astype(float), minlength=len(blocks))
    rng = np.random.default_rng(stable_seed(0, "folds", section))
    order = rng.permutation(len(blocks))
    load = np.zeros(n_folds)
    bfold = np.empty(len(blocks), np.int64)
    for b in order:
        k = int(np.argmin(load))  # argmin returns the lowest index on ties
        bfold[b] = k
        load[k] += n_keep[b]
    return pd.DataFrame({"row": np.arange(len(xy)), "cell_id": cid, "x_um": xy[:, 0], "y_um": xy[:, 1],
                         "block": block, "bx": bxy[:, 0], "by": bxy[:, 1], "fold": bfold[block], "in_embed": keep})


def main():
    secs = sys.argv[1:] or HELDOUT
    os.makedirs(os.path.join(ROOT, "results/folds"), exist_ok=True)
    for s in secs:
        df = make_folds(s)
        df.to_parquet(os.path.join(ROOT, "results/folds", f"{s}.parquet"), index=False)
        e = df[df.in_embed]
        nb = e.groupby("fold")["block"].nunique()
        print(f"{s}: {df.block.nunique()} blocks ({e.block.nunique()} with embedded nuclei); "
              f"embedded nuclei per fold {e.fold.value_counts().sort_index().tolist()}; blocks per fold {nb.tolist()}")


if __name__ == "__main__":
    main()
