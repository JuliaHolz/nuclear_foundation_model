"""Any encoder checkpoint -> embeddings for one section (brief: "Evaluation loads any encoder checkpoint and doesn't know
how it was trained").

Rows: the section's stored nuclei passing the load-time filters (configs/data.yaml), optionally a subset (--rows .npy of
stored row indices). No augmentation. Output .npz: row, cell_id, pooled [N,384] (mean of patch tokens), cls [N,384],
plus the encoder source.

Usage:
  .env/bin/python -m src.embed --section S --encoder results/runs/<run>/encoder.pt --out OUT.npz
  .env/bin/python -m src.embed --section S --random-init 0 --out OUT.npz      # untrained encoder, same init as training
"""
import argparse
import os

import h5py
import numpy as np
import torch
import yaml

from src.encoder import Encoder
from src.filters import keep_mask

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_encoder(path=None, random_init=None, device="cuda"):
    if path is not None:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        enc = Encoder()
        enc.load_state_dict(ck["state_dict"])
        src = f"{path} (run {ck.get('run')}, step {ck.get('step')}, heads {ck.get('heads')})"
    else:
        torch.manual_seed(random_init)  # same as src/train.py: torch.manual_seed(init_seed) then Encoder()
        enc = Encoder()
        src = f"random init seed {random_init}"
    return enc.to(device).eval(), src


@torch.no_grad()
def embed_rows(enc, h5path, rows, device="cuda", bs=1024):
    with h5py.File(h5path, "r") as f:
        order = np.argsort(rows)
        imgs = f["images/dapi"][np.sort(rows)][np.argsort(order)] if len(rows) < 50000 else f["images/dapi"][:][rows]
    pooled, cls = [], []
    for i in range(0, len(rows), bs):
        x = torch.from_numpy(imgs[i:i + bs]).to(device)[:, None].float() / 255.0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = enc(x)
        pooled.append(o["pooled"].float().cpu())
        cls.append(o["cls"].float().cpu())
    return torch.cat(pooled).numpy(), torch.cat(cls).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", required=True)
    ap.add_argument("--encoder")
    ap.add_argument("--random-init", type=int)
    ap.add_argument("--rows", help=".npy of stored row indices (default: all rows passing the filters)")
    ap.add_argument("--filters", default=os.path.join(ROOT, "configs/data.yaml"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--h5", help="h5 path (default data/h5/<section>.h5); used for the age side project's MERSCOPE crops")
    a = ap.parse_args()
    if (a.encoder is None) == (a.random_init is None):
        raise SystemExit("give exactly one of --encoder / --random-init")
    h5path = a.h5 or os.path.join(ROOT, "data/h5", f"{a.section}.h5")
    with h5py.File(h5path, "r") as f:
        keep = np.flatnonzero(keep_mask(f["meta"], yaml.safe_load(open(a.filters))))
        cell_id = f["meta/cell_id"][:]
    rows = np.load(a.rows) if a.rows else keep
    if not np.isin(rows, keep).all():
        raise SystemExit("some requested rows fail the load-time filters")
    enc, src = load_encoder(a.encoder, a.random_init)
    pooled, cls = embed_rows(enc, h5path, rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, row=rows, cell_id=cell_id[rows], pooled=pooled.astype(np.float32), cls=cls.astype(np.float32),
             source=src, section=a.section)
    print(f"{a.section}: {len(rows)} nuclei from {src} -> {a.out}")


if __name__ == "__main__":
    main()
