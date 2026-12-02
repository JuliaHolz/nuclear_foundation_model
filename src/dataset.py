"""In-memory training data: dict batches, uniform sampler over the capped pool, spatial-block validation, augmentation.

Batch layout (brief: "Structure for later extension"):
  {"inputs":  {"dapi": [B,1,H,W] float in [0,1]},
   "masks":   {"nucleus": [B,1,H,W] float {0,1}},
   "targets": {"expression": {"counts": [B,V], "mask": [B,V], "lib": [B], "panel": [B]}},
   "meta":    {"section": [B], "row": [B]}}

Expression uses one index space over both species: human vocabulary genes first, then mouse (data/meta/gene_vocab.json),
so human and mouse genes never share an embedding (brief: vocabularies stay separate). mask[b, g] = 1 iff gene g is in
the panel of cell b's section. lib = observed total counts over that panel's genes.

Pool: for each training section, the stored rows passing the load-time filters (configs/data.yaml), in stored (random)
order; the first `cap` of them. Validation: 2% of each section's pool, by spatial blocks (block_um square tiles of the
section, chosen at random until >= val_frac of the pool is covered), so neighbouring cells never straddle train/val.

Everything is preloaded into RAM (uint8 images, bit-packed masks, int32 counts in panel order) and batches are built by
indexing; augmentation (8 dihedral transforms: flips and 90-degree rotations, same transform for every image-like entry)
runs on the GPU.
"""
import hashlib
import json
import os

import h5py
import numpy as np
import torch
import yaml

from src.filters import keep_mask

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def stable_seed(*parts):
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


class Vocab:
    def __init__(self, meta_dir):
        v = json.load(open(os.path.join(meta_dir, "gene_vocab.json")))
        self.species = list(v)  # e.g. ["human", "mouse"]
        self.offset, names = {}, []
        for sp in self.species:
            self.offset[sp] = len(names)
            names += v[sp]
        self.names = names
        self.index = {(sp, g): self.offset[sp] + i for sp in self.species for i, g in enumerate(v[sp])}
        self.size = len(names)
        panels = json.load(open(os.path.join(meta_dir, "panels.json")))
        self.panel_ids = sorted(panels, key=lambda p: int(p[1:]))  # "P0".."Pk" -> 0..k
        self.panel_num = {p: i for i, p in enumerate(self.panel_ids)}
        self.panel_species = [panels[p]["species"] for p in self.panel_ids]
        self.panel_genes = {p: panels[p]["genes"] for p in self.panel_ids}
        self.section_panel = {s: p for p in self.panel_ids for s in panels[p]["sections"]}
        mask = np.zeros((len(self.panel_ids), self.size), bool)
        for p in self.panel_ids:
            sp = panels[p]["species"]
            mask[self.panel_num[p], [self.index[(sp, g)] for g in panels[p]["genes"]]] = True
        self.panel_mask = mask  # [P, V]


def spatial_val_split(xy_um, frac, block_um, seed):
    """Boolean val mask: random whole blocks of a block_um grid until >= frac of cells are covered."""
    b = np.floor(xy_um / block_um).astype(np.int64)
    key = b[:, 0] * 1_000_003 + b[:, 1]
    blocks, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(blocks))
    target, total, chosen = frac * len(xy_um), 0, []
    for i in order:
        if total >= target:
            break
        chosen.append(i)
        total += counts[i]
    val_blocks = np.zeros(len(blocks), bool)
    val_blocks[chosen] = True
    return val_blocks[inv], blocks[chosen].tolist()


class InMemoryData:
    def __init__(self, sections, cap, data_cfg_path, val_frac=0.02, block_um=200.0, seed=0, meta_dir=None, log=print):
        meta_dir = meta_dir or os.path.join(ROOT, "data/meta")
        self.vocab = Vocab(meta_dir)
        fcfg = yaml.safe_load(open(data_cfg_path))
        V = self.vocab.size
        gmax = max(len(g) for g in self.vocab.panel_genes.values())
        imgs, masks, counts, panel, sec_id, rows, is_val = [], [], [], [], [], [], []
        self.sections, self.splits, self.gene_idx = list(sections), {}, {}
        gene_idx = np.full((len(self.vocab.panel_ids), gmax), -1, np.int64)
        for si, s in enumerate(self.sections):
            pid = self.vocab.section_panel[s]
            pn = self.vocab.panel_num[pid]
            with h5py.File(os.path.join(ROOT, "data/h5", f"{s}.h5"), "r") as f:
                sp = f.attrs["species"]
                genes = [g.decode() for g in f["expr/genes"][:]]
                gi = np.array([self.vocab.index[(sp, g)] for g in genes])
                if gene_idx[pn, 0] == -1:
                    gene_idx[pn, :len(gi)] = gi
                elif not np.array_equal(gene_idx[pn, :len(gi)], gi):
                    raise ValueError(f"{s}: gene order differs from another section of panel {pid}")
                keep = np.flatnonzero(keep_mask(f["meta"], fcfg))  # increasing; stored rows are already in random order
                take = keep[:cap] if cap else keep  # "first N rows" that pass the filters
                im = f["images/dapi"][:][take]  # full read, then index (h5py fancy indexing is slow)
                mk = f["masks/nucleus"][:][take]
                ct = f["expr/counts_cell"][:][take]
                xy = f["meta/centroid_um"][:][take]
            val, val_blocks = spatial_val_split(xy, val_frac, block_um, stable_seed(seed, "val", s))
            self.splits[s] = dict(n_pool=int(len(take)), n_val=int(val.sum()), block_um=block_um, val_blocks=val_blocks)
            imgs.append(im)
            masks.append(np.packbits(mk.reshape(len(mk), -1).astype(bool), axis=1))
            cp = np.zeros((len(ct), gmax), np.int32)
            cp[:, : ct.shape[1]] = ct
            counts.append(cp)
            panel.append(np.full(len(im), pn, np.int64))
            sec_id.append(np.full(len(im), si, np.int64))
            rows.append(take)
            is_val.append(val)
            log(f"  {s}: panel {pid}, pool {len(take)}, val {int(val.sum())} ({val.mean():.1%})")
        self.images = np.concatenate(imgs)
        self.masks_packed = np.concatenate(masks)
        self.counts = np.concatenate(counts)
        self.panel = np.concatenate(panel)
        self.section = np.concatenate(sec_id)
        self.row = np.concatenate(rows)
        self.is_val = np.concatenate(is_val)
        self.train_idx = np.flatnonzero(~self.is_val)
        self.val_idx = np.flatnonzero(self.is_val)
        self.gene_idx = gene_idx
        self.H = self.images.shape[1]
        self.V = V
        log(f"  total pool {len(self.images)}: train {len(self.train_idx)}, val {len(self.val_idx)}; vocab {V}")

    def batch(self, idx, device):
        """Build a batch dict on `device` for row indices idx (numpy int array)."""
        idx = np.asarray(idx)
        B, H = len(idx), self.H
        img = torch.from_numpy(self.images[idx]).to(device, non_blocking=True)
        mk = np.unpackbits(self.masks_packed[idx], axis=1, count=H * H).reshape(B, H, H)
        mk = torch.from_numpy(mk).to(device, non_blocking=True)
        pn = torch.from_numpy(self.panel[idx]).to(device)
        gi = torch.from_numpy(self.gene_idx).to(device)[pn]  # [B, gmax], -1 = padding
        ct = torch.from_numpy(self.counts[idx]).to(device).float()
        valid = gi >= 0
        counts = torch.zeros(B, self.V, device=device)
        gmask = torch.zeros(B, self.V, device=device)
        b = torch.arange(B, device=device)[:, None].expand_as(gi)
        counts[b[valid], gi[valid]] = ct[valid]
        gmask[b[valid], gi[valid]] = 1.0
        return {"inputs": {"dapi": img[:, None].float() / 255.0},
                "masks": {"nucleus": mk[:, None].float()},
                "targets": {"expression": {"counts": counts, "mask": gmask, "lib": counts.sum(1), "panel": pn}},
                "meta": {"section": torch.from_numpy(self.section[idx]), "row": torch.from_numpy(self.row[idx])}}


def augment(batch, generator):
    """Same random dihedral transform (flip + k*90 degree rotation) for every image-like entry of each sample."""
    x = batch["inputs"]["dapi"]
    B = x.shape[0]
    t = torch.randint(0, 8, (B,), generator=generator, device="cpu").to(x.device)
    groups = [d for d in (batch["inputs"], batch["masks"])]
    for g in groups:
        for k, v in g.items():
            out = v.clone()
            for tr in range(8):
                sel = t == tr
                if not sel.any():
                    continue
                y = v[sel]
                if tr >= 4:
                    y = torch.flip(y, dims=(-1,))
                y = torch.rot90(y, k=tr % 4, dims=(-2, -1))
                out[sel] = y
            g[k] = out
    return batch


class EpochSampler:
    """Uniform sampling without replacement over train indices; permutation seeded by (seed, epoch) so a resumed run
    continues exactly where it stopped."""

    def __init__(self, idx, batch_size, seed):
        self.idx, self.bs, self.seed = np.asarray(idx), batch_size, seed
        self.epoch, self.pos = 0, 0
        self._perm = None

    def _make(self):
        rng = np.random.default_rng(stable_seed(self.seed, "epoch", self.epoch))
        self._perm = self.idx[rng.permutation(len(self.idx))]

    def next(self):
        if self._perm is None:
            self._make()
        if self.pos + self.bs > len(self._perm):  # drop the last partial batch
            self.epoch, self.pos = self.epoch + 1, 0
            self._make()
        out = self._perm[self.pos: self.pos + self.bs]
        self.pos += self.bs
        return out

    def state(self):
        return {"epoch": self.epoch, "pos": self.pos}

    def load(self, st):
        self.epoch, self.pos, self._perm = st["epoch"], st["pos"], None
        self._make()
