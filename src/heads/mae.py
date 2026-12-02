"""Model A head: masked autoencoder decoder (He et al. 2022; brief: Models / Model A).

- encoder_kwargs: 75% of the 196 patches masked uniformly at random per sample; the encoder sees the other 49.
- Decoder: linear 384 -> 256, mask tokens for hidden patches, fixed 2D sin-cos position embedding, 4 transformer blocks
  (width 256, 8 heads), linear -> 8 x 8 pixels per patch.
- Loss: MSE on masked patches that contain at least one nucleus pixel (the dilated nucleus mask); the target is the stored,
  section-normalised pixels with NO per-patch normalisation (it would erase absolute intensity). Per sample: mean over its
  masked foreground patches; a sample with none is invalid.
"""
import numpy as np
import torch
import torch.nn as nn
from timm.models.vision_transformer import Block


def sincos_2d(grid, dim):
    """Fixed 2D sin-cos position embedding [grid*grid, dim] (as in MAE)."""
    y, x = np.meshgrid(np.arange(grid, dtype=np.float64), np.arange(grid, dtype=np.float64), indexing="ij")
    d = dim // 4
    omega = 1.0 / 10000 ** (np.arange(d) / d)
    out = []
    for pos in (x.ravel(), y.ravel()):
        a = np.outer(pos, omega)
        out += [np.sin(a), np.cos(a)]
    return torch.tensor(np.concatenate(out, 1), dtype=torch.float32)


def patchify(x, p):
    """[B,1,H,W] -> [B, N, p*p]"""
    B, C, H, W = x.shape
    g = H // p
    return x.reshape(B, C, g, p, g, p).permute(0, 2, 4, 3, 5, 1).reshape(B, g * g, p * p * C)


class MAEHead(nn.Module):
    needs_mask = True

    def __init__(self, enc_dim=384, num_patches=196, patch_size=8, dec_dim=256, depth=4, heads=8, mask_ratio=0.75):
        super().__init__()
        self.N, self.p, self.ratio = num_patches, patch_size, mask_ratio
        self.n_keep = int(round(num_patches * (1 - mask_ratio)))
        self.embed = nn.Linear(enc_dim, dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
        self.register_buffer("pos", sincos_2d(int(num_patches ** 0.5), dec_dim)[None], persistent=False)
        self.blocks = nn.Sequential(*[Block(dec_dim, heads, mlp_ratio=4.0, qkv_bias=True) for _ in range(depth)])
        self.norm = nn.LayerNorm(dec_dim)
        self.pred = nn.Linear(dec_dim, patch_size * patch_size)
        nn.init.normal_(self.mask_token, std=0.02)

    def encoder_kwargs(self, batch, generator=None):
        B = batch["inputs"]["dapi"].shape[0]
        dev = batch["inputs"]["dapi"].device
        noise = torch.rand(B, self.N, generator=generator, device="cpu").to(dev)
        order = noise.argsort(1)
        keep = order[:, : self.n_keep]
        batch.setdefault("_mae", {})["keep_idx"] = keep
        return {"keep_idx": keep}

    def forward(self, enc_out, batch):
        keep = batch["_mae"]["keep_idx"]
        t = self.embed(enc_out["tokens"])  # [B, n_keep, d]
        B, _, d = t.shape
        full = self.mask_token.expand(B, self.N, d).clone()
        full.scatter_(1, keep[..., None].expand(-1, -1, d), t.to(full.dtype))
        h = self.blocks(full + self.pos)
        return self.pred(self.norm(h))  # [B, N, p*p]

    def loss(self, pred, batch):
        target = patchify(batch["inputs"]["dapi"], self.p)
        fg = patchify(batch["masks"]["nucleus"], self.p).amax(-1) > 0  # patch has >= 1 nucleus pixel
        hidden = torch.ones(fg.shape, dtype=torch.bool, device=fg.device)
        hidden.scatter_(1, batch["_mae"]["keep_idx"], False)
        w = (fg & hidden).float()
        per_patch = ((pred.float() - target) ** 2).mean(-1)
        n = w.sum(1)
        per_sample = (per_patch * w).sum(1) / n.clamp(min=1)
        return per_sample, n > 0
