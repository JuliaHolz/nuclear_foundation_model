"""Heads live in an nn.ModuleDict. Each implements encoder_kwargs(batch, generator) -> kwargs for the encoder,
forward(enc_out, batch) and loss(pred, batch) -> (per_sample_loss [B], valid [B])."""
import hashlib

import torch
import torch.nn as nn


def build_heads(names, vocab_size, n_panels, enc_dim, num_patches, patch_size, seed):
    """Built in config order, each from its own seed derived from (seed, head name), so a head starts identical in every
    model that uses it (e.g. model A's MAE decoder = the combined model's MAE decoder)."""
    heads = nn.ModuleDict()
    for name in names:
        torch.manual_seed(int(hashlib.sha256(f"{seed}:head:{name}".encode()).hexdigest()[:8], 16))
        if name == "mae":
            from src.heads.mae import MAEHead
            heads[name] = MAEHead(enc_dim=enc_dim, num_patches=num_patches, patch_size=patch_size)
        elif name == "expression":
            from src.heads.expression import ExpressionHead
            heads[name] = ExpressionHead(vocab_size, n_panels, enc_dim=enc_dim)
        else:
            raise ValueError(f"unknown head {name}")
    return heads
