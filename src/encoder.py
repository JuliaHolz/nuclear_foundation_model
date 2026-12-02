"""Shared encoder: ViT-S/8 for 1-channel 112 x 112 crops (brief: Models / Shared encoder).

12 layers, width 384, 6 heads, 8 px patches -> 14 x 14 = 196 patch tokens, learned position embeddings, one CLS token.
Built from timm's VisionTransformer, but the forward pass is written out so MAE can pass the indices of visible
patches (keep_idx): the encoder then only sees those tokens.

encoder(x, keep_idx=None) -> {"tokens": [B,N,D] patch tokens (N = 196, or len(keep_idx)),
                              "pooled": [B,D] mean of the patch tokens (the evaluated representation),
                              "cls":    [B,D] CLS token (saved for comparison only)}
"""
import torch
import torch.nn as nn
from timm.models.vision_transformer import VisionTransformer


class Encoder(nn.Module):
    def __init__(self, img_size=112, patch_size=8, in_chans=1, embed_dim=384, depth=12, num_heads=6):
        super().__init__()
        self.vit = VisionTransformer(img_size=img_size, patch_size=patch_size, in_chans=in_chans, num_classes=0,
                                     embed_dim=embed_dim, depth=depth, num_heads=num_heads, class_token=True,
                                     global_pool="", no_embed_class=False)
        self.num_patches = self.vit.patch_embed.num_patches
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.grid = img_size // patch_size

    def forward(self, x, keep_idx=None):
        v = self.vit
        t = v.patch_embed(x) + v.pos_embed[:, 1:]  # [B, 196, D]
        if keep_idx is not None:
            t = torch.gather(t, 1, keep_idx[..., None].expand(-1, -1, t.shape[-1]))
        cls = (v.cls_token + v.pos_embed[:, :1]).expand(t.shape[0], -1, -1)
        h = torch.cat([cls, t], dim=1)
        h = v.blocks(h)
        h = v.norm(h)
        tokens = h[:, 1:]
        return {"tokens": tokens, "pooled": tokens.mean(1), "cls": h[:, 0]}


def n_params(m):
    return sum(p.numel() for p in m.parameters())
