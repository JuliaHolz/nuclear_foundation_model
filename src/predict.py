"""Model B's own expression head on held-out nuclei (brief: Evaluation 2, "Add Model B's own head as an extra row").

Input: results/embed/<section>/full_expr.npz (pooled = the encoder output the head was trained on, same rows) and
results/runs/full_expr/heads.pt. For each nucleus: rho over the section panel's genes = softmax(eta) restricted to the
panel (exactly ExpressionHead.logits + panel mask + log_softmax, as in training), and the panel's per-gene inverse
dispersion theta_{g,p}. The NB mean is mu = lib * rho with lib = the nucleus's observed panel total, which this script
does not read; P2 converts with log1p(rho * 1e4) as the brief says.

Output .npz: row, cell_id (same order as the embedding file), genes [G] (panel gene names, vocabulary-index order), rho [N, G]
float32, log_theta [G] float32, panel, source. No metric is computed here.

Usage: .env/bin/python -m src.predict --section S [--run results/runs/full_expr] --out OUT.npz
"""
import argparse
import os

import numpy as np
import torch
import yaml

from src.dataset import Vocab
from src.heads.expression import ExpressionHead

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@torch.no_grad()
def predict(section, run_dir, device, bs=8192):
    cfg = yaml.safe_load(open(os.path.join(run_dir, "config.yaml")))
    vocab = Vocab(os.path.join(ROOT, "data/meta"))
    if "expression" not in cfg["heads"]:
        raise ValueError(f"{run_dir} has no expression head")
    head = ExpressionHead(vocab.size, len(vocab.panel_ids))
    sd = torch.load(os.path.join(run_dir, "heads.pt"), map_location="cpu")
    head.load_state_dict({k.split(".", 1)[1]: v for k, v in sd.items() if k.startswith("expression.")})
    head = head.to(device).eval()
    pid = vocab.section_panel[section]
    pn = vocab.panel_num[pid]
    gidx = np.flatnonzero(vocab.panel_mask[pn])
    sp = vocab.panel_species[pn]
    genes = np.array(vocab.panel_genes[pid])
    if not np.array_equal(gidx, np.sort([vocab.index[(sp, g)] for g in genes])):
        raise ValueError("panel mask != panel genes")
    order = np.argsort([vocab.index[(sp, g)] for g in genes])  # columns follow gidx (ascending vocab index)
    genes_v = genes[order]
    d = np.load(os.path.join(ROOT, "results/embed", section, "full_expr.npz"))
    pooled = d["pooled"]
    g_t = torch.from_numpy(gidx).to(device)
    out = np.empty((len(pooled), len(gidx)), np.float32)
    for i in range(0, len(pooled), bs):
        x = torch.from_numpy(pooled[i:i + bs]).to(device)
        panel = torch.full((len(x),), pn, dtype=torch.long, device=device)
        eta = head.logits(x, panel).float()[:, g_t]  # restricting before softmax == masking others to -inf
        out[i:i + bs] = torch.softmax(eta, dim=1).cpu().numpy()
    log_theta = head.log_theta[pn, g_t].float().cpu().numpy()
    return dict(row=d["row"], cell_id=d["cell_id"], genes=genes_v, rho=out, log_theta=log_theta, panel=pid,
                source=f"{run_dir}/heads.pt on {section}/full_expr.npz pooled")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", required=True)
    ap.add_argument("--run", default=os.path.join(ROOT, "results/runs/full_expr"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    r = predict(a.section, a.run, device)
    rho = r["rho"]
    assert rho.shape == (len(r["row"]), len(r["genes"])), rho.shape
    assert np.isfinite(rho).all() and np.isfinite(r["log_theta"]).all(), "non-finite predictions"
    s = rho.sum(1)
    assert np.allclose(s, 1, atol=1e-3), (s.min(), s.max())
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, **r)
    print(f"{a.section}: rho {rho.shape} ({r['panel']}), row sums {s.min():.5f}-{s.max():.5f}, finite -> {a.out}")


if __name__ == "__main__":
    main()
