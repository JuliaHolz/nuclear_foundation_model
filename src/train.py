"""Train one encoder with the heads named in the config: `heads: [mae]` (model A), `[expression]` (model B), or both.

Same code path, encoder, data, sampler, augmentation, seed scheme and optimiser for every model; only the config differs.

Run folder results/runs/<name>/: config.yaml (as run), run_info.json (git hash, data summary, parameter counts), splits.json,
metrics.jsonl (train + val), encoder_XX.pt every ckpt_frac of the steps and encoder.pt at the end (encoder only, for
src/embed.py), heads.pt, state.pt (everything needed to resume: model, optimiser, scheduler, sampler, step, elapsed time).

Resumable: if state.pt exists the run continues from it; random draws (augmentation, MAE masks, data order) are seeded
by (seed, step) / (seed, epoch), so a resumed run follows the same sequence. On SIGTERM (Slurm preemption) the state is
saved before exit; with --requeue the job restarts and resumes.

Usage: .env/bin/python -m src.train configs/<run>.yaml
"""
import argparse
import json
import math
import os
import signal
import subprocess
import time

import numpy as np
import torch
import yaml

from src.dataset import EpochSampler, InMemoryData, augment, stable_seed
from src.encoder import Encoder, n_params
from src.heads import build_heads

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NO_DECAY = ("pos_embed", "cls_token", "mask_token", "bias", "log_theta")


def git_hash():
    r = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no", "src", "configs"], capture_output=True, text=True)
    return r.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def atomic_save(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def param_groups(modules, wd):
    decay, no_decay = [], []
    for mod in modules:
        for n, p in mod.named_parameters():
            if not p.requires_grad:
                continue
            (no_decay if (p.ndim < 2 or any(k in n for k in NO_DECAY)) else decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def lr_lambda(total, warmup):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))
    return f


def forward_losses(encoder, heads, batch, gen):
    """Run the encoder once per distinct input (full image vs MAE-visible patches) and every head on its input."""
    x = batch["inputs"]["dapi"]
    cache, out = {}, {}
    for name, head in heads.items():
        kw = head.encoder_kwargs(batch, gen)
        key = "masked" if kw else "full"
        if key not in cache:
            cache[key] = encoder(x, **kw)
        pred = head(cache[key], batch)
        ps, valid = head.loss(pred, batch)
        out[name] = (ps, valid, pred)
    return out


def time_budget_steps(encoder, heads, data, device, bs, hours, seed, aug, n=60, skip=10):
    rng = np.random.default_rng(seed)
    t0 = None
    for i in range(n):
        if i == skip:
            torch.cuda.synchronize()
            t0 = time.time()
        gen = torch.Generator().manual_seed(stable_seed(seed, "probe", i))
        batch = data.batch(rng.choice(data.train_idx, bs, replace=False), device)
        if aug:
            batch = augment(batch, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs = forward_losses(encoder, heads, batch, gen)
        sum((ps * v).sum() / v.sum().clamp(min=1) for ps, v, _ in outs.values()).backward()
    torch.cuda.synchronize()
    rate = (n - skip) * bs / (time.time() - t0)
    for m in (encoder, heads):
        m.zero_grad(set_to_none=True)
    return int(hours * 3600 * rate / bs), rate


# ------------------------------------------------------------------ baselines / validation
def fit_intercept_baseline(data, device, steps=400, bs=4096, seed=0):
    """Intercept-only NB (brief, pilot check 3): logits = b_{g,p}, theta_{g,p}; same masking and NLL as the head.
    Fit by Adam on training cells' counts (no images)."""
    from src.heads.expression import ExpressionHead
    head = ExpressionHead(data.V, len(data.vocab.panel_ids)).to(device)
    params = [head.bias, head.log_theta]
    opt = torch.optim.Adam(params, lr=0.05)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        b = data.batch(rng.choice(data.train_idx, bs), device)
        e = b["targets"]["expression"]
        logits = head.bias[e["panel"]].masked_fill(e["mask"] == 0, float("-inf"))
        ps, valid = head.loss(logits, b)
        loss = ps[valid].mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return head


@torch.no_grad()
def validate(encoder, heads, data, device, seed, baseline=None, bs=512, full=False):
    encoder.eval()
    heads.eval()
    res = {}
    idx = data.val_idx
    agg = {k: [] for k in heads}
    mae_base, mae_vis, per_panel, base_panel, preds, obs, panels = [], [], {}, {}, [], [], []
    for i in range(0, len(idx), bs):
        batch = data.batch(idx[i:i + bs], device)
        gen = torch.Generator().manual_seed(stable_seed(seed, "valmask", i))  # same masks at every validation
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = forward_losses(encoder, heads, batch, gen)
        for name, (ps, valid, pred) in out.items():
            agg[name].append(ps[valid].float().cpu())
            if name == "mae":
                from src.heads.mae import patchify
                h = heads["mae"]
                t = patchify(batch["inputs"]["dapi"], h.p)
                fg = patchify(batch["masks"]["nucleus"], h.p).amax(-1) > 0
                hidden = torch.ones_like(fg)
                hidden.scatter_(1, batch["_mae"]["keep_idx"], False)
                w = (fg & hidden).float()
                ok = w.sum(1) > 0
                # oracle baseline: each hidden patch predicted by its own true mean intensity
                pp = ((t - t.mean(-1, keepdim=True)) ** 2).mean(-1)
                mae_base.append(((pp * w).sum(1) / w.sum(1).clamp(min=1))[ok].cpu())
                # non-oracle baseline: every pixel of a hidden foreground patch predicted by the mean of the VISIBLE
                # nucleus pixels of the same image (only information the model also has)
                nuc = patchify(batch["masks"]["nucleus"], h.p) > 0
                vis = (~hidden)[..., None] & nuc
                vmean = (t * vis).sum((1, 2)) / vis.sum((1, 2)).clamp(min=1)
                pv = ((t - vmean[:, None, None]) ** 2).mean(-1)
                mae_vis.append(((pv * w).sum(1) / w.sum(1).clamp(min=1))[ok].cpu())
            if name == "expression":
                e = batch["targets"]["expression"]
                for pn in e["panel"].unique().tolist():
                    sel = (e["panel"] == pn) & valid
                    per_panel.setdefault(pn, []).append(ps[sel].float().cpu())
                    if baseline is not None:
                        bl = baseline.bias[e["panel"]].masked_fill(e["mask"] == 0, float("-inf"))
                        bps, bv = baseline.loss(bl, batch)
                        base_panel.setdefault(pn, []).append(bps[sel & bv].float().cpu())
                if full:
                    rho = torch.softmax(pred.float(), 1)
                    preds.append(torch.log1p(rho * 1e4).cpu())
                    obs.append(torch.log1p(e["counts"] / e["lib"].clamp(min=1)[:, None] * 1e4).cpu())
                    panels.append(e["panel"].cpu())
    for name, v in agg.items():
        res[f"val_{name}"] = float(torch.cat(v).mean())
    if mae_base:
        res["val_mae_patchmean_oracle"] = float(torch.cat(mae_base).mean())
        res["val_mae_visible_mean_baseline"] = float(torch.cat(mae_vis).mean())
    for pn, v in per_panel.items():
        pid = data.vocab.panel_ids[pn]
        res[f"val_nll_{pid}"] = float(torch.cat(v).mean())
        if base_panel:
            res[f"val_nll_intercept_{pid}"] = float(torch.cat(base_panel[pn]).mean())
    if full and preds:
        res["_gene_r"] = gene_pearson(torch.cat(preds), torch.cat(obs), torch.cat(panels), data)
    encoder.train()
    heads.train()
    return res


def gene_pearson(pred, obs, panel, data, min_cells=20):
    """Per (panel, gene) Pearson r between predicted log1p(rho*1e4) and observed log1p(counts/lib*1e4) on val cells."""
    rows = []
    for pn in panel.unique().tolist():
        sel = panel == pn
        m = torch.from_numpy(data.vocab.panel_mask[pn])
        p, o = pred[sel][:, m], obs[sel][:, m]
        if sel.sum() < min_cells:
            continue
        pc, oc = p - p.mean(0), o - o.mean(0)
        r = (pc * oc).sum(0) / (pc.norm(dim=0) * oc.norm(dim=0)).clamp(min=1e-8)
        genes = np.array(data.vocab.names)[m.numpy()]
        det = (obs[sel][:, m] > 0).float().mean(0)
        for g, rv, d in zip(genes, r.tolist(), det.tolist()):
            rows.append({"panel": data.vocab.panel_ids[pn], "gene": g, "r": rv, "frac_detected": d,
                         "n_cells": int(sel.sum())})
    return rows


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    out = os.path.join(ROOT, "results/runs", cfg["name"])
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "train.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    state_path = os.path.join(out, "state.pt")
    resuming = os.path.exists(state_path)
    if resuming:
        prev = yaml.safe_load(open(os.path.join(out, "config.yaml")))
        if prev != cfg:
            raise SystemExit("config differs from the one this run started with; use a new run name")
    else:
        yaml.safe_dump(cfg, open(os.path.join(out, "config.yaml"), "w"), sort_keys=False)
    log(f"{'RESUME' if resuming else 'START'} {cfg['name']} git {git_hash()} host {os.uname().nodename} "
        f"job {os.environ.get('SLURM_JOB_ID', '-')}")

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    d = cfg["data"]
    data = InMemoryData(d["sections"], d.get("cap"), os.path.join(ROOT, d.get("filters", "configs/data.yaml")),
                        val_frac=d.get("val_frac", 0.02), block_um=d.get("block_um", 200.0), seed=cfg["seed"], log=log)
    json.dump(data.splits, open(os.path.join(out, "splits.json"), "w"), indent=1)

    torch.manual_seed(cfg["init_seed"])  # identical encoder initialisation for every model
    encoder = Encoder().to(device)
    heads = build_heads(cfg["heads"], data.V, len(data.vocab.panel_ids), encoder.embed_dim, encoder.num_patches,
                        encoder.patch_size, cfg["init_seed"]).to(device)
    weights = cfg.get("head_weights", {})
    o = cfg["optim"]
    lr = o["lr_base"] * o["batch"] / 256
    sampler = EpochSampler(data.train_idx, o["batch"], cfg["seed"])
    b = cfg["budget"]
    if resuming:
        total = torch.load(state_path, map_location="cpu", weights_only=False)["total_steps"]
    elif "total_steps" in b:
        total = int(b["total_steps"])
    elif "epochs" in b:
        total = int(b["epochs"] * len(data.train_idx) / o["batch"])
    else:  # "hours": GPU-time budget; steps set from a timing probe (forward + backward, no update, weights unchanged)
        total, rate = time_budget_steps(encoder, heads, data, device, o["batch"], b["hours"], cfg["seed"], cfg.get("augment", True))
        log(f"timing probe: {rate:.0f} img/s -> {total} steps for {b['hours']} h")
    warmup = max(1, int(o.get("warmup_frac", 0.05) * total))
    opt = torch.optim.AdamW(param_groups([encoder, heads], o["weight_decay"]), lr=lr, betas=tuple(o.get("betas", (0.9, 0.95))))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(total, warmup))
    step, elapsed, ckpt_done = 0, 0.0, []
    baseline = None
    if "expression" in heads:
        bpath = os.path.join(out, "baseline_intercept.pt")
        if os.path.exists(bpath):
            from src.heads.expression import ExpressionHead
            baseline = ExpressionHead(data.V, len(data.vocab.panel_ids)).to(device)
            baseline.load_state_dict(torch.load(bpath, map_location=device))
        else:
            baseline = fit_intercept_baseline(data, device, seed=cfg["seed"])
            atomic_save(baseline.state_dict(), bpath)
    if resuming:
        st = torch.load(state_path, map_location=device, weights_only=False)
        encoder.load_state_dict(st["encoder"])
        heads.load_state_dict(st["heads"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        sampler.load(st["sampler"])
        step, elapsed, ckpt_done = st["step"], st["elapsed"], st["ckpt_done"]
        log(f"resumed at step {step}/{total}, {elapsed / 3600:.2f} h elapsed")
    else:
        info = {"git": git_hash(), "lr": lr, "total_steps": total, "warmup": warmup, "n_train": len(data.train_idx),
                "n_val": len(data.val_idx), "vocab": data.V, "params_encoder": n_params(encoder),
                "params_heads": {k: n_params(v) for k, v in heads.items()}, "images_per_epoch": len(data.train_idx),
                "epochs_planned": total * o["batch"] / len(data.train_idx)}
        json.dump(info, open(os.path.join(out, "run_info.json"), "w"), indent=1)
        log(json.dumps(info))

    def save_state():
        atomic_save({"encoder": encoder.state_dict(), "heads": heads.state_dict(), "opt": opt.state_dict(),
                     "sched": sched.state_dict(), "sampler": sampler.state(), "step": step, "elapsed": elapsed,
                     "ckpt_done": ckpt_done, "total_steps": total}, state_path)

    def save_encoder(tag):
        atomic_save({"state_dict": encoder.state_dict(), "arch": "vit_s8_112_1ch", "run": cfg["name"], "step": step,
                     "heads": cfg["heads"], "git": git_hash()}, os.path.join(out, f"encoder{tag}.pt"))

    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *a: stop.update(flag=True))
    mfile = open(os.path.join(out, "metrics.jsonl"), "a")
    ckpt_every = max(1, int(cfg["budget"].get("ckpt_frac", 0.1) * total))
    log_every, eval_every = cfg.get("log_every", 50), cfg.get("eval_every", 1000)
    save_every_s = cfg.get("save_every_min", 15) * 60
    max_s = cfg["budget"].get("max_hours", 1e9) * 3600
    encoder.train()
    heads.train()
    t_log, n_img, t_save = time.time(), 0, time.time()
    while step < total and elapsed < max_s and not stop["flag"]:
        t0 = time.time()
        gen = torch.Generator().manual_seed(stable_seed(cfg["seed"], "step", step))
        batch = data.batch(sampler.next(), device)
        if cfg.get("augment", True):
            batch = augment(batch, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs = forward_losses(encoder, heads, batch, gen)
        loss, parts = 0.0, {}
        for name, (ps, valid, _) in outs.items():
            lk = (ps * valid).sum() / valid.sum().clamp(min=1)
            loss = loss + weights.get(name, 1.0) * lk
            parts[f"loss_{name}"] = lk.item() if (step + 1) % log_every == 0 else None
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(heads.parameters()), o.get("clip", 3.0))
        opt.step()
        sched.step()
        step += 1
        n_img += o["batch"]
        torch.cuda.synchronize()  # CUDA is asynchronous: without this, elapsed counts only CPU launch time (pilot_mae logged 0.27 h for ~1 h)
        elapsed += time.time() - t0
        if not torch.isfinite(loss):
            log(f"non-finite loss at step {step}; stopping")
            save_state()
            raise SystemExit(1)
        if step % log_every == 0:
            dt = time.time() - t_log
            rec = {"step": step, "epoch": step * o["batch"] / len(data.train_idx), "loss": loss.item(),
                   **{k: v for k, v in parts.items() if v is not None}, "grad_norm": float(gnorm), "lr": sched.get_last_lr()[0],
                   "img_per_s": n_img / dt, "gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9, "hours": elapsed / 3600}
            try:
                rec["gpu_util"] = torch.cuda.utilization()
            except Exception:
                pass
            mfile.write(json.dumps(rec) + "\n")
            mfile.flush()
            if step % (log_every * 10) == 0:
                log(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
            t_log, n_img = time.time(), 0
        if step % eval_every == 0 or step == total:
            res = validate(encoder, heads, data, device, cfg["seed"], baseline)
            mfile.write(json.dumps({"step": step, "val": res}) + "\n")
            mfile.flush()
            log(f"val step {step}: " + " ".join(f"{k}={v:.4g}" for k, v in res.items()))
            t_log, n_img = time.time(), 0
        k = step // ckpt_every
        if step % ckpt_every == 0 and k not in ckpt_done:
            save_encoder(f"_{min(100, round(100 * step / total)):03d}")
            ckpt_done.append(k)
            save_state()
            t_save = time.time()
        elif time.time() - t_save > save_every_s:
            save_state()
            t_save = time.time()
    save_state()
    if stop["flag"]:
        log(f"SIGTERM: state saved at step {step}; exiting for requeue")
        raise SystemExit(0)
    res = validate(encoder, heads, data, device, cfg["seed"], baseline, full=True)
    gene_r = res.pop("_gene_r", None)
    if gene_r:
        import pandas as pd
        pd.DataFrame(gene_r).to_csv(os.path.join(out, "val_gene_r.csv"), index=False)
    json.dump({"step": step, "hours": elapsed / 3600, **res}, open(os.path.join(out, "final_val.json"), "w"), indent=1)
    save_encoder("")
    atomic_save(heads.state_dict(), os.path.join(out, "heads.pt"))
    log(f"done: step {step}, {elapsed / 3600:.2f} h; final val " + " ".join(f"{k}={v:.4g}" for k, v in res.items()))


if __name__ == "__main__":
    main()
