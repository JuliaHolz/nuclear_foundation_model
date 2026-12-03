"""Go/no-go table for the full runs (criteria fixed in LOG.md "Full-run decisions" before any Tier 2 extraction).

Per training section (sections.csv role == train): h5 present (extraction finished, so its built-in mask-label check passed),
DAPI file (XOA 2.0: OME channel name checked at extraction), nuclei stored, fraction passing the load-time filters
(configs/data.yaml), DAPI normalisation constant, extraction cap and git hash. Tier 1 sections re-extracted at the 400k cap are
also checked for prefix consistency: the first rows must be exactly the nuclei stored at the 100k cap
(scratch/cap100k/<section>.npy).

Writes results/extract/qc_full.csv and prints it. Spot-check figures are made separately (src.spotcheck).
Usage: .env/bin/python scripts/extraction_qc.py
"""
import csv
import json
import os
import sys

import h5py
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.filters import keep_mask  # noqa: E402


def main():
    fcfg = yaml.safe_load(open(os.path.join(ROOT, "configs/data.yaml")))
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "data/meta/sections.csv"))) if r["role"] == "train"]
    out = []
    for r in rows:
        s = r["section_name"]
        p = os.path.join(ROOT, "data/h5", f"{s}.h5")
        q = dict(section=s, tier=r["tier"], h5=os.path.exists(p))
        if q["h5"]:
            with h5py.File(p, "r") as f:
                a = f.attrs
                cfg = json.loads(a["config"])
                keep = keep_mask(f["meta"], fcfg)
                ids = f["meta/cell_id"][:]
                q.update(n_cells=json.loads(a["funnel"])["cells"], n_stored=len(ids), n_pass=int(keep.sum()),
                         frac_pass=round(float(keep.mean()), 4), norm_dapi=float(a["norm_dapi"]), cap=cfg["max_nuclei_train"],
                         dapi_file=a["dapi_file"], panel=a["panel_name"], sw=a["software"], git=a["git"],
                         species=a["species"])
            old = os.path.join(ROOT, "scratch/cap100k", f"{s}.npy")
            if os.path.exists(old):
                o = np.load(old, allow_pickle=True)
                q["prefix_100k_identical"] = bool(len(ids) >= len(o) and np.array_equal(ids[: len(o)].astype(str), o.astype(str)))
        q["pass_frac_ok"] = q.get("frac_pass", 0) >= 0.70
        q["norm_ok"] = q.get("norm_dapi", 0) > 0
        q["cap_ok"] = q.get("cap") == 400000
        q["ok"] = bool(q["h5"] and q["pass_frac_ok"] and q["norm_ok"] and q["cap_ok"]
                       and q.get("prefix_100k_identical", True))
        out.append(q)
    keys = sorted({k for q in out for k in q}, key=lambda k: list(out[0]).index(k) if k in out[0] else 99)
    os.makedirs(os.path.join(ROOT, "results/extract"), exist_ok=True)
    with open(os.path.join(ROOT, "results/extract/qc_full.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(out)
    for q in out:
        print(f"{'OK  ' if q['ok'] else 'FAIL'} {q['section']:46s} tier {q['tier']} stored {q.get('n_stored', '-'):>7} "
              f"pass {q.get('frac_pass', '-'):>6} norm {q.get('norm_dapi', '-'):>6} prefix {q.get('prefix_100k_identical', '')} "
              f"| {q.get('dapi_file', '')}")
    n_pass = sum(q.get("n_pass", 0) for q in out if q["ok"])
    print(f"{sum(q['ok'] for q in out)}/{len(out)} sections OK; {n_pass} training nuclei pass the filters")


if __name__ == "__main__":
    main()
