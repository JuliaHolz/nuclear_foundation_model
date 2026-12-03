"""Post-hoc focus check (added after the spot-check figures showed mostly blurred DAPI in some bone sections; see LOG).

Per section: 2,000 random stored nuclei passing the load-time filters; for each crop, sharpness = variance of the
Laplacian over the (eroded) nucleus mask divided by the squared mean intensity there (scale-free; higher = sharper).
Reports the per-section median and the fraction of nuclei below the 10th percentile of all Tier 1 nuclei.
Writes results/extract/focus_qc.csv. Usage: .env/bin/python scripts/focus_qc.py
"""
import csv, os, sys
import h5py, numpy as np, yaml
from scipy import ndimage as ndi
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.filters import keep_mask  # noqa: E402

fcfg = yaml.safe_load(open(os.path.join(ROOT, "configs/data.yaml")))
rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "data/meta/sections.csv"))) if r["role"] in ("train", "heldout")]
res = {}
for r in rows:
    s = r["section_name"]
    with h5py.File(os.path.join(ROOT, "data/h5", f"{s}.h5"), "r") as f:
        keep = np.flatnonzero(keep_mask(f["meta"], fcfg))
        idx = np.sort(np.random.default_rng(0).choice(keep, min(2000, len(keep)), replace=False))
        im = f["images/dapi"][idx].astype(np.float32) / 255.0
        mk = f["masks/nucleus"][idx] > 0
    sh = []
    for a, m in zip(im, mk):
        e = ndi.binary_erosion(m, iterations=2)
        if e.sum() < 20:
            sh.append(np.nan); continue
        lap = ndi.laplace(ndi.gaussian_filter(a, 0.5))
        mu = a[e].mean()
        sh.append(lap[e].var() / max(mu, 1e-3) ** 2)
    res[s] = (r["tier"], r["role"], np.array(sh))
    print(s, np.nanmedian(sh), flush=True)
t1 = np.concatenate([v[2] for v in res.values() if v[0] == "1"])
p10 = np.nanpercentile(t1, 10)
with open(os.path.join(ROOT, "results/extract/focus_qc.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["section", "tier", "role", "median_sharpness", "frac_below_tier1_p10"])
    for s, (t, ro, v) in sorted(res.items(), key=lambda kv: np.nanmedian(kv[1][2])):
        w.writerow([s, t, ro, f"{np.nanmedian(v):.4g}", f"{np.nanmean(v < p10):.3f}"])
print("tier1 p10", p10)
