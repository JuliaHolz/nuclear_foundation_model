"""UMAP coordinates for Fig 2 panel b (configs/fig2_umap.yaml). One parquet per embedding: row, x, y.
Resumable: existing outputs are skipped; each output is written to a temp name and renamed."""
import argparse, json, os, time
import numpy as np, pandas as pd, yaml
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import umap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/fig2_umap.yaml")
    cfg = yaml.safe_load(open(ap.parse_args().config))
    out_dir = cfg["out_dir"]; os.makedirs(out_dir, exist_ok=True)
    for e in cfg["embeddings"]:
        out = f"{out_dir}/{e}.parquet"
        if os.path.exists(out):
            print("skip", out); continue
        t0 = time.time()
        d = np.load(f"results/embed/{cfg['section']}/{e}.npz")
        X = d[cfg["representation"]].astype(np.float32)
        if cfg["standardise"]:
            X = StandardScaler().fit_transform(X)
        Z = PCA(cfg["pca_components"], svd_solver="randomized", random_state=cfg["pca_seed"]).fit_transform(X)
        U = umap.UMAP(**cfg["umap"]).fit_transform(Z)
        df = pd.DataFrame({"row": d["row"], "x": U[:, 0], "y": U[:, 1]})
        tmp = f"{out_dir}/.{e}.tmp.parquet"
        df.to_parquet(tmp); os.replace(tmp, out)
        print(f"{e}: {len(df)} nuclei, {time.time() - t0:.0f}s", flush=True)
    json.dump(cfg, open(f"{out_dir}/config_used.json", "w"), indent=1)


if __name__ == "__main__":
    main()
