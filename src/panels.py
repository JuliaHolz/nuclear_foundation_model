"""Panels, gene vocabularies and normalisation constants (brief: Data/Panels, Preprocessing 6).

A panel is the exact set of genes in a section's feature list: `expr/genes` in data/h5/<section>.h5, which holds only the
'Gene Expression' features of cell_feature_matrix.h5 (control probes and codewords are dropped at extraction).
Panels are compared as sets. Panel ids are stable: a gene set already in data/meta/panels.json keeps its id (the gene split,
labels and runs are keyed by it); new gene sets get the next ids, in a fixed order (species, then gene count, then hash).
Note: gene_vocab.json is the sorted union per species, so adding panels shifts vocabulary indices (only checkpoints with an
expression head depend on them; encoders do not).

Writes:
  data/meta/panels.json      {panel_id: {species, n_genes, hash, genes (sorted), sections, xoa_panel_names}}
  data/meta/gene_vocab.json  {"human": [...], "mouse": [...]}: sorted union over panels, per species
  data/meta/norm.json        {section: {"dapi": p99.5}} merged from data/meta/norm/*.json
  data/meta/sections.csv     fills panel_id, n_cells, pixel_size_um, xoa_version, dapi_file for extracted sections
  results/panels/overlap.csv pairwise shared-gene counts between panels

Usage: .env/bin/python -m src.panels
"""
import csv
import glob
import hashlib
import json
import os
import re

import h5py
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUSPICIOUS = re.compile(r"(?i)^(blank|negcontrol|neg_?control|unassigned|deprecated|antisense|intergenic)")


def main():
    sec_info = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "data/h5/*.h5"))):
        with h5py.File(p, "r") as f:
            a = f.attrs
            genes = [g.decode() for g in f["expr/genes"][:]]
            funnel = json.loads(a["funnel"])
            sec_info[a["section"]] = dict(species=a["species"], genes=genes, panel_name=a["panel_name"],
                                          n_cells=funnel["cells"], px=a["pixel_size_um"], sw=a["software"],
                                          dapi=a["dapi_file"])
    # sanity: no duplicate or control-looking gene names
    for s, d in sec_info.items():
        if len(set(d["genes"])) != len(d["genes"]):
            raise ValueError(f"duplicate gene names in {s}")
        bad = [g for g in d["genes"] if SUSPICIOUS.match(g)]
        if bad:
            raise ValueError(f"control-like names among Gene Expression features in {s}: {bad[:5]}")

    groups = {}
    for s, d in sec_info.items():
        key = (d["species"], tuple(sorted(d["genes"])))
        groups.setdefault(key, []).append(s)
    ordered = sorted(groups, key=lambda k: (k[0], len(k[1]), hashlib.sha1("\n".join(k[1]).encode()).hexdigest()))
    old_path = os.path.join(ROOT, "data/meta/panels.json")
    old = json.load(open(old_path)) if os.path.exists(old_path) else {}
    old_id = {(d["species"], tuple(d["genes"])): pid for pid, d in old.items()}
    lost = [pid for k, pid in old_id.items() if k not in groups]
    if lost:
        raise ValueError(f"existing panels no longer present in data/h5: {lost}")
    next_i = 1 + max((int(pid[1:]) for pid in old), default=-1)
    assign = {}
    for key in ordered:
        if key in old_id:
            assign[key] = old_id[key]
        else:
            assign[key], next_i = f"P{next_i}", next_i + 1
    for key in old_id:  # existing sections must keep their panel
        for s in old[old_id[key]]["sections"]:
            if s not in groups[key]:
                raise ValueError(f"{s} changed panel")
    panels, sec_panel = {}, {}
    for key in sorted(ordered, key=lambda k: int(assign[k][1:])):
        species, genes = key
        pid = assign[key]
        h = hashlib.sha1("\n".join(genes).encode()).hexdigest()[:12]
        panels[pid] = dict(species=species, n_genes=len(genes), hash=h, genes=list(genes), sections=sorted(groups[key]),
                           xoa_panel_names=sorted({sec_info[s]["panel_name"] for s in groups[key]}))
        for s in groups[key]:
            sec_panel[s] = pid
    vocab = {sp: sorted({g for p in panels.values() if p["species"] == sp for g in p["genes"]})
             for sp in sorted({p["species"] for p in panels.values()})}

    meta = os.path.join(ROOT, "data/meta")
    json.dump(panels, open(os.path.join(meta, "panels.json"), "w"), indent=1)
    json.dump(vocab, open(os.path.join(meta, "gene_vocab.json"), "w"), indent=1)
    norm = {os.path.basename(p)[:-5]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(meta, "norm/*.json")))}
    json.dump(norm, open(os.path.join(meta, "norm.json"), "w"), indent=1, sort_keys=True)

    path = os.path.join(meta, "sections.csv")
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    fields = list(rows[0])
    for r in rows:
        d = sec_info.get(r["section_name"])
        if d:
            r.update(panel_id=sec_panel[r["section_name"]], n_cells=d["n_cells"], pixel_size_um=d["px"],
                     xoa_version=d["sw"], dapi_file=d["dapi"])
    w = csv.DictWriter(open(path, "w", newline="", encoding="utf-8"), fieldnames=fields)
    w.writeheader()
    w.writerows(rows)

    os.makedirs(os.path.join(ROOT, "results/panels"), exist_ok=True)
    ids = list(panels)
    ov = pd.DataFrame([[len(set(panels[a]["genes"]) & set(panels[b]["genes"])) for b in ids] for a in ids], index=ids,
                      columns=ids)
    ov.to_csv(os.path.join(ROOT, "results/panels/overlap.csv"))
    for pid, p in panels.items():
        print(f"{pid} {p['species']:5s} {p['n_genes']:4d} genes  hash {p['hash']}  xoa={p['xoa_panel_names']}  sections={p['sections']}")
    print("vocab sizes:", {k: len(v) for k, v in vocab.items()})
    print("shared genes between panels:\n", ov.to_string())
    print("norm.json sections:", len(norm))


if __name__ == "__main__":
    main()
