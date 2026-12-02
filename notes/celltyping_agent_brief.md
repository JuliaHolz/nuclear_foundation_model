# Brief for the cell-typing worker (relaunch verbatim if the session ended mid-task)

Written 2026-12-02 by Claude (main thread). Started as a parallel background agent; it does not survive the end of the
session. On resume: read `scratch/celltyping_notes.md` first (its own progress notes), check `squeue -u $USER` and
`results/labels/`, then continue from where it stopped. Its stage caching makes reruns safe.

Scope: gene split + cell-typing pipeline up to the ⛔ annotation-review checkpoint (brief: Evaluation → Cell-type labels).
Produce figures and a proposed-name table for the student; compute NO evaluation metrics. Do not touch src/dataset.py,
src/encoder.py, src/heads/*, src/train.py, src/extract.py, src/filters.py, configs/data.yaml, data/h5, data/raw.

1. Gene split → data/meta/gene_split.json: per panel in data/meta/panels.json, exact random halves A/B (odd → A gets the
   extra gene), seed = sha256("genesplit:0:"+panel_id); fixed before any clustering, never changed after seeing results.
2. src/eval/labels.py (+ configs/labels.yaml). Held-out sections: Mouse_brain_coronal_xenium_57 (P3), Human_tonsil_xenium_2 (P1),
   Human_breast_idc_xenium_rep2 (P0), Human_heart_nondis_xenium (P1, optional). For each half H in {A, B}:
   - Cells: ALL cells with ≥ 10 counts over panel genes from data/raw/<section>/cell_feature_matrix.h5 (Gene Expression only;
     reuse src.extract.load_matrix / as_str), keyed by cell_id (excluded nuclei need labels for the per-cell-type
     exclusion check).
   - Half-H genes only: normalise to total ×1e4, log1p, scale (clip 10), PCA, kNN, Leiden coarse (major lineages) and fine
     (subtypes), UMAP for display (subsample OK). Same resolutions across sections unless logged.
   - Big sections run as Slurm jobs on mit_preemptable, resumable by caching each stage under results/labels/<section>/<half>/.
   - Outputs: labels parquet (cell_id, coarse_cluster, fine_cluster), UMAP pngs, marker dot plot (top DE half-H genes),
     cluster sizes, proposed_names.csv (cluster → coarse/fine name, supporting half-H markers, confidence). Only genes
     actually in that half; if a canonical marker sits in the other half, note it, don't use it.
3. Notes go to scratch/celltyping_notes.md ([AI] style); the main thread merges them into LOG.md and commits.
