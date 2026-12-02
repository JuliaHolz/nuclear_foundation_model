# LOG — MAE vs Expression Supervision

Decisions, surprises, and who wrote what (feeds the AI-use statement).
`[AI]` = written/run by Claude Code; `[Student]` = written/decided by the student.

## CURRENT STATUS / HANDOFF

**2026-12-02 (afternoon).** Crop-exclusion checkpoint passed: R > 10 µm rule kept (student). All tier-1 files downloaded
except breast rep1's DAPI image (finishing). Next: write `src/extract.py` and test it on `Mouse_brain_coronal_xenium_25`.

## Required checks (deferred until their inputs exist)
- [ ] **Exclusion by cell type** (student, 2026-12-02): once held-out sections have coarse and fine labels, report the R > 10 µm
  excluded fraction per cell type and section. Excluded nuclei have no image crop, but they have expression, so they can be
  labelled with the same clustering. If any type loses a large share, ⛔ raise it with the student before evaluation.

## 2026-12-02 — Day 1

### Setup
- [AI] Project root = `genai_project/nuclear_foundation_model/` (the brief calls it `nuclear-objectives/`; the student had already
  created this folder with `data/meta/`, so it is used as the root). Local git repo, no remote.
- [AI] `PLAN.md` = verbatim copy of the brief (`MAE vs Expression Supervision Claude Code Brief.md`, left unchanged).
- [AI] Env: `.env/` (conda `-p`, Python 3.11) built by `env_create.sh`. Conda/pip caches go in `.cache/`, because home is at its
  file-count quota. Package versions are frozen to `requirements.lock.txt`.
- [AI] Cluster: Slurm. Partitions `mit_preemptable` (A100/H100/H200/L40S, 2-day limit) and `mit_normal_gpu` (6 h limit). Compute
  node node1291 reached cf.10xgenomics.com directly (HEAD returned 200), so downloads can run inside Slurm jobs. Free space on
  `/orcd/data/edsun/001`: 5.3 TB of 40 TB.

### Inputs from the student
- [Student] `data/meta/sections.csv`: 56 rows from Table S3 (21 tier 1, 34 tier 2, `Mouse_brain_xenium_tiny` marked excluded), with
  roles, pilot flags and dataset pages. Includes tonsil subtype notes (tonsil_1 = reactive follicular hyperplasia,
  tonsil_2 = follicular lymphoid hyperplasia).
- [Student] `data/meta/xenium_dataset_download_commands_tier1.txt`: 68 curl lines, 59 unique URLs (the pancreatic cancer block is
  pasted twice).

### URL → section mapping (`scripts/map_urls.py`)
- [AI] Every 10x sample folder is mapped to a section by an explicit rule written in the script. All 21 tier-1 sections have
  a URL, and no URL is left unmapped. Bundle sizes come from HEAD: `outs.zip` totals 271 GB; the two breast IDC bundles are about
  52 and 50 GB.
- [AI] Files marked skip (30): H&E and IF images, alignment CSVs, annotation geojson, cell/gene group CSVs.
- Flags for the student:
  1. Breast `Big_1`→rep1, `Big_2`→rep2 and skin `section_1`→_1, `section_2`→_2 are **assumed from the numbering**; Table S3
     links don't tell them apart (both point to the same dataset page). rep2 is a held-out section, so this matters.
  2. The pancreatic cancer sample is named `hPancreas_Cancer_Add_on`. Its panel is probably multi-tissue plus an add-on, not the
     plain 377 genes; to be confirmed from its feature list.
  3. Seven 1.9.0/1.6.0 samples also offer `xe_outs.zip` (0.35–4.5 GB). It may be the Xenium Explorer subset; the plan is to use
     `outs.zip`, the full output bundle.

### Checkpoint decisions: URL mapping (student, 2026-12-02)
- [Student] Breast Big_1→rep1, Big_2→rep2 and skin section_1→_1, section_2→_2 confirmed: "the numbers do match".
- [Student] Use the full `outs.zip`, not `xe_outs.zip`.
- [Student] Approved partial download (deviation from brief, which says download the zip and extract members): `scripts/remote_zip.py`
  reads each zip's central directory over HTTP range requests and fetches only the needed members. The bytes are identical to
  unzipping the full download, and each member is checked against the CRC32 stored in the zip. This cuts 271 GB of downloads to
  ~37.5 GB, mostly by skipping the 3D `morphology.ome.tif` stacks.

### Downloads
- [AI] Surprise: cf.10xgenomics.com returns HTTP 403 to Python's default `Python-urllib` User-Agent (curl works). Fix: send a generic
  agent `xenium-fetch/0.1`. The S3-hosted URLs (tonsil, breast) were never affected.
- [AI] Member lists for every bundle are in `data/meta/zip_members/`. All 21 bundles are XOA 1.x-style, with a single
  `morphology_focus.ome.tif` (no `morphology_focus/` channel directory) and both `cells.zarr.zip` and `nucleus_boundaries.parquet`.
- [AI] Members fetched: boundaries phase = `experiment.xenium gene_panel.json metrics_summary.csv cells.parquet nucleus_boundaries.parquet`;
  images phase = `cell_feature_matrix.h5 cells.zarr.zip transcripts.parquet morphology_focus.ome.tif`. Every fetch is logged in
  `data/meta/downloads.log` (not committed: in `.gitignore`, per the brief).
- [AI] Observation to verify: `gene_panel.json` is byte-identical (md5) within 5 groups: breast rep1/rep2; the 6 mouse brain
  sections; kidney, kidney cancer, lung cancer, lymph node, pancreas; heart, liver non-diseased, skin 1/2, tonsil 1/2; liver cancer,
  pancreatic cancer. A file can differ in metadata alone, so panels are still defined from the gene lists in the feature files.
  The expectation that all 13 multi-tissue sections share one 377-gene panel may not hold.
  (Correction: an earlier version of this entry put lung cancer in the heart group. That grouping was written from the order of the
  download output before it was checked; the md5 check above replaced it.)

### Nucleus radius / crop exclusion (`src/boxsize.py` → `results/boxsize/`)
- [AI] R = max distance from the polygon area centroid to any boundary vertex; a nucleus is excluded if R > 10 µm.
  Every cell in `cells.parquet` has exactly one nucleus polygon, and pixel size is 0.2125 µm in all 21 sections.
- [AI] Excluded fraction per tissue: lung 0.98%, heart 0.62%, breast 0.48%, skin 0.35%, kidney 0.25%, pancreatic cancer 0.10%,
  liver 0.04%, pancreas 0.03%, tonsil 0.03%, mouse brain 0.03%, lymph node 0.01%. Highest single section: lung cancer 0.985%.
  Gallery: the excluded nuclei are mostly elongated or irregular shapes, plus some that look like merged segmentations.
- [AI] Polygon area / `cells.parquet` `nucleus_area` ≈ 0.91–0.93 in every section, consistent with the brief's note that the
  boundary polygons are simplified (the stored area is computed from the full mask).
- [AI] Side check (lung, breast rep1): 42% and 48% of R-excluded nuclei would still fit entirely inside the axis-aligned 20 µm
  square, because R > 10 tests a circle. The brief's R rule is kept unless the student decides otherwise.
  (A first version of this check reported 0 because of a row-alignment bug in the ad hoc script; R was recomputed independently
  and matches `boxsize.py` exactly.)
- Caveat to examine once labels exist: excluded nuclei are probably enriched for elongated cell types (fibroblasts, smooth muscle),
  so exclusion is not random by cell type, though it is under 1%.
- [Student] ⛔ Checkpoint decision: keep the brief's R > 10 µm rule (it doesn't depend on nucleus orientation, the difference is
  under 0.5% of nuclei, and it was fixed in advance), on the condition that exclusion is checked per cell type (see Required checks).

## Open decisions (from brief)
- [ ] Exact deadline (schedule assumes ~Dec 11).
- [x] Scheduler: Slurm (see Setup). Storage quota for crops: estimate after the first extraction.
- [ ] Optional held-out heart section.
- [ ] NuSPIRe as a reference embedding.
- [ ] Final cells per section (from pilot).
