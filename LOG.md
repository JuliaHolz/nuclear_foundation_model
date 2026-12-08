# LOG — MAE vs Expression Supervision

Decisions, surprises, and who wrote what (feeds the AI-use statement).
`[AI]` = written/run by Claude Code; `[Student]` = written/decided by the student.

## CURRENT STATUS / HANDOFF

**2026-12-08 ~01:00, updated by [AI].** Results freeze is Dec 8 (end of day); the student writes Dec 9–11. Older status blocks are in the dated entries below.

**Verdicts (all 4 held-out sections; Table 2 = `results/tables/table2_*`):**
- **P1 supported.** Reading 1 (kNN accuracy and balanced accuracy, judged pooled; student 2026-12-07). Pooled B − A: coarse +0.056 / +0.069, fine +0.051 / +0.046, all CIs exclude 0.
- **P2 not supported.** Half 1 holds everywhere (median r ÷ ceiling 0.21–0.29); half 2 holds in mouse brain and breast, fails in heart and tonsil.
- **P3 supported in 4/4.** A − B: integrated intensity 0.064–0.095, GLCM contrast 0.024–0.052.
- **Section-ID (Fig 4d) done.** B − A balanced accuracy +0.043 on average (CI excludes 0 in 12/14 panels); both trained models exceed random-init in 14/14.

**Figures/tables:** Fig 2 final (panel a = layout 1, student), Fig 3 final, Fig 4 final (a–d), Tables 1–2 final. NuSPIRe not added (student, 2026-12-07): use the `_noNuSPIRe` figure versions. **Fig 1: the student finishes it on Dec 8** (draft fixes, curated crop grid for panel a, schematic for panel c).

**Overnight runs (finished):**
- **P2 nucleus-only robustness: DONE** (2026-12-08 entry). Half 1 holds 4/4; half 2 holds in mouse, breast and (borderline, CI lower bound 0.0002) heart, fails in tonsil → rule 3/4 vs 2/4 whole-cell. Robustness only; P2 verdict unchanged.
- **Age side project** (student request; outside PLAN.md): data, segmentation, crops (13 regions, all = Table S4), embeddings and features DONE (2026-12-08 entries). Next step blocked on the student: H2 in `notes/age_prereg.md` and the mask-tightening decision; then the pre-registered analysis.

**Done tonight:** required exclusion-by-cell-type check (no lineage flagged; mouse neurons lose ~15% to the dim filter vs 1–4% for most glia), nucleus-only P2 code.

**Still to do (AI) before the freeze:** RESULTS.md (every cited number + run path; does not exist yet), README one-command reruns (done), P2 nucleus-only write-up (done), remove `*_DRAFT*`/`*_TEST*` figure files once the student confirms.

**Waiting on the student:** Fig 1; whether the age project gets a short pre-registration (predictions + pass/fail rules) before its results are looked at.

## Required checks (deferred until their inputs exist)
- [x] **Exclusion by cell type** (student, 2026-12-02; DONE 2026-12-07, see that entry: no lineage flagged): once held-out sections have coarse and fine labels, report the fraction
  removed per cell type and section by each filter: R > 10 µm, area < 8 µm², dapi_stretched < 0.15 (mouse brain loses most to
  the last one). Excluded nuclei have no image crop, but they have expression, so they can be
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

### Extraction (`src/extract.py`, `configs/extract.yaml`) — [AI] written; decisions below are AI choices within the brief
- Inputs verified on the files: DAPI = `morphology_focus.ome.tif` level 0 (single channel, uint16; every tier-1 bundle is XOA 1.x,
  with no multi-channel focus directory). Nucleus mask = `cells.zarr.zip` `masks/0`, same pixel grid as the image (mask centroids
  match boundary polygon centroids to < 0.3 px). Mask label = `seg_mask_value` (zarr v5) or the integer cell_id (zarr v4, breast,
  XOA 1.0.2); checked on 20 random cells per section, and the script stops if the check fails. The zarr v5 cell ids decode
  (hex digits → letters a–p) to exactly the `cells.parquet` ids, in the same order.
- Features: only `Gene Expression` rows are kept. Dropped types are recorded per file (negative control probe/codeword,
  unassigned/blank codeword). Panel sizes seen so far: mouse brain 347, breast 280, tonsil 377, pancreatic cancer 474.
- Crop geometry: the 112 × 112 output grid is sampled directly from the native image around the mask centroid (bilinear
  for the image, nearest neighbour for masks). This equals "crop natively then resize" but keeps the centre sub-pixel exact and the
  scale exactly 20 µm / 112 px.
- Mask: dilated by 2 output px (~0.36 µm; the brief says 1–2 px), minus pixels labelled as any other nucleus, so neighbours are never
  visible even where nuclei touch. The stored mask is this dilated mask (also used for zeroing and for MAE foreground).
- Normalisation: exact 99.5th percentile of all within-nucleus pixels in the section (histogram of the whole level-0 image under
  `masks/0 > 0`), stored in the h5 attrs and `data/meta/norm/<section>.json` (merged into `norm.json` later).
- Min-area filter: area is stored per nucleus and the threshold is applied when the dataset loads, so it can be chosen from the
  histograms without re-extracting. Not yet chosen.
- Order: eligible nuclei are permuted with seed = hash(config seed 0, section); training sections store the first 100,000, held-out
  sections store all.
- Implementation: tifffile's lazy zarr view needs zarr ≥ 3, but the mask zarrs are read with zarr 2, so the image level 0 is read
  into memory (breast 11 GB; jobs request 64 GB) and the mask is read in 4,096-row strips.
- Test (mouse 2.5 mo, 2,000 nuclei): row sums equal stored totals; nucleus counts never exceed cell counts; every pixel outside the
  mask is 0; native mask area equals XOA `nucleus_area` (median 40.8 µm²); 0.4% of in-mask pixels saturate at 255 (expected above
  p99.5); 1 of 2,240 candidates was dropped for crossing the image edge. Visually: crops are centred and neighbours removed.
  Upstream segmentation sometimes merges two touching nuclei, which is left as is.
- [Student] Raw bundles are **kept permanently** (deviation from the brief, which says delete after extraction and spot check):
  "we have plenty of space and I might want to use these datasets for another project later." 38 GB in `data/raw/`; never delete.

### Pilot + held-out mouse extraction (2026-12-02)
- [AI] Stored: mouse 2.5 mo 58,167 (all eligible; fewer than the 100k cap), tonsil 1, lung cancer and breast rep1 100,000 each,
  held-out mouse 5.7 mo 58,621 (all). 1–3.5 min per section. Storage ~2 KB per nucleus.
- [AI] Every section passes `src/spotcheck.py`: row sums equal stored totals; nucleus counts ≤ cell counts everywhere; pixels outside
  the mask are 0; native mask area equals XOA `nucleus_area`; 0.4–0.5% of in-mask pixels saturate at 255.
  Section scales (DAPI p99.5): mouse 2723 / 2767, tonsil 4976, lung 4536, breast 2762.
- [AI] Reproducibility: the full mouse 2.5 mo run reproduces the 2,000-nucleus test exactly (same ids and order, identical
  images, masks and counts). The switch from skimage to scipy dilation changed nothing.
- [AI] Breast: 3.3% of cells have < 10 counts (280-gene panel); the other sections lose < 1% to the counts filter.
- [AI] "Mask touches crop edge" (own undilated mask reaches the 112 px border despite R ≤ 10 µm, because the polygon is
  simplified relative to the mask): lung 46/100k, breast 18/100k, mouse 2. Negligible; kept.
- [AI] Visual: crops are centred and isolated, including in dense tonsil. Dense tonsil masks are sometimes jagged or wedge-shaped
  (upstream segmentation). Breast has some faint or blurry nuclei (2D focus image, thick tissue) and an occasional textureless blob.
  All are left as is: they are real properties of the data, which both models see equally.
- [AI] Min-area: the area histograms (`results/extract/area_hist_pilot.png`) are smooth with no separate debris peak. The minimum is
  3.2–3.7 µm² in every section, which looks like the segmentation's own floor. The gallery of the smallest nuclei
  (`small_nuclei_gallery.png`) shows mostly dim, smooth, real-looking nuclei, probably grazed by the section cut or out of focus,
  not debris. Median counts < 5 µm²: 18–106 vs 50–243 overall. Proposal: **5 µm²** (drops 0.2–0.4% per section); the choice is
  mostly nominal because the data shows no natural cutoff.

### Small nuclei are often segmentation problems → min area 8 µm² + visibility filter (2026-12-02)
- [Student] Asked to see raw context next to the background-removed crops, to check whether small nuclei are segmentation issues.
  [AI] `scripts/small_nuclei_raw_gallery.py` → `results/extract/small_nuclei_raw/` (12 nuclei per pilot section: 8 < 5 µm²,
  4 at 5–8 µm²; raw at section scale, raw contrast-stretched, stored crop; XOA outlines).
- [AI] Finding (by eye, 48 nuclei): a large share of small "nuclei" are segmentation problems: (a) fragments split off a
  neighbouring nucleus (slivers or caps, clearest in lung); (b) outlines with no visible nucleus in the 2D focus image (common in
  mouse brain, often with 100–300 transcripts, i.e. probably real cells whose nucleus is out of the focal plane); (c) in dense
  tonsil, outlines filling the gaps between nuclei. A minority are real small bright nuclei. The problems continue into 5–8 µm².
  **This corrects the earlier reading** of the crop-only gallery as "mostly real, dim nuclei": without raw context, a dim real nucleus
  can't be told apart from an empty outline.
- [Student] Decision: min mask area **8 µm²** (drops 2.6–4.3% per pilot section), plus a minimum-intensity filter with the
  intensity "stretched to the crop".
- [AI] Implementation of that intensity (interpretation stated to the student): `dapi_stretched` = median raw DAPI inside the
  nucleus's undilated mask, stretched to its 30 µm context window, (median − p0.5) / (p99.5 − p0.5), i.e. its value in the
  "raw, stretched" gallery panel. ~0 = the mask sits on background; a faint but distinct nucleus still scores high.
  Known weak spot: a faint nucleus next to very bright neighbours scores low. Also stored: `dapi_median_rel` (median / section scale)
  and the raw window percentiles. Both filters are applied at load time; crops are unchanged (byte-identical on the 2,000-nucleus
  test).
- [AI] Extractor's mask-label safety check made more direct: the assigned label must be the majority mask label inside the
  rasterised XOA polygon (200 cells per section). The old centroid-distance check (< 2 px) wrongly failed tonsil 2 and breast rep2,
  where the simplified polygon spills onto a touching neighbour; for both failing cells the label was confirmed correct (polygon
  majority label, IoU 0.73 / 0.84). The other sections had passed the stricter check, and nucleus order is drawn before the check,
  so it is unchanged.
- [AI] Skin 1: 33% of cells have < 10 counts (46,028 of 68,476 pass), so only 45,794 nuclei are stored. Noted for Table 1.

### Visibility threshold (2026-12-02)
- [AI] `scripts/visibility_gallery.py` → `results/extract/visibility/`: pilot nuclei ≥ 8 µm² binned by dapi_stretched, with raw
  context. By eye: < 0.10 is almost all empty outlines or tonsil gaps; 0.10–0.15 is mixed (real faint nuclei alongside slivers and
  gaps); ≥ 0.15 is mostly real. Fraction < 0.10 / < 0.15 among nuclei ≥ 8 µm²: mouse 3.0% / 9.1%, tonsil 0.2% / 1.0%, lung
  1.6% / 4.8%, breast 0.7% / 3.1%. AI recommended 0.10 (to keep faint real nuclei).
- [Student] Decision: **dapi_stretched ≥ 0.15**.
- [AI] Retention after both filters (all 21 sections): 87–95% of stored nuclei. Mouse brain 87–89% (8–10% to visibility),
  human sections 90–95%. Held-out: tonsil 2 776,017, breast rep2 787,969, mouse 5.7 mo 52,150, heart 23,318.
- Known limitation: neither filter removes bright fragments split off a bright nucleus (they score high on visibility). Left
  as is: they seem a small share, and both models see them equally.
- Panel sizes from the feature files: mouse brain 347, breast 280, liver cancer and pancreatic cancer 474, all other human
  multi-tissue 377.

### Panels and gene vocabulary (`src/panels.py`, 2026-12-02) — [AI]
- A panel = the exact gene set of a section's 'Gene Expression' features. Tier 1 has 4 panels: P0 human 280 (breast rep1/rep2,
  "Xenium Human Breast GEX"); P1 human 377 (11 multi-tissue sections); P2 human 474 (liver cancer, pancreatic cancer,
  "Multi-Tissue + Add-on"); P3 mouse 347 (6 AD time-course sections, "Mouse_Brain_With_Addon", 248 predesigned + 99 custom).
- P1 ⊂ P2 (P2 = P1 + 97 add-on genes). Breast shares 131 genes with P1 and 137 with P2. Human vocabulary 617 genes, mouse 347,
  kept separate (brief).
- The 5 `gene_panel.json` md5 groups seen at download collapse to 4 gene sets: the two P1 groups differ only in metadata
  (XOA panel name "Human Multi-Tissue and Cancer Gene Expression" vs "Xenium Human Multi-Tissue and Cancer Gene Expression").
  The brief's expectation of one 377-gene panel for all 13 multi-tissue sections was wrong: 2 of them use the 474-gene add-on panel.
- Checks: no duplicate gene names; no control-like names (blank, negcontrol, unassigned, …) among the genes.

### Model code and smoke test (2026-12-02, session 2) — [AI] wrote all model code
- `src/dataset.py`, `src/encoder.py`, `src/heads/{mae,expression}.py`, `src/train.py`, `slurm/train.sbatch` (commit d416765 and
  later). Expression index space: human genes 0–616, mouse 617–963 (separate embeddings). Validation: 2% per section by whole 200 µm
  blocks. Same AdamW betas (0.9, 0.95) and grad clip 3.0 for both models (symmetry; brief gives lr/wd/batch only). Weight decay is not
  applied to biases, norms, position/CLS/mask tokens, the per-panel intercepts or the log-dispersions.
- Parameter counts: encoder 21.4M; MAE decoder 3.3M; expression head 0.58M (below the brief's ~1–1.5M estimate because the
  vocabulary is 964 genes: MLP 0.33M + gene embeddings 0.25M + per-panel intercept/dispersion tables).
- Smoke test 1 (1,000 nuclei, augmentation on, 1,500 steps, lr 5e-4, L40S): no errors, no NaNs, gradient norms 0.04–0.24. On
  training cells, expression NLL vs intercept-only vs noise floor (μ = observed counts): P0 0.509 / 0.577 / 0.356, P1 0.374 / 0.432 /
  0.274, P3 0.695 / 0.799 / 0.539, so it learns from the image but does not memorise. MAE 0.0131 vs per-patch-mean oracle 0.0116.
  Bugs found: per-head losses were never logged (off-by-one), fixed; GPU utilisation was missing (installed nvidia-ml-py).
- [Student] Pilot check 2 (MAE baseline): use the **fair (non-oracle) baseline**, which predicts each hidden foreground patch as
  the mean of the image's visible nucleus pixels. The brief's "each patch's mean intensity", taken literally, is an oracle (it is given
  the hidden patch's true mean); it is reported alongside as `val_mae_patchmean_oracle`.
- Smoke test 2 (no augmentation, 5,000 steps, L40S): both pipelines can overfit. Expression training loss 0.77 → 0.28 while
  validation NLL rose above intercept-only (memorising 980 cells, as intended). MAE validation 0.0062 vs fair baseline 0.042 and
  oracle 0.0087. GPU utilisation 95–99%.
- Pilot probe script tested on the smoke encoders (not a result; 980 training cells): kNN balanced accuracy random 0.144,
  smoke_mae 0.184, smoke_expr 0.170, chance 0.067.

### Cell-type labels of held-out sections (2026-12-02) — [AI] cell-typing worker (sub-agent) wrote and ran all of this
- Code: `src/eval/labels.py`, `configs/labels.yaml`, `slurm/labels.sbatch`, `scripts/write_proposed_names.py`. Outputs:
  `results/labels/<section>/<A|B>/` (umap.png, dotplot_{fine,coarse}.png, markers_*.csv, sizes.csv, proposed_names.csv;
  labels.parquet and the graph/UMAP caches are gitignored). Cells: all with ≥ 10 panel counts (not only stored crops), so
  filtered-out nuclei also get labels for the per-type exclusion check.
- [AI] Gene split: per panel, sorted genes, `numpy.random.default_rng(seed).permutation`, first ceil(n/2) → A;
  seed = int(sha256("genesplit:0:<panel_id>")[:8], 16). P0 140/140, P1 189/188, P2 237/237, P3 174/173. Frozen before any clustering.
- Pipeline: normalise to the half's total × 1e4, log1p, PCA 30, kNN 15, Leiden (igraph, 2 iterations) res 1.0 = fine, seed 0.
  UMAP (display) on ≤ 200k cells; Wilcoxon markers on ≤ 100k cells.
- [AI] Surprise: `sc.pp.neighbors` fails (scanpy 1.11.5 calls `csr_array.getnnz`, gone in this scipy). kNN graph built directly
  with the same construction as scanpy's method="umap" (pynndescent → `umap.umap_.fuzzy_simplicial_set`).
- [AI] Surprise: pynndescent with n_jobs=-1 is non-deterministic (heart A 4/15 vs 3/16 coarse/fine clusters from one config).
  Set n_jobs=1; all labels deleted and rerun before naming. Heart A rerun twice: identical.
- **Deviation 1 (needs student approval): no scaling before PCA.** With unit-variance scaling (clip 10) heart A gave 18 coarse /
  44 fine clusters, many of them small islands defined by implausible rare-gene combinations (e.g. MKI67 + CD274 + ANPEP + CDH16), at
  median 40–60 counts, so not a low-count artefact. Without scaling: coherent lineages (`results/labels_variants/noscale/`).
- **Deviation 2 (needs student approval): coarse labels = the lineage named for each fine cluster**, not Leiden at a coarse
  resolution. Leiden res 0.3 gave only 4 clusters on heart A and merged macrophages with smooth muscle. Named lineages keep coarse
  and fine nested with no per-section resolution tuning. The res 0.3 clusters stay in labels.parquet for reference only.
- Names: proposed by the AI from each half's own markers (`proposed_names.csv`: fine name, coarse lineage, confidence
  high/med/low, supporting markers). **Not yet reviewed by the student.**
- Surprises for the review: breast A has no T-cell cluster (CD3E/PTPRC are in half B); heart B does not separate macrophages
  (CD68/LYVE1/MRC1 in half A), heart A misses the mesothelial cluster seen on B; P1 has no classic cardiomyocyte markers
  (TNNT2/MYH7/RYR2/TTN absent), so all cardiomyocyte names are med/low; spill-over of abundant transcripts (DES/FHL2/PTGDS across
  heart clusters; tonsil A cluster 18, 111k cells, is B cells with T-cell transcripts); mouse B has no separate OPC cluster
  (Pdgfra/Cspg4 in half A); tiny clusters (breast B 17–20, tonsil B 19; 18–27 cells) named Unresolved.
- [AI] **Cross-half agreement check** (main thread; `results/labels/agreement/`): the same cell gets the same coarse name on halves
  A and B for 55% (heart), 68% (mouse 57), 50% (tonsil 2), 63% (breast rep2) of cells; coarse ARI 0.20 / 0.64 / 0.22 / 0.39; fine
  ARI 0.09 / 0.47 / 0.16 / 0.11. Agreement rises with counts (lowest → highest count quartile: heart 0.41 → 0.67, mouse 0.66 → 0.74,
  tonsil 0.30 → 0.60, breast 0.39 → 0.76), so sparse halves explain part of it, but not all: e.g. tonsil A "Fibroblast" (118k cells)
  maps to B "Fibroblast" for only 7%; heart A "Myeloid" maps to B Cardiomyocyte/Fibroblast. Matters because the evaluation trusts
  labels from one half while measuring expression on the other.
- Minor code note (main-thread review): in `labels.py` the marker subsample uses the same rng after the UMAP subsample, so the
  marker subsample changes if umap.npz is cached but markers are not. All 8 final runs were fresh, so outputs are consistent.
- [Student] **Label design change (before any metric was computed):** P1 (cell-type separation) uses labels clustered on **all
  panel genes** (`results/labels/<section>/all/`). P2 (within-type expression) keeps the A/B gene split. Reason (discussed with the
  student): the split exists to stop labels leaking the genes being predicted, which only matters for P2; for P1 it buys nothing
  (Model B was trained on all panel genes, halves included) and costs label quality (low cross-half agreement above). Possibly
  restrict P2 to cells whose coarse type agrees across halves; to be decided at the next review. [AI] added the "all" mode to
  labels.py.

### Pilot runs (2026-12-02) — [AI] ran; 4 pilot sections × 25,000 nuclei = 100k pool, 1 GPU-hour each (H100)
- pilot_mae: 38,047 steps (398 epochs), 10.5k img/s, 17.9 GB, GPU util 94%. Validation MAE still falling at the end: 0.0052 vs fair
  baseline 0.063 and oracle 0.0124.
- pilot_expr: 31,827 steps (166 epochs), 4.3k img/s, 18 GB, GPU util 95%. Preempted twice; resumed from state.pt both times
  (resume path tested in production). Validation NLL best around step 6,500 (~34 epochs): P1 0.398 vs intercept 0.434, P3 0.759 vs
  0.790, P0 0.577 vs 0.584. It then overfits; by the end it is worse than intercept-only on all panels (P1 0.548, P3 1.029, P0 0.793).
  Expected with 166 passes over 100k cells; the full run is planned at ~20 epochs on far more cells. Checkpoint encoder_020.pt
  (~33 epochs) is near the validation optimum.
- [AI] Bug: train.py's `elapsed` did not synchronise CUDA, so it counted CPU launch time only (pilot_mae logged 0.27 h for ~1 h
  wall). Steps (timing probe) and img/s (wall clock) were unaffected; the max_hours cap and reported hours were wrong. Fixed (90c8f33).
- Pilot check 4 (kNN probe, sanity only, never reported; `results/pilot/pilot_probe.json`): 5,000 mouse 57 nuclei, 15 rough
  all-gene Leiden clusters, balanced accuracy (pooled / CLS): chance 0.067; random init 0.143 / 0.144; pilot_mae 0.235 / 0.231;
  pilot_expr final 0.241 / 0.247; pilot_expr encoder_020 (~33 epochs) 0.260 / 0.245. Both objectives learn cell-type information;
  the gap between them is too small to read from one seed and rough labels.
- [AI] Loader rewrite (`src/dataset.py`, at student's request): Tier 1 training is only 1.24M nuclei after filters (17 sections,
  extraction cap 100k each; ~18 GB in RAM), so RAM was not the actual limit; the 9.3M N_total from calibration exceeds the data
  available. Loader now sizes arrays from metadata first, fills preallocated arrays reading 32k-row slices (no full-section reads, no
  concatenation copy), stores counts as uint16 (range-checked), and stops with a clear error if the arrays would exceed 80% of the
  Slurm allocation. ~14.9 KB per nucleus. Verified byte-identical to the old loader (arrays, splits, batches) on the pilot set (cap
  25k) and on 2 uncapped sections (`scratch/loader_test/`, job 31410266).

### Tier 2 preparation (2026-12-02) — [AI]
- [Student] Tier 2 go: download Tier 2 and train both full models on Tier 1 + Tier 2 training sections. Student supplied
  `data/meta/xenium_dataset_download_commands_tier2.txt`.
- [AI] Panel ids are now stable (`src/panels.py`): gene sets already in panels.json keep their id (gene split, labels and runs are
  keyed by it); new gene sets get the next ids. Rerun on Tier 1 gives an identical panels.json; tested on a copy with swapped ids
  and one panel treated as new (ids followed the old file; the new panel got the next id). gene_vocab.json stays the sorted union, so
  vocabulary indices will shift when Tier 2 adds genes (pilot expression heads only; encoders unaffected).
- [AI] Tier 2 bundle metadata (experiment.xenium read from each zip; `scratch/tier2/peek.jsonl`, member lists in
  `data/meta/zip_members/tier2/`): 33 bundles readable by range. Two (mFemur formic acid, mFemur EDTA) could not be: a range request
  near the end of an uncached CDN object returns no bytes until the CDN has pulled the whole file (start-of-file ranges return in
  0.1 s). Those two are downloaded whole (`slurm/fetch_full.sbatch`; zips kept in data/raw/<section>/full/) and the needed members
  extracted locally with CRC checks.
- **Breast duplicate:** the 1.0.2 and 1.3.0 `Xenium_V1_FFPE_Human_Breast_IDC_With_Addon` bundles are the same section (slide 0002807,
  same run, region and area to 0.001%; QC nearly identical: median transcripts/cell 123 vs 119, Q20 decoded 0.794 vs 0.779).
  [Student] keep the **1.0.2** bundle as Human_breast_custom_xenium_IDC; Human_breast_add_on_xenium excluded (sections.csv tier =
  excluded). Reason: same pipeline version as both Tier 1 breast sections, including held-out rep2. Which Table S3 name each bundle
  belongs to is inferred (1.0.2 folder = the page that also holds the 1.0.2 ILC add-on), not verified.
  The extra pre-designed `Xenium_V1_FFPE_Human_Breast_IDC` bundle in the commands file is a different slide (0002429), not in Table
  S3, so not used. Held-out breast rep2 is slide 0002169 (run "large sections"): no Tier 2 slide is the held-out section.
- [AI] Mapping: `scripts/map_urls.py` (tier 2 entries, version-qualified keys) -> `data/meta/url_map_tier2.csv`; download_urls filled
  for 33 tier-2 rows of sections.csv. Fetch: 8 parallel groups (`slurm/fetch_group.sbatch`, ~8 GB each, 68 GB of members) + the two
  whole bundles (30 GB).
- [AI] XOA 2.0 bundles (8 sections) store focus images as morphology_focus/morphology_focus_NNNN.ome.tif, one per channel.
  `extract.find_dapi` uses channel 0000 only if its OME channel name says DAPI (10x documents 0000 = DAPI; checked, not assumed);
  the description is stored in the h5 attrs `dapi_file`.

### Full-run decisions (2026-12-02, 21:45) — [Student] decided; [AI] wrote the criteria below before any Tier 2 extraction
- [Student] Cap **400k nuclei per training section** (was 100k). Tier 1 training sections are re-extracted; rows are drawn in a
  fixed seeded order, so the cap only extends each section's stored prefix. Estimated ~9.1M training nuclei, ~127 GiB in RAM.
- [Student] Held-out set is **final**: Human_heart_nondis_xenium, Mouse_brain_coronal_xenium_57, Human_tonsil_xenium_2,
  Human_breast_idc_xenium_rep2 (heart role changed heldout_optional -> heldout). Everything else trains.
- [Student] If extraction looks OK, the AI starts both full runs overnight without waiting for the student. Try mit_normal_gpu
  (6 h limit, long queues); if the jobs sit in the queue too long, switch to mit_preemptable.
- [AI] Budget: fixed step counts = 12 h × each model's steady-state training throughput in its H100 pilot (logged img/s),
  so GPU type, queue and preemption cannot change either budget. Runs are chained 6 h jobs that resume from state.pt.
- [AI] **Go/no-go criteria for extraction (fixed now, before seeing Tier 2):** a section is used if
  (1) extraction finished and its mask-label check passed (majority label in the polygon on 200 cells, built into extract.py);
  (2) for XOA 2.0, the DAPI file's OME channel name says DAPI;
  (3) ≥ 70% of stored nuclei pass the load-time filters (Tier 1 range 87–95%);
  (4) the DAPI normalisation constant is > 0 and the spot-check figure shows nuclei centred in their masks (AI looks at it).
  A failing section is excluded and logged; training goes ahead with the rest. If more than 4 sections fail, or any check fails in
  a way that suggests a pipeline bug (rather than one bad section), stop and wait for the student.
- [AI] Queue rule: if a mit_normal_gpu training job has not started within 2 h of submission, cancel it and resubmit the
  run to mit_preemptable.
- [AI] Surprise (overnight): all XOA 2.0 extractions failed at first: their cells.zarr is format v6, with no `seg_mask_value`;
  nucleus polygons are a separate list (`polygon_sets/0`, with `cell_index`), so a cell can have 0, 1 or several nuclei (pancreas
  multimodal: 4,171 / 131,826 / 4,654 of 140,702 cells). Convention checked empirically, not assumed (`scratch/zarr6/probe.py`):
  masks/0 label = nucleus index + 1 = `label_id` in nucleus_boundaries.parquet on 300/300 random nuclei (cell index + 1: 0/300).
  **Decision [AI], within the brief's "one nucleus per crop":** in v6 sections only cells with exactly one nucleus are eligible
  (new funnel step `single_nucleus`; ~3% of cells in pancreas). Polygons of multi-nucleus cells would otherwise be merged into one
  shape by polygon_stats. Extraction now also checks label_id == nucleus index + 1 on every polygon row. v4/v5 sections unaffected
  (all cells count as single-nucleus). Commit c7a4172; the 6 failed sections were resubmitted.
- [AI] Second fix (a8c3e7e): in multimodal XOA 2.0 bundles each per-channel file carries OME-XML for the whole 4-channel set,
  so the DAPI check now reads the TiffData file->channel mapping (morphology_focus_0000 -> channel 0 'DAPI' in all of them), and the
  image is read from the file's own pages (is_ome=False; otherwise tifffile returns [4, H, W] with zeros for absent files). New
  reader verified pixel-identical to the old one on a 1.0.2 and a 1.9 file. Lung multimodal (pre-release XOA 2.0.0.6) has no
  label_id column; its labels rely on the standard 200-cell polygon check. DAPI-only 2.0 sections (ovarian, colorectal, PDAC, lung
  add-on) had already extracted correctly with the first fix.

- [AI] **Extraction go/no-go (2026-12-02, ~23:30): all 50 training sections pass the four pre-registered criteria**
  (`results/extract/qc_full.csv`): extraction finished with label checks; XOA 2.0 DAPI channel confirmed; filter retention 83–98%;
  norm constants > 0; spot checks (`results/extract/<section>/spotcheck.png`, montages in `results/extract/montage/`) show crops
  centred on their masks. Tier 1 re-extractions at 400k keep the exact 100k-cap rows as their prefix (all 17 checked).
  9,233,037 training nuclei pass the filters. Panels rerun: 19 panels, P0–P3 unchanged (gene split and labels unaffected);
  vocabulary 1,816 human + 791 mouse genes.
- [AI] Observation, not acted on: in mouse bone 2 and 3 (and, dimmer, human bone marrow 3) more than half the raw spot-check views are
  blurred, with no visible nuclear structure (decalcified bone). A post-hoc focus metric (`scripts/focus_qc.py`,
  `results/extract/focus_qc.csv`: Laplacian variance in the mask / mean²) does not separate them cleanly: it ranks mouse colon
  lowest although its crops look sharp, and lymphoid tissue (incl. held-out tonsil 2) low, so it confounds blur with nucleus size
  and texture. **Kept all 50 sections:** they meet the criteria fixed before seeing the data, excluding them would be a rule
  made after the fact, and both models see identical data. Flagged for the student as a known limitation / possible sensitivity
  analysis (e.g. retrain without bone sections) — not part of the plan unless the student decides so.
- [AI] Spot-check script fixed to read XOA 2.0 per-channel files with extract.open_image.
- [AI] Full runs launched: `configs/full_mae.yaml` (449,000 steps, batch 1024, ≈50 epochs) and `configs/full_expr.yaml`
  (361,500 steps, batch 512, ≈20 epochs), generated by `scripts/make_full_configs.py` (asserts that the two differ only in
  name, heads, lr, batch and budget). Each as 4 chained 6 h jobs on mit_normal_gpu (H200), `scripts/submit_chain.sh`.

## Open decisions (from brief)
- [ ] Exact deadline (schedule assumes ~Dec 11).
- [x] Scheduler: Slurm (see Setup). Storage quota for crops: estimate after the first extraction.
- [x] Optional held-out heart section: held out (student, 2026-12-02).
- [ ] NuSPIRe as a reference embedding.
- [x] Final cells per section: cap 400k (student, 2026-12-02).

### 2026-12-03 00:46 [AI] Full runs moved to mit_preemptable (queue rule)
The mit_normal_gpu chains (31423568… / 31423574…, submitted 22:44) were still pending at the 2 h deadline (00:44), with Slurm's estimated start at 19:30 today. Per the queue rule above they were cancelled (no run directory had been created, nothing lost) and resubmitted with `scripts/submit_chain.sh configs/full_X.yaml 2 mit_preemptable --gres=gpu:h200:1` (24 h limit, requeue on preemption, resume from state.pt): full_mae 31434410 → 31434411, full_expr 31434413 → 31434415. `sbatch --test-only` estimated a start of about 01:44. Configs unchanged; GPU type only affects wall time, since the budget is a fixed step count.

### 2026-12-03 04:55 [AI] full_mae first job hung in the loader; restarted on another node
- **What happened.** full_mae job 31434410 (node4802, started 01:33) passed the loader's metadata pass (9,233,037 nuclei; 130.6 GiB of arrays out of a 256 GiB limit). After that it logged nothing for 3 h 15 min.
- **Evidence it was hung.** The GPU was at 0%, and one CPU core at 100%. The process had read only 9.3 GB of the 17 GB h5 set and was on Human_ovarian_cancer_xenium.h5. Its read counter (rchar) did not change over 30 s, so it was spinning, not doing I/O. py-spy could not attach (ptrace not permitted), so the cause is unknown.
- **The same code works on another node.** full_expr job 31434413 (node4803, same git 8f9b5ae, same files) finished the same loading in 33 min and is training normally: step 99,000 at 04:48, 6,470 img/s on H200, loss 0.55 → 0.45.
- **Action.** Treated as a node- or job-specific hang. Cancelled 31434410; it had not reached a training step, so nothing was lost. The chain's next job, 31434411, now starts and excludes node4802. Added a new final chain job, 31452410 (also excluding node4802). No code or config change.
- **Follow-up.** If the hang happens again on another node, add per-section progress logging to pass 2 of the loader and investigate (the next suspects are page-fault and transparent-hugepage stalls when filling the large preallocated arrays).

### 2026-12-03 05:35 [AI] full_mae: preemptions and a CUDA init failure on node3101
- **Two preemptions.** Job 31434411 ran on node3101 and was preempted twice while loading (04:53–04:58 and 05:03–05:04).
- **Third start, then failure.** On its third start (05:20) the loader finished in 9 min (9,040,713 train / 192,324 val). It then failed with `RuntimeError: Unexpected error from cudaGetDeviceCount() ... Error 919` when the model was moved to the GPU.
- **Likely a node problem.** node3101 runs driver 620.70.06. The working full_expr node (node4803) and node4802 run driver 595.112.07. The env has torch 2.15.0+cu132.
- **Action.** Treated as a node problem. The next chain job, 31452410, now excludes node4802 and node3101, and a spare job, 31454812, is chained behind it. No code or config change. No MAE training step has been taken yet.
- **Expression run unaffected.** full_expr validation at step 130,000: val_expression 0.4291. The model's NLL is below the per-panel intercept baseline on every panel.

### 2026-12-03 11:25 [AI] full_expr finished
- **Completion.** Job 31434413 (node4803, git 8f9b5ae) completed at 10:39: step 361,500 / 361,500, 7.92 h of training (20.5 epochs), with no preemptions.
- **Outputs.** `results/runs/full_expr/`: encoder.pt, heads.pt, checkpoints encoder_010…100, final_val.json, val_gene_r.csv. The spare chain job 31434415 exited without doing anything, as designed.
- **Final validation.** val_expression 0.4272 (minimum 0.4260 at about step 280k, a slight late rise). Negative-binomial NLL is below the intercept-only baseline on all 19 panels, by 1.7% (P14) to 12.6% (P1).
- **Per-gene Pearson r** (val cells, 7,260 panel-gene pairs): median 0.149, mean 0.174, IQR 0.059–0.256, max 0.876.
- **Not yet within-type.** These are pooled over cell types. They are the training-time check, not P2.
- **MAE.** full_mae is running (job 31452410), at step 213,000 / 449,000 at 11:21.

### 2026-12-03 17:23 [AI] full_mae finished
- **Completion.** Job 31452410 (node4900, git 9e35932) completed at 17:22: step 449,000 / 449,000, 11.12 h of training (~51 epochs), with no preemptions. Throughput was ~10,900–11,800 img/s on H200. The spare job 31454812 exited without doing anything.
- **Outputs.** `results/runs/full_mae/`: encoder.pt, heads.pt, checkpoints encoder_010…100, final_val.json.
- **Final validation.** Reconstruction MSE on hidden foreground patches: val_mae 0.00498, still falling slowly at the end:

  | step | 10k | 80k | 160k | 240k | 320k | 400k | 449k |
  |---|---|---|---|---|---|---|---|
  | val_mae | 0.00671 | 0.00558 | 0.00546 | 0.00534 | 0.00519 | 0.00502 | 0.00498 |

- **Against the baselines.** It beats the non-oracle baseline (each hidden patch predicted by the mean of the visible nucleus pixels, 0.0633) by ~13×. It also beats the oracle that knows each hidden patch's true mean (0.0127) by ~2.5×, so it reconstructs within-patch structure, not just patch brightness.

### 2026-12-04 [Student] Figure decisions (figure walk-through with the AI)
- **Fig 1**
  - Panel b covers all 54 sections (50 train + 4 held-out).
  - Panel a: the student curates the grid later. The AI provides, per nucleus, a raw DAPI context image with the crop box plus the zeroed crop.
  - Panel c (schematic): drawn by the student.
  - Extra panel: the AI drafts a figure showing the fraction removed by each filter, per tissue (in progress, background worker).
- **Fig 2 (P1)**
  - Main figure: kNN accuracy and probe balanced accuracy. Supplementary table: macro-F1, silhouette, ARI/NMI.
  - Panel a: make both layouts so the student can choose. (1) Dot plot of embeddings × {coarse, fine}, one dot per held-out section, mean ± CI, with a B − A paired-difference inset. (2) One facet per section × level.
  - Panel a: draw chance reference lines (1/K for balanced accuracy; the majority-class rate for kNN accuracy).
  - Panel b: UMAPs of the mouse brain held-out section (Mouse_brain_coronal_xenium_57) for A, B and random-init, coloured by the all-gene labels.
  - **NuSPIRe is included as a reference embedding.** Every figure that shows it is also made without it, so the student can decide whether it goes in the paper. This resolves the open decision "NuSPIRe as a reference embedding" for now, pending that final choice.
- [AI] **Note on NuSPIRe preprocessing.** Weights are on disk in the separate NuSPIRe audit project (`../nuspire-audit/data/raw/hf_nuspire/`). Its exact input recipe is not confirmed there: the NuCorpus recipe match failed and the working hypothesis is per-crop min-max on an unzeroed native crop, resized to 112. NuSPIRe never saw zeroed crops, so it gets unzeroed crops with its own normalisation. That recipe must be fixed and logged before embedding, and stated as a limitation of the reference row.

### 2026-12-04 [AI] Held-out embeddings started
`slurm/embed.sbatch` (job 31652640, mit_preemptable, resumable per output file): `src/embed.py` with full_mae/encoder.pt, full_expr/encoder.pt and random init (seed 0, the same init as training) on the 4 held-out sections. Only nuclei passing the load-time filters are embedded:

| section | nuclei |
|---|---|
| heart | 23,318 |
| mouse brain 57 | 52,150 |
| tonsil 2 | 776,017 |
| breast rep2 | 787,969 |

Mean-pooled and CLS are both saved, in `results/embed/<section>/<encoder>.npz` (gitignored, ~5 GB). Not yet embedded: NuSPIRe (recipe pending) and intermediate checkpoints. Model B head predictions will come with the P2 code.

### 2026-12-04 [Student] Measure label leakage before choosing the P2 label design — design fixed before running [AI wrote]
- **Question.** If P2's cell-type labels are clustered on the same counts P2 evaluates (the student's proposal: broad types, all genes, no split), how much does the type label's R² for a gene go up just because the label saw that gene's counting noise?
- **Data.** For each held-out section (4): cells with ≥ 10 panel counts, all panel genes (as in src/eval/labels.py).
- **Thinning.** x1 ~ Binomial(x, 0.5) per cell and gene (seeded per section); x2 = x − x1.
- **Clustering.** The same pipeline as configs/labels.yaml (normalise to total × 1e4, log1p, no scaling, PCA 30, kNN 15 with n_jobs=1, Leiden igraph 2 iterations, seed 0). Run separately on x1 → labels L1 and on x2 → labels L2, at Leiden resolutions 0.1, 0.3 and 1.0 (broad → fine).
- **Evaluation.** On half 2, y = log1p(x2_g / total(x2) × 1e4). R² = between-type variance fraction of y (the in-sample type-means model; N ≥ 23k cells and K ≤ ~40 types, so overfitting is negligible).
  - R²_indep(g): labels L1, which never saw x2.
  - R²_same(g): labels L2, made from the evaluated counts; this is the leaky case at equal depth.
  - Leakage(g) = R²_same − R²_indep, averaged with the mirror direction (evaluate on x1 with L2 vs L1).
  - Also: the ratio of within-type variance, same/indep.
- **Gene sets.** All genes detected in ≥ 5% of cells (the brief's P2 set); the top 50 by within-type variance under the independent labels (the P2 headline); and the 20 genes with the highest R²_indep (markers).
- **Proposed reading, before seeing numbers.** "Negligible" if, at res 0.3, median leakage on the top-50 genes is < 0.01 absolute R² and < 10% of median R²_indep in every section; otherwise "substantial". The student makes the final call.
- **Caveat.** This measures leakage at half depth. The no-split design would cluster at full depth, where each gene's noise is relatively smaller, so leakage there is probably similar or somewhat lower. Uses no embeddings and no P2 outcome.
- **Outputs.** `results/leakage/`.

### 2026-12-04 [AI] Figure 1 inputs: radius for all 54 sections, crop pool, draft filter panel
Student request: panel b covering all sections; a pool of raw/zeroed image pairs for panel a (the student curates the grid); a draft "nuclei removed per filter" panel. The student draws the schematic (panel c).

**Code and jobs.** `scripts/fig1_section.py` runs per section on Slurm array 31650571, plus tests 31649553 (mit_preemptable). Plots are in `notebooks/fig1b_radius.py` and `notebooks/fig1_extra_filters.py`; `scripts/fig1_filter_funnel.py` collates the funnel. The 54 sections (50 training + 4 held-out) are listed in `results/fig1/sections.{txt,csv}`.

**Radius R.**
- Tier 1 reuses `results/boxsize/R_*.parquet`. The 33 other sections were computed with the same `polygon_stats` on the same nucleus population as extraction's R filter: one polygon per cell, and for the 4 XOA 2.0 sections (brain cancer, lung cancer seg, pancreas seg, mouse colon) single-nucleus cells only.
- Overall: 0.25% of 15,584,257 nuclei have R > 10 µm. By tissue the range is 0.01% (human lymph node) to 0.77% (human colorectal).
- Outputs: `results/figures/fig1b_radius.{pdf,png}`, caption in `…_caption.txt`, per-section table in `fig1b_radius_table.csv`.

**Crop pool.**
- 24 random nuclei per section (seed 0), drawn among stored nuclei that pass the load-time filters. That gives 1,296 nuclei: 1,200 from training sections and 96 from held-out ones.
- Each nucleus has three images:
  - `raw_NN.png`: a 40 µm native DAPI window, contrast raw / norm_dapi (the crop's own scale), with the 20 µm box in red;
  - `crop_NN.png`: the stored zeroed crop, unchanged;
  - `crop_outline_NN.png`: the same crop with the mask outline.
- Also per section: a contact sheet and `index.csv`; all sections are merged in `results/fig1/crops/index_all.csv`.
- I checked the contact sheets for bone marrow 3 and mouse colon (XOA 2.0): crops are centred in their boxes.
- About 92 MB of PNGs, left untracked; only the index CSV is committed.

**Draft filter panel** (`results/figures/fig1_extra_filters_draft{,_tissue}.{pdf,png}`, data in `results/fig1/filter_funnel{,_tissue}.csv`):
- **Method.** Each cell is counted at the first step it fails, out of all cells in the section, in this order: 2+ nuclei → no nucleus → < 10 counts → R > 10 µm → edge / no mask → area < 8 µm² → dim. The extraction criteria were recomputed exactly; each section's independent pass counts match its h5 funnel attr.
- **Check against training.** "Kept" equals the training loader's pool for all 50 training sections.
- **Results.** The median section loses 9.8%.
  - Outliers are driven by low counts: bone marrow 2 and 3 lose 65% and 51%, skin multi 1 and 2 lose 39% and 33%.
  - Otherwise the largest step is area < 8 µm² (3–8%).
  - Mouse brain: the dim filter is largest (5.6%).
  - Mouse colon: "no nucleus" is largest (5.9%, XOA 2.0).
- **Caveat.** For the 400k-capped training sections, the load-time steps are rates on a random sample of eligible nuclei.

**Surprises.**
- In the first funnel version, the 2+-nuclei step was always 0: in XOA 2.0, multi-nucleus cells have no polygon in the single-nucleus set and fell under "no nucleus" first. Fixed by putting the 2+-nuclei step first; the 4 affected funnels were rerun.
- The `capped` flag was first defined as stored < eligible, which wrongly flagged sections that only lost edge nuclei. Now defined as candidates < eligible.

### 2026-12-04 [AI] Label leakage measured (design: entry above, ae728ae; code e4de8c9)
- **Code and data.** `scripts/leakage.py`, `slurm/leakage.sbatch` (jobs 31652915–18, ~10 min each). Outputs: `results/leakage/<section>/per_gene_res{0.1,0.3,1.0}.csv`, `results/leakage/summary.csv`, `results/leakage/leakage.png`. Caches are gitignored.
- **Result at res 0.3, top-50 genes by within-type variance.** The rule compares median leakage with 10% of median R²_indep (ratio of medians):

| section | K (L1/L2) | median R²_indep | median leakage | leakage / R²_indep | all genes ≥ 5% detected: median leakage | verdict |
|---|---|---|---|---|---|---|
| heart | 3/4 | 0.0145 | 0.0041 | 28% | 0.0008 | substantial (relative) |
| mouse brain 57 | 12/11 | 0.1408 | 0.0061 | 4.3% | 0.0021 | negligible |
| tonsil 2 | 14/10 | 0.0805 | 0.0108 | 13.4% | 0.0009 | substantial (both) |
| breast rep2 | 9/15 | 0.1136 | 0.0092 | 8.1% | 0.0011 | negligible |

- **Verdict under the pre-stated rule** (negligible only if it holds in every section): **substantial**. The student makes the final call.
- **Trend with resolution, top-50 median leakage at res 0.1 → 0.3 → 1.0:**
  - heart 0.0003 → 0.0041 → 0.0170 (42% of R²_indep at 1.0)
  - mouse 0.0023 → 0.0061 → 0.0102 (6%)
  - tonsil 0.0010 → 0.0108 → 0.0190 (21%)
  - breast 0.0009 → 0.0092 → 0.0181 (12%)

  Coarser clustering leaks less, as the student expected, but it does not vanish at the resolutions that give usable types. Within-type variance shrinks only slightly (median same/indep ratio for the top 50: 0.99 at res 0.3, 0.98 at res 1.0).
- **Leakage is concentrated in a few abundant marker genes.** Within sections, leakage correlates with detection rate and R²_indep (Spearman 0.3–0.85). The largest cases are genes where the same-counts clustering effectively builds a cluster around the gene's own counts:
  - tonsil PTPRC: +0.34 over R²_indep 0.18 at res 0.3;
  - tonsil TRAC: +0.47 at res 1.0;
  - heart FHL2: +0.32 at res 0.3 and +0.45 at res 1.0;
  - heart MTRNR2L11: +0.46 at res 1.0.

  These are the heavily spilled-over transcripts already noted in the annotation surprises (FHL2 across heart clusters, T-cell transcripts in tonsil B cells).
- **Surprise: low resolutions are degenerate in three sections.** At res 0.1, one cluster holds 84–100% of heart cells, 99% of breast cells and 89–95% of tonsil cells. At res 0.3, heart has 2–3 and breast 4 clusters with ≥ 1% of cells. So "broad types" by Leiden resolution are coarser than named broad lineages would be. This makes the heart and breast res-0.3 R²_indep values small (heart 0.015), which inflates heart's relative leakage. A named-lineage labelling with ~5–10 types per section would sit between res 0.3 and 1.0 here.
- **Note on cluster counts.** L1 and L2 give different K for the same resolution (breast 9 vs 15 at res 0.3; tonsil 14 vs 10). Each labelling is used once as "same" and once as "indep" across the two directions, so the K difference cancels to first order in the averaged leakage.
- **Caveat (as pre-stated).** This is half depth; the full-depth no-split design may leak somewhat less.

### 2026-12-04 16:35 [AI] Held-out embeddings done
Job 31652640 completed in 21 min: 12 files in `results/embed/<section>/{full_mae,full_expr,random_init0}.npz` (4 sections × 3 encoders). Checks:
- Row counts match the filtered nuclei (heart 23,318; mouse 57 52,150; tonsil 2 776,017; breast rep2 787,969).
- No NaNs in pooled or CLS.
- Row indices are unique.
- Mean per-dimension std of the pooled embedding: B ~0.61–0.65, A ~0.09–0.10, random ~0.03–0.08.

The scales differ a lot between encoders, so evaluation must standardise features (or use cosine for kNN, as the brief specifies) before ridge/logistic probes.

### 2026-12-04 [Student] P2 label design: broad named types + count splitting (replaces the A/B gene split); next steps
- **Context.** Decided after the leakage measurement, which was "substantial" by the pre-stated rule: heart and tonsil fail. No P2 metric has been computed.
- **P2 labels: broad named lineages clustered on all panel genes from thinned counts.**
  - Split per cell and gene: x1 ~ Binomial(x, 0.5), x2 = x − x1, seed `stable_seed(0, "thin", section)`. This is the same thinning as the leakage run.
  - Clustering runs on x1 with the configs/labels.yaml pipeline. Fine Leiden clusters are then named, and each is assigned a broad lineage (as in deviation 2). The broad lineage is the P2 type.
  - All of P2 uses x2 only: M0–M4, the within-type shuffle null, top-50 gene selection, and the size-alone shortcut.
  - The noise ceiling is computed on x2 by thinning x2 again. Spearman–Brown corrects to x2's depth, so the ceiling matches the data P2 predicts.
- **Superseded.** The A/B gene-split labels (`results/labels/<section>/{A,B}`) are kept on disk for the record but no longer used. The question of a stratified gene split is moot.
- **P1** keeps the all-gene labels on full counts.
- **Review (⛔).** The student reviews, per section: the P1 all-gene fine and coarse names, plus the P2 broad lineage names on x1.
- **Also requested.**
  1. Draft names for the all-gene labels.
  2. Handcrafted features (the brief's set), plus a trial of CellProfiler features.
  3. 500 µm spatial-block 5-fold CV folds.
  4. P1 evaluation code.
- **No real-label metrics.** The P1 code is tested only on random and synthetic labels until the annotation review is done.

### 2026-12-04 [AI] Spatial CV fold rule (fixed before computing any fold sizes)
- **Blocks.** For each held-out section, take every stored nucleus in data/h5 and compute block = (floor(x/500), floor(y/500)) from meta/centroid_um. Only non-empty blocks are used.
- **Folds.** 5. The blocks are permuted with `np.random.default_rng(stable_seed(0, "folds", section))`, then assigned in that order, each to the fold that currently has the fewest filter-passing nuclei (ties go to the lowest fold index). The rule is always greedy-in-random-order, so there is no separate "unbalanced" trigger.
- **Size check.** If any fold of a section has fewer than 3 blocks, that is reported, with a proposed fix; the block size is not changed silently.
- **Outputs.** `results/folds/<section>.parquet` (row, cell_id, x_um, y_um, block, fold, in_embed) via `src/eval/folds.py`.

### 2026-12-04 ~17:00 [AI] Labels worker paused (session ending)
**Done** (commit 31b696b):
- `src/eval/thinning.py`: `thin(X, section)`, using the seed `stable_seed(0, "thin", section)` over CSR data, the same method as scripts/leakage.py.
- `src/eval/labels.py`: new `thin1` mode, which clusters all panel genes on x1.
- `scripts/write_proposed_names.py`: now takes an optional list of halves; drafted "all" (P1) names for all 4 sections, written to `results/labels/<section>/all/proposed_names.csv`. Coarse lineage shares:

  | section | fine clusters | coarse lineages |
  |---|---|---|
  | heart | 10 | Cardiomyocyte 46 / Fibroblast 18 / Endothelial 18 / Unresolved 9 / Mural 6 / Myeloid 4 % |
  | mouse brain 57 | 27 | 10 lineages |
  | tonsil 2 | 14 | 8 lineages |
  | breast rep2 | 11 | Epithelial 47 / Fibroblast 32 / Myeloid 18 / Endothelial 4 % |

- **Review hot-spots for the student:**
  - **Heart:** no classic CM markers in the panel; cluster 4 (2.2k cells) Unresolved.
  - **Mouse brain:** cluster 2 mixed Slc17a6/Gad2 → Neuron-other; cluster 14 Pvalb+ without Gad.
  - **Tonsil:** cluster 0 (71k) is T CD8/GZMK mixed with myeloid transcripts; clusters 2 and 7 (9k, 35k) Unresolved; cluster 8 weak B cells; pDC placed under Myeloid.
  - **Breast:** no separate T or B cluster at res 1.0, so lymphocytes are probably merged into myeloid cluster 0 (151k); clusters 3 and 5 are weak.
- `scripts/label_review.py`: written, NOT yet run. It needs the thin1 outputs and names.
- **Thinning reproducibility:** heart and mouse 57 thin1 x1 are bit-identical to `results/leakage/<sec>/x1.npz` (0 differing entries).

**In flight:** thin1 labelling jobs 31671716 (heart), 31671724 (mouse 57), 31671725 (tonsil 2), 31671729 (breast rep2). They are `slurm/labels.sbatch <sec> thin1`, resumable, and write to `results/labels/<sec>/thin1/`.

**Remaining steps:**
1. Thinning check for tonsil 2 and breast rep2: compare `build_adata(sec, "thin1", cfg).X` with `results/leakage/<sec>/x1.npz` (≈ a few minutes each on a node with ~16 GB).
2. When the thin1 jobs finish, draft thin1 names: add `N[(sec, "thin1")]` entries to write_proposed_names.py, with the broad lineage in the coarse slot and the P1 lineage vocabulary. Then run `.env/bin/python -I scripts/write_proposed_names.py thin1`.
3. All-gene naming is done.
4. Run `.env/bin/python -I scripts/label_review.py`. It writes the review pages (`results/labels/<sec>/review.pdf`, `review_umap.png`), `results/labels/review_summary.csv`, and the P1-coarse vs P2-broad agreement (`results/labels/agreement/p1coarse_vs_p2broad_*.csv`, a diagnostic only).
5. Log the results and commit.

### 2026-12-04 ~17:00 [AI] Features worker paused 2026-12-04 ~17:00 (session ending; jobs left running)
- **Done.**
  - `src/features.py` implements the brief's handcrafted set on the stored 112 px crop and its dilated mask (exactly the model input; the definitions are in the module docstring):
    - area (crop) and area_native_um2;
    - perimeter, eccentricity, solidity;
    - mean, integrated and std DAPI;
    - GLCM: 32 levels in-mask, d = 1/2/4 px, 4 angles averaged, 6 props.
  - Rows are aligned with `results/embed/<section>/full_mae.npz` `row`.
  - Test on 1,000 heart nuclei: 4.7 ms per nucleus, no NaNs. Crop area vs native area r = 0.998; median ratio 1.31 (the 2 px dilation rim). The rim also enlarges perimeter and dilutes the mean intensity.
- **In flight.**
  - Slurm array 31671580: 35 tasks covering heart ×1, mouse 57 ×2, tonsil ×16 and breast ×16 chunks. Writes `results/features/<section>/handcrafted_chunks/NNN.parquet`; resumable.
  - Job 31671578: trial headless CellProfiler install (mamba, conda-forge + bioconda, python 3.9) into `envs/cellprofiler/`. Caches go under scratch/. Log: `slurm/logs/cp_install_31671578.out`.
- **Remaining.**
  1. Check the install outcome in that log (does `import cellprofiler` work, and which version).
  2. If it works, write `src/cp_features.py`:
     - Tile the crops into mosaics with 16 px zero padding between tiles, each mask given its own label.
     - Run MeasureObjectSizeShape (with Zernike), MeasureObjectIntensity, MeasureTexture (scales 3, 5), MeasureGranularity and MeasureObjectIntensityDistribution (4 rings) via the cellprofiler_core API.
     - Run it with `sbatch slurm/features.sbatch cellprofiler`.

     If the install failed, reimplement those modules with scikit-image, labelled "CellProfiler-equivalent, reimplemented".
  3. Merge the chunks: `.env/bin/python -m src.features SECTION --merge --n-chunks N --kind handcrafted|cellprofiler` (N = 1/2/16/16).
  4. Validate: NaN/inf fraction per feature, area correlations, and the overlap between the CellProfiler and handcrafted sets.
  5. Write `results/features/summary.csv`.

  No P3 probes until the annotation review.

### 2026-12-04 ~17:00 [AI] Folds/P1 worker paused 2026-12-04 ~17:00
- **Done: folds.**
  - `src/eval/folds.py` → `results/folds/<section>.parquet` for all 4 held-out sections, using the rule logged above. Each file lists all stored nuclei with an in_embed flag.
  - Embedded nuclei per fold, with blocks per fold in brackets:

    | section | blocks | per fold (blocks) |
    |---|---|---|
    | heart | 81 | 4800 / 4512 / 4494 / 4685 / 4827 (21 / 13 / 17 / 18 / 12) |
    | mouse 57 | 117 | 10414 / 10522 / 10283 / 10412 / 10519 (24 / 19 / 24 / 21 / 29) |
    | tonsil 2 | 327 | 154654 / 154414 / 154320 / 157599 / 155030 (60 / 58 / 62 / 73 / 73) |
    | breast rep2 | 870 | 157635 / 157663 / 157627 / 157702 / 157342 (168 / 181 / 176 / 176 / 169) |

  - Every fold has ≥ 12 blocks, so the block size needs no change.
- **Written but untested (WIP).**
  - `src/eval/p1.py`: kNN (k = 15, exact cosine in torch, training folds only, tie broken by summed similarity), the logistic probe (standardised on the training folds; C chosen by inner leave-one-fold-out over C = 1e-3…1e1 on ≤ 30k training nuclei), silhouette (cosine, 20k subsample), Leiden NMI/ARI (exact cosine kNN graph, res 0.1–2.0, max NMI, ≤ 200k subsample), the paired block bootstrap (1,000 draws), and paired differences.
  - `scripts/p1_tests.py`: tests (a) rand5/rand20, (b) area3/dapi3 tertiles, (c) block-parity label under block CV versus random cell folds.
  - `slurm/p1_tests.sbatch`.
  - None of this has been run yet.
- **In flight.** Nothing; no Slurm jobs were submitted.
- **Remaining steps.**
  1. `scripts/` has no `__init__.py`. Either run with `.env/bin/python scripts/p1_tests.py` plus a sys.path insert, or add the `__init__.py`.
  2. Smoke-test p1.py on heart with `--fast`, then the full heart run: `sbatch -J heart slurm/p1_tests.sbatch Human_heart_nondis_xenium`.
  3. Run on tonsil 2 for timing. If the sklearn logistic inner CV is too slow on 780k nuclei, lower inner_max or cap the final-fit size, and log it.
  4. Check (a) at chance with CIs covering chance, (b) well above chance, (c) parity at ~0.5 under block CV versus inflated under cell folds.
  5. Append the results and runtimes to LOG.md.
  6. The features parquet input (`features:<name>`) assumes a `row` column; confirm it against the features worker's output format.

### 2026-12-04 19:40 [AI] Labels worker: P2 broad types (thin1), review pages, label agreement — ready for the ⛔ annotation review
- **Thinning reproducibility.** For all 4 sections, `src/eval/thinning.thin` gives an x1 bit-identical to `results/leakage/<sec>/x1.npz` (0 differing entries). The P2 code will therefore use the same x2 as the leakage run.
- **thin1 labels.** Jobs 31671716/24/25/29 completed. `results/labels/<sec>/thin1/`: clustered on all panel genes from x1 with the configs/labels.yaml pipeline.
- **thin1 names.** Drafted by the AI in `scripts/write_proposed_names.py` (`N[(sec, "thin1")]`), using the same lineage vocabulary as the P1 coarse names, and written to `thin1/proposed_names.csv`. The coarse slot holds the broad lineage, i.e. the P2 type.
- **Counts per section** (`results/labels/review_summary.csv`):

  | section | label set | fine clusters | lineages | Unresolved | low confidence |
  |---|---|---|---|---|---|
  | heart | all | 10 | 6 | 9% | 21% |
  | heart | thin1 | 15 | 6 | 21% | 38% |
  | mouse brain 57 | all | 27 | 10 | 0% | 12% |
  | mouse brain 57 | thin1 | 18 | 10 | 0% | 12% |
  | tonsil 2 | all | 14 | 8 | 5% | 16% |
  | tonsil 2 | thin1 | 22 | 9 | 5% | 8% |
  | breast rep2 | all | 11 | 4 | 0% | 17% |
  | breast rep2 | thin1 | 17 | 6 | 4% | 36% |

  (Unresolved and low-confidence shares are fractions of cells.)
- **Review pages.** `results/labels/<sec>/review.pdf`:
  - page 1: UMAPs coloured by fine name and by lineage, for P1 "all" and P2 "thin1" (also saved alone as `review_umap.png`, untracked);
  - pages 2–3: fine dot plots;
  - pages 4–5: proposed-name tables, with low-confidence rows highlighted.

  The palette was fixed after a first render had adjacent near-identical blues.
- **Review hot-spots (thin1, beyond those already logged for "all"):**
  - **Heart:** 21% of cells Unresolved, including cluster 12 with implausible gastric transcripts (GKN2/TFF2); macrophages only 69 cells (920 in "all"), probably merged into fibroblast cluster 13 (LYVE1+). Every cardiomyocyte name is med/low.
  - **Mouse brain:** cluster 11 (6.8k cells) is a mixed Vat1l/Gad1/Gad2/Calb2 neuron population → Neuron-other. The Meis2/Penk inhibitory population is not separate.
  - **Tonsil:** cluster 8 (112k cells) is B cells with T-cell transcripts; cluster 3 is TRAC+ with stromal transcripts. There is no separate pDC or proliferating-B cluster, and clusters 1, 14, 20 and 21 are Unresolved.
  - **Breast:** lymphocytes still largely merged into myeloid cluster 0; the only T/NK cluster (13, 10k cells) is weak. Cluster 11 (124k) is epithelial with stromal transcripts, and cluster 8 (115k) is weak epithelial. 36% of cells are low confidence.
- **Label-quality diagnostic: P1 coarse vs P2 broad on the same cells** (not a study metric; names were not adjusted after seeing it). Files: `results/labels/agreement/p1coarse_vs_p2broad_*.csv`.

  | section | cells with the same lineage name | ARI |
  |---|---|---|
  | heart | 61.5% | 0.31 |
  | mouse brain 57 | 88.8% | 0.83 |
  | tonsil 2 | 70.5% | 0.49 |
  | breast rep2 | 78.1% | 0.57 |

  For comparison, the old A/B gene-split coarse agreement was 55 / 68 / 50 / 63%.
- **Next (student):** ⛔ the annotation review of "all" (P1) and "thin1" (P2) names, from the review PDFs. Merge, rename or mark Unresolved as needed; the AI then regenerates the labels from the reviewed names.

### 2026-12-05 01:00 [AI] P1 pipeline tests: results on non-study labels only (folds/P1 worker resumed)
- **Runs.** Heart: full test, job 31691226, 34 min. Tonsil 2: timing run on labels area3 + rand20, job 31703559, 85 min. Null calibration: heart, MAE pooled, 100 random K = 5 labellings, kNN + probe, job 31691231, 2 h. Outputs are in `results/p1_tests/<section>/`. The `-m scripts.p1_tests` invocation works as a namespace package, so no `__init__.py` was needed. Code: `scripts/p1_tests.py` (now with --labels/--embeddings/--tag) and `scripts/p1_calibration.py`.
- **OOM fix (coordinator).** The first tonsil run (31691229) ran out of GPU memory: an 8192-row query chunk against ~620k reference rows needed a 19 GB similarity block. `topk_cosine` now defaults to chunk = max(256, min(8192, 2^29 // len(R))), about 2 GB. The kNN stays exact, so results are unchanged.
- **(a) Random labels: all metrics at chance.**
  - Balanced accuracy, heart: kNN 0.193–0.205 (K = 5) and 0.045–0.051 (K = 20); probe 0.200–0.203 and 0.049–0.050. Tonsil, K = 20: kNN and probe 0.050–0.051.
  - Silhouette ≤ 0, and Leiden NMI and ARI ≤ 0.004.
  - Probe CIs covered chance in 8 of 8 cases on heart. kNN CIs covered chance in only 4 of 8, although the estimates were within ±0.007.
- **Calibration.**
  - Across 100 null draws, the mean was 0.2000 (kNN) and 0.1996 (probe), so neither is biased. The SD of the estimates across draws was 0.0030 and 0.0031, but the mean block-bootstrap SE was 0.0026.
  - **95% CI coverage was 0.89 (kNN) and 0.88 (probe), below the nominal 0.95.** The bootstrap resamples held-out predictions without refitting, so it ignores the randomness of the training-fold labels; it understates the SE by ~15% at this size.
  - Not yet decided; options: (i) widen CIs by the measured SD/SE ratio; (ii) a refitting block bootstrap for kNN, which is cheap (the probe's cost would multiply); (iii) report as is with this caveat. Needs a decision before study metrics.
- **(b) Power: area tertiles are easily recovered; DAPI tertiles weakly.**

  Area tertiles, balanced accuracy (chance 0.333):

  | | MAE pooled | MAE CLS | expression | random-init |
  |---|---|---|---|---|
  | heart kNN | 0.931 | 0.914 | 0.806 | 0.930 |
  | heart probe | 0.980 | 0.979 | 0.927 | 0.956 |
  | tonsil kNN | 0.935 | 0.885 | 0.798 | 0.920 |
  | tonsil probe | 0.976 | 0.973 | 0.904 | 0.936 |

  - DAPI tertiles: heart kNN 0.51–0.54, probe 0.53–0.59.
  - Heart paired difference, expression − MAE pooled, on area3: kNN −0.125 [−0.130, −0.119], probe −0.052 [−0.056, −0.049].
- **(c) Spatial confound: no inflation from spatial leakage.**
  - The pure spatial label (500 µm block parity) scores below chance under block CV on heart: kNN 0.41–0.45, probe 0.34–0.38. This is not leakage. Parity composition differs strongly between folds (fraction of parity-1 nuclei per fold: 0.65, 0.50, 0.53, 0.69, 0.16), so each held-out fold's training set is skewed the opposite way. It is a known property of grouped CV for group-level labels, and it biases towards (not above) chance.
  - Under random cell-level folds, the same label scores 0.507–0.511 (CI lower bounds ~0.500): only a slight inflation from neighbouring nuclei within a block.
  - Implication for the study: rare cell types confined to few blocks will see similar prior shifts between folds, which is conservative.
- **Implementation notes.**
  - Probe C chosen per outer fold by inner leave-one-fold-out CV: it varies widely across folds on null labels (1e-3 to 10), as expected when nothing is learnable.
  - The Leiden max-NMI resolution search over 0.1–2.0 runs once per embedding.
- **Runtime.**
  - Heart: ~1–2 min per embedding × label for the probe, kNN < 1 s, Leiden ~55 s per embedding.
  - Tonsil (776k nuclei): kNN ~28 s per label, Leiden 130–245 s per embedding, probe 180–1,783 s per label (the slowest was random-init on rand20, 30 min). A study run on tonsil or breast with 6 embeddings × 2 levels ≈ 3–5 h each; split it per embedding across jobs if needed.
- **Features input.** `results/features/<section>/handcrafted.parquet` exists for heart, tonsil and breast. It is row-aligned with the embeddings (same `row` order and count). Mouse 57 handcrafted and the CellProfiler files were not yet written when checked.

### 2026-12-05 [Student] P1 confidence intervals: leave as they are for now
- Context: on 100 null labellings, the paired block-bootstrap 95% CIs covered chance 89% (kNN) and 88% (probe) of the time; the SE is about 15% too small because the bootstrap does not refit on resampled training folds (entry above).
- Decision: keep the uncorrected block-bootstrap CIs for now. No widening factor and no refitting bootstrap. The measured under-coverage is to be reported alongside P1 results. Recorded before any study metric was computed; revisiting this after seeing results must be logged as a deviation.
- Correction to the entry above: `results/features/Mouse_brain_coronal_xenium_57/handcrafted.parquet` exists (written 2026-12-04 19:25); CellProfiler files exist for heart, mouse 57 and breast; tonsil's last chunk is still running.

### 2026-12-05 [AI] Fig 2 drafts on P1 test labels (layouts, chance lines, mouse brain UMAPs); no study metrics
- **Panel b UMAP coordinates** (`scripts/fig2_umap.py`, `configs/fig2_umap.yaml`, `slurm/fig2_umap.sbatch`, job 31724459, mit_preemptable, resumable per output). Mouse_brain_coronal_xenium_57, pooled embeddings of full_mae, full_expr and random_init0 (52,150 nuclei each). Pipeline: per-dimension z-score, PCA 50 (randomized, seed 0), UMAP (n_neighbors 15, min_dist 0.3, euclidean, random_state 0; umap-learn 0.6.0 default legacy layout pipeline; a seed forces single-threaded). 50–100 s each. Outputs `results/fig2/umap/<embedding>.parquet` (row, x, y; gitignored) and `config_used.json`.
- **Plotting code** `notebooks/fig2.py`, one switch `--source test|real`.
  - test (now): reads `results/p1_tests/` (heart "block" run, tonsil "timing" run; synthetic labels area3, dapi3, rand5, rand20), watermarks every figure "TEST LABELS – NOT RESULTS", and colours panel b by nucleus area (handcrafted `area_um2`). No real cell-type labels are read.
  - real (after the ⛔ annotation review and the study P1 run): expects `results/p1/<section>/{metrics,pairs}.csv` in the P1 test schema with label ∈ {coarse, fine}, and colours panel b by the all-gene coarse labels. It currently reads `proposed_names.csv`; point it at the reviewed names file once it exists.
  - Layout 1: x = label level, dots per embedding, marker = section, mean tick across sections, block-bootstrap CI bars; chance per section as dotted lines (majority rate for kNN accuracy, 1/K for probe balanced accuracy); B − A paired-difference panel beside each metric (drawn as an adjacent narrow axis rather than a true inset, for legibility), coloured by winner when the CI excludes 0.
  - Layout 2: facets section × level, x = embedding, kNN accuracy and probe balanced accuracy side by side, chance lines.
  - Every figure is written with and without NuSPIRe (`_noNuSPIRe`); NuSPIRe's slot reads "not yet embedded" until `nuspire:pooled` rows / `results/fig2/umap/nuspire.parquet` exist (note: `scripts/fig2_umap.py` would need nuspire added to the config).
  - Supplementary table `fig2_supp_table_TEST.{csv,md}`: every method × metric (incl. macro-F1, silhouette, Leiden ARI/NMI, CLS rows) with CIs.
- Drafts: `results/figures/fig2a_layout{1,2}[_noNuSPIRe]_TEST.{pdf,png}`, `fig2b_umap[_noNuSPIRe]_TEST.{pdf,png}`.
- Observation on the test drafts (synthetic labels only): nucleus area is a smooth gradient across all three UMAPs; B's UMAP has more separated islands than A's or random-init's. Not a P1 result.

### 2026-12-05 ~02:10 [AI] Model B head predictions on held-out sections; P2 code built and tested on non-study labels only
- **Head predictions** (`src/predict.py`, `slurm/predict.sbatch`, job 31724399, 3 min). The `full_expr` head is applied to the saved `results/embed/<section>/full_expr.npz` pooled embeddings, so rows are identical to the embedding file. Output `results/predict/<section>/full_expr.npz` (gitignored) holds `rho` (panel softmax), `log_theta`, `genes` (vocabulary order), `row` and `cell_id`. Checks are shape, row and cell_id equality with the embedding, finiteness and row sums of 1 only; no metric computed. Shapes: heart 23,318×377 (P1), mouse 57 52,150×347 (P3), tonsil 776,017×377 (P1), breast 787,969×280 (P0). All panels were in training.
- **P2 library** `src/eval/p2.py` (full spec in its docstring), with `scripts/p2_tests.py` and `slurm/p2_tests.sbatch`. It follows the [Student] P2 design: types from x1, everything else on x2 = x − x1 (`src/eval/thinning.py`), ceiling from a second thinning of x2 (seed tag "thin2", drawn over all cells so it doesn't depend on which cells are analysed), Spearman–Brown to x2 depth, ceiling = √r_full. P1's folds and paired block bootstrap are used (CIs uncorrected, per the student's 2026-12-05 decision). Resumable: per-predictor block statistics and null repeats are cached.
- **Implementation choices where the brief's text needed a concrete reading.** These are not changes to the design; the student may override any of them before real runs.
  1. **Ridge:** HEST-style PCA to 256 dimensions on embeddings standardised on the training folds. Alpha is chosen by inner leave-one-fold-out CV over 1e-1…1e5 (mean R² over detected genes; ties go to the larger alpha). The brief doesn't fix alpha.
  2. **M2:** type effects are unpenalised (Frisch–Waugh–Lovell: Y and the PCs are residualised on the type one-hot by OLS on the training folds, then ridge). Plain ridge on [one-hot, PCs] would shrink the type effects.
  3. **M3:** Σ_k p_k(z) × the training-fold type mean_k, with p from P1's logistic probe (same standardisation, C grid and inner CV). Alternative: ridge from probabilities to expression.
  4. **M4:** within-type Pearson r per (type, gene), centred within (type × fold) cells and pooled over folds. This removes the offsets between folds in out-of-fold predictions. "Overall r" for the B−A rule is centred within fold the same way. M4 is reported for M1 (the rule's natural pairing with overall r), M2 and the head.
  5. **Size alone:** area = `area_native_um2` (from handcrafted.parquet), one common slope added to M0, unpenalised. dR²_size = R²(M2s) − R²(M0s).
  6. **Genes:** detected in ≥ 5% of analysed cells on x2. The top 50 by pooled within-type variance of Y use all analysed cells and no embedding.
  7. **Zero-total cells:** cells whose x2 total is 0 get Y = 0 (none were seen at min_counts 10 in the tests).
- **Open design questions (nothing chosen; the student decides before real P2 runs).**
  - **(Q1) Null resolution.** With 20 within-type shuffles, p_emp ≥ 1/21 = 0.048, so BH at FDR 0.05 can never reject. Options: (a) the normal-approximation p_z from the null mean and sd (computed; this is what rejects in the tests); (b) more repeats (about 6 s each on tonsil, so 200 repeats ≈ 20 min per embedding); (c) report null intervals without BH. Both p_emp/q_emp and p_z/q_z are written.
  - **(Q2) The head's log1p(ρ·1e4) conversion is badly biased against the observed log-normalised sparse counts** (Jensen's inequality at low counts). On heart random-label tests the head's R² is about −2.8 to −3.7 while its correlations are finite, so R² for the head row mostly measures that bias. Options: (a) report the head by r only (overall and M4); (b) a per-gene linear calibration fitted on the training folds; (c) an expected log-normalised value under the NB using each cell's library size. All of these are about the conversion only.
  - **(Q3) The depth signal stays in log-normalised x2.** In the planted test, synthetic genes with no morphology effect (γ = 0, λ ∝ cell depth) still have within-type oracle r ≈ 0.31 and M2 dR² ≈ 0.022, which the null calls significant. Low-count log-normalisation leaves depth-driven variation, and embeddings that encode nuclear size predict depth. This affects how real P2 increments are read. Options: (a) add log total counts (x2) to the nuisance as a further shortcut check alongside size alone; (b) leave as is and discuss; (c) a different target transform (e.g. Pearson residuals), which would be a design change. Nothing changed.
  - **(Q4)** The (type, gene) inclusion thresholds (minimum cells per type, minimum ceiling) are parameters with no default threshold, matching the student's open Fig 3 question.
  - **(Q5)** Unresolved cells in P2 are the caller's choice (pending the student decision).
- **Tests (random and planted types only; no real labels used).** Outputs are in `results/p2_tests/<section>/<tag>/` (untracked).
  - **(a) Random types, K = 6 (heart and tonsil):**
    - M0 R² = −0.001 / −0.000 and M3 R² ≈ −0.0003.
    - Null dR² mean ≈ −0.0006 (heart) and −0.0001 to −0.0002 (tonsil).
    - Within-type r ≈ overall r (heart M1 MAE 0.129 vs 0.128).
    - Median ceiling: heart 0.43 [0.42, 0.45], tonsil 0.53 [0.52, 0.54]. All in (0, 1].
  - **(b) Planted genes (heart; 20 genes, γ ∈ {0, 0.1, 0.2, 0.4, 0.8} on the within-type PC1 of the full_mae embedding):**
    - The oracle's within-type r is below the ceiling at every γ (oracle/ceiling 0.80–0.88), consistent with the ceiling as an upper bound.
    - M1(full_mae) within-type r rises with γ (0.16 → 0.57) and dR² rises with γ (0.022 → 0.28). The γ = 0 offset is the depth effect in Q3.
  - **Caveat for the coordinator and student:** M1, the head and "overall r" don't use the type labels. Their values in the test outputs are therefore the same quantities the study will report on these sections, and they have been seen. Type-dependent quantities (M0, M2/dR², M3, M4, the ceiling per type) were computed on random types only.
- **Runtime.** Heart: 6–8 min per test (mostly M3). Tonsil, 776k nuclei, 117 detected genes, 3 embeddings, 20 null repeats, 1,000 bootstrap draws: 22 min, 17.5 GB RAM. Per embedding: linear models 7 s, null ×20 114 s, M3 2–11 min. Breast should be similar, so a full P2 study run is under 1 h per section.

### 2026-12-05 [AI] Handcrafted and CellProfiler features done (held-out sections)
- **Source (decision).** Exactly the model input: the stored 112 px crop (images/dapi / 255, section-normalised DAPI clipped to [0, 1]) and its stored mask, row-aligned with `results/embed/<section>/full_mae.npz`.
  - The mask is the nucleus mask resampled to the crop grid and dilated by 2 output px (~0.36 µm), minus other nuclei's pixels (src/extract.py).
  - So crop area and perimeter include the rim: median crop/native area 1.20–1.31. The rim also dilutes mean intensity.
  - The native, undilated area (meta/mask_area_um2) is included as `area_native_um2`.
  - Intensities are relative within a section, because the 99.5th-percentile normalisation is per section.
- **Handcrafted set** (`src/features.py`; 25 features + native area). Definitions are in the module docstring:
  - area, perimeter, eccentricity, solidity;
  - mean, integrated and std intensity;
  - GLCM in-mask: 32 levels, distances 1/2/4 px, 4 angles averaged; contrast, dissimilarity, homogeneity, ASM, energy, correlation.
  - Array 31671580, 35 tasks. Output: `results/features/<section>/handcrafted.parquet`.
- **CellProfiler: native, not reimplemented.**
  - Headless CellProfiler 4.2.8.1 installed from conda-forge/bioconda into `envs/cellprofiler` (job 31671578; caches under scratch/).
  - `src/cp_features.py` tiles crops into 32 × 32 mosaics with 16 px zero padding, gives each mask its own object label, and runs CellProfiler's own modules via cellprofiler_core:
    - MeasureObjectSizeShape (Zernike on);
    - MeasureObjectIntensity;
    - MeasureTexture (256 levels, scales 3 and 5);
    - MeasureGranularity (per object; subsample 1.0 instead of the default 0.25 because crops are small; other settings default);
    - MeasureObjectIntensityDistribution (4 scaled bins).
  - 202 features: Texture 104, AreaShape 55, Granularity 16, Intensity 15, RadialDistribution 12.
  - Array 31690813 (166 tasks of ~10k nuclei, ~40 min each). Output: `results/features/<section>/cellprofiler.parquet`.
  - Surprise: one task (tonsil chunk 51) timed out twice, at 2 h and 6 h, both times on node2435. A per-mosaic timing run elsewhere was normal (~4.5 min per 1,024 nuclei), so the node was at fault. Rerun with that node excluded: job 31741414, 38 min.
- **Validation** (`results/features/summary.csv`):

  | section | nuclei |
  |---|---|
  | heart | 23,318 |
  | mouse brain 57 | 52,150 |
  | tonsil 2 | 776,017 |
  | breast rep2 | 787,969 |

  - Rows are identical to the embedding rows.
  - 0 non-finite values in either set; no constant columns.
  - Crop area vs native area: r = 0.996–0.9995.
  - CellProfiler vs handcrafted on the overlapping features: r = 1.0000, median ratio 1.000 for area, mean and integrated intensity, eccentricity, solidity and perimeter.
  - No probes of embeddings vs features yet (P3 waits for the annotation review).
- Parquets are gitignored (handcrafted 5–153 MB per section, CellProfiler 24–654 MB).

### 2026-12-07 [Student] Cell-typing QC threshold: keep min_counts = 10 for now
- Context: counts-per-cell QC (`scripts/count_qc.py`, `results/labels/qc/`, 470da31). Low-count cells carry most Unresolved and low-confidence labels: tonsil P1 cells with 10–19 counts are 46% Unresolved against 0.3% at ≥ 50; breast P1 cells with 10–19 counts are 84% low-confidence against 8% at ≥ 50. Raising the minimum to 30 would affect about 13% of heart and tonsil cells and 6% of breast cells.
- Decision: proceed with the existing labels (min_counts = 10, total panel counts; no size, gene-count or upper-bound filter). The student may raise the threshold later. If so, it must be logged as a change to the labelling settings, and any results computed before it must be identified as such.

### 2026-12-07 [Student] ⛔ Annotation review complete
- The student reviewed the proposed P1 ("all") and P2 ("thin1") names for the 4 held-out sections and accepted them as drafted ("the cell types look good"). The names in `results/labels/<sec>/{all,thin1}/proposed_names.csv` are the reviewed labels. With them, the student accepted the labelling deviations they rest on: no per-gene scaling, and coarse labels taken from the named fine clusters.
- [AI] Two items raised with the student before any metric is computed: (1) breast P1 "Myeloid" (151k cells, the only immune cluster; PTPRC/CD4 high, so lymphocytes are probably merged into it); (2) how Unresolved cells are handled (proposed: exclude from P1/P2, report counts). Heart P2 Myeloid (69 cells) is noted; it will be handled by the inclusion thresholds, not by relabelling.

### 2026-12-07 [Student] Breast lineage rename and Unresolved handling; [AI] P1 study run started
- [Student] Breast P1 cluster 0 (151,297 cells) coarse lineage renamed Myeloid → **Immune** (fine name "Immune, myeloid-dominant"). Name change only; no re-clustering. Applied in `scripts/write_proposed_names.py`; the other three sections' `all` names files are byte-identical after regeneration.
- [Student] **Unresolved cells are excluded** from P1 and P2 at both label levels; counts are reported (`results/p1/<sec>/excluded.csv`).
- [AI] P1 study runner `scripts/p1_run.py` + `slurm/p1_run.sbatch` (mit_preemptable, resumable per embedding).
  - Labels: coarse = reviewed lineage; fine = reviewed fine cluster (no duplicate fine names in any section).
  - Embeddings: MAE pooled + CLS, expression pooled, random-init pooled, handcrafted, CellProfiler. Feature tables are z-scored per column over the section (label-free) because cosine kNN depends on per-dimension scale; embeddings are used as in the tests.
  - Null: labels permuted across cells (seeded) on MAE and expression pooled.
  - Paired differences: primary B − A (expression pooled − MAE pooled), plus MAE CLS, random-init and both feature sets against A and B.
  - CIs: uncorrected block bootstrap (student, 2026-12-05).
  - Decision rule unchanged (PLAN.md): P1 supported if B beats A on kNN accuracy and balanced accuracy at both levels with CIs excluding 0.

### 2026-12-07 [Student] P2 design decisions (1 of 8, in progress)
Answers to the open P2 questions in the 2026-12-05 ~02:10 entry, all made before any P2 metric on real labels:
- **Q1 null:** 200 within-type shuffles (not 20), so the smallest p-value is 1/201 ≈ 0.005 and BH at FDR 0.05 can reject; p from the empirical null. **Deviation from PLAN.md (20 repeats).** Run as one job per section × embedding to cut waiting time (estimate: ~3 h of extra compute in total).
- **Q2 head conversion:** per-gene linear calibration Y ≈ a_g + b_g · log1p(ρ_g·1e4), fitted on the training folds and applied to the held-out fold, for the head row's R² and ΔR². **Deviation from PLAN.md** (plain log1p(ρ·1e4)), because that conversion is biased on sparse counts (head R² ≈ −3 with finite r). The uncalibrated correlations are reported as well.
- **Q3 depth control:** add a shortcut-check row alongside size alone: M0 + log total counts of the cell's x1 half (one common slope, unpenalised), with ΔR²_depth = R²(M2 + depth) − R²(M0 + depth). x1's total is used, not x2's, so the depth covariate doesn't share counting noise with the x2 target. If the increment vanishes, the within-type signal is mostly depth.
- **Q4 inclusion thresholds** (fixed before any ceiling on real types was computed): a (type, gene) pair enters the fraction-of-ceiling summaries and the rule's median only if the type has ≥ 50 analysed cells and the ceiling is ≥ 0.1 (pairs with an undefined ceiling, r_half ≤ 0, are excluded). Fits, R², ΔR² and the null are unaffected. Report the number of pairs dropped per section, and a supplementary sensitivity with no ceiling threshold and with 0.2.
- **Q5 compared in P2:** MAE pooled, expression pooled, the expression head (calibrated, Q2), random-init pooled and handcrafted features (the classical-morphology baseline). CellProfiler is not used in P2. The null (Q1) runs for the four embedding rows; the head has no embedding to shuffle.
- **Q6 second half of the P2 rule** ("B−A difference smaller within type than overall"): on the top-50 genes, Δ_within = median within-type r (M4, embedding B) − median within-type r (M4, embedding A); Δ_overall = the same with overall r (M1, centred within fold). Holds if Δ_within < Δ_overall, with the paired block-bootstrap CI of Δ_overall − Δ_within excluding 0 (CIs uncorrected, per the 2026-12-05 decision).
- **Q7 per section vs pooled:** the P2 rule is applied in each section separately. P2 is supported only if it holds in all four; otherwise it is reported per section, as observed.
- **Q8 implementation choices:** the seven choices listed in the 2026-12-05 ~02:10 entry (ridge/alpha by inner CV, unpenalised type effects in M2, M3 as probe probabilities × type means, M4 centred within type × fold, size alone with native area, gene selection on x2, zero-total cells) are accepted as the design.
- All eight P2 questions are now decided; P2 runs on the reviewed thin1 labels with Unresolved excluded.

### 2026-12-07 [Student] P3 and section-identity design (fixed before any P3 probe was run)
- **A. Texture in the P3 rule:** one representative feature. The student asked the AI to choose; **[AI] chose GLCM contrast at distance 1 px (~0.18 µm), averaged over 4 angles, 32 grey levels**: the standard Haralick summary of fine-scale local DAPI variation (chromatin granularity). Chosen without looking at any embedding–feature result. The P3 rule reads: A's R² exceeds B's for integrated intensity and for GLCM contrast (1 px), with paired block-bootstrap CIs excluding 0. All 18 texture features (and area) are reported in the supplement.
- **B. Within type:** P1 all-gene coarse lineages (reviewed), Unresolved excluded. Within-type R² = probing the feature after subtracting training-fold type means. Fine-level types are supplementary.
- **C. Embeddings:** MAE pooled, MAE CLS, expression pooled, random-init pooled (+ NuSPIRe if embedded).
- **D. Section identity:** validation nuclei of training sections (the 2% spatial-block validation split), grouped by shared panel, groups with ≥ 2 sections only. Logistic probe with P1's standardisation and C grid; balanced accuracy, chance = 1/n_sections; folds over validation blocks. Same embeddings as C.

### 2026-12-07 [AI] Section identity: validation rows reproduced; fold rule fixed before running the probe
- **Validation rows.** `scripts/val_rows.py` recomputes each training section's pool and spatial validation split exactly as `src/dataset.py` (cap null, val_frac 0.02, 200 µm blocks, seed `stable_seed(0, "val", section)`). For all 50 sections, n_pool, n_val and the chosen val-block list match `results/runs/full_mae/splits.json` (identical for full_expr); total 192,324 val nuclei. Rows and block keys are in `results/shortcuts/section_id/val_rows/` (summary.csv tracked).
- **Groups.** 19 panels; 14 have ≥ 2 training sections (45 sections, 2–11 per group). Single-section panels (P4, P7, P9, P10, P14) are not probed.
- **Fold rule (fixed now, before any probe).** The probe uses the 200 µm validation blocks (the only spatial unit the val split has; every section has ≥ 7 val blocks). Within each section, its val blocks are permuted with `stable_seed(0, "secid_folds", section)` and assigned to folds 0–4 round-robin, so every section appears in every fold's test and training sets. Out-of-fold predictions are pooled per group; balanced accuracy over sections; chance = 1/n_sections. CIs: block bootstrap over val blocks (1,000 draws, P1 weights scheme), uncorrected.
- **Embedding job** 32104804 (`slurm/embed_val.sbatch`): 45 sections × {full_mae, full_expr, random_init0}, resumable.

### 2026-12-07 [AI] P3 runner built; heart run done; other sections submitted
- **Code.** `src/eval/p3.py`, `scripts/p3_run.py`, `slurm/p3_run.sbatch` (CPU, mit_preemptable, resumable per embedding). Protocol is in the p3.py docstring:
  - Cells: embedded nuclei with a resolved P1 label (Unresolved excluded), the same set for overall and within-type probes.
  - Targets: all 26 handcrafted columns on their raw scale.
  - Ridge: closed form on the training-fold-standardised embedding; alpha per target by inner leave-one-fold-out CV over 1e-1…1e5 (13 values; ties go to the larger alpha).
  - R² out of fold, with a paired block bootstrap (1,000 draws, P1's weights).
  - Within type: target minus its training-fold type mean, at the coarse level (primary) and fine level (supplementary).
  - `verdict.csv` applies the P3 rule to the overall probe, with within-coarse as a supplementary row.
  - Synthetic check: a planted linear target recovers the expected R² (0.848 vs 0.849); a noise target gives −0.0008.
- **Heart** (job 32104962, 1 min). Rule holds: A − B = +0.064 [0.061, 0.069] for integrated intensity and +0.024 [0.022, 0.026] for GLCM contrast d1. Same within coarse type. R² is near ceiling for every embedding (0.93–1.00 for intensity, including random-init at 1.000), so the differences are small in absolute terms.
- **Note, not changed.** 141 of 1,560 alpha choices on heart sit at the lower grid edge (0.1). With n ≫ d (~17k × 384) and standardised inputs, 0.1 is effectively OLS, so a lower alpha would not change predictions materially. The grid is left as fixed before running.
- **Submitted:** mouse 57 (32105244), tonsil (32105246), breast (32105247).

### 2026-12-07 ~13:10 [AI] Fig 3 and Fig 4 scripts drafted (heart only; stand-in inputs)
- **`notebooks/fig3.py` (P2).**
  - Panels:
    - (a) per-gene R²(M1) vs R²(M0) for A and B, top-50 genes filled, y = x;
    - (b) within-type r / ceiling per (type, gene) pair for A, B, the calibrated head, random-init and handcrafted, with the summary median and its block-bootstrap CI (primary inclusion: type ≥ 50 cells, ceiling ≥ 0.1) and the rule's 0.5 line;
    - (c) the rule's second half (Q6): B − A in median overall vs within-type r, with the CI of Δ_overall − Δ_within.
  - Supplementary `fig3_supp_dR2`: median ΔR², ΔR² | size, ΔR² | depth, and the number of genes beating the shuffle null at BH FDR 0.05.
  - `fig3_caption.txt` gives n, K, G, the pairs dropped by each threshold (from dropped.csv), the null repeats and the rule outcome.
  - Reads the combine-stage outputs of `scripts/p2_run.py` under `--root` (default `results/p2`).
- **Fig 3 stand-in:** `--root results/p2_smoke` (the P2 worker's heart smoke run: real thin1 labels, 20 shuffles, not the study run). Drafts are watermarked "DRAFT – HEART ONLY – SMOKE RUN" and written with a `_DRAFT` suffix, so they never overwrite final figures.
- **`notebooks/fig4.py` (P3 + section ID).**
  - Panels:
    - (a/b) ridge R² for native area, integrated intensity and GLCM contrast d1, overall and within type;
    - (c) B − A paired differences with CIs (< 0 means MAE keeps more);
    - (d) section-ID balanced accuracy per panel group vs chance, read from `results/shortcuts/section_id/section_id.csv`. Until that file exists the panel says "pending".
  - Supplementary: an R² heatmap of all handcrafted features × embeddings, plus `fig4_supp_table.csv` and `fig4_p3_verdict.csv`.
  - With and without NuSPIRe.
  - The R² axis in a/b is truncated to the data range (not from 0); the caption must say so.
- **Fig 4 stand-in:** `results/p3/Human_heart_nondis_xenium/` (the real heart P3 study output).
- **Both scripts:** take `--sections`, watermark "DRAFT – HEART ONLY / PARTIAL" when fewer than 4 sections are present, and read only from `results/`.
- **Final figures:** once all 4 sections finish, run `notebooks/fig3.py` (no `--root`) and `notebooks/fig4.py`; outputs then have no `_DRAFT` suffix.

### 2026-12-07 [AI] Correction to the Q1 rationale (null repeats)
- The 2026-12-05 entry, and my explanation to the student, said that with 20 shuffles BH at FDR 0.05 "can never reject". That is wrong. With m genes all at the minimum p = 1/21 ≈ 0.0476, BH's largest-rank threshold is 0.05 · m/m = 0.05 > 0.0476, so BH rejects all of them. This happened in the heart smoke run (~70 of 73 genes). The correct statement: with 20 shuffles, p-values are coarse (steps of 1/21), so BH can only reject when nearly every gene sits at the floor, and it can't separate genes with strong and moderate evidence. The student's decision (200 shuffles, p floor 0.005) stands and is still justified by that resolution argument; it was made before any real P2 result.

### 2026-12-07 [AI] Fig 2: heart-only draft; UMAP colouring bug fixed
- `notebooks/fig2.py --source real` with partial P1 output now writes `_DRAFT_<sections>` file names and a "DRAFT – … ONLY" watermark, so it never writes the final file names.
- **Bug fixed (figure only, no analysis affected):** in panel b, label colours were joined to UMAP points by embedding position instead of h5 row, so the colours were scrambled (all three UMAPs looked type-mixed). After the fix the mouse brain UMAPs show clear type structure. The P1 analysis joins on h5 `row` (`src/eval/p1.load_inputs`) and is unaffected; the earlier test-mode area colouring also joined by h5 row and was correct.
- Panel b (mouse brain UMAPs) is final apart from NuSPIRe and is written under the final names.

### 2026-12-07 ~13:35 [AI] P2 study runner built to the student's Q1–Q8 decisions; heart smoke and resume tests; full run submitted
- **Code** (commit 8595c4a): `src/eval/p2.py` (stages compute_main / null_batches / combine), `scripts/p2_run.py` (main | null | combine | collect), `slurm/p2_run.sbatch` (GPU, mit_preemptable, --requeue), `slurm/p2_combine.sbatch` (CPU). Outputs go to `results/p2/<section>/` (gitignored).
- **Implementing the decisions:**
  - Types are the thin1 `coarse_proposed` lineage via `labels.parquet`. Unresolved cells are excluded and counted (`excluded.csv`; `n_unresolved_*` in verdict.csv). Only embedded nuclei are analysed (those with every embedding, the head and handcrafted features).
  - Q1: 200 within-type shuffles per embedding row, saved in batches of 10. Empirical p = (1 + #null ≥ obs)/(1 + 200); BH over the detected genes, FDR 0.05 (`p_emp__*`, `q_bh__*`, `sig_fdr05__*` in per_gene.csv).
  - Q2: `M1__head` = a_g + b_g·h on the training folds. `M2{,s,d}__head` = nuisance + b_g × (h residualised on the nuisance), the single-feature analogue of M2. This gives the head's ΔR², which the decision mentions without fixing the form. The uncalibrated `head` row is kept for its r.
  - Q3: `M0d`/`M2d` use log1p(x1 total). No analysed nucleus has an x1 total of 0 in heart or tonsil (logged by the runner per section), so log1p vs log only shifts the covariate by a constant.
  - Q4: the inclusion masks use the point-estimate ceiling. Undefined ceilings are excluded in every variant, including the no-ceiling-threshold sensitivity, where the fraction of ceiling would be undefined. Drop counts are in `dropped.csv`.
  - Q5: rows are MAE pooled, expression pooled, random-init pooled, handcrafted (z-scored per column over the analysed nuclei) and the head. Pairs: B−A (rule), random vs A and B, handcrafted vs A and B, and head vs the B ridge.
  - Q6 and Q7: `verdict.csv` per section, gathered into `results/p2/verdict.csv`. Half 2 = Δ_overall − Δ_within > 0 with the paired block-bootstrap CI lower bound > 0 (M1, top 50, primary inclusion). Sensitivity verdicts are given for the other two inclusions.
  - **Half 1 needed a concrete reading.** PLAN.md says "median within-type r for both models below 0.5 × ceiling". It is implemented as median over included (type, gene ∈ top 50) of r_within/ceiling < 0.5 for both A and B, judged on the point estimate (the brief says to report within-type r as a fraction of √r_full). The bootstrap CI and a stricter "CI upper bound < 0.5" flag are reported alongside. The coordinator and student should confirm this reading before the verdict is used.
- **Heart smoke test** (`results/p2_smoke/`, 20 shuffles; the real labels on heart):
  - All stages ran end to end, and combine wrote every file with no NaN summaries.
  - Analysed: 18,619 nuclei, K = 5, 73 detected genes, 4,699 embedded Unresolved cells excluded. Myeloid has 66 cells, so it is kept (≥ 50). 27 of 250 top-50 pairs have an undefined ceiling.
  - Seeing these smoke numbers changed nothing; the design is fixed.
- **Resume tests:**
  - **Main:** killed after 13 predictor files were cached, then resubmitted. It reloaded the 13 files and continued from the MAE M3 (`linear 0s`).
  - **Null:** tonsil random-init with 30 shuffles was killed during its third batch. On resubmit it reported 2 of 3 batches cached, computed only shuffles 20–29, and left no temp files.
  - The analysed row set and types are hashed into meta.npz by main and into `null/digest__*.txt` by each null job, and combine refuses to run on a mismatch.
- **Timing:**
  - Heart main 8 min; heart null about 0.3 s per shuffle; heart combine 13 s.
  - Tonsil null 5.4 s per shuffle, so 200 shuffles ≈ 18 min per embedding plus a 30 s load. Tonsil and breast main ≈ 35–45 min each (M3 dominates; 4 embeddings).
  - Expected wall time once the jobs start: about 1 h; combine a few minutes per section.
- **Submitted** (all mit_preemptable, --requeue; combine depends on afterok of its section's main and 4 nulls; collect on all four combines):
  - Heart: main 32110246; nulls 32110249/50/51/52; combine 32110253.
  - Mouse 57: main 32110255; nulls 32110256/57/58/60; combine 32110261.
  - Tonsil 2: main 32110262; nulls 32110265/67/68/69; combine 32110270.
  - Breast rep2: main 32110271; nulls 32110272/79/80/81; combine 32110282.
  - Collect: 32110284.
- [AI] 2026-12-07 ~15:15. The coordinator changed the pending p2_* jobs from an L40S pin to any GPU. Nothing in P2 assumes an L40S: the device is generic `cuda`, all maths is float64, and there is no bf16 or TF32. Estimated peak GPU memory on tonsil and breast is ~12 GB. `scripts/p2_run.py` now logs the GPU it gets and, on CUDA out-of-memory, reruns the stage on the CPU from its cache; float64 throughout, so only the speed changes. That change also gave the CPU-only combine and collect jobs a GPU request, so I removed it with `scontrol update TresPerNode=` on 32110261/70/82/84; dependencies are intact. Heart finished with 200 shuffles (main 6.6 min, nulls 0.6–2.1 min, combine 15 s).

### 2026-12-07 [AI] P2 study run complete: per-section verdicts (Q6/Q7 rule; reading of half 1 still to be confirmed)
- **All 25 jobs completed**, with no requeues and no CUDA out-of-memory fallbacks. GPUs allocated: RTX PRO, L40S and L4 (22 GB). All 16 null jobs reached 200 shuffles. Outputs are in `results/p2/<section>/` and `results/p2/verdict.csv`.
- **Wall times:**
  - Main: heart 6.6 min, mouse 26 min, tonsil 66 min, breast 55 min.
  - Null jobs: 0.6–44 min.
  - Combine: under 3 min each.
- **Verdict table** (M1, top-50 genes, primary inclusion; A = MAE pooled, B = expression pooled):

  | Section | n | K | Median r/ceiling, A | Median r/ceiling, B | Half 1 | Δ_within | Δ_overall | Δ_overall − Δ_within [95% CI] | Half 2 | Rule |
  |---|---|---|---|---|---|---|---|---|---|---|
  | Heart | 18,619 | 5 | 0.241 [0.224, 0.262] | 0.235 [0.227, 0.261] | holds | −0.0004 | −0.0004 | 0.0000 [−0.0071, 0.0122] | no | **no** |
  | Mouse 57 | 52,150 | 10 | 0.214 [0.203, 0.225] | 0.229 [0.218, 0.240] | holds | 0.0053 | 0.0409 | 0.0356 [0.0220, 0.0464] | holds | **holds** |
  | Tonsil 2 | 744,692 | 8 | 0.278 [0.269, 0.285] | 0.293 [0.286, 0.300] | holds | 0.0080 | 0.0092 | 0.0012 [−0.0018, 0.0083] | no | **no** |
  | Breast rep2 | 760,423 | 5 | 0.246 [0.238, 0.260] | 0.257 [0.250, 0.271] | holds | 0.0032 | 0.0165 | 0.0133 [0.0085, 0.0185] | holds | **holds** |

  - Under Q7, P2 is **not supported overall**: the rule holds in mouse 57 and breast rep2, and fails in heart and tonsil 2 because half 2 fails there. It is reported per section, as observed.
  - The sensitivity inclusions (no ceiling threshold; ceiling ≥ 0.2) give the same verdicts in every section.
  - Half 1 holds in every section, also by the stricter reading (CI upper bound < 0.5). So the open question about the half-1 reading (entry above) does not change any verdict.
- **Inclusion** (top-50 pairs kept/total): heart 223/250 (27 undefined ceiling), mouse 497/500, tonsil 400/400, breast 249/250. No type fell below 50 cells. Unresolved cells excluded (embedded): heart 4,699, mouse 0, tonsil 31,325, breast 27,546.
- **Observation only; nothing changed.** In every section almost every detected gene has a ΔR² significant against the 200-shuffle within-type null at FDR 0.05, for all four embedding rows including random-init. Heart 70–73 of 73 genes, mouse 239–246 of 246, tonsil 121/121, breast 144/144. So beating the null is not specific to trained encoders. The depth and size rows (dR2_depth, dR2_size in summary.csv) are the planned checks for what drives it.

### 2026-12-07 17:20 [AI] Section-ID probe split into one job per panel
- Single job 32104993 had finished 1 of 14 panels (P0, 89 min) after ~4 h and would not finish within its 12 h limit; cancelled at the student's request.
- `scripts/section_id.py` gained `--panel` (one panel per job) and `--combine`; the 4 embeddings now run in parallel processes. Fits, folds, seeds, C grid, bootstrap and metrics are unchanged; P0 part kept.
- P5 run in the interactive session as a test (44 s). Jobs: P1 32138193, P11 …195, P12 …196, P13 …197, P15 …198, P16 …199, P17 …201, P18 …202, P2 …203, P3 …205, P5 …206 (will skip), P6 …207, P8 …208; combine 32138209 (afterok all).

### 2026-12-07 [Student] P1 decision rule: reading and pooling (decided after all P1 results were seen)
- PLAN.md line 311 ("B beats A on kNN accuracy and balanced accuracy at both levels") is ambiguous: (1) kNN accuracy and kNN balanced accuracy; (2) kNN accuracy and probe balanced accuracy. The AI recommended (2), citing PLAN.md lines 276–277 (balanced accuracy defined for the probe) and the pre-results Fig 2 design (LOG line 424). **The student chose reading 1.**
- **P1 is judged pooled over the four held-out sections** (student). The pooled statistic is not yet defined; the AI's proposal, pending student confirmation: the unweighted mean over sections of per-section B − A, CI from averaging the per-section block-bootstrap draws (sections independent).
- Per section, all four sections' CIs exclude 0 for kNN accuracy and kNN balanced accuracy at both levels, so the reading-1 verdict does not depend on the pooling definition.
- Sensitivity (to report in Table 2): under reading 2, heart coarse probe balanced accuracy B − A = +0.007 [−0.002, 0.016] includes 0; all other section × level comparisons exclude 0.

### 2026-12-07 [Student] P2 half-1 reading confirmed (after P2 results were seen)
- Half 1 = median over included (type, gene) pairs of within-type r ÷ √r_full, point estimate < 0.5, for A and B (reading a; the worker's implementation, unchanged).
- Sensitivity (AI, from per_type_gene.csv): ratio of medians 0.208–0.289; share of pairs below 0.5 = 92–97%; CI upper bounds < 0.30. Every reading gives half 1 holds in all 4 sections, so the verdict does not depend on it.
- P3 across sections was not pre-specified; Table 2 applies it per section like P2 (Q7). It holds in all 4, so pooled would agree.

### 2026-12-07 [AI] EXPLORATORY gene ranking (student request; not pre-registered, no decision rule)
- `notebooks/p2_gene_ranking.py` → `results/p2/gene_ranking/{<section>.csv, top_genes.md}`: per gene, dR2 of each embedding over cell type, over type + area, and over type + log counts (ranking key: B over type + log counts), from existing P2 outputs; no new fits.
- Observations: proliferation genes (MKI67, TOP2A, CENPF, CDK1, PCNA) rank near the top in tonsil and breast with low R2(type); most other top genes are subtype markers within the coarse P2 types (e.g. mouse Prox1, Lamp5, Calb1; tonsil T-cell genes; breast stromal genes), i.e. residual cell identity rather than type-independent signal.

### 2026-12-07 [AI] EXPLORATORY fine-cluster gene ranking (student request; not pre-registered)
- `scripts/p2_fine_explore.py` (jobs 32140972–75): P2's M0/M2/M2s/M2d per embedding with the thin1 fine Leiden clusters (12–18 per section) as the type control; same rows as the P2 run (checked by digest), no head/M3/null/bootstrap. `notebooks/p2_gene_ranking_fine.py` → `results/p2_fine_explore/comparison.md`.
- Share of B's summed dR2_depth that remains with fine clusters: heart 81%, mouse 38%, tonsil 81%, breast 63%.
- Mouse: hippocampal/cortical/thalamic neuron-subtype genes collapse (Prox1 0.109→0.004); the top becomes vascular and glial genes (Cldn5, Gfap, Adgrl4, Opalin, Emcn) with unchanged R2(type), i.e. probably mixed/contaminated cells. Proliferation genes stay at or rise to the top in tonsil (MKI67 4, CDK1 8) and breast (TOP2A 1, CENPF 2, MKI67 7); breast stromal genes (LUM, POSTN, MMP2) drop.

### 2026-12-07 [AI] Section-ID probe complete; Fig 4d filled
- Per-panel jobs 32138193–208, combine 32138209 → `results/shortcuts/section_id/{section_id,section_id_pairs}.csv`; `notebooks/fig4.py` rerun.
- Balanced accuracy above chance, 14 panels: random-init 0.02–0.31; A (pooled) 0.06–0.55; B 0.06–0.61. B − A mean +0.043 (CI excludes 0 in 12/14, min −0.002); both trained models exceed random-init in 14/14. Section identity is decodable from every embedding, more so from B.

### 2026-12-07 [AI] Age side project (student request; outside PLAN.md): MERFISH brain-aging data scoping
- `scripts/globus_merfish_batch.sh`: per region, one DAPI z-plane + Cellpose cell tables + transform (~16 GB / 2-region experiment vs 647 GB full). Globus CLI in separate venv `.globus_env/` (kept out of `.env`).
- Table S4 (`data/merfish_mousebrain/2023-12-22736D-TableS4_SampleInformation.xlsx`): 50 mice, 2 per slide in most cohorts. Downloaded folder = slide A1, OC4 + OE3, both 19 mo (no age contrast). region_0/region_1 → mouse mapping is not recorded in the raw folder (experiment.json names them "Region 2"/"Region 1").
- Globus task 44878a8d-f2c0-11f1-a30d-0effc68fde15 (student approved): slides A8 (1-46), A9 (7-42), A7 (11-38), A10 (14-33), A6 (19-30), A3 (YC3-OC3); DAPI z3 + Cellpose tables per region, 90 files, ~100 GB. Only batch A (A1–A10) is on the source collection. Zenodo 13883177 aging_coronal.h5ad + exercise.h5ad → data/merfish_mousebrain/zenodo_13883177/.

### 2026-12-07 [Student] Fig 2 panel a: layout 1
- Final panel a = `results/figures/fig2a_layout1[_noNuSPIRe].{pdf,png}`. Fig 1 fixes: student, Dec 8.

### 2026-12-07 [Student] NuSPIRe not added
- NuSPIRe is not embedded or evaluated; figures use the `_noNuSPIRe` versions. Resolves the open decision. Student asked for tonight: exclusion-by-cell-type check, P2 nucleus-only robustness, and the age side project (segmentation may start without further check-in once data arrive).

### 2026-12-07 [AI] Required check done: exclusion by cell type (held-out sections)
- `scripts/exclusion_by_type.py` → `results/exclusion_by_type/{by_lineage.csv, by_fine.csv, summary.md}`. Labels: P1 "all" lineage and fine names; filters in pipeline order (R > 10 µm, other extraction reasons, area < 8 µm², dapi_stretched < 0.15). Kept and R-removed counts equal the extraction funnel exactly in all 4 sections.
- Overall removed: heart 9.4%, mouse 11.1%, tonsil 6.0%, breast 8.1%. Pre-set flag (n ≥ 50, removed ≥ 25% and ≥ 2× section rate): **no lineage flagged**; one fine type flagged: mouse Excitatory L5/6 (Fezf2/Bcl11b/Nts), n = 92, 26% removed, almost all by the dim filter.
- Pattern to report (not flagged): in mouse the dim filter removes neurons more than glia (excitatory 15.5%, other 13.3%, inhibitory 12.3% vs astrocyte 4.4%, oligodendrocyte 1.3%), so neurons are under-represented by ~15% relative to glia. Elsewhere the area filter dominates (heart Mural 11.7%, tonsil Fibroblast 9.9%, Unresolved 15–19%). R > 10 µm removes ≤ 0.9% of any lineage.

### 2026-12-07 [AI] P2 robustness: nucleus-only target submitted
- Code (commit after c34b07e): `src/eval/p2.py` `nucleus_x2` + `load_p2_inputs(target="nucleus")`; `scripts/p2_run.py --target nucleus` → `results/p2_nucleus/`. Only the target changes: x2_nuc = nuclear part of x2, drawn exactly as Hypergeometric(N, C−N, x2) per cell × gene (N = h5 counts_nucleus, C = whole-cell counts), so it depends on the x1 labels only through the same thinning. Labels, rows, folds, embeddings, depth covariate (log x1 total, whole cell), head rows, gene rule (≥ 5% detection) and decision rule unchanged; genes and top-50 are re-selected on x2_nuc.
- Heart test: default path reproduces the study digest and genes; nucleus target keeps the same 23,318 rows, N ≤ C everywhere, 17.6% of counts nuclear, median x2 total 37 → 6, 25 genes pass detection (73 whole-cell), 792 nuclei with zero nuclear x2.
- Jobs: main 32179811/827/848/859, 16 nulls, combines 32179824/41/57/66, collect 32179868 (all mit_preemptable, requeue).

### 2026-12-08 [AI] Age side project: segmentation choices (prototype on slide A1, mice OC4/OE3, both 19 mo; no age contrast)
- **Data:** Zenodo 13883177 `aging_coronal.h5ad` (md5 matches the record). obs index = `<EntityID>-<mouse_id>`, same EntityID as the raw `cellpose_cell_metadata.csv`, with mouse_id, age, cohort, slide_id, celltype, region, subregion → region-to-mouse mapping is a join (crops.py requires ≥ 99% of matched cells from one mouse). Globus: only batch A (A1–A10) is on the source collection; first task stalled on 4 optional files missing at the source (3 experiment.json, 1 summary.png), cancelled and resubmitted without them (2851a5ec…); script now skips absent optional files.
- **Plane:** z3. A Laplacian-variance focus metric picked z0 in 23/24 tiles, but by eye z0 is covered in small ring artefacts (beads/debris at the coverslip) with blurred nuclei; z3 nuclei are in focus. Metric rejected; z3 kept.
- **Resolution:** 2×2 mean binning, 0.108 → 0.216 µm/px (Xenium DAPI 0.2125); crops then use the Xenium `Cropper` unchanged (20 µm → 112 px, dilation 2 px, zero outside, per-region 99.5th-percentile scale, dapi_stretched on 30 µm); R > 10 µm excluded; area/dim filters at load time.
- **Segmentation:** Cellpose 3.1 `nuclei`, diameter 37 px (8 µm), default thresholds, 2048-px blocks with 96-px margin (`.cellpose_env/`, separate from `.env`). On a 332 µm tile every clearly visible nucleus is segmented, but only 51% of cells with ≥ 20 transcripts get exactly one in-plane nucleus (z2/z4 same; MIP z1–6 57%; CLAHE 58%; log/sqrt worse; looser flow/cellprob adds mostly debris). Unmatched cells are mostly large round (neuron-like) cell bodies with no or very dim in-plane DAPI. Kept the simplest setting; coverage is reported per region (`data/age/h5/*.funnel.json`). Consequence to report: dim/large (neuronal) nuclei are under-represented, as in the Xenium dim filter; each slide pairs a young and an old mouse, so the bias is shared across ages within a slide.

### 2026-12-08 [Student] Age analysis pre-registered
- `notes/age_prereg.md` (drafted by [AI] before any age result; approved by the student). H2 direction (A vs B) to be set by the student on Dec 8 before any age metric is computed. Pipeline steps up to embeddings/features may run; no age classifier or metric runs until H2 is filled in.
- Globus: the email reporting task 44878a8d… as FAILED is the cancelled first attempt; the retry 2851a5ec… is the live transfer (0 faults).
- [AI] 2026-12-08 ~00:45. Full-region segmentation test (A1 region_0, job 32182872 after a uint16→uint32 label-id fix): 59,595 nuclei, 221 blocks, 6.9 min on an L40S. Block-seam QC (`results/age/proto/seam_check.png`, densest block corner): nuclei crossing block edges intact, 0 fragmented labels. Waiter 32182873 is now released to submit the 6-slide chain when Globus task 2851a5ec… succeeds.
- [AI] 2026-12-08 ~01:00. Crop step end-to-end on A1 region_0 (job 32185504, 1.9 min): region_0 = mouse **OE3** (65,942 annotated cells = Table S4 count exactly); 80% of annotated cells have exactly one in-plane nucleus; 52,474 crops (`data/age/h5/A1_region_0_mOE3.*`). `exercise.h5ad` md5 verified.
- **Domain shift found (QC, `results/age/proto/crops_merscope_vs_xenium.png`):** MERSCOPE masks are ~2× larger than Xenium's (median 68 vs 36 µm²; Cellpose outlines include the blur halo; Xenium nuclear masks are tight) and the MERSCOPE plane is smoother (chromocenters barely visible vs clear in Xenium). Load-time filters pass 99.5% vs 89%. Does not bias young-vs-old comparisons within MERSCOPE (same pipeline for both mice on a slide) but reduces transfer from Xenium training. Option for the student (not applied): tighten each Cellpose mask to its bright core (e.g. per-nucleus Otsu inside the mask) to match Xenium's area distribution; this only reruns the crop step (~2 min/region), no re-segmentation. Decide before any age metric (pre-registration not affected: it fixes the analysis, not this preprocessing detail; log either way).

### 2026-12-08 [AI] P2 robustness result: nucleus-only target (`results/p2_nucleus/verdict.csv`)
- All jobs completed (collect 32179868). Same rows, folds, embeddings and decision rule as `results/p2/`; only the target (nuclear part of x2) and the gene set re-selected on it differ (G: heart 25, mouse 162, tonsil 76, breast 99 vs 73/246/121/144).
- **Half 1 holds in 4/4** (as whole-cell). Median r ÷ ceiling rises: A 0.31–0.36, B 0.33–0.36 (whole-cell 0.21–0.28). With ~6 nuclear counts per cell the ceiling is itself low and noisy, so the higher ratio is not evidence that the image predicts nuclear RNA better.
- **Half 2 (Δ_overall − Δ_within > 0):** mouse holds (0.015, CI 0.008–0.035), breast holds (0.010, CI 0.004–0.013), tonsil fails (0.0004, CI −0.004–0.005), **heart flips to holding** (0.018, CI 0.0002–0.029; lower bound just above 0; fails the ceiling-0.2 sensitivity, as in whole-cell).
- P2 rule holds in 3/4 sections nucleus-only vs 2/4 whole-cell. Pre-registered P2 verdict stays "not supported" (primary target is whole-cell); report as a robustness row: the conclusion is not driven by cytoplasmic counts, and heart is borderline under either target.
- [AI] 2026-12-08 ~morning. Globus 2851a5ec… SUCCEEDED (172/172, 68.6 GB, 0 faults); the waiter ran all 12 segmentations (3.6–5.4 min each, all completed) but 8/12 crop jobs failed: bug in `crops.py` R (boundary taken on a mask cropped to its bounding box → empty for nuclei that fill their box, and box-edge pixels never counted, so R was underestimated in the regions that ran). Fixed by padding the mask 1 px before `find_boundaries`. Pre-fix crops/embeddings (5 regions incl. A1 region_0) moved to `data/age/preRfix/` (not used); all 13 segmented regions re-cropped (jobs 32193207–32193272), embed 32193273 after them. No age metric has been computed.
- [AI] 2026-12-08 morning. Second crop bug: Cellpose EntityIDs repeat across regions and slides, so 4 regions (A6 r0/r1, A8 r1, A9 r1) matched two mice and the ≥ 99% check stopped them (no mislabelled output). `crops.py` now joins AnnData on EntityID **and** position (authors' center_x/y vs region cell metadata < 1 µm): 100% of the right mouse's cells match, 0% of the other mouse's. All 13 regions re-cropped with the same code (jobs in `data/age/SUBMITTED_posfix`). QC: **all 13 regions match Table S4 exactly** (mouse, slide, number of cells); 80–84% of annotated cells have exactly one in-plane nucleus; 41,577–66,576 crops per mouse (13 mice: 12 with age contrast on slides A3, A6–A10, plus OE3 on A1). Embed 32193771 → features array (13 tasks) after it. No age metric computed.
- [AI] 2026-12-08. Age inputs complete for all 13 regions: embeddings (A full_mae, B full_expr, random_init0; 384-d) in `results/age/embed/`, handcrafted (28) and CellProfiler (204) features in `results/age/features/` (embed 32193771, features array 32194352, all COMPLETED). Rows after load-time filters 41,292–66,196 per mouse; row counts agree across all 5 representations; 0 NaN. **Stopped here: no age classifier or metric run.** Waiting on the student for H2 in `notes/age_prereg.md` and the mask-tightening decision (tightening would mean re-running crops → embed → features, ~1.5 h).
