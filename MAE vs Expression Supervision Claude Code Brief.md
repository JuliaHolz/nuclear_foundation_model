# MAE vs Expression Supervision: Claude Code Brief

Dec 2, 2026 · @Julia

## Goal and predictions

Train two DAPI nucleus encoders that are identical except for their training objective, then measure what each objective puts into the embedding. Model A is a masked autoencoder (generative: p(masked pixels | visible pixels)). Model B predicts gene expression with a negative binomial likelihood (generative: p(counts | nucleus image)). Both use the same ViT-S encoder, the same nuclei, the same preprocessing and the same GPU-hour budget.

The scientific question: when an encoder is trained to predict expression from nuclear morphology, how much of what it learns is cell-type identity, and how much is expression variation within a cell type? The NuSPIRe paper (Hua, Li & Zhang, [Genome Biology 2026](https://link.springer.com/article/10.1186/s13059-026-03987-2)) reports that morphology predicts expression. The single-cell image-to-expression models we checked (GHIST, sCellST, GC-MoE, SPiRiT) report per-gene correlations across all cells, with no within-cell-type evaluation.

Predictions, stated before any training:

1. **P1 — Separation.** B separates cell types better than A. This is expected, since the labels come from expression; the size of the gap is the result.
2. **P2 — Within type.** Both models capture only a small fraction of within-type expression variation once measured against a noise ceiling, and B's advantage over A shrinks within type.
3. **P3 — What is discarded.** A retains more cell-type-independent morphology (size, integrated DAPI intensity, texture) than B.

Every outcome is reportable: a clean negative result on P2 is as useful as a positive one.

## Ground rules for the agent

The student is examined orally on every result, so traceability and correctness come before speed.

1. **Never fabricate.** Do not invent URLs, file names, gene lists, panel memberships or numbers. Derive panels from each bundle's feature list. If something can't be found or verified, stop and add it to Open decisions.
2. **Stop at every ⛔ checkpoint** and summarise for the student before continuing. Do not change a prediction, metric, split or held-out section after seeing results; if a change is needed, log it with the reason.
3. **The two models differ only in config.** Same code path, encoder, data, sampler, augmentations, seed scheme and budget. Any asymmetry must be logged and justified.
4. **Config-driven and seeded.** Each run gets a YAML config, fixed seeds, and an output folder with the config, git hash and metrics.
5. **Simple, explainable methods.** No technique the student couldn't derive on a whiteboard.
6. **Keep `LOG.md`**: decisions, surprises, and which steps the agent wrote versus the student. This feeds the course's required AI-use statement.
7. **Controls are results.** Every evaluation table includes a random-init encoder, a trivial baseline and a shuffled or permutation null.

## Compute and code structure

**Budget.** Two or more A100/H100-class GPUs, so A and B train at the same time, one GPU each. Target about 12 GPU-hours per model, identical for both. The pilot run measures throughput and sets the dataset size; do not rely on estimates in this brief. Mixed precision (bf16) for both. Use SLURM job scripts if the cluster uses SLURM.

Stack: Python 3.11, PyTorch, `timm` (ViT), `h5py`, `scanpy`/`anndata`, `pyarrow`, `zarr`, `tifffile`, `scikit-image`, `scikit-learn`, `shapely` (polygon geometry).

**Structure for later extension, at zero extra compute.** The student plans to add more prediction targets after the course (e.g. other imaging channels). Build the interfaces now; do not build the extension.

- The dataset returns dictionaries, and every target carries its own availability mask:

```
{"inputs":  {"dapi": [1,H,W]},
 "masks":   {"nucleus": [1,H,W]},
 "targets": {"expression": {"counts": [V], "mask": [V], "lib": (), "panel": ()}},
 "meta":    {...}}
```

- Augmentations apply the same flip/rotation to every image-like entry.
- The encoder returns both outputs it already computes and accepts optional visible-patch indices, so MAE uses the same interface: `encoder(x, keep_idx=None) -> {"tokens": [B,N,D], "pooled": [B,D]}`.
- Heads live in an `nn.ModuleDict`. Each implements `forward(enc_out, batch)` and `loss(pred, batch) -> (per_sample_loss [B], valid [B])`. The trainer sums `weight_k × masked mean loss_k` over the heads the config enables.
- Models A and B are the same script with `heads: [mae]` or `heads: [expression]`.
- Save the encoder checkpoint separately from the heads. Evaluation loads any encoder checkpoint and doesn't know how it was trained.
- No plugin framework beyond this.

**Version control.** On day 1, initialise a local git repository at the project root (`git init`; no remote unless the student asks). Commit code, configs, `PLAN.md`, `LOG.md`, `RESULTS.md`, `README.md`, the download commands file, the small tables in `data/meta/` and final figures. Commit at each ⛔ checkpoint with a message naming it. The `.gitignore` excludes data and incidental files:

```
data/*
!data/meta/
data/meta/downloads.log
*.zip
*.h5
*.hdf5
*.parquet
*.zarr*
*.tif
*.tiff
*.npy
*.pt
*.ckpt
results/**/checkpoints/
results/**/embeddings/
slurm-*.out
wandb/
scratch/
tmp/
__pycache__/
.ipynb_checkpoints/
.env
```

```
nuclear-objectives/
  PLAN.md  LOG.md  RESULTS.md  README.md
  configs/            # mae.yaml, expr.yaml, eval.yaml
  data/raw/           # one bundle at a time, deleted after extraction
  data/h5/            # one HDF5 per section
  data/meta/          # sections.csv, panels.json, gene_vocab.json, norm.json, splits.json
  src/
    extract.py        # bundle -> crops, masks, counts, metadata
    boxsize.py        # radius statistics from boundary files
    dataset.py        # dict batches, sampler, augmentations
    encoder.py        # ViT-S/8 with tokens + pooled outputs
    heads/mae.py  heads/expression.py
    train.py
    embed.py          # any encoder checkpoint -> embeddings
    eval/separation.py  eval/expression.py  eval/ceiling.py  eval/controls.py
  notebooks/          # figures only, read from results/
  results/  slurm/
```

## Data: sections, tiers and held-out split

Source list: Table S3 of the NuSPIRe paper (the student's spreadsheet `13059_2026_3987_MOESM2_ESM.xlsx`, sheet "Table S3"), which has 56 Xenium sections with 10x dataset-page links. Drop `Mouse_brain_xenium_tiny`: it is a subset of the same demo as `Mouse_brain_xenium`, so keeping it double-counts cells. That leaves 55. Several sections share one dataset page (e.g. the 4 colon, 3 human brain and 6 AD time-course sections); map section names to files on each page carefully and log the mapping in `data/meta/sections.csv`.

**Panels.** Define a panel as the exact gene list in each section's feature file, not by name. Expect roughly 12–18 distinct gene sets. Panel names in the table below are expectations to verify.

| Tier | Sections | Expected panel | Count |
| --- | --- | --- | --- |
| 1 | `Mouse_brain_coronal_xenium_{25,57,134}`, `..._TgCRND8_{25,57,179}` | Mouse brain + 99-gene add-on (347 genes) | 6 |
| 1 | `Human_{heart_nondis, kidney, kidney_cancer, liver_cancer, liver_non, lung_cancer, lymph_node, pancreas, skin_multi_1, skin_multi_2, tonsil_1, tonsil_2, pancreatic_cancer}_xenium` | Human multi-tissue and cancer (377 genes) | 13 |
| 1 | `Human_breast_idc_xenium_rep1`, `rep2` | Human breast (verify count) | 2 |
| 2 | Remaining 25 human sections: immuno-oncology panel with add-ons, breast custom, colon, bone marrow, melanoma, human brain, human lung, multimodal-segmentation sets | Various | 25 |
| 2 | Remaining 9 mouse sections: fresh-frozen brain (demo + 3 replicates), colon, bone ×3, pup | Various | 9 |

Process Tier 1 first. Add Tier 2 only if Tier 1 extraction is done by end of day 2 (⛔ student decides). Within Tier 2, prioritise the immuno-oncology sections and the human brain and lung sets.

**Held-out sections.** Excluded from training for both models; used only for evaluation.

| Held-out section | Training keeps | Tests |
| --- | --- | --- |
| `Mouse_brain_coronal_xenium_57` (WT 5.7 months) | Other 5 time-course sections | NuSPIRe's own gene-expression task, on an unseen section |
| `Human_tonsil_xenium_2` | `tonsil_1` and the multi-tissue panel | Immune cell types |
| `Human_breast_idc_xenium_rep2` | `rep1` | Tumour microenvironment |
| `Human_heart_nondis_xenium` (optional) | Multi-tissue panel, no heart | A tissue neither model has seen |

Table S3 lists exactly 56 Xenium rows, matching NuSPIRe's 56 pretraining sections. That suggests the AD time-course sections the paper used for gene-expression evaluation were also in its pretraining. Note this in the paper's background; it is why this project holds sections out.

**Downloads.** The student provides `xenium_dataset_download_commands.txt` at the project root, copied from 10x's batch-download option. It covers the Tier 1 sections only.

- Use only URLs from this file. Never search for, construct or guess a URL.
- Parse out the URLs; don't run the commands as written. Download only the files the pipeline needs: the DAPI morphology image, nucleus masks or boundaries (`cells.zarr.zip`, `nucleus_boundaries.parquet`), the cell-by-gene matrix, `transcripts.parquet`, `cells.parquet` and the `experiment.xenium` metadata. Skip everything else (Explorer files, H&E and other images, analysis outputs, input files). If the needed files exist only inside the output bundle zip, download the zip and extract only those members.
- First map every URL to a Table S3 section name in `data/meta/sections.csv`. ⛔ Show the mapping before downloading anything, and flag any section with no URL or an ambiguous match.
- Use resumable downloads (`curl -C -` or `wget -c`), check file sizes or checksums where given, and log each file in `data/meta/downloads.log`. Check whether compute nodes have internet access; downloads may need a login or data-transfer node.
- Tier 2 has no links yet. If Tier 2 gets the go-ahead, ⛔ stop and ask the student for a Tier 2 commands file.

## Preprocessing

Each input is a fixed-size box centred on one nucleus, at a constant physical scale, with everything outside the nucleus set to zero. Neighbouring nuclei are never visible.

**1. Crop size: same as NuSPIRe.** Each crop is a 20 µm × 20 µm square centred on the nucleus centroid, resized to 112 × 112 px. This matches NuSPIRe's pretraining crop and input size (about 0.18 µm per pixel after resizing).

- Read the pixel size from each bundle's metadata (commonly 0.2125 µm, so 20 µm is about 94 native pixels and resizing to 112 is a mild upsample). Crop at native resolution, resize the image bilinearly and the mask with nearest-neighbour, then zero outside the resized mask so the edge stays sharp. Use the same interpolation for every section.
- Unlike NuSPIRe, do not use random resized cropping during training: absolute nuclear size is signal, and a fixed 20 µm crop keeps it.
- Nuclei that don't fit: compute R = the largest distance from centroid to boundary, from `nucleus_boundaries`. Exclude nuclei with R > 10 µm, since they would be clipped. Report the excluded fraction per section and tissue, with a gallery of 50 excluded nuclei. ⛔ If any tissue loses more than 1% of its nuclei, discuss before extracting.

**2. Image and mask.**

- DAPI source: the 2D focus image (`morphology_focus` channel `0000` in newer bundles; `morphology_focus.ome.tif` or `morphology_mip.ome.tif` in older ones). Log which file was used per section.
- Nucleus mask: from `cells.zarr.zip` where present; otherwise rasterise the boundary polygons, which are simplified. Dilate the mask by 1–2 px, then zero everything outside it.
- Centre the box on the mask centroid. Skip nuclei whose box crosses the image edge.

**3. Intensity normalisation.** Per section, not per crop: divide by that section's 99.5th percentile of within-nucleus DAPI, clip to \[0, 1\], store as uint8. This removes scanner and stain differences between sections while keeping each nucleus's brightness, which carries DNA-content information. Store the constants in `norm.json` keyed by section and channel (`norm[section]["dapi"]`).

**4. Augmentation.** Horizontal and vertical flips and 90° rotations only. No random resized crop or scale jitter: absolute nuclear size is signal.

**5. Quality filters.** Drop nuclei with mask area below a minimum (set from the area histogram; log the value), cells with fewer than 10 counts, and cells without a nucleus.

**6. Expression targets.**

- Primary: whole-cell counts from the cell-by-gene matrix.
- Robustness: nucleus-only counts rebuilt from `transcripts.parquet`, using rows with `overlaps_nucleus = 1` and quality value ≥ 20. Extract these while each bundle is on disk; they're cheap.
- Gene vocabulary: the union of genes over all panels, separate for human and mouse. Exclude control probes and non-gene codewords.

**7. Storage.** One HDF5 file per section, chunked and compressed: `images/dapi` (zeroed crops, uint8), `masks/nucleus` (bit-packed or uint8), `expr/counts_cell`, `expr/counts_nucleus`, `meta` (cell ID, centroid in µm and px, crop origin, pixel size, panel ID, software version, DAPI file used, channels available in the bundle). Extract up to 100,000 nuclei per training section, stored in random order with a logged seed, so the final per-section cap (set after the pilot run) is simply the first N rows. Extract all nuclei for held-out sections. Delete each raw bundle after extraction and a spot check of 20 crops.

## Models

Both models share one encoder definition and are trained from the same random initialisation seed. Only the head and loss differ.

**Shared encoder.** ViT-S with 8-px patches: 12 layers, width 384, 6 heads, about 22M parameters, 1 input channel, learned position embeddings for the 14×14 grid (112 px / 8 px patches). The `pooled` output is the mean of the patch tokens. MAE's loss never touches a CLS token, so mean pooling keeps the evaluated representation the same kind for both models; also save the CLS token for comparison.

**Model A: masked autoencoder** (He et al. 2022; NuSPIRe used the same objective).

- Mask 75% of patches uniformly at random. The encoder sees only visible patches.
- Decoder: 4 transformer blocks, width 256, 8 heads (about 3M parameters), predicting the pixels of every patch.
- Loss: MSE on **masked patches that contain at least one nucleus pixel**. With zeroed backgrounds most patches are blank, and including them would mostly reward predicting zeros.
- Targets are the stored, section-normalised pixels. Do not use MAE's per-patch pixel normalisation option; it would erase absolute intensity.

**Model B: expression prediction.** The readout follows scVI's decoder (Lopez et al. 2018) and GLM-PCA (Townes et al. 2019), with the cell's latent vector coming from the image encoder. For cell c in a section with panel p:

```
h_c   = MLP(pooled_c)                       # 384 -> 512 -> 256, GELU
η_cg  = h_c · e_g + b_{g,p}                  # e_g: learned gene embedding (dim 256)
ρ_cg  = softmax over g ∈ panel p of η_cg     # predicted proportions
μ_cg  = ℓ_c · ρ_cg                          # ℓ_c = observed total counts over panel genes
x_cg  ~ NB(mean μ_cg, inverse dispersion θ_{g,p})
```

The NB log-likelihood (variance μ + μ²/θ):

```latex
\log \mathrm{NB}(x \mid \mu, \theta) = \log\Gamma(x+\theta) - \log\Gamma(\theta) - \log x! + \theta \log\frac{\theta}{\theta+\mu} + x \log\frac{\mu}{\theta+\mu}
```

Design points and their basis:

- **Gene embeddings over the union vocabulary**, not one head per panel. A gene measured in several panels shares one e\_g. Human and mouse vocabularies stay separate.
- **Missing genes are excluded from the loss**, as totalVI does for differing protein panels (Gayoso et al. 2021). Implement by setting η to −∞ for unmeasured genes before the softmax and masking the NLL.
- **Observed library size** ℓ\_c is given, so the model predicts composition rather than total counts, which mostly track cell size.
- **Per-(gene, panel) intercept and dispersion** treat panel like scVI's batch covariate (scVI's "gene-batch" dispersion). They absorb probe-efficiency differences and each panel's average profile.
- Loss per cell = mean NLL over that cell's measured genes; batch loss = mean over cells.

```
logits = h @ E.T + bias[panel_id]            # [B, V]
logits = logits.masked_fill(mask == 0, -inf)
mu     = lib[:, None] * softmax(logits, dim=1)
theta  = exp(log_theta[panel_id])            # [B, V]
nll    = -nb_log_prob(counts, mu, theta) * mask
loss   = (nll.sum(1) / mask.sum(1)).mean()
```

**Head sizes.** The encoders are identical; that is the comparison. The heads are discarded after training: about 3M parameters for the MAE decoder, about 1–1.5M for the expression head depending on vocabulary size. Report both, and explain in the paper why exact head-size matching isn't meaningful.

## Pilot run: check and calibrate

Before committing the full budget, run both models for 1–2 hours on a small subset. The pilot confirms both pipelines train correctly, measures throughput, and sets how many cells the full runs use. Use the final configs; only the data size differs.

**Pilot data.** Four Tier 1 training sections covering the main panels and tissues: one AD time-course section (WT 2.5 months), `Human_tonsil_xenium_1`, `Human_lung_cancer_xenium` and `Human_breast_idc_xenium_rep1`. Use the first 25,000 nuclei of each (100,000 total), with 2% spatial-block validation. For a quick probe, also embed a 5,000-nucleus subset of held-out `Mouse_brain_coronal_xenium_57` with rough Leiden-cluster labels. These pilot labels are a sanity check only, never reported.

**Runs.** A and B in parallel, one GPU each, 1 hour each, with a hard 2-hour limit.

**Checks**, each pass/fail:

1. Losses fall smoothly, with no NaNs and stable gradient norms.
2. MAE: validation loss on foreground patches is below a baseline that predicts each patch's mean intensity. Save a gallery of 16 validation reconstructions.
3. Expression: per-panel validation NLL is below an intercept-only NB baseline (per-gene mean, same dispersion setup) for every panel. Validation Pearson r is positive for known marker genes.
4. Quick kNN cell-type accuracy on the held-out subset: both A and B beat the random-init encoder. If not, debug before scaling up.
5. Throughput: steady-state images/s per model, and GPU utilisation above about 80%. If data loading is the bottleneck, fix it now (more workers, chunk-aligned HDF5 reads, or preloading into RAM).
6. Peak memory and the largest batch size that fits.

**Calibration.** Both models train on the same cells, so the slower one per image (normally B, which sees all 196 patches) sets the dataset size:

```
N_total     = throughput_B × (12 h × 3600 s) / E_B        # E_B = target epochs for B
cap/section = min(available, N_total / number of training sections)
```

Start from E\_B = 20, then check that A reaches at least about 50 epochs at its own throughput on the same N\_total. These epoch targets are starting points: if the pilot loss curves are still falling steeply, favour more epochs over more cells. If N\_total exceeds what Tier 1 provides, that argues for adding Tier 2 sections rather than raising the cap.

⛔ Report a pilot table (checks, throughput, proposed N\_total and cap per section) before the full runs. The pilot appears in the paper only as a methods note on calibration.

## Training strategy

Both models train on the identical capped nucleus set, with mixed batches and the same GPU-hour budget; they differ only in head and loss.

- **Data balance.** The per-section cap, set from the pilot, acts like temperature sampling (Arivazhagan et al. 2019), so no single large section dominates. Sample uniformly from the capped pool.
- **Mixed batches.** Every batch draws from all training sections and panels. Pad expression to the union vocabulary with a mask. This avoids the forgetting you get when datasets are trained one after another.
- **Validation.** Hold out 2% of nuclei per training section, chosen by spatial blocks, for loss curves and early diagnosis. This is separate from the held-out sections.
- **Optimiser.** AdamW, cosine schedule with linear warm-up (5% of steps), bf16. Starting points: MAE lr 1.5e-4 × batch/256, weight decay 0.05, batch 1024; expression lr 1e-4 × batch/256, weight decay 0.05, batch 512. Run a learning-rate sweep only if the pilot shows instability; log it.
- **Matched budget.** About 12 GPU-hours each on the same GPU type, with the number of cells chosen from the pilot so both models fit. Report images seen and epochs. MAE runs only 25% of patches through the encoder, so it completes more epochs per hour, which it needs.
- **Loss weighting.** Plain mean, no task weighting (Kurin et al. 2022). Only if per-panel validation curves show one panel dominating: divide each panel's NLL by the NLL of a per-gene-mean baseline on that panel. Log the decision.
- **Logging.** Per-head loss, per-panel validation NLL for B, MAE validation loss on foreground patches, throughput, and checkpoints every 10% of the budget. Save the encoder separately.
- **Stretch only.** If both runs finish with time to spare: a third model with both heads (`heads: [mae, expression]`). Do not start it before the evaluation pipeline has run on A and B.

## Evaluation

All evaluation runs on the held-out sections, from frozen encoders, with the same protocol for every embedding.

**Embeddings compared.**

| Embedding | Purpose |
| --- | --- |
| A (MAE), mean-pooled; also CLS | Generative image objective |
| B (expression), mean-pooled | Supervised expression objective |
| Random-init ViT-S, same architecture | What the architecture alone gives |
| Handcrafted features: area, perimeter, eccentricity, solidity, mean and integrated DAPI intensity, GLCM texture | Classical morphology |
| NuSPIRe (optional) | Reference only: it saw these sections in pretraining and never saw zeroed crops |

**Cell-type labels.** On each held-out section, cluster expression (normalise, log1p, PCA, Leiden) at a coarse level (major lineages) and a fine level (subtypes), and annotate with marker genes from the panel. Use the **gene split**: randomly split each panel's genes into halves A and B, label using half A, evaluate expression on half B, then swap. This stops the labels from leaking the genes being predicted. ⛔ The student reviews annotations (UMAP plus marker dot plot) before any metric is computed.

**Splits within a held-out section.** Spatial blocks of about 500 µm, 5-fold block cross-validation. Never split at random by cell: neighbouring cells are correlated.

### 1. Cell-type separation

- Logistic-regression probe: balanced accuracy and macro-F1, per level (coarse, fine).
- kNN accuracy (k = 15, cosine), which needs no training. This matters for MAE, whose features are known to be less linearly separable.
- Label silhouette (cosine) and ARI/NMI of Leiden clusters on each embedding versus the labels (scib bio-conservation metrics, Luecken et al. 2022).

### 2. Expression beyond cell type

For each embedding: PCA to 256 dimensions, then ridge regression to log1p-normalised expression (counts / total × 10⁴), following the HEST benchmark protocol. Add Model B's own head as an extra row, converting proportions with log1p(ρ × 10⁴).

| Model | Inputs | Answers |
| --- | --- | --- |
| M0 | Cell-type label (one-hot) | How much a type average explains |
| M1 | Embedding | Standard "morphology predicts expression" |
| M2 | Label + embedding | Increment over type: ΔR² = R²(M2) − R²(M0) |
| M3 | Embedding → predicted type probabilities → expression | Does the embedding pass on only cell type? |
| M4 | Within type: residuals of observed and predicted after subtracting type means | Within-type Pearson r per gene per type |

- **Null.** Shuffle embeddings among cells of the same type (20 repeats). This keeps type information and destroys within-type morphology.
- **Gene selection.** Report all genes detected in ≥ 5% of cells; headline the top 50 by variance within type.
- **Multiple testing.** Benjamini–Hochberg at FDR 0.05 across genes for the ΔR² test against the null.

### 3. Noise ceiling

Without a ceiling, low within-type correlation can't be told apart from noisy counts. Split each cell's counts into two halves by binomial thinning: half₁ = Binomial(x, 0.5), half₂ = x − half₁, which is equivalent to assigning each transcript to a half at random. Compute log-normalised expression for each half and correlate the halves within type: r\_half. Correct to full depth with Spearman–Brown: r\_full = 2·r\_half / (1 + r\_half). If counting noise is roughly Poisson given each cell's true expression, the halves are independent, and √r\_full is the highest correlation any predictor can reach. Report within-type r as a fraction of √r\_full. Logic: data thinning (Neufeld et al., JMLR 2024).

### 4. What each objective discards (P3)

Ridge-probe each handcrafted feature (area, integrated intensity, texture) from each embedding, and report R². Also probe them within cell type.

### 5. Shortcut checks

- **Section identity.** On training-distribution validation nuclei, probe section ID among sections sharing a panel. High accuracy means the embedding encodes technical section differences.
- **Size alone.** Repeat the M2 analysis with nuclear area added to M0. If the increment vanishes, the embedding's within-type signal is mostly size.

**Decision rules, fixed before running.**

- P1 supported: B beats A on kNN accuracy and balanced accuracy at both levels, with paired bootstrap CIs (over spatial blocks) excluding zero.
- P2 supported: median within-type r for both models below 0.5 × ceiling on the top-50 genes, and B−A difference smaller within type than overall.
- P3 supported: A's R² exceeds B's for integrated intensity and texture, CIs excluding zero.
- Anything else is reported as observed, with per-gene and per-type breakdowns.

## Deliverables

The 5-page paper has room for about four figures and two tables. Generate each from a script in `notebooks/` that reads only from `results/`, saved as PDF and PNG.

| ID | Content |
| --- | --- |
| Fig 1 | Method: example zeroed crops across tissues; nucleus radius R per tissue against the 10 µm limit of a 20 µm crop; schematic of the shared encoder with two heads |
| Fig 2 | P1: kNN and probe accuracy per embedding, coarse and fine labels, with CIs; UMAPs of A and B coloured by type for one held-out section |
| Fig 3 | P2: per-gene R²(M1) vs R²(M0) for A and B; within-type r as a fraction of the noise ceiling |
| Fig 4 | P3 and shortcuts: handcrafted-feature R² per embedding; section-ID probe accuracy |
| Table 1 | Sections used, panels, nuclei per section, held-out status, excluded-nucleus fraction |
| Table 2 | One row per prediction: decision rule, observed statistic with CI, verdict |

Also deliver: `RESULTS.md` (every number cited in the paper with the run path that produced it), `LOG.md` (decisions and AI-use log), and a `README.md` that reruns each phase with one command.

## Schedule, checkpoints and fallbacks

The schedule assumes the paper is due around Dec 11; shift the dates if not. Training is front-loaded so evaluation and writing get the last four days.

1. **Dec 2–3:** Environment; `sections.csv` mapping; download boundary files and compute R. ⛔ Excluded fraction for the 20 µm crop. Write `extract.py`, test it on one time-course section, spot-check crops. Extract the four pilot sections and the held-out time-course section first; then start Tier 1 extraction in parallel jobs.
2. **Dec 3–4:** Write the dataset, encoder and heads; smoke test by overfitting both models on 1,000 nuclei. Run the pilot (1–2 hours per model, in parallel). ⛔ Pilot review: checks, throughput, cells per section. Tier 1 extraction continues meanwhile.
3. **Dec 4:** Finish Tier 1 extraction; gene vocabulary and panel table. ⛔ Tier 2 go/no-go, informed by the pilot's N\_total.
4. **Dec 5–6:** Full A and B runs in parallel (about 12 GPU-hours each). Meanwhile: labels and gene splits for held-out sections (⛔ annotation review), handcrafted features, noise ceiling, random-init embeddings.
5. **Dec 7:** Embed held-out sections with every encoder; run separation and expression evaluations. ⛔ Review first results.
6. **Dec 8:** Shortcut checks, P3 probes, robustness (CLS vs mean-pooled, nucleus-only counts). Stretch model only if everything else is done. End of day: freeze results, generate figures and `RESULTS.md`; no new experiments after this.
7. **Dec 9–11:** The student writes the paper and the AI-use statement.

**Fallbacks.**

- A pilot check fails → fix it before scaling up. If B still can't beat the intercept-only baseline on some panel after fixes, ⛔ discuss: it usually means a gene-to-panel mapping or masking bug.
- The pilot shows a data-loading bottleneck that can't be fixed quickly → preload the training set into RAM as uint8 and reduce N\_total to fit.
- Extraction is too slow → drop Tier 2 entirely, then lower the per-section cap.
- A full run diverges → one restart with a lower learning rate; otherwise report it as is.
- Within-type results come out null → that answers P2; do not add analyses to rescue it without logging why.

## Open decisions

Settled with the student: 2+ A100/H100-class GPUs, tiered sections, negative binomial on whole-cell counts, zeroed crops on disk. Still open; resolve on day 1 and record in `LOG.md`:

- [ ] Exact deadline (schedule assumes about Dec 11).
- [ ] Cluster details: scheduler, storage quota for crops (estimate after extracting one section), download bandwidth.
- [ ] Whether to include the optional held-out heart section.
- [ ] Whether to include NuSPIRe as a reference embedding.
- [ ] Final cells per section, from the pilot run's calibration.

## Sources

- Hua, Li & Zhang, [NuSPIRe, Genome Biology 27:71 (2026)](https://link.springer.com/article/10.1186/s13059-026-03987-2), Table S3 for the section list
- Lopez et al., [scVI, Nature Methods 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6289068); [scvi-tools model guide](https://docs.scvi-tools.org/en/1.4.2/_sources/user_guide/models/scvi.md)
- Townes et al., [GLM-PCA, Genome Biology 2019](https://link.springer.com/article/10.1186/s13059-019-1861-6)
- Gayoso et al., [totalVI, Nature Methods 2021](https://www.nature.com/articles/s41592-020-01050-x)
- Kurin et al., [In Defense of the Unitary Scalarization, NeurIPS 2022](https://arxiv.org/pdf/2201.04122)
- Arivazhagan et al., [Massively Multilingual NMT in the Wild](https://arxiv.org/pdf/1907.05019)
- Jaume et al., [HEST-1k benchmark](https://arxiv.org/html/2406.16192v2)
- Luecken et al., [scib benchmark, Nature Methods 2022](https://link.springer.com/article/10.1038/s41592-021-01336-8)
- Neufeld et al., [Data thinning, JMLR 2024](https://www.jmlr.org/beta/papers/v25/23-0446.html)
- [GHIST](https://www.biorxiv.org/content/10.1101/2024.07.02.601790v1.full), [sCellST](https://www.nature.com/articles/s41467-025-67965-1), [GC-MoE](https://arxiv.org/pdf/2606.02424), [SPiRiT](https://www.biorxiv.org/content/10.1101/2024.06.12.598686v2.full): image-to-expression models without within-type evaluation
- [Is H&E Image-to-Spatial Transcriptomics Simpler Than It Looks?](https://arxiv.org/pdf/2609.32857)
- Kraus et al., [CA-MAE, CVPR 2024](https://arxiv.org/abs/2404.10242)
- [10x Xenium output file reference](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/3.2/analysis/xoa-output-understanding-outputs)
