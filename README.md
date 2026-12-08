# MAE vs Expression Supervision (DAPI nucleus encoders)

Brief: `PLAN.md`. Decisions and AI-use log: `LOG.md` (start at "CURRENT STATUS / HANDOFF"). Every reported number with
its source file: `RESULTS.md` (generated). Heavy steps run on Slurm (`slurm/*.sbatch`, mit_preemptable, requeue-safe);
each script's header documents its inputs, outputs and resume behaviour. Run all commands from the project root.

## Rerun, one command per phase

| # | Phase | Command | Output |
|---|---|---|---|
| 0 | Environment | `./env_create.sh` (CellProfiler env: `sbatch slurm/cp_install.sbatch`) | `.env/`, `envs/cellprofiler/` |
| 1 | URL → section map | `.env/bin/python -I scripts/map_urls.py data/meta/xenium_dataset_download_commands_tier1.txt data/meta/sections.csv data/meta/url_map.csv` | `data/meta/url_map*.csv` |
| 2 | Download (per group of sections) | `sbatch slurm/fetch_group.sbatch SECTION...` (`fetch_full.sbatch SECTION URL` for bundles the CDN won't range-serve) | `data/raw/<section>/` |
| 3 | Nucleus radius R | `sbatch slurm/boxsize.sbatch` | `results/boxsize/R_<section>.parquet` |
| 4 | Crops | `sbatch slurm/extract.sbatch SECTION` (per section) | `data/h5/<section>.h5` |
| 5 | Extraction QC | `sbatch slurm/spotcheck_many.sbatch SECTION...` | `results/extract/<section>/` |
| 6 | Train A and B | `scripts/submit_chain.sh configs/full_mae.yaml N mit_preemptable` (same with `configs/full_expr.yaml`) | `results/runs/full_{mae,expr}/encoder.pt` |
| 7 | Embed held-out sections | `sbatch slurm/embed.sbatch` | `results/embed/<section>/{full_mae,full_expr,random_init0}.npz` |
| 8 | Head predictions | `sbatch slurm/predict.sbatch` | `results/predict/<section>/full_expr.npz` |
| 9 | Handcrafted / CellProfiler features | `sbatch slurm/features.sbatch` / `sbatch slurm/features.sbatch cellprofiler` | `results/features/<section>/` |
| 10 | Labels (P1 "all", P2 "thin1") | `sbatch slurm/labels.sbatch SECTION all` and `... SECTION thin1` | `results/labels/<section>/` |
| 11 | Leakage check | `sbatch -J leak_<s> slurm/leakage.sbatch SECTION` | `results/leakage/<section>/` |
| 12 | P1 | `sbatch -J <s> slurm/p1_run.sbatch SECTION` | `results/p1/<section>/{metrics,pairs,excluded}.csv` |
| 13 | P2 | `sbatch slurm/p2_run.sbatch main SECTION`; per embedding `... null SECTION --spec SPEC`; `sbatch slurm/p2_combine.sbatch combine SECTION`; then `... collect` | `results/p2/<section>/`, `results/p2/verdict.csv` |
| 13b | P2 robustness, nucleus-only counts | as 13 with `--target nucleus` on every stage | `results/p2_nucleus/` |
| 14 | P3 | `sbatch -J <s> slurm/p3_run.sbatch SECTION` | `results/p3/<section>/` |
| 15 | Section-identity probe | `sbatch slurm/embed_val.sbatch`; per panel `sbatch slurm/section_id_panel.sbatch P<k>`; `.env/bin/python -m scripts.section_id --combine` | `results/shortcuts/section_id/` |
| 16 | Exclusion by cell type (required check) | `.env/bin/python -m scripts.exclusion_by_type` | `results/exclusion_by_type/` |
| 17 | Figure inputs | `sbatch slurm/fig1.sbatch` (array over `results/fig1/sections.txt`); `sbatch slurm/fig2_umap.sbatch` | `results/fig1/`, `results/fig2/umap/` |
| 18 | Figures and tables | `for f in fig1b_radius fig1_extra_filters fig2 fig3 fig4 table1 table2; do .env/bin/python notebooks/$f.py; done` (`fig2.py --source real`) | `results/figures/`, `results/tables/` |
| 19 | RESULTS.md | `.env/bin/python notebooks/results_md.py` | `RESULTS.md` |

Section names for the per-section steps: `Human_heart_nondis_xenium`, `Mouse_brain_coronal_xenium_57`,
`Human_tonsil_xenium_2`, `Human_breast_idc_xenium_rep2`. P2 null specs: `full_mae:pooled`, `full_expr:pooled`,
`random_init0:pooled`, `features:handcrafted`.

## Exploratory (not pre-registered; see LOG.md)
- Gene ranking beyond cell type: `.env/bin/python notebooks/p2_gene_ranking.py`; with fine clusters:
  `sbatch slurm/p2_fine_explore.sbatch SECTION`, then `.env/bin/python notebooks/p2_gene_ranking_fine.py`.

## Age side project (MERSCOPE mouse brain aging; outside PLAN.md)
Data: Globus collection "MERFISH brain aging dataset 1" (one DAPI plane + cell tables per region) and Zenodo 13883177
(processed AnnData with mouse, age and cell type).
1. Download: `SRC=... DST=... Z=3 bash scripts/globus_merfish_batch.sh EXPERIMENT_FOLDER...` (`DRY_RUN=1` to only write the list)
2. Segment → crops → embed, all regions, after a Globus task: `sbatch slurm/age_after_globus.sbatch TASK_ID EXPERIMENT_FOLDER...`
   (or per region: `slurm/age_segment.sbatch EXP_DIR REGION`, `slurm/age_crops.sbatch EXP_DIR REGION`, `slurm/age_embed.sbatch`)
Outputs: `data/age/<exp>/<region>/` (binned DAPI, nucleus labels), `data/age/h5/<slide>_<region>_m<mouse>.{h5,cells.parquet,funnel.json}`,
`results/age/embed/`. Separate environments: `.cellpose_env/` (Cellpose 3.1), `.globus_env/` (Globus CLI).
