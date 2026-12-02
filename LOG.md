# LOG — MAE vs Expression Supervision

Decisions, surprises, and who wrote what (feeds the AI-use statement).
`[AI]` = written/run by Claude Code; `[Student]` = written/decided by the student.

## CURRENT STATUS / HANDOFF

**2026-12-02.** Repo set up. URL→section mapping done (`data/meta/url_map.csv`, `download_urls` column in `sections.csv`).
**⛔ Stopped at checkpoint "URL mapping before download".** Nothing downloaded yet: only HTTP HEAD requests were sent, to get file sizes.
Next: student approves the mapping and answers the open questions below, then download (Tier 1 boundary files first, to compute R).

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

## Open decisions (from brief)
- [ ] Exact deadline (schedule assumes ~Dec 11).
- [x] Scheduler: Slurm (see Setup). Storage quota for crops: estimate after the first extraction.
- [ ] Optional held-out heart section.
- [ ] NuSPIRe as a reference embedding.
- [ ] Final cells per section (from pilot).
