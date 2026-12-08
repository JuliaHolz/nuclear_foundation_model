# Age from nuclear morphology: pre-registered analysis plan

**Status: PRE-REGISTERED.** Drafted by [AI] 2026-12-08 before any age result was computed; approved by [Student]
2026-12-08. **Open item: H2's direction (A vs B) is set by the student on 2026-12-08, before any age metric is run;
no age metric may be computed until H2 below is filled in.** Any later change is logged in LOG.md as a post-registration
deviation, with the reason and whether results had been seen.

## Question
Do nuclear-morphology representations separate young from old mouse brain cells within a cell type, and does the
expression-supervised encoder (B) carry more, or less, age signal than the MAE encoder (A) and classic features?

## Data (fixed by the download)
Six MERSCOPE slides, two mice each, both mice imaged in the same run (Table S4; Zenodo 13883177 annotations):

| slide | younger (months) | older (months) | gap |
|---|---|---|---|
| A8 | 1 (3.8) | 46 (33.2) | 29.4 |
| A9 | 7 (5.4) | 42 (30.9) | 25.5 |
| A7 | 11 (9.8) | 38 (26.7) | 16.9 |
| A3 | YC3 (3.0) | OC3 (19.0) | 16.0 |
| A10 | 14 (12.9) | 33 (23.5) | 10.6 |
| A6 | 19 (15.5) | 30 (21.4) | 5.9 |

Unit of inference: the **mouse** (12) / the **slide pair** (6). Nuclei are not independent replicates.

## Representations
A (MAE, mean-pooled), B (expression, mean-pooled), random-init encoder, handcrafted features (26), CellProfiler (202);
all on the same nuclei (crops in the Xenium recipe; load-time area/dim filters as in the study).

## Primary analysis: leave-one-slide-out "which mouse is older"
For each representation and each of the 4 most abundant authors' cell types with ≥ 300 kept nuclei per mouse:
1. Train an L2 logistic regression (C chosen by inner leave-one-slide-out on the training slides) to predict older vs
   younger mouse of its slide pair, on nuclei from 5 slides (balanced by mouse within slide).
2. On the held-out slide, score every nucleus; the slide is "correct" if the older mouse's mean score is higher.
3. Repeat for all 6 slides. Statistic: number of correct slides (0–6) and the mean within-slide AUROC.

**Predictions (to fix before running):**
- H1 (signal exists): for at least one trained encoder, ≥ 6/6 slides correct in a pooled-over-types analysis
  (one-sided sign test p = 1/64 ≈ 0.016) and mean within-slide AUROC > 0.5 with a slide-bootstrap CI excluding 0.5.
- H2 (A vs B): **[TO BE SET BY THE STUDENT before any age metric]** [AI note: the study found B carries more cell-type
  and section signal and less texture/intensity signal than A; chromatin texture is a known ageing correlate, which
  would favour A; there is no basis to pre-commit to a direction from our results].
- Controls are results: random-init and handcrafted features are reported in the same table; a representation that
  only works through nuclear size or DAPI intensity should also show up in the handcrafted features.

## Secondary
- Age as continuous: Spearman correlation between mouse age and the mouse's mean held-out score (12 mice), per type.
- Within-type only: all models also fit with cell type one-hot as a nuisance, so between-type composition changes
  with age (e.g. more microglia/oligodendrocytes in old brains) cannot drive the result.
- Confounds to report: per-mouse segmentation coverage, mean DAPI scale, nucleus area distribution (old vs young),
  and the brain-region composition of kept nuclei (authors' `region`), since sections differ slightly in position.

## Known limitations
One focal plane, not Xenium's focus composite; ~half of annotated cells have an in-plane nucleus, with dim (neuronal)
nuclei under-represented; MERSCOPE vs Xenium domain shift (mouse brain was in training, MERSCOPE was not); 6 pairs
give at best p ≈ 0.016 for a perfect sign test.
