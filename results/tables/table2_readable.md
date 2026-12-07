# Table 2: predictions, decision rules and verdicts

A = MAE, B = expression (pooled embeddings). 95% CIs: paired block bootstrap, 1,000 draws, uncorrected (they under-cover at about 88-89%).

## P1 (separation): B separates cell types better than A

**Rule.** B - A > 0 (CI excludes 0) for kNN accuracy and kNN balanced accuracy, coarse and fine labels; pooled over 4 held-out sections

**Verdict: Supported.** Each section individually also meets the rule (16/16 comparisons). Sensitivity (reading 2, probe balanced accuracy): Heart coarse +0.007 [-0.002, +0.016] fails.

| Role | Component | Section | Value [95% CI] | Criterion | Met |
|---|---|---|---|---|---|
| rule (reading 1) | kNN accuracy, coarse | Heart | +0.034 [+0.027, +0.040] | CI > 0 | yes |
| rule (reading 1) | kNN accuracy, coarse | Mouse brain | +0.107 [+0.097, +0.119] | CI > 0 | yes |
| rule (reading 1) | kNN accuracy, coarse | Tonsil | +0.029 [+0.026, +0.032] | CI > 0 | yes |
| rule (reading 1) | kNN accuracy, coarse | Breast | +0.054 [+0.053, +0.056] | CI > 0 | yes |
| rule (reading 1) | kNN accuracy, coarse | Pooled (mean of 4) | +0.056 [+0.053, +0.060] | CI > 0 | yes |
| rule (reading 1) | kNN balanced accuracy, coarse | Heart | +0.035 [+0.027, +0.041] | CI > 0 | yes |
| rule (reading 1) | kNN balanced accuracy, coarse | Mouse brain | +0.157 [+0.147, +0.166] | CI > 0 | yes |
| rule (reading 1) | kNN balanced accuracy, coarse | Tonsil | +0.033 [+0.030, +0.037] | CI > 0 | yes |
| rule (reading 1) | kNN balanced accuracy, coarse | Breast | +0.050 [+0.048, +0.051] | CI > 0 | yes |
| rule (reading 1) | kNN balanced accuracy, coarse | Pooled (mean of 4) | +0.069 [+0.066, +0.072] | CI > 0 | yes |
| rule (reading 1) | kNN accuracy, fine | Heart | +0.028 [+0.020, +0.036] | CI > 0 | yes |
| rule (reading 1) | kNN accuracy, fine | Mouse brain | +0.113 [+0.105, +0.122] | CI > 0 | yes |
| rule (reading 1) | kNN accuracy, fine | Tonsil | +0.026 [+0.023, +0.028] | CI > 0 | yes |
| rule (reading 1) | kNN accuracy, fine | Breast | +0.038 [+0.037, +0.040] | CI > 0 | yes |
| rule (reading 1) | kNN accuracy, fine | Pooled (mean of 4) | +0.051 [+0.048, +0.054] | CI > 0 | yes |
| rule (reading 1) | kNN balanced accuracy, fine | Heart | +0.024 [+0.017, +0.031] | CI > 0 | yes |
| rule (reading 1) | kNN balanced accuracy, fine | Mouse brain | +0.105 [+0.097, +0.114] | CI > 0 | yes |
| rule (reading 1) | kNN balanced accuracy, fine | Tonsil | +0.023 [+0.021, +0.025] | CI > 0 | yes |
| rule (reading 1) | kNN balanced accuracy, fine | Breast | +0.033 [+0.031, +0.034] | CI > 0 | yes |
| rule (reading 1) | kNN balanced accuracy, fine | Pooled (mean of 4) | +0.046 [+0.043, +0.049] | CI > 0 | yes |
| sensitivity (reading 2) | probe balanced accuracy, coarse | Heart | +0.007 [-0.002, +0.016] | CI > 0 | no |
| sensitivity (reading 2) | probe balanced accuracy, coarse | Mouse brain | +0.084 [+0.076, +0.092] | CI > 0 | yes |
| sensitivity (reading 2) | probe balanced accuracy, coarse | Tonsil | +0.023 [+0.021, +0.025] | CI > 0 | yes |
| sensitivity (reading 2) | probe balanced accuracy, coarse | Breast | +0.032 [+0.031, +0.033] | CI > 0 | yes |
| sensitivity (reading 2) | probe balanced accuracy, coarse | Pooled (mean of 4) | +0.037 [+0.034, +0.039] | CI > 0 | yes |
| sensitivity (reading 2) | probe balanced accuracy, fine | Heart | +0.008 [+0.001, +0.014] | CI > 0 | yes |
| sensitivity (reading 2) | probe balanced accuracy, fine | Mouse brain | +0.056 [+0.048, +0.063] | CI > 0 | yes |
| sensitivity (reading 2) | probe balanced accuracy, fine | Tonsil | +0.018 [+0.016, +0.019] | CI > 0 | yes |
| sensitivity (reading 2) | probe balanced accuracy, fine | Breast | +0.020 [+0.019, +0.022] | CI > 0 | yes |
| sensitivity (reading 2) | probe balanced accuracy, fine | Pooled (mean of 4) | +0.025 [+0.023, +0.028] | CI > 0 | yes |

## P2 (within type): both models capture only a small fraction of within-type expression variation against a noise ceiling, and B's advantage over A shrinks within type

**Rule.** Half 1: median within-type r / noise ceiling < 0.5 for A and B (top-50 genes, M1). Half 2: (B - A) overall minus (B - A) within type > 0 (CI excludes 0). Per section; supported only if it holds in all 4

**Verdict: Not supported (holds in 2/4: Mouse brain, Breast).** Half 1 holds in all 4 sections under every reading; half 2 fails in Heart, Tonsil. Same verdicts with no ceiling threshold or a 0.2 threshold.

| Role | Component | Section | Value [95% CI] | Criterion | Met |
|---|---|---|---|---|---|
| rule | half 1: median within-type r / ceiling, A (MAE) | Heart | +0.241 [+0.224, +0.262] | < 0.5 | yes |
| rule | half 1: median within-type r / ceiling, B (expression) | Heart | +0.235 [+0.227, +0.261] | < 0.5 | yes |
| rule | half 2: (B - A) overall minus (B - A) within type | Heart | +0.000 [-0.007, +0.012] | CI > 0 | no |
| rule | half 1: median within-type r / ceiling, A (MAE) | Mouse brain | +0.214 [+0.203, +0.225] | < 0.5 | yes |
| rule | half 1: median within-type r / ceiling, B (expression) | Mouse brain | +0.229 [+0.218, +0.240] | < 0.5 | yes |
| rule | half 2: (B - A) overall minus (B - A) within type | Mouse brain | +0.036 [+0.022, +0.046] | CI > 0 | yes |
| rule | half 1: median within-type r / ceiling, A (MAE) | Tonsil | +0.278 [+0.269, +0.285] | < 0.5 | yes |
| rule | half 1: median within-type r / ceiling, B (expression) | Tonsil | +0.293 [+0.286, +0.300] | < 0.5 | yes |
| rule | half 2: (B - A) overall minus (B - A) within type | Tonsil | +0.001 [-0.002, +0.008] | CI > 0 | no |
| rule | half 1: median within-type r / ceiling, A (MAE) | Breast | +0.246 [+0.238, +0.260] | < 0.5 | yes |
| rule | half 1: median within-type r / ceiling, B (expression) | Breast | +0.257 [+0.250, +0.271] | < 0.5 | yes |
| rule | half 2: (B - A) overall minus (B - A) within type | Breast | +0.013 [+0.009, +0.019] | CI > 0 | yes |

## P3 (what is discarded): A retains more cell-type-independent morphology than B

**Rule.** R^2(A) - R^2(B) > 0 (CI excludes 0) for integrated intensity and GLCM contrast; per section

**Verdict: Supported (4/4 sections).** Same ordering within cell type (supplementary).

| Role | Component | Section | Value [95% CI] | Criterion | Met |
|---|---|---|---|---|---|
| rule | R^2 A - B, integrated intensity | Heart | +0.064 [+0.061, +0.069] | CI > 0 | yes |
| rule | R^2 A - B, GLCM contrast (d = 1) | Heart | +0.024 [+0.022, +0.026] | CI > 0 | yes |
| rule | R^2 A - B, integrated intensity | Mouse brain | +0.074 [+0.068, +0.080] | CI > 0 | yes |
| rule | R^2 A - B, GLCM contrast (d = 1) | Mouse brain | +0.047 [+0.044, +0.050] | CI > 0 | yes |
| rule | R^2 A - B, integrated intensity | Tonsil | +0.095 [+0.091, +0.100] | CI > 0 | yes |
| rule | R^2 A - B, GLCM contrast (d = 1) | Tonsil | +0.045 [+0.042, +0.048] | CI > 0 | yes |
| rule | R^2 A - B, integrated intensity | Breast | +0.073 [+0.072, +0.074] | CI > 0 | yes |
| rule | R^2 A - B, GLCM contrast (d = 1) | Breast | +0.052 [+0.051, +0.054] | CI > 0 | yes |
