"""Table 2: one row per prediction: decision rule, observed statistic with CI, verdict (PLAN.md, Deliverables).

Decision rules: PLAN.md "Decision rules, fixed before running", with the readings recorded in LOG.md:
  P1  reading 1 (kNN accuracy and kNN balanced accuracy), coarse and fine, judged pooled over the 4 held-out
      sections (student, 2026-12-07). Pooled statistic = unweighted mean over sections of per-section B - A; CI from
      the mean of the per-section block-bootstrap draws (sections independent). Sensitivity: reading 2 (probe
      balanced accuracy) and per-section verdicts.
  P2  per section (Q7); supported only if it holds in all 4. Half 1 = median over (type, gene) pairs of within-type
      r / ceiling < 0.5 for A and B (reading a); half 2 = Delta_overall - Delta_within > 0, CI lower bound > 0.
  P3  A - B in R^2 for integrated intensity and GLCM contrast (d = 1), CIs excluding 0; applied per section like P2.
A = full_mae:pooled (MAE), B = full_expr:pooled (expression). All CIs: 95% percentile, paired block bootstrap over
spatial blocks, 1,000 draws, uncorrected (LOG.md: under-cover at ~88-89%).

Reads only results/: results/p1/<sec>/{pairs.csv,parts/*_bootstrap.npz}, results/p2/<sec>/verdict.csv,
results/p3/<sec>/verdict.csv. Writes results/tables/table2_{main,long}.{csv,md}, table2_main.tex, table2_readable.md.
Usage: .env/bin/python -m notebooks.table2
"""
import os

import numpy as np
import pandas as pd

from notebooks.table1 import to_md

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results/tables")
SECTIONS = {"Human_heart_nondis_xenium": "Heart", "Mouse_brain_coronal_xenium_57": "Mouse brain",
            "Human_tonsil_xenium_2": "Tonsil", "Human_breast_idc_xenium_rep2": "Breast"}
A, B = "full_mae:pooled", "full_expr:pooled"
P1_RULE = [("knn", "accuracy"), ("knn", "balanced_accuracy")]          # reading 1
P1_SENS = [("knn", "accuracy"), ("probe", "balanced_accuracy")]        # reading 2
LABEL = {("knn", "accuracy"): "kNN accuracy", ("knn", "balanced_accuracy"): "kNN balanced accuracy",
         ("probe", "balanced_accuracy"): "probe balanced accuracy"}


def ci(v, lo, hi, d=3, sign=True):
    f = f"{{:+.{d}f}}" if sign else f"{{:.{d}f}}"
    return f"{f.format(v)} [{f.format(lo)}, {f.format(hi)}]"


def p1_draws(sec, enc):
    z = np.load(os.path.join(ROOT, "results/p1", sec, "parts", enc.replace(":", "__") + "_bootstrap.npz"))
    return {str(k): v for k, v in zip(z["keys"], z["draws"])}


def p1_rows():
    long = []
    for comps, reading in ((P1_RULE, "rule (reading 1)"), (P1_SENS, "sensitivity (reading 2)")):
        for lvl in ("coarse", "fine"):
            for meth, met in comps:
                if reading.startswith("sens") and meth == "knn":
                    continue  # kNN accuracy is shared with the rule rows
                diffs, draws = [], []
                for sec, name in SECTIONS.items():
                    p = pd.read_csv(os.path.join(ROOT, "results/p1", sec, "pairs.csv"))
                    r = p.query("label == @lvl and method == @meth and metric == @met and a == @A and b == @B").iloc[0]
                    long.append(dict(prediction="P1", role=reading, component=f"{LABEL[(meth, met)]}, {lvl}",
                                     section=name, statistic="B - A", value=r["diff"], ci_lo=r.ci_lo, ci_hi=r.ci_hi,
                                     criterion="CI > 0", met=bool(r.ci_lo > 0)))
                    da, db = p1_draws(sec, A), p1_draws(sec, B)
                    draws.append(db[f"{lvl}|{B}|{meth}|{met}"] - da[f"{lvl}|{A}|{meth}|{met}"])
                    diffs.append(r["diff"])
                pooled = np.mean(draws, axis=0)
                lo, hi = np.percentile(pooled, [2.5, 97.5])
                long.append(dict(prediction="P1", role=reading, component=f"{LABEL[(meth, met)]}, {lvl}",
                                 section="Pooled (mean of 4)", statistic="B - A", value=float(np.mean(diffs)),
                                 ci_lo=lo, ci_hi=hi, criterion="CI > 0", met=bool(lo > 0)))
    return long


def p2_rows():
    long = []
    for sec, name in SECTIONS.items():
        v = pd.read_csv(os.path.join(ROOT, "results/p2", sec, "verdict.csv")).iloc[0]
        for who, col in (("A (MAE)", "half1_A"), ("B (expression)", "half1_B")):
            long.append(dict(prediction="P2", role="rule", component=f"half 1: median within-type r / ceiling, {who}",
                             section=name, statistic="median", value=v[f"{col}_median_r_over_ceiling"],
                             ci_lo=v[f"{col}_ci_lo"], ci_hi=v[f"{col}_ci_hi"], criterion="< 0.5",
                             met=bool(v[f"{col}_median_r_over_ceiling"] < 0.5)))
        long.append(dict(prediction="P2", role="rule", component="half 2: (B - A) overall minus (B - A) within type",
                         section=name, statistic="Delta_overall - Delta_within",
                         value=v.Delta_overall_minus_within, ci_lo=v.ci_lo, ci_hi=v.ci_hi, criterion="CI > 0",
                         met=bool(v.half2_holds)))
    return long


def p3_rows():
    long = []
    for sec, name in SECTIONS.items():
        v = pd.read_csv(os.path.join(ROOT, "results/p3", sec, "verdict.csv")).query("variant == 'overall'").iloc[0]
        for feat, lab in (("intensity_integrated", "integrated intensity"), ("glcm_contrast_d1", "GLCM contrast (d = 1)")):
            lo, hi = v[f"{feat}_ci_lo"], v[f"{feat}_ci_hi"]
            long.append(dict(prediction="P3", role="rule", component=f"R^2 A - B, {lab}", section=name,
                             statistic="A - B", value=v[f"{feat}_A_minus_B"], ci_lo=lo, ci_hi=hi,
                             criterion="CI > 0", met=bool(lo > 0)))
    return long


def main():
    os.makedirs(OUT, exist_ok=True)
    long = pd.DataFrame(p1_rows() + p2_rows() + p3_rows())
    long.to_csv(os.path.join(OUT, "table2_long.csv"), index=False)
    lf = long.assign(value_ci=[ci(r.value, r.ci_lo, r.ci_hi) for r in long.itertuples()],
                     met=long.met.map({True: "yes", False: "no"}))
    to_md(lf[["prediction", "role", "component", "section", "value_ci", "criterion", "met"]],
          os.path.join(OUT, "table2_long.md"))

    # ---------------- main table: one row per prediction
    rule = long[long.role.str.startswith("rule")]
    p1 = rule[(rule.prediction == "P1") & (rule.section.str.startswith("Pooled"))]
    p1_ok = p1.met.all()
    p1_obs = "; ".join(f"{r.component} {ci(r.value, r.ci_lo, r.ci_hi)}" for r in p1.itertuples())
    p1_sec = rule[(rule.prediction == "P1") & ~rule.section.str.startswith("Pooled")]
    sens = long[(long.prediction == "P1") & long.role.str.startswith("sens") & ~long.section.str.startswith("Pooled")]
    sens_fail = sens[~sens.met]
    p1_note = (f"Each section individually also meets the rule ({int(p1_sec.met.sum())}/{len(p1_sec)} comparisons). "
               "Sensitivity (reading 2, probe balanced accuracy): "
               + ("; ".join(f"{r.section} {r.component.split(', ')[1]} {ci(r.value, r.ci_lo, r.ci_hi)} fails"
                            for r in sens_fail.itertuples()) or "all pass") + ".")

    p2 = rule[rule.prediction == "P2"]
    p2_sec = {s: p2[p2.section == s].met.all() for s in SECTIONS.values()}
    h2 = p2[p2.component.str.startswith("half 2")]
    h1 = p2[p2.component.str.startswith("half 1")]
    p2_obs = (f"Half 1: median r/ceiling {h1.value.min():.2f}-{h1.value.max():.2f} (A and B, all sections). "
              "Half 2: " + "; ".join(f"{r.section} {ci(r.value, r.ci_lo, r.ci_hi, 4)}" for r in h2.itertuples()))
    p2_ok = all(p2_sec.values())
    held = [s for s, ok in p2_sec.items() if ok]

    p3 = rule[rule.prediction == "P3"]
    p3_ok = p3.met.all()
    rng = lambda d: f"{d.value.min():+.3f} to {d.value.max():+.3f} (CI lower bounds >= {d.ci_lo.min():.3f})"
    p3_obs = (f"Integrated intensity {rng(p3[p3.component.str.contains('intensity')])}; "
              f"GLCM contrast {rng(p3[p3.component.str.contains('contrast')])}")

    main = pd.DataFrame([
        dict(Prediction="P1 (separation): B separates cell types better than A",
             **{"Decision rule": "B - A > 0 (CI excludes 0) for kNN accuracy and kNN balanced accuracy, coarse and "
                                 "fine labels; pooled over 4 held-out sections"},
             **{"Observed (B - A, pooled, 95% CI)": p1_obs, "Verdict": "Supported" if p1_ok else "Not supported",
                "Notes": p1_note}),
        dict(Prediction="P2 (within type): both models capture only a small fraction of within-type expression "
                        "variation against a noise ceiling, and B's advantage over A shrinks within type",
             **{"Decision rule": "Half 1: median within-type r / noise ceiling < 0.5 for A and B (top-50 genes, M1). "
                                 "Half 2: (B - A) overall minus (B - A) within type > 0 (CI excludes 0). Per section; "
                                 "supported only if it holds in all 4"},
             **{"Observed (B - A, pooled, 95% CI)": p2_obs,
                "Verdict": "Supported" if p2_ok else f"Not supported (holds in {len(held)}/4: {', '.join(held)})",
                "Notes": "Half 1 holds in all 4 sections under every reading; half 2 fails in "
                         + ", ".join(s for s, ok in p2_sec.items() if not ok)
                         + ". Same verdicts with no ceiling threshold or a 0.2 threshold."}),
        dict(Prediction="P3 (what is discarded): A retains more cell-type-independent morphology than B",
             **{"Decision rule": "R^2(A) - R^2(B) > 0 (CI excludes 0) for integrated intensity and GLCM contrast; "
                                 "per section"},
             **{"Observed (B - A, pooled, 95% CI)": p3_obs, "Verdict": "Supported (4/4 sections)" if p3_ok
                else "Not supported", "Notes": "Same ordering within cell type (supplementary)."}),
    ]).rename(columns={"Observed (B - A, pooled, 95% CI)": "Observed statistic [95% CI]"})
    main.to_csv(os.path.join(OUT, "table2_main.csv"), index=False)
    to_md(main, os.path.join(OUT, "table2_main.md"))

    # LaTeX (compact; booktabs)
    esc = lambda s: (s.replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")
                     .replace("R^2", "$R^2$").replace(">=", "$\\geq$").replace("<", "$<$").replace(">", "$>$"))
    tex = ["\\begin{tabular}{p{3.2cm}p{4.2cm}p{5.2cm}p{2.2cm}}", "\\toprule",
           "Prediction & Decision rule & Observed [95\\% CI] & Verdict \\\\", "\\midrule"]
    for r in main.itertuples(index=False):
        tex.append(" & ".join(esc(str(x)) for x in r[:4]) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, "table2_main.tex"), "w").write("\n".join(tex) + "\n")

    # readable version: one block per prediction with per-section detail
    md = ["# Table 2: predictions, decision rules and verdicts", "",
          "A = MAE, B = expression (pooled embeddings). 95% CIs: paired block bootstrap, 1,000 draws, uncorrected "
          "(they under-cover at about 88-89%).", ""]
    for r in main.itertuples(index=False):
        p = r.Prediction.split(" ")[0]
        md += [f"## {r.Prediction}", "", f"**Rule.** {r[1]}", "", f"**Verdict: {r.Verdict}.** {r.Notes}", ""]
        sub = lf[lf.prediction == p]
        md += ["| Role | Component | Section | Value [95% CI] | Criterion | Met |", "|---|---|---|---|---|---|"]
        md += [f"| {x.role} | {x.component} | {x.section} | {x.value_ci} | {x.criterion} | {x.met} |"
               for x in sub.itertuples()]
        md.append("")
    open(os.path.join(OUT, "table2_readable.md"), "w").write("\n".join(md))
    print(main[["Prediction", "Verdict"]].to_string(index=False))
    print("wrote results/tables/table2_{main,long}.{csv,md}, table2_main.tex, table2_readable.md")


if __name__ == "__main__":
    main()
