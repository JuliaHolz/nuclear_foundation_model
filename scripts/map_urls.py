"""Map URLs in the student's 10x download-commands file to Table S3 section names.

Uses only URLs present in the commands file (never constructs one). The mapping from
10x sample folder -> Table S3 section name is the explicit dict below; every entry is
justified in the `basis` column. Sizes come from HTTP HEAD (no data downloaded).

Usage: python -I scripts/map_urls.py data/meta/xenium_dataset_download_commands_tier1.txt data/meta/sections.csv data/meta/url_map.csv
"""
import csv
import re
import subprocess
import sys

# 10x sample folder -> (Table S3 section, basis for the match)
SAMPLE_TO_SECTION = {
    "Xenium_V1_FFPE_wildtype_2_5_months": ("Mouse_brain_coronal_xenium_25", "WT 2.5 mo matches section suffix 25"),
    "Xenium_V1_FFPE_wildtype_5_7_months": ("Mouse_brain_coronal_xenium_57", "WT 5.7 mo matches suffix 57"),
    "Xenium_V1_FFPE_wildtype_13_4_months": ("Mouse_brain_coronal_xenium_134", "WT 13.4 mo matches suffix 134"),
    "Xenium_V1_FFPE_TgCRND8_2_5_months": ("Mouse_brain_coronal_xenium_TgCRND8_25", "TgCRND8 2.5 mo"),
    "Xenium_V1_FFPE_TgCRND8_5_7_months": ("Mouse_brain_coronal_xenium_TgCRND8_57", "TgCRND8 5.7 mo"),
    "Xenium_V1_FFPE_TgCRND8_17_9_months": ("Mouse_brain_coronal_xenium_TgCRND8_179", "TgCRND8 17.9 mo"),
    "Xenium_V1_hHeart_nondiseased_section_FFPE": ("Human_heart_nondis_xenium", "only heart sample"),
    "Xenium_V1_hKidney_nondiseased_section": ("Human_kidney_xenium", "non-diseased kidney"),
    "Xenium_V1_hKidney_cancer_section": ("Human_kidney_xenium_cancer", "kidney cancer"),
    "Xenium_V1_hLiver_nondiseased_section_FFPE": ("Human_liver_non_xenium", "non-diseased liver"),
    "Xenium_V1_hLiver_cancer_section_FFPE": ("Human_liver_cancer_xenium", "liver cancer"),
    "Xenium_V1_hLung_cancer_section": ("Human_lung_cancer_xenium", "only lung sample in tier-1 file"),
    "Xenium_V1_hLymphNode_nondiseased_section": ("Human_lymph_node_xenium", "only lymph node sample"),
    "Xenium_V1_hPancreas_nondiseased_section": ("Human_pancreas_xenium", "non-diseased pancreas"),
    "Xenium_V1_hPancreas_Cancer_Add_on_FFPE": ("Human_pancreatic_cancer_xenium", "only pancreatic cancer sample; CHECK: 'Add_on' in name"),
    "Xenium_V1_hSkin_nondiseased_section_1_FFPE": ("Human_skin_multi_xenium_1", "ASSUMED: section_1 -> _1 by number"),
    "Xenium_V1_hSkin_nondiseased_section_2_FFPE": ("Human_skin_multi_xenium_2", "ASSUMED: section_2 -> _2 by number"),
    "Xenium_V1_hTonsil_reactive_follicular_hyperplasia_section_FFPE": ("Human_tonsil_xenium_1", "sections.csv note: tonsil_1 = reactive follicular hyperplasia"),
    "Xenium_V1_hTonsil_follicular_lymphoid_hyperplasia_section_FFPE": ("Human_tonsil_xenium_2", "sections.csv note: tonsil_2 = follicular lymphoid hyperplasia"),
    "Xenium_V1_FFPE_Human_Breast_IDC_Big_1": ("Human_breast_idc_xenium_rep1", "ASSUMED: Big_1 -> rep1 by number"),
    "Xenium_V1_FFPE_Human_Breast_IDC_Big_2": ("Human_breast_idc_xenium_rep2", "ASSUMED: Big_2 -> rep2 by number"),
}


def head_size(url):
    out = subprocess.run(["curl", "-sIL", "--max-time", "30", url], capture_output=True, text=True).stdout
    sizes = re.findall(r"(?im)^content-length:\s*(\d+)", out)
    codes = re.findall(r"(?m)^HTTP/\S+\s+(\d+)", out)
    return (int(sizes[-1]) if sizes else None), (codes[-1] if codes else None)


def kind_of(fname, sample):
    rest = fname[len(sample) + 1:] if fname.startswith(sample + "_") else fname
    if rest == "outs.zip":
        return "outs_zip", "candidate"
    if rest == "xe_outs.zip":
        return "xe_outs_zip", "candidate"
    return rest, "skip"  # H&E, IF, alignment csv, annotations, cell/gene groups


def main(cmd_path, sections_path, out_path):
    urls = re.findall(r"curl -O (\S+)", open(cmd_path).read())
    sections = {r["section_name"]: r for r in csv.DictReader(open(sections_path))}
    seen, rows = set(), []
    for url in urls:
        if url in seen:
            continue  # the pancreatic cancer block appears twice in the file
        seen.add(url)
        sample, fname = url.rstrip("/").split("/")[-2:]
        section, basis = SAMPLE_TO_SECTION.get(sample, ("UNMAPPED", "no rule"))
        assert section == "UNMAPPED" or section in sections, section
        kind, action = kind_of(fname, sample)
        size, code = head_size(url)
        rows.append(dict(section_name=section, sample_10x=sample, file=fname, kind=kind, action=action,
                         size_gb=f"{size/1e9:.2f}" if size else "", http=code, basis=basis, url=url))
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tier1 = {s for s, r in sections.items() if r["tier"] == "1"}
    mapped = {r["section_name"] for r in rows}
    print("URLs in file:", len(urls), "unique:", len(seen))
    print("Tier-1 sections without URL:", sorted(tier1 - mapped))
    print("Mapped sections not tier 1:", sorted(mapped - tier1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
