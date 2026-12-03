"""Map URLs in the student's 10x download-commands file to Table S3 section names.

Uses only URLs present in the commands file (never constructs one). The mapping from
10x sample folder -> Table S3 section name is the explicit dict below; every entry is
justified in the `basis` column. Sizes come from HTTP HEAD (no data downloaded).

Usage: python -I scripts/map_urls.py data/meta/xenium_dataset_download_commands_tier1.txt data/meta/sections.csv data/meta/url_map.csv
       python -I scripts/map_urls.py data/meta/xenium_dataset_download_commands_tier2.txt data/meta/sections.csv data/meta/url_map_tier2.csv 2
Keys are the 10x sample folder, or "<version folder>/<sample folder>" when one sample appears in two version folders.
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
    # ---- tier 2 (descriptions from sections.csv / Table S3; checked against experiment.xenium region names) ----
    "Xenium_V1_hBoneMarrow_acute_lymphoid_leukemia_section": ("Human_bone_marrow_xenium_1", "ALL bone marrow"),
    "Xenium_V1_hBoneMarrow_nondiseased_section": ("Human_bone_marrow_xenium_2", "non-diseased bone marrow"),
    "Xenium_V1_hBone_nondiseased_section": ("Human_bone_marrow_xenium_3", "non-diseased femur bone"),
    "Xenium_V1_Human_Brain_GBM_FFPE": ("Human_brain_cancer_xenium", "only brain cancer sample on the IO+add-on page"),
    "Xenium_V1_FFPE_Human_Brain_Healthy_With_Addon": ("Human_brain_xenium_healthy", "healthy brain preview"),
    "Xenium_V1_FFPE_Human_Brain_Glioblastoma_With_Addon": ("Human_brain_xenium_glioblastoma", "glioblastoma preview"),
    "Xenium_V1_FFPE_Human_Brain_Alzheimers_With_Addon": ("Human_brain_xenium_alzheimer", "Alzheimer's preview"),
    "Xenium_V1_FFPE_Human_Breast_ILC": ("Human_breast_ILC_pre_xenium", "ILC, pre-designed panel"),
    "1.0.2/Xenium_V1_FFPE_Human_Breast_IDC_With_Addon": ("Human_breast_custom_xenium_IDC",
        "ASSUMED: 1.0.2 folder = ffpe-...-custom-add-on page (same folder as the 1.0.2 ILC add-on). Same slide 0002807 as the 1.3.0 bundle"),
    "1.3.0/Xenium_V1_FFPE_Human_Breast_IDC_With_Addon": ("Human_breast_add_on_xenium",
        "DUPLICATE of the 1.0.2 bundle (same slide 0002807, region, area); excluded, student chose 1.0.2"),
    "Xenium_V1_FFPE_Human_Breast_ILC_With_Addon": ("Human_breast_custom_xenium_ILC", "ILC with add-on"),
    "Xenium_V1_hColon_Cancer_Base_FFPE": ("Human_colon_cancer_xenium", "colon cancer, base panel"),
    "Xenium_V1_hColon_Cancer_Add_on_FFPE": ("Human_colon_cancer_xenium_add", "colon cancer, add-on"),
    "Xenium_V1_hColon_Non_diseased_Base_FFPE": ("Human_colon_xenium", "non-diseased colon, base"),
    "Xenium_V1_hColon_Non_diseased_Add_on_FFPE": ("Human_colon_xenium_add", "non-diseased colon, add-on"),
    "Xenium_V1_Human_Colorectal_Cancer_Addon_FFPE": ("Human_colorectal_cancer_xenium", "only colorectal sample"),
    "Xenium_V1_humanLung_Cancer_FFPE": ("Human_lung_cancer_seg_xenium", "lung cancer, multimodal segmentation (XOA 2.0)"),
    "Xenium_V1_Human_Lung_Cancer_Addon_FFPE": ("Human_lung_cancer_xenium_add", "lung cancer, IO + add-on"),
    "Xenium_Preview_Human_Lung_Cancer_With_Add_on_2_FFPE": ("Human_lung_xenium_cancer", "lung preview, adenocarcinoma"),
    "Xenium_Preview_Human_Non_diseased_Lung_With_Add_on_FFPE": ("Human_lung_xenium_non", "lung preview, healthy"),
    "Xenium_V1_Human_Ovarian_Cancer_Addon_FFPE": ("Human_ovarian_cancer_xenium", "only ovarian sample"),
    "Xenium_V1_human_Pancreas_FFPE": ("Human_pancreas_seg_xenium", "pancreas, multimodal segmentation (XOA 2.0)"),
    "Xenium_V1_Human_Ductal_Adenocarcinoma_FFPE": ("Human_pancreatic_ductal_adenocarcinoma_xenium", "PDAC"),
    "Xenium_V1_hSkin_Melanoma_Base_FFPE": ("Human_skin_xenium", "melanoma, base panel"),
    "Xeniumranger_V1_hSkin_Melanoma_Add_on_FFPE": ("Human_skin_xenium_add", "melanoma, add-on (Xenium Ranger output)"),
    "Xenium_V1_mFemur_formic_acid_24hrdecal_section": ("Mouse_bone_xenium_1", "formic acid decalcification"),
    "Xenium_V1_mFemur_EDTA_3daydecal_section": ("Mouse_bone_xenium_2", "EDTA decalcification"),
    "Xenium_V1_mFemur_EDTA_PFA_3daydecal_section": ("Mouse_bone_xenium_3", "EDTA/PFA decalcification"),
    "Xenium_V1_FF_Mouse_Brain_Coronal": ("Mouse_brain_xenium", "FF mouse brain demo (the _tiny subset is excluded)"),
    "Xenium_V1_FF_Mouse_Brain_MultiSection_1": ("Mouse_brain_xenium_rep1", "replicate 1"),
    "Xenium_V1_FF_Mouse_Brain_MultiSection_2": ("Mouse_brain_xenium_rep2", "replicate 2"),
    "Xenium_V1_FF_Mouse_Brain_MultiSection_3": ("Mouse_brain_xenium_rep3", "replicate 3"),
    "Xenium_V1_mouse_Colon_FF": ("Mouse_colon_xenium", "only mouse colon sample"),
    "Xenium_V1_mouse_pup": ("Mouse_pup_xenium", "only mouse pup sample"),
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


def main(cmd_path, sections_path, out_path, tier="1"):
    urls = re.findall(r"curl -O (\S+)", open(cmd_path).read())
    sections = {r["section_name"]: r for r in csv.DictReader(open(sections_path))}
    seen, rows = set(), []
    for url in urls:
        if url in seen:
            continue  # the pancreatic cancer block appears twice in the file
        seen.add(url)
        sample, fname = url.rstrip("/").split("/")[-2:]
        ver = url.rstrip("/").split("/")[-3]
        section, basis = SAMPLE_TO_SECTION.get(f"{ver}/{sample}", SAMPLE_TO_SECTION.get(sample, ("UNMAPPED", "no rule")))
        assert section == "UNMAPPED" or section in sections, section
        kind, action = kind_of(fname, sample)
        if basis.startswith("DUPLICATE"):
            action = "skip"
        size, code = head_size(url)
        rows.append(dict(section_name=section, sample_10x=sample, file=fname, kind=kind, action=action,
                         size_gb=f"{size/1e9:.2f}" if size else "", http=code, basis=basis, url=url))
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    want = {s for s, r in sections.items() if r["tier"] == tier}
    mapped = {r["section_name"] for r in rows}
    print("URLs in file:", len(urls), "unique:", len(seen))
    print(f"Tier-{tier} sections without URL:", sorted(want - mapped))
    print(f"Mapped sections not tier {tier}:", sorted(mapped - want))
    print("Unmapped samples:", sorted({r["sample_10x"] for r in rows if r["section_name"] == "UNMAPPED"}))


if __name__ == "__main__":
    main(*sys.argv[1:5])
