"""Draft cluster names for the student's annotation review (⛔). AI-proposed, from each half's own markers only.

For every section/half: one row per fine Leiden cluster with n_cells, the proposed coarse lineage, a proposed fine name,
a confidence (high/med/low) and a note. `supporting_markers` is copied verbatim from that half's markers_fine.csv
(Wilcoxon top genes with logFC > 0.5), so every cited gene is in that half of the panel by construction.
The coarse label of a cell = the coarse lineage of its fine cluster (fine nested in coarse).

Usage: .env/bin/python -I scripts/write_proposed_names.py [HALF ...]   (e.g. "all thin1"; default: every entry)
"""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# cluster: (coarse, fine, confidence, note)
N = {
 ("Human_heart_nondis_xenium", "A"): {
  0: ("Endothelial", "Endothelial (VWF/CLEC14A)", "high", ""),
  1: ("Cardiomyocyte", "Cardiomyocyte PLIN4/PROX1-high", "med", "classic CM markers (TNNT2, MYH7, RYR2) are not in the panel; CM call rests on FHL2/SMYD2/LPL/PLIN4 and abundance"),
  2: ("Cardiomyocyte", "Cardiomyocyte PROX1/LPL", "med", ""),
  3: ("Cardiomyocyte", "Cardiomyocyte LPL/SMYD2", "med", ""),
  4: ("Endothelial", "Endothelial-like (MMRN2 only)", "low", "single marker"),
  5: ("Cardiomyocyte", "Cardiomyocyte AMY2A+", "low", "AMY2A is unexpected in heart; possibly probe artefact"),
  6: ("Fibroblast", "Fibroblast (FBN1/C7/PDGFRA)", "high", ""),
  7: ("Cardiomyocyte", "Cardiomyocyte SMYD2", "low", ""),
  8: ("Unresolved", "Unresolved (weak FHL2 only)", "low", "no specific marker"),
  9: ("Cardiomyocyte", "Cardiomyocyte LPL", "low", ""),
  10: ("Endothelial", "Endothelial (VWF)", "med", ""),
  11: ("Cardiomyocyte", "Cardiomyocyte PROX1", "low", ""),
  12: ("Cardiomyocyte", "Cardiomyocyte PLIN4/LPL/SMYD2", "med", ""),
  13: ("Mural", "Smooth muscle/pericyte (MYLK/CNN1), endothelial genes also high", "med", "ACTA2/MYH11 are in half B"),
  14: ("Myeloid", "Macrophage (LYVE1/MRC1/CD14/VSIG4)", "high", ""),
  15: ("Fibroblast", "Fibroblast (C7/DPT/PDGFRA)", "high", ""),
 },
 ("Human_heart_nondis_xenium", "B"): {
  0: ("Cardiomyocyte", "Cardiomyocyte ACTG2/CAVIN1/S100A1", "low", "S100A1 is CM-enriched; ACTG2 is a smooth-muscle gene; CM markers absent from panel"),
  1: ("Cardiomyocyte", "Cardiomyocyte DST/CAVIN1", "low", ""),
  2: ("Cardiomyocyte", "Cardiomyocyte SEMA3C/GPC1", "low", ""),
  3: ("Cardiomyocyte", "Cardiomyocyte DST", "low", ""),
  4: ("Fibroblast", "Fibroblast (FBLN1/PTN/VCAN/IGF1)", "high", ""),
  5: ("Cardiomyocyte", "Cardiomyocyte ACTG2", "low", ""),
  6: ("Cardiomyocyte", "Cardiomyocyte CAVIN1", "low", ""),
  7: ("Cardiomyocyte", "Cardiomyocyte ACTG2/DST", "low", ""),
  8: ("Unresolved", "Unresolved (DST/S100A1 + weak TREM2/CSF3)", "low", "may contain the macrophages that half A separates"),
  9: ("Endothelial", "Endothelial (PECAM1/TCIM/CD34/CAV1)", "high", ""),
  10: ("Cardiomyocyte", "Cardiomyocyte CAVIN1", "low", ""),
  11: ("Mural", "Smooth muscle (ACTA2/MYH11), endothelial genes also high", "med", ""),
  12: ("Mesothelial", "Epicardial/mesothelial (PRG4/PDPN/CFB)", "med", "not separated on half A"),
  13: ("Cardiomyocyte", "Cardiomyocyte (S100A1 only)", "low", ""),
  14: ("Cardiomyocyte", "Cardiomyocyte MTRNR2L11", "low", ""),
  15: ("Fibroblast", "Fibroblast (FBLN1/IGF1)", "high", ""),
  16: ("Unresolved", "Unresolved small mixed (CD1E/DPEP1/IL1RL1)", "low", "101 cells"),
 },
 ("Mouse_brain_coronal_xenium_57", "A"): {
  0: ("VLMC", "Vascular leptomeningeal/fibroblast (Dcn/Slc13a4/Pdgfra)", "med", ""),
  1: ("Ependymal", "Ependymal (Spag16/Tppp3)", "med", ""),
  2: ("Oligodendrocyte", "Oligodendrocyte (Mobp/Gjc3)", "high", ""),
  3: ("Neuron-excitatory", "Excitatory neuron (Necab2/Cbln1/Rims3)", "med", "region unclear (possibly thalamic)"),
  4: ("Neuron-inhibitory", "Inhibitory neuron (Gad2/Calb2)", "high", ""),
  5: ("Oligodendrocyte", "Oligodendrocyte (Mobp/Gjc3)", "high", ""),
  6: ("Neuron-excitatory", "Cortical excitatory upper layer (Lamp5/Cux2/Satb2)", "high", ""),
  7: ("Microglia", "Microglia (Hexb/Csf1r/C1qa/Siglech)", "high", ""),
  8: ("Neuron-excitatory", "Cortical excitatory deep layer (Fezf2/Satb2/Nxph3)", "high", ""),
  9: ("Neuron-excitatory", "Excitatory neuron (Rprm/Gucy1a1/Wfs1)", "med", ""),
  10: ("Astrocyte", "Astrocyte (Gja1/Ntsr2/Acsbg1/Mertk)", "high", ""),
  11: ("Endothelial", "Endothelial (Cldn5/Pecam1/Kdr)", "high", ""),
  12: ("Neuron-inhibitory", "Inhibitory neuron (Gad2/Col19a1)", "med", ""),
  13: ("Neuron-excitatory", "Hippocampal CA1-like (Wfs1/Sema3e)", "med", ""),
  14: ("OPC", "Oligodendrocyte precursor (Pdgfra/Gpr17/Cspg4)", "high", ""),
  15: ("Neuron-excitatory", "Excitatory neuron (Cpne4/Prdm8)", "low", ""),
  16: ("Neuron-excitatory", "Excitatory neuron (Prdm8/Cdh9)", "low", ""),
 },
 ("Mouse_brain_coronal_xenium_57", "B"): {
  0: ("VLMC", "Vascular leptomeningeal/fibroblast (Igf2/Aldh1a2/Fmod)", "med", ""),
  1: ("Endothelial", "Endothelial (Ly6a/Sox17/Fn1)", "med", "Pecam1/Cldn5 are in half A"),
  2: ("Astrocyte", "Astrocyte (Slc39a12/Hapln1/Id2)", "med", ""),
  3: ("Neuron-excitatory", "Cortical excitatory (Slc17a7/Mef2c/Arc)", "high", ""),
  4: ("Neuron-excitatory", "Excitatory (Slc17a7/Neurod6/Dkk3)", "high", ""),
  5: ("Neuron-excitatory", "Excitatory (Bhlhe22/Cpne6/Slc17a7)", "med", ""),
  6: ("Neuron-inhibitory", "Inhibitory neuron (Gad1)", "high", ""),
  7: ("Microglia", "Microglia (P2ry12/Cx3cr1/Tmem119)", "high", ""),
  8: ("Neuron-other", "Neuron, mixed (Vat1l/Nr2f2; Gad1 and Slc17a6 both weak)", "low", ""),
  9: ("Oligodendrocyte", "Oligodendrocyte, low signal (Mbp/Plp1 weak)", "low", "706 cells"),
  10: ("Oligodendrocyte", "Oligodendrocyte (Plp1/Cnp/Opalin/Sox10)", "high", ""),
  11: ("Oligodendrocyte", "Oligodendrocyte (Plp1/Cnp/Opalin)", "high", ""),
  12: ("Ependymal", "Ependymal/choroid-like (Cd24a/Igf2/Gsn)", "low", ""),
  13: ("Neuron-excitatory", "Thalamic excitatory (Slc17a6/Ntng1/Prox1)", "med", ""),
  14: ("Neuron-inhibitory", "Inhibitory neuron (Meis2/Gad1/Foxp2)", "med", ""),
  15: ("Neuron-excitatory", "Hippocampal CA3-like (Neurod6/Cabp7/Cpne6)", "med", ""),
  16: ("Neuron-excitatory", "Hippocampal CA1-like (Fibcd1/Pou3f1/Neurod6)", "med", ""),
  17: ("Neuron-excitatory", "Dentate gyrus granule (Prox1/Calb1/Bhlhe22)", "high", ""),
 },
 ("Human_tonsil_xenium_2", "A"): {
  0: ("T cell", "Cytotoxic T (CD3D/CD8A/GZMA/PRF1)", "high", ""),
  1: ("T cell", "T/lymphoid, low specificity (CYTIP, weak CD3D)", "low", ""),
  2: ("T cell", "T cell KLRB1+ (small)", "med", "102 cells"),
  3: ("T cell", "Naive/central-memory T (CCR7/SELL)", "med", ""),
  4: ("Fibroblast", "Stromal/fibroblast, weak (OGN/SFRP2/CNN1)", "low", "low fold-changes"),
  5: ("Mural", "Smooth muscle/pericyte (CNN1/DES/MYLK)", "med", ""),
  6: ("T cell", "T cell CCR7+ (CD2/CD3D/CD247/SELL)", "high", ""),
  7: ("B cell", "B cell (MS4A1)", "med", "single strong marker"),
  8: ("Plasma cell", "Plasma cell (TENT5C/CD79A/SLAMF7/PRDM1)", "med", ""),
  9: ("Plasma cell", "Plasma cell (PRDM1/SLAMF7/FKBP11/DERL3)", "high", ""),
  10: ("Fibroblast", "Fibroblastic reticular/stromal (PTGDS/CCL19/DPT/C7)", "high", ""),
  11: ("Plasma cell", "Plasma cell with stromal transcripts (PTGDS)", "med", "96k cells: large for plasma cells; may be mixed"),
  12: ("B cell", "B cell (MS4A1/BANK1/SPIB)", "high", ""),
  13: ("B cell", "B cell MEF2C/SELL", "high", ""),
  14: ("B cell", "B cell PLCG2", "high", ""),
  15: ("Epithelial", "Squamous epithelium basal (AQP3/FGFBP1/COL17A1/EGFR)", "high", ""),
  16: ("B cell", "B cell SELL", "high", ""),
  17: ("B cell", "B cell (small)", "med", "201 cells"),
  18: ("B cell", "B cell with T-cell transcripts (MS4A1/BANK1 + CD2/CD3D)", "low", "111k cells; spill-over in dense follicles"),
  19: ("B cell", "B cell (MS4A1/BANK1)", "high", ""),
  20: ("Fibroblast", "Fibroblast (PTGDS/DPT/OGN)", "med", ""),
  21: ("B cell", "B cell MPEG1+ (small)", "low", "98 cells"),
  22: ("B cell", "B cell (small)", "low", "179 cells"),
  23: ("Endothelial", "Endothelial (VWF/CD93/MMRN2/CLEC14A)", "high", ""),
  24: ("Epithelial", "Squamous epithelium surface (S100A12/SERPINB2/KLK11)", "med", ""),
  25: ("Epithelial", "Squamous epithelium suprabasal (MALL/SERPINB2/AQP3)", "high", ""),
  26: ("Fibroblast", "Fibroblastic reticular (CCL19/PTGDS)", "med", "236 cells"),
  27: ("Unresolved", "Macrophage/stromal mixed (MPEG1/PTGDS)", "low", "186 cells"),
  28: ("Myeloid", "Mast-like (MS4A2/GATA2) with B/stromal transcripts", "low", "170 cells"),
  29: ("Myeloid", "Myeloid (AQP9/FCGR1A/S100A12/APOBEC3A)", "med", "CD68/CD14 are in half A but not top-ranked"),
 },
 ("Human_tonsil_xenium_2", "B"): {
  0: ("T cell", "T cell GZMK/CTLA4 (CD3E/TRAC/CD28)", "high", ""),
  1: ("T cell", "T cell IL7R/SERPINB9", "high", ""),
  2: ("T cell", "T cell IL7R/CD69", "high", ""),
  3: ("T cell", "T cell NKG7+ (small)", "med", "223 cells"),
  4: ("T cell", "Lymphoid, weak (CXCR4/TRAC)", "low", ""),
  5: ("T cell", "Lymphoid, weak (TRAC only)", "low", ""),
  6: ("Unresolved", "Mixed TRAC + stromal (FBLN1/SFRP4/ACTA2)", "low", "619 cells"),
  7: ("Plasma cell", "Plasma cell (MZB1/TNFRSF17/CD27)", "high", "PECAM1 also high: unexplained"),
  8: ("T cell", "CD4 T (CD4/IL7R/CD28/GPR183)", "high", ""),
  9: ("Fibroblast", "Stromal, weak (FBLN1/GPC3/SFRP4/MYH11)", "low", ""),
  10: ("Endothelial", "Endothelial (PECAM1/CD34/EGFL7)", "high", ""),
  11: ("Endothelial", "Endothelial (CD34/PECAM1/ADGRL4)", "high", "60k cells: large"),
  12: ("Epithelial", "Squamous epithelium (EHF/CLCA2/SERPINB3/SOX2)", "high", ""),
  13: ("Unresolved", "Lymphoid, weak (CXCR4 only)", "low", ""),
  14: ("Myeloid", "Macrophage/DC (IRF8/MS4A6A/AIF1)", "high", ""),
  15: ("Unresolved", "Unresolved (BASP1)", "low", ""),
  16: ("Unresolved", "Mixed smooth-muscle/epithelial (ACTG2/EHF)", "low", ""),
  17: ("Unresolved", "Unresolved (SERPINB9)", "low", ""),
  18: ("B cell", "B cell (CD19/CD83/TCL1A/ADAM28)", "high", ""),
  19: ("Unresolved", "Unresolved (18 cells)", "low", ""),
  20: ("Mural", "Smooth muscle (MYH11/ACTA2)", "med", ""),
  21: ("Endothelial", "Endothelial (small)", "med", "319 cells"),
 },
 ("Human_breast_idc_xenium_rep2", "A"): {
  0: ("Myeloid", "Macrophage (CD68/CD163/ITGAX/AIF1)", "high", ""),
  1: ("Unresolved", "Mixed lymphoid/mast (TRAC/CD3G/CPA3, weak)", "low", "T cells do not separate cleanly on half A"),
  2: ("Endothelial", "Endothelial (CLEC14A/KDR/CD93/AQP1)", "high", ""),
  3: ("Fibroblast", "Fibroblast (LUM/MMP2/CXCL12/PDGFRA)", "high", ""),
  4: ("Fibroblast", "Fibroblast (LUM/MMP2/CXCL12/PDGFRB)", "high", ""),
  5: ("Myeloid", "Myeloid (ZEB2/CD163, small)", "med", "573 cells"),
  6: ("Epithelial", "Tumour/luminal epithelium (GATA3/TACSTD2/KRT8/DSP)", "high", ""),
  7: ("Epithelial", "Tumour epithelium NARS/EIF4EBP1", "high", ""),
  8: ("Epithelial", "Tumour epithelium S100A4", "high", ""),
  9: ("Epithelial", "Tumour epithelium TCIM/DST", "high", ""),
  10: ("Fibroblast", "Fibroblast (POSTN/LUM/GJB2)", "med", ""),
  11: ("Epithelial", "Tumour epithelium EIF4EBP1/TRAPPC3", "high", ""),
  12: ("Epithelial", "Myoepithelial/basal (KRT5/MYH11/KIT)", "high", ""),
  13: ("Epithelial", "Tumour epithelium NARS", "high", ""),
  14: ("Epithelial", "Tumour epithelium KRT23/FASN", "high", ""),
  15: ("Epithelial", "Tumour epithelium CCPG1", "high", ""),
 },
 ("Human_breast_idc_xenium_rep2", "B"): {
  0: ("Myeloid", "Myeloid (LYZ/CD14/FCER1G/CD4)", "high", ""),
  1: ("Fibroblast", "Stromal/myofibroblast (ACTA2/SFRP4/MYLK) + FCER1G", "low", "fibroblast genes LUM/POSTN are in half A"),
  2: ("Myeloid", "Myeloid (FCER1G/CD14/C1QC) + ACTA2", "med", ""),
  3: ("Unresolved", "Mixed (ACTA2 + weak CD3E/GZMA/TPSAB1)", "low", ""),
  4: ("T cell", "T/NK, weak (CD3E/GZMA/CCL5/NKG7)", "low", "fold-changes ~1"),
  5: ("Epithelial", "Myoepithelial/basal (KRT14/KRT6B/SFRP1)", "high", ""),
  6: ("Endothelial", "Endothelial (VWF/PECAM1/ANGPT2) + ACTA2/MYLK", "high", ""),
  7: ("Fibroblast", "Stromal (ENAH/ACTA2)", "low", ""),
  8: ("Myeloid", "Myeloid (FCER1G/LYZ/C1QC)", "high", ""),
  9: ("Epithelial", "Tumour epithelium (KRT7/FOXA1/ERBB2/CDH1/EPCAM)", "high", ""),
  10: ("Epithelial", "Tumour epithelium HMGA1/CLIC6", "high", ""),
  11: ("Epithelial", "Tumour epithelium SQLE/SEC11C", "high", ""),
  12: ("Epithelial", "Tumour epithelium TPD52/S100A14", "med", ""),
  13: ("Fibroblast", "Stromal/myofibroblast (ACTA2/MYLK/SFRP4/RUNX1)", "med", ""),
  14: ("T cell", "T/NK (KLRF1/CTLA4/GZMA)", "med", "2.5k cells"),
  15: ("Epithelial", "Tumour epithelium LDHB", "high", ""),
  16: ("Myeloid", "Myeloid (FCER1G/C1QA), small", "med", "1.3k cells"),
  17: ("Unresolved", "Unresolved (27 cells, ACTA2)", "low", ""),
  18: ("Unresolved", "Unresolved (19 cells)", "low", "too small for marker ranking"),
  19: ("Unresolved", "Unresolved (18 cells)", "low", "too small for marker ranking"),
  20: ("Unresolved", "Unresolved (19 cells)", "low", "too small for marker ranking"),
  21: ("Unresolved", "Mixed (FCER1G/ACTA2), small", "low", "392 cells"),
 },
}

# ---- "all" = every panel gene, full counts: P1 labels (student decision 2026-12-02). Drafted 2026-12-04 by the AI labels worker.
N[("Human_heart_nondis_xenium", "all")] = {
  0: ("Endothelial", "Endothelial (VWF/PECAM1/CLEC14A)", "high", ""),
  1: ("Cardiomyocyte", "Cardiomyocyte MTRNR2L11/S100A1-high", "med", "classic CM markers (TNNT2, MYH7, RYR2, TTN) are not in the panel; CM call rests on S100A1/DES/FHL2 and abundance; MTRNR2L11 is a mitochondrial-like transcript"),
  2: ("Cardiomyocyte", "Cardiomyocyte FHL2/PROX1/LPL", "med", "no classic CM markers in panel"),
  3: ("Cardiomyocyte", "Cardiomyocyte DST/PLIN4", "low", "weak, shares markers with clusters 1, 2"),
  4: ("Unresolved", "Unresolved (weak DES/CPA3)", "low", "2,204 cells with no marker above logFC 0.6; CPA3 hints at mast cells but too weak"),
  5: ("Cardiomyocyte", "Cardiomyocyte LPL", "low", ""),
  6: ("Fibroblast", "Fibroblast (C7/FBN1/PDGFRA)", "high", ""),
  7: ("Mural", "Smooth muscle (ACTA2/MYH11/CNN1)", "high", "also PECAM1/CLEC14A/CD93: vessel wall, likely endothelial spill-over"),
  8: ("Fibroblast", "Fibroblast (FBLN1/DPT/C7)", "high", ""),
  9: ("Myeloid", "Macrophage (LYVE1/MRC1/CD163)", "high", ""),
}
N[("Mouse_brain_coronal_xenium_57", "all")] = {
  0: ("VLMC", "Vascular leptomeningeal (Dcn/Aldh1a2/Slc13a4)", "high", ""),
  1: ("Astrocyte", "Astrocyte (Gja1/Ntsr2/Slc39a12)", "high", ""),
  2: ("Neuron-other", "Neuron, mixed (Slc17a6/Gad2/Calb2/Vat1l)", "low", "excitatory (Slc17a6) and inhibitory (Gad2) markers together; possibly mixed thalamic/hypothalamic neurons"),
  3: ("Endothelial", "Endothelial (Cldn5/Pecam1/Kdr)", "high", ""),
  4: ("Astrocyte", "Astrocyte (Mertk/Hapln1/Gja1)", "high", ""),
  5: ("Neuron-excitatory", "Excitatory, hippocampal CA (Neurod6/Cpne6/Cabp7)", "med", ""),
  6: ("Neuron-excitatory", "Excitatory L2/3 IT (Lamp5/Cux2/Calb1)", "high", ""),
  7: ("Neuron-excitatory", "Excitatory L4/5 IT (Rorb/Kcnh5)", "high", ""),
  8: ("Neuron-inhibitory", "Inhibitory (Gad1/Gad2)", "high", ""),
  9: ("Oligodendrocyte", "Oligodendrocyte (Mobp/Opalin)", "high", ""),
  10: ("Oligodendrocyte", "Oligodendrocyte (Opalin/Sox10)", "high", ""),
  11: ("Microglia", "Microglia (P2ry12/Cx3cr1/Csf1r)", "high", ""),
  12: ("Neuron-excitatory", "Excitatory (Hpcal1/Bhlhe22/Slc17a7)", "med", "cortical vs hippocampal unclear"),
  13: ("Neuron-excitatory", "Excitatory deep-layer IT (Satb2/Neurod6/Hs3st2)", "med", ""),
  14: ("Neuron-inhibitory", "Pvalb+ neuron (Pvalb/Cbln1/Rspo1)", "low", "153 cells; Pvalb but no Gad1/Gad2 among top markers"),
  15: ("Neuron-excitatory", "Excitatory L5/6 (Fezf2/Bcl11b/Nts)", "med", "92 cells"),
  16: ("Neuron-excitatory", "Dentate gyrus granule (Prox1/Calb1)", "high", ""),
  17: ("Neuron-excitatory", "Excitatory (Nrep/Neurod6/Slc17a6)", "low", ""),
  18: ("OPC", "OPC (Pdgfra/Cspg4/Gpr17)", "high", "Gpr17: includes committed OPCs"),
  19: ("Oligodendrocyte", "Oligodendrocyte (Clmn/Mobp)", "high", ""),
  20: ("Neuron-excitatory", "Excitatory thalamic (Slc17a6/Ntng1/Foxp2)", "med", ""),
  21: ("Neuron-excitatory", "Excitatory thalamic (Cbln1/Cbln4/Slc17a6)", "med", ""),
  22: ("Neuron-excitatory", "Excitatory L6 (Tle4/Nxph3/Rprm)", "high", ""),
  23: ("Neuron-excitatory", "Excitatory CA1 (Fibcd1/Wfs1)", "high", ""),
  24: ("Ependymal", "Ependymal (Spag16/Cd24a/Tppp3)", "high", ""),
  25: ("Neuron-inhibitory", "Inhibitory (Meis2/Penk/Gad1)", "med", "striatal/amygdalar-like"),
  26: ("VLMC", "VLMC/choroid-plexus-like (Igf2/Slc13a4)", "low", "Ppp1r1b/Vat1l also high: possibly mixed"),
}
N[("Human_tonsil_xenium_2", "all")] = {
  0: ("T cell", "T cell CD8/GZMK with myeloid transcripts", "low", "CD8A/GZMK/CCL5 plus MS4A6A/MPEG1/AIF1: T cells mixed with or spilled over by myeloid cells (70,836 cells)"),
  1: ("T cell", "T cell (TRAC/CD3E/IL7R/CCR7)", "high", ""),
  2: ("Unresolved", "Unresolved (weak CYTIP/AQP9)", "low", "no marker above logFC 2.1"),
  3: ("T cell", "T cell (CD3E/IL7R/KLRB1)", "high", ""),
  4: ("B cell", "Proliferating germinal-centre B (MKI67/TOP2A/MS4A1)", "high", ""),
  5: ("B cell", "B cell (MS4A1/BANK1/CD19)", "high", ""),
  6: ("Plasma cell", "Plasma cell (MZB1/PRDM1/TNFRSF17)", "high", "PECAM1 also high: unexpected"),
  7: ("Unresolved", "Unresolved (weak smooth muscle + mast: DES/CNN1/CPA3)", "low", "35,174 cells with only weak markers"),
  8: ("B cell", "B cell CXCR4-high (weak)", "low", "only CXCR4 strong; MS4A1 logFC 1.2"),
  9: ("Epithelial", "Squamous epithelium (EHF/AQP3/KLK11)", "high", ""),
  10: ("Epithelial", "Basal epithelium (COL17A1/IL1R2/PDPN)", "med", "plasma-cell transcripts (TENT5C/MZB1) also present"),
  11: ("Myeloid", "Plasmacytoid DC (LILRA4/IL3RA/GZMB)", "high", "pDC put under Myeloid for the coarse level"),
  12: ("Fibroblast", "Fibroblast/FRC (PTGDS/DPT/CCL19/PDGFRB)", "high", ""),
  13: ("Endothelial", "Endothelial (VWF/CD34/ADGRL4)", "high", ""),
}
N[("Human_breast_idc_xenium_rep2", "all")] = {
  0: ("Myeloid", "Myeloid (CD68/LYZ/CD14/FCGR3A), immune mixed", "med", "151,297 cells; PTPRC and CD4 high and no separate T- or B-cell cluster at this resolution, so lymphocytes are probably merged here"),
  1: ("Fibroblast", "Fibroblast/CAF (LUM/POSTN/MMP2/PDGFRB)", "high", ""),
  2: ("Epithelial", "Tumour epithelium (KRT7/FOXA1/GATA3/ERBB2)", "high", ""),
  3: ("Fibroblast", "Fibroblast, weak (LUM/MMP2)", "low", "low logFC throughout; CPA3 present"),
  4: ("Fibroblast", "Fibroblast RUNX1+", "med", ""),
  5: ("Epithelial", "Epithelial, weak (TPD52/GATA3)", "low", "low logFC throughout"),
  6: ("Epithelial", "Tumour epithelium (TACSTD2/CLIC6/FASN)", "high", ""),
  7: ("Epithelial", "Tumour epithelium (GATA3/TCIM)", "high", ""),
  8: ("Epithelial", "Tumour epithelium PGR+ (FOXA1/PGR/SCD)", "high", ""),
  9: ("Endothelial", "Endothelial (VWF/KDR/ANGPT2)", "high", ""),
  10: ("Epithelial", "Myoepithelial/basal (KRT5/KRT14/KRT6B)", "high", "coarse Epithelial; could be split out"),
}



def main(halves=None):
    for (sec, h), names in N.items():
        if halves and h not in halves:
            continue
        d = os.path.join(ROOT, "results/labels", sec, h)
        sizes = pd.read_csv(os.path.join(d, "sizes.csv"), index_col=0)["fine"].dropna().astype(int)
        if set(sizes.index) != set(names):
            raise ValueError(f"{sec} {h}: clusters {sorted(sizes.index)} != named {sorted(names)}")
        m = pd.read_csv(os.path.join(d, "markers_fine.csv"))
        top = {g: ", ".join(df[df.logfoldchanges > 0.5].head(7)["names"]) for g, df in m.groupby("group")}
        rows = [dict(fine_cluster=c, n_cells=int(sizes[c]), coarse_proposed=v[0], fine_proposed=v[1],
                     confidence=v[2], supporting_markers_half=top.get(c, ""), note=v[3]) for c, v in sorted(names.items())]
        pd.DataFrame(rows).to_csv(os.path.join(d, "proposed_names.csv"), index=False)
        df = pd.DataFrame(rows)
        frac = df.groupby("coarse_proposed")["n_cells"].sum() / df["n_cells"].sum()
        print(f"{sec} {h}: coarse lineages " + ", ".join(f"{k} {v:.0%}" for k, v in frac.sort_values(ascending=False).items()))
        print(f"   confidence (cells): " + ", ".join(f"{k} {v:.0%}" for k, v in (df.groupby('confidence')['n_cells'].sum() / df['n_cells'].sum()).items()))


if __name__ == "__main__":
    import sys
    main(sys.argv[1:] or None)
