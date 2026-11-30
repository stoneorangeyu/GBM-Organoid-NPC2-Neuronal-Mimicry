"""
Supplementary Table S3 — patient-level statistics for every comparison in the revised manuscript.
Compiles the result tables written by the analysis scripts in ../code into one workbook with a README sheet.
Env: GBM_BIG_DATA (for the LeBlanc sample list).
"""
import os, sys
from pathlib import Path
import pandas as pd
import h5py
from anndata.io import read_elem
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.utils import get_column_letter

REV = Path(__file__).resolve().parent.parent; R = REV / "results"
OUT = Path(__file__).resolve().parent / "Supplementary_Table_S3_statistics.xlsx"
BIG = Path(os.environ.get("GBM_BIG_DATA", REV.parent / "data" / "Cancer_Cell_2022" / "CancerCell_2022_Raw"))

# sample list of the discovery cohort
with h5py.File(BIG / "GSE173278_Malignant_ALL_GENES.h5ad", "r") as f:
    obs = read_elem(f["obs"])
smp = obs["sample"].astype(str).value_counts().rename("malignant_cells").rename_axis("sample").reset_index()
smp["patient_tumor"] = smp["sample"].str.split("_").str[0]
smp["patient"] = smp["patient_tumor"].replace({"JK196": "JK142", "JK202": "JK136"})   # recurrences -> primary donor
smp["region"] = smp["sample"].str.split("_").str[1]
smp["model"] = smp["sample"].str.extract(r"_(tis|org|cell)_")[0].map({"tis": "Primary tissue", "org": "PDE", "cell": "GS line"})
smp = smp.sort_values(["patient_tumor", "region", "model", "sample"])[["patient", "patient_tumor", "region", "model", "sample", "malignant_cells"]]

xl = lambda f, s: pd.read_excel(R / f, sheet_name=s)
csv = lambda f: pd.read_csv(R / f)
SHEETS = [
 ("S3a_samples", smp, "Discovery cohort (GSE173278) samples, models and malignant cell numbers. JK196 and JK202 are recurrences of JK142 and JK136 and are merged with them in the main analysis (10 patients).", "Table 1"),
 ("S3b0_Fig4_raw_usage", csv("R2-2/Fig4_raw_usage_global_tests.csv"), "Fig. 4E-H (main): absolute (raw) cNMF usage per patient, paired Wilcoxon, BH across 16 GEPs.", "Fig. 4E-H left, Supp. Fig. S2A"),
 ("S3b1_Fig4_raw_within", csv("R2-2/Fig4_raw_usage_within_state_tests.csv"), "Fig. 4E-H (main): raw usage within Neftel states per patient; BH across states within GEP.", "Fig. 4E-H right, Supp. Fig. S2B"),
 ("S3b_GEP_per_patient", xl("R2-2/R2-2_LeBlanc_per_patient_statistics.xlsx", "A_GEP_per_donor"), "All 16 GEPs, explant vs tissue, per-patient pseudobulk usage fraction; paired Wilcoxon, BH across 16 GEPs.", "Supp. Fig. S2H (L1-normalized)"),
 ("S3c_Fig4_key_GEPs", csv("R2-2/Fig4_left_global_tests.csv").rename(columns={"Unnamed: 0": "GEP"}), "Sensitivity: GEP1/2/6/9 with L1-normalized usage, paired Wilcoxon, BH across the four GEPs.", "Supp. Fig. S2H (sensitivity)"),
 ("S3d_state_fraction", xl("R2-2/R2-2_LeBlanc_per_patient_statistics.xlsx", "B_state_fraction"), "Neftel state fractions per patient.", "Fig. 1B, Supp. Fig. S2G"),
 ("S3e_within_state", csv("R2-2/Fig4_right_within_state_tests.csv"), "GEP1/2/6/9 within each Neftel state (patients with >=10 cells of the state in both arms); BH within GEP.", "Results (sensitivity, L1-normalized)"),
 ("S3f_within_state_all", xl("R2-2/R2-2_LeBlanc_per_patient_statistics.xlsx", "C_within_state"), "All 16 GEPs within each state (L1-normalized).", "Results (sensitivity)"),
 ("S3g_decomposition", xl("R2-2/R2-2_LeBlanc_per_patient_statistics.xlsx", "D_decomposition"), "Kitagawa decomposition of each patient's change into composition and within-state components.", "Supp. Fig. S2E"),
 ("S3h_mixed_model", xl("R2-2/R2-2_LeBlanc_per_patient_statistics.xlsx", "E_mixed_model"), "Sample-level linear mixed model usage ~ PDE + (1|patient).", "Results"),
 ("S3i_sens_recurrence", xl("R2-2/R2-2_LeBlanc_per_patient_statistics.xlsx", "F1_recurrence_sep"), "Sensitivity: recurrent tumors as separate units (n = 12).", "Results"),
 ("S3j_sens_region1", xl("R2-2/R2-2_LeBlanc_per_patient_statistics.xlsx", "F2_reg1_only"), "Sensitivity: region 1 only.", "Results"),
 ("S3k_sens_raw_usage", xl("R2-2/R2-2_LeBlanc_per_patient_statistics.xlsx", "G_raw_usage"), "Sensitivity: raw (non-normalized) cNMF usage.", "Results"),
 ("S3l_GEP_state_rho", xl("R2-2/R2-2_LeBlanc_per_patient_statistics.xlsx", "H_GEP_state_rho"), "Per-patient Spearman rho between GEP usage and Neftel state scores.", "Supp. Fig. S2F"),
 ("S3m_receptors", csv("R2-2/Fig3C_receptor_per_patient_tests.csv"), "Receptor expression per patient and state (LeBlanc: paired Wilcoxon, BH within receptor) and per sample unit (Jacob, tumor vs 2 weeks: n_up = units with an increase).", "Fig. 3C"),
 ("S3n_overlap_free", csv("R1-4/per_donor_NPC2_analyses_original_vs_overlap_free.csv"), "NPC2 analyses with original and overlap-free state labels.", "Supp. Fig. S3"),
 ("S3o_GS_lines", csv("R1-2/Tissue_PDE_GS_per_donor_tests.csv"), "Tissue -> PDE -> GS line per patient (5 patients).", "Fig. 5A,B"),
 ("S3o2_Fig5B_counts", csv("R1-2/Fig5B_patients_increased_all_malignant.csv"), "Fig. 5B: patients with an increase between consecutive models (all malignant cells).", "Fig. 5B"),
 ("S3p_Jacob_scRNA", csv("R1-1/Jacob_Tumor_to_2wk_concordance.csv"), "Jacob GBOs, tumor -> 2 weeks, number of sample units / donors with an increase.", "Fig. 5C,D"),
 ("S3q_Jacob_timepoints", csv("R1-1/Jacob_GEP_score_per_unit_timepoint.csv"), "Jacob GBOs, mean scores per sample unit and time point (descriptive).", "Supp. Fig. S4A"),
 ("S3r_bulk_matched", csv("R2-6b/bulk_matched_paired_tests.csv"), "Matched bulk cohorts: paired Wilcoxon per patient, BH within cohort and contrast.", "Supp. Fig. S4B"),
 ("S3s_coculture_GEP", csv("R1-5/coculture_GEP_replicate_level_tests.csv"), "Neuron co-culture, CNV-confirmed malignant cells, replicate-level tests.", "Fig. 6D"),
 ("S3s2_Fig6D_tests", csv("R1-5/Fig6D_replicate_level_tests.csv"), "Fig. 6D: replicate-level Welch tests incl. % responsive cells.", "Fig. 6D, Supp. Fig. S6E"),
 ("S3s3_Fig6GH_receptors", csv("R1-5/Fig6GH_receptor_replicate_tests.csv"), "Fig. 6G/H: receptor expression, replicate-level Welch tests vs Tumor Only (results of Fig. 6G).", "Fig. 6G,H"),
 ("S3s4_receptor_source", csv("R1-5/receptor_change_source.csv"), "Co-culture receptors: original cluster-rule vs CNV-confirmed cells, cell-level MWU vs replicate-level Welch (Tumor+Neuron vs Tumor Only).", "Fig. 6G,H"),
 ("S3s5_coculture_cell_numbers", pd.read_csv(R / "R1-5" / "Fig6E_cells_per_condition_replicate_subtype.csv"), "Neuron co-culture: CNV-confirmed malignant cells per condition, replicate well group and Neftel subtype (cells behind Fig. 6E-H and Supp. Fig. S6D-F).", "Fig. 6E-H, Supp. Fig. S6D-F"),
 ("S3t_coculture_state", csv("R1-5/coculture_state_level_replicate_tests.csv"), "Neuron co-culture, state-level replicate tests (descriptive).", "Fig. 6E, Supp. Fig. S6D"),
 ("S3u_coculture_CNV", csv("R1-5/confusion_original_vs_CNV.csv"), "Co-culture wells: CNV call vs original annotation.", "Supp. Fig. S6C"),
 ("S3v_iHOTT", csv("R2-5/iHOTT_GEP_per_patient.csv"), "Immune co-culture: GEP per patient, tumor vs tumor + PBMC.", "Supp. Fig. S5B"),
 ("S3w_iHOTT_PBMC", csv("R2-5/PBMC_activation_per_patient_lineage.csv"), "Immune co-culture: activation scores of input and recovered PBMCs.", "Supp. Fig. S5B"),
 ("S3x_Neftel2019", csv("R2-6a/per_tumour_tests.csv"), "Neftel et al. 2019 malignant cells: per-tumor rho, Wilcoxon vs 0, BH.", "Supp. Fig. S8A"),
 ("S3y_spatial", csv("R1-6_spatial/spatial_per_tumour_tests.csv"), "Visium, per-tumor rho under four spot selections, Wilcoxon vs 0, BH.", "Supp. Fig. S8B,C"),
 ("S3z1_TCGA_partial", xl("R1-6_R2-7/R1-6_R2-7_TCGA_statistics.xlsx", "GEP_vs_state_partial"), "TCGA: raw and partial correlations (purity, normal-neuron score), BH across 96 pairs.", "Fig. 7C, Supp. Fig. S7A"),
 ("S3z3_Fig7D_logrank", csv("R1-6_R2-7/Fig7D_logrank_all16_BH.csv"), "Fig. 7D: original Kaplan-Meier analysis (n = 144), nominal log-rank P and BH q across 16 GEPs.", "Fig. 7D, Supp. Fig. S7C"),
 ("S3z2_TCGA_survival", xl("R1-6_R2-7/R1-6_R2-7_TCGA_statistics.xlsx", "survival"), "TCGA: exploratory survival (log-rank, univariable and adjusted Cox, sensitivity models), BH across 16 GEPs.", "Supp. Fig. S7B"),
]

readme = pd.DataFrame([(n, f, d) for n, _, d, f in SHEETS], columns=["sheet", "figure / section", "content"])
with pd.ExcelWriter(OUT, engine="openpyxl") as w:
    pd.DataFrame({"Supplementary Table S3": [
        "Patient-level statistics for all comparisons in the revised manuscript.",
        "Unit of analysis: patient (pseudobulk) unless stated; co-culture: replicate well group; Neftel/Visium/TCGA: tumor.",
        "Columns: n_up = number of patients (units) with an increase; p = two-sided test; BH_q / q = Benjamini-Hochberg adjusted P within the family stated.",
        "With 5 pairs the smallest two-sided Wilcoxon P is 0.0625.", ""]}).to_excel(w, sheet_name="README", index=False)
    readme.to_excel(w, sheet_name="README", index=False, startrow=6)
    for name, df, _, _ in SHEETS:
        df.to_excel(w, sheet_name=name[:31], index=False)
    for ws in w.book.worksheets:
        for c in ws[1]: c.font = Font(bold=True)
        for col in ws.columns:
            L = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
            ws.column_dimensions[get_column_letter(col[0].column)].width = min(max(10, L + 2), 60 if ws.title == "README" else 28)
        ws.freeze_panes = "A2"
    rd = w.book["README"]
    for c in rd[7]: c.font = Font(bold=True)
    rd.column_dimensions["C"].width = 110
print("saved", OUT, len(SHEETS), "sheets")
