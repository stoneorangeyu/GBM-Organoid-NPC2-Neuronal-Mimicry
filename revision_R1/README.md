# Revision R1 — analyses and figure code

Code for the analyses added or changed in the revised manuscript
*Loss of the Native Microenvironment in Glioblastoma Organoids Is Associated with a Neuronal Program in the NPC2 State*.
The scripts of the initial submission are in [`../code/`](../code); this folder only contains what was added or redone.

**Unit of analysis.** All tissue–model comparisons use the patient (pseudobulk of sample means, then patient mean)
or, for co-cultures, the independent replicate well group as the statistical unit. Paired Wilcoxon signed-rank tests
with Benjamini–Hochberg correction are used unless stated otherwise; every test is listed in Supplementary Table S3.

```
revision_R1/
├── README.md
├── requirements.txt
├── code/
│   ├── config.py, figtools.py        # paths (environment variables) and shared plotting style
│   ├── <ID>_NN_*.py                  # analyses (see table below)
│   ├── PANELS_*.py                   # exact-size figure panels (font sizes of the original figures)
│   ├── FIG_*.py                      # intermediate composites used as vector sources for some supplementary panels
│   └── FINAL_01_compose_supplementary_figures.py   # assembles Supplementary Figs S1–S8
├── results/                          # small result tables written by the analysis scripts
└── tables/                           # Supplementary Tables S1–S3 and the scripts that build them
```

The analysis identifiers (`R1-1`, `R2-2`, …) are internal labels of the revision analyses.

## Analyses

| Script | What it does | Manuscript |
|---|---|---|
| `R2-2_01_LeBlanc_per_patient_pseudobulk.py` | Discovery cohort (GSE173278): per-patient GEP usage, subtype fractions, within-subtype tests, composition/within-state decomposition, mixed model and sensitivity analyses | Fig. 4E–H; Supp. Fig. S2; Table S3 |
| `R2-2_02_Fig3C_receptors_per_patient.py` | Receptor expression per patient and subtype (discovery) and per sample unit (validation) | Fig. 3C |
| `R2-2_03_Fig3B_dotplot_recheck.py` | Re-derivation of the receptor dot plot from the cohort objects (cohort labels set in code) | Fig. 3B |
| `R1-2_01_GS_lines_per_patient.py` | Tissue → explant → gliomasphere line, five patients | Fig. 5A, B |
| `R1-1_01_Jacob_per_donor_timecourse.py` | Cell 2020 organoids: matched tumor → 2-week comparison per sample unit; later timepoints per donor | Fig. 5C, D; Supp. Fig. S4A |
| `R1-4_01_Neftel_rescoring_without_GEP_overlap.py` | Overlap of Neftel meta-modules with GEP6/GEP9 genes; re-scoring without shared genes | Supp. Fig. S3 |
| `R2-6b_00_HCMI_extract_tpm.py`, `R2-6b_01_bulk_matched_cohorts.py` | Matched tumor–model bulk cohorts (GSE141945, GSE303683, HCMI), with a normal-neuron adjustment | Supp. Fig. S4B |
| `R2-5_00_iHOTT_mtx_to_h5ad.py`, `R2-5_01_iHOTT_CNV_GEP_PBMC.py` | Immune co-culture: malignant fraction, GEPs per patient, PBMC activation (`R2-5_01b_*_REJECTED.py` documents copy-number approaches that were tested and not used) | Supp. Fig. S5B |
| `R1-5_01_Coculture_inferCNV.py` | Neuronal co-culture: copy-number classifier, malignant-cell confirmation, replicate-level GEP tests | Fig. 6D; Supp. Fig. S6A–C |
| `R1-5_02_Fig6EH_coculture_per_replicate.py` | Subtype-level GEPs and receptors in copy-number-confirmed malignant cells, per replicate | Fig. 6E–H; Supp. Fig. S6D–F |
| `R1-5_03_neuron_marker_check.py` | Check for normal-neuron transcripts in malignant-cell objects | Methods |
| `R1-5_04_receptor_change_source.py` | Receptor changes under both malignant-cell definitions, cell- vs replicate-level | Table S3 |
| `R2-6a_01_Neftel2019_validation.py` | Independent single-cell cohort (GSE131928): per-tumor GEP–subtype correlations in copy-number-confirmed malignant cells | Supp. Fig. S8A |
| `R1-6_02_spatial_all_sections.py`, `R1-6_03_spatial_figure.py` | Spatial transcriptomics, all 97 sections of 12 tumors, four spot selections | Supp. Fig. S8B, C |
| `R1-6_R2-7_01_TCGA_adjusted.py` | TCGA-GBM: partial correlations (purity, normal-neuron score), Kaplan–Meier with BH correction, adjusted Cox models | Fig. 7D; Supp. Fig. S7 |

## Figures and tables

| Script | Output |
|---|---|
| `PANELS_07_Fig3_exact_size.py` | Fig. 3B, C |
| `PANELS_F1_Fig4_S2.py` | Fig. 4E–H; Supp. Fig. S2A, B |
| `PANELS_F2_Fig5.py` | Fig. 5A–D |
| `PANELS_F3_Fig6_S6.py` | Fig. 6D, E, G, H; Supp. Fig. S6E, F |
| `PANELS_F4_Fig7_Supp.py` | Fig. 7D; Supp. Figs S4A, S5B, S7, S8B–C |
| `PANELS_F5_S6A_legend_fix.py`, `PANELS_F6_Supp_relayout.py` | Supp. Figs S2F, S6A–D |
| `FIG_*.py`, `PANELS_01–06*.py` | Intermediate composites; vector crops of these give Supp. Figs S2E, G, H, S3, S4B, S8A |
| `FINAL_01_compose_supplementary_figures.py` | Supplementary Figs S1–S8 (PDF/PNG) and the combined supplementary PDF |
| `tables/build_TableS1_S2.py`, `tables/build_TableS3.py` | Supplementary Tables S1–S3 |

Main figures were assembled in Adobe Illustrator from these panels.

## Running the code

```bash
pip install -r requirements.txt
export GBM_PROJECT_ROOT=/path/to/project   # contains data/ (raw cohorts, cNMF output) and Manuscript/
export GBM_REV_DIR=/path/to/revision_R1    # default: the folder that contains code/
export GBM_BIG_DATA=/path/to/h5ad          # optional: folder with the large processed .h5ad objects
python code/R2-2_01_LeBlanc_per_patient_pseudobulk.py
```

Each script documents its inputs in its header. Large inputs (single-cell `.h5ad` objects, cNMF consensus files,
Visium data, TCGA and HCMI matrices) are not included; they are available from the accessions listed in the main
README. `results/R2-6b/HCMI_brain_tpm_unstranded.tsv` (>25 MB) is regenerated from the GDC files by
`R2-6b_00_HCMI_extract_tpm.py`. Some composition steps call `rsvg-convert` (librsvg) to convert SVG to PDF.
