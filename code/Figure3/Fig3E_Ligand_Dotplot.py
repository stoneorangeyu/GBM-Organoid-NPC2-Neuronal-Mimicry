# -*- coding: utf-8 -*-
"""
Figure 3E - Dotplots of conserved targeted ligand expression across tumor-
microenvironment cell types (immune, endothelial, fibroblast) in primary tissue
versus organoids, for the Cancer Cell 2022 discovery and Cell 2020 validation
cohorts.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig3E_Ligand_Dotplot.py
"""
import os
import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
from gprofiler import GProfiler

warnings.filterwarnings("ignore")

# Force text attributes to be preserved, refusing path conversion
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['backend'] = 'SVG'

PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
DATA_DIR_CC22 = os.path.join(PROJECT_ROOT, "data", "Cancer_Cell_2022", "CancerCell_2022_Raw")
DATA_DIR_C20 = os.path.join(PROJECT_ROOT, "data", "Cell_2020", "Cell2020_Raw")
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")
CCC_TARGET_CSV = os.path.join(MANUSCRIPT_DIR, "Fig3_Dual_Cohort_Conserved_CCC.csv")

print("[1/3] Parsing the target ligands and cleaning up the group labels...")
ccc_df = pd.read_csv(CCC_TARGET_CSV)
mag_col = 'magnitude_rank' if 'magnitude_rank' in ccc_df.columns else 'lr_mean'
ligand_col = 'ligand_complex' if 'ligand_complex' in ccc_df.columns else 'ligand'

raw_ligands = ccc_df.sort_values(mag_col).head(30)[ligand_col].dropna().unique().tolist()
top_ligands = list(set([g.upper() for r in raw_ligands for g in str(r).split('_')]))

def standardize_cell_category(x):
    x = str(x).lower().strip()
    if 'malignant' in x or 'tumor' in x: return 'Malignant'
    elif any(k in x for k in ['immune', 'macrophage', 't_cell', 't cell', 'microglia', 'b_cell', 'monocyte']): return 'Immune'
    elif 'endothelial' in x: return 'Endothelial'
    elif 'fibroblast' in x or 'stromal' in x: return 'Fibroblast'
    else: return 'Other'

print("[2/3] Separately loading the discovery-cohort and validation-cohort data...")
# ---- Load the complete CC22 microenvironment ----
adata_cc22 = sc.read_h5ad(os.path.join(DATA_DIR_CC22, "GSE173278_ALL_CELLS_LIANA_READY.h5ad"))
adata_cc22.obs['Model_Group'] = adata_cc22.obs['sample'].apply(lambda x: 'Primary Tissue' if 'tis' in str(x).lower() else ('Organoid' if 'org' in str(x).lower() else 'Other'))
adata_cc22.obs['Cell_Category'] = adata_cc22.obs['cell_type'].apply(standardize_cell_category)

if any(str(x).upper().startswith('ENSG') for x in adata_cc22.var_names[:10]):
    clean_vars = [str(x).split('.')[0].upper() for x in adata_cc22.var_names]
    conv = GProfiler(return_dataframe=True).convert(organism='hsapiens', query=clean_vars, target_namespace='HGNC')
    mapping = {str(r['incoming']): str(r['name']) for _, r in conv.iterrows() if str(r['name']) not in ['nan', 'None']}
    adata_cc22.var_names = [mapping.get(v, v) for v in clean_vars]
adata_cc22.var_names = adata_cc22.var_names.str.upper()
adata_cc22.var_names_make_unique()

# ---- Load the complete C20 microenvironment ----
has_c20 = False
try:
    adata_c20 = sc.read_h5ad(os.path.join(DATA_DIR_C20, "GSE141946_All_Cells_Annotated.h5ad"))
    adata_c20.obs['Model_Group'] = adata_c20.obs['Timepoint'].apply(lambda x: 'Primary Tissue' if str(x) == 'Tumor' else 'Organoid')

    if 'Detailed_Cell_Type' in adata_c20.obs.columns:
        adata_c20.obs['Cell_Category'] = adata_c20.obs['Detailed_Cell_Type'].apply(standardize_cell_category)
    elif 'Macro_Cell_Type' in adata_c20.obs.columns:
        adata_c20.obs['Cell_Category'] = adata_c20.obs['Macro_Cell_Type'].apply(standardize_cell_category)
    else:
        adata_c20.obs['Cell_Category'] = 'Other'

    adata_c20.var_names = adata_c20.var_names.str.upper()
    adata_c20.var_names_make_unique()
    has_c20 = True
except Exception as e:
    print(f"Note: unable to load the Cell 2020 whole-cell matrix ({e}); will render only the high-resolution single-cohort CC22 panel.")

# Uniformly filter out irrelevant cells and build a precisely aligned Plot_Group mapping
target_categories = ['Primary Tissue', 'Organoid']
plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 12})

print("[3/3] Independently rendering the ligand-collapse dotplot maps (Option A, fully decoupled version)...")

# ---- Render the CC22 ligand panel ----
valid_ligands_cc22 = [g for g in top_ligands if g in adata_cc22.var_names]
sub_cc22 = adata_cc22[adata_cc22.obs['Cell_Category'].isin(['Immune', 'Endothelial', 'Fibroblast']) & adata_cc22.obs['Model_Group'].isin(target_categories), valid_ligands_cc22]

fig_w_cc22 = max(6, len(valid_ligands_cc22) * 0.45)
sc.pl.dotplot(sub_cc22, var_names=valid_ligands_cc22, groupby='Model_Group',
              cmap='Blues', standard_scale='var', show=False,
              categories_order=target_categories, figsize=(fig_w_cc22, 3.5))
ax_e1 = plt.gca()
ax_e1.set_ylabel('Cancer Cell 2022', fontweight='bold', fontsize=12)
ax_e1.set_xlabel('Targeted Ligands from TME', fontweight='bold')
ax_e1.set_xticklabels(ax_e1.get_xticklabels(), rotation=45, ha='right', fontweight='bold')
OUT_E_CC22 = os.path.join(PANEL_PIC_DIR, "Fig3_PanelE1_CC22_Ligand.svg")
plt.savefig(OUT_E_CC22, format='svg', bbox_inches='tight', transparent=True)
plt.close()

# ---- Render the C20 ligand panel (if available) ----
if has_c20:
    valid_ligands_c20 = [g for g in top_ligands if g in adata_c20.var_names]
    sub_c20 = adata_c20[adata_c20.obs['Cell_Category'].isin(['Immune', 'Endothelial', 'Fibroblast']) & adata_c20.obs['Model_Group'].isin(target_categories), valid_ligands_c20]

    fig_w_c20 = max(6, len(valid_ligands_c20) * 0.45)
    sc.pl.dotplot(sub_c20, var_names=valid_ligands_c20, groupby='Model_Group',
                  cmap='Blues', standard_scale='var', show=False,
                  categories_order=target_categories, figsize=(fig_w_c20, 3.5))
    ax_e2 = plt.gca()
    ax_e2.set_ylabel('Cell 2020', fontweight='bold', fontsize=12)
    ax_e2.set_xlabel('Targeted Ligands from TME', fontweight='bold')
    ax_e2.set_xticklabels(ax_e2.get_xticklabels(), rotation=45, ha='right', fontweight='bold')
    OUT_E_C20 = os.path.join(PANEL_PIC_DIR, "Fig3_PanelE2_C20_Ligand.svg")
    plt.savefig(OUT_E_C20, format='svg', bbox_inches='tight', transparent=True)
    plt.close()
    print(f"Ligand-map Option A splitting complete!\nCC22 panel: {OUT_E_CC22}\nC20 panel: {OUT_E_C20}")
else:
    print(f"Ligand-map single-cohort rendering complete!\nCC22 panel: {OUT_E_CC22}")
