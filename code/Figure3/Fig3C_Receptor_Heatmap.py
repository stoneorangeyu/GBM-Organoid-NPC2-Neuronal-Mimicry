# -*- coding: utf-8 -*-
"""
Figure 3C - Dotplot heatmaps of conserved targeted receptor expression on
malignant cells across primary tissue versus organoids, shown separately for
the Cancer Cell 2022 and Cell 2020 cohorts.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig3C_Receptor_Heatmap.py
"""
import os
import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
from gprofiler import GProfiler

warnings.filterwarnings("ignore")

# Force Matplotlib to export fonts and figures as editable high-resolution vector paths
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['backend'] = 'SVG'

PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
DATA_DIR_CC22 = os.path.join(PROJECT_ROOT, "data", "Cancer_Cell_2022", "CancerCell_2022_Raw")
DATA_DIR_C20 = os.path.join(PROJECT_ROOT, "data", "Cell_2020", "Cell2020_Raw")
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")
CCC_TARGET_CSV = os.path.join(MANUSCRIPT_DIR, "Fig3_Dual_Cohort_Conserved_CCC.csv")

print("[1/4] Parsing the target receptors and decomposing the protein complexes...")
ccc_df = pd.read_csv(CCC_TARGET_CSV)
mag_col = 'magnitude_rank' if 'magnitude_rank' in ccc_df.columns else 'lr_mean'
receptor_col = 'receptor_complex' if 'receptor_complex' in ccc_df.columns else 'receptor'

raw_receptors = ccc_df.sort_values(mag_col).head(30)[receptor_col].dropna().unique().tolist()
top_receptors = []
for r in raw_receptors:
    top_receptors.extend(str(r).split('_'))
top_receptors = list(set([g.upper() for g in top_receptors]))

print("[2/4] Loading Cancer Cell 2022 data and performing ID translation...")
adata_cc22 = sc.read_h5ad(os.path.join(DATA_DIR_CC22, "GSE173278_Malignant_ALL_GENES.h5ad"))
adata_cc22.obs['Model_Group'] = adata_cc22.obs['sample'].apply(lambda x: 'Primary Tissue' if 'tis' in str(x).lower() else ('Organoid' if 'org' in str(x).lower() else 'Other'))

if any(str(x).upper().startswith('ENSG') for x in adata_cc22.var_names[:10]):
    clean_vars = [str(x).split('.')[0].upper() for x in adata_cc22.var_names]
    conv = GProfiler(return_dataframe=True).convert(organism='hsapiens', query=clean_vars, target_namespace='HGNC')
    mapping = {str(r['incoming']): str(r['name']) for _, r in conv.iterrows() if str(r['name']) not in ['nan', 'None']}
    adata_cc22.var_names = [mapping.get(v, v) for v in clean_vars]
adata_cc22.var_names = adata_cc22.var_names.str.upper()
adata_cc22.var_names_make_unique()

print("[3/4] Loading Cell 2020 data...")
adata_c20 = sc.read_h5ad(os.path.join(DATA_DIR_C20, "GSE141946_Malignant_Purified_CNV.h5ad"))
adata_c20.obs['Model_Group'] = adata_c20.obs['Timepoint'].apply(lambda x: 'Primary Tissue' if str(x) == 'Tumor' else 'Organoid')
adata_c20.var_names = adata_c20.var_names.str.upper()
adata_c20.var_names_make_unique()

# Obtain the valid intersection
valid_receptors = [g for g in top_receptors if g in adata_cc22.var_names and g in adata_c20.var_names]
if not valid_receptors:
    raise ValueError("Catastrophic error: the valid receptor intersection is still empty!")

target_categories = ['Primary Tissue', 'Organoid']

# ==============================================================================
# Core fix section: thoroughly filter out redundant categories and clear the pandas-cached categorical memory
# ==============================================================================
print("Removing irrelevant cell groups (such as 'Other') to prevent the Scanpy rendering engine from crashing...")
adata_cc22 = adata_cc22[adata_cc22.obs['Model_Group'].isin(target_categories)].copy()
adata_cc22.obs['Model_Group'] = adata_cc22.obs['Model_Group'].astype('category').cat.remove_unused_categories()

adata_c20 = adata_c20[adata_c20.obs['Model_Group'].isin(target_categories)].copy()
adata_c20.obs['Model_Group'] = adata_c20.obs['Model_Group'].astype('category').cat.remove_unused_categories()
# ==============================================================================

plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 12})
fig_width = max(6, len(valid_receptors) * 0.45)

print("[4/4] Independently rendering the receptor-expression maps for both cohorts (Option A, fully decoupled version)...")

# ---- Draw Cohort 1: Cancer Cell 2022 ----
sc.pl.dotplot(adata_cc22, var_names=valid_receptors, groupby='Model_Group',
              cmap='Reds', standard_scale='var', show=False,
              categories_order=target_categories, figsize=(fig_width, 2.5))
ax1 = plt.gca()
ax1.set_ylabel('Cancer Cell 2022', fontweight='bold', fontsize=12)
ax1.set_xlabel('Targeted Receptors on Malignant Cells', fontweight='bold')
ax1.set_xticklabels(ax1.get_xticklabels(), rotation=45, ha='right', fontweight='bold')
OUT_C_CC22 = os.path.join(PANEL_PIC_DIR, "Fig3_PanelC1_CC22_Receptor.svg")
plt.savefig(OUT_C_CC22, format='svg', bbox_inches='tight', transparent=True)
plt.close()

# ---- Draw Cohort 2: Cell 2020 ----
sc.pl.dotplot(adata_c20, var_names=valid_receptors, groupby='Model_Group',
              cmap='Reds', standard_scale='var', show=False,
              categories_order=target_categories, figsize=(fig_width, 2.5))
ax2 = plt.gca()
ax2.set_ylabel('Cell 2020', fontweight='bold', fontsize=12)
ax2.set_xlabel('Targeted Receptors on Malignant Cells', fontweight='bold')
ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha='right', fontweight='bold')
OUT_C_C20 = os.path.join(PANEL_PIC_DIR, "Fig3_PanelC2_C20_Receptor.svg")
plt.savefig(OUT_C_C20, format='svg', bbox_inches='tight', transparent=True)
plt.close()

print(f"Receptor-map Option A splitting complete!\nCC22 panel: {OUT_C_CC22}\nC20 panel: {OUT_C_C20}")
