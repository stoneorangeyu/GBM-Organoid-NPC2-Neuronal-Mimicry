# -*- coding: utf-8 -*-
"""
Figure 6A - Intracellular GEP response of purified GBM cells to PBMC co-culture,
shown as a 1x6 panorama of violin plots across core transcriptional programs.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig6A_Intracellular_Response.py
"""

# ============================================================
# Filename: Fig6A_Intracellular_Response.py
# (GEP 9 fully integrated and upgraded to a 1x6 panorama response matrix)
# ============================================================

import os
import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Force Matplotlib to export text and lines as pure paths in SVG
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['backend'] = 'SVG'

import seaborn as sns
from scipy.stats import mannwhitneyu
import warnings

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. Path configuration and loading of core GEP gene sets (added GEP 9)
# ==============================================================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")
os.makedirs(PANEL_PIC_DIR, exist_ok=True)

ihott_dir = os.path.join(PROJECT_ROOT, "data", "iHOTT")
matrix_file = os.path.join(ihott_dir, "counts_matrix.mtx.gz")
features_file = os.path.join(ihott_dir, "counts_features.tsv.gz")
barcodes_file = os.path.join(ihott_dir, "counts_barcodes.tsv.gz")
meta_file = os.path.join(ihott_dir, "meta.tsv")

print("[1/4] Loading the core GEP 1, 2, 6, 9, 13, 16 genes from Table S1...")
table_s1_path = os.path.join(MANUSCRIPT_DIR, "Table_S1_GEP_Top50_Genes.csv")
df_genes = pd.read_csv(table_s1_path)

gep_list = [1, 2, 6, 9, 13, 16] # The core transcriptional programs of interest
gep_genes_dict = {}
for gep in gep_list:
    col_name = f'GEP_{gep}'
    if col_name in df_genes.columns:
        gep_genes_dict[gep] = [str(g).strip().upper() for g in df_genes[col_name].dropna()]
    else:
        gep_genes_dict[gep] = []

# ==============================================================================
# 2. Load the raw matrix and align with metadata
# ==============================================================================
print("[2/4] Loading the iHOTT single-cell raw data and metadata...")
adata = sc.read_mtx(matrix_file).T
barcodes = pd.read_csv(barcodes_file, header=None, sep='\t')
features = pd.read_csv(features_file, header=None, sep='\t')

adata.obs_names = barcodes.iloc[:, 0].astype(str).values
adata.var_names = (features.iloc[:, 1] if features.shape[1] > 1 else features.iloc[:, 0]).str.upper().values
adata.var_names_make_unique()

meta_df = pd.read_csv(meta_file, sep='\t', index_col=0)

if adata.obs_names.isin(meta_df.index).sum() > len(adata) * 0.5:
    adata.obs = meta_df.reindex(adata.obs_names)
elif len(meta_df) == adata.n_obs:
    adata.obs = meta_df.copy()
    adata.obs.index = adata.obs_names
else:
    print("   Performing smart suffix trimming and de-duplicated join...")
    stripped_obs = adata.obs_names.str.replace(r'-.*', '', regex=True)
    meta_df.index = meta_df.index.astype(str).str.replace(r'-.*', '', regex=True)
    meta_df = meta_df[~meta_df.index.duplicated(keep='first')]
    temp_df = pd.DataFrame(index=stripped_obs).join(meta_df)
    temp_df.index = adata.obs_names
    adata.obs = temp_df

cond_col = 'Co_Culture_Condition' if 'Co_Culture_Condition' in adata.obs.columns else adata.obs.columns[1]
anno_col = 'Simple_Annotations' if 'Simple_Annotations' in adata.obs.columns else adata.obs.columns[0]

# ==============================================================================
# 3. Tumor purification based on unsupervised clustering (fully removing contamination from healthy organoid components)
# ==============================================================================
print("[3/4] Removing peripheral immune cells and healthy cortical cells to precisely isolate the GBM tumor population...")

# Filter out peripheral immune cells
immune_keywords = 'PBMC|Immune|Macrophage|T_cell|T cell|B_cell|NK|Monocyte|Dendritic|Myeloid'
adata_no_immune = adata[~adata.obs[anno_col].astype(str).str.contains(immune_keywords, case=False, na=False)].copy()
adata_no_immune = adata_no_immune[adata_no_immune.obs[cond_col].isin(['Tumor', 'Tumor_PBMC'])].copy()

# Basic filtering and normalization
adata_no_immune.var['mt'] = adata_no_immune.var_names.str.startswith('MT-')
sc.pp.calculate_qc_metrics(adata_no_immune, qc_vars=['mt'], percent_top=None, log1p=False, inplace=True)
sc.pp.filter_cells(adata_no_immune, min_counts=1000)
adata_no_immune = adata_no_immune[adata_no_immune.obs['pct_counts_mt'] < 20, :].copy()

if adata_no_immune.X.max() > 100:
    sc.pp.normalize_total(adata_no_immune, target_sum=1e4)
    sc.pp.log1p(adata_no_immune)

adata_no_immune.raw = adata_no_immune.copy() # Back up the unscaled high-fidelity expression matrix

# Advanced clustering and dimensionality reduction
sc.pp.regress_out(adata_no_immune, ['total_counts', 'pct_counts_mt'])
sc.pp.scale(adata_no_immune, max_value=10)
sc.tl.pca(adata_no_immune, svd_solver='arpack')
sc.pp.neighbors(adata_no_immune, n_neighbors=15, n_pcs=30)
sc.tl.leiden(adata_no_immune, resolution=0.5)

# Contrastive scoring to select malignant cells
brain_markers = ['RBFOX3', 'SYP', 'MAP2', 'SOX2', 'PAX6', 'SLC1A3']
tumor_markers = ['EGFR', 'CD44', 'VIM', 'PTEN', 'MKI67']

v_brain = [g for g in brain_markers if g in adata_no_immune.var_names]
v_tum = [g for g in tumor_markers if g in adata_no_immune.var_names]

sc.tl.score_genes(adata_no_immune, gene_list=v_brain, score_name='Brain_Resident_Score', use_raw=True)
sc.tl.score_genes(adata_no_immune, gene_list=v_tum, score_name='Malignant_Score', use_raw=True)

malignant_clusters = []
for cluster in adata_no_immune.obs['leiden'].unique():
    cells = adata_no_immune.obs[adata_no_immune.obs['leiden'] == cluster]
    if cells['Malignant_Score'].mean() > cells['Brain_Resident_Score'].mean():
        malignant_clusters.append(cluster)

adata_mal = adata_no_immune[adata_no_immune.obs['leiden'].isin(malignant_clusters)].copy()
print(f"   -> Purification complete. After excluding the organoid background, the number of clean GBM cells obtained: {adata_mal.n_obs}")

# ==============================================================================
# 4. Score the 6 core modules on the pure GBM subset
# ==============================================================================
score_cols = []
for gep in gep_list:
    valid_genes = [g for g in gep_genes_dict[gep] if g in adata_mal.var_names]
    score_name = f'GEP_{gep}_Score'
    if valid_genes:
        sc.tl.score_genes(adata_mal, gene_list=valid_genes, score_name=score_name, use_raw=True)
    else:
        adata_mal.obs[score_name] = 0
    score_cols.append(score_name)

df_plot = adata_mal.obs[[cond_col] + score_cols].dropna().copy()

# ==============================================================================
# 5. Visual scale-up: 1x6 journal-grade panorama rendering (including GEP 9)
# ==============================================================================
print("[4/4] Rendering the 1x6 tumor intracellular response panorama including GEP 9...")
plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 12})

# Expand the canvas to a 1x6 matrix, ensuring the high-resolution export is not crowded
fig, axes = plt.subplots(1, 6, figsize=(33, 6))

condition_order = ['Tumor', 'Tumor_PBMC']
palette = {'Tumor': '#BDC3C7', 'Tumor_PBMC': '#E74C3C'}

# Unified, refined scientific titles
titles = {
    1: 'GEP 1\n(Hypoxia)',
    2: 'GEP 2\n(Dev. Signaling)',
    6: 'GEP 6\n(Neurogenesis)',
    9: 'GEP 9\n(Synaptic Trans.)',  # <--- newly added
    13: 'GEP 13\n(Immune Response)',
    16: 'GEP 16\n(Inflammation & Cytokine)'
}

for idx, gep in enumerate(gep_list):
    ax = axes[idx]
    orig_col = f'GEP_{gep}_Score'
    scaled_col = f'{orig_col}_Scaled'

    # Min-Max normalization to clearly map the global distribution
    min_val, max_val = df_plot[orig_col].min(), df_plot[orig_col].max()
    df_plot[scaled_col] = (df_plot[orig_col] - min_val) / (max_val - min_val + 1e-9)

    sns.violinplot(data=df_plot, x=cond_col, y=scaled_col, order=condition_order, palette=palette,
                   inner='quartile', linewidth=1.5, ax=ax)

    g1 = df_plot[df_plot[cond_col] == 'Tumor'][scaled_col]
    g2 = df_plot[df_plot[cond_col] == 'Tumor_PBMC'][scaled_col]

    if len(g1) > 0 and len(g2) > 0:
        _, p_val = mannwhitneyu(g1, g2)

        # Dual significance check (p-value + 5% effect size) to avoid statistical false positives from large single-cell sample sizes
        median_diff = abs(g1.median() - g2.median())
        effect_threshold = 0.05

        if p_val < 0.05 and median_diff >= effect_threshold:
            stars = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*'
        else:
            stars = 'ns'

        ax.plot([0, 1], [1.05, 1.05], lw=1.5, color='black')
        ax.text(0.5, 1.06, stars, ha='center', va='bottom', fontsize=16, fontweight='bold')

    ax.set_title(titles[gep], fontweight='bold', pad=15, fontsize=14)
    ax.set_ylabel("Relative Expression (Min-Max Scaled)" if idx == 0 else "")
    ax.set_xlabel("")
    ax.set_xticklabels(['Organoid\n(Only)', 'Organoid\n(+PBMC)'], fontweight='bold', fontsize=11)
    ax.set_ylim(-0.1, 1.2)
    sns.despine(ax=ax)

fig.suptitle("Fig 6A: Impact of PBMC Co-culture on Pan-GEP Intracellular Programs", fontweight='bold', fontsize=22, y=1.08)
plt.tight_layout()

# Save to disk as a high-resolution vector shell
OUT_PLOT = os.path.join(PANEL_PIC_DIR, "Fig6A_iHOTT_All_GEPs_Response.svg")
fig.savefig(OUT_PLOT, format='svg', bbox_inches='tight', transparent=True)
fig.savefig(OUT_PLOT.replace('.svg', '.png'), format='png', dpi=300, bbox_inches='tight')

print(f"The Fig 6A 1x6 matrix has been regenerated.")
print(f"Output path: {OUT_PLOT}")
