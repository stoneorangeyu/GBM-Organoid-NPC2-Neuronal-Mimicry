# -*- coding: utf-8 -*-
"""
Figure 7A-B - Unsupervised hierarchical clustering of all cNMF GEP meta-scores
across the TCGA-GBM cohort (7A) and the core cross-module correlation matrix
for GEPs 1, 2, 6, and 9 (7B).

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig7A_B_All_GEPs_TCGA_Heatmap.py
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from gprofiler import GProfiler
from scipy.stats import pearsonr
import warnings
warnings.filterwarnings("ignore")

plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['backend'] = 'SVG'

# ==============================================================================
# 1. Paths and data loading
# ==============================================================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")
os.makedirs(PANEL_PIC_DIR, exist_ok=True)

TCGA_DIR = os.path.join(PROJECT_ROOT, "data", "TCGA-GBM")
exp_file = os.path.join(TCGA_DIR, "Human__TCGA_GBM__UNC__RNAseq__HiSeq_RNA__01_28_2016__BI__Gene__Firehose_RSEM_log2.cct")
table_s1_path = os.path.join(MANUSCRIPT_DIR, "Table_S1_GEP_Top50_Genes.csv")

print("[1/3] Dynamically extracting all full GEP gene lists from Table S1 and converting to symbols...")
df_genes = pd.read_csv(table_s1_path)
gep_cols = [col for col in df_genes.columns if col.startswith('GEP_')]

gp_translator = GProfiler(return_dataframe=True)
gep_genes_dict = {}

for col in gep_cols:
    pure_idx = int(col.split('_')[1])
    ensg_ids = [str(g).strip().split('.')[0] for g in df_genes[col].dropna() if str(g).strip() != 'nan']
    if not ensg_ids: continue

    try:
        conversion = gp_translator.convert(organism='hsapiens', query=ensg_ids, target_namespace='HGNC')
        valid_symbols = conversion['name'].dropna().str.upper().tolist()
        gep_genes_dict[pure_idx] = list(set(valid_symbols))
    except:
        gep_genes_dict[pure_idx] = list(set([g.upper() for g in ensg_ids]))

# ==============================================================================
# 2. Read the TCGA matrix and compute higher-order scores
# ==============================================================================
print("[2/3] Loading and cleaning the TCGA-GBM expression matrix...")
df_exp = pd.read_csv(exp_file, sep='\t', index_col=0)
df_exp.index = [str(idx).split('|')[0].strip().upper() for idx in df_exp.index]
df_exp = df_exp[~df_exp.index.duplicated()].groupby(df_exp.columns.str[:12].str.replace('.', '-').str.upper(), axis=1).mean()
df_exp = df_exp.apply(pd.to_numeric, errors='coerce').fillna(0)

# Perform cross-sample Z-score normalization
df_exp_z = (df_exp - df_exp.mean(axis=1).values.reshape(-1, 1)) / (df_exp.std(axis=1).values.reshape(-1, 1) + 1e-6)

df_scores = pd.DataFrame(index=df_exp_z.columns)
for gep_idx, genes in gep_genes_dict.items():
    valid = [g for g in genes if g in df_exp_z.index]
    if valid:
        df_scores[f'GEP {gep_idx}'] = df_exp_z.loc[valid].mean(axis=0)

# ==============================================================================
# 3. Render the hierarchical clustering heatmap (Fig 7A - full panoramic version)
# ==============================================================================
print("[3/3] Rendering Fig 7A: full GEP landscape with hierarchical clustering dendrogram...")

plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 11})

g = sns.clustermap(
    df_scores.T,
    method='ward',
    cmap='coolwarm',
    vmin=-1.2, vmax=1.2,
    figsize=(14, 8),
    xticklabels=False,
    yticklabels=True,
    dendrogram_ratio=(0.1, 0.2),
    cbar_pos=(0.02, 0.8, 0.03, 0.18),
    cbar_kws={"label": "Meta-Score (Z-scaled)"}
)

g.fig.suptitle("Fig 7A. Unsupervised Hierarchical Clustering of GEPs Across TCGA-GBM Cohort",
               fontweight='bold', fontsize=18, y=1.05)
g.ax_heatmap.set_xlabel(f"TCGA-GBM Patients (n={df_scores.shape[0]})", fontweight='bold', fontsize=14, labelpad=10)
g.ax_heatmap.set_ylabel("cNMF Modules (All GEPs)", fontweight='bold', fontsize=14)

g.gs.update(bottom=0.1, top=0.9)

out_svg_7A = os.path.join(PANEL_PIC_DIR, "Fig7A_All_GEPs_TCGA_Clustermap.svg")
g.savefig(out_svg_7A, format='svg', bbox_inches='tight', transparent=True)
g.savefig(out_svg_7A.replace('.svg', '.png'), format='png', dpi=300, bbox_inches='tight')
print(f"Fig 7A (full version with clustering tree) complete. Output at: {out_svg_7A}")

# ==============================================================================
# 4. Render the co-resonance matrix (Fig 7B - core 4-module condensed version)
# ==============================================================================
print("Rendering Fig 7B: co-resonance matrix of the core GEPs (1, 2, 6, 9)...")

# Core logic update: filter to the 4 GEPs most central to the manuscript narrative
target_geps = ['GEP 1', 'GEP 2', 'GEP 6', 'GEP 9']
cols = [c for c in target_geps if c in df_scores.columns]
df_plot = df_scores[cols]

corr_matrix = pd.DataFrame(index=cols, columns=cols, dtype=float)
pval_matrix = pd.DataFrame(index=cols, columns=cols, dtype=float)

for i in cols:
    for j in cols:
        r, p = pearsonr(df_plot[i], df_plot[j])
        corr_matrix.loc[i, j] = r
        pval_matrix.loc[i, j] = p

# Add scientific alias mapping to make the figure more readable
labels_mapping = {
    'GEP 1': 'GEP 1\n(Hypoxia)',
    'GEP 2': 'GEP 2\n(Dev. Signaling)',
    'GEP 6': 'GEP 6\n(Neurogenesis)',
    'GEP 9': 'GEP 9\n(Synaptic Trans.)'
}
corr_matrix.rename(index=labels_mapping, columns=labels_mapping, inplace=True)
pval_matrix.rename(index=labels_mapping, columns=labels_mapping, inplace=True)
display_cols = corr_matrix.columns

annot_labels = np.empty_like(corr_matrix, dtype=object)
for i in range(len(display_cols)):
    for j in range(len(display_cols)):
        r_val = corr_matrix.iloc[i, j]
        p_val = pval_matrix.iloc[i, j]
        stars = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else 'ns'
        if i == j:
            annot_labels[i, j] = f"{r_val:.1f}"
        else:
            annot_labels[i, j] = f"{r_val:.2f}\n{stars}"

# Set the canvas to a more compact, publication-ready size
fig_7B, ax_7B = plt.subplots(figsize=(7, 6))
plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 11})

sns.heatmap(corr_matrix, annot=annot_labels, fmt="", cmap='RdBu_r', vmin=-0.6, vmax=0.6,
            linewidths=1.5, square=True, cbar_kws={"shrink": 0.8, "label": "Pearson r"}, ax=ax_7B)

ax_7B.set_title("Fig 7B. Core Cross-Module Resonance Network in Patient Cohort", fontweight='bold', fontsize=14, pad=15)
plt.tight_layout()

out_svg_7B = os.path.join(PANEL_PIC_DIR, "Fig7B_Core_GEPs_Resonance_Matrix.svg")
fig_7B.savefig(out_svg_7B, format='svg', bbox_inches='tight', transparent=True)
fig_7B.savefig(out_svg_7B.replace('.svg', '.png'), format='png', dpi=300, bbox_inches='tight')
print(f"Fig 7B core correlation matrix complete. Archived at: {out_svg_7B}")
