# -*- coding: utf-8 -*-
"""
Figure 4J - Clustered Pearson correlation heatmaps coupling cNMF programs (GEPs)
to malignant Neftel subtypes, computed separately for Primary and Organoid.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig4J_Correlation_Heatmap.py
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Force Matplotlib to export text and lines as plain paths when saving SVG, avoiding uncontrolled stylesheet inheritance
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['backend'] = 'SVG'

# Key directive: tell Matplotlib to export fonts as real text (none) rather than as paths (path)
plt.rcParams['svg.fonttype'] = 'none'

# (Optional: if you frequently export PDF, you can also add this line)
# plt.rcParams['pdf.fonttype'] = 42

import seaborn as sns
import scanpy as sc
from scipy.stats import pearsonr
import warnings

warnings.filterwarnings("ignore")

PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "Cancer_Cell_2022", "CancerCell_2022_Raw")
CNMF_DIR = os.path.join(DATA_DIR, "cnmf_out", "GSE173278_Malignant_cNMF")
PANEL_PIC_DIR = os.path.join(PROJECT_ROOT, "Manuscript", "Panel_Pictures")

df_usage = pd.read_csv(os.path.join(CNMF_DIR, "GSE173278_Malignant_cNMF.usages.k_16.dt_0_1.consensus.txt"), sep='\t', index_col=0)
df_usage.columns = [int(c) for c in df_usage.columns]
adata_all = sc.read_h5ad(os.path.join(DATA_DIR, "GSE173278_Malignant_ALL_GENES.h5ad"))

common_cells = df_usage.index.intersection(adata_all.obs_names)
df_plot = df_usage.loc[common_cells].copy()
df_plot['Model_Group'] = adata_all.obs.loc[common_cells, 'sample'].apply(lambda x: 'Primary' if 'tis' in str(x).lower() else ('Organoid' if 'org' in str(x).lower() else 'Other')).values
df_plot['Neftel_Subtype'] = adata_all.obs.loc[common_cells, 'Neftel_Subtype'].astype(str).str.replace('_like', '')

subtypes = ['MES1', 'MES2', 'AC', 'OPC', 'NPC1', 'NPC2']
df_plot = df_plot[(df_plot['Model_Group'].isin(['Primary', 'Organoid'])) & (df_plot['Neftel_Subtype'].isin(subtypes))]

for st in subtypes:
    df_plot[st] = (df_plot['Neftel_Subtype'] == st).astype(int)

# ==============================================================================
# Compute the correlation matrix and render the transposed heatmap
# ==============================================================================
print("Rendering the transposed GEP clustered heatmap...")
plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 12})
gep_cols = list(range(1, 17))

for model in ['Primary', 'Organoid']:
    sub_df = df_plot[df_plot['Model_Group'] == model]

    corr_mat = pd.DataFrame(index=subtypes, columns=gep_cols, dtype=float)

    for st in subtypes:
        for gep in gep_cols:
            r, _ = pearsonr(sub_df[st], sub_df[gep])
            corr_mat.loc[st, gep] = r

    # Axis flip: put GEP as rows (Y axis) to facilitate functional-module clustering
    corr_mat = corr_mat.T

    # Perform hierarchical clustering on GEPs (rows) only
    g = sns.clustermap(corr_mat, cmap='RdBu_r', center=0, vmin=-0.4, vmax=0.4,
                       row_cluster=True, col_cluster=False,
                       figsize=(7, 10), linewidths=1.5, linecolor='white',
                       cbar_pos=(1.05, 0.2, 0.04, 0.6), cbar_kws={'label': 'Pearson Correlation'})

    # Label optimization
    g.ax_heatmap.set_yticklabels([f"GEP {idx}" for idx in corr_mat.index[g.dendrogram_row.reordered_ind]], rotation=0, fontweight='bold', fontsize=11)
    g.ax_heatmap.set_xticklabels(subtypes, rotation=45, ha='right', fontweight='bold', fontsize=12)
    g.ax_heatmap.set_xlabel("Malignant Subtypes", fontweight='bold', fontsize=14, labelpad=10)
    g.ax_heatmap.set_ylabel("cNMF Programs", fontweight='bold', fontsize=14, labelpad=10)

    g.fig.suptitle(f"Fig 4J: {model} State-to-Subtype Coupling", fontweight='bold', fontsize=18, y=1.05)

    out_j = os.path.join(PANEL_PIC_DIR, f"Fig4J_{model}_Correlation_Clustered.svg")
    g.savefig(out_j, format='svg', bbox_inches='tight', transparent=True)

print(f"Fig 4J (clean clustered heatmap) saved! (Primary and Organoid output separately)")
