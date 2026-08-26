# -*- coding: utf-8 -*-
"""
Figure 2B/2C - Hierarchical clustering heatmap of high-resolution sample
ecosystems (2B) and a complete symmetric cosine-similarity clustermap of all
samples (2C), annotated by model origin.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig2BC_Joint_Clustering_Similarity.py
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Force Matplotlib to export text and lines as plain paths when writing SVG, avoiding uncontrollable stylesheet inheritance
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['backend'] = 'SVG'

# Key directive: instruct Matplotlib to export fonts as real text (none) rather than paths (path)
plt.rcParams['svg.fonttype'] = 'none'

# (Optional: if you frequently export PDFs, you can also add this line)
# plt.rcParams['pdf.fonttype'] = 42

import seaborn as sns
import scanpy as sc
from sklearn.metrics.pairwise import cosine_similarity
import re
import warnings

warnings.filterwarnings("ignore")

PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")
CACHE_DATA_PATH = os.path.join(MANUSCRIPT_DIR, "Fig1_Joint_Processed_Plot_Data.csv")

print("Loading joint data and performing final cleaning...")
df_long = pd.read_csv(CACHE_DATA_PATH)

def get_true_model_group(name):
    n = str(name).lower()
    if 'tis' in n or 'tumor' in n: return 'Primary Tissue'
    elif 'org' in n or 'wk' in n: return 'Organoid'
    else: return 'Other'

df_long['True_Model_Group'] = df_long['sample'].apply(get_true_model_group)
df_clean = df_long[df_long['Model_Group'] == df_long['True_Model_Group']].copy()

def clean_sample_name(name):
    name_str = str(name)
    match = re.search(r'(.*_(?:tis|org))', name_str, re.IGNORECASE)
    if match: return match.group(1)
    return name_str

df_clean['sample_clean'] = df_clean['sample'].apply(clean_sample_name)

df_agg = df_clean.groupby(['sample_clean', 'True_Model_Group', 'Cell_Type'])['Fraction'].mean().reset_index()
# The pivot_table here automatically expands all 12 components as the feature dimensions for clustering
df_pivot = df_agg.pivot_table(index='sample_clean', columns='Cell_Type', values='Fraction', aggfunc='mean').fillna(0)

sample_meta = df_agg[['sample_clean', 'True_Model_Group']].drop_duplicates().set_index('sample_clean')
df_pivot = df_pivot.join(sample_meta)

df_pivot = df_pivot[df_pivot['True_Model_Group'].isin(['Primary Tissue', 'Organoid'])]
df_pivot = df_pivot[~df_pivot.index.str.contains('cell', case=False)]

X = df_pivot.drop(columns=['True_Model_Group'])
y_group = df_pivot['True_Model_Group']

color_dict = {'Primary Tissue': '#365ba4', 'Organoid': '#f28a30'}
row_colors = y_group.map(color_dict)

# ==============================================================================
# Panel B: Hierarchical Clustermap (12D feature space)
# ==============================================================================
print("Drawing the hierarchical clustering heatmap across the 12 microenvironment and malignant subtype dimensions...")
plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 12})
z_matrix = (X - X.mean()) / (X.std() + 1e-9)

g = sns.clustermap(z_matrix, cmap="RdYlBu_r", row_colors=row_colors, figsize=(5, 14), linewidths=0, center=0, yticklabels=True)
g.ax_heatmap.set_ylabel("")
g.fig.suptitle("Fig 2B: Hierarchical Clustering of High-Res Ecosystems", fontweight='bold', y=1.02, fontsize=16)

OUT_F = os.path.join(PANEL_PIC_DIR, "Fig2_PanelB_Joint_Clustermap.svg")
g.savefig(OUT_F, format='svg', bbox_inches='tight', transparent=True)

# ==============================================================================
# Panel C: Full symmetric cross matrix (Organoid vs Primary) -> full version + dendrogram + color bars
# ==============================================================================
print("Building the complete symmetric ecosystem cosine-similarity matrix with dendrograms...")
# 1. Compute the full similarity matrix
sim_matrix = cosine_similarity(X.values)
sim_df = pd.DataFrame(sim_matrix, index=X.index, columns=X.index)

# 2. Apply the color dictionary to both rows and columns to label Primary and Organoid
# This not only distinguishes the groups but also spares us from drawing crosshair black lines
color_dict = {'Primary Tissue': '#365ba4', 'Organoid': '#f28a30'}
y_colors = y_group.map(color_dict)

# 3. Set up the canvas parameters dedicated to the clustering heatmap
plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 10})

# 4. Invoke the ultimate-form clustermap
g_sym = sns.clustermap(sim_df,
                       cmap="RdYlBu_r",
                       row_colors=y_colors,     # left-side color bar
                       col_colors=y_colors,     # top color bar
                       figsize=(16, 16),        # canvas size, kept a perfect square
                       linewidths=0,
                       center=0.5,              # since cosine similarity is between 0 and 1, set 0.5 as the center color
                       vmin=0, vmax=1,
                       yticklabels=True,        # force display of all row names
                       xticklabels=False,       # column names are too crowded; turn them off for a cleaner look
                       cbar_pos=(1.05, 0.2, 0.03, 0.4)) # move the legend to the right, centered and slightly lower

# 5. Clean up the axes and add the title
g_sym.ax_heatmap.set_ylabel("")
g_sym.ax_heatmap.set_xlabel("")

# Keep the sample names on the right horizontal, with a slightly smaller font to prevent overlap
g_sym.ax_heatmap.tick_params(axis='y', labelsize=8, rotation=0)

g_sym.fig.suptitle("Fig 2C: Complete High-Resolution Ecosystem Cosine Similarity Matrix",
                   fontweight='bold', y=1.02, fontsize=20)

plt.tight_layout()
OUT_G_FULL = os.path.join(PANEL_PIC_DIR, "Fig2_PanelC_Full_Symmetric_Clustermap.svg")
g_sym.savefig(OUT_G_FULL, format='svg', bbox_inches='tight', transparent=True)

print(f"Complete clustered cosine network computation finished!\n2C (full version) path: {OUT_G_FULL}")
print(f"12D high-resolution cosine network computation finished!\n2B path: {OUT_F}\n2C path: {OUT_G_FULL}")
