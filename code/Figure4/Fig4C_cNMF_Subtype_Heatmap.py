# -*- coding: utf-8 -*-
"""
Figure 4C - Heatmap of cNMF program core-gene expression across cells, ordered
by model origin, Neftel subtype, and dominant program, with side annotation bars.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig4C_cNMF_Subtype_Heatmap.py
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Force Matplotlib to export text and lines as pure paths when saving SVG, avoiding uncontrollable stylesheet inheritance
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['backend'] = 'SVG'

# Key directive: instruct Matplotlib to export fonts as real text (none) rather than paths (path)
plt.rcParams['svg.fonttype'] = 'none'

# (Optional: if you frequently export PDFs, you can also add this line)
# plt.rcParams['pdf.fonttype'] = 42

import seaborn as sns
import scanpy as sc
import scipy.sparse
import matplotlib.lines as mlines
import warnings

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. Path and data configuration
# ==============================================================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "Cancer_Cell_2022", "CancerCell_2022_Raw")
CNMF_DIR = os.path.join(DATA_DIR, "cnmf_out", "GSE173278_Malignant_cNMF")
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")
os.makedirs(PANEL_PIC_DIR, exist_ok=True)

k_val = 16
run_name = "GSE173278_Malignant_cNMF"
usage_file = os.path.join(CNMF_DIR, f"{run_name}.usages.k_{k_val}.dt_0_1.consensus.txt")
spectra_file = os.path.join(CNMF_DIR, f"{run_name}.gene_spectra_score.k_{k_val}.dt_0_1.txt")
h5ad_file = os.path.join(DATA_DIR, "GSE173278_Malignant_HVG_Raw.h5ad")

# Borrow the subtype labels from the all-genes matrix
h5ad_all_file = os.path.join(DATA_DIR, "GSE173278_Malignant_ALL_GENES.h5ad")

# ==============================================================================
# 2. Data loading and cross-matrix label mapping
# ==============================================================================
print("[1/4] Loading the cNMF matrices and performing cross-matrix label mapping...")
df_usage = pd.read_csv(usage_file, sep='\t', index_col=0)
df_spectra = pd.read_csv(spectra_file, sep='\t', index_col=0)
adata = sc.read_h5ad(h5ad_file)

def map_group(x):
    x = str(x).lower()
    if 'tis' in x: return 'Primary Tissue'
    elif 'org' in x: return 'Organoid'
    else: return 'Other'

adata.obs['Model_Group'] = adata.obs['sample'].apply(map_group)

if os.path.exists(h5ad_all_file):
    adata_all = sc.read_h5ad(h5ad_all_file)
    if 'Neftel_Subtype' in adata_all.obs.columns:
        adata.obs['Neftel_Subtype'] = adata_all.obs.loc[adata.obs_names, 'Neftel_Subtype'].astype(str).str.replace('_like', '')
    else:
        raise ValueError("The 'Neftel_Subtype' column was not found in the global matrix; please check that the Fig 1 script ran completely.")
else:
    raise FileNotFoundError("Could not find the all-genes matrix file; unable to borrow subtype labels.")

adata = adata[adata.obs['Model_Group'].isin(['Primary Tissue', 'Organoid'])].copy()

if adata.X.max() > 100:
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

df_usage_valid = df_usage.loc[adata.obs_names].copy()
adata.obs['Max_GEP'] = df_usage_valid.idxmax(axis=1).astype(int)

# ==============================================================================
# 3. Axis reconstruction: horizontal gene array and three-level vertical cell sorting
# ==============================================================================
print("[2/4] Performing three-level precise sorting by [model -> subtype -> GEP]...")

# --- Horizontal-axis gene arrangement (extract the top 10 strongest representative genes) ---
top_n = 10
ordered_genes = []
gep_boundaries = [0]
gep_labels_x = []

all_geps = sorted([int(x) for x in df_spectra.index])
for g in all_geps:
    top_genes = df_spectra.loc[g].sort_values(ascending=False).head(top_n).index.tolist()
    valid_top = [gene for gene in top_genes if gene in adata.var_names]

    ordered_genes.extend(valid_top)
    gep_boundaries.append(len(ordered_genes))
    gep_labels_x.append(gep_boundaries[-2] + len(valid_top) / 2)

# --- Vertical-axis cell arrangement ---
meta_df = adata.obs[['Model_Group', 'Neftel_Subtype', 'Max_GEP']].copy()

meta_df['Model_Group'] = pd.Categorical(meta_df['Model_Group'], categories=['Primary Tissue', 'Organoid'], ordered=True)
meta_df['Neftel_Subtype'] = pd.Categorical(meta_df['Neftel_Subtype'], categories=['MES1', 'MES2', 'AC', 'OPC', 'NPC1', 'NPC2'], ordered=True)

meta_df = meta_df.sort_values(['Model_Group', 'Neftel_Subtype', 'Max_GEP'])
ordered_cells = meta_df.index.tolist()

split_model = []
current_model = meta_df.iloc[0]['Model_Group']
for i in range(1, len(meta_df)):
    if meta_df.iloc[i]['Model_Group'] != current_model:
        split_model.append(i)
        current_model = meta_df.iloc[i]['Model_Group']

split_subtype = []
current_subtype = meta_df.iloc[0]['Neftel_Subtype']
for i in range(1, len(meta_df)):
    if meta_df.iloc[i]['Neftel_Subtype'] != current_subtype:
        split_subtype.append(i)
        current_subtype = meta_df.iloc[i]['Neftel_Subtype']

# ==============================================================================
# 4. Build the multidimensional matrix and side annotation color bars
# ==============================================================================
print("[3/4] Extracting the data and performing Z-score standardization...")
exp_matrix = adata[ordered_cells, ordered_genes].X
if scipy.sparse.issparse(exp_matrix):
    exp_matrix = exp_matrix.toarray()

df_plot = pd.DataFrame(exp_matrix, index=ordered_cells, columns=ordered_genes)
df_plot_scaled = (df_plot - df_plot.mean(axis=0)) / df_plot.std(axis=0)
df_plot_scaled = np.clip(df_plot_scaled, -2, 2)

color_model = {'Primary Tissue': '#365ba4', 'Organoid': '#f28a30'}
color_subtype = {'MES1': '#E31A1C', 'MES2': '#FB9A99', 'AC': '#FF7F00', 'OPC': '#6A3D9A', 'NPC1': '#1F78B4', 'NPC2': '#33A02C'}

row_colors_df = pd.DataFrame({
    'Origin': meta_df['Model_Group'].map(color_model),
    'Subtype': meta_df['Neftel_Subtype'].map(color_subtype)
})

# ==============================================================================
# 5. Seaborn mixed rendering (crash-resistant architecture)
# ==============================================================================
print("[4/4] Rapidly rendering the panoramic ecology heatmap with embedded dual annotation bars (rasterized, crash-resistant version)...")
plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 12})

# Core adjustment: switch to a unified classic red-blue gradient palette RdYlBu_r, and lock the Z-score zero point!
g = sns.clustermap(df_plot_scaled, cmap='RdYlBu_r', center=0, row_colors=row_colors_df,
                   row_cluster=False, col_cluster=False,
                   xticklabels=False, yticklabels=False,
                   figsize=(18, 12),
                   cbar_pos=(0.90, 0.25, 0.015, 0.4),
                   colors_ratio=0.035,
                   cbar_kws={'label': 'Z-scored Expression'})

# Core crash-prevention step: force rasterization of the heatmap grid and the side color bars!
for collection in g.ax_heatmap.collections:
    collection.set_rasterized(True)
for collection in g.ax_row_colors.collections:
    collection.set_rasterized(True)

# Draw the dividing lines (kept as vectors)
for b in gep_boundaries[1:-1]:
    g.ax_heatmap.axvline(x=b, color='white', linestyle='-', linewidth=0.8, alpha=0.5)

for y in split_subtype:
    g.ax_heatmap.axhline(y=y, color='white', linestyle='--', linewidth=0.8, alpha=0.6)

for y in split_model:
    g.ax_heatmap.axhline(y=y, color='red', linestyle='-', linewidth=3.5)
    g.ax_row_colors.axhline(y=y, color='black', linestyle='-', linewidth=3.5)

# Annotations and legend (kept as vectors, easy to edit in Inkscape)
g.ax_heatmap.set_xticks(gep_labels_x)
g.ax_heatmap.set_xticklabels([f"G{g}" for g in all_geps], rotation=0, fontweight='bold', fontsize=11)
g.ax_heatmap.set_xlabel("cNMF Program Core Genes (Top 10 / Program)", fontweight='bold', fontsize=14, labelpad=15)

legend_elements = [mlines.Line2D([], [], color='none', label='Model Origin')]
for k, v in color_model.items():
    legend_elements.append(mlines.Line2D([0], [0], marker='s', color='w', markerfacecolor=v, markersize=12, label=k))

legend_elements.append(mlines.Line2D([], [], color='none', label=''))
legend_elements.append(mlines.Line2D([], [], color='none', label='Malignant Subtype'))
for k, v in color_subtype.items():
    legend_elements.append(mlines.Line2D([0], [0], marker='s', color='w', markerfacecolor=v, markersize=12, label=k))

leg = g.ax_heatmap.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.02, 1), frameon=False, fontsize=12)
for text in leg.get_texts():
    if text.get_text() in ['Model Origin', 'Malignant Subtype']:
        text.set_fontweight('bold')
        text.set_fontsize(13)

g.fig.suptitle("Fig 4C. Transcriptomic Landscape of Organoid Convergence across Malignant Subtypes",
               fontweight='bold', fontsize=18, y=1.02)

OUT_HEATMAP = os.path.join(PANEL_PIC_DIR, "Fig4C_cNMF_Subtype_Heatmap_Rasterized.svg")

# Fast save: SVG shell + 300 DPI compressed pixel scatter
g.savefig(OUT_HEATMAP, format='svg', bbox_inches='tight', transparent=True, dpi=300)
plt.close()

print(f"\nFigure 4C with the unified color scheme has finished rendering! (RdYlBu_r gradient + zero-point alignment)")
print(f"Vector file saved at: {OUT_HEATMAP}")
