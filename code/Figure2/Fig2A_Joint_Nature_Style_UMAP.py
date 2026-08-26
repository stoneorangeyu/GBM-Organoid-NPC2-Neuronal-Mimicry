# -*- coding: utf-8 -*-
"""
Figure 2A - Sample-level UMAP of patient ecosystems colored by dominant cellular
archetype and shaped by model origin (primary tissue versus derived organoid).

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig2A_Joint_Nature_Style_UMAP.py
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

import scanpy as sc
import matplotlib.lines as mlines
import re
import warnings

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. Paths and joint data loading
# ==============================================================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")
CACHE_DATA_PATH = os.path.join(MANUSCRIPT_DIR, "Fig1_Joint_Processed_Plot_Data.csv")

if not os.path.exists(CACHE_DATA_PATH):
    raise FileNotFoundError("Cache file not found! Be sure to run 04_Build_Joint_Composition_Table.py (preprocessing) first.")

print("[1/3] Loading the joint ecosystem long-format table and performing strict biological entity validation and deduplication...")
df_long = pd.read_csv(CACHE_DATA_PATH)

def get_true_model_group(name):
    n = str(name).lower()
    if 'tis' in n or 'tumor' in n: return 'Primary Tissue'
    elif 'org' in n or 'wk' in n: return 'Organoid'
    else: return 'Other'

df_long['True_Model_Group'] = df_long['sample'].apply(get_true_model_group)
df_clean = df_long[df_long['Model_Group'] == df_long['True_Model_Group']].copy()

def get_pair_id(sample):
    name_str = str(sample)
    match = re.search(r'(.*_(?:tis|org))', name_str, re.IGNORECASE)
    if match: return match.group(1)
    return name_str

df_clean['Pair_ID'] = df_clean['sample'].apply(get_pair_id)

df_agg = df_clean.groupby(['Pair_ID', 'True_Model_Group', 'Cell_Type'])['Fraction'].mean().reset_index()
df_pivot = df_agg.pivot_table(index='Pair_ID', columns='Cell_Type', values='Fraction', aggfunc='mean').fillna(0)

sample_meta = df_agg[['Pair_ID', 'True_Model_Group']].drop_duplicates().set_index('Pair_ID')
df_pivot = df_pivot.join(sample_meta)

X = df_pivot.drop(columns=['True_Model_Group'])
y_group = df_pivot['True_Model_Group']

# ==============================================================================
# 2. Compute the dominant archetype - perfectly aligned to the 11 feature columns
# ==============================================================================
print("[2/3] Performing sample-level PCA and UMAP dimensionality reduction (correcting for the organoid-dominant ecosystem)...")

# Fix: align to the 5 microenvironment components + 6 malignant subtypes actually present in the CSV
all_features = ['Immune', 'Endothelial', 'Fibroblast', 'Neuron', 'Oligodendrocyte',
                'MES1_like', 'MES2_like', 'AC_like', 'OPC_like', 'NPC1_like', 'NPC2_like']
neftel_features = ['MES1_like', 'MES2_like', 'AC_like', 'OPC_like', 'NPC1_like', 'NPC2_like']

dominant_archetype = []
for idx, row in X.iterrows():
    group = y_group.loc[idx]
    if group == 'Organoid':
        # Strip the TME from organoids and determine their final dominant state based on the 6 subtypes within the pure tumor
        dominant_archetype.append(row[neftel_features].idxmax())
    else:
        # Ensure indexing uses only columns that actually exist
        valid_features = [f for f in all_features if f in row.index]
        dominant_archetype.append(row[valid_features].idxmax())

adata_samples = sc.AnnData(X=X.values)
adata_samples.obs_names = X.index
adata_samples.obs['Model_Group'] = y_group.values
adata_samples.obs['Dominant_Archetype'] = dominant_archetype

sc.pp.scale(adata_samples)
sc.tl.pca(adata_samples, svd_solver='arpack')
sc.pp.neighbors(adata_samples, n_neighbors=5, n_pcs=min(10, X.shape[1]-1))
sc.tl.umap(adata_samples, min_dist=0.4, spread=1.5)

# ==============================================================================
# 3. Nature Immunology style rendering
# ==============================================================================
print("[3/3] Applying a top-tier journal figure paradigm to generate the SVG...")

# Fix: color system aligned to Immune
color_map = {
    'Immune': '#A6CEE3',        # red (merged immune)
    'Endothelial': '#B2DF8A',   # blue
    'Fibroblast': '#CAB2D6',    # purple
    'Neuron': '#FDBF6F',        # green
    'Oligodendrocyte': '#B15928',# brown
    'MES1_like': '#E31A1C',     # deep red (hypoxic mesenchymal)
    'MES2_like': '#FB9A99',     # bright red (immune-inflammatory mesenchymal)
    'AC_like': '#FF7F00',       # classic yellow (astrocyte-like)
    'OPC_like': '#6A3D9A',      # green (oligodendrocyte-progenitor-like)
    'NPC1_like': '#1F78B4',     # bright blue (dividing neural progenitor)
    'NPC2_like': '#33A02C'      # deep blue (quiescent developmental neural progenitor)
}

available_features = adata_samples.obs['Dominant_Archetype'].unique().tolist()

fig, ax = plt.subplots(figsize=(10, 7.5))
plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 12})

for origin in ['Primary Tissue', 'Organoid']:
    for arch in all_features:
        idx = (adata_samples.obs['Model_Group'] == origin) & (adata_samples.obs['Dominant_Archetype'] == arch)
        if not any(idx): continue
        color = color_map.get(arch, '#333333')

        if origin == 'Primary Tissue':
            ax.scatter(adata_samples.obsm['X_umap'][idx, 0], adata_samples.obsm['X_umap'][idx, 1],
                       c=color, s=180, marker='o', edgecolors='white', linewidth=0.5, alpha=0.9, zorder=2)
        else:
            ax.scatter(adata_samples.obsm['X_umap'][idx, 0], adata_samples.obsm['X_umap'][idx, 1],
                       c=color, s=350, marker='^', edgecolors='black', linewidth=2.5, alpha=1.0, zorder=3)

ax.set_title("Fig 2A. UMAP Mapping of Patient Ecosystems", fontweight='bold', pad=15, fontsize=16)

ax.set_xlabel("UMAP 1", fontweight='bold', fontsize=13, labelpad=10)
ax.set_ylabel("UMAP 2", fontweight='bold', fontsize=13, labelpad=10)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(1.2)
ax.spines['bottom'].set_linewidth(1.2)

# ==============================================================================
# 4. Build the detailed composite legend
# ==============================================================================
legend_elements = []

legend_elements.append(mlines.Line2D([], [], color='none', marker='', label='Dominant Archetype'))
for arch in available_features:
    legend_elements.append(mlines.Line2D([0], [0], marker='o', color='w',
                                         markerfacecolor=color_map.get(arch, '#333'), markersize=10, label=arch))

legend_elements.append(mlines.Line2D([], [], color='none', marker='', label=' ')) # placeholder

legend_elements.append(mlines.Line2D([], [], color='none', marker='', label='Model Origin'))
legend_elements.append(mlines.Line2D([0], [0], marker='^', color='w', markerfacecolor='#555555',
                                     markeredgecolor='black', markeredgewidth=2, markersize=14, label='Derived Organoid'))
legend_elements.append(mlines.Line2D([0], [0], marker='o', color='w', markerfacecolor='#555555',
                                     markersize=11, label='Human Primary Tissue'))

leg = ax.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=11)
for text in leg.get_texts():
    if text.get_text() in ['Dominant Archetype', 'Model Origin']:
        text.set_fontweight('bold')
        text.set_fontsize(13)

plt.tight_layout()
OUT_UMAP_SVG = os.path.join(PANEL_PIC_DIR, "Fig2_PanelA_Nature_Style_UMAP_Fixed.svg")
plt.savefig(OUT_UMAP_SVG, format='svg', bbox_inches='tight', transparent=True)
print(f"\nUMAP map generation complete!\nSaved at: {OUT_UMAP_SVG}")
