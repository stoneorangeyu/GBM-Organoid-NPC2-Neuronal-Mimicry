# -*- coding: utf-8 -*-
"""
Figure 5A - Subtype-specific paired evolution of GEP usage across primary tissue,
organoid (3D), and cell line (2D) models.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig5A_3Way_Gradient.py
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Force Matplotlib to export text and lines as pure paths in SVG, avoiding uncontrolled stylesheet inheritance
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['backend'] = 'SVG'

# Key directive: instruct Matplotlib to export fonts as real text (none) rather than paths (path)
plt.rcParams['svg.fonttype'] = 'none'

# (Optional: if you frequently export PDFs, you can also add this line)
# plt.rcParams['pdf.fonttype'] = 42

import seaborn as sns
import scanpy as sc
from scipy.stats import wilcoxon
import re
import matplotlib.lines as mlines
import warnings

warnings.filterwarnings('ignore')

# ==========================================
# 1. Paths and data loading (fix: switch to h5ad to extract real subtype information)
# ==========================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "Cancer_Cell_2022", "CancerCell_2022_Raw")
CNMF_DIR = os.path.join(DATA_DIR, "cnmf_out", "GSE173278_Malignant_cNMF")
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")

k_val = 16
run_name = "GSE173278_Malignant_cNMF"
usage_file = os.path.join(CNMF_DIR, f"{run_name}.usages.k_{k_val}.dt_0_1.consensus.txt")
h5ad_all_file = os.path.join(DATA_DIR, "GSE173278_Malignant_ALL_GENES.h5ad")

if not os.path.exists(usage_file) or not os.path.exists(h5ad_all_file):
    raise FileNotFoundError("Required files not found, please check the paths.")

print("Loading cNMF usage matrix and H5AD annotations...")
df_usage = pd.read_csv(usage_file, sep='\t', index_col=0)
df_usage.columns = [int(c) for c in df_usage.columns]
adata_all = sc.read_h5ad(h5ad_all_file)

# ==========================================
# 2. L1 normalization and data merging
# ==========================================
gep_cols = [i for i in range(1, k_val + 1)]
df_usage = df_usage[gep_cols].copy()
df_usage = df_usage.loc[df_usage.sum(axis=1) > 0]
df_usage_norm = df_usage.div(df_usage.sum(axis=1), axis=0)

common_cells = df_usage_norm.index.intersection(adata_all.obs_names)
df_merged = df_usage_norm.loc[common_cells].copy()
df_merged['sample'] = adata_all.obs.loc[common_cells, 'sample'].values
df_merged['Neftel_Subtype'] = adata_all.obs.loc[common_cells, 'Neftel_Subtype'].values

# ==========================================
# 3. Build high-resolution pseudo-bulk (patient + subtype)
# ==========================================
def extract_model_type(sample_str):
    s = str(sample_str).lower()
    if 'tis' in s or 'tumor' in s: return 'Primary Tissue'
    elif 'org' in s or 'wk' in s: return 'Organoid (3D)'
    elif 'btic' in s or 'cell' in s or 'line' in s: return 'Cell Line (2D)'
    return 'Other'

def get_patient_id(sample_str):
    match = re.search(r'(.*)_(?:tis|org|btic|cell|line)', str(sample_str), re.IGNORECASE)
    return match.group(1) if match else str(sample_str)

df_merged['Model_Type'] = df_merged['sample'].apply(extract_model_type)
df_merged['Patient_ID'] = df_merged['sample'].apply(get_patient_id)
df_merged['Neftel_Subtype'] = df_merged['Neftel_Subtype'].astype(str).str.replace('_like', '')

origins = ['Primary Tissue', 'Organoid (3D)', 'Cell Line (2D)']
subtypes = ['MES1', 'MES2', 'AC', 'OPC', 'NPC1', 'NPC2']

df_plot = df_merged[(df_merged['Model_Type'].isin(origins)) & (df_merged['Neftel_Subtype'].isin(subtypes))]

# Core aggregation: aggregate GEP usage by patient and specific subtype
agg_df = df_plot.groupby(['Patient_ID', 'Model_Type', 'Neftel_Subtype'])[gep_cols].mean().reset_index()

# ==========================================
# 4. Plotting engine: subtype-specific micro-offset paired plot
# ==========================================
print("Rendering the subtype-level paired evolution line plot...")
plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 13})

geps_to_plot = [
    (1, 'GEP 1: Hypoxia Artifact\n(3D Diffusion Limit)'),
    (2, 'GEP 2: Dev. Signaling\n(Microenvironmental Loss)'),
    (6, 'GEP 6: Neurogenesis\n(Lineage Trade-off)'),
    (9, 'GEP 9: Synaptic Trans.\n(Missing Niche)')
]

fig, axes = plt.subplots(1, 4, figsize=(26, 7))
color_dict = {'MES1': '#E31A1C', 'MES2': '#FB9A99', 'AC': '#FF7F00', 'OPC': '#6A3D9A', 'NPC1': '#1F78B4', 'NPC2': '#33A02C'}

# Set a small offset (dodge) for each subtype next to the main X-axis tick
offsets = {'MES1': -0.25, 'MES2': -0.15, 'AC': -0.05, 'OPC': 0.05, 'NPC1': 0.15, 'NPC2': 0.25}

def draw_subtype_stars(ax, x1, x2, y, p, color):
    """Draw subtype-colored asterisks without a connecting line to keep the figure uncluttered"""
    stars = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
    if stars:
        ax.text((x1+x2)/2, y, stars, ha='center', va='bottom', color=color, fontweight='bold', fontsize=16)

for idx, (gep, title) in enumerate(geps_to_plot):
    ax = axes[idx]

    patients = agg_df['Patient_ID'].unique()

    # Record the maximum Y value of this plot for placing asterisks
    y_max = agg_df[gep].max()
    y_span = y_max - agg_df[gep].min()

    # Core loop: draw each subtype separately
    for st in subtypes:
        # 1. Extract data for the current subtype and draw paired connecting lines
        st_data = agg_df[agg_df['Neftel_Subtype'] == st]

        for p in patients:
            p_df = st_data[st_data['Patient_ID'] == p].set_index('Model_Type')
            for i in range(len(origins)-1):
                m1, m2 = origins[i], origins[i+1]
                if m1 in p_df.index and m2 in p_df.index and not pd.isna(p_df.loc[m1, gep]) and not pd.isna(p_df.loc[m2, gep]):
                    x1 = i + offsets[st]
                    x2 = i+1 + offsets[st]

                    # Draw a thin line and semi-transparent small bubbles
                    ax.plot([x1, x2], [p_df.loc[m1, gep], p_df.loc[m2, gep]], color=color_dict[st], alpha=0.35, linewidth=1.5)
                    ax.scatter([x1, x2], [p_df.loc[m1, gep], p_df.loc[m2, gep]], color=color_dict[st], s=35, alpha=0.8, edgecolors='white', linewidth=0.5)

        # 2. Run a strict statistical test for the current subtype and mark same-colored asterisks
        star_y1 = y_max + y_span * (0.05 + 0.04 * list(offsets.keys()).index(st))
        star_y2 = y_max + y_span * (0.35 + 0.04 * list(offsets.keys()).index(st))

        # Paired test: Primary vs Organoid
        pairs1 = st_data.pivot_table(index='Patient_ID', columns='Model_Type', values=gep).dropna(subset=['Primary Tissue', 'Organoid (3D)'])
        if len(pairs1) >= 3:
            _, p1 = wilcoxon(pairs1['Primary Tissue'], pairs1['Organoid (3D)'])
            draw_subtype_stars(ax, 0 + offsets[st], 1 + offsets[st], star_y1, p1, color_dict[st])

        # Paired test: Organoid vs Cell Line
        pairs2 = st_data.pivot_table(index='Patient_ID', columns='Model_Type', values=gep).dropna(subset=['Organoid (3D)', 'Cell Line (2D)'])
        if len(pairs2) >= 3:
            _, p2 = wilcoxon(pairs2['Organoid (3D)'], pairs2['Cell Line (2D)'])
            draw_subtype_stars(ax, 1 + offsets[st], 2 + offsets[st], star_y1, p2, color_dict[st])

        # Long-range paired test: Primary vs Cell Line
        pairs3 = st_data.pivot_table(index='Patient_ID', columns='Model_Type', values=gep).dropna(subset=['Primary Tissue', 'Cell Line (2D)'])
        if len(pairs3) >= 3:
            _, p3 = wilcoxon(pairs3['Primary Tissue'], pairs3['Cell Line (2D)'])
            draw_subtype_stars(ax, 0 + offsets[st], 2 + offsets[st], star_y2, p3, color_dict[st])

    # Draw background guide lines and beautify the axes
    for i in range(len(origins)):
        ax.axvline(x=i, color='gray', linestyle='--', alpha=0.2, zorder=0)

    ax.set_xticks(range(len(origins)))
    ax.set_xticklabels(['Primary\nTissue', 'Organoid\n(3D)', 'Cell Line\n(2D)'], fontweight='bold', fontsize=12)
    ax.set_title(title, fontweight='bold', fontsize=16, pad=15)
    ax.set_ylabel('Mean Usage Score (by Subtype)' if idx == 0 else '', fontweight='bold')

    ax.set_ylim(bottom=-0.05*y_span, top=y_max + y_span*0.65)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

# Custom master legend
legend_elements = [mlines.Line2D([], [], color='none', label='Subtype Trajectories & Significance (*p<0.05, **p<0.01)')]
for st in subtypes:
    legend_elements.append(mlines.Line2D([0], [0], marker='o', color='w', markerfacecolor=color_dict[st], markersize=10, label=st))
axes[3].legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.05, 1), frameon=False, fontsize=11)

plt.tight_layout()
OUT_PLOT = os.path.join(PANEL_PIC_DIR, "Fig5A_Subtype_Specific_Paired_Evolution.svg")
plt.savefig(OUT_PLOT, format='svg', bbox_inches='tight', transparent=True)
print(f"Done. Fig 5A (subtype-resolved paired evolution plot) has been generated: {OUT_PLOT}")
