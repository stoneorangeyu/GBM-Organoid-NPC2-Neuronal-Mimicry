# -*- coding: utf-8 -*-
"""
Figure 4I - 2.5D trade-off trajectory plot on symlog axes showing paired
primary-to-organoid shifts in GEP 6 vs GEP 2 usage, with GEP 1 encoded by node size.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig4I_Contour_Plot.py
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
import matplotlib.lines as mlines
from matplotlib.ticker import SymmetricalLogLocator, FuncFormatter
import warnings

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. Paths and data loading
# ==============================================================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "Cancer_Cell_2022", "CancerCell_2022_Raw")
CNMF_DIR = os.path.join(DATA_DIR, "cnmf_out", "GSE173278_Malignant_cNMF")
PANEL_PIC_DIR = os.path.join(PROJECT_ROOT, "Manuscript", "Panel_Pictures")
os.makedirs(PANEL_PIC_DIR, exist_ok=True)

df_usage = pd.read_csv(os.path.join(CNMF_DIR, "GSE173278_Malignant_cNMF.usages.k_16.dt_0_1.consensus.txt"), sep='\t', index_col=0)
df_usage.columns = [int(c) for c in df_usage.columns]
adata_all = sc.read_h5ad(os.path.join(DATA_DIR, "GSE173278_Malignant_ALL_GENES.h5ad"))

common_cells = df_usage.index.intersection(adata_all.obs_names)
df_plot = df_usage.loc[common_cells].copy()

# ==============================================================================
# 2. Extract clinical information and pairing relationships
# ==============================================================================
import re
def get_pair_id(sample):
    match = re.search(r'(.*)_(?:tis|org)', str(sample), re.IGNORECASE)
    return match.group(1) if match else str(sample)

df_plot['Sample_ID'] = adata_all.obs.loc[common_cells, 'sample'].apply(get_pair_id).values
df_plot['Model_Group'] = adata_all.obs.loc[common_cells, 'sample'].apply(lambda x: 'Primary' if 'tis' in str(x).lower() else ('Organoid' if 'org' in str(x).lower() else 'Other')).values
df_plot['Neftel_Subtype'] = adata_all.obs.loc[common_cells, 'Neftel_Subtype'].astype(str).str.replace('_like', '')

df_plot = df_plot[df_plot['Model_Group'].isin(['Primary', 'Organoid'])]
subtypes = ['MES1', 'MES2', 'AC', 'OPC', 'NPC1', 'NPC2']
df_plot = df_plot[df_plot['Neftel_Subtype'].isin(subtypes)]

# Extract 3 feature dimensions: GEP 6 (X), GEP 2 (Y), GEP 1 (Size)
agg_df = df_plot.groupby(['Sample_ID', 'Neftel_Subtype', 'Model_Group'])[[1, 2, 6]].mean().reset_index()

# ==============================================================================
# 3. Render the 2.5D evolution plot (introducing Symlog + aggressive denoising aesthetics)
# ==============================================================================
print("Rendering the 2.5D state manifold plot (Symlog engine + denoised layout)...")
plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 13})
fig, ax = plt.subplots(figsize=(11, 9))

color_dict = {'MES1': '#E31A1C', 'MES2': '#FB9A99', 'AC': '#FF7F00', 'OPC': '#6A3D9A', 'NPC1': '#1F78B4', 'NPC2': '#33A02C'}
valid_pairs = agg_df.pivot_table(index=['Sample_ID', 'Neftel_Subtype'], columns='Model_Group', values=[1, 2, 6]).dropna()

# Compute the node area scaling factor (mapping GEP 1)
min_g1 = valid_pairs[1].min().min()
max_g1 = valid_pairs[1].max().max()
def scale_size(val):
    return 50 + 400 * ((val - min_g1) / (max_g1 - min_g1))

for (samp, st), row in valid_pairs.iterrows():
    x_start, y_start = row[6]['Primary'], row[2]['Primary']
    x_end, y_end = row[6]['Organoid'], row[2]['Organoid']

    size_start = scale_size(row[1]['Primary'])
    size_end = scale_size(row[1]['Organoid'])

    # Core denoising strategy: very low opacity (0.25) + thin dashed curved arrows, so they recede into the background as trajectory traces
    ax.annotate('', xy=(x_end, y_end), xytext=(x_start, y_start),
                arrowprops=dict(arrowstyle="->", color=color_dict[st], lw=1.2, alpha=0.25,
                                linestyle='--', connectionstyle="arc3,rad=0.2"))

    # Draw the primary tumor node (white fill represents the initial state, high Z-order ensures it is not covered by the lines)
    ax.scatter(x_start, y_start, s=size_start, color='white', edgecolors=color_dict[st], linewidth=1.5, alpha=0.85, zorder=5)
    # Draw the organoid node (solid fill represents the evolutionary endpoint, with a thin black border for added contrast)
    ax.scatter(x_end, y_end, s=size_end, color=color_dict[st], edgecolors='black', linewidth=0.8, alpha=0.9, zorder=6)

# Enable the Symmetrical Log scale to spread out crowded points
lin_threshold = 0.01
ax.set_xscale('symlog', linthresh=lin_threshold)
ax.set_yscale('symlog', linthresh=lin_threshold)

# Format the tick marks
locator = SymmetricalLogLocator(base=10, linthresh=lin_threshold)
formatter = FuncFormatter(lambda x, pos: f"{x:g}")
ax.xaxis.set_major_locator(locator)
ax.yaxis.set_major_locator(locator)
ax.xaxis.set_major_formatter(formatter)
ax.yaxis.set_major_formatter(formatter)

ax.set_xlabel("GEP 6 (Neurogenesis) Mean Usage (Symlog Scale)", fontweight='bold', fontsize=15)
ax.set_ylabel("GEP 2 (Dev. Signaling) Mean Usage (Symlog Scale)", fontweight='bold', fontsize=15)
ax.set_title("Fig 4I: The 2.5D Trade-off Trajectory\n(Microenvironment Collapse vs. Lineage Compensation)", fontweight='bold', fontsize=18, pad=20)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, linestyle=':', alpha=0.3)

# ==============================================================================
# 4. Composite legend configuration (typos already fixed)
# ==============================================================================
legend_elements = [mlines.Line2D([], [], color='none', label='Subtype Identity (Color)')]
for st in subtypes:
    legend_elements.append(mlines.Line2D([0], [0], marker='s', color='w', markerfacecolor=color_dict[st], markersize=11, label=st))

legend_elements.append(mlines.Line2D([], [], color='none', label=''))
legend_elements.append(mlines.Line2D([], [], color='none', label='Evolution Model (Shape)'))
# White-filled circle represents Primary
legend_elements.append(mlines.Line2D([0], [0], marker='o', color='w', markerfacecolor='w', markeredgecolor='gray', markersize=10, markeredgewidth=1.5, label='In Vivo (Primary)'))
# Solid circle represents Organoid
legend_elements.append(mlines.Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markeredgecolor='black', markersize=10, label='In Vitro (Organoid)'))

legend_elements.append(mlines.Line2D([], [], color='none', label=''))
legend_elements.append(mlines.Line2D([], [], color='none', label='GEP 1: Hypoxia Stress (Size)'))
legend_elements.append(mlines.Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=6, label='Low Stress'))
legend_elements.append(mlines.Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=15, label='High Stress'))

ax.legend(handles=legend_elements, loc='upper right', frameon=True, fontsize=11, bbox_to_anchor=(1.45, 1.0))

plt.tight_layout()
out_i = os.path.join(PANEL_PIC_DIR, "Fig4I_2.5D_Trajectory_Symlog_Clean.svg")
plt.savefig(out_i, format='svg', bbox_inches='tight', transparent=True)
# plt.savefig(out_i.replace('.svg', '.png'), format='png', dpi=300, bbox_inches='tight')

print(f"Done! The 2.5D bubble manifold + Symlog expansion + refined denoised layout saved to: {out_i}")
