# -*- coding: utf-8 -*-
"""
Figure 4E - 4x4 matrix of boxplots showing usage of all 16 cNMF programs across
Neftel subtypes, split by model origin (primary tissue vs organoid).

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig4E_All_GEPs_Subtype_Boxplot.py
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
h5ad_all_file = os.path.join(DATA_DIR, "GSE173278_Malignant_ALL_GENES.h5ad")

if not os.path.exists(usage_file) or not os.path.exists(h5ad_all_file):
    raise FileNotFoundError("Could not find the required files; please check the paths.")

# ==============================================================================
# 2. Loading and cleaning
# ==============================================================================
print("[1/3] Loading the cNMF usage matrix and the H5AD...")
df_usage = pd.read_csv(usage_file, sep='\t', index_col=0)
df_usage.columns = [int(c) for c in df_usage.columns]
adata_all = sc.read_h5ad(h5ad_all_file)

common_cells = df_usage.index.intersection(adata_all.obs_names)
df_usage = df_usage.loc[common_cells]

def map_group(x):
    x = str(x).lower()
    return 'Primary Tissue' if 'tis' in x else ('Organoid' if 'org' in x else 'Other')

df_plot = df_usage.copy()
df_plot['Model_Group'] = adata_all.obs.loc[common_cells, 'sample'].apply(map_group).values
df_plot['Neftel_Subtype'] = adata_all.obs.loc[common_cells, 'Neftel_Subtype'].astype(str).str.replace('_like', '')

df_plot = df_plot[df_plot['Model_Group'].isin(['Primary Tissue', 'Organoid'])]

# Extract the 6 subtypes
subtypes = ['MES1', 'MES2', 'AC', 'OPC', 'NPC1', 'NPC2']
df_plot = df_plot[df_plot['Neftel_Subtype'].isin(subtypes)]

# ==============================================================================
# 3. Render the 4x4 panoramic matrix of boxplots
# ==============================================================================
print("[2/3] Rendering the 4x4 panoramic exploration atlas of the 16 GEPs...")

# Extract all 16 GEPs
target_geps = list(range(1, k_val + 1))

plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 11})

# Build a 4-row x 4-column matrix (overall size 20x16 to avoid vertical crowding)
nrows, ncols = 4, 4
fig, axes = plt.subplots(nrows, ncols, figsize=(20, 16))
axes = axes.flatten()

color_dict = {'Primary Tissue': '#365ba4', 'Organoid': '#f28a30'}

for idx, gep in enumerate(target_geps):
    ax_bot = axes[idx]

    sns.boxplot(data=df_plot, x='Neftel_Subtype', y=gep, hue='Model_Group',
                hue_order=['Primary Tissue', 'Organoid'],
                palette=color_dict, order=subtypes, ax=ax_bot,
                showfliers=False, linewidth=1.2, width=0.6)

    ax_bot.set_title(f"GEP {gep}", fontweight='bold', fontsize=14, pad=10)
    ax_bot.set_xlabel("")

    # Show the Y-axis label only on the leftmost column to avoid a cluttered layout
    if idx % ncols == 0:
        ax_bot.set_ylabel("Absolute Usage Score", fontweight='bold')
    else:
        ax_bot.set_ylabel("")

    ax_bot.set_xticklabels(subtypes, fontweight='bold', fontsize=10, rotation=45)

    ax_bot.spines['top'].set_visible(False)
    ax_bot.spines['right'].set_visible(False)
    ax_bot.spines['left'].set_linewidth(1.2)
    ax_bot.spines['bottom'].set_linewidth(1.2)

    # Keep the legend only on the first plot
    if idx == 0:
        ax_bot.legend(loc='upper right', frameon=False, fontsize=10)
    else:
        if ax_bot.get_legend() is not None:
            ax_bot.get_legend().remove()

# Remove the extra axes (in case K is not a perfect square)
for idx in range(len(target_geps), len(axes)):
    fig.delaxes(axes[idx])

fig.suptitle("Comprehensive Landscape: All 16 GEPs across Subtypes (In vivo vs. In vitro)",
             fontweight='bold', fontsize=22, y=1.02)

# ==============================================================================
# 4. Fast save as lossless vector
# ==============================================================================
plt.tight_layout()
OUT_EXPLORE = os.path.join(PANEL_PIC_DIR, "Fig4E_EXPLORE_All_16_GEPs_Matrix.svg")
plt.savefig(OUT_EXPLORE, format='svg', bbox_inches='tight', transparent=True)
print(f"Done! The panoramic exploration atlas has been saved to: {OUT_EXPLORE}")
