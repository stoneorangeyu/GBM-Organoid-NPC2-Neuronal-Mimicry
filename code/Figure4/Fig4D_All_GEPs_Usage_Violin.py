# -*- coding: utf-8 -*-
"""
Figure 4D - Paired violin/scatter plots of per-patient mean usage for all 16
cNMF programs, comparing primary tissue with matched organoids (paired t-test).

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig4D_All_GEPs_Usage_Violin.py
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
from scipy import stats
import re
import math
import warnings

warnings.filterwarnings('ignore')

# ==============================================================================
# 1. Path and data loading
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
meta_file = os.path.join(DATA_DIR, "GSE173278_scRNAseq_filtered_cells_metadata.csv.gz")

print("[1/3] Loading the cNMF usage matrix and metadata...")
df_usage = pd.read_csv(usage_file, sep='\t', index_col=0)
metadata = pd.read_csv(meta_file, index_col=0)

# ==============================================================================
# 2. Core data parsing
# ==============================================================================
df_merged = df_usage.join(metadata[['patient', 'sample']])

def extract_type(sample_str):
    parts = str(sample_str).split('_')
    if len(parts) >= 3:
        if parts[2] == 'tis':
            return 'Primary'
        elif parts[2] == 'org':
            return 'Organoid'
    return 'Other'

df_merged['Type'] = df_merged['sample'].apply(extract_type)
df_filtered = df_merged[df_merged['Type'].isin(['Primary', 'Organoid'])]

primary_cases = df_filtered[df_filtered['Type'] == 'Primary']['patient'].unique()
organoid_cases = df_filtered[df_filtered['Type'] == 'Organoid']['patient'].unique()
paired_cases = list(set(primary_cases).intersection(set(organoid_cases)))

df_paired = df_filtered[df_filtered['patient'].isin(paired_cases)]

# Single-cell-level aggregation (pseudobulking)
gep_cols = [str(i) for i in range(1, k_val + 1)]
df_agg = df_paired.groupby(['patient', 'Type'])[gep_cols].mean().reset_index()

df_pri = df_agg[df_agg['Type'] == 'Primary'].set_index('patient').sort_index()
df_org = df_agg[df_agg['Type'] == 'Organoid'].set_index('patient').sort_index()

print(f"Successfully extracted {len(paired_cases)} perfectly matched paired-patient datasets.")

# ==============================================================================
# 3. Extract and sort
# ==============================================================================
def extract_num(s):
    match = re.search(r'\d+', str(s))
    return int(match.group()) if match else 0

gep_cols = sorted(gep_cols, key=extract_num)

# ==============================================================================
# 4. Nature-style 4x4 global paired violin plots for all programs
# ==============================================================================
print("[3/3] Rendering the global GEP activity divergence atlas (Fig 4D full set)...")

n_cols = 4
n_rows = math.ceil(len(gep_cols) / n_cols)

plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 11})
fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 4.5 * n_rows), sharey=False)
axes = axes.flatten()

colors = {'Primary': '#365ba4', 'Organoid': '#f28a30'}

for idx, gep_col in enumerate(gep_cols):
    ax = axes[idx]
    gep_num = extract_num(gep_col)

    # 4.1 Draw the underlying single-cell distribution violin
    sns.violinplot(data=df_paired, x='Type', y=gep_col, order=['Primary', 'Organoid'],
                   palette=colors, ax=ax, inner=None, linewidth=0, alpha=0.25)

    # 4.2 Draw the patient-level mean scatter points
    ax.scatter(np.zeros(len(df_pri)), df_pri[gep_col], color=colors['Primary'], s=60, edgecolors='white', zorder=5)
    ax.scatter(np.ones(len(df_org)), df_org[gep_col], color=colors['Organoid'], s=60, edgecolors='white', zorder=5)

    # 4.3 Draw the paired connecting lines
    for p in paired_cases:
        y_p = df_pri.loc[p, gep_col]
        y_o = df_org.loc[p, gep_col]
        line_color = '#d7191c' if y_o > y_p else ('#2b83ba' if y_o < y_p else 'gray')
        ax.plot([0, 1], [y_p, y_o], color=line_color, alpha=0.4, linewidth=1.5, zorder=4)

    # 4.4 Statistical test using a paired t-test
    try:
        stat, pval = stats.ttest_rel(df_pri[gep_col], df_org[gep_col])
    except ValueError:
        pval = 1.0

    # Dynamically adjust the annotation space at the top
    y_max = max(df_paired[gep_col].max(), df_pri[gep_col].max(), df_org[gep_col].max())
    y_range = y_max - 0 # baseline 0
    annot_y = y_max + y_range * 0.05
    ax.set_ylim(bottom=-y_range*0.05, top=annot_y + y_range * 0.15)

    ax.plot([0, 1], [annot_y, annot_y], color='black', lw=1.2)

    sig_stars = 'ns'
    if pval < 0.001: sig_stars = '***'
    elif pval < 0.01: sig_stars = '**'
    elif pval < 0.05: sig_stars = '*'

    # Highlight the titles of significantly changed GEPs
    title_weight = 'bold' if pval < 0.05 else 'normal'
    title_color = 'black' if pval < 0.05 else 'dimgray'

    ax.text(0.5, annot_y + (y_range * 0.02), f"P = {pval:.2e} {sig_stars}", ha='center', va='bottom', fontweight=title_weight, fontsize=10)

    # Styling
    ax.set_title(f"GEP {gep_num}", fontweight=title_weight, color=title_color, pad=15, fontsize=14)
    ax.set_ylabel("Absolute Usage Score" if idx % n_cols == 0 else "")
    ax.set_xlabel("")

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Primary', 'Organoid'], fontweight='bold', fontsize=11)

    # Core crash-prevention step: rasterize the massive underlying scatter points
    for collection in ax.collections:
        collection.set_rasterized(True)

# Clean up and hide the extra empty subplots
for i in range(len(gep_cols), len(axes)):
    fig.delaxes(axes[i])

plt.subplots_adjust(wspace=0.3, hspace=0.45, top=0.92)
fig.suptitle("Fig 4D. Global Usage Divergence Across All Discovered Programs (K=16)",
             fontsize=20, fontweight='bold', y=0.98)

OUT_VIOLIN = os.path.join(PANEL_PIC_DIR, "Fig4D_All_GEPs_Divergence_Violin.svg")
# Fast save: flatten the underlying scatter into a 300 DPI high-resolution layer while keeping the rest vector
plt.savefig(OUT_VIOLIN, format='svg', bbox_inches='tight', transparent=True, dpi=300)
plt.close()

print(f"\nThe global atlas of all 16 GEP programs has been generated perfectly! Upgraded to a high-resolution crash-resistant SVG!\nArchived at: {OUT_VIOLIN}")
