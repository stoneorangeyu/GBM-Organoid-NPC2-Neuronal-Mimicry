# -*- coding: utf-8 -*-
"""
Figure 4H - Gradient alluvial (Sankey-style) flow diagrams tracing Neftel subtype
proportions and mean GEP usage across primary tissue, organoid, and cell line.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig4H_Alluvial_Flow_Diagram.py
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

import matplotlib.colors as mcolors
import scanpy as sc
import warnings

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. Paths and data preparation
# ==============================================================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "Cancer_Cell_2022", "CancerCell_2022_Raw")
CNMF_DIR = os.path.join(DATA_DIR, "cnmf_out", "GSE173278_Malignant_cNMF")
PANEL_PIC_DIR = os.path.join(PROJECT_ROOT, "Manuscript", "Panel_Pictures")

df_usage = pd.read_csv(os.path.join(CNMF_DIR, "GSE173278_Malignant_cNMF.usages.k_16.dt_0_1.consensus.txt"), sep='\t', index_col=0)
df_usage.columns = [int(c) for c in df_usage.columns]
adata_all = sc.read_h5ad(os.path.join(DATA_DIR, "GSE173278_Malignant_ALL_GENES.h5ad"))

common_cells = df_usage.index.intersection(adata_all.obs_names)
df_plot = df_usage.loc[common_cells].copy()

def map_group(x):
    x = str(x).lower()
    if 'tis' in x or 'tumor' in x: return 'Primary Tissue'
    elif 'org' in x or 'wk' in x: return 'Organoid'
    elif 'cell' in x: return 'Cell Line'
    else: return 'Other'

df_plot['Model_Group'] = adata_all.obs.loc[common_cells, 'sample'].apply(map_group).values
df_plot['Neftel_Subtype'] = adata_all.obs.loc[common_cells, 'Neftel_Subtype'].astype(str).str.replace('_like', '')

origins = ['Primary Tissue', 'Organoid', 'Cell Line']
df_plot = df_plot[df_plot['Model_Group'].isin(origins)]
subtypes = ['MES1', 'MES2', 'AC', 'OPC', 'NPC1', 'NPC2']
df_plot = df_plot[df_plot['Neftel_Subtype'].isin(subtypes)]

counts = df_plot.groupby(['Model_Group', 'Neftel_Subtype']).size().unstack(fill_value=0)
props = counts.div(counts.sum(axis=1), axis=0) * 100
props = props.reindex(origins)[subtypes].fillna(0)
mean_gep = df_plot.groupby(['Model_Group', 'Neftel_Subtype'])[list(range(1, 17))].mean()

def draw_gradient_flow(ax, x_start, x_end, y1_bottom, y1_top, y2_bottom, y2_top, val1, val2, cmap, norm, alpha=0.85):
    steps = 100
    x = np.linspace(x_start, x_end, steps)
    sigmoid = 1 / (1 + np.exp(-10 * ((x - x_start)/(x_end - x_start) - 0.5)))
    y_b = y1_bottom + (y2_bottom - y1_bottom) * sigmoid
    y_t = y1_top + (y2_top - y1_top) * sigmoid
    vals = val1 + (val2 - val1) * sigmoid

    for i in range(steps - 1):
        color = cmap(norm(vals[i]))
        # Overlap the edges slightly to prevent white seams
        ax.fill_between([x[i], x[i+1] + 0.01*(x_end-x_start)], [y_b[i], y_b[i+1]], [y_t[i], y_t[i+1]],
                        color=color, alpha=alpha, edgecolor=color, linewidth=0.5, rasterized=True)

target_geps = [1, 2, 6, 9]
fig, axes = plt.subplots(1, 4, figsize=(26, 7))
plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 12})
cmap_dict = {1: 'Reds', 2: 'Greens', 6: 'Blues', 9: 'Purples'}

for idx, gep in enumerate(target_geps):
    ax = axes[idx]
    cmap = plt.cm.get_cmap(cmap_dict[gep])
    vmax = mean_gep[gep].max() * 1.1
    norm = mcolors.Normalize(vmin=0, vmax=vmax)

    y_current = {0: 0, 1: 0, 2: 0}

    for st in subtypes:
        y_next = {}
        scores = {}
        for j, origin in enumerate(origins):
            p = props.loc[origin, st]
            y_next[j] = y_current[j] + p
            scores[j] = mean_gep.loc[(origin, st), gep] if (origin, st) in mean_gep.index else 0

            if p > 3:
                if j == 0: ax.text(-0.05, y_current[j] + p/2, st, ha='right', va='center', fontsize=9, fontweight='bold')
                elif j == 2: ax.text(2.05, y_current[j] + p/2, st, ha='left', va='center', fontsize=9, fontweight='bold')

        draw_gradient_flow(ax, 0, 1, y_current[0], y_next[0], y_current[1], y_next[1], scores[0], scores[1], cmap, norm)
        draw_gradient_flow(ax, 1, 2, y_current[1], y_next[1], y_current[2], y_next[2], scores[1], scores[2], cmap, norm)

        y_current = y_next

    ax.set_xlim(-0.3, 2.3)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 1, 2])

    # Core fix: show text labels, removing the occlusion caused by axis('off')
    ax.set_xticklabels(['Primary\nTissue', 'Organoid', 'Cell\nLine'], fontweight='bold', fontsize=13)
    ax.set_title(f"GEP {gep}", fontweight='bold', fontsize=16, pad=15)

    # Manually hide the frame and clutter ticks, keeping only the X-axis names
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.set_yticks([]) # Remove y-axis numbers
    ax.tick_params(axis='x', length=0, pad=10) # Hide the protruding tick marks, keeping only the clean text

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04, orientation='horizontal')
    cbar.set_label('Mean Usage Score', fontsize=10)

fig.suptitle("Fig 4H: Parallel Evolution across Primary, Organoid, and Cell Line Ecosystems", fontweight='bold', fontsize=20, y=1.05)
plt.tight_layout()
out_h = os.path.join(PANEL_PIC_DIR, "Fig4H_Sankey_Gradient.svg")
plt.savefig(out_h, format='svg', bbox_inches='tight', transparent=True, dpi=300)
print(f"Fig 4H saved to: {out_h}")
