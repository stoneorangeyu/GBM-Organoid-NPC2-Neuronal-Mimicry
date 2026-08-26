# -*- coding: utf-8 -*-
"""
Figure 5D/E - Longitudinal subtype evolution in the Cell 2020 time course:
alluvial gradient flow (5D) and grouped time-gradient boxplots (5E) of GEP scores.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig5DE_Cell2020_Timecourse.py
"""

import os
import scanpy as sc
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
import matplotlib.colors as mcolors
import re
import warnings

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. Load data and score using the complete gene set from mmc2.xlsx
# ==============================================================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
DATA_DIR_CELL = os.path.join(PROJECT_ROOT, "data", "Cell_2020", "Cell2020_Raw")
NEFTEL_EXCEL_PATH = os.path.join(PROJECT_ROOT, "data", "Cancer_Cell_2022", "CancerCell_2022_Raw", "mmc2.xlsx")
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")
os.makedirs(PANEL_PIC_DIR, exist_ok=True)

h5ad_file = os.path.join(DATA_DIR_CELL, "GSE141946_Malignant_Purified_CNV.h5ad")
table_s1_path = os.path.join(MANUSCRIPT_DIR, "Table_S1_GEP_Top50_Genes.csv")

print("[1/4] Loading data and performing full-lineage identification...")
adata = sc.read_h5ad(h5ad_file)
adata.var_names_make_unique()
if adata.X.max() > 100: sc.pp.normalize_total(adata, target_sum=1e4); sc.pp.log1p(adata)

df_raw = pd.read_excel(NEFTEL_EXCEL_PATH, header=None)
header_idx = next(i for i in range(10) if any('MES' in str(v).upper() or 'OPC' in str(v).upper() for v in df_raw.iloc[i]))
df_neftel = df_raw.iloc[header_idx + 1:].copy()
df_neftel.columns = df_raw.iloc[header_idx].astype(str).str.strip().str.upper()

neftel_sigs = {
    'MES1': df_neftel[[c for c in df_neftel.columns if 'MES1' in c.replace(' ','').replace('_','')]].values.flatten().tolist(),
    'MES2': df_neftel[[c for c in df_neftel.columns if 'MES2' in c.replace(' ','').replace('_','')]].values.flatten().tolist(),
    'AC':   df_neftel[[c for c in df_neftel.columns if ('AC' in c or 'ASTRO' in c) and 'MAC' not in c]].values.flatten().tolist(),
    'OPC':  df_neftel[[c for c in df_neftel.columns if 'OPC' in c or 'OLIGO' in c]].values.flatten().tolist(),
    'NPC1': df_neftel[[c for c in df_neftel.columns if 'NPC1' in c.replace(' ','').replace('_','')]].values.flatten().tolist(),
    'NPC2': df_neftel[[c for c in df_neftel.columns if 'NPC2' in c.replace(' ','').replace('_','')]].values.flatten().tolist()
}
neftel_sigs = {k: list(set([str(x).strip().upper() for x in v if str(x) not in ['nan', 'None']])) for k, v in neftel_sigs.items()}

subtype_scores = []
for st, genes in neftel_sigs.items():
    valid_genes = [g for g in genes if g in adata.var_names]
    sc.tl.score_genes(adata, gene_list=valid_genes, score_name=f"{st}_score")
    subtype_scores.append(f"{st}_score")

adata.obs['Neftel_Subtype'] = adata.obs[subtype_scores].idxmax(axis=1).str.replace('_score', '')

# Compute the core GEPs
df_genes = pd.read_csv(table_s1_path)
gep_cols = []
for gep_num in [1, 2, 6, 9]:
    col_name = f'GEP_{gep_num}'
    if col_name in df_genes.columns:
        symbols = [str(g).strip().upper() for g in df_genes[col_name].dropna()]
        valid_genes = [g for g in symbols if g in adata.var_names]
        score_name = f"Score_GEP{gep_num}"
        if valid_genes: sc.tl.score_genes(adata, gene_list=valid_genes, score_name=score_name)
        else: adata.obs[score_name] = 0
        gep_cols.append(score_name)

# ==============================================================================
# 2. Smart extraction and organization of the time flow (keep all isolated cells)
# ==============================================================================
print("[2/4] Organizing the time-flow data frame...")
df_plot = adata.obs[['Timepoint', 'Neftel_Subtype'] + gep_cols].copy()

def clean_timepoint_robust(t):
    s = str(t).lower().replace(' ', '').replace('s', '')
    if 'tumor' in s or 'pri' in s: return 'Tumor'
    match_mo = re.search(r'(mo|month)(\d+)|(\d+)(mo|month)', s)
    if match_mo: return f"{int(match_mo.group(2) or match_mo.group(3)) * 4}wk"
    match_wk = re.search(r'(wk|week|w)(\d+)|(\d+)(wk|week|w)', s)
    if match_wk: return f"{int(match_wk.group(2) or match_wk.group(3))}wk"
    return str(t)

df_plot['Timepoint_Clean'] = df_plot['Timepoint'].apply(clean_timepoint_robust)
df_plot = df_plot.dropna(subset=['Timepoint_Clean'])

def tp_sort_key(t):
    if t == 'Tumor': return -1
    match = re.search(r'(\d+)', str(t))
    return int(match.group(1)) if match else 999

actual_order = sorted(df_plot['Timepoint_Clean'].unique(), key=tp_sort_key)
df_plot['Timepoint'] = pd.Categorical(df_plot['Timepoint_Clean'], categories=actual_order, ordered=True)

subtypes = ['MES1', 'MES2', 'AC', 'OPC', 'NPC1', 'NPC2']
df_plot = df_plot[df_plot['Neftel_Subtype'].isin(subtypes)]

gep_titles = {'Score_GEP1': 'GEP 1: Hypoxia', 'Score_GEP2': 'GEP 2: Dev. Signaling',
              'Score_GEP6': 'GEP 6: Neurogenesis', 'Score_GEP9': 'GEP 9: Synaptic Trans.'}

# ==============================================================================
# 3. Fig 5D: dynamic alluvial flow
# ==============================================================================
print("[3/4] Rendering Fig 5D: continuous temporal state shifts (alluvial plot)...")
counts = df_plot.groupby(['Timepoint', 'Neftel_Subtype']).size().unstack(fill_value=0)
props = counts.div(counts.sum(axis=1), axis=0) * 100
props = props.reindex(actual_order)[subtypes].fillna(0)
mean_gep = df_plot.groupby(['Timepoint', 'Neftel_Subtype'])[gep_cols].mean()

def draw_gradient_flow(ax, x_start, x_end, y1_bottom, y1_top, y2_bottom, y2_top, val1, val2, cmap, norm, alpha=0.85):
    steps = 100
    x = np.linspace(x_start, x_end, steps)
    sigmoid = 1 / (1 + np.exp(-10 * ((x - x_start)/(x_end - x_start) - 0.5)))
    y_b = y1_bottom + (y2_bottom - y1_bottom) * sigmoid
    y_t = y1_top + (y2_top - y1_top) * sigmoid
    vals = val1 + (val2 - val1) * sigmoid
    for i in range(steps - 1):
        color = cmap(norm(vals[i]))
        ax.fill_between([x[i], x[i+1]+0.01], [y_b[i], y_b[i+1]], [y_t[i], y_t[i+1]], color=color, alpha=alpha, lw=0)

fig_flow, axes_flow = plt.subplots(1, 4, figsize=(28, 7))
plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 13})
cmap_dict = {'Score_GEP1': 'Reds', 'Score_GEP2': 'Greens', 'Score_GEP6': 'Blues', 'Score_GEP9': 'Purples'}

for idx, score_col in enumerate(gep_cols):
    ax = axes_flow[idx]
    cmap = plt.cm.get_cmap(cmap_dict[score_col])
    norm = mcolors.Normalize(vmin=0, vmax=mean_gep[score_col].max() * 1.1)

    y_current = {j: 0 for j in range(len(actual_order))}
    for st in subtypes:
        y_next = {}
        for j, tp in enumerate(actual_order):
            p = props.loc[tp, st]
            y_next[j] = y_current[j] + p
            if p > 3:
                if j == 0: ax.text(-0.05, y_current[j] + p/2, st, ha='right', va='center', fontsize=9, fontweight='bold')
                elif j == len(actual_order) - 1: ax.text(j + 0.05, y_current[j] + p/2, st, ha='left', va='center', fontsize=9, fontweight='bold')
        for j in range(len(actual_order) - 1):
            val1 = mean_gep.loc[(actual_order[j], st), score_col] if (actual_order[j], st) in mean_gep.index else 0
            val2 = mean_gep.loc[(actual_order[j+1], st), score_col] if (actual_order[j+1], st) in mean_gep.index else 0
            draw_gradient_flow(ax, j, j+1, y_current[j], y_next[j], y_current[j+1], y_next[j+1], val1, val2, cmap, norm)
        y_current = y_next

    ax.set_xlim(-0.3, len(actual_order) - 0.7)
    ax.set_ylim(0, 100)
    ax.set_xticks(range(len(actual_order)))
    ax.set_xticklabels(actual_order, fontweight='bold', fontsize=13)
    ax.set_title(gep_titles[score_col], fontweight='bold', fontsize=16, pad=15)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False); ax.spines['left'].set_visible(False)
    ax.set_yticks([])
    ax.tick_params(axis='x', length=4, pad=5, bottom=True)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    fig_flow.colorbar(sm, ax=ax, fraction=0.046, pad=0.08, orientation='horizontal').set_label('Mean Score', fontsize=10)

fig_flow.suptitle("Fig 5D: Longitudinal Subtype Evolution (Cell 2020 Validation)", fontweight='bold', fontsize=22, y=1.05)
plt.tight_layout()
out_flow = os.path.join(PANEL_PIC_DIR, "Fig5D_Cell2020_Alluvial_Gradient.svg")
fig_flow.savefig(out_flow, format='svg', bbox_inches='tight', transparent=True, dpi=300)
plt.close(fig_flow)

# ==============================================================================
# 4. Fig 5E: grouped boxplots (accommodating all cells and their distributions)
# ==============================================================================
print("[4/4] Rendering Fig 5E: full-distribution time-gradient boxplots (2x2 matrix)...")

fig_box, axes_box = plt.subplots(2, 2, figsize=(22, 12))
axes_box = axes_box.flatten()

# Custom color palette that darkens over time (simulating deterioration with culture time)
time_palette = {'Tumor': '#BDBDBD', '2wk': '#FCAE91', '8wk': '#FB6A4A', '24wk': '#CB181D'}

for idx, score_col in enumerate(gep_cols):
    ax = axes_box[idx]

    sns.boxplot(data=df_plot, x='Neftel_Subtype', y=score_col, hue='Timepoint',
                order=subtypes, hue_order=actual_order, palette=time_palette,
                showfliers=False, width=0.75, linewidth=1.2, ax=ax)

    ax.set_title(gep_titles[score_col], fontweight='bold', fontsize=16, pad=10)
    ax.set_ylabel("Enrichment Score", fontweight='bold')
    ax.set_xlabel("")
    ax.set_xticklabels(subtypes, fontweight='bold')
    sns.despine(ax=ax)

    # Avoid repeated legends
    if idx == 1:
        ax.legend(title='Culture Time', bbox_to_anchor=(1.05, 1), loc='upper left', frameon=False, fontsize=12)
    else:
        if ax.get_legend(): ax.get_legend().remove()

fig_box.suptitle("Fig 5E: Trajectory of Subtype-Specific State Degradation", fontweight='bold', fontsize=24, y=1.02)
plt.tight_layout()
out_box = os.path.join(PANEL_PIC_DIR, "Fig5E_Cell2020_Grouped_Boxplots.svg")
fig_box.savefig(out_box, format='svg', bbox_inches='tight', transparent=True, dpi=300)
plt.close(fig_box)

print(f"Atlas validation complete. All data has been saved:\nFig 5D: {out_flow}\nFig 5E: {out_box}")
