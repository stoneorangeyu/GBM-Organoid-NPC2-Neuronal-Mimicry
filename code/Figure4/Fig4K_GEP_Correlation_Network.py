# -*- coding: utf-8 -*-
"""
Figure 4K - Block-diagonal specificity heatmap of the top 10 driver genes for
each of the 16 cNMF meta-programs, with per-GEP row-color modules.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig4K_GEP_Correlation_Network.py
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
from gprofiler import GProfiler
import matplotlib.colors as mcolors
import warnings

warnings.filterwarnings('ignore')

# ==============================================================================
# 1. Path setup and data loading
# ==============================================================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "Cancer_Cell_2022", "CancerCell_2022_Raw")
CNMF_DIR = os.path.join(DATA_DIR, "cnmf_out", "GSE173278_Malignant_cNMF")
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")
os.makedirs(PANEL_PIC_DIR, exist_ok=True)

spectra_file = os.path.join(CNMF_DIR, "GSE173278_Malignant_cNMF.gene_spectra_score.k_16.dt_0_1.txt")

if not os.path.exists(spectra_file):
    raise FileNotFoundError(f"Cannot find cNMF spectra file: {spectra_file}; please check the path.")

print("Loading the cNMF Gene Spectra weight matrix...")
df_spectra = pd.read_csv(spectra_file, sep='\t', index_col=0)

# Smartly handle the row/column layout of cNMF (rows = GEP, columns = Gene)
if df_spectra.shape[1] == 16:
    df_spectra = df_spectra.T

# Uniformly convert to 1-based indexing (GEP 1 to 16)
if min(df_spectra.index) == 0:
    df_spectra.index = [int(i) + 1 for i in df_spectra.index]
else:
    df_spectra.index = [int(i) for i in df_spectra.index]

# ==============================================================================
# 2. Use GProfiler to perform robust sequential Symbol conversion
# ==============================================================================
print("[1/4] Collecting candidate genes and batch-converting Symbols with GProfiler...")
candidate_ensgs = set()
for gep in df_spectra.index:
    top_40 = df_spectra.loc[gep].sort_values(ascending=False).index[:40]
    candidate_ensgs.update(top_40)

gp = GProfiler(return_dataframe=True)
ensg_to_symbol = {}
try:
    conv = gp.convert(organism='hsapiens', query=list(candidate_ensgs), target_namespace='HGNC')
    for _, row in conv.iterrows():
        ensg = row['incoming']
        symbol = row['converted']
        if pd.notna(symbol) and symbol != 'None' and not str(symbol).upper().startswith('ENSG'):
            ensg_to_symbol[ensg] = str(symbol).strip()
except Exception as e:
    print(f"GProfiler online conversion failed: {e}. Falling back to the original gene names.")
    ensg_to_symbol = {g: g for g in candidate_ensgs}

# ==============================================================================
# 3. Precisely extract the Top 10 valid Symbols for each GEP and build a strictly ordered matrix
# ==============================================================================
print("[2/4] Strictly following GEP order, sequentially extracting the Top 10 core genes for each GEP...")
selected_ensgs = []
ordered_symbols = []
gene_source_gep = []

for gep in df_spectra.index:
    sorted_series = df_spectra.loc[gep].sort_values(ascending=False)

    gep_symbols = []
    gep_ensgs = []

    for ensg in sorted_series.index:
        sym = ensg_to_symbol.get(ensg, None)
        if sym and sym != 'None' and not sym.startswith('MT-') and not sym.startswith('RP'):
            if sym not in gep_symbols:
                gep_symbols.append(sym)
                gep_ensgs.append(ensg)
        if len(gep_symbols) == 10:
            break

    selected_ensgs.extend(gep_ensgs)
    ordered_symbols.extend(gep_symbols)
    gene_source_gep.extend([gep] * len(gep_symbols))

df_heatmap_raw = df_spectra[selected_ensgs].T
df_heatmap_raw.index = ordered_symbols

# Perform specificity weight normalization
df_heatmap_norm = df_heatmap_raw.div(df_heatmap_raw.sum(axis=1), axis=0)
df_heatmap_norm.columns = [f"GEP {c}" for c in df_heatmap_norm.columns]

# ==============================================================================
# 4. Visual polish: configure the perfect solid block-identity color bands on the left (Row Colors)
# ==========================================
color_palette = sns.color_palette("tab20", len(df_spectra.index))
gep_color_map = {gep: color_palette[i] for i, gep in enumerate(df_spectra.index)}
row_colors = pd.Series(gene_source_gep, index=ordered_symbols).map(gep_color_map)

# ==============================================================================
# 5. Render the perfect diagonal panoramic map (fixing a potential reordered bug)
# ==============================================================================
print("[3/4] Drawing the diagonal matrix using the Clustermap engine...")
plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 11})

g = sns.clustermap(
    df_heatmap_norm,
    row_cluster=False,     # Core change: disable row clustering! Genes will be strictly arranged in GEP order, in groups of 10
    col_cluster=False,     # Bottom: keep the fixed natural chronological order of GEP 1 to 16
    row_colors=row_colors, # Left: display the seamlessly joined GEP-specific color energy blocks
    cmap="YlOrRd",
    vmin=0, vmax=0.7,
    figsize=(14, 24),      # High vertical resolution, ensuring the 160 gene Symbols have no overlap
    dendrogram_ratio=(0.04, 0.02), # Reduce the space taken by the clustering tree, enlarging the heatmap body
    cbar_pos=(0.03, 0.92, 0.03, 0.06),
    cbar_kws={'label': 'Normalized Specificity Weight', 'orientation': 'vertical'},
    yticklabels=True,
    xticklabels=True
)

# Precisely constrain the heatmap width, leaving the right-hand 40% golden area entirely for the neat gene list
g.gs.update(left=0.12, right=0.60, bottom=0.05, top=0.95)

# Beautify the bottom X axis (GEP numbers)
g.ax_heatmap.set_xticklabels(g.ax_heatmap.get_xticklabels(), rotation=45, ha='right', fontweight='bold', fontsize=12)
g.ax_heatmap.set_xlabel("Meta-Programs (Fixed Lineage Order)", fontweight='bold', fontsize=15, labelpad=12)

# Core fix: since row_cluster=False, rows are definitely not reordered, so map directly to the original ordered_symbols
g.ax_heatmap.yaxis.tick_right()
g.ax_heatmap.set_yticklabels(ordered_symbols, rotation=0, fontsize=9.5, fontweight='bold', color='#2C3E50')
g.ax_heatmap.set_ylabel("")

# Elegant floating legend layout
legend_elements = [plt.Line2D([0], [0], color='none', label='Gene Modules (Top 10 Blocks)')]
for gep in df_spectra.index:
    legend_elements.append(plt.Line2D([0], [0], marker='s', color='w',
                                      markerfacecolor=gep_color_map[gep], markersize=10, label=f"GEP {gep}"))
g.ax_row_dendrogram.legend(handles=legend_elements, loc='lower left', bbox_to_anchor=(-1.5, 0), frameon=False, fontsize=10)

g.fig.suptitle("Fig 4K: Module-Specific Structural Topography of Top 10 Driver Genes across 16 Meta-Programs",
               fontweight='bold', fontsize=20, y=0.97)

# Export high-quality typeset image
OUT_PLOT = os.path.join(PANEL_PIC_DIR, "Fig4K_GEP_Gene_Specificity_Heatmap.svg")
g.savefig(OUT_PLOT, format='svg', bbox_inches='tight', transparent=True)
# g.savefig(OUT_PLOT.replace('.svg', '.png'), format='png', dpi=300, bbox_inches='tight')

print(f"\nExtremely tidy! Fig 4K block-diagonal specificity heatmap has been generated!")
print(f"Output location: {OUT_PLOT}")
