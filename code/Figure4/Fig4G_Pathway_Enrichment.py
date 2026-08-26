# -*- coding: utf-8 -*-
"""
Figure 4G - Lollipop bubble plots of GO:BP / KEGG pathway enrichment for each GEP's core genes.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig4G_Pathway_Enrichment.py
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
import matplotlib.lines as mlines
import warnings

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. Paths and configuration
# ==============================================================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")
ENRICH_DIR = os.path.join(MANUSCRIPT_DIR, "Pathway_Enrichment")

os.makedirs(PANEL_PIC_DIR, exist_ok=True)
os.makedirs(ENRICH_DIR, exist_ok=True)

table_s1_path = os.path.join(MANUSCRIPT_DIR, "Table_S1_GEP_Top50_Genes.csv")

if not os.path.exists(table_s1_path):
    raise FileNotFoundError(f"Cannot find {table_s1_path}; please first run 05_Extract_GEP_TopGenes_TableS1.py (preprocessing).")

print("[1/2] Reading the GEP core gene list and connecting to the GProfiler engine...")
df_genes = pd.read_csv(table_s1_path)
gp = GProfiler(return_dataframe=True)

# Unified classic red-blue color scheme
color_dict = {'GO:BP': '#2b83ba', 'KEGG': '#d7191c'}

# ==============================================================================
# 2. Batch enrichment analysis and journal-quality "lollipop bubble plot" rendering
# ==============================================================================
print("[2/2] Running full GO/KEGG enrichment and rendering publication-grade lollipop plots (Fig 4G)...")

plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 12})

for gep_col in df_genes.columns:
    print(f"   -> Mining {gep_col} ...")

    gene_list = [str(g).strip() for g in df_genes[gep_col].dropna().tolist() if str(g).strip() and str(g).strip().lower() != 'nan']

    if not gene_list:
        continue

    # Call the API to perform enrichment
    try:
        results = gp.profile(organism='hsapiens',
                             query=gene_list,
                             sources=['GO:BP', 'KEGG'],
                             significance_threshold_method='fdr',
                             user_threshold=0.05)
    except Exception as e:
        print(f"      Enrichment analysis request failed ({e})")
        continue

    if results is None or results.empty:
        print(f"      {gep_col} has no significant pathways; skipping plot.")
        continue

    # Extract the Top 10 most significant pathways
    results = results.sort_values('p_value').head(10)

    # Key plotting order: to place the most significant pathway at the top of the chart, it must be sorted last on the Y axis
    results = results.sort_values('p_value', ascending=False)

    results['nlog10p'] = -np.log10(results['p_value'])
    results['name_short'] = results['name'].apply(lambda x: x[:55] + '...' if len(x) > 55 else x)

    # -------------------------------------------------------------------------
    # Rendering: Nature-style horizontal lollipop bubble plot
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 6))

    # 1. Draw the stems (Lines)
    ax.hlines(y=results['name_short'], xmin=0, xmax=results['nlog10p'],
              color='gray', alpha=0.4, linewidth=2, zorder=1)

    # 2. Draw the bubbles (Dots)
    sizes = results['intersection_size'] * 25
    colors = results['source'].map(color_dict).fillna('gray')

    scatter = ax.scatter(x=results['nlog10p'], y=results['name_short'],
                         s=sizes, c=colors, edgecolors='black', linewidth=1.2,
                         zorder=2, alpha=0.9)

    # Beautify axes and labels
    ax.set_title(f"Fig 4G. Pathway Enrichment: {gep_col}", fontweight='bold', pad=20, fontsize=15)
    ax.set_xlabel(r'$-\log_{10}(FDR\ P-value)$', fontweight='bold', fontsize=13, labelpad=10)
    ax.set_ylabel('')

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)

    ax.set_xlim(0, results['nlog10p'].max() * 1.15)

    # -------------------------------------------------------------------------
    # 3. Build an elegant custom legend
    # -------------------------------------------------------------------------
    legend_elements = [
        mlines.Line2D([0], [0], marker='o', color='w', markerfacecolor=color_dict['GO:BP'],
                      markersize=10, markeredgecolor='black', label='GO:BP'),
        mlines.Line2D([0], [0], marker='o', color='w', markerfacecolor=color_dict['KEGG'],
                      markersize=10, markeredgecolor='black', label='KEGG')
    ]

    # Core fix: separate legend generation from bolding the title
    leg1 = ax.legend(handles=legend_elements, loc='lower right', frameon=False,
                     title='Database Source', fontsize=10)
    leg1.get_title().set_fontweight('bold') # Bold manually, fully compatible with all versions!

    ax.text(1.02, 0.02, 'Dot size ∝ Gene count', transform=ax.transAxes,
            fontsize=10, style='italic', va='bottom', ha='left', color='#555555')

    # =========================================================================
    # Save results
    # =========================================================================
    plt.tight_layout()
    out_plot = os.path.join(PANEL_PIC_DIR, f"Fig4G_{gep_col}_Enrichment_Lollipop.svg")
    plt.savefig(out_plot, format='svg', bbox_inches='tight', transparent=True)
    plt.close()

    out_csv = os.path.join(ENRICH_DIR, f"Fig4G_{gep_col}_Enrichment.csv")
    results.drop(columns=['name_short', 'nlog10p']).to_csv(out_csv, index=False)

print(f"\nAll Fig 4G lollipop bubble plots have been generated!\nSVG vector figures and CSV data saved to: {MANUSCRIPT_DIR}")
