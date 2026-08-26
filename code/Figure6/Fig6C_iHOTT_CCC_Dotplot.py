# -*- coding: utf-8 -*-
"""
Figure 6C - Dot plot of ligand-receptor communication (PBMC -> GBM tumor) in the iHOTT system

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig6C_iHOTT_CCC_Dotplot.py
"""

# ============================================================
# Filename: Fig6C_iHOTT_CCC_Dotplot.py
# (Bubble plot rendering of the aligned pure-GBM communication data)
# ============================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Force Matplotlib to export text and lines as pure paths in SVG, without inheriting uncontrolled stylesheets
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['backend'] = 'SVG'

# Key directive: instruct Matplotlib to export fonts as real text (none) rather than paths (path)
plt.rcParams['svg.fonttype'] = 'none'

import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. Paths and data loading
# ==============================================================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")
os.makedirs(PANEL_PIC_DIR, exist_ok=True)

# Read the clean CSV data produced by Fig6B
input_csv = os.path.join(MANUSCRIPT_DIR, "Fig6_iHOTT_PBMC_Tumor_CCC_Full.csv")

if not os.path.exists(input_csv):
    raise FileNotFoundError(f"Communication data file not found: {input_csv}. Please run Fig6B_Intercellular_Communication.py first.")

print("Loading the full iHOTT cell-communication archive...")
df = pd.read_csv(input_csv)

# ==============================================================================
# 2. Core feature filtering and smart calibration of statistical metrics
# ==============================================================================
print("Precisely extracting the most significant immune communication pairs...")
df_sig = df[df['magnitude_rank'] <= 0.05].copy()

if df_sig.empty:
    print("No significant communication pairs passed the magnitude_rank <= 0.05 filter in the CSV; falling back to the Top 10 for display...")
    df_sig = df.sort_values(by='magnitude_rank').head(10).copy()

df_sig['LR_Pair'] = df_sig['ligand_complex'].astype(str).str.upper() + " -> " + df_sig['receptor_complex'].astype(str).str.upper()
df_sig['Interaction'] = "PBMC -> GBM Tumor"

# Compute -log10(Rank), used to control bubble size
df_sig['neg_log_rank'] = -np.log10(np.where(df_sig['magnitude_rank'] == 0, 1e-5, df_sig['magnitude_rank']))

# Core fix: intelligently detect the column that represents "communication strength" (resolves KeyError)
possible_mean_cols = ['lr_means', 'magnitude', 'lr_probs', 'exprs_prop']
mean_col = None
for col in possible_mean_cols:
    if col in df_sig.columns:
        mean_col = col
        break

if mean_col:
    print(f"   -> Successfully detected communication-strength column: '{mean_col}'")
    # Sort by expression level
    df_sig = df_sig.sort_values(by=mean_col, ascending=True)
else:
    print("   Standard communication-strength mean column not found; using a uniform color scale and sorting by significance.")
    mean_col = 'neg_log_rank' # Fallback option
    df_sig = df_sig.sort_values(by=mean_col, ascending=True)

# Limit the number of plotted items to avoid overcrowding the figure
if len(df_sig) > 25:
    df_sig = df_sig.tail(25)

# ==============================================================================
# 3. Render the high-resolution academic bubble plot (Fig 6C)
# ==============================================================================
print("Rendering the Fig 6C immune-communication target bubble plot...")
plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 13})

# Dynamically adjust the canvas height
fig_height = max(5, len(df_sig) * 0.3)
fig, ax = plt.subplots(figsize=(6.5, fig_height))

scatter = ax.scatter(
    x=df_sig['Interaction'],
    y=df_sig['LR_Pair'],
    s=df_sig['neg_log_rank'] * 80,
    c=df_sig[mean_col],
    cmap='YlOrRd',
    edgecolors='black',
    linewidths=1.2,
    alpha=0.95,
    zorder=3
)

ax.set_xlabel("")
ax.set_ylabel("Ligand -> Receptor Pairs", fontweight='bold', fontsize=14)
ax.set_title("Fig 6C: Active Immunological Communication\nAxes Re-established in iHOTT System", fontweight='bold', fontsize=15, pad=20)
ax.set_xlim(-0.5, 0.5)
ax.grid(True, linestyle=':', alpha=0.5, zorder=1)
sns.despine(ax=ax, top=True, right=True)

# ==============================================================================
# 4. Precisely build the dual scientific legend (Colorbar + Size Legend)
# ==============================================================================
# Color-bar legend
cbar = plt.colorbar(scatter, ax=ax, shrink=0.7, pad=0.08)
cbar_label = 'Interaction Strength' if mean_col != 'neg_log_rank' else '-log10(Rank)'
cbar.set_label(cbar_label, fontweight='bold', fontsize=11)

# Size legend
kw = dict(prop="sizes", num=3, color="gray", mec="black", alpha=0.7,
          func=lambda s: s / 80)
legend2 = ax.legend(*scatter.legend_elements(**kw),
                    loc="lower left", title="-log10(Rank)",
                    frameon=True, bbox_to_anchor=(1.15, 0.0))
ax.add_artist(legend2)

plt.tight_layout()

# ==============================================================================
# 5. Save the figure in multiple formats
# ==============================================================================
OUT_PLOT = os.path.join(PANEL_PIC_DIR, "Fig6C_iHOTT_CCC_Dotplot.svg")
fig.savefig(OUT_PLOT, format='svg', bbox_inches='tight', transparent=True)
fig.savefig(OUT_PLOT.replace('.svg', '.png'), format='png', dpi=300, bbox_inches='tight')
plt.close()

print(f"\nFig 6C bubble plot completed successfully!")
print(f"Vector image saved to: {OUT_PLOT}")
