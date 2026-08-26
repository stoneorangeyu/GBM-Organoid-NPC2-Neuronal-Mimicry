# -*- coding: utf-8 -*-
"""
Figure 4A - cNMF K-selection plot: dual-axis line chart of program stability
(silhouette) and Frobenius reconstruction error versus the number of programs.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig4A_cNMF_K_Selection_Plot.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Force Matplotlib to export text and lines as pure paths when saving SVG, avoiding uncontrollable stylesheet inheritance
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['backend'] = 'SVG'

# Key directive: instruct Matplotlib to export fonts as real text (none) rather than paths (path)
plt.rcParams['svg.fonttype'] = 'none'

# (Optional: if you frequently export PDFs, you can also add this line)
# plt.rcParams['pdf.fonttype'] = 42

from matplotlib.ticker import MaxNLocator
import warnings

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. Path configuration
# ==============================================================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "Cancer_Cell_2022", "CancerCell_2022_Raw")
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")
os.makedirs(PANEL_PIC_DIR, exist_ok=True)

cnmf_dir = os.path.join(DATA_DIR, "cnmf_out", "GSE173278_Malignant_cNMF")
stats_file = os.path.join(cnmf_dir, "GSE173278_Malignant_cNMF.k_selection_stats.df.npz")

if not os.path.exists(stats_file):
    stats_file = "GSE173278_Malignant_cNMF.k_selection_stats.df.npz"

if not os.path.exists(stats_file):
    raise FileNotFoundError(f"cNMF statistics file not found: {stats_file}")

# ==============================================================================
# 2. Read and intelligently map the real .npz statistics data
# ==============================================================================
print(f"Parsing cNMF K-selection underlying evaluation data...")

try:
    with np.load(stats_file, allow_pickle=True) as data:
        df_stats = pd.DataFrame(data['data'], columns=data['columns'])
        if 'index' in data:
            df_stats.index = data['index']

    df_stats = df_stats.reset_index()

    # Core fix: precisely map the cNMF internal variable names
    rename_dict = {
        'silhouette': 'Stability',
        'prediction_error': 'Error'
    }
    df_stats = df_stats.rename(columns=rename_dict)

    # Handle the column name of the K value (may be 'index', 'k', or 'K')
    if 'k' in df_stats.columns and 'K' not in df_stats.columns:
        df_stats = df_stats.rename(columns={'k': 'K'})
    elif 'index' in df_stats.columns and 'K' not in df_stats.columns:
        df_stats = df_stats.rename(columns={'index': 'K'})

    df_stats['K'] = df_stats['K'].astype(int)

except Exception as e:
    raise RuntimeError(f"Failed to read file: {e}")

if not all(col in df_stats.columns for col in ['K', 'Stability', 'Error']):
    raise ValueError(f"Required columns still missing after mapping. Current columns: {df_stats.columns}")

# ==============================================================================
# 3. Draw the Nature-style dual-axis K-selection plot
# ==============================================================================
print("Rendering the publication-grade dual-axis K-selection line chart (Fig 4A)...")

# The optimal K value we selected
SELECTED_K = 16

plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 14})
fig, ax1 = plt.subplots(figsize=(8, 5))

color_stability = '#E64B35' # Brick red
color_error = '#AAAAAA'     # Light gray

# --- Primary axis (left): Stability (Silhouette) ---
ax1.plot(df_stats['K'], df_stats['Stability'], color=color_stability, linewidth=2.5,
         marker='o', markersize=8, markerfacecolor=color_stability, markeredgecolor='white', markeredgewidth=1.5,
         label='Stability')

ax1.set_xlabel('Number of programs ($K$)', fontweight='bold')
ax1.set_ylabel('Stability', color=color_stability, fontweight='bold')
ax1.tick_params(axis='y', labelcolor=color_stability)

# Dynamically adjust the Y-axis range to fit the real data
y_min = max(0, df_stats['Stability'].min() - 0.05)
y_max = df_stats['Stability'].max() + 0.05
ax1.set_ylim(y_min, y_max)
ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

# --- Secondary axis (right): Frobenius Error (Prediction Error) ---
ax2 = ax1.twinx()
ax2.plot(df_stats['K'], df_stats['Error'], color=color_error, linewidth=2, linestyle='--',
         marker='s', markersize=6, markerfacecolor=color_error, markeredgecolor='white', markeredgewidth=1,
         label='Frobenius Error')

ax2.set_ylabel('Frobenius Error', color=color_error, fontweight='bold')
ax2.tick_params(axis='y', labelcolor=color_error)

# --- Highlight annotation for the selected K=16 ---
k_row = df_stats[df_stats['K'] == SELECTED_K]
if not k_row.empty:
    k_stab = k_row['Stability'].values[0]

    ax1.axvline(x=SELECTED_K, color='black', linestyle=':', linewidth=1.5, zorder=0)
    ax1.scatter([SELECTED_K], [k_stab], s=200, facecolors='none', edgecolors='black', linewidths=2, zorder=5)

    y_offset = (y_max - y_min) * 0.08
    ax1.text(SELECTED_K + 0.5, k_stab + y_offset,
             f"Selected $K={SELECTED_K}$",
             fontweight='bold', fontsize=12, color='black',
             bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.3', alpha=0.9))

ax1.spines['top'].set_visible(False)
ax2.spines['top'].set_visible(False)

lines_1, labels_1 = ax1.get_legend_handles_labels()
lines_2, labels_2 = ax2.get_legend_handles_labels()
ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='lower center', bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False)

ax1.set_title("Fig 4A. cNMF Program Evaluation and Selection", fontweight='bold', pad=15)

plt.tight_layout()
OUT_PLOT = os.path.join(PANEL_PIC_DIR, "Fig4A_cNMF_K_Selection_NatureStyle.svg")
plt.savefig(OUT_PLOT, format='svg', bbox_inches='tight', transparent=True)

print(f"Publication-quality Fig 4A evaluation plot generated successfully!\nArchived at: {OUT_PLOT}")
