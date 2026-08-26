# -*- coding: utf-8 -*-
"""
Figure 1D - Scatter plot of relative variance (coefficient of variation) per
cell type in primary tissue versus organoids, sized by mean abundance.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig1D_Joint_Relative_Variance.py
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Force Matplotlib to export text and lines as plain paths when writing SVG, avoiding uncontrollable stylesheet inheritance
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['backend'] = 'SVG'

# Key directive: instruct Matplotlib to export fonts as real text (none) rather than paths (path)
plt.rcParams['svg.fonttype'] = 'none'

# (Optional: if you frequently export PDFs, you can also add this line)
# plt.rcParams['pdf.fonttype'] = 42

import re
import warnings

warnings.filterwarnings("ignore")

PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")
CACHE_DATA_PATH = os.path.join(MANUSCRIPT_DIR, "Fig1_Joint_Processed_Plot_Data.csv")

df_plot = pd.read_csv(CACHE_DATA_PATH)
def get_pair_id(sample):
    return re.sub(r'(_tis|_org|_Tumor|_2wk|_8wk|_24wk)$', '', str(sample), flags=re.IGNORECASE)
df_plot['Pair_ID'] = df_plot['sample'].apply(get_pair_id)

df_patient = df_plot.groupby(['Pair_ID', 'Model_Group', 'Cell_Type'])['Fraction'].mean().reset_index()

abundance_df = df_patient.groupby('Cell_Type')['Fraction'].mean().reset_index().rename(columns={'Fraction': 'Mean_Abundance'})
cv_raw = df_patient.groupby(['Cell_Type', 'Model_Group'])['Fraction'].agg(CV=lambda x: np.std(x) / (np.mean(x) + 1e-9)).reset_index()

cv_pivot = cv_raw.pivot(index='Cell_Type', columns='Model_Group', values='CV').reset_index()
cv_final = pd.merge(cv_pivot, abundance_df, on='Cell_Type')

# Color-map update: keep the original classic TME colors and add the new 6 subtypes
color_map = {
    # Microenvironment (soft, low saturation)
    'Immune': '#A6CEE3',
    'Endothelial': '#B2DF8A',
    'Fibroblast': '#CAB2D6',
    'Neuron': '#FDBF6F',
    'Oligodendrocyte': '#B15928',

    # Unclassified tumor
    'Malignant': '#999999',

    # Malignant subtypes (high saturation, strong within-group brightness/hue contrast)
    'MES1_like': '#E31A1C',   # deep blood red
    'MES2_like': '#FB9A99',   # bright coral pink
    'AC_like': '#FF7F00',     # bright orange
    'OPC_like': '#6A3D9A',    # deep purple
    'NPC1_like': '#1F78B4',   # deep blue
    'NPC2_like': '#33A02C'    # deep emerald green
}
cv_final['Color'] = cv_final['Cell_Type'].map(lambda x: color_map.get(x, '#333333'))

fig, ax = plt.subplots(figsize=(8, 8))
axis_limit = max(cv_final['Primary Tissue'].max(), cv_final['Organoid'].max()) * 1.15
ax.plot([0, axis_limit], [0, axis_limit], color='black', linestyle='--', linewidth=1.5, zorder=1)

ax.scatter(x=cv_final['Primary Tissue'], y=cv_final['Organoid'], s=cv_final['Mean_Abundance'] * 30 + 50,
           c=cv_final['Color'], alpha=0.8, edgecolors='white', linewidths=1.2, zorder=2)

for _, row in cv_final.iterrows():
    ax.annotate(row['Cell_Type'], (row['Primary Tissue'], row['Organoid']), xytext=(axis_limit*0.02, axis_limit*0.02),
                textcoords='offset points', fontsize=10, fontweight='bold', color='#333333')

ax.set_xlim(-0.1, axis_limit)
ax.set_ylim(-0.1, axis_limit)
ax.set_xlabel("Relative Variance in Primary Tissue (Patient-level)", fontweight='bold')
ax.set_ylabel("Relative Variance in Organoids (Patient-level)", fontweight='bold')
ax.set_aspect('equal', adjustable='box')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.title("Fig 1D: Intermodel Relative Variance Shifts", pad=20, fontweight='bold')
OUT_D_SVG = os.path.join(PANEL_PIC_DIR, "Fig1_PanelD_Paired_Relative_Variance.svg")
plt.savefig(OUT_D_SVG, format='svg', bbox_inches='tight', transparent=True)
print(f"Panel D successfully saved to: {OUT_D_SVG}")
