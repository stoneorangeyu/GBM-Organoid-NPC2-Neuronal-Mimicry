# -*- coding: utf-8 -*-
"""
Figure 1C - Split violin plots of patient-level cell-type proportions comparing
primary tissue versus organoid, annotated with paired t-test significance.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig1C_Paired_Violin.py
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

import seaborn as sns
from scipy import stats
import re
import warnings

warnings.filterwarnings("ignore")

PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")
CACHE_DATA_PATH = os.path.join(MANUSCRIPT_DIR, "Fig1_Joint_Processed_Plot_Data.csv")

if not os.path.exists(CACHE_DATA_PATH):
    raise FileNotFoundError("Cache file not found! Please run 04_Build_Joint_Composition_Table.py (preprocessing) first.")

df_plot = pd.read_csv(CACHE_DATA_PATH)

def get_pair_id(sample):
    s = str(sample)
    s = re.sub(r'(_tis|_org|_Tumor|_2wk|_8wk|_24wk)$', '', s, flags=re.IGNORECASE)
    return s

df_plot['Pair_ID'] = df_plot['sample'].apply(get_pair_id)

# Updated target order aligned to the 12 categories (including the original Immune, etc.)
target_order = ['Endothelial', 'Fibroblast', 'Immune', 'Malignant', 'Neuron', 'Oligodendrocyte',
                'MES1_like', 'MES2_like', 'AC_like', 'OPC_like', 'NPC1_like', 'NPC2_like']

df_patient = df_plot.groupby(['Pair_ID', 'Model_Group', 'Cell_Type'])['Fraction'].mean().reset_index()

pair_check = df_patient.pivot_table(index='Pair_ID', columns='Model_Group', values='Fraction', aggfunc='count')
valid_pairs = pair_check.dropna().index

# Core fix: intelligently fill in the 0% zero-value grid to unlock rendering of the left-half TME violins in Seaborn
all_pairs = df_patient['Pair_ID'].unique()
all_groups = ['Primary Tissue', 'Organoid']
grid = pd.MultiIndex.from_product([all_pairs, all_groups, target_order],
                                  names=['Pair_ID', 'Model_Group', 'Cell_Type']).to_frame().reset_index(drop=True)

df_patient_complete = pd.merge(grid, df_patient, on=['Pair_ID', 'Model_Group', 'Cell_Type'], how='left').fillna(0)

plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 12, 'axes.linewidth': 1.2})
fig, ax1 = plt.subplots(figsize=(12, 5.5))

sns.violinplot(data=df_patient_complete, x='Cell_Type', y='Fraction', hue='Model_Group', hue_order=['Primary Tissue', 'Organoid'],
               split=True, inner='quartile', palette={'Primary Tissue': '#365ba4', 'Organoid': '#f28a30'},
               linewidth=1.2, ax=ax1, order=target_order, scale='width', width=0.6)

for i, cell_type in enumerate(target_order):
    df_ct = df_patient_complete[df_patient_complete['Cell_Type'] == cell_type]
    df_pivot_ct = df_ct.pivot_table(index='Pair_ID', columns='Model_Group', values='Fraction')

    df_pivot_clean = df_pivot_ct.reindex(valid_pairs).fillna(0)

    if len(df_pivot_clean) >= 2:
        if df_pivot_clean['Primary Tissue'].var() == 0 and df_pivot_clean['Organoid'].var() == 0:
            continue

        stat_val, p_val = stats.ttest_rel(df_pivot_clean['Primary Tissue'], df_pivot_clean['Organoid'])

        if pd.isna(p_val): sig = 'ns'
        elif p_val < 0.001: sig = '***'
        elif p_val < 0.01: sig = '**'
        elif p_val < 0.05: sig = '*'
        else: sig = 'ns'

        y_max = max(df_pivot_clean['Primary Tissue'].max(), df_pivot_clean['Organoid'].max()) + 5
        ax1.text(i, y_max, sig, ha='center', va='bottom', fontweight='bold', fontsize=14, color='#333333')

ax1.axvline(5.5, color='black', linestyle='--', alpha=0.6, linewidth=2)
ax1.text(2.5, 115, 'TME Components & Malignant (Paired)', ha='center', fontsize=14, fontweight='bold', color='#333333')
ax1.text(8.5, 115, 'Malignant Neftel Subtypes (Paired)', ha='center', fontsize=14, fontweight='bold', color='#333333')

ax1.set_ylim(-10, 125)
ax1.set_ylabel("Patient-level Proportion (%)", fontweight='bold')
ax1.set_xlabel("")
ax1.tick_params(axis='x', rotation=30)
ax1.legend(loc='upper right', frameon=False)
ax1.set_title("Fig 1C: High-resolution tracking of compositional shifts (Paired T-test)", pad=25, fontweight='bold', fontsize=16)

plt.tight_layout()
OUT_C_SVG = os.path.join(PANEL_PIC_DIR, "Fig1_PanelC_Paired_Violin.svg")
plt.savefig(OUT_C_SVG, format='svg', bbox_inches='tight', transparent=True)
print(f"Panel C (paired-statistics version) successfully fixed and saved to: {OUT_C_SVG}")
