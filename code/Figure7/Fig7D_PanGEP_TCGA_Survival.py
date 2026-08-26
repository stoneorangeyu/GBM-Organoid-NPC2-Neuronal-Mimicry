# -*- coding: utf-8 -*-
"""
Figure 7D - Pan-GEP Kaplan-Meier overall-survival landscape: prognostic
stratification of TCGA-GBM patients by median cutoff of each cNMF meta-program
score, with log-rank significance testing.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig7D_PanGEP_TCGA_Survival.py
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from gprofiler import GProfiler
import warnings
import math

warnings.filterwarnings("ignore")

plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['backend'] = 'SVG'

# ==============================================================================
# 1. Path configuration
# ==============================================================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")
os.makedirs(PANEL_PIC_DIR, exist_ok=True)

TCGA_DIR = os.path.join(PROJECT_ROOT, "data", "TCGA-GBM")
exp_file = os.path.join(TCGA_DIR, "Human__TCGA_GBM__UNC__RNAseq__HiSeq_RNA__01_28_2016__BI__Gene__Firehose_RSEM_log2.cct")
clin_file = os.path.join(TCGA_DIR, "Human__TCGA_GBM__MS__Clinical__Clinical__01_28_2016__BI__Clinical__Firehose.tsi.txt")
table_s1_path = os.path.join(MANUSCRIPT_DIR, "Table_S1_GEP_Top50_Genes.csv")

# ==============================================================================
# 2. Dynamically extract all full GEP genes and translate symbols
# ==============================================================================
print("[1/4] Dynamically extracting the core genes of all GEPs from Table S1...")
df_genes = pd.read_csv(table_s1_path)
gep_cols = [col for col in df_genes.columns if col.startswith('GEP_')]

gp_translator = GProfiler(return_dataframe=True)
gep_genes_dict = {}

for col in gep_cols:
    pure_idx = int(col.split('_')[1])
    ensg_ids = [str(g).strip().split('.')[0] for g in df_genes[col].dropna() if str(g).strip() != 'nan']
    if not ensg_ids: continue

    try:
        conversion = gp_translator.convert(organism='hsapiens', query=ensg_ids, target_namespace='HGNC')
        valid_symbols = conversion['name'].dropna().str.upper().tolist()
        gep_genes_dict[pure_idx] = list(set(valid_symbols))
    except:
        gep_genes_dict[pure_idx] = list(set([g.upper() for g in ensg_ids]))

print(f"   -> Successfully captured {len(gep_genes_dict)} GEP modules.")

# ==============================================================================
# 3. Parse the TCGA expression profile and clinical follow-up matrix
# ==============================================================================
print("\n[2/4] Parsing the TCGA expression matrix and aligning overallsurvival follow-up data...")
df_exp = pd.read_csv(exp_file, sep='\t', index_col=0)
df_exp.index = [str(idx).split('|')[0].strip().upper() for idx in df_exp.index]
df_exp = df_exp[~df_exp.index.duplicated()].groupby(df_exp.columns.str[:12].str.replace('.', '-').str.upper(), axis=1).mean()
df_exp = df_exp.apply(pd.to_numeric, errors='coerce').fillna(0)

df_clin = pd.read_csv(clin_file, sep='\t', index_col=0).T
df_clin.index = [str(idx).replace('.', '-').strip()[:12].upper() for idx in df_clin.index]

if 'overallsurvival' not in df_clin.columns:
    raise ValueError("Could not find the 'overallsurvival' column.")

raw_data = df_clin['overallsurvival'].astype(str)
df_surv = pd.DataFrame(index=df_clin.index)
df_surv['Time'] = raw_data.apply(lambda x: x.split(',')[0] if ',' in x else np.nan)
df_surv['Event'] = raw_data.apply(lambda x: x.split(',')[1] if ',' in x else np.nan)

df_surv['Time'] = pd.to_numeric(df_surv['Time'], errors='coerce')
df_surv['Event'] = pd.to_numeric(df_surv['Event'], errors='coerce')
df_surv = df_surv.dropna(subset=['Time', 'Event'])

shared_patients = list(set(df_exp.columns) & set(df_surv.index))
df_exp = df_exp[shared_patients]
df_surv = df_surv.loc[shared_patients]
print(f"   -> Data merge successful. A total of {len(shared_patients)} patients were enrolled for survival analysis.")

# ==============================================================================
# 4. Compute all meta-scores and strictly split into high/low groups
# ==============================================================================
print("\n[3/4] Performing full Z-score normalization and a strict median split...")
df_scores = df_surv.copy()
df_exp_z = (df_exp - df_exp.mean(axis=1).values.reshape(-1, 1)) / (df_exp.std(axis=1).values.reshape(-1, 1) + 1e-6)

valid_geps = []
for gep, genes in sorted(gep_genes_dict.items()):
    valid_in_tcga = [g for g in genes if g in df_exp_z.index]
    if valid_in_tcga:
        df_scores[f'GEP_{gep}_Score'] = df_exp_z.loc[valid_in_tcga].mean(axis=0)
        median_score = df_scores[f'GEP_{gep}_Score'].median()
        df_scores[f'GEP_{gep}_Group'] = np.where(df_scores[f'GEP_{gep}_Score'] > median_score, 'High', 'Low')
        valid_geps.append(gep)

# ==============================================================================
# 5. Render the full-panorama survival grid
# ==============================================================================
print("\n[4/4] Drawing the large-format panoramic survival validation grid (Pan-GEP Landscape)...")

cols = 4
rows = math.ceil(len(valid_geps) / cols)
fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.5, rows * 4.0))
axes = axes.flatten()

plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 11})
colors = {'High': '#e74c3c', 'Low': '#3498db'}
kmf = KaplanMeierFitter()

for i, gep in enumerate(valid_geps):
    ax = axes[i]
    score_col, group_col = f'GEP_{gep}_Score', f'GEP_{gep}_Group'

    for group_name in ['High', 'Low']:
        mask = df_scores[group_col] == group_name
        kmf.fit(df_scores[mask]['Time'], df_scores[mask]['Event'], label=f"{group_name} ({sum(mask)})")
        kmf.plot_survival_function(ax=ax, color=colors[group_name], linewidth=2.0, ci_show=False)

    res = logrank_test(df_scores[df_scores[group_col]=='High']['Time'], df_scores[df_scores[group_col]=='Low']['Time'],
                       df_scores[df_scores[group_col]=='High']['Event'], df_scores[df_scores[group_col]=='Low']['Event'])

    # Bold and highlight significant P values in red for easy identification
    p_val_text = f"P = {res.p_value:.3f}" if res.p_value > 0.001 else f"P < 0.001"
    text_color = 'darkred' if res.p_value < 0.05 else 'black'
    font_weight = 'bold' if res.p_value < 0.05 else 'normal'

    ax.set_title(f"GEP {gep}", fontweight='bold', fontsize=14)
    ax.set_xlabel('Overall Survival (Days)', fontweight='bold')
    if i % cols == 0:
        ax.set_ylabel('Survival Probability', fontweight='bold')

    ax.text(0.55, 0.85, p_val_text, transform=ax.transAxes, fontsize=12, fontweight=font_weight, color=text_color,
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
    ax.grid(True, linestyle=':', alpha=0.6)

    # Adjust legend position
    ax.legend(loc='lower left', prop={'size': 9})
    sns.despine(ax=ax)

# Remove the extra empty subplots
for j in range(len(valid_geps), len(axes)):
    fig.delaxes(axes[j])

fig.suptitle("Clinical Prognostic Landscape of 16 cNMF Meta-Programs in TCGA-GBM\n(Overall Survival, Strict Median Cutoff)",
             fontsize=18, fontweight='bold', y=1.02)
plt.tight_layout()

# ==============================================================================
# 6. Save to disk
# ==============================================================================
out_svg = os.path.join(PANEL_PIC_DIR, "Fig7_Exploratory_PanGEP_Survival.svg")
out_png = os.path.join(PANEL_PIC_DIR, "Fig7_Exploratory_PanGEP_Survival.png")
fig.savefig(out_svg, format='svg', bbox_inches='tight', transparent=True)
fig.savefig(out_png, format='png', dpi=300, bbox_inches='tight')

print(f"Panoramic exploratory landscape rendered.\nView the high-resolution figure and pick your GEP of interest: {out_png}")
