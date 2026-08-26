# -*- coding: utf-8 -*-
"""
Figure 7C - Cross-omics correlation matrix linking tumor-intrinsic cNMF GEP
meta-scores to reconstructed niche cell-state fractions (NuSVR deconvolution)
in the TCGA-GBM cohort.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig7C_All_GEPs_Correlation.py
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
import warnings
warnings.filterwarnings("ignore")

plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['backend'] = 'SVG'

# ==============================================================================
# 1. Paths and data configuration
# ==============================================================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")
os.makedirs(PANEL_PIC_DIR, exist_ok=True)

TCGA_DIR = os.path.join(PROJECT_ROOT, "data", "TCGA-GBM")
tcga_exp_file = os.path.join(TCGA_DIR, "Human__TCGA_GBM__UNC__RNAseq__HiSeq_RNA__01_28_2016__BI__Gene__Firehose_RSEM_log2.cct")
devol_file = os.path.join(TCGA_DIR, "TCGA_GBM_CancerCell2020_Deconvolution.csv")
table_s1_path = os.path.join(MANUSCRIPT_DIR, "Table_S1_GEP_Top50_Genes.csv")

# ==============================================================================
# 2. Compute GEP meta-scores for the TCGA cohort
# ==============================================================================
print("[1/3] Extracting GEP signature genes and converting to HGNC symbols...")
df_genes = pd.read_csv(table_s1_path)
gep_cols = [col for col in df_genes.columns if col.startswith('GEP_')]

from gprofiler import GProfiler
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

print("[2/3] Loading the TCGA expression matrix and computing patient-level GEP scores (Z-scored)...")
df_tcga = pd.read_csv(tcga_exp_file, sep='\t', index_col=0)
df_tcga.index = [str(idx).split('|')[0].strip().upper() for idx in df_tcga.index]
df_tcga = df_tcga[~df_tcga.index.duplicated()].groupby(df_tcga.columns.str[:12].str.replace('.', '-').str.upper(), axis=1).mean()
df_tcga = df_tcga.apply(pd.to_numeric, errors='coerce').fillna(0)

df_tcga_z = (df_tcga - df_tcga.mean(axis=1).values.reshape(-1, 1)) / (df_tcga.std(axis=1).values.reshape(-1, 1) + 1e-6)

df_scores = pd.DataFrame(index=df_tcga_z.columns)
for gep_idx, genes in gep_genes_dict.items():
    valid = [g for g in genes if g in df_tcga_z.index]
    if valid:
        df_scores[f'GEP {gep_idx}'] = df_tcga_z.loc[valid].mean(axis=0)

# ==============================================================================
# 3. Integrate deconvolution fractions and compute cross-omics scores
# ==============================================================================
print("[3/3] Integrating the 6-subtype deconvolution fractions and computing the Pearson cross-omics correlation matrix...")
df_devol = pd.read_csv(devol_file, index_col=0)

# Precisely align TCGA patient IDs
common_patients = df_scores.index.intersection(df_devol.index)
df_scores = df_scores.loc[common_patients]
df_devol = df_devol.loc[common_patients]

subtypes_6 = ['NPC1', 'NPC2', 'OPC', 'AC', 'MES1', 'MES2']
df_devol = df_devol[[s for s in subtypes_6 if s in df_devol.columns]]

# Ensure GEP columns are ordered numerically
gep_cols = sorted(df_scores.columns, key=lambda x: int(x.split()[1]))

cross_corr = pd.DataFrame(index=gep_cols, columns=df_devol.columns, dtype=float)
cross_pval = pd.DataFrame(index=gep_cols, columns=df_devol.columns, dtype=float)

for g in gep_cols:
    for s in df_devol.columns:
        r, p = pearsonr(df_scores[g], df_devol[s])
        cross_corr.loc[g, s] = r
        cross_pval.loc[g, s] = p

# ==============================================================================
# 4. Render the high-impact dual-axis mapping heatmap
# ==============================================================================
cross_annot = np.empty_like(cross_corr, dtype=object)
for i in range(len(gep_cols)):
    for j in range(len(df_devol.columns)):
        r_val = cross_corr.iloc[i, j]
        p_val = cross_pval.iloc[i, j]
        stars = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else ''
        cross_annot[i, j] = f"{r_val:.2f}\n{stars}" if stars else f"{r_val:.2f}"

plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 11})
fig, ax = plt.subplots(figsize=(9, 11))

sns.heatmap(cross_corr, annot=cross_annot, fmt="", cmap='RdBu_r',
            vmin=-0.6, vmax=0.6, linewidths=1.0,
            cbar_kws={"shrink": 0.7, "label": "Pearson Correlation (r)"}, ax=ax)

ax.set_title("Fig 7C. Cross-Omics Mapping:\nConnecting Intracellular GEPs to Reconstructed Niche States",
             fontweight='bold', fontsize=15, pad=20)
ax.set_xlabel("Reconstructed Bulk Tumor Fractions\n(Cancer Cell 2020 NuSVR Deconvolution)", fontweight='bold', fontsize=13, labelpad=15)
ax.set_ylabel("Tumor Intrinsic Meta-Programs (cNMF GEPs)", fontweight='bold', fontsize=13)

# Beautify the X-axis labels
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontweight='bold')
plt.tight_layout()

out_svg = os.path.join(PANEL_PIC_DIR, "Fig7C_GEP_Deconvolution_Correlation.svg")
fig.savefig(out_svg, format='svg', bbox_inches='tight', transparent=True)
fig.savefig(out_svg.replace('.svg', '.png'), format='png', dpi=300, bbox_inches='tight')

print(f"\nDone. Fig 7C cross-omics correlation heatmap generated: {out_svg}")
