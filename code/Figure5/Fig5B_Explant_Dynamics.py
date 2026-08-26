# -*- coding: utf-8 -*-
"""
Figure 5B - Explant serial-passage dynamics: stable subtype ecology alongside
progressive intracellular GEP adaptation across generations.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig5B_Explant_Dynamics.py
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
import warnings

warnings.filterwarnings('ignore')

# ==============================================================================
# 1. Path configuration
# ==============================================================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "Cancer_Cell_2022", "CancerCell_2022_Raw")
NEFTEL_EXCEL_PATH = os.path.join(DATA_DIR, "mmc2.xlsx") # Source of the complete gene set
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")
os.makedirs(PANEL_PIC_DIR, exist_ok=True)

# ==============================================================================
# 2. Assemble GSE193884 (Explant) MTX data
# ==============================================================================
print("[1/5] Loading and assembling raw Explant MTX data...")
counts_file = os.path.join(DATA_DIR, "GSE193884_scRNAseq_multigen_all_cells_counts.mtx.gz")
barcodes_file = os.path.join(DATA_DIR, "GSE193884_scRNAseq_multigen_all_cells_barcodes.tsv.gz")
genes_file = os.path.join(DATA_DIR, "GSE193884_scRNAseq_multigen_all_cells_genes.tsv.gz")
meta_file = os.path.join(DATA_DIR, "GSE193884_scRNAseq_multigen_filtered_cells_metadata.csv.gz")

adata = sc.read_mtx(counts_file).T
adata.obs_names = pd.read_csv(barcodes_file, header=None)[0].values
genes_df = pd.read_csv(genes_file, header=None, sep='\t')
# Prefer symbols for matching
adata.var_names = genes_df[1].values if genes_df.shape[1] > 1 else genes_df[0].values
adata.var_names_make_unique()

meta_filtered = pd.read_csv(meta_file, index_col=0)
adata.obs = adata.obs.join(meta_filtered)

# Purify malignant cells
adata = adata[adata.obs['cell_type'].str.contains('Malignant', case=False, na=False)].copy()
adata = adata[~adata.obs['gen'].isna()].copy()
print(f"   -> {adata.shape[0]} malignant cells with passage information remain after filtering.")

if adata.X.max() > 100:
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

# ==============================================================================
# 3. Core synchronization: re-identify the 6 subtypes using the complete signature gene set from mmc2.xlsx
# ==============================================================================
print("[2/5] Parsing the complete signature gene set from mmc2.xlsx and identifying the 6 subtypes...")
if not os.path.exists(NEFTEL_EXCEL_PATH):
    raise FileNotFoundError(f"Could not find {NEFTEL_EXCEL_PATH}")

df_raw = pd.read_excel(NEFTEL_EXCEL_PATH, header=None)
header_idx = next(i for i in range(10) if any('MES' in str(v).upper() or 'OPC' in str(v).upper() for v in df_raw.iloc[i]))
df_neftel = df_raw.iloc[header_idx + 1:].copy()
df_neftel.columns = df_raw.iloc[header_idx].astype(str).str.strip().str.upper()

neftel_signatures = {
    'MES1': df_neftel[[c for c in df_neftel.columns if 'MES1' in c.replace(' ','').replace('_','')]].values.flatten().tolist(),
    'MES2': df_neftel[[c for c in df_neftel.columns if 'MES2' in c.replace(' ','').replace('_','')]].values.flatten().tolist(),
    'AC': df_neftel[[c for c in df_neftel.columns if ('AC' in c or 'ASTRO' in c) and 'MAC' not in c]].values.flatten().tolist(),
    'OPC': df_neftel[[c for c in df_neftel.columns if 'OPC' in c or 'OLIGO' in c]].values.flatten().tolist(),
    'NPC1': df_neftel[[c for c in df_neftel.columns if 'NPC1' in c.replace(' ','').replace('_','')]].values.flatten().tolist(),
    'NPC2': df_neftel[[c for c in df_neftel.columns if 'NPC2' in c.replace(' ','').replace('_','')]].values.flatten().tolist()
}
neftel_signatures = {k: list(set([str(x).strip().upper() for x in v if str(x) not in ['nan', 'None']])) for k, v in neftel_signatures.items()}

subtype_scores = []
for st, genes in neftel_signatures.items():
    valid_genes = [g for g in genes if g in adata.var_names]
    sc.tl.score_genes(adata, gene_list=valid_genes, score_name=f"{st}_score")
    subtype_scores.append(f"{st}_score")

# Winner-take-all to determine the subtype
score_df = adata.obs[subtype_scores]
adata.obs['Neftel_Subtype'] = score_df.idxmax(axis=1).str.replace('_score', '')

# ==============================================================================
# 4. Recompute scores for the 4 core GEP modules
# ==============================================================================
print("[3/5] Recomputing core GEP module scores based on Table S1...")
table_s1_path = os.path.join(MANUSCRIPT_DIR, "Table_S1_GEP_Top50_Genes.csv")
df_genes = pd.read_csv(table_s1_path)

target_geps = {1: 'GEP_1', 2: 'GEP_2', 6: 'GEP_6', 9: 'GEP_9'}

for gep_num, col_name in target_geps.items():
    if col_name in df_genes.columns:
        symbols = [str(g).strip().upper() for g in df_genes[col_name].dropna()]
        valid_genes = [g for g in symbols if g in adata.var_names]

        if len(valid_genes) > 0:
            sc.tl.score_genes(adata, gene_list=valid_genes, score_name=f"Score_GEP{gep_num}")
        else:
            adata.obs[f"Score_GEP{gep_num}"] = 0

# ==============================================================================
# 5. Assemble plotting data and render the panel
# ==============================================================================
print("[4/5] Assembling longitudinal dynamics data...")
df_plot = adata.obs[['gen', 'Neftel_Subtype', 'Score_GEP1', 'Score_GEP2', 'Score_GEP6', 'Score_GEP9']].copy()

df_plot['gen'] = pd.to_numeric(df_plot['gen'].astype(str).str.replace(r'[^\d]', '', regex=True), errors='coerce')
df_plot = df_plot.dropna()
df_plot['gen'] = df_plot['gen'].astype(int)
gen_order = sorted(df_plot['gen'].unique())
gen_labels = [f"Gen {g}" for g in gen_order]

subtypes = ['MES1', 'MES2', 'AC', 'OPC', 'NPC1', 'NPC2']
color_dict = {'MES1': '#E31A1C', 'MES2': '#FB9A99', 'AC': '#FF7F00', 'OPC': '#6A3D9A', 'NPC1': '#1F78B4', 'NPC2': '#33A02C'}

counts = df_plot.groupby(['gen', 'Neftel_Subtype']).size().unstack(fill_value=0)
props = counts.div(counts.sum(axis=1), axis=0) * 100
props = props.reindex(columns=subtypes, fill_value=0)

print("[5/5] Rendering the 1+4 combined panel...")
plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 13})
fig = plt.figure(figsize=(26, 6))
gs = fig.add_gridspec(1, 5, width_ratios=[1.2, 1, 1, 1, 1])

# Plot 1: stacked bar chart
ax0 = fig.add_subplot(gs[0])
props.plot(kind='bar', stacked=True, ax=ax0, color=[color_dict[st] for st in subtypes], edgecolor='white', linewidth=0.5)

ax0.set_title("Subtype Proportion Dynamics", fontweight='bold', fontsize=16, pad=15)
ax0.set_ylabel("Percentage (%)", fontweight='bold')
ax0.set_xlabel("Explant Generation", fontweight='bold')
ax0.set_xticklabels(gen_labels, rotation=45, ha='right', fontweight='bold')
ax0.legend(title='Subtypes', bbox_to_anchor=(1.05, 1), loc='upper left', frameon=False)
ax0.spines['top'].set_visible(False)
ax0.spines['right'].set_visible(False)

# Plots 2-5: dynamic line plots
geps_to_plot = [
    (1, 'GEP 1: Hypoxia\n(Stress Accumulation)'),
    (2, 'GEP 2: Dev. Signaling\n(Niche Loss)'),
    (6, 'GEP 6: Neurogenesis\n(Lineage Maintenance)'),
    (9, 'GEP 9: Synaptic Trans.\n(Network Decay)')
]

for idx, (gep, title) in enumerate(geps_to_plot):
    ax = fig.add_subplot(gs[idx + 1])
    score_col = f"Score_GEP{gep}"

    sns.pointplot(data=df_plot, x='gen', y=score_col, hue='Neftel_Subtype',
                  order=gen_order, hue_order=subtypes, palette=color_dict,
                  dodge=0.2, markers='o', scale=0.8, errwidth=1.5, capsize=0.1, ax=ax)

    ax.set_title(title, fontweight='bold', fontsize=16, pad=15)
    ax.set_ylabel("Module Score" if idx == 0 else "", fontweight='bold')
    ax.set_xlabel("Explant Generation", fontweight='bold')
    ax.set_xticklabels(gen_labels, rotation=45, ha='right', fontweight='bold')

    if ax.get_legend() is not None: ax.get_legend().remove()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

fig.suptitle("Fig 5B: Uncoupled Evolution - Stable Ecology but Progressive Intracellular Adaptation in Explants", fontweight='bold', fontsize=22, y=1.08)
plt.tight_layout()

OUT_PLOT = os.path.join(PANEL_PIC_DIR, "Fig5B_Explant_Subtype_Dynamics.svg")
plt.savefig(OUT_PLOT, format='svg', bbox_inches='tight', transparent=True)
print(f"Fig 5B (using the complete gene set from mmc2.xlsx) has been generated: {OUT_PLOT}")
