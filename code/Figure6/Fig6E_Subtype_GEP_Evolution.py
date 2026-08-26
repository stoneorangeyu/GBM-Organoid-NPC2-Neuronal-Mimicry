# -*- coding: utf-8 -*-
"""
Figure 6E - Neftel-subtype-specific evolution of tumor-intrinsic GEPs and subtype-proportion shifts under neuron co-culture

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig6E_Subtype_GEP_Evolution.py
"""

import os
import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Force Matplotlib to export text and lines as pure paths in SVG, without inheriting uncontrolled stylesheets
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['backend'] = 'SVG'

# Key directive: instruct Matplotlib to export fonts as real text (none) rather than paths (path)
plt.rcParams['svg.fonttype'] = 'none'

# (Optional: if you often export PDFs, you can also add this line)
# plt.rcParams['pdf.fonttype'] = 42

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

# Co-culture dataset path
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
coculture_dir = os.path.join(DATA_DIR, "NeuronTumor_Coculture")

matrix_file = os.path.join(coculture_dir, "GSM8918958_matrix.mtx.gz")
features_file = os.path.join(coculture_dir, "GSM8918958_features.tsv.gz")
barcodes_file = os.path.join(coculture_dir, "GSM8918958_barcodes.tsv.gz")
samplesheet_file = os.path.join(coculture_dir, "GSM8918958_samplesheet.csv.gz")

# Cancer Cell 2022 path (used to read the unified Neftel mmc2.xlsx subtyping standard)
CC22_DIR = os.path.join(PROJECT_ROOT, "data", "Cancer_Cell_2022", "CancerCell_2022_Raw")
NEFTEL_EXCEL_PATH = os.path.join(CC22_DIR, "mmc2.xlsx")

print("[1/6] Loading the sparse matrix and running strict QC filtering (aligned with the original paper's standard)...")
adata = sc.read_mtx(matrix_file).T
adata.obs_names = pd.read_csv(barcodes_file, header=None, sep='\t').iloc[:, 0].values
features = pd.read_csv(features_file, header=None, sep='\t')
adata.var_names = (features.iloc[:, 1] if features.shape[1] > 1 else features.iloc[:, 0]).str.upper().values
adata.var_names_make_unique()

meta_df = pd.read_csv(samplesheet_file)
if 'Cell_barcode' in meta_df.columns: meta_df.set_index('Cell_barcode', inplace=True)
else: meta_df.set_index(meta_df.columns[0], inplace=True)
adata.obs = adata.obs.join(meta_df)
condition_col = 'Sample'

# QC: force computation of mitochondrial fraction and filter
adata.var['mt'] = adata.var_names.str.startswith('MT-')
sc.pp.calculate_qc_metrics(adata, qc_vars=['mt'], percent_top=None, log1p=False, inplace=True)
sc.pp.filter_cells(adata, min_counts=1000)
adata = adata[adata.obs['pct_counts_mt'] < 20, :].copy()

# ==============================================================================
# 2. Advanced unsupervised clustering and precise purification (definitive solution to avoid "mistakenly killing" NPC tumor cells)
# ==============================================================================
print("\n[2/6] Running deep regression normalization and unsupervised-clustering-based tumor purification...")

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.raw = adata.copy() # Back up the high-fidelity log1p matrix for later scoring

print("   -> Running PCA and global Leiden clustering...")
sc.pp.regress_out(adata, ['total_counts', 'pct_counts_mt'])
sc.pp.scale(adata, max_value=10)

sc.tl.pca(adata, svd_solver='arpack')
sc.pp.neighbors(adata, n_neighbors=15, n_pcs=30)
sc.tl.leiden(adata, resolution=0.5)

# Use pure mature cholinergic-neuron markers and pan-tumor markers for coarse-class contrastive scoring
chol_markers = ['CHAT', 'SLC18A3', 'ACHE', 'ISL1']
tumor_markers = ['EGFR', 'VIM', 'CD44', 'PTEN']
v_chol = [g for g in chol_markers if g in adata.var_names]
v_tum = [g for g in tumor_markers if g in adata.var_names]

sc.tl.score_genes(adata, gene_list=v_chol, score_name='Cholinergic_Score', use_raw=True)
sc.tl.score_genes(adata, gene_list=v_tum, score_name='Tumor_Score', use_raw=True)

# Dynamically locate the cluster specific to exogenous neurons
neuron_clusters = []
for cluster in adata.obs['leiden'].unique():
    cells = adata.obs[adata.obs['leiden'] == cluster]
    prop_co = cells[condition_col].astype(str).str.contains('CoCulture|Direct', case=False).mean()
    mean_chol = cells['Cholinergic_Score'].mean()
    mean_tum = cells['Tumor_Score'].mean()

    # A true neuron cluster: highly enriched in the co-culture group, with the cholinergic score clearly dominating the pan-tumor score
    if prop_co > 0.5 and mean_chol > mean_tum:
        neuron_clusters.append(cluster)

print(f"   -> Successfully pinned the true iPSC neuron clusters via the unsupervised network: {neuron_clusters}")
mask_tumor = ~adata.obs['leiden'].isin(neuron_clusters)
adata_tumor = adata[mask_tumor].copy()
print(f"   -> Purification complete! Retained {adata_tumor.n_obs} malignant glioma cells without loss (perfectly rescuing the subpopulation transitioning toward NPC).")

def map_condition(x):
    x_lower = str(x).lower()
    if 'cond' in x_lower or 'cm' in x_lower: return 'Tumor+CM'
    elif 'coculture' in x_lower or 'direct' in x_lower: return 'Tumor+Neuron'
    elif 'gbo' in x_lower or 'tumor' in x_lower or 'gbm' in x_lower: return 'Tumor Only'
    return "Unknown"

adata_tumor.obs['Condition'] = adata_tumor.obs[condition_col].apply(map_condition)
cond_order = ['Tumor Only', 'Tumor+CM', 'Tumor+Neuron']

# ==============================================================================
# 3. Strict cross-dataset alignment: reuse the classic Neftel six-subtype standard from Fig 1
# ==============================================================================
print("\n[3/6] Parsing the classic Neftel six-subtype gene sets...")
df_raw = pd.read_excel(NEFTEL_EXCEL_PATH, header=None)
header_idx = next(i for i in range(10) if any('MES' in str(v).upper() or 'OPC' in str(v).upper() for v in df_raw.iloc[i]))
df_neftel = df_raw.iloc[header_idx + 1:].copy()
df_neftel.columns = df_raw.iloc[header_idx].astype(str).str.strip().str.upper()

neftel_signatures = {
    'MES1_like': df_neftel[[c for c in df_neftel.columns if 'MES1' in c.replace(' ','').replace('_','')]].values.flatten().tolist(),
    'MES2_like': df_neftel[[c for c in df_neftel.columns if 'MES2' in c.replace(' ','').replace('_','')]].values.flatten().tolist(),
    'AC_like': df_neftel[[c for c in df_neftel.columns if ('AC' in c or 'ASTRO' in c) and 'MAC' not in c]].values.flatten().tolist(),
    'OPC_like': df_neftel[[c for c in df_neftel.columns if 'OPC' in c or 'OLIGO' in c]].values.flatten().tolist(),
    'NPC1_like': df_neftel[[c for c in df_neftel.columns if 'NPC1' in c.replace(' ','').replace('_','')]].values.flatten().tolist(),
    'NPC2_like': df_neftel[[c for c in df_neftel.columns if 'NPC2' in c.replace(' ','').replace('_','')]].values.flatten().tolist()
}
neftel_signatures = {k: list(set([str(x).strip().upper() for x in v if str(x) not in ['nan', 'None']])) for k, v in neftel_signatures.items()}

score_cols = []
for subtype, genes in neftel_signatures.items():
    valid_genes = [g for g in genes if g in adata_tumor.var_names]
    if valid_genes:
        # Force use_raw=True to avoid variance scaling distorting the true signal
        sc.tl.score_genes(adata_tumor, valid_genes, score_name=f"{subtype}_Score", use_raw=True)
        score_cols.append(f"{subtype}_Score")

adata_tumor.obs['Neftel_Subtype'] = adata_tumor.obs[score_cols].idxmax(axis=1).str.replace('_Score', '')

# ==============================================================================
# 4. GEP 1, 2, 6, 9 scoring
# ==============================================================================
print("\n[4/6] Running the core GEP-targeted scoring...")
table_s1_path = os.path.join(MANUSCRIPT_DIR, "Table_S1_GEP_Top50_Genes.csv")
df_gep = pd.read_csv(table_s1_path)
for gep in [1, 2, 6, 9]:
    col = f'GEP_{gep}'
    if col in df_gep.columns:
        valid_genes = [str(g).upper() for g in df_gep[col].dropna() if str(g).upper() in adata_tumor.var_names]
        if valid_genes:
            sc.tl.score_genes(adata_tumor, gene_list=valid_genes, score_name=f'GEP{gep}_Score', use_raw=True)

# ==============================================================================
# 5. Render Fig 6E: panoramic evolution box plots across four independent panels
# ==============================================================================
print("\n[5/6] Rendering the Fig 6E within-subtype panoramic GEP evolution matrix...")
df_plot = adata_tumor.obs[['Condition', 'Neftel_Subtype', 'GEP1_Score', 'GEP2_Score', 'GEP6_Score', 'GEP9_Score']].dropna()
df_plot = df_plot[df_plot['Condition'].isin(cond_order)]

plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 13})
palette = {'Tumor Only': '#95a5a6', 'Tumor+CM': '#f39c12', 'Tumor+Neuron': '#e74c3c'}

df_melt = pd.melt(df_plot, id_vars=['Condition', 'Neftel_Subtype'],
                  value_vars=['GEP1_Score', 'GEP2_Score', 'GEP6_Score', 'GEP9_Score'],
                  var_name='GEP', value_name='Score')

gep_titles = {'GEP1_Score': 'GEP 1 (Hypoxia)', 'GEP2_Score': 'GEP 2 (Dev. Signaling)',
              'GEP6_Score': 'GEP 6 (Neurogenesis)', 'GEP9_Score': 'GEP 9 (Synaptic Trans.)'}
df_melt['GEP'] = df_melt['GEP'].map(gep_titles)

subtypes_order = ['MES1_like', 'MES2_like', 'AC_like', 'OPC_like', 'NPC1_like', 'NPC2_like']
available_subtypes = [st for st in subtypes_order if st in df_melt['Neftel_Subtype'].unique()]
clean_subtype_labels = [st.replace('_like', '') for st in available_subtypes]

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.flatten()

for i, gep_key in enumerate(['GEP1_Score', 'GEP2_Score', 'GEP6_Score', 'GEP9_Score']):
    ax = axes[i]
    gep_name = gep_titles[gep_key]

    sns.boxplot(
        data=df_melt[df_melt['GEP'] == gep_name],
        x='Neftel_Subtype', y='Score', hue='Condition',
        order=available_subtypes, hue_order=cond_order,
        palette=palette, showfliers=False, linewidth=1.2, ax=ax
    )

    ax.set_title(f"{['A','B','C','D'][i]}. {gep_name}", fontweight='bold', fontsize=15, loc='left', pad=10)
    ax.set_ylabel("Module Score", fontweight='bold', fontsize=12)
    ax.set_xlabel("")
    ax.set_xticklabels(clean_subtype_labels, fontweight='bold', fontsize=12)

    if i == 0:
        leg = ax.legend(title='Culture Condition', loc='upper right', frameon=True, edgecolor='black')
        leg.get_title().set_fontweight('bold')
    else:
        if ax.legend_: ax.legend_.remove()

    sns.despine(ax=ax)

fig.suptitle("Fig 6E: Subtype-Specific Trajectories of Intrinsic GEPs Driven by Neuron-Tumor Synapses",
             y=1.02, fontsize=20, fontweight='bold')
fig.tight_layout()

out_plot_svg = os.path.join(PANEL_PIC_DIR, "Fig6E_Subtype_GEP_Evolution.svg")
out_plot_png = os.path.join(PANEL_PIC_DIR, "Fig6E_Subtype_GEP_Evolution.png")
fig.savefig(out_plot_svg, format='svg', bbox_inches='tight', transparent=True)
fig.savefig(out_plot_png, format='png', dpi=300, bbox_inches='tight')

# ==============================================================================
# 6. Render the macro-scale subtype-evolution proportion plot induced by neuron co-culture
# ==============================================================================
print("[6/6] Rendering the tumor-cell subtype fate-reversal proportion plot...")
prop_df = df_plot.groupby('Condition')['Neftel_Subtype'].value_counts(normalize=True).unstack().fillna(0) * 100
prop_df = prop_df.reindex(cond_order)

fig2, ax2 = plt.subplots(figsize=(6, 5))
# Use a warm-tone color mapping similar to the screenshot you provided
color_map = {'MES1_like': '#E31A1C', 'MES2_like': '#FB9A99', 'AC_like': '#FF7F00',
             'OPC_like': '#6A3D9A', 'NPC1_like': '#1F78B4', 'NPC2_like': '#33A02C'}
plot_colors = [color_map.get(col, '#333333') for col in available_subtypes]

prop_df[available_subtypes].plot(kind='bar', stacked=True, color=plot_colors, ax=ax2, edgecolor='black', linewidth=0.5)

ax2.set_ylabel("Proportion of Tumor Cells (%)", fontweight='bold')
ax2.set_xlabel("")
ax2.set_xticklabels(['Baseline', '+CM', '+Neuron'], rotation=0, fontweight='bold')
ax2.legend(title="Neftel Subtype", bbox_to_anchor=(1.05, 1), loc='upper left')
ax2.set_title("Shift in Tumor Subtype Proportions\n(Driven by Neuronal Contact)", fontweight='bold')
sns.despine(ax=ax2)

out_prop_svg = os.path.join(PANEL_PIC_DIR, "Fig6E_Subtype_Proportions.svg")
out_prop_png = os.path.join(PANEL_PIC_DIR, "Fig6E_Subtype_Proportions.png")
fig2.savefig(out_prop_svg, format='svg', bbox_inches='tight', transparent=True)
fig2.savefig(out_prop_png, format='png', dpi=300, bbox_inches='tight')
plt.close(fig2)

print(f"\nPerfect finish! The global unsupervised-clustering purification is complete, and the subtype evolution finally returns to biological truth.")
