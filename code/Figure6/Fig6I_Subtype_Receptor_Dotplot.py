# -*- coding: utf-8 -*-
"""
Figure 6I - Dot plot of subtype-specific receptor priming and synaptic induction across condition x Neftel-subtype groups

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig6I_Subtype_Receptor_Dotplot.py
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

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
coculture_dir = os.path.join(DATA_DIR, "NeuronTumor_Coculture")

matrix_file = os.path.join(coculture_dir, "GSM8918958_matrix.mtx.gz")
features_file = os.path.join(coculture_dir, "GSM8918958_features.tsv.gz")
barcodes_file = os.path.join(coculture_dir, "GSM8918958_barcodes.tsv.gz")
samplesheet_file = os.path.join(coculture_dir, "GSM8918958_samplesheet.csv.gz")
NEFTEL_EXCEL_PATH = os.path.join(PROJECT_ROOT, "data", "Cancer_Cell_2022", "CancerCell_2022_Raw", "mmc2.xlsx")

# ==============================================================================
# 2. Strictly aligned preprocessing (replicating the exact filtering logic of Fig 6E/H)
# ==============================================================================
print("[1/4] Loading and running strictly aligned global purification and scoring...")
adata = sc.read_mtx(matrix_file).T
adata.obs_names = pd.read_csv(barcodes_file, header=None, sep='\t').iloc[:, 0].values
features = pd.read_csv(features_file, header=None, sep='\t')
adata.var_names = (features.iloc[:, 1] if features.shape[1] > 1 else features.iloc[:, 0]).str.upper().values
adata.var_names_make_unique()

meta_df = pd.read_csv(samplesheet_file)
if 'Cell_barcode' in meta_df.columns: meta_df.set_index('Cell_barcode', inplace=True)
else: meta_df.set_index(meta_df.columns[0], inplace=True)
adata.obs = adata.obs.join(meta_df)

adata.var['mt'] = adata.var_names.str.startswith('MT-')
sc.pp.calculate_qc_metrics(adata, qc_vars=['mt'], percent_top=None, log1p=False, inplace=True)
sc.pp.filter_cells(adata, min_counts=1000)
adata = adata[adata.obs['pct_counts_mt'] < 20, :].copy()

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.raw = adata.copy()

sc.pp.regress_out(adata, ['total_counts', 'pct_counts_mt'])
sc.pp.scale(adata, max_value=10)
sc.tl.pca(adata, svd_solver='arpack')
sc.pp.neighbors(adata, n_neighbors=15, n_pcs=30)
sc.tl.leiden(adata, resolution=0.5)

chol_markers = ['CHAT', 'SLC18A3', 'ACHE', 'ISL1']
tumor_markers = ['EGFR', 'VIM', 'CD44', 'PTEN']
sc.tl.score_genes(adata, gene_list=[g for g in chol_markers if g in adata.var_names], score_name='Chol_Score', use_raw=True)
sc.tl.score_genes(adata, gene_list=[g for g in tumor_markers if g in adata.var_names], score_name='Tumor_Score', use_raw=True)

neuron_clusters = []
for cluster in adata.obs['leiden'].unique():
    cells = adata.obs[adata.obs['leiden'] == cluster]
    if cells['Chol_Score'].mean() > cells['Tumor_Score'].mean():
        neuron_clusters.append(cluster)

adata.obs['Is_Neuron'] = adata.obs['leiden'].isin(neuron_clusters)
adata_tumor = adata[~adata.obs['Is_Neuron']].copy()

# ==============================================================================
# 3. Subtype scoring and receptor extraction
# ==============================================================================
print("[2/4] Performing precise subtype annotation of the tumor cells...")
df_raw = pd.read_excel(NEFTEL_EXCEL_PATH, header=None)
header_idx = next(i for i in range(10) if any('MES' in str(v).upper() or 'OPC' in str(v).upper() for v in df_raw.iloc[i]))
df_neftel = df_raw.iloc[header_idx + 1:].copy()
df_neftel.columns = df_raw.iloc[header_idx].astype(str).str.strip().str.upper()

neftel_sigs = {
    'MES1_like': df_neftel[[c for c in df_neftel.columns if 'MES1' in c.replace(' ','').replace('_','')]].values.flatten().tolist(),
    'MES2_like': df_neftel[[c for c in df_neftel.columns if 'MES2' in c.replace(' ','').replace('_','')]].values.flatten().tolist(),
    'AC_like': df_neftel[[c for c in df_neftel.columns if ('AC' in c or 'ASTRO' in c) and 'MAC' not in c]].values.flatten().tolist(),
    'OPC_like': df_neftel[[c for c in df_neftel.columns if 'OPC' in c or 'OLIGO' in c]].values.flatten().tolist(),
    'NPC1_like': df_neftel[[c for c in df_neftel.columns if 'NPC1' in c.replace(' ','').replace('_','')]].values.flatten().tolist(),
    'NPC2_like': df_neftel[[c for c in df_neftel.columns if 'NPC2' in c.replace(' ','').replace('_','')]].values.flatten().tolist()
}
neftel_sigs = {k: list(set([str(x).strip().upper() for x in v if str(x) not in ['nan', 'None']])) for k, v in neftel_sigs.items()}

score_cols = []
for st, genes in neftel_sigs.items():
    valid_genes = [g for g in genes if g in adata_tumor.var_names]
    if valid_genes:
        sc.tl.score_genes(adata_tumor, valid_genes, score_name=f"{st}_Score", use_raw=True)
        score_cols.append(f"{st}_Score")

adata_tumor.obs['Subtype'] = adata_tumor.obs[score_cols].idxmax(axis=1).str.replace('_like_Score', '')

def map_condition(x):
    x_lower = str(x).lower()
    if 'cond' in x_lower or 'cm' in x_lower: return 'Tumor+CM'
    elif 'coculture' in x_lower or 'direct' in x_lower: return 'Tumor+Neuron'
    elif 'gbo' in x_lower or 'tumor' in x_lower or 'gbm' in x_lower: return 'Tumor Only'
    return "Unknown"

adata_tumor.obs['Condition'] = adata_tumor.obs['Sample'].apply(map_condition)
adata_tumor = adata_tumor[adata_tumor.obs['Condition'] != 'Unknown'].copy()

# ==============================================================================
# 4. Build the joint labels for fine-grained bubble-plot rendering
# ==============================================================================
print("[3/4] Building the joint labels in preparation for rendering the subtype-specific antenna map...")

# Extract the most representative, critical receptors we pinned down during discussion!
# We split them into three categories to form a clear contrastive logic in the figure
target_receptors = [
    # 1. Physical adhesion pre-existing anchors (Primed Docking Anchors)
    'PTPRZ1', 'PTPRA', 'GPC1', 'APLP2',
    # 2. Neurotransmitter and electrophysiological eavesdroppers (Synaptic/Electrical Hijacking)
    'GRM4', 'KCNQ1', 'KCNQ5', 'PDE1C',
    # 3. Invasion and metabolic scavenging (Invasion & Metabolic Parasitism)
    'HMMR', 'LDLR', 'NCL'
]
plot_genes = [g for g in target_receptors if g in adata_tumor.var_names]

# Build the "Condition_Subtype" joint column
adata_tumor.obs['Group_Subtype'] = adata_tumor.obs['Condition'].astype(str) + " | " + adata_tumor.obs['Subtype'].astype(str)

# Precisely control the ordering of the x-axis: place the subtypes under the same condition together for a head-to-head comparison
desired_subtypes = ['MES1', 'MES2', 'AC', 'OPC', 'NPC1', 'NPC2']
cond_order = ['Tumor Only', 'Tumor+CM', 'Tumor+Neuron']

final_categories = []
for cond in cond_order:
    for st in desired_subtypes:
        cat_name = f"{cond} | {st}"
        if cat_name in adata_tumor.obs['Group_Subtype'].values:
            final_categories.append(cat_name)

adata_tumor.obs['Group_Subtype'] = pd.Categorical(adata_tumor.obs['Group_Subtype'], categories=final_categories, ordered=True)

# Render the super bubble plot
sc.settings.set_figure_params(dpi=150, fontsize=11, facecolor='white')

dp = sc.pl.dotplot(
    adata_tumor,
    var_names=plot_genes,
    groupby='Group_Subtype',
    standard_scale='var', # Extremely important: standardize per gene so differences across subtypes are fully visible
    cmap='Reds',
    title='Fig 6I: Subtype-Specific Receptor Priming & Synaptic Induction',
    show=False,
    return_fig=True
)

dp.style(cmap='Reds', dot_edge_color='black', dot_edge_lw=0.8, dot_max=0.6)

out_dot_svg = os.path.join(PANEL_PIC_DIR, "Fig6I_Subtype_Receptor_Dotplot.svg")
out_dot_png = os.path.join(PANEL_PIC_DIR, "Fig6I_Subtype_Receptor_Dotplot.png")

print("[4/4] Saving the vector figures to disk...")
dp.savefig(out_dot_svg, format='svg', bbox_inches='tight')
dp.savefig(out_dot_png, format='png', dpi=300, bbox_inches='tight')

print(f"\nPerfectly decoded! The subtype-specific antenna distribution has been pinned down.")
print(f"High-resolution bubble plot saved to: {out_dot_svg}")
