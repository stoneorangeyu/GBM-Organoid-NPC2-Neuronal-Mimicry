# -*- coding: utf-8 -*-
"""
Figure 6G - Dot plot of constitutive (primed) synaptic-receptor expression in purified tumor cells across culture conditions

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig6G_Receptor_Priming_Dotplot.py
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

# ==============================================================================
# 2. Extract the top core communication receptor library
# ==============================================================================
print("[1/4] Extracting core synaptic/paracrine receptors from the LIANA network...")
ccc_file = os.path.join(MANUSCRIPT_DIR, "Fig6F_Neuron_Tumor_CCC_Full.csv")
if not os.path.exists(ccc_file):
    raise FileNotFoundError("Cell-communication result CSV not found; please make sure the Fig6F neuron-tumor communication script has been run successfully.")

df_ccc = pd.read_csv(ccc_file)

if 'magnitude_rank' in df_ccc.columns:
    df_ccc = df_ccc.sort_values(by='magnitude_rank', ascending=True)

top_receptors = []
for r_complex in df_ccc['receptor_complex']:
    for r in str(r_complex).split('_'):
        r_clean = r.strip().upper()
        if r_clean not in top_receptors:
            top_receptors.append(r_clean)
    if len(top_receptors) >= 15:
        break

print(f"   Successfully pinned {len(top_receptors)} core antenna receptors: {top_receptors}")

# ==============================================================================
# 3. Load and use unsupervised clustering to purify the tumor single-cell matrix (aligned with the Fig6D/E standard)
# ==============================================================================
print("[2/4] Loading the sparse matrix and running strict QC and clustering purification...")
matrix_file = os.path.join(coculture_dir, "GSM8918958_matrix.mtx.gz")
features_file = os.path.join(coculture_dir, "GSM8918958_features.tsv.gz")
barcodes_file = os.path.join(coculture_dir, "GSM8918958_barcodes.tsv.gz")
samplesheet_file = os.path.join(coculture_dir, "GSM8918958_samplesheet.csv.gz")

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

# QC
adata.var['mt'] = adata.var_names.str.startswith('MT-')
sc.pp.calculate_qc_metrics(adata, qc_vars=['mt'], percent_top=None, log1p=False, inplace=True)
sc.pp.filter_cells(adata, min_counts=1000)
adata = adata[adata.obs['pct_counts_mt'] < 20, :].copy()

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.raw = adata.copy()

print("   -> Running local regression and clustering...")
sc.pp.regress_out(adata, ['total_counts', 'pct_counts_mt'])
sc.pp.scale(adata, max_value=10)

sc.tl.pca(adata, svd_solver='arpack')
sc.pp.neighbors(adata, n_neighbors=15, n_pcs=30)
sc.tl.leiden(adata, resolution=0.5)

# Use pure mature cholinergic-neuron markers and pan-tumor markers for contrastive scoring
chol_markers = ['CHAT', 'SLC18A3', 'ACHE', 'ISL1']
tumor_markers = ['EGFR', 'VIM', 'CD44', 'PTEN']
v_chol = [g for g in chol_markers if g in adata.var_names]
v_tum = [g for g in tumor_markers if g in adata.var_names]

sc.tl.score_genes(adata, gene_list=v_chol, score_name='Cholinergic_Score', use_raw=True)
sc.tl.score_genes(adata, gene_list=v_tum, score_name='Tumor_Score', use_raw=True)

is_coculture = adata.obs[condition_col].astype(str).str.contains('CoCulture|Direct', case=False)

neuron_clusters = []
for cluster in adata.obs['leiden'].unique():
    cells = adata.obs[adata.obs['leiden'] == cluster]
    prop_co = cells[condition_col].astype(str).str.contains('CoCulture|Direct', case=False).mean()
    mean_chol = cells['Cholinergic_Score'].mean()
    mean_tum = cells['Tumor_Score'].mean()
    if prop_co > 0.5 and mean_chol > mean_tum:
        neuron_clusters.append(cluster)

# Partition gatekeeping: 100% retain the control group, strictly remove neuron clusters from the co-culture group
mask_tumor = (~is_coculture) | (is_coculture & (~adata.obs['leiden'].isin(neuron_clusters)))
adata_tumor = adata[mask_tumor].copy()

def map_condition(x):
    x_lower = str(x).lower()
    if 'cond' in x_lower or 'cm' in x_lower: return 'Tumor+CM'
    elif 'coculture' in x_lower or 'direct' in x_lower: return 'Tumor+Neuron'
    elif 'gbo' in x_lower or 'tumor' in x_lower or 'gbm' in x_lower: return 'Tumor Only'
    return "Unknown"

adata_tumor.obs['Condition'] = adata_tumor.obs[condition_col].apply(map_condition)
cond_order = ['Tumor Only', 'Tumor+CM', 'Tumor+Neuron']

# Core fix: remove Unknown and strictly fix the Categorical type
print("   -> Cleaning category labels in preparation for rendering the bubble plot...")
adata_tumor = adata_tumor[adata_tumor.obs['Condition'] != 'Unknown'].copy()
adata_tumor.obs['Condition'] = pd.Categorical(
    adata_tumor.obs['Condition'],
    categories=cond_order,
    ordered=True
)

# ==============================================================================
# 4. Render Fig 6G: receptor primed-state bubble plot
# ==============================================================================
print("[3/4] Rendering the Fig 6G core-receptor primed-state expression bubble plot...")

plot_genes = [g for g in top_receptors if g in adata_tumor.var_names]

sc.settings.set_figure_params(dpi=150, fontsize=12, facecolor='white')

dp = sc.pl.dotplot(
    adata_tumor,
    var_names=plot_genes,
    groupby='Condition',
    standard_scale='var',
    cmap='Reds',
    title='Fig 6G: Constitutive Expression of Synaptic Receptors (Primed State)',
    show=False,
    return_fig=True
)

dp.style(cmap='Reds', dot_edge_color='black', dot_edge_lw=1.0)

out_dot_svg = os.path.join(PANEL_PIC_DIR, "Fig6G_Receptor_Priming_Dotplot.svg")
out_dot_png = os.path.join(PANEL_PIC_DIR, "Fig6G_Receptor_Priming_Dotplot.png")

print("[4/4] Saving the vector figures to disk...")
dp.savefig(out_dot_svg, format='svg', bbox_inches='tight')
dp.savefig(out_dot_png, format='png', dpi=300, bbox_inches='tight')

print(f"\nAll done! The full standardized alignment pipeline is complete.")
print(f"Bubble plot saved to: {out_dot_svg}")
