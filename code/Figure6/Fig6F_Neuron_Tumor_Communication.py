# -*- coding: utf-8 -*-
"""
Figure 6F - LIANA-based neuron-to-tumor ligand-receptor communication with cached results and a bubble plot of top synaptic/paracrine axes

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig6F_Neuron_Tumor_Communication.py
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# Force Matplotlib to export text and lines as pure paths in SVG
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['backend'] = 'SVG'
warnings.filterwarnings("ignore")

# ==============================================================================
# 1. Path and data-loading configuration
# ==============================================================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")
os.makedirs(PANEL_PIC_DIR, exist_ok=True)

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
coculture_dir = os.path.join(DATA_DIR, "NeuronTumor_Coculture")

out_csv = os.path.join(MANUSCRIPT_DIR, "Fig6F_Neuron_Tumor_CCC_Full.csv")

# ==============================================================================
# 2. Core logic: check the cache and compute on demand
# ==============================================================================
if os.path.exists(out_csv):
    print(f"[Cache hit] Detected an existing communication-result file: {os.path.basename(out_csv)}")
    print("Perfectly skipping the heavy single-cell clustering and LIANA computation, jumping straight to fast rendering mode!")
    ccc_sig = pd.read_csv(out_csv)
else:
    print("[No cache found] Starting to load the Neuron-GBM dataset and run the LIANA computation pipeline...")
    import scanpy as sc
    import liana as li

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
    if 'Cell_barcode' in meta_df.columns:
        meta_df.set_index('Cell_barcode', inplace=True)
    else:
        meta_df.set_index(meta_df.columns[0], inplace=True)

    adata.obs = adata.obs.join(meta_df)
    condition_col = 'Sample'

    print("Running strict QC and splitting cell identities via unsupervised clustering...")
    adata.var['mt'] = adata.var_names.str.startswith('MT-')
    sc.pp.calculate_qc_metrics(adata, qc_vars=['mt'], percent_top=None, log1p=False, inplace=True)
    sc.pp.filter_cells(adata, min_counts=1000)
    adata = adata[adata.obs['pct_counts_mt'] < 20, :].copy()

    # Extract the physically contacting co-culture group
    adata_co = adata[adata.obs[condition_col].astype(str).str.contains('CoCulture|Direct', case=False)].copy()

    sc.pp.normalize_total(adata_co, target_sum=1e4)
    sc.pp.log1p(adata_co)
    adata_co.raw = adata_co.copy()

    # Deep regression and global clustering
    print("   -> Running local regression and clustering...")
    sc.pp.regress_out(adata_co, ['total_counts', 'pct_counts_mt'])
    sc.pp.scale(adata_co, max_value=10)
    sc.tl.pca(adata_co, svd_solver='arpack')
    sc.pp.neighbors(adata_co, n_neighbors=15, n_pcs=30)
    sc.tl.leiden(adata_co, resolution=0.5)

    chol_markers = ['CHAT', 'SLC18A3', 'ACHE', 'ISL1']
    tumor_markers = ['EGFR', 'VIM', 'CD44', 'PTEN']
    v_chol = [g for g in chol_markers if g in adata_co.var_names]
    v_tum = [g for g in tumor_markers if g in adata_co.var_names]

    sc.tl.score_genes(adata_co, gene_list=v_chol, score_name='Cholinergic_Score', use_raw=True)
    sc.tl.score_genes(adata_co, gene_list=v_tum, score_name='Tumor_Score', use_raw=True)

    neuron_clusters = []
    for cluster in adata_co.obs['leiden'].unique():
        cells = adata_co.obs[adata_co.obs['leiden'] == cluster]
        mean_chol = cells['Cholinergic_Score'].mean()
        mean_tum = cells['Tumor_Score'].mean()
        if mean_chol > mean_tum:
            neuron_clusters.append(cluster)

    adata_co.obs['Cell_Type'] = np.where(adata_co.obs['leiden'].isin(neuron_clusters), 'Neuron', 'Tumor')

    print("Running the LIANA algorithm to detect the neuron-glioma interaction network...")
    li.mt.rank_aggregate(adata_co, groupby='Cell_Type', expr_prop=0.05, use_raw=True)

    ccc_res = adata_co.uns['liana_res']
    ccc_target = ccc_res[(ccc_res['source'] == 'Neuron') & (ccc_res['target'] == 'Tumor')].copy()

    ccc_sig = ccc_target[ccc_target['magnitude_rank'] <= 0.05].copy()
    ccc_sig['LR_Pair'] = ccc_sig['ligand_complex'].astype(str).str.upper() + " -> " + ccc_sig['receptor_complex'].astype(str).str.upper()

    print(f"Saving {len(ccc_sig)} significant communication results to disk...")
    ccc_sig.to_csv(out_csv, index=False)
    print(f"   -> Data saved to: {out_csv}")

# ==============================================================================
# 3. Render the high-resolution bubble plot (Fig 6F)
# ==============================================================================
print("Rendering the core neuron-resident communication target bubble plot...")

# Intelligently detect the physical expression-strength column (compatible with various output versions)
possible_mean_cols = ['lr_means', 'lr_mean', 'cellphone_means', 'magnitude', 'lr_probs', 'exprs_prop']
mean_col = None
for col in possible_mean_cols:
    if col in ccc_sig.columns:
        mean_col = col
        break

if not mean_col:
    print("   Standard communication-strength mean column not found; using -log10(Rank) as a uniform mapping.")
    ccc_sig['neg_log_rank'] = -np.log10(np.where(ccc_sig['magnitude_rank'] == 0, 1e-5, ccc_sig['magnitude_rank']))
    mean_col = 'neg_log_rank'
else:
    print(f"   -> Successfully detected the physical communication-strength column: '{mean_col}'")

# Extract the top 20 most significant pairs for display, and sort by expression level for better aesthetics
df_plot = ccc_sig.sort_values(by=mean_col, ascending=False).head(20).copy()
df_plot = df_plot.sort_values(by=mean_col, ascending=True)
df_plot['Interaction'] = "Neuron -> Tumor"

if 'neg_log_rank' not in df_plot.columns:
    df_plot['neg_log_rank'] = -np.log10(np.where(df_plot['magnitude_rank'] == 0, 1e-5, df_plot['magnitude_rank']))

plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 12})
fig, ax = plt.subplots(figsize=(6, 8))

# Draw the dual-information bubble plot
scatter = ax.scatter(
    x=df_plot['Interaction'],
    y=df_plot['LR_Pair'],
    s=df_plot['neg_log_rank'] * 80,
    c=df_plot[mean_col],
    cmap='viridis',                       # Use the cool-warm viridis palette to display neuronal signaling
    edgecolors='black',
    linewidths=1.2,
    alpha=0.9
)

ax.set_xlabel("")
ax.set_ylabel("Neuro-Glioma Ligand -> Receptor Pairs", fontweight='bold', fontsize=13)
ax.set_title("Fig 6F: Active Synaptic & Paracrine Signaling\n(Neuron -> Tumor Axes)", fontweight='bold', fontsize=14, pad=15)
ax.set_xlim(-0.5, 0.5)
ax.grid(True, linestyle=':', alpha=0.5, zorder=0)
sns.despine(ax=ax, top=True, right=True)

# Color-bar legend (expression level)
cbar = plt.colorbar(scatter, ax=ax, shrink=0.6, pad=0.08)
cbar_label = 'Communication Mean' if mean_col != 'neg_log_rank' else '-log10(Rank)'
cbar.set_label(cbar_label, fontweight='bold', fontsize=11)

# Size legend (significance)
kw = dict(prop="sizes", num=3, color="gray", mec="black", alpha=0.7, func=lambda s: s / 80)
legend2 = ax.legend(*scatter.legend_elements(**kw), loc="lower left", title="Significance\n(-log10 Rank)", frameon=True, bbox_to_anchor=(1.15, 0.0))
ax.add_artist(legend2)

plt.tight_layout()

# Save the figure
out_plot_svg = os.path.join(PANEL_PIC_DIR, "Fig6F_Neuron_Tumor_CCC_Dotplot.svg")
out_plot_png = os.path.join(PANEL_PIC_DIR, "Fig6F_Neuron_Tumor_CCC_Dotplot.png")
fig.savefig(out_plot_svg, format='svg', bbox_inches='tight', transparent=True)
fig.savefig(out_plot_png, format='png', dpi=300, bbox_inches='tight')
plt.close()

print(f"Fig 6F bubble plot completed!\nVector image path: {out_plot_svg}")
