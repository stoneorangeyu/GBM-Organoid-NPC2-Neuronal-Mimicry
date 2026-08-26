# -*- coding: utf-8 -*-
"""
Figure 4F - UMAP feature plots of core marker genes from selected cNMF programs,
projected onto the cNMF-usage-based embedding.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig4F_GEP_Feature_UMAP.py
"""
import os
import scanpy as sc
import pandas as pd
import matplotlib.pyplot as plt

# Force Matplotlib to export text and lines as pure paths when saving SVG, avoiding uncontrollable stylesheet inheritance
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['backend'] = 'SVG'

# Key directive: instruct Matplotlib to export fonts as real text (none) rather than paths (path)
plt.rcParams['svg.fonttype'] = 'none'

import numpy as np
from gprofiler import GProfiler
import warnings

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. Path and data configuration
# ==============================================================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "Cancer_Cell_2022", "CancerCell_2022_Raw")
CNMF_DIR = os.path.join(DATA_DIR, "cnmf_out", "GSE173278_Malignant_cNMF")
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")
os.makedirs(PANEL_PIC_DIR, exist_ok=True)

k_val = 16
run_name = "GSE173278_Malignant_cNMF"
usage_file = os.path.join(CNMF_DIR, f"{run_name}.usages.k_{k_val}.dt_0_1.consensus.txt")
h5ad_file = os.path.join(DATA_DIR, "GSE173278_Malignant_HVG_Raw.h5ad")

if not all(os.path.exists(f) for f in [usage_file, h5ad_file]):
    raise FileNotFoundError("Could not find the essential usage or h5ad file.")

# ==============================================================================
# 2. Select the core feature genes (gene symbols)
# ==============================================================================
# Modification: GEP 9 has been added here. Please replace 'GENE1' and 'GENE2' with your real gene names!
target_genes = {
    'Artifact (GEP 1)': ['VEGFA', 'SLC2A1'],
    'Collapsed (GEP 2)': ['AQP4', 'GFAP'],
    'Conserved (GEP 6)': ['MET', 'POSTN'],
    'New Module (GEP 9)': ['STX1A', 'VGF']
}

# Flatten the gene list
symbols_to_plot = [gene for group_genes in target_genes.values() for gene in group_genes]

# ==============================================================================
# 3. Data loading and intelligent ID mapping (Symbol -> ENSG)
# ==============================================================================
print("[1/3] Loading the single-cell data...")
df_usage = pd.read_csv(usage_file, sep='\t', index_col=0)
adata = sc.read_h5ad(h5ad_file)

# Ensure only cells with a usage score are used
adata = adata[adata.obs_names.isin(df_usage.index)].copy()

print("[2/3] Intelligently mapping gene symbols to the matrix's ENSG IDs...")
gp = GProfiler(return_dataframe=True)
try:
    # Batch-convert symbols to ENSG
    conv = gp.convert(organism='hsapiens', query=symbols_to_plot, target_namespace='ENSG')
    symbol_to_ensg = dict(zip(conv['incoming'], conv['converted']))
except Exception as e:
    raise RuntimeError(f"Gene ID conversion failed; please check the network or gprofiler: {e}")

# Find matching ENSG in adata.var_names (handling cases with a .version number)
valid_genes_info = [] # Store (symbol, ensg_in_adata, module_name)
missing_symbols = []

for module_name, symbols in target_genes.items():
    for sym in symbols:
        ensg_base = symbol_to_ensg.get(sym)
        if pd.isna(ensg_base) or str(ensg_base) == 'None':
            missing_symbols.append(sym)
            continue

        # Perform prefix fuzzy matching within adata.var_names
        matched_var = None
        for var in adata.var_names:
            if str(var).startswith(str(ensg_base)):
                matched_var = var
                break

        if matched_var:
            valid_genes_info.append((sym, matched_var, module_name))
        else:
            missing_symbols.append(sym)

if missing_symbols:
    print(f"Warning: the following genes have no corresponding ENSG in the expression matrix and will be skipped: {missing_symbols}")

if not valid_genes_info:
    raise ValueError("No valid genes to plot; please check whether your target genes are present in the dataset!")

# ==============================================================================
# 4. Build a UMAP fully consistent with Fig 4B
# ==============================================================================
print("[3/3] Reconstructing the UMAP coordinates based on the cNMF weights...")
df_usage['Max_GEP'] = df_usage.idxmax(axis=1).astype(str)
usage_matrix = df_usage.drop(columns=['Max_GEP']).loc[adata.obs_names].values
adata.obsm['X_cnmf_usage'] = usage_matrix

sc.pp.neighbors(adata, use_rep='X_cnmf_usage', n_neighbors=15)
# Parameters kept consistent with 4B
sc.tl.umap(adata, min_dist=0.3, spread=1.0)

# ==============================================================================
# 5. Draw the publication-style feature plot (Fig 4F - mixed rendering version)
# ==============================================================================
print("Rendering the core-gene UMAP projection plot (Fig 4F)...")
plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 12})

n_genes = len(valid_genes_info)
# Since we now have 8 genes, for a nicer layout we can switch to a 4-column arrangement (two rows, four columns)
n_cols = 4
n_rows = (n_genes + n_cols - 1) // n_cols

# Use a high-contrast reversed colormap where dark represents high expression
cmap_choice = 'magma_r'

fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4.5 * n_rows))
if n_rows == 1:
    axes = np.array([axes])
axes = axes.flatten()

# Draw each gene one by one
for idx, (sym, var_name, module_name) in enumerate(valid_genes_info):
    ax = axes[idx]

    # Title shows the symbol and module name
    title_str = f"{sym}\n({module_name})"

    # Do not set frameon=False, to avoid triggering Scanpy's automatic axis removal
    sc.pl.umap(adata, color=var_name, cmap=cmap_choice,
               ax=ax, show=False, title=title_str, s=20, frameon=True)

    # Minimalist layout: in the multi-plot matrix, hide ticks and labels and keep only the outer frame
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.set_xticks([])
    ax.set_yticks([])

    # Remove redundant borders
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)

    # Core crash-prevention step: rasterize the massive scatter points
    for collection in ax.collections:
        collection.set_rasterized(True)

# Hide the extra empty subplots
for i in range(n_genes, len(axes)):
    fig.delaxes(axes[i])

plt.subplots_adjust(wspace=0.15, hspace=0.3)
fig.suptitle("Fig 4F. Expression of Core Genes Across Distinct cNMF Programs",
             fontsize=18, fontweight='bold', y=1.02)

OUT_PLOT = os.path.join(PANEL_PIC_DIR, "Fig4F_GEP_Feature_UMAP.svg")
# Fast save: SVG shell + 300 DPI compressed pixel scatter
plt.savefig(OUT_PLOT, format='svg', bbox_inches='tight', transparent=True, dpi=300)
plt.close()

print(f"\nThe projection plot including the GEP 9 feature genes has been generated perfectly! Upgraded to a high-resolution crash-resistant SVG!\nArchived at: {OUT_PLOT}")
