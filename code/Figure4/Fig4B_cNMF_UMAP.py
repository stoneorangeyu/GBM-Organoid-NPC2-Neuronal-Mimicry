# -*- coding: utf-8 -*-
"""
Figure 4B - Dual UMAP projection of malignant cells computed from cNMF usage
weights, colored by dominant cNMF program and by Neftel malignant subtype.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig4B_cNMF_UMAP.py
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Force Matplotlib to export text and lines as pure paths when saving SVG, avoiding uncontrollable stylesheet inheritance
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['backend'] = 'SVG'
import scanpy as sc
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
# Bring in the file path carrying the final subtype annotation, as the label source
anno_h5ad_file = os.path.join(DATA_DIR, "GSE173278_Malignant_ALL_GENES.h5ad")

if not os.path.exists(usage_file):
    raise FileNotFoundError("Could not find the cNMF usage output file; please check the path.")

# ==============================================================================
# 2. Data loading and dimensionality reduction
# ==============================================================================
print("[1/3] Loading cNMF weights and the single-cell object...")
df_usage = pd.read_csv(usage_file, sep='\t', index_col=0)

# Get the highest-scoring GEP for each cell
df_usage['Max_GEP'] = df_usage.idxmax(axis=1).astype(str)

try:
    adata = sc.read_h5ad(h5ad_file)
    adata = adata[adata.obs_names.isin(df_usage.index)].copy()

    # Assign Max GEP
    adata.obs['Max_GEP'] = df_usage.loc[adata.obs_names, 'Max_GEP'].values
    adata.obs['Max_GEP'] = adata.obs['Max_GEP'].astype('category')

    # Core fix: automatically align and synchronize the 'Neftel_Subtype' label across files
    if os.path.exists(anno_h5ad_file):
        print("Detected the final annotation file; synchronizing the 'Neftel_Subtype' label across files...")
        adata_anno = sc.read_h5ad(anno_h5ad_file)

        # Build a cell ID -> subtype mapping dictionary
        subtype_mapping = adata_anno.obs['Neftel_Subtype'].to_dict()

        # Inject the mapping into the current adata
        adata.obs['Neftel_Subtype'] = adata.obs_names.map(subtype_mapping)
        adata.obs['Neftel_Subtype'] = adata.obs['Neftel_Subtype'].astype('category')
        print("   -> Label synchronization succeeded! Malignant subtype features mapped successfully.")
    else:
        print(f"Warning: annotation file {anno_h5ad_file} not found; the right panel will keep the default rendering.")

    print("[2/3] Computing a dedicated UMAP based on the cNMF weight matrix...")
    usage_matrix = df_usage.drop(columns=['Max_GEP']).loc[adata.obs_names].values
    adata.obsm['X_cnmf_usage'] = usage_matrix

    sc.pp.neighbors(adata, use_rep='X_cnmf_usage', n_neighbors=15)
    sc.tl.umap(adata, min_dist=0.3, spread=1.0)

except FileNotFoundError:
    raise FileNotFoundError("Could not find the h5ad file.")

# ==============================================================================
# 3. Draw the dual-panel mixed-rendering UMAP (GEPs vs Subtypes)
# ==============================================================================
print("[3/3] Rendering the dual-subplot UMAP with complete axes (Fig 4B)...")

plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 12})

# Enlarge the canvas to accommodate the two side-by-side plots
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Panel 1: Max GEP
sc.pl.umap(adata, color='Max_GEP', legend_loc='right margin',
           title="cNMF Programs ($K=16$)",
           ax=axes[0], show=False, palette='tab20',
           size=20, frameon=True)

# Panel 2: Malignant subtype distribution (Neftel_Subtype)
subtype_palette = {
    'MES1_like': '#E31A1C',   # Deep blood red
    'MES2_like': '#FB9A99',   # Bright coral pink
    'AC_like': '#FF7F00',     # Bright orange
    'OPC_like': '#6A3D9A',    # Deep purple
    'NPC1_like': '#1F78B4',   # Deep blue
    'NPC2_like': '#33A02C',   # Deep emerald green
    'Other': '#999999'        # Neutral fallback gray
}

# Draw the synchronized subtype plot
sc.pl.umap(adata, color='Neftel_Subtype', legend_loc='right margin',
           title="Malignant Subtype Distribution",
           ax=axes[1], show=False, palette=subtype_palette,
           size=20, frameon=True)

# --- Uniformly style both coordinate systems ---
for ax in axes:
    ax.set_xlabel("UMAP 1", fontweight='bold', fontsize=13, labelpad=10)
    ax.set_ylabel("UMAP 2", fontweight='bold', fontsize=13, labelpad=10)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)

    ax.tick_params(axis='both', which='both', direction='out',
                   labelsize=10, bottom=True, left=True, labelbottom=True, labelleft=True)

    for collection in ax.collections:
        collection.set_rasterized(True)

fig.suptitle("Fig 4B. Dual Projection: cNMF Usage and Malignant Subtypes", fontweight='bold', fontsize=18, y=1.05)
plt.tight_layout()

OUT_UMAP = os.path.join(PANEL_PIC_DIR, "Fig4B_cNMF_Dual_UMAP_Rasterized.svg")
plt.savefig(OUT_UMAP, format='svg', bbox_inches='tight', transparent=True, dpi=300)
plt.close()

print(f"\nThe side-by-side dual-subplot Fig 4B has been successfully corrected and regenerated!")
print(f"Vector file saved at: {OUT_UMAP}")
