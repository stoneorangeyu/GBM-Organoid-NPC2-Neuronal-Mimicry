# -*- coding: utf-8 -*-
"""
Figure 5C - Spatial co-localization of intracellular GEP module scores and TME
niche markers on a Visium glioblastoma section.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig5C_Spatial_Mapping.py
"""

# ============================================================
# Filename: Fig5C_Spatial_Mapping.py
# (NameError fixed + extreme file-size reduction + seamless hexagon tiling version)
# ============================================================

import os
import scanpy as sc
import pandas as pd
import matplotlib.pyplot as plt

# Force Matplotlib vector output shell
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['backend'] = 'SVG'

import warnings
warnings.filterwarnings("ignore")

# ==============================================================================
# 1. Paths and configuration
# ==============================================================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")
os.makedirs(PANEL_PIC_DIR, exist_ok=True)

# Path of the Visium spatial section to display
TARGET_SLICE = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary\data\GBM-Space\spatial_data_visium\anndata\AT15-BRA-4-FO-A2-S21.h5ad"

# ==============================================================================
# 2. Load GEP gene sets from Table S1
# ==============================================================================
print("[1/4] Loading GEP gene sets from Table S1...")
table_s1_path = os.path.join(MANUSCRIPT_DIR, "Table_S1_GEP_Top50_Genes.csv")
if not os.path.exists(table_s1_path):
    raise FileNotFoundError(f"Could not find {table_s1_path}, please make sure the file exists.")

df_genes = pd.read_csv(table_s1_path)
gep1_genes = [str(g).strip().upper() for g in df_genes['GEP_1'].dropna() if str(g).strip() != 'nan'] if 'GEP_1' in df_genes.columns else []
gep2_genes = [str(g).strip().upper() for g in df_genes['GEP_2'].dropna() if str(g).strip() != 'nan'] if 'GEP_2' in df_genes.columns else []
gep6_genes = [str(g).strip().upper() for g in df_genes['GEP_6'].dropna() if str(g).strip() != 'nan'] if 'GEP_6' in df_genes.columns else []
gep9_genes = [str(g).strip().upper() for g in df_genes['GEP_9'].dropna() if str(g).strip() != 'nan'] if 'GEP_9' in df_genes.columns else []

# ==============================================================================
# 3. Load the single section and compute scores
# ==============================================================================
print(f"[2/4] Loading the spatial transcriptomics section...\n   -> {os.path.basename(TARGET_SLICE)}")
adata = sc.read_h5ad(TARGET_SLICE)
adata.var_names_make_unique()
sample_name = os.path.basename(TARGET_SLICE).split('.')[0]

print("[3/4] Computing GEP module scores and extracting microenvironment markers...")
valid_g1 = list(set([g for g in gep1_genes if g in adata.var_names]))
valid_g2 = list(set([g for g in gep2_genes if g in adata.var_names]))
valid_g6 = list(set([g for g in gep6_genes if g in adata.var_names]))
valid_g9 = list(set([g for g in gep9_genes if g in adata.var_names]))

if valid_g1: sc.tl.score_genes(adata, gene_list=valid_g1, score_name='GEP_1_Score')
if valid_g2: sc.tl.score_genes(adata, gene_list=valid_g2, score_name='GEP_2_Score')
if valid_g6: sc.tl.score_genes(adata, gene_list=valid_g6, score_name='GEP_6_Score')
if valid_g9: sc.tl.score_genes(adata, gene_list=valid_g9, score_name='GEP_9_Score')

# Define microenvironment reference markers
microenv_markers = {
    'Endothelial (Vessels)': 'PECAM1',
    'Neurons': 'RBFOX3',
    'Macrophages/Microglia': 'AIF1'
}

for name, gene in microenv_markers.items():
    if gene not in adata.var_names:
        print(f"   Warning: marker {gene} is not present in the section data; this plot will be blank.")
        microenv_markers[name] = None

# ==============================================================================
# 4. Core configuration definitions (NameError fix core section)
# ==============================================================================
gep_info = [
    ('GEP_1_Score', 'GEP 1 (Hypoxia/Stress)'),
    ('GEP_2_Score', 'GEP 2 (Dev. Signaling)'),
    ('GEP_6_Score', 'GEP 6 (Neurogenesis)'),
    ('GEP_9_Score', 'GEP 9 (Synaptic Trans.)')
]

# Set a seamless flat-top hexagon (uppercase 'H' fits the 10x chip array better than lowercase 'h')
hex_marker = 'H'
# Aggressively enlarge size to 2.6-3.0, combined with edgecolors='none' for perfect seamless honeycomb tiling
hex_size = 2.8

# ==============================================================================
# 5. 2x4 panorama rendering (extreme size reduction with seamless honeycomb rendering engine)
# ==============================================================================
print("[4/4] Rendering the high-resolution spatial atlas with the lightweight honeycomb engine...")

# vector_friendly=True merges the massive scatter points into a single bitmap layer, preventing Illustrator crashes
# Cool down to a standard academic 300 DPI, shrinking the file size several-fold while maintaining print-grade quality
sc.set_figure_params(transparent=True, facecolor='white', dpi=300, vector_friendly=True)
plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 14})

fig, axes = plt.subplots(2, 4, figsize=(24, 12))
axes = axes.flatten()
plt.subplots_adjust(wspace=0.15, hspace=0.3)

# --- 1. Standalone subplot: H&E (only this plot includes the heavy background, used for morphological reference) ---
adata.obs['dummy'] = 0
sc.pl.spatial(adata, color='dummy', img_key='hires', alpha_img=1.0, size=0, ax=axes[0], show=False)
axes[0].set_title(f"H&E Staining\n({sample_name})", fontweight='bold', fontsize=18)

# --- 2-5. Subplot group: GEP Scores (seamless hexagons + removed background image for extreme size reduction) ---
for i, (score_col, title) in enumerate(gep_info, start=1):
    if score_col in adata.obs:
        # alpha_img=0.0: fully remove the redundant background image data for a dramatic file-size reduction
        # edgecolors='none', linewidths=0: fully eliminate the white line gaps between hexagons
        sc.pl.spatial(adata, color=score_col, cmap='magma', img_key='hires', alpha_img=0.0,
                      marker=hex_marker, size=hex_size, edgecolors='none', linewidths=0,
                      ax=axes[i], show=False)
        axes[i].set_title(title, fontweight='bold', fontsize=18)
    else:
        axes[i].text(0.5, 0.5, 'Data Unavailable', ha='center', va='center')

# --- 6-8. Subplot group: Microenvironment Markers (same configuration as above) ---
marker_cmap = 'viridis'
for i, (cell_type, gene) in enumerate(microenv_markers.items(), start=5):
    if gene:
        sc.pl.spatial(adata, color=gene, cmap=marker_cmap, img_key='hires', alpha_img=0.0,
                      marker=hex_marker, size=hex_size, edgecolors='none', linewidths=0,
                      ax=axes[i], show=False)
        axes[i].set_title(f"{gene}\n({cell_type})", fontweight='bold', fontsize=18)
    else:
        axes[i].text(0.5, 0.5, 'Marker Not Found', ha='center', va='center')

# Uniformly clean up all axis lines
for ax in axes:
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.axis('off')

fig.suptitle("Fig 5C. Spatial Co-localization of Intracellular GEPs and TME Niches",
             fontsize=26, fontweight='bold', y=1.02)

# ==============================================================================
# 6. Save to disk
# ==============================================================================
OUT_PLOT = os.path.join(PANEL_PIC_DIR, "Fig5C_SingleSlice_TME_Coloc.svg")

# Export an extremely lightweight, clean academic-grade SVG
plt.savefig(OUT_PLOT, bbox_inches='tight', transparent=True, dpi=300)
plt.savefig(OUT_PLOT.replace('.svg', '.png'), dpi=300, bbox_inches='tight')
plt.close('all')

print(f"\nThe lightweight honeycomb Fig 5C spatial mapping figure has been generated successfully.")
print(f"Output path: {OUT_PLOT}")
print(f"Tuning tip: if your single-cell density is very high and causes slight visual overlap at the hexagon edges, you can reduce hex_size = 2.8 slightly to around 2.5.")
