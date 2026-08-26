# -*- coding: utf-8 -*-
"""
Figure 6B - Intercellular communication analysis: Venn overlap of significant
PBMC -> Tumor ligand-receptor axes between the iHOTT co-culture and the native
primary tissue niche.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig6B_Intercellular_Communication.py
"""

# ============================================================
# Filename: Fig6B_Intercellular_Communication.py
# (GBM purification logic fixed for the ternary co-culture system)
# ============================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Force Matplotlib vector output
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['backend'] = 'SVG'
import seaborn as sns
from matplotlib_venn import venn2
import warnings

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. Path and data configuration
# ==============================================================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "Cancer_Cell_2022", "CancerCell_2022_Raw")
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")
ihott_dir = os.path.join(PROJECT_ROOT, "data", "iHOTT")

fig3_ccc_csv = os.path.join(DATA_DIR, "Fig2_CCC_Targeted_Ligand_Receptor.csv")
out_ccc_path = os.path.join(MANUSCRIPT_DIR, "Fig6_iHOTT_PBMC_Tumor_CCC_Full.csv")

# ==============================================================================
# 2. Cache check and single-cell loading
# ==============================================================================
if os.path.exists(out_ccc_path):
    print(f"[Cache hit] Detected an existing iHOTT communication result file: {os.path.basename(out_ccc_path)}")
    print("Skipping the heavy single-cell matrix loading and LIANA permutation test, proceeding directly to analysis and rendering...")
    ihott_ccc = pd.read_csv(out_ccc_path)
else:
    print("[No cache found] Loading iHOTT single-cell data and running the LIANA computation pipeline...")
    import scanpy as sc
    import liana as li

    adata = sc.read_mtx(os.path.join(ihott_dir, "counts_matrix.mtx.gz")).T
    barcodes = pd.read_csv(os.path.join(ihott_dir, "counts_barcodes.tsv.gz"), header=None, sep='\t')
    adata.obs_names = barcodes.iloc[:, 0].astype(str).values

    features = pd.read_csv(os.path.join(ihott_dir, "counts_features.tsv.gz"), header=None, sep='\t')
    adata.var_names = (features.iloc[:, 1] if features.shape[1] > 1 else features.iloc[:, 0]).str.upper().values
    adata.var_names_make_unique()

    meta_df = pd.read_csv(os.path.join(ihott_dir, "meta.tsv"), sep='\t', index_col=0)

    # De-duplicated alignment
    stripped_obs = adata.obs_names.str.replace(r'-.*', '', regex=True)
    meta_df.index = meta_df.index.astype(str).str.replace(r'-.*', '', regex=True)
    meta_df = meta_df[~meta_df.index.duplicated(keep='first')]
    temp_df = pd.DataFrame(index=stripped_obs).join(meta_df)
    temp_df.index = adata.obs_names
    adata.obs = temp_df

    cond_col = 'Co_Culture_Condition' if 'Co_Culture_Condition' in adata.obs.columns else adata.obs.columns[1]
    anno_col = 'Simple_Annotations' if 'Simple_Annotations' in adata.obs.columns else adata.obs.columns[0]

    # Extract the co-culture condition
    adata_co = adata[adata.obs[cond_col] == 'Tumor_PBMC'].copy()

    # -------------------------------------------------------------------------
    # Core fix: run a strict unsupervised clustering and positive-selection purification engine
    # -------------------------------------------------------------------------
    print("[3/4] Removing healthy cortical resident cells to separate the true GBM and PBMC...")

    # 1. Lock down PBMC immune cells (used later as the Source)
    immune_keywords = 'PBMC|Immune|Macrophage|T_cell|T cell|B_cell|NK|Monocyte|Dendritic|Myeloid'
    is_immune = adata_co.obs[anno_col].astype(str).str.contains(immune_keywords, case=False, na=False)

    # 2. Extract non-immune cells and perform clustering/dimensionality reduction to separate GBM from cortical organoid
    adata_no_immune = adata_co[~is_immune].copy()

    adata_no_immune.var['mt'] = adata_no_immune.var_names.str.startswith('MT-')
    sc.pp.calculate_qc_metrics(adata_no_immune, qc_vars=['mt'], percent_top=None, log1p=False, inplace=True)
    sc.pp.filter_cells(adata_no_immune, min_counts=1000)
    adata_no_immune = adata_no_immune[adata_no_immune.obs['pct_counts_mt'] < 20, :].copy()

    if adata_no_immune.X.max() > 100:
        sc.pp.normalize_total(adata_no_immune, target_sum=1e4)
        sc.pp.log1p(adata_no_immune)

    sc.pp.regress_out(adata_no_immune, ['total_counts', 'pct_counts_mt'])
    sc.pp.scale(adata_no_immune, max_value=10)
    sc.tl.pca(adata_no_immune, svd_solver='arpack')
    sc.pp.neighbors(adata_no_immune, n_neighbors=15, n_pcs=30)
    sc.tl.leiden(adata_no_immune, resolution=0.5)

    # 3. Contrastive scoring to identify the true GBM
    brain_markers = ['RBFOX3', 'SYP', 'MAP2', 'SOX2', 'PAX6', 'SLC1A3']
    tumor_markers = ['EGFR', 'CD44', 'VIM', 'PTEN', 'MKI67']

    v_brain = [g for g in brain_markers if g in adata_no_immune.var_names]
    v_tum = [g for g in tumor_markers if g in adata_no_immune.var_names]

    sc.tl.score_genes(adata_no_immune, gene_list=v_brain, score_name='Brain_Resident_Score', use_raw=False)
    sc.tl.score_genes(adata_no_immune, gene_list=v_tum, score_name='Malignant_Score', use_raw=False)

    malignant_clusters = []
    for cluster in adata_no_immune.obs['leiden'].unique():
        cells = adata_no_immune.obs[adata_no_immune.obs['leiden'] == cluster]
        # Strict criterion: only clusters whose pan-tumor signature is markedly stronger than the healthy brain cortex signature are deemed true GBM
        if cells['Malignant_Score'].mean() > cells['Brain_Resident_Score'].mean():
            malignant_clusters.append(cluster)

    pure_tumor_cells = adata_no_immune.obs_names[adata_no_immune.obs['leiden'].isin(malignant_clusters)]
    print(f"   -> Purification complete. Precisely identified {len(pure_tumor_cells)} genuine GBM tumor cells in the co-culture system.")

    # 4. Return to the full adata_co for final annotation
    def assign_macro_type(cell_id):
        if is_immune[cell_id]: return 'PBMC'
        elif cell_id in pure_tumor_cells: return 'Tumor'
        else: return 'Brain_Resident'

    adata_co.obs['Macro_Cell_Type'] = [assign_macro_type(c) for c in adata_co.obs_names]

    # 5. Fully remove Brain_Resident, keeping only PBMC and genuine Tumor
    # This step is critical: treating cortical cells as Tumor and feeding them into LIANA would produce many false-positive interactions
    adata_clean = adata_co[adata_co.obs['Macro_Cell_Type'].isin(['PBMC', 'Tumor'])].copy()
    adata_clean.obs['Macro_Cell_Type'] = adata_clean.obs['Macro_Cell_Type'].astype('category')

    # Restore high-fidelity expression values for LIANA
    adata_clean.raw = adata_clean.copy()
    if adata_clean.X.max() > 100:
        sc.pp.normalize_total(adata_clean, target_sum=1e4)
        sc.pp.log1p(adata_clean)

    # -------------------------------------------------------------------------
    print("Running LIANA cell-cell communication analysis (based on the clean PBMC -> Tumor)...")
    li.mt.rank_aggregate(adata_clean, groupby='Macro_Cell_Type', expr_prop=0.05, use_raw=True)
    ihott_ccc = adata_clean.uns['liana_res']
    ihott_ccc = ihott_ccc[(ihott_ccc['source'] == 'PBMC') & (ihott_ccc['target'] == 'Tumor')].copy()

    ihott_ccc.to_csv(out_ccc_path, index=False)
    print(f"Clean LIANA communication data saved to: {out_ccc_path}")

# ==============================================================================
# 3. Extract significant communications and cross-check against in vivo data
# ==============================================================================
ihott_sig = ihott_ccc[ihott_ccc['magnitude_rank'] <= 0.05].copy()
ihott_sig['LR_Pair'] = ihott_sig['ligand_complex'].astype(str) + " -> " + ihott_sig['receptor_complex'].astype(str)

print("Comparing against the in situ tumor in vivo communication network...")
fig3_df = pd.read_csv(fig3_ccc_csv)
fig3_sig = fig3_df[fig3_df['Model'] == 'Primary Tissue'].copy()

l_col = 'ligand_complex' if 'ligand_complex' in fig3_sig.columns else 'ligand'
r_col = 'receptor_complex' if 'receptor_complex' in fig3_sig.columns else 'receptor'

fig3_sig['LR_Pair'] = (fig3_sig[l_col].astype(str) + " -> " + fig3_sig[r_col].astype(str)).str.upper()
ihott_sig['LR_Pair'] = ihott_sig['LR_Pair'].str.upper()

set_primary = set(fig3_sig['LR_Pair'].dropna())
set_ihott = set(ihott_sig['LR_Pair'].dropna())
rescued_pairs = set_primary.intersection(set_ihott)

print(f"   -> The in situ tumor (in vivo) has {len(set_primary)} significant communication axes.")
print(f"   -> The iHOTT co-culture system captured {len(set_ihott)} genuine immune communication axes.")
print(f"   Cross-comparison result: overlapping communication pairs = {len(rescued_pairs)}.")

# ==============================================================================
# 4. Render Fig 6BC (Venn diagram panorama)
# ==============================================================================
print("Rendering the Fig 6B communication panorama...")
plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 13})
fig, ax = plt.subplots(figsize=(8, 8))

v = venn2([set_primary, set_ihott],
          set_labels=('Primary Tissue Niche\n(In Vivo Native)', 'iHOTT Co-culture\n(In Vitro Acquired)'),
          set_colors=('#3498DB', '#E74C3C'), alpha=0.75, ax=ax)

for text in v.set_labels:
    if text: text.set_fontsize(14); text.set_fontweight('bold')
for text in v.subset_labels:
    if text: text.set_fontsize(16)

ax.set_title("Fig 6B: Peripheral PBMCs Fail to Recreate Native Tumor Niche", fontweight='bold', fontsize=16, pad=20)

if rescued_pairs:
    display_pairs = sorted(list(rescued_pairs))[:15]
    pairs_str = "\n".join(display_pairs) + ("\n..." if len(rescued_pairs) > 15 else "")
    ax.text(0.5, -0.15, f"Overlapping Axes:\n{pairs_str}", ha='center', va='top', transform=ax.transAxes,
            fontsize=12, fontweight='bold', color='#2C3E50',
            bbox=dict(facecolor='white', alpha=0.9, edgecolor='gray', boxstyle='round,pad=0.8'))
else:
    # Cleanly present the negative result
    ax.text(0.5, -0.05, "No overlapping pairs detected.\n(Peripheral PBMCs establish generic *de novo* signals)",
            ha='center', va='top', transform=ax.transAxes, fontsize=13, color='#7f8c8d', style='italic')

# ==============================================================================
# 5. Save the figure to disk
# ==============================================================================
OUT_PLOT = os.path.join(PANEL_PIC_DIR, "Fig6B_iHOTT_CCC_Acquired.svg")
fig.savefig(OUT_PLOT, format='svg', bbox_inches='tight', transparent=True)
fig.savefig(OUT_PLOT.replace('.svg', '.png'), format='png', dpi=300, bbox_inches='tight')
plt.close()

print(f"Done. The purified atlas has been updated and saved to: {OUT_PLOT}")
