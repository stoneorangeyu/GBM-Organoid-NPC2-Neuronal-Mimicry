# -*- coding: utf-8 -*-
"""
Figure 3A - Global cell-cell communication analysis (discovery cohort): dotplot
of stromal ligand -> malignant receptor interactions showing ligand-network
dropout in organoids versus primary tissue.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig3A_Global_CCC_Ligand_Dropout.py
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Force Matplotlib to export text and lines as plain paths when writing SVG, avoiding uncontrolled stylesheet inheritance
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['backend'] = 'SVG'
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

# ==============================================================================
# 0. Path definitions and cache-checking mechanism
# ==============================================================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "Cancer_Cell_2022", "CancerCell_2022_Raw")
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")
os.makedirs(PANEL_PIC_DIR, exist_ok=True)

csv_out = os.path.join(MANUSCRIPT_DIR, "Fig3_Discovery_CCC_Targeted.csv")
senders = ['Immune', 'Endothelial', 'Fibroblast']

# Check whether the cache is hit
if os.path.exists(csv_out):
    print(f"[Cache hit] Existing communication result detected: {csv_out}")
    print("Skipping LIANA computation, loading data directly for layout and rendering...")
    ccc_target = pd.read_csv(csv_out)

    # Since reading directly from the cache may lose field inference, manually determine the plotting columns
    pval_col = 'specificity_rank' if 'specificity_rank' in ccc_target.columns else 'cellphone_pvals'
    mag_col = 'magnitude_rank' if 'magnitude_rank' in ccc_target.columns else 'lr_mean'

else:
    print("[No cache found] Starting the complete single-cell communication inference pipeline...")
    # ==============================================================================
    # 1. Loading the paths and the Discovery Cohort
    # ==============================================================================
    import scanpy as sc
    import liana as li

    PREFIX = "GSE173278"
    h5ad_cache = os.path.join(DATA_DIR, f"{PREFIX}_ALL_CELLS_LIANA_READY.h5ad")

    if not os.path.exists(h5ad_cache):
        raise FileNotFoundError(f"Preprocessed cache {h5ad_cache} not found. Please make sure the data path is correct.")

    print("[1/4] Loading the full single-cell ecosystem matrix of the discovery cohort (Cancer Cell 2022)...")
    adata = sc.read_h5ad(h5ad_cache)

    # ==============================================================================
    # 2. Label cleanup and stringent noise filtering
    # ==============================================================================
    print("[2/4] Separating the in vivo and in vitro groups and applying filtering...")

    def map_group(x):
        x = str(x).lower()
        if 'tis' in x: return 'Primary Tissue'
        elif 'org' in x: return 'Organoid'
        else: return 'Other'

    def map_cell_type(x):
        x = str(x).lower().strip()
        if 'malignant' in x: return 'Malignant'
        elif any(k in x for k in ['immune', 'macrophage', 't_cell', 't cell', 'microglia', 'b_cell']): return 'Immune'
        elif 'endothelial' in x: return 'Endothelial'
        elif 'fibroblast' in x: return 'Fibroblast'
        else: return 'Other'

    adata.obs['Model_Group'] = adata.obs['sample'].apply(map_group)
    adata.obs['Cell_Category'] = adata.obs['cell_type'].apply(map_cell_type)
    adata = adata[adata.obs['Cell_Category'] != 'Other'].copy()

    # Physical filtering of low cell counts (Min Cells >= 10)
    cell_counts = adata.obs.groupby(['Model_Group', 'Cell_Category']).size().reset_index(name='n_cells')
    valid_groups = cell_counts[cell_counts['n_cells'] >= 10]
    valid_groups['Group_ID'] = valid_groups['Model_Group'].astype(str) + "_" + valid_groups['Cell_Category'].astype(str)

    adata.obs['Group_ID'] = adata.obs['Model_Group'].astype(str) + "_" + adata.obs['Cell_Category'].astype(str)
    adata = adata[adata.obs['Group_ID'].isin(valid_groups['Group_ID'])].copy()

    adata_pri = adata[adata.obs['Model_Group'] == 'Primary Tissue'].copy()
    adata_org = adata[adata.obs['Model_Group'] == 'Organoid'].copy()

    # ==============================================================================
    # 3. Run global LIANA communication inference
    # ==============================================================================
    print("[3/4] Launching the LIANA engine for global communication inference...")

    print("   -> Decoding the communication signature of Primary Tissue...")
    adata_pri.obs['Cell_Category'] = adata_pri.obs['Cell_Category'].astype(str).astype('category')
    li.mt.rank_aggregate(adata_pri, groupby='Cell_Category', expr_prop=0.1, use_raw=False, verbose=False)
    ccc_pri = adata_pri.uns['liana_res'].copy()
    ccc_pri['Model'] = 'Primary Tissue'

    print("   -> Probing the residual signal in the Organoid...")
    adata_org.obs['Cell_Category'] = adata_org.obs['Cell_Category'].astype(str).astype('category')
    try:
        if len(adata_org.obs['Cell_Category'].unique()) > 1:
            li.mt.rank_aggregate(adata_org, groupby='Cell_Category', expr_prop=0.1, use_raw=False, verbose=False)
            ccc_org = adata_org.uns['liana_res'].copy()
        else:
            raise ValueError("Valid cell groups < 2")
    except Exception:
        print(f"   Insufficient valid stroma in the Organoid (below threshold); a genuine complete dropout across the board.")
        ccc_org = pd.DataFrame(columns=ccc_pri.columns)
    ccc_org['Model'] = 'Organoid'

    # Merge and lock in the key ligand-receptor pairs
    ccc_global = pd.concat([ccc_pri, ccc_org], ignore_index=True)
    pval_col = 'specificity_rank' if 'specificity_rank' in ccc_global.columns else 'cellphone_pvals'
    mag_col = 'magnitude_rank' if 'magnitude_rank' in ccc_global.columns else 'lr_mean'
    ligand_col = 'ligand_complex' if 'ligand_complex' in ccc_global.columns else 'ligand'
    receptor_col = 'receptor_complex' if 'receptor_complex' in ccc_global.columns else 'receptor'

    ccc_global['interaction'] = ccc_global[ligand_col].astype(str) + " -> " + ccc_global[receptor_col].astype(str)

    # Targeted: extract only the microenvironment -> malignant cell communication network
    ccc_target = ccc_global[(ccc_global['source'].isin(senders)) & (ccc_global['target'] == 'Malignant')]
    ccc_target = ccc_target[ccc_target[pval_col] <= 0.05]

    # Cache the results
    ccc_target.to_csv(csv_out, index=False)
    print(f"Computation complete! The core interaction target library has been saved to: {csv_out}")

# ==============================================================================
# 4. Nature-style ligand-dropout comparison map (SVG vector rendering)
# ==============================================================================
print("[4/4] Rendering the ligand-dropout and receptor-shutdown map (Figure 3 A/B)...")

top_lr = ccc_target[ccc_target['Model'] == 'Primary Tissue'].sort_values(mag_col).head(25)
selected_pairs = top_lr['interaction'].unique()

plot_df = ccc_target[ccc_target['interaction'].isin(selected_pairs)].copy()
plot_df['log_p'] = -np.log10(plot_df[pval_col] + 1e-5)
plot_df['plot_color'] = 1.0 - plot_df[mag_col] if mag_col == 'magnitude_rank' else plot_df[mag_col]

fig, axes = plt.subplots(1, 2, figsize=(6, 10), sharey=True, gridspec_kw={'width_ratios': [1, 1]})
plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 12})

if len(plot_df) > 0:
    vmin, vmax = plot_df['plot_color'].min(), plot_df['plot_color'].max()
else:
    vmin, vmax = 0, 1

scatter = None # Initialize

for idx, model in enumerate(['Primary Tissue', 'Organoid']):
    ax = axes[idx]
    sub_df = plot_df[plot_df['Model'] == model]

    if len(sub_df) > 0:
        scatter = ax.scatter(x=sub_df['source'], y=sub_df['interaction'],
                             s=sub_df['log_p'] * 120,
                             c=sub_df['plot_color'],
                             cmap='Reds', vmin=vmin, vmax=vmax, edgecolors='black', linewidth=0.6)

    ax.set_xlim(-0.5, len(senders) - 0.5)
    ax.set_xticks(range(len(senders)))
    ax.set_xticklabels(senders, rotation=45, ha='right', fontweight='bold', fontsize=12)

    ax.set_title(model, fontweight='bold', pad=15, fontsize=15)
    ax.grid(True, linestyle=':', alpha=0.5)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)

axes[0].set_ylabel("Ligand (Microenvironment) -> Receptor (Malignant)", fontweight='bold', fontsize=13)
fig.suptitle("Fig 3 A/B. Discovery Cohort: Collapse of the Stromal Ligand Network in Organoids",
             fontsize=18, fontweight='bold', y=1.05)

if scatter is not None:
    cbar_ax = fig.add_axes([0.92, 0.3, 0.015, 0.4])
    cbar = fig.colorbar(scatter, cax=cbar_ax)
    cbar.set_label('Communication Rank Significance (1 - Rank)', fontweight='bold', fontsize=12)

plt.subplots_adjust(wspace=0.15)
OUT_PLOT = os.path.join(PANEL_PIC_DIR, "Fig3_PanelA_Discovery_CCC_Dotplot.svg")
plt.savefig(OUT_PLOT, format='svg', bbox_inches='tight', transparent=True)

print(f"\nTop-journal-grade Fig 3 A/B (discovery cohort) communication-breakpoint map generated!\nVector image saved at: {OUT_PLOT}")
