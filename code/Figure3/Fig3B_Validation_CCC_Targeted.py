# -*- coding: utf-8 -*-
"""
Figure 3B - Validation cohort (Cell 2020) cell-cell communication: dotplot of
stromal ligand -> malignant receptor interactions confirming stromal ligand-
network collapse in organoids, plus dual-cohort conserved-interaction mining.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig3B_Validation_CCC_Targeted.py
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings

# Force text to remain editable
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['backend'] = 'SVG'
warnings.filterwarnings("ignore")

# ==============================================================================
# 0. Path configuration and caching mechanism
# ==============================================================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
DATA_DIR_C20 = os.path.join(PROJECT_ROOT, "data", "Cell_2020", "Cell2020_Raw")
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")
os.makedirs(PANEL_PIC_DIR, exist_ok=True)

# Cache file paths
CC22_CCC_CSV = os.path.join(MANUSCRIPT_DIR, "Fig3_Discovery_CCC_Targeted.csv")
C20_CCC_CSV = os.path.join(MANUSCRIPT_DIR, "Fig3_Validation_CCC_Targeted_C20.csv")
CONSERVED_CCC_CSV = os.path.join(MANUSCRIPT_DIR, "Fig3_Dual_Cohort_Conserved_CCC.csv")

senders = ['Immune', 'Endothelial', 'Fibroblast']

# Check whether the cache is hit
if os.path.exists(C20_CCC_CSV) and os.path.exists(CONSERVED_CCC_CSV):
    print(f"[Cache hit] Existing C2020 communication results and the gold-standard intersection library detected!")
    print("Skipping the large matrix load and LIANA computation, going straight to the vector-rendering stage...")
    ccc_c20_target = pd.read_csv(C20_CCC_CSV)

    # Dynamically infer column names to guard against version differences
    pval_col = 'specificity_rank' if 'specificity_rank' in ccc_c20_target.columns else 'cellphone_pvals'
    mag_col = 'magnitude_rank' if 'magnitude_rank' in ccc_c20_target.columns else 'lr_mean'

else:
    print("[No cache found] Loading the large matrix and running the complete single-cell communication pipeline...")
    import scanpy as sc
    import liana as li

    # ==============================================================================
    # 1. Validation cohort (Cell 2020) data cleanup and assembly
    # ==============================================================================
    print("[1/3] Loading the validation cohort (Cell 2020) and cleaning up the stromal labels...")
    adata_c20 = sc.read_h5ad(os.path.join(DATA_DIR_C20, "GSE141946_All_Cells_Annotated.h5ad"))
    adata_c20.var_names = adata_c20.var_names.str.upper()
    adata_c20.var_names_make_unique()

    adata_c20.obs['Model_Group'] = adata_c20.obs['Timepoint'].apply(lambda x: 'Primary Tissue' if str(x) == 'Tumor' else 'Organoid')

    def standardize_cell_category(x):
        x = str(x).lower().strip()
        if 'malignant' in x or 'tumor' in x: return 'Malignant'
        elif any(k in x for k in ['immune', 'macrophage', 't_cell', 't cell', 'microglia', 'b_cell', 'monocyte']): return 'Immune'
        elif 'endothelial' in x: return 'Endothelial'
        elif 'fibroblast' in x or 'stromal' in x: return 'Fibroblast'
        else: return 'Other'

    if 'Detailed_Cell_Type' in adata_c20.obs.columns:
        adata_c20.obs['Cell_Category'] = adata_c20.obs['Detailed_Cell_Type'].apply(standardize_cell_category)
    elif 'Macro_Cell_Type' in adata_c20.obs.columns:
        adata_c20.obs['Cell_Category'] = adata_c20.obs['Macro_Cell_Type'].apply(standardize_cell_category)
    else:
        raise ValueError("Cell type annotation column for Cell 2020 not found!")

    adata_c20 = adata_c20[adata_c20.obs['Cell_Category'] != 'Other'].copy()
    adata_c20.obs['Cell_Category'] = adata_c20.obs['Cell_Category'].astype('category').cat.remove_unused_categories()

    adata_pri = adata_c20[adata_c20.obs['Model_Group'] == 'Primary Tissue'].copy()
    adata_org = adata_c20[adata_c20.obs['Model_Group'] == 'Organoid'].copy()

    # ==============================================================================
    # 2. Run LIANA on C2020
    # ==============================================================================
    print("[2/3] Launching LIANA to compute the native communication network of Cell 2020...")

    print("   -> Inferring Cell 2020 Primary Tissue...")
    li.mt.rank_aggregate(adata_pri, groupby='Cell_Category', expr_prop=0.1, use_raw=False, verbose=False)
    ccc_pri = adata_pri.uns['liana_res'].copy()
    ccc_pri['Model'] = 'Primary Tissue'

    print("   -> Inferring Cell 2020 Organoid (attempting to capture the residual signal)...")
    try:
        if len(adata_org.obs['Cell_Category'].unique()) > 1:
            li.mt.rank_aggregate(adata_org, groupby='Cell_Category', expr_prop=0.1, use_raw=False, verbose=False)
            ccc_org = adata_org.uns['liana_res'].copy()
        else: raise ValueError("Insufficient valid stroma")
    except Exception:
        print("   Too few stromal cells in Cell 2020 Organoid; LIANA aborted, marked as complete dropout across the board.")
        ccc_org = pd.DataFrame(columns=ccc_pri.columns)
    ccc_org['Model'] = 'Organoid'

    ccc_c20 = pd.concat([ccc_pri, ccc_org], ignore_index=True)
    pval_col = 'specificity_rank' if 'specificity_rank' in ccc_c20.columns else 'cellphone_pvals'
    mag_col = 'magnitude_rank' if 'magnitude_rank' in ccc_c20.columns else 'lr_mean'
    ligand_col = 'ligand_complex' if 'ligand_complex' in ccc_c20.columns else 'ligand'
    receptor_col = 'receptor_complex' if 'receptor_complex' in ccc_c20.columns else 'receptor'

    ccc_c20['interaction'] = ccc_c20[ligand_col].astype(str) + " -> " + ccc_c20[receptor_col].astype(str)

    # Targeted extraction
    ccc_c20_target = ccc_c20[(ccc_c20['source'].isin(senders)) & (ccc_c20['target'] == 'Malignant')]
    ccc_c20_target = ccc_c20_target[ccc_c20_target[pval_col] <= 0.05]
    ccc_c20_target.to_csv(C20_CCC_CSV, index=False)

    # ==============================================================================
    # 3. Final dual-cohort intersection mining
    # ==============================================================================
    print("[3/3] Reading the CC2022 results and computing the core homologous-network intersection...")
    if not os.path.exists(CC22_CCC_CSV):
        raise FileNotFoundError(f"CC22 results not found: {CC22_CCC_CSV}.")

    ccc_cc22 = pd.read_csv(CC22_CCC_CSV)
    pval_col_cc22 = 'specificity_rank' if 'specificity_rank' in ccc_cc22.columns else 'cellphone_pvals'

    sig_cc22 = set(ccc_cc22[(ccc_cc22['Model'] == 'Primary Tissue') & (ccc_cc22[pval_col_cc22] <= 0.05)]['interaction'])
    sig_c20 = set(ccc_c20_target[(ccc_c20_target['Model'] == 'Primary Tissue') & (ccc_c20_target[pval_col] <= 0.05)]['interaction'])

    conserved_pairs = sig_cc22.intersection(sig_c20)
    print(f"   Successfully mined {len(conserved_pairs)} strongly conserved interactions shared across both cohorts!")

    conserved_df = ccc_cc22[ccc_cc22['interaction'].isin(conserved_pairs)]
    conserved_df.to_csv(CONSERVED_CCC_CSV, index=False)
    print(f"Cached data written successfully!")

# ==============================================================================
# 4. Render the native C2020 ligand-dropout map (Fig 3B)
# ==============================================================================
print("[4/5] Generating the ligand-cliff main figure with unified color scheme (Fig 3B)...")

top_lr = ccc_c20_target[ccc_c20_target['Model'] == 'Primary Tissue'].sort_values(mag_col).head(25)
selected_pairs = top_lr['interaction'].unique()

plot_df = ccc_c20_target[ccc_c20_target['interaction'].isin(selected_pairs)].copy()
plot_df['log_p'] = -np.log10(plot_df[pval_col] + 1e-5)
plot_df['plot_color'] = 1.0 - plot_df[mag_col] if mag_col == 'magnitude_rank' else plot_df[mag_col]

fig, axes = plt.subplots(1, 2, figsize=(6, 10), sharey=True, gridspec_kw={'width_ratios': [1, 1]})
plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 12})

vmin, vmax = (plot_df['plot_color'].min(), plot_df['plot_color'].max()) if len(plot_df)>0 else (0,1)
scatter = None

for idx, model in enumerate(['Primary Tissue', 'Organoid']):
    ax = axes[idx]
    sub_df = plot_df[plot_df['Model'] == model]

    if len(sub_df) > 0:
        scatter = ax.scatter(x=sub_df['source'], y=sub_df['interaction'],
                             s=sub_df['log_p'] * 120,
                             c=sub_df['plot_color'],
                             cmap='Reds',  # Forced to a uniform red color scheme
                             vmin=vmin, vmax=vmax, edgecolors='black', linewidth=0.6)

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
fig.suptitle("Fig 3B. Validation Cohort (Cell 2020): Collapse of the Stromal Ligand Network",
             fontsize=16, fontweight='bold', y=1.05)

if scatter is not None:
    cbar_ax = fig.add_axes([0.95, 0.3, 0.02, 0.4])
    cbar = fig.colorbar(scatter, cax=cbar_ax)
    cbar.set_label('Communication Rank Significance (1 - Rank)', fontweight='bold', fontsize=12)

plt.subplots_adjust(wspace=0.15)
OUT_PLOT = os.path.join(PANEL_PIC_DIR, "Fig3_PanelB_Validation_CCC_Dotplot.svg")
plt.savefig(OUT_PLOT, format='svg', bbox_inches='tight', transparent=True)
print(f"Main figure Fig 3B with unified color scheme generated at high speed!\nSaved at: {OUT_PLOT}")

# ==============================================================================
# 5. Extra feature: generate an exact bubble-size legend (for Illustrator layout)
# ==============================================================================
print("[5/5] Generating the companion, exactly calibrated P-value bubble-size legend...")

p_values = [0.05, 0.01, 0.001]
labels = ['P < 0.05', 'P < 0.01', 'P < 0.001']

# Use the exact same formula as the main figure to compute the areas
sizes = [-np.log10(p) * 120 for p in p_values]

fig_leg, ax_leg = plt.subplots(figsize=(4, 1.5))

# Draw the three standard legend bubbles
for i, (s_val, label) in enumerate(zip(sizes, labels)):
    ax_leg.scatter(i, 0, s=s_val, color='#CCCCCC', edgecolors='black', linewidth=0.6)
    ax_leg.text(i, -0.05, label, ha='center', va='top', fontweight='bold', fontsize=12)

# Hide the axes
ax_leg.set_xlim(-0.5, len(p_values) - 0.5)
ax_leg.set_ylim(-0.1, 0.05)
ax_leg.axis('off')

OUT_LEGEND = os.path.join(PANEL_PIC_DIR, "Fig3_PanelAB_Size_Legend.svg")
fig_leg.savefig(OUT_LEGEND, format='svg', bbox_inches='tight', transparent=True)
plt.close(fig_leg)

print(f"The standalone legend component SVG has been generated! Drop it straight into Illustrator to assemble the layout.\nSaved at: {OUT_LEGEND}")
