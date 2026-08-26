# -*- coding: utf-8 -*-
"""
Figure 3D - Boxplots of core conserved receptor (CD44, EGFR, PTPRF) expression
across Neftel malignant subtypes in primary tissue versus organoids, with
Mann-Whitney significance annotation, for the Cancer Cell 2022 and Cell 2020
cohorts.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig3D_Receptor_Boxplot.py
"""
import os
import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import scipy.sparse
from gprofiler import GProfiler
import warnings

warnings.filterwarnings("ignore")
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['backend'] = 'SVG'

# ==============================================================================
# 0. Paths and intersection-target loading (Dual-Discovery)
# ==============================================================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
DATA_DIR_CC22 = os.path.join(PROJECT_ROOT, "data", "Cancer_Cell_2022", "CancerCell_2022_Raw")
DATA_DIR_C20 = os.path.join(PROJECT_ROOT, "data", "Cell_2020", "Cell2020_Raw")
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")

# Core logic: read the strongly conserved dual-cohort intersection
CONSERVED_CSV = os.path.join(MANUSCRIPT_DIR, "Fig3_Dual_Cohort_Conserved_CCC.csv")

if not os.path.exists(CONSERVED_CSV):
    raise FileNotFoundError("Intersection file not found; please run Fig3B first to generate the intersection!")

ccc_df = pd.read_csv(CONSERVED_CSV)
receptor_col = 'receptor_complex' if 'receptor_complex' in ccc_df.columns else 'receptor'

raw_receptors = ccc_df[receptor_col].dropna().unique().tolist()
all_receptors = list(set([g.upper() for r in raw_receptors for g in str(r).split('_')]))

# Precision targeting: keep only the 3 core receptors with the strongest storyline (MES/CD44, AC/EGFR, NPC2/PTPRF)
target_receptors = ['CD44', 'EGFR', 'PTPRF']
top_receptors = [r for r in target_receptors if r in all_receptors]
print(f"Extracted core conserved receptor targets: {top_receptors}")

# ==============================================================================
# 1. Independent cohort data loading and cleanup
# ==============================================================================
print("[1/3] Loading Cancer Cell 2022 data...")
adata_cc22 = sc.read_h5ad(os.path.join(DATA_DIR_CC22, "GSE173278_Malignant_ALL_GENES.h5ad"))
adata_cc22.obs['Model_Group'] = adata_cc22.obs['sample'].apply(lambda x: 'Primary Tissue' if 'tis' in str(x).lower() else ('Organoid' if 'org' in str(x).lower() else 'Other'))

if any(str(x).upper().startswith('ENSG') for x in adata_cc22.var_names[:10]):
    clean_vars = [str(x).split('.')[0].upper() for x in adata_cc22.var_names]
    conv = GProfiler(return_dataframe=True).convert(organism='hsapiens', query=clean_vars, target_namespace='HGNC')
    mapping = {str(r['incoming']): str(r['name']) for _, r in conv.iterrows() if str(r['name']) not in ['nan', 'None']}
    adata_cc22.var_names = [mapping.get(v, v) for v in clean_vars]
adata_cc22.var_names = adata_cc22.var_names.str.upper()
adata_cc22.var_names_make_unique()

print("[2/3] Loading Cell 2020 data...")
adata_c20 = sc.read_h5ad(os.path.join(DATA_DIR_C20, "GSE141946_Malignant_Purified_CNV.h5ad"))
adata_c20.obs['Model_Group'] = adata_c20.obs['Timepoint'].apply(lambda x: 'Primary Tissue' if str(x) == 'Tumor' else 'Organoid')
adata_c20.var_names = adata_c20.var_names.str.upper()
adata_c20.var_names_make_unique()

valid_receptors = [g for g in top_receptors if g in adata_cc22.var_names and g in adata_c20.var_names]
subtypes = ['MES1_like', 'MES2_like', 'AC_like', 'OPC_like', 'NPC1_like', 'NPC2_like']
clean_subtype_labels = [s.replace('_like', '') for s in subtypes]

# ==============================================================================
# 2. Automated significance annotation and mixed-rendering boxplot function
# ==============================================================================
def draw_cohort_boxplots(adata, cohort_name, file_suffix):
    ad = adata[adata.obs['Neftel_Subtype'].isin(subtypes) & adata.obs['Model_Group'].isin(['Primary Tissue', 'Organoid']), valid_receptors].copy()

    expr_matrix = ad.X.toarray() if scipy.sparse.issparse(ad.X) else ad.X
    expr_df = pd.DataFrame(expr_matrix, columns=valid_receptors, index=ad.obs_names)

    expr_df['Model_Group'] = ad.obs['Model_Group'].values
    expr_df['Neftel_Subtype'] = ad.obs['Neftel_Subtype'].values

    ncols = len(valid_receptors)
    fig, axes = plt.subplots(1, ncols, figsize=(4.5 * ncols, 4.5), squeeze=False)
    axes = axes.flatten()
    plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 11})

    # Core fix: define mixed-rendering properties. rasterized=True turns the scatter points into a bitmap, greatly reducing lag in Illustrator.
    rasterized_flierprops = dict(
        marker='o',
        markersize=1.5,
        markeredgecolor='none',
        markerfacecolor='gray',
        alpha=0.4,
        rasterized=True
    )

    for i, receptor in enumerate(valid_receptors):
        ax = axes[i]

        # Draw the boxplot, injecting rasterized_flierprops
        sns.boxplot(data=expr_df, x='Neftel_Subtype', y=receptor, hue='Model_Group',
                    hue_order=['Primary Tissue', 'Organoid'],
                    palette={'Primary Tissue': '#365ba4', 'Organoid': '#f28a30'},
                    order=subtypes, ax=ax, linewidth=1.1, width=0.6,
                    flierprops=rasterized_flierprops)

        y_max = expr_df[receptor].max()
        y_range = y_max - expr_df[receptor].min()

        for idx, st in enumerate(subtypes):
            g1 = expr_df[(expr_df['Neftel_Subtype'] == st) & (expr_df['Model_Group'] == 'Primary Tissue')][receptor]
            g2 = expr_df[(expr_df['Neftel_Subtype'] == st) & (expr_df['Model_Group'] == 'Organoid')][receptor]

            if len(g1) > 3 and len(g2) > 3:
                stat, p_val = stats.mannwhitneyu(g1, g2, alternative='two-sided')
                if pd.notna(p_val) and p_val < 0.05:
                    sig = '***' if p_val < 0.001 else ('**' if p_val < 0.01 else '*')
                    ax.text(idx, y_max + y_range * 0.02, sig, ha='center', va='bottom',
                            fontweight='bold', fontsize=14, color='#e74c3c')

        ax.set_title(f"{receptor} ({cohort_name})", fontweight='bold', fontsize=15, pad=15)
        ax.set_xlabel("")
        ax.set_ylabel("Log-normalized Expression" if i == 0 else "", fontsize=12)
        ax.set_xticklabels(clean_subtype_labels, rotation=30, ha='right', fontweight='bold')
        ax.set_ylim(top=y_max + y_range * 0.15)

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(1.1)
        ax.spines['bottom'].set_linewidth(1.1)

        if i == 0:
            ax.legend(loc='upper right', frameon=False, fontsize=10)
        else:
            if ax.get_legend() is not None: ax.get_legend().remove()

    plt.tight_layout()
    out_path = os.path.join(PANEL_PIC_DIR, f"Fig3_PanelD_{file_suffix}_Boxplot.svg")

    # Core fix: even though the output is SVG, adding dpi=300 ensures that the rasterized scatter points retain 300-dpi high-resolution print quality.
    plt.savefig(out_path, format='svg', bbox_inches='tight', transparent=True, dpi=300)
    plt.close()
    print(f"Generated {cohort_name} targeted-receptor boxplot -> {out_path}")

print("[3/3] Independently performing the statistical computation and vector rendering...")
draw_cohort_boxplots(adata_cc22, "Cancer Cell 2022", "CC22")
draw_cohort_boxplots(adata_c20, "Cell 2020", "C20")
print("Perfectly wrapped up! Align and stitch the two figure groups together in Illustrator.")
