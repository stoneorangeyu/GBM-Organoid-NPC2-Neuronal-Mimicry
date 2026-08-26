# -*- coding: utf-8 -*-
"""
Figure 6D - Neuron co-culture validation of tumor-intrinsic GEP 1/2/6/9 responses via violin, ECDF, and responder bar plots

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig6D_Coculture_Validation_PanGEP.py
"""

import os
import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Force Matplotlib to export text and lines as pure paths in SVG
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['backend'] = 'SVG'

import seaborn as sns
from scipy.stats import mannwhitneyu
import warnings

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. Path configuration and gene-set loading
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

print("[1/5] Extracting the core driver genes of GEP 1, 2, 6, 9 from Table S1...")
table_s1_path = os.path.join(MANUSCRIPT_DIR, "Table_S1_GEP_Top50_Genes.csv")
if not os.path.exists(table_s1_path):
    raise FileNotFoundError(f"Could not find {table_s1_path}")

df_genes = pd.read_csv(table_s1_path)
gep_dict = {}
for gep in [1, 2, 6, 9]:
    col_name = f'GEP_{gep}'
    if col_name in df_genes.columns:
        gep_dict[gep] = [str(g).strip().upper() for g in df_genes[col_name].dropna() if str(g).strip() != 'nan']

# ==============================================================================
# 2. Load single-cell data and run strict QC
# ==============================================================================
print("\n[2/5] Loading the sparse matrix and running strict QC filtering...")
adata = sc.read_mtx(matrix_file).T

barcodes = pd.read_csv(barcodes_file, header=None, sep='\t')
features = pd.read_csv(features_file, header=None, sep='\t')

adata.obs_names = barcodes.iloc[:, 0].values
adata.var_names = (features.iloc[:, 1] if features.shape[1] > 1 else features.iloc[:, 0]).str.upper().values
adata.var_names_make_unique()

meta_df = pd.read_csv(samplesheet_file)
if 'Cell_barcode' in meta_df.columns:
    meta_df.set_index('Cell_barcode', inplace=True)
else:
    meta_df.set_index(meta_df.columns[0], inplace=True)
adata.obs = adata.obs.join(meta_df)
condition_col = 'Sample'

adata.var['mt'] = adata.var_names.str.startswith('MT-')
sc.pp.calculate_qc_metrics(adata, qc_vars=['mt'], percent_top=None, log1p=False, inplace=True)

sc.pp.filter_cells(adata, min_counts=1000)
adata = adata[adata.obs['pct_counts_mt'] < 20, :].copy()
print(f"   -> Number of cells after QC filtering: {adata.n_obs}")

# ==============================================================================
# 3. Advanced unsupervised clustering and precise purification
# ==============================================================================
print("\n[3/5] Running deep regression normalization and unsupervised-clustering-based tumor purification...")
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
v_chol = [g for g in chol_markers if g in adata.var_names]
v_tum = [g for g in tumor_markers if g in adata.var_names]

sc.tl.score_genes(adata, gene_list=v_chol, score_name='Cholinergic_Score', use_raw=True)
sc.tl.score_genes(adata, gene_list=v_tum, score_name='Tumor_Score', use_raw=True)

neuron_clusters = []
for cluster in adata.obs['leiden'].unique():
    cells = adata.obs[adata.obs['leiden'] == cluster]
    prop_co = cells[condition_col].astype(str).str.contains('CoCulture|Direct', case=False).mean()
    mean_chol = cells['Cholinergic_Score'].mean()
    mean_tum = cells['Tumor_Score'].mean()
    if prop_co > 0.5 and mean_chol > mean_tum:
        neuron_clusters.append(cluster)

mask_tumor = ~adata.obs['leiden'].isin(neuron_clusters)
adata_tumor = adata[mask_tumor].copy()
print(f"   -> Purification complete! Retained {adata_tumor.n_obs} tumor cells without loss.")

# ==============================================================================
# 4. Pan-GEP module-targeted scoring and condition mapping
# ==============================================================================
print("\n[4/5] Scoring the core modules on the purified tumor cells...")
for gep in [1, 2, 6, 9]:
    valid_genes = [g for g in gep_dict[gep] if g in adata_tumor.var_names]
    score_name = f'GEP{gep}_Score'
    if valid_genes:
        sc.tl.score_genes(adata_tumor, gene_list=valid_genes, score_name=score_name, use_raw=True)
    else:
        adata_tumor.obs[score_name] = 0

def map_condition(x):
    x_lower = str(x).lower()
    if 'cond' in x_lower or 'cm' in x_lower: return 'Tumor + CM\n(Paracrine Only)'
    elif 'coculture' in x_lower or 'direct' in x_lower: return 'Tumor + Neuron\n(Direct Contact)'
    elif 'gbo' in x_lower or 'tumor' in x_lower or 'gbm' in x_lower: return 'Tumor Only\n(Baseline)'
    else: return f"Unknown: {x}"

adata_tumor.obs['Condition'] = adata_tumor.obs[condition_col].apply(map_condition)
expected_conditions = ['Tumor Only\n(Baseline)', 'Tumor + CM\n(Paracrine Only)', 'Tumor + Neuron\n(Direct Contact)']
actual_conditions = [c for c in expected_conditions if c in adata_tumor.obs['Condition'].values]

plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 12})

# ==============================================================================
# 5. Loop to render the independent triple-panel figures
# ==============================================================================
print("\n[5/5] Rendering and saving the response triple-panel figures with statistical annotations...")
titles_desc = {
    1: 'Hypoxia / Core Stress', 2: 'Developmental Niche',
    6: 'Compensatory Neurogenesis', 9: 'Synaptic / Progenitor State'
}

# Single-hue gradient (light -> dark) aligned with the main color scheme of the Sankey plot
palettes = {
    1: sns.color_palette("Greys", len(actual_conditions)),
    2: sns.color_palette("mako", len(actual_conditions)),
    6: sns.color_palette("viridis", len(actual_conditions)),
    9: sns.color_palette("flare", len(actual_conditions))
}

for gep in [1, 2, 6, 9]:
    score_col = f'GEP{gep}_Score'
    if score_col not in adata_tumor.obs.columns or (adata_tumor.obs[score_col] == 0).all():
        continue

    df_plot = adata_tumor.obs[['Condition', score_col]].dropna()
    df_plot = df_plot[df_plot['Condition'].isin(actual_conditions)]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    curr_palette = palettes.get(gep, sns.color_palette("Set2", len(actual_conditions)))

    # --- A: Equal-width violin plot (with statistical annotations) ---
    ax_v = axes[0]
    try:
        sns.violinplot(data=df_plot, x='Condition', y=score_col, palette=curr_palette,
                       inner='quartile', density_norm='width', linewidth=1.5, ax=ax_v, order=actual_conditions)
    except:
        sns.violinplot(data=df_plot, x='Condition', y=score_col, palette=curr_palette,
                       inner='quartile', scale='width', linewidth=1.5, ax=ax_v, order=actual_conditions)

    # Automatically compute significance differences versus Baseline and draw standard statistical brackets
    baseline_cond = 'Tumor Only\n(Baseline)'
    if baseline_cond in actual_conditions:
        baseline_data = df_plot[df_plot['Condition'] == baseline_cond][score_col]
        y_max = df_plot[score_col].max()
        y_range = y_max - df_plot[score_col].min()

        # Set the starting height and step height of the brackets
        line_y_base = y_max + 0.05 * y_range
        step_y = 0.12 * y_range

        baseline_idx = actual_conditions.index(baseline_cond)
        current_step = 0

        for i, cond in enumerate(actual_conditions):
            if cond == baseline_cond:
                continue

            comp_data = df_plot[df_plot['Condition'] == cond][score_col]
            if len(baseline_data) > 0 and len(comp_data) > 0:
                _, p_val = mannwhitneyu(baseline_data, comp_data)

                # Apply the dual filtering strategy (P value + subpopulation effect size Q3)
                q3_diff = abs(baseline_data.median() - comp_data.median())
                effect_threshold = 0.02 * y_range # Dynamic threshold, based on the data range

                if p_val < 0.05 and q3_diff >= effect_threshold:
                    stars = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*'
                else:
                    stars = 'ns'

                # Draw the statistical bracket
                bar_y = line_y_base + (current_step * step_y)
                ax_v.plot([baseline_idx, baseline_idx, i, i],
                          [bar_y - 0.03*y_range, bar_y, bar_y, bar_y - 0.03*y_range],
                          lw=1.2, color='black')

                # Annotate with the star markers
                ax_v.text((baseline_idx + i)/2, bar_y + 0.01*y_range, stars, ha='center', va='bottom', fontsize=12, fontweight='bold')
                current_step += 1

        # Dynamically raise the Y-axis upper limit so the stars are not clipped
        ax_v.set_ylim(top=y_max + (current_step + 0.5) * step_y)

    ax_v.set_title("A. Density-Equalized Violin", fontsize=14, fontweight='bold')
    ax_v.set_ylabel(f"GEP {gep} ({titles_desc.get(gep, '')}) Score", fontsize=12, fontweight='bold')
    ax_v.set_xlabel("")

    # --- B: ECDF cumulative distribution ---
    sns.ecdfplot(data=df_plot, x=score_col, hue='Condition', palette=curr_palette,
                 linewidth=2.5, ax=axes[1], hue_order=actual_conditions)
    axes[1].set_title("B. Cumulative Distribution (ECDF)", fontsize=14, fontweight='bold')
    axes[1].set_ylabel("Proportion of Cells", fontsize=12, fontweight='bold')
    axes[1].set_xlabel(f"GEP {gep} Score", fontsize=12)

    # --- C: Responder bar plot ---
    threshold = np.percentile(baseline_data, 90) if not baseline_data.empty else np.percentile(df_plot[score_col], 90)

    df_plot['Is_Responder'] = df_plot[score_col] > threshold
    pct_res = df_plot.groupby('Condition')['Is_Responder'].mean() * 100

    sns.barplot(x=pct_res.loc[actual_conditions].index, y=pct_res.loc[actual_conditions].values,
                palette=curr_palette, edgecolor='black', linewidth=1.5, ax=axes[2])
    axes[2].set_title(f"C. % of GEP {gep}+ Cells\n(Score > {threshold:.2f})", fontsize=14, fontweight='bold')
    axes[2].set_ylabel("% of Highly Responsive Tumor Cells", fontsize=12, fontweight='bold')
    axes[2].set_xlabel("")

    for i, v in enumerate(pct_res.loc[actual_conditions].values):
        axes[2].text(i, v + (pct_res.max()*0.02), f"{v:.1f}%", ha='center', va='bottom', fontweight='bold', fontsize=12)

    for ax in axes: sns.despine(ax=ax)

    fig.suptitle(f"Impact of Neuron Co-culture on Tumor Intrinsic GEP {gep} (Cluster Purified)", fontweight='bold', fontsize=18, y=1.05)
    plt.tight_layout()

    out_file_svg = os.path.join(PANEL_PIC_DIR, f"Fig6D_GEP{gep}_Neuron_Validation.svg")
    out_file_png = os.path.join(PANEL_PIC_DIR, f"Fig6D_GEP{gep}_Neuron_Validation.png")

    plt.savefig(out_file_svg, format='svg', bbox_inches='tight', transparent=True)
    plt.savefig(out_file_png, format='png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"   -> GEP {gep} rescue triple-panel figure saved to: {out_file_svg}")

print("\nAll done! Global validation-set purification and subtype panorama data are fully complete.")
