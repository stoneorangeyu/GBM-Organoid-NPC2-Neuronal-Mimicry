# -*- coding: utf-8 -*-
"""
Preprocessing - Builds the joint cellular ecosystem composition (TME components plus six Neftel malignant subtypes) across the Cancer Cell 2022 and Cell 2020 cohorts and renders the Fig 1C split violin plot.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: 04_Build_Joint_Composition_Table.py
"""
import os
import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from gprofiler import GProfiler
import re
import warnings

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. Paths and global configuration
# ==============================================================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")
os.makedirs(PANEL_PIC_DIR, exist_ok=True)

CC22_DIR = os.path.join(PROJECT_ROOT, "data", "Cancer_Cell_2022", "CancerCell_2022_Raw")
META_PATH_CC22 = os.path.join(CC22_DIR, "GSE173278_scRNAseq_filtered_cells_metadata.csv.gz")
ADATA_PATH_CC22 = os.path.join(CC22_DIR, "GSE173278_Malignant_ALL_GENES.h5ad")
NEFTEL_EXCEL_PATH = os.path.join(CC22_DIR, "mmc2.xlsx")

CELL20_DIR = os.path.join(PROJECT_ROOT, "data", "Cell_2020", "Cell2020_Raw")
ADATA_ALL_CELL20 = os.path.join(CELL20_DIR, "GSE141946_All_Cells_Annotated.h5ad")
ADATA_MAL_CELL20 = os.path.join(CELL20_DIR, "GSE141946_Malignant_Purified_CNV.h5ad")

# Parse Neftel signatures (native 6 subtypes)
print("Parsing the classic Neftel 6-subtype gene sets...")
df_raw = pd.read_excel(NEFTEL_EXCEL_PATH, header=None)
header_idx = next(i for i in range(10) if any('MES' in str(v).upper() or 'OPC' in str(v).upper() for v in df_raw.iloc[i]))
df_neftel = df_raw.iloc[header_idx + 1:].copy()
df_neftel.columns = df_raw.iloc[header_idx].astype(str).str.strip().str.upper()

neftel_signatures = {
    'MES1_like': df_neftel[[c for c in df_neftel.columns if 'MES1' in c.replace(' ','').replace('_','')]].values.flatten().tolist(),
    'MES2_like': df_neftel[[c for c in df_neftel.columns if 'MES2' in c.replace(' ','').replace('_','')]].values.flatten().tolist(),
    'AC_like': df_neftel[[c for c in df_neftel.columns if ('AC' in c or 'ASTRO' in c) and 'MAC' not in c]].values.flatten().tolist(),
    'OPC_like': df_neftel[[c for c in df_neftel.columns if 'OPC' in c or 'OLIGO' in c]].values.flatten().tolist(),
    'NPC1_like': df_neftel[[c for c in df_neftel.columns if 'NPC1' in c.replace(' ','').replace('_','')]].values.flatten().tolist(),
    'NPC2_like': df_neftel[[c for c in df_neftel.columns if 'NPC2' in c.replace(' ','').replace('_','')]].values.flatten().tolist()
}
neftel_signatures = {k: list(set([str(x).strip().upper() for x in v if str(x) not in ['nan', 'None']])) for k, v in neftel_signatures.items()}

# ==============================================================================
# 2. Module A: Process the Cancer Cell 2022 cohort (restore macro + micro deconstruction)
# ==============================================================================
def process_cc2022():
    print("\n[Module A] Processing the Cancer Cell 2022 cohort...")

    meta_df = pd.read_csv(META_PATH_CC22, index_col=0)

    def clean_sample_name(name):
        match = re.search(r'(.*_(?:tis|org|cell))', str(name), re.IGNORECASE)
        return match.group(1) if match else str(name)

    def map_group(x):
        x = str(x).lower()
        if 'tis' in x: return 'Primary Tissue'
        elif 'org' in x: return 'Organoid'
        else: return 'Other'

    def map_cell_type_robust(x):
        x = str(x).lower().strip()
        if 'malignant' in x: return 'Malignant_Tumor'
        elif any(k in x for k in ['immune', 'macrophage', 't_cell', 't cell', 'microglia', 'b_cell', 'monocyte']): return 'Normal_Immune'
        elif 'endothelial' in x: return 'Normal_Endothelial'
        elif 'fibroblast' in x: return 'Normal_Fibroblast'
        elif 'neuron' in x: return 'Normal_Neuron'
        elif 'oligo' in x: return 'Normal_Oligodendrocyte'
        else: return 'Other'

    meta_df['sample_clean'] = meta_df['sample'].apply(clean_sample_name)
    meta_df['Model_Group'] = meta_df['sample_clean'].apply(map_group)
    meta_df['Cell_Category'] = meta_df['cell_type'].apply(map_cell_type_robust)

    meta_valid = meta_df[meta_df['Model_Group'].isin(['Primary Tissue', 'Organoid'])]
    meta_valid = meta_valid[~meta_valid['sample_clean'].str.contains('cell', case=False)]
    meta_valid = meta_valid[meta_valid['Cell_Category'] != 'Other']

    # 1. Compute macro composition (TME + Malignant, using all cells within a sample as the denominator)
    comp_macro = meta_valid.groupby(['sample_clean', 'Model_Group'])['Cell_Category'].value_counts(normalize=True).rename('Fraction').reset_index()
    comp_macro['Fraction'] *= 100
    comp_macro.rename(columns={'Cell_Category': 'Cell_Type', 'sample_clean': 'sample'}, inplace=True)

    print(f"   -> Loading the whole-genome matrix to score malignant cells...")
    adata_mal = sc.read_h5ad(ADATA_PATH_CC22)

    if adata_mal.X.max() > 100:
        sc.pp.normalize_total(adata_mal, target_sum=1e4)
        sc.pp.log1p(adata_mal)

    gp = GProfiler(return_dataframe=True)
    score_cols = []
    for subtype, genes in neftel_signatures.items():
        valid_genes = [g for g in genes if g in adata_mal.var_names]
        if not valid_genes:
            conv = gp.convert(organism='hsapiens', query=genes, target_namespace='ENSG')
            if not conv.empty:
                ensg_genes = conv['converted'].dropna().tolist()
                valid_genes = [g for g in adata_mal.var_names if any(g.startswith(e) for e in ensg_genes)]

        sc.tl.score_genes(adata_mal, valid_genes, score_name=f"{subtype}_Score")
        score_cols.append(f"{subtype}_Score")

    adata_mal.obs['Neftel_Subtype'] = adata_mal.obs[score_cols].idxmax(axis=1).str.replace('_Score', '')
    adata_mal.obs['sample_clean'] = adata_mal.obs['sample'].apply(clean_sample_name)
    print(f"   -> Writing the 6-subtype labels into the CC22 H5AD file...")
    adata_mal.write(ADATA_PATH_CC22)

    adata_mal.obs['Model_Group'] = adata_mal.obs['sample_clean'].apply(map_group)
    adata_valid_mal = adata_mal.obs[adata_mal.obs['Model_Group'].isin(['Primary Tissue', 'Organoid'])]
    adata_valid_mal = adata_valid_mal[~adata_valid_mal['sample_clean'].str.contains('cell', case=False)]

    # 2. Compute micro composition (Neftel subtypes, using all pure tumor cells within a sample as the denominator)
    comp_micro = adata_valid_mal.groupby(['sample_clean', 'Model_Group'])['Neftel_Subtype'].value_counts(normalize=True).rename('Fraction').reset_index()
    comp_micro['Fraction'] *= 100
    comp_micro.rename(columns={'Neftel_Subtype': 'Cell_Type', 'sample_clean': 'sample'}, inplace=True)

    return pd.concat([comp_macro, comp_micro], ignore_index=True)

# ==============================================================================
# 3. Module B: Process the Cell 2020 cohort (retain smart fault tolerance)
# ==============================================================================
def process_cell2020():
    print("\n[Module B] Processing the Cell 2020 cohort...")
    adata_all = sc.read_h5ad(ADATA_ALL_CELL20)

    obs_cols = adata_all.obs.columns

    # Dynamic detection
    ct_col = next((col for col in ['Detailed_Cell_Type', 'Cell_Type', 'cell_type', 'Macro_Cell_Type', 'CellType'] if col in obs_cols), None)
    samp_col = next((col for col in ['virtual_sample', 'sample', 'Sample', 'patient_id', 'Patient'] if col in obs_cols), None)

    if not ct_col or not samp_col:
        raise ValueError("Unable to identify the cell type or sample column in Cell 2020!")

    print(f"   -> Automatic identification succeeded | Cell type column: '{ct_col}', Sample column: '{samp_col}'")

    def map_cell_type_robust(x):
        x = str(x).lower().strip()
        if 'malignant' in x: return 'Malignant_Tumor'
        elif any(k in x for k in ['immune', 'macrophage', 't_cell', 't cell', 'microglia', 'b_cell', 'monocyte']): return 'Normal_Immune'
        elif 'endothelial' in x: return 'Normal_Endothelial'
        elif 'fibroblast' in x: return 'Normal_Fibroblast'
        elif 'neuron' in x: return 'Normal_Neuron'
        elif 'oligo' in x: return 'Normal_Oligodendrocyte'
        else: return 'Other'

    adata_all.obs['Cell_Category'] = adata_all.obs[ct_col].apply(map_cell_type_robust)

    if 'Model_Group' not in adata_all.obs.columns:
        def map_group_c20(x): return 'Organoid' if 'org' in str(x).lower() or 'wk' in str(x).lower() else 'Primary Tissue'

        if 'Timepoint' in obs_cols:
            adata_all.obs['Model_Group'] = adata_all.obs['Timepoint'].apply(map_group_c20)
            adata_all.obs['virtual_sample'] = adata_all.obs[samp_col].astype(str) + "_" + adata_all.obs['Timepoint'].astype(str)
            samp_col = 'virtual_sample'
        else:
            adata_all.obs['Model_Group'] = adata_all.obs[samp_col].apply(map_group_c20)

    valid_macro = adata_all.obs[adata_all.obs['Cell_Category'] != 'Other'].copy()

    # 1. Compute macro composition (TME + Malignant)
    comp_macro = valid_macro.groupby([samp_col, 'Model_Group'])['Cell_Category'].value_counts(normalize=True).rename('Fraction').reset_index()
    comp_macro['Fraction'] *= 100
    comp_macro.rename(columns={'Cell_Category': 'Cell_Type', samp_col: 'sample'}, inplace=True)

    print(f"   -> Loading the whole-genome matrix to score malignant cells...")
    adata_mal = sc.read_h5ad(ADATA_MAL_CELL20)

    if adata_mal.X.max() > 100:
        sc.pp.normalize_total(adata_mal, target_sum=1e4)
        sc.pp.log1p(adata_mal)

    score_cols = []
    for subtype, genes in neftel_signatures.items():
        valid_genes = [g for g in genes if g in adata_mal.var_names]
        sc.tl.score_genes(adata_mal, valid_genes, score_name=f"{subtype}_Score")
        score_cols.append(f"{subtype}_Score")

    adata_mal.obs['Neftel_Subtype'] = adata_mal.obs[score_cols].idxmax(axis=1).str.replace('_Score', '')
    print(f"   -> Writing the 6-subtype Neftel labels into the Cell 2020 H5AD file...")
    adata_mal.write(ADATA_MAL_CELL20)

    mal_obs_cols = adata_mal.obs.columns
    samp_col_mal = next((col for col in [samp_col, 'virtual_sample', 'sample', 'Sample', 'patient_id', 'Patient'] if col in mal_obs_cols), None)

    if 'Model_Group' not in adata_mal.obs.columns:
        if 'Timepoint' in mal_obs_cols:
            adata_mal.obs['Model_Group'] = adata_mal.obs['Timepoint'].apply(map_group_c20)
            adata_mal.obs['virtual_sample'] = adata_mal.obs[samp_col_mal].astype(str) + "_" + adata_mal.obs['Timepoint'].astype(str)
            samp_col_mal = 'virtual_sample'
        else:
            adata_mal.obs['Model_Group'] = adata_mal.obs[samp_col_mal].apply(map_group_c20)

    # 2. Compute micro composition (Neftel subtypes)
    comp_micro = adata_mal.obs.groupby([samp_col_mal, 'Model_Group'])['Neftel_Subtype'].value_counts(normalize=True).rename('Fraction').reset_index()
    comp_micro['Fraction'] *= 100
    comp_micro.rename(columns={'Neftel_Subtype': 'Cell_Type', samp_col_mal: 'sample'}, inplace=True)

    return pd.concat([comp_macro, comp_micro], ignore_index=True)

# ==============================================================================
# 4. Joint assembly and plotting (restore the classic 12-category composition)
# ==============================================================================
print("\nExecuting the cross-cohort ecosystem assembly...")
df_cc22 = process_cc2022()
df_cell20 = process_cell2020()

df_plot = pd.concat([df_cc22, df_cell20], ignore_index=True)

# Standardize naming, aligning to the classic target order
clean_names = {
    'Malignant_Tumor': 'Malignant',
    'Normal_Immune': 'Immune',
    'Normal_Endothelial': 'Endothelial',
    'Normal_Fibroblast': 'Fibroblast',
    'Normal_Oligodendrocyte': 'Oligodendrocyte',
    'Normal_Neuron': 'Neuron'
}
df_plot['Cell_Type'] = df_plot['Cell_Type'].replace(clean_names)

# Classic microenvironment (5 categories) + Malignant (1 category) + native six subtypes (6 categories) = 12-category full deconstruction
target_order = ['Endothelial', 'Fibroblast', 'Immune', 'Malignant', 'Neuron', 'Oligodendrocyte',
                'MES1_like', 'MES2_like', 'AC_like', 'OPC_like', 'NPC1_like', 'NPC2_like']

df_plot = df_plot[df_plot['Cell_Type'].isin(target_order)]
df_plot = df_plot[df_plot['Model_Group'].isin(['Primary Tissue', 'Organoid'])]

# Persist the clean cache for use by the downstream paired plot
df_plot.to_csv(os.path.join(MANUSCRIPT_DIR, "Fig1_Joint_Processed_Plot_Data.csv"), index=False)
print(f"The final denoised ecosystem long table (complete TME + 6 subtypes) was successfully written to: {os.path.join(MANUSCRIPT_DIR, 'Fig1_Joint_Processed_Plot_Data.csv')}")

# --- Render the high-resolution split violin plot ---
plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 12, 'axes.linewidth': 1.2})
fig, ax1 = plt.subplots(figsize=(16, 6))

sns.violinplot(data=df_plot, x='Cell_Type', y='Fraction', hue='Model_Group',
               split=True, inner='quartile', palette={'Primary Tissue': '#2b83ba', 'Organoid': '#d7191c'},
               linewidth=1.2, ax=ax1, order=target_order, scale='width')

ax1.axvline(5.5, color='black', linestyle='--', alpha=0.6, linewidth=2)
ax1.text(2.5, 110, 'TME Components & Malignant', ha='center', fontsize=14, fontweight='bold', color='#333333')
ax1.text(8.5, 110, 'Malignant Neftel Subtypes', ha='center', fontsize=14, fontweight='bold', color='#333333')

ax1.set_ylim(-10, 120)
ax1.set_xlabel('')
ax1.set_ylabel('Cellular Fraction (%)', fontweight='bold', fontsize=13)
ax1.set_xticklabels(target_order, rotation=45, ha='right', fontweight='bold')

ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

leg = ax1.legend(title='Ecosystem Source', loc='upper right', frameon=True, edgecolor='black')
leg.get_title().set_fontweight('bold')

fig.suptitle("Fig 1C. Joint Cellular Ecosystem Divergence (In vivo vs. In vitro)", fontsize=16, fontweight='bold', y=1.02)

OUT_VIOLIN = os.path.join(PANEL_PIC_DIR, "Fig1C_Joint_Ecosystem_Violin.svg")
plt.savefig(OUT_VIOLIN, format='svg', bbox_inches='tight', transparent=True)
plt.close()

print(f"\nThe atlas carrying the complete TME information and the 6 classic malignant subtypes has been reconstructed!\nOutput path: {OUT_VIOLIN}")
