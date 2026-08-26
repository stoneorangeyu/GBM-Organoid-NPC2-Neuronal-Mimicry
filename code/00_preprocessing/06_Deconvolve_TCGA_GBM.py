# -*- coding: utf-8 -*-
"""
Preprocessing - Builds a single-cell reference signature matrix of Neftel malignant states and deconvolves the TCGA-GBM bulk RNA-seq cohort into subtype proportions using a NuSVR (CIBERSORT-style) engine.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: 06_Deconvolve_TCGA_GBM.py
"""
import os
import scanpy as sc
import pandas as pd
import numpy as np
import scipy.sparse as sp
from sklearn.svm import NuSVR
import warnings

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. Path configuration
# ==============================================================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
TCGA_DIR = os.path.join(DATA_DIR, "TCGA-GBM")
CC2022_DIR = os.path.join(DATA_DIR, "Cancer_Cell_2022", "CancerCell_2022_Raw")

tcga_exp_file = os.path.join(TCGA_DIR, "Human__TCGA_GBM__UNC__RNAseq__HiSeq_RNA__01_28_2016__BI__Gene__Firehose_RSEM_log2.cct")
sc_h5ad_file = os.path.join(CC2022_DIR, "GSE173278_Malignant_ALL_GENES.h5ad")
out_devol_file = os.path.join(TCGA_DIR, "TCGA_GBM_CancerCell2020_Deconvolution.csv")

print("Starting the single-cell to bulk deconvolution mapping engine (NuSVR CIBERSORT-Lite version)...")

# ==============================================================================
# 2. Build the single-cell reference signature matrix
# ==============================================================================
print("\n[1/3] Loading the single-cell reference set and building the signature matrix...")
adata = sc.read_h5ad(sc_h5ad_file)
adata.var_names_make_unique()

def map_group(x): return 'Primary' if 'tis' in str(x).lower() else 'Other'
adata.obs['Origin'] = adata.obs['sample'].apply(map_group)
subtype_col = 'Neftel_Subtype'

adata_ref = adata[(adata.obs['Origin'] == 'Primary') & (adata.obs[subtype_col].astype(str) != 'nan')].copy()

if adata_ref.X.max() < 30:
    print("   -> Converting the log data to linear space...")
    adata_ref.X = adata_ref.X.expm1() if sp.issparse(adata_ref.X) else np.expm1(adata_ref.X)

valid_states = ['NPC1', 'NPC2', 'OPC', 'AC', 'MES1', 'MES2']
def clean_subtype(x):
    for state in valid_states:
        if state in str(x).upper(): return state
    return 'Unknown'

adata_ref.obs['Clean_State'] = adata_ref.obs[subtype_col].apply(clean_subtype)
adata_ref = adata_ref[adata_ref.obs['Clean_State'].isin(valid_states)].copy()

X_data = adata_ref.X.toarray() if sp.issparse(adata_ref.X) else adata_ref.X
df_ref = pd.DataFrame(X_data, index=adata_ref.obs_names, columns=adata_ref.var_names)
df_ref['State'] = adata_ref.obs['Clean_State'].values

signature_matrix = df_ref.groupby('State').mean().T
signature_matrix.index = signature_matrix.index.str.upper()

if any(str(x).startswith('ENSG') for x in signature_matrix.index[:10]):
    print("   -> Calling GProfiler to translate Ensembl to HGNC symbols...")
    from gprofiler import GProfiler
    gp = GProfiler(return_dataframe=True)
    conv = gp.convert(organism='hsapiens', query=signature_matrix.index.tolist(), target_namespace='HGNC')
    mapping = {row['incoming']: str(row['name']).upper() for _, row in conv.iterrows() if pd.notna(row['name'])}
    signature_matrix.index = signature_matrix.index.map(lambda x: mapping.get(x, x))
    signature_matrix = signature_matrix[~signature_matrix.index.str.startswith('ENSG')].groupby(level=0).mean()

# ==============================================================================
# 3. Clean the TCGA bulk matrix and align the gene space
# ==============================================================================
print("\n[2/3] Aligning the TCGA bulk data with the single-cell reference set...")
df_tcga = pd.read_csv(tcga_exp_file, sep='\t', index_col=0)
df_tcga.index = [str(idx).split('|')[0].strip().upper() for idx in df_tcga.index]
df_tcga = df_tcga[~df_tcga.index.duplicated()].groupby(df_tcga.columns.str[:12].str.replace('.', '-').str.upper(), axis=1).mean()
df_tcga = df_tcga.apply(pd.to_numeric, errors='coerce').fillna(0)

df_tcga_linear = np.power(2, df_tcga) - 1
common_genes = list(set(signature_matrix.index).intersection(set(df_tcga_linear.index)))

sig_var = signature_matrix.loc[common_genes].var(axis=1).sort_values(ascending=False)
top_markers = sig_var.head(2000).index.tolist()

sig_mat_aligned = signature_matrix.loc[top_markers]
tcga_mat_aligned = df_tcga_linear.loc[top_markers]

print(f"   -> Gene alignment succeeded! Using the final {len(top_markers)} highly variable feature genes for solving.")

# ==============================================================================
# 4. Run NuSVR (the CIBERSORT core engine)
# ==============================================================================
print("\n[3/3] Starting the NuSVR support vector regression engine to break through collinearity collapse...")

patients = tcga_mat_aligned.columns
states = sig_mat_aligned.columns
res_df = pd.DataFrame(index=patients, columns=states, dtype=float)

# Global scaling: preserve the relative expression ratios between genes, only shrinking the absolute values to help the SVM converge quickly
A = sig_mat_aligned.values
A_max = np.max(A) + 1e-9
A_scaled = A / A_max

svr = NuSVR(kernel='linear', nu=0.5, C=1.0)

for i, patient in enumerate(patients):
    b = tcga_mat_aligned[patient].values
    b_max = np.max(b) + 1e-9
    b_scaled = b / b_max

    # Fit the support vector regression
    svr.fit(A_scaled, b_scaled)

    # Core fix: use np.maximum to elegantly remove negatives, producing a new array and neatly avoiding the read-only error
    weights = np.maximum(0, svr.coef_[0])

    # Normalize into a 100% proportion structure
    if weights.sum() > 0:
        res_df.loc[patient] = (weights / weights.sum()) * 100
    else:
        res_df.loc[patient] = 0.0

# ==============================================================================
# 5. Write to disk and archive
# ==============================================================================
res_df.to_csv(out_devol_file)
print(f"\nComplete! The mixed composition with true intratumoral heterogeneity has been solved!")
print(f"Data saved to: {out_devol_file}")
print("\nPreview of the true heterogeneity composition structure for the first 5 patients (%):")
print(res_df.head().round(2))
