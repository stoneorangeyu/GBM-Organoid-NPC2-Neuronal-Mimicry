# -*- coding: utf-8 -*-
"""
Preprocessing - Extracts the top 50 core genes for every cNMF gene expression program (GEP), converts their IDs to HGNC symbols, and saves them as Supplementary Table S1.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: 05_Extract_GEP_TopGenes_TableS1.py
"""
import os
import pandas as pd
from gprofiler import GProfiler
import warnings

warnings.filterwarnings("ignore")

# ==========================================
# 1. Load the gene weight matrix
# ==========================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
data_dir = os.path.join(PROJECT_ROOT, "data", "Cancer_Cell_2022", "CancerCell_2022_Raw")
output_dir = os.path.join(data_dir, "cnmf_out")
run_name = "GSE173278_Malignant_cNMF"
k_val = 16

MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
os.makedirs(MANUSCRIPT_DIR, exist_ok=True)

spectra_file = f"{run_name}.gene_spectra_score.k_{k_val}.dt_0_1.txt"
spectra_path = os.path.join(output_dir, run_name, spectra_file)

if not os.path.exists(spectra_path):
    raise FileNotFoundError(f"Gene weight matrix not found, please confirm the path: {spectra_path}")

print(f"Loading the cNMF gene weight matrix...")
df_spectra = pd.read_csv(spectra_path, sep='\t', index_col=0)

# Transpose the matrix so that genes become rows and modules become columns
df_genes = df_spectra.T

# ==========================================
# 2. Extract the top 50 genes for every GEP module
# ==========================================
print("Extracting and attempting to convert the top 50 core genes of every module...")
top_n = 50
top_genes_dict = {}

# Obtain the sorted column names
try:
    sorted_cols = sorted(df_genes.columns, key=lambda x: int(str(x).lower().replace('gep', '').replace('module', '').strip()))
except Exception:
    sorted_cols = df_genes.columns

gp = GProfiler(return_dataframe=True)

for gep in sorted_cols:
    # Extract the raw top 50 (most likely ENSG)
    top_genes_raw = df_genes.sort_values(by=gep, ascending=False)[[gep]].head(top_n).index.astype(str).tolist()

    # Clean up the IDs (strip the ENSG version suffix, e.g. .12)
    top_genes_clean = [g.split('.')[0] for g in top_genes_raw]

    # Attempt ID conversion using gprofiler (ENSG -> Symbol)
    try:
        # target="NAME" usually returns the gene's symbol (HGNC symbol)
        conversion_res = gp.convert(organism='hsapiens', query=top_genes_clean, target_namespace='HGNC')

        # Build a dictionary to map raw IDs to the new symbols
        # Note: handle one-to-many or not-found cases
        mapping_dict = dict(zip(conversion_res['incoming'], conversion_res['name']))

        # Replace the list: use the symbol when available, otherwise (e.g. None) keep the original
        top_genes_symbol = []
        for g in top_genes_clean:
            sym = mapping_dict.get(g)
            if pd.isna(sym) or sym == 'None' or not sym:
                top_genes_symbol.append(g) # Conversion failed, keep the original name
            else:
                top_genes_symbol.append(sym)

    except Exception as e:
        print(f"{gep} gene name conversion failed ({e}); the raw IDs will be used.")
        top_genes_symbol = top_genes_clean

    clean_gep_name = f"GEP_{str(gep).strip()}"
    top_genes_dict[clean_gep_name] = top_genes_symbol

# ==========================================
# 3. Save as Supplementary Material Table S1
# ==========================================
df_top_genes = pd.DataFrame(top_genes_dict)

out_table = os.path.join(MANUSCRIPT_DIR, "Table_S1_GEP_Top50_Genes.csv")
df_top_genes.to_csv(out_table, index=False)

print(f"Successfully extracted the top {top_n} genes for all {len(df_genes.columns)} GEPs! (Symbol conversion attempted)")
print(f"Supplementary Material Table S1 has been saved to: {out_table}")
