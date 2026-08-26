# -*- coding: utf-8 -*-
"""
Preprocessing - Cross-compares the GEP9 and GEP6 driver-gene lists against the Neftel NPC2-like signature genes and quantifies their overlap with Jaccard similarity.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: 07_Compare_GEP9_NPC2_Genelists.py
"""
import os
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

# ==============================================================================
# 1. Path configuration (fully aligned with the local ecosystem architecture)
# ==============================================================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
CC22_DIR = os.path.join(PROJECT_ROOT, "data", "Cancer_Cell_2022", "CancerCell_2022_Raw")

table_s1_path = os.path.join(MANUSCRIPT_DIR, "Table_S1_GEP_Top50_Genes.csv")
neftel_excel_path = os.path.join(CC22_DIR, "mmc2.xlsx")

print("Starting the cross-comparison of NPC2 marker genes against GEP9 driver genes...\n")

# ==============================================================================
# 2. Extract the GEP9 core gene list
# ==============================================================================
if not os.path.exists(table_s1_path):
    raise FileNotFoundError(f"Table S1 file not found: {table_s1_path}")

df_gep = pd.read_csv(table_s1_path)
if 'GEP_9' in df_gep.columns:
    # Extract and clean the GEP9 genes, uniformly stripping any possible Ensembl suffix and converting to uppercase
    gep9_genes = df_gep['GEP_9'].dropna().astype(str).str.strip().str.split('.').str[0].str.upper().unique().tolist()
    print(f"Successfully loaded the GEP9 core genes from Table S1: {len(gep9_genes)}.")
else:
    raise KeyError("Column 'GEP_9' not found in Table S1; please check the column layout.")

if 'GEP_6' in df_gep.columns:
    # Extract and clean the GEP6 genes, uniformly stripping any possible Ensembl suffix and converting to uppercase
    gep6_genes = df_gep['GEP_6'].dropna().astype(str).str.strip().str.split('.').str[0].str.upper().unique().tolist()
    print(f"Successfully loaded the GEP6 core genes from Table S1: {len(gep6_genes)}.")
else:
    raise KeyError("Column 'GEP_6' not found in Table S1; please check the column layout.")

# ==============================================================================
# 3. Robustly parse the Neftel Excel to extract the NPC2 core gene list
# ==============================================================================
if not os.path.exists(neftel_excel_path):
    raise FileNotFoundError(f"Neftel raw Excel file not found: {neftel_excel_path}")

df_raw = pd.read_excel(neftel_excel_path, header=None)
# Intelligently locate the header row containing MES/OPC/NPC
header_idx = next(i for i in range(10) if any('MES' in str(v).upper() or 'OPC' in str(v).upper() for v in df_raw.iloc[i]))
df_neftel = df_raw.iloc[header_idx + 1:].copy()
df_neftel.columns = df_raw.iloc[header_idx].astype(str).str.strip().str.upper()

# Lock onto the columns containing NPC2 and flatten to extract
npc2_cols = [c for c in df_neftel.columns if 'NPC2' in c.replace(' ','').replace('_','')]
if npc2_cols:
    npc2_genes = df_neftel[npc2_cols].values.flatten().tolist()
    # Core fix: pure Python strings can use .upper() directly
    npc2_genes = list(set([str(x).strip().split('.')[0].upper() for x in npc2_genes if str(x) not in ['nan', 'None']]))
    print(f"Successfully purified the NPC2-like marker genes from mmc2.xlsx: {len(npc2_genes)}.")
else:
    raise KeyError("No NPC2-related state column recognized in the Excel header.")

# ==============================================================================
# 4. Compute intersections and full quantitative analysis
# ==============================================================================
set_gep9 = set(gep9_genes)
set_npc2 = set(npc2_genes)
overlap_genes_gep9 = sorted(list(set_gep9.intersection(set_npc2)))

set_gep6 = set(gep6_genes)
set_npc2 = set(npc2_genes)
overlap_genes_gep6 = sorted(list(set_gep6.intersection(set_npc2)))

print("\n" + "="*50)
print("Comparison result analysis report:")
print(f"   -> GEP9-unique gene count: {len(set_gep9 - set_npc2)}")
print(f"   -> GEP6-unique gene count: {len(set_gep6 - set_npc2)}")
print(f"   -> NPC2-unique gene count (vs GEP9): {len(set_npc2 - set_gep9)}")
print(f"   -> NPC2-unique gene count (vs GEP6): {len(set_npc2 - set_gep6)}")
print(f"   Shared/overlapping (Overlap9) gene count: {len(overlap_genes_gep9)}")
print(f"   Shared/overlapping (Overlap6) gene count: {len(overlap_genes_gep6)}")
print("="*50)

if overlap_genes_gep9:
    print(f"\nThe specific list of overlapping genes is as follows ({len(overlap_genes_gep9)} in total):")
    print(overlap_genes_gep9)

    # Compute the Jaccard similarity coefficient to assess the tightness of module overlap
    jaccard = len(overlap_genes_gep9) / len(set_gep9.union(set_npc2))
    print(f"\nInter-module Jaccard similarity coefficient: {jaccard:.4f}")
else:
    print("\nThe two lists have no directly overlapping genes under the current ID format.")
    print("   (Note: if one side is Ensembl IDs and the other is HGNC symbols, call GProfiler to translate before taking the intersection)")

if overlap_genes_gep6:
    print(f"\nThe specific list of overlapping genes is as follows ({len(overlap_genes_gep6)} in total):")
    print(overlap_genes_gep6)

    # Compute the Jaccard similarity coefficient to assess the tightness of module overlap
    jaccard = len(overlap_genes_gep6) / len(set_gep6.union(set_npc2))
    print(f"\nInter-module Jaccard similarity coefficient: {jaccard:.4f}")
else:
    print("\nThe two lists have no directly overlapping genes under the current ID format.")
    print("   (Note: if one side is Ensembl IDs and the other is HGNC symbols, call GProfiler to translate before taking the intersection)")
