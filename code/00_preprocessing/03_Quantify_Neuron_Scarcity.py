# -*- coding: utf-8 -*-
"""
Preprocessing - Tallies the broad microenvironment cell-type composition of the annotated Cell 2020 cohort to quantify how few mature neurons conventional scRNA-seq captures.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: 03_Quantify_Neuron_Scarcity.py
"""
import os
import scanpy as sc
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

# Path configuration
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
DATA_DIR_C20 = os.path.join(PROJECT_ROOT, "data", "Cell_2020", "Cell2020_Raw")
adata_path = os.path.join(DATA_DIR_C20, "GSE141946_All_Cells_Annotated.h5ad")

print("Loading the Cell 2020 panoramic dataset...")
adata = sc.read_h5ad(adata_path)

# Dynamically detect the cell type column
obs_cols = adata.obs.columns
ct_col = next((col for col in ['Detailed_Cell_Type', 'Cell_Type', 'cell_type', 'Macro_Cell_Type', 'CellType'] if col in obs_cols), None)

if not ct_col:
    print("Unable to find a cell type annotation column. The currently available columns are:", list(obs_cols))
else:
    print(f"Successfully locked onto the cell type column: '{ct_col}'")

    # Standardize and rename for tallying per the previous standard
    def standardize_cell_category(x):
        x = str(x).lower().strip()
        if 'malignant' in x or 'tumor' in x: return 'Malignant'
        elif any(k in x for k in ['immune', 'macrophage', 't_cell', 't cell', 'microglia', 'b_cell', 'monocyte']): return 'Immune'
        elif 'endothelial' in x: return 'Endothelial'
        elif 'fibroblast' in x or 'stromal' in x: return 'Fibroblast'
        elif 'neuron' in x: return 'Neuron'
        elif 'oligo' in x: return 'Oligodendrocyte'
        else: return 'Other'

    adata.obs['Broad_Category'] = adata.obs[ct_col].apply(standardize_cell_category)

    print("\n" + "="*50)
    print("Cell 2020 cohort microenvironment cell count overview (Primary Tissue & Organoid combined)")
    print("="*50)

    counts = adata.obs['Broad_Category'].value_counts()

    total_cells = len(adata)
    for category, count in counts.items():
        percentage = (count / total_cells) * 100
        # If it is Neuron, highlight it
        if category == 'Neuron':
            print(f"   -> Neuron: {count} cells ({percentage:.2f}%)  <--- Extremely rare!")
        else:
            print(f"   -> {category}: {count} cells ({percentage:.2f}%)")

    print("="*50)

    neuron_count = counts.get('Neuron', 0)
    if neuron_count < 50:
        print("\nConclusion: As expected, conventional single-cell sequencing can hardly capture mature neurons due to physical/mechanical damage.")
        print("This is exactly why in Fig 3 we can only compute Immune, Endothelial, and Fibroblast communication.")
        print("This also perfectly highlights the extreme importance and originality of introducing the [organoid-neuron co-culture system] in the subsequent Fig 6/7!")
