# -*- coding: utf-8 -*-
"""
Figure 4L - Venn diagram matrix intersecting organoid up-/down-regulated cell-cell
communication receptors with the core gene sets of GEP 1, 2, and 6.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig4L_Receptor_GEP_Intersection.py
"""
import os
import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Force Matplotlib to export text and lines as plain paths when saving SVG, avoiding uncontrolled stylesheet inheritance
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['backend'] = 'SVG'

# Key directive: tell Matplotlib to export fonts as real text (none) rather than as paths (path)
plt.rcParams['svg.fonttype'] = 'none'

# (Optional: if you frequently export PDF, you can also add this line)
# plt.rcParams['pdf.fonttype'] = 42

from matplotlib_venn import venn2
from gprofiler import GProfiler
import textwrap
import warnings

warnings.filterwarnings('ignore')

# ==============================================================================
# 1. Path setup
# ==============================================================================
PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "Cancer_Cell_2022", "CancerCell_2022_Raw")
CNMF_DIR = os.path.join(DATA_DIR, "cnmf_out", "GSE173278_Malignant_cNMF")
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "Manuscript")
PANEL_PIC_DIR = os.path.join(MANUSCRIPT_DIR, "Panel_Pictures")
os.makedirs(PANEL_PIC_DIR, exist_ok=True)

csv_path = os.path.join(DATA_DIR, "Fig2_CCC_Targeted_Ligand_Receptor.csv")
h5ad_ccc = os.path.join(DATA_DIR, "GSE173278_ALL_CELLS_LIANA_READY.h5ad")
spectra_file = os.path.join(CNMF_DIR, "GSE173278_Malignant_cNMF.gene_spectra_score.k_16.dt_0_1.txt")

# ==============================================================================
# 2. Extract the [full receptor library] from the communication results
# ==============================================================================
print("[1/4] Reading cell-cell communication results to extract the full set of receptors...")
ccc_df = pd.read_csv(csv_path)
receptor_col = 'receptor_complex' if 'receptor_complex' in ccc_df.columns else 'receptor'

all_receptors = set()
for r in ccc_df[receptor_col].dropna().unique():
    for gene in str(r).split('_'): # Decompose complexes, e.g. ITGA2_ITGB1
        all_receptors.add(gene.upper())

print(f"   -> Obtained {len(all_receptors)} candidate receptor genes from the communication system.")

# ==============================================================================
# 3. Load single-cell data for dynamic differential computation (Up- & Down- Receptors)
# ==============================================================================
print("[2/4] Loading single-cell data and computing up-/down-regulated receptors in Organoid...")
adata = sc.read_h5ad(h5ad_ccc)

def map_group(x):
    x = str(x).lower()
    if 'tis' in x: return 'Primary Tissue'
    elif 'org' in x: return 'Organoid'
    else: return 'Other'

adata.obs['Model_Group'] = adata.obs['sample'].apply(map_group)
adata.obs['Cell_Category'] = adata.obs['cell_type'].apply(lambda x: 'Malignant' if 'malignant' in str(x).lower() else 'Other')

adata_mal = adata[(adata.obs['Cell_Category'] == 'Malignant') &
                  (adata.obs['Model_Group'].isin(['Primary Tissue', 'Organoid']))].copy()

# Differential analysis: using Primary as the reference group, look for changes in Organoid
sc.tl.rank_genes_groups(adata_mal, groupby='Model_Group', groups=['Organoid'], reference='Primary Tissue', method='wilcoxon')

result = adata_mal.uns['rank_genes_groups']
degs_df = pd.DataFrame({
    "gene": result["names"]["Organoid"],
    "logfoldchanges": result["logfoldchanges"]["Organoid"], # Positive = up-regulated in Organoid
    "pvals_adj": result["pvals_adj"]["Organoid"],
})

# Strictly extract up- and down-regulated genes (logFC threshold 0.5, FDR 0.05)
up_genes = degs_df[(degs_df['logfoldchanges'] > 0.5) & (degs_df['pvals_adj'] < 0.05)]['gene'].str.upper()
down_genes = degs_df[(degs_df['logfoldchanges'] < -0.5) & (degs_df['pvals_adj'] < 0.05)]['gene'].str.upper()

# Intersect with the communication receptor library
up_receptors = set(up_genes).intersection(all_receptors)
down_receptors = set(down_genes).intersection(all_receptors)

print(f"   Strongly up-regulated receptors in Organoid: {len(up_receptors)}")
print(f"   Significantly lost receptors in Organoid: {len(down_receptors)}")

# ==============================================================================
# 4. Extract the core transcriptional programs of GEP 1, 2, 6 (Top 100 genes)
# ==============================================================================
print("[3/4] Extracting the core genes of the cNMF GEPs and performing Symbol conversion...")
df_spectra = pd.read_csv(spectra_file, sep='\t', index_col=0)
if df_spectra.shape[1] == 16: df_spectra = df_spectra.T
df_spectra.index = [int(i) for i in df_spectra.index]

def get_gep_top_symbols(gep_idx, top_n=100):
    ensg_list = df_spectra.loc[gep_idx].sort_values(ascending=False).head(top_n).index.astype(str).tolist()
    ensg_clean = [g.split('.')[0] for g in ensg_list]

    gp = GProfiler(return_dataframe=True)
    try:
        conv = gp.convert(organism='hsapiens', query=ensg_clean, target_namespace='HGNC')
        mapping_dict = dict(zip(conv['incoming'], conv['name']))
        symbols = [mapping_dict.get(g, g) for g in ensg_clean]
        symbols = [str(g).upper().strip() for g in symbols if str(g) != 'None' and not pd.isna(g)]
        return set(symbols)
    except Exception as e:
        print(f"GProfiler conversion failed: {e}")
        return set()

gep1_genes = get_gep_top_symbols(1, top_n=100)
gep2_genes = get_gep_top_symbols(2, top_n=100)
gep6_genes = get_gep_top_symbols(6, top_n=100)

# ==============================================================================
# 5. Render the 1x3 multi-omics intersection Venn diagram (Fig 4L)
# ==============================================================================
print("[4/4] Rendering the Fig 4L Venn diagram matrix...")
plt.rcParams.update({'font.sans-serif': ['Arial'], 'font.size': 13})
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

def plot_venn(ax, set1, set2, label1, label2, color1, color2, title):
    v = venn2([set1, set2], set_labels=(label1, label2), set_colors=(color1, color2), alpha=0.75, ax=ax)
    for text in v.set_labels:
        if text: text.set_fontsize(13)
    for text in v.subset_labels:
        if text: text.set_fontsize(15)
    ax.set_title(title, fontweight='bold', fontsize=16, pad=20)

    intersect = set1.intersection(set2)
    if intersect:
        # Automatically wrap lines to prevent too many intersecting genes from overflowing the figure
        genes_wrapped = "\n".join(textwrap.wrap(", ".join(intersect), width=35))
        ax.text(0.5, -0.15, f"Intersecting Genes:\n{genes_wrapped}", ha='center', va='top',
                transform=ax.transAxes, fontsize=11,
                bbox=dict(facecolor='white', alpha=0.9, edgecolor='gray', boxstyle='round,pad=0.6'))

# Panel 1: GEP 1 (Hypoxia) vs up-regulated receptors
plot_venn(axes[0], gep1_genes, up_receptors, 'GEP 1 Core\n(Hypoxia)', 'Gained Receptors\n(in Organoid)',
          '#E74C3C', '#F1C40F', 'Hypoxia ∩ Receptor Activation')

# Panel 2: GEP 6 (Compensatory) vs up-regulated receptors
plot_venn(axes[1], gep6_genes, up_receptors, 'GEP 6 Core\n(Neurogenesis)', 'Gained Receptors\n(in Organoid)',
          '#3498DB', '#F1C40F', 'Compensatory ∩ Receptor Activation')

# Panel 3: GEP 2 (Microenvironment) vs down-regulated receptors
plot_venn(axes[2], gep2_genes, down_receptors, 'GEP 2 Core\n(Dev. Signaling)', 'Lost Receptors\n(in Organoid)',
          '#2ECC71', '#9B59B6', 'Niche Loss ∩ Receptor Collapse')

fig.suptitle("Fig 4L: Trans-Omic Validation (Extracellular Receptors vs. Intracellular GEPs)",
             fontweight='bold', fontsize=22, y=1.08)
plt.tight_layout()

OUT_VENN = os.path.join(PANEL_PIC_DIR, "Fig4L_GEP_Receptor_Intersection.svg")
fig.savefig(OUT_VENN, bbox_inches='tight', transparent=True)
fig.savefig(OUT_VENN.replace('.svg', '.png'), dpi=300, bbox_inches='tight')

print(f"All done! The panoramic validation figure has been saved to:\n{OUT_VENN}")
