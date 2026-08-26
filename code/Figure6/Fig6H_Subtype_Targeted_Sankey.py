# -*- coding: utf-8 -*-
"""
Figure 6H - Sankey diagram of neuron-to-Neftel-subtype ligand-receptor signal flow highlighting convergence onto NPC2-like tumor cells

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: Fig6H_Subtype_Targeted_Sankey.py
"""

import os
import scanpy as sc
import pandas as pd
import numpy as np
import liana as li
import plotly.graph_objects as go
import warnings

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. Paths and data loading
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
NEFTEL_EXCEL_PATH = os.path.join(PROJECT_ROOT, "data", "Cancer_Cell_2022", "CancerCell_2022_Raw", "mmc2.xlsx")

# ==============================================================================
# 2. Global strict QC and unsupervised clustering (strictly aligned with the Fig 6E context)
# ==============================================================================
print("[1/5] Loading the global matrix and running strict QC and clustering purification...")
adata = sc.read_mtx(matrix_file).T
adata.obs_names = pd.read_csv(barcodes_file, header=None, sep='\t').iloc[:, 0].values
features = pd.read_csv(features_file, header=None, sep='\t')
adata.var_names = (features.iloc[:, 1] if features.shape[1] > 1 else features.iloc[:, 0]).str.upper().values
adata.var_names_make_unique()

meta_df = pd.read_csv(samplesheet_file)
if 'Cell_barcode' in meta_df.columns: meta_df.set_index('Cell_barcode', inplace=True)
else: meta_df.set_index(meta_df.columns[0], inplace=True)
adata.obs = adata.obs.join(meta_df)

# Core fix 1: run QC and normalization on the full set to keep a consistent scoring baseline
adata.var['mt'] = adata.var_names.str.startswith('MT-')
sc.pp.calculate_qc_metrics(adata, qc_vars=['mt'], percent_top=None, log1p=False, inplace=True)
sc.pp.filter_cells(adata, min_counts=1000)
adata = adata[adata.obs['pct_counts_mt'] < 20, :].copy()

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.raw = adata.copy()

print("   -> Running local regression and clustering to identify Neurons...")
sc.pp.regress_out(adata, ['total_counts', 'pct_counts_mt'])
sc.pp.scale(adata, max_value=10)
sc.tl.pca(adata, svd_solver='arpack')
sc.pp.neighbors(adata, n_neighbors=15, n_pcs=30)
sc.tl.leiden(adata, resolution=0.5)

chol_markers = ['CHAT', 'SLC18A3', 'ACHE', 'ISL1']
tumor_markers = ['EGFR', 'VIM', 'CD44', 'PTEN']
sc.tl.score_genes(adata, gene_list=[g for g in chol_markers if g in adata.var_names], score_name='Chol_Score', use_raw=True)
sc.tl.score_genes(adata, gene_list=[g for g in tumor_markers if g in adata.var_names], score_name='Tumor_Score', use_raw=True)

neuron_clusters = []
for cluster in adata.obs['leiden'].unique():
    cells = adata.obs[adata.obs['leiden'] == cluster]
    if cells['Chol_Score'].mean() > cells['Tumor_Score'].mean():
        neuron_clusters.append(cluster)

adata.obs['Is_Neuron'] = adata.obs['leiden'].isin(neuron_clusters)

# ==============================================================================
# 3. Subtype scoring on the clean tumor subset (eliminating exogenous-neuron background interference)
# ==============================================================================
print("[2/5] Purifying tumor cells and performing precise Neftel subtype scoring...")
# Extract pure tumor cells across all conditions (keeping 100% the same data subset as Fig 6E)
adata_tumor = adata[~adata.obs['Is_Neuron']].copy()

df_raw = pd.read_excel(NEFTEL_EXCEL_PATH, header=None)
header_idx = next(i for i in range(10) if any('MES' in str(v).upper() or 'OPC' in str(v).upper() for v in df_raw.iloc[i]))
df_neftel = df_raw.iloc[header_idx + 1:].copy()
df_neftel.columns = df_raw.iloc[header_idx].astype(str).str.strip().str.upper()

neftel_sigs = {
    'MES1_like': df_neftel[[c for c in df_neftel.columns if 'MES1' in c.replace(' ','').replace('_','')]].values.flatten().tolist(),
    'MES2_like': df_neftel[[c for c in df_neftel.columns if 'MES2' in c.replace(' ','').replace('_','')]].values.flatten().tolist(),
    'AC_like': df_neftel[[c for c in df_neftel.columns if ('AC' in c or 'ASTRO' in c) and 'MAC' not in c]].values.flatten().tolist(),
    'OPC_like': df_neftel[[c for c in df_neftel.columns if 'OPC' in c or 'OLIGO' in c]].values.flatten().tolist(),
    'NPC1_like': df_neftel[[c for c in df_neftel.columns if 'NPC1' in c.replace(' ','').replace('_','')]].values.flatten().tolist(),
    'NPC2_like': df_neftel[[c for c in df_neftel.columns if 'NPC2' in c.replace(' ','').replace('_','')]].values.flatten().tolist()
}
neftel_sigs = {k: list(set([str(x).strip().upper() for x in v if str(x) not in ['nan', 'None']])) for k, v in neftel_sigs.items()}

score_cols = []
for st, genes in neftel_sigs.items():
    valid_genes = [g for g in genes if g in adata_tumor.var_names]
    if valid_genes:
        # Core fix 2: run score_genes on the clean tumor set so the background is not contaminated
        sc.tl.score_genes(adata_tumor, valid_genes, score_name=f"{st}_Score", use_raw=True)
        score_cols.append(f"{st}_Score")

adata_tumor.obs['Neftel_Subtype'] = adata_tumor.obs[score_cols].idxmax(axis=1).str.replace('_like_Score', '')

# Write the pure subtype labels back to the global matrix
adata.obs['Neftel_Subtype'] = 'Unknown'
adata.obs.loc[adata_tumor.obs_names, 'Neftel_Subtype'] = adata_tumor.obs['Neftel_Subtype']

# ==============================================================================
# 4. Extract the co-culture group, build the targeted Target, and run LIANA
# ==============================================================================
is_coculture = adata.obs['Sample'].astype(str).str.contains('CoCulture|Direct', case=False)
adata_co = adata[is_coculture].copy()

def assign_detailed_type(row):
    if row['Is_Neuron']:
        return 'Neuron'
    else:
        clean_subtype = str(row['Neftel_Subtype']).replace('_like', '').replace('_Score', '')
        return f"Tumor_{clean_subtype}"

adata_co.obs['Target_Identity'] = adata_co.obs.apply(assign_detailed_type, axis=1)
print(f"   -> Distribution of identified receiver camps (true aligned version): \n{adata_co.obs['Target_Identity'].value_counts()}")

print("[3/5] Launching subtype-targeted-level LIANA communication estimation...")
li.mt.rank_aggregate(adata_co, groupby='Target_Identity', expr_prop=0.05, use_raw=True)

ccc_res = adata_co.uns['liana_res']
ccc_target = ccc_res[(ccc_res['source'] == 'Neuron') & (ccc_res['target'].str.startswith('Tumor_'))].copy()
ccc_sig = ccc_target[ccc_target['magnitude_rank'] <= 0.05].copy()

if 'magnitude' not in ccc_sig.columns:
    ccc_sig['magnitude'] = -np.log10(ccc_sig['magnitude_rank'] + 1e-5)

top_lr_pairs = ccc_sig.groupby(['ligand_complex', 'receptor_complex'])['magnitude'].sum().nlargest(25).index
ccc_plot = ccc_sig.set_index(['ligand_complex', 'receptor_complex']).loc[top_lr_pairs].reset_index()

# ==============================================================================
# 5. Prepare the Sankey data-flow structure
# ==============================================================================
print("[4/5] Building the four-level cascade energy flow (Neuron -> Ligand -> Receptor -> Subtype)...")

link_l_r = ccc_plot.groupby(['ligand_complex', 'receptor_complex'])['magnitude'].sum().reset_index()
link_r_t = ccc_plot.groupby(['receptor_complex', 'target'])['magnitude'].sum().reset_index()

nodes_neuron = ['Neuron']
nodes_ligand = list(ccc_plot['ligand_complex'].unique())
nodes_receptor = list(ccc_plot['receptor_complex'].unique())
nodes_target = list(ccc_plot['target'].unique())
all_nodes = nodes_neuron + nodes_ligand + nodes_receptor + nodes_target

node_indices = {name: i for i, name in enumerate(all_nodes)}

sources, targets, values, link_colors = [], [], [], []

for lig in nodes_ligand:
    val = link_l_r[link_l_r['ligand_complex'] == lig]['magnitude'].sum()
    sources.append(node_indices['Neuron'])
    targets.append(node_indices[lig])
    values.append(val)
    link_colors.append('rgba(171, 235, 198, 0.4)')

for _, row in link_l_r.iterrows():
    sources.append(node_indices[row['ligand_complex']])
    targets.append(node_indices[row['receptor_complex']])
    values.append(row['magnitude'])
    link_colors.append('rgba(174, 214, 241, 0.4)')

for _, row in link_r_t.iterrows():
    sources.append(node_indices[row['receptor_complex']])
    targets.append(node_indices[row['target']])
    values.append(row['magnitude'])

    if 'NPC2' in row['target']:
        link_colors.append('rgba(142, 68, 173, 0.7)')
    else:
        link_colors.append('rgba(200, 200, 200, 0.3)')

node_colors = []
for node in all_nodes:
    if node == 'Neuron': node_colors.append('#27ae60')
    elif node in nodes_ligand: node_colors.append('#2980b9')
    elif node in nodes_receptor: node_colors.append('#e67e22')
    elif 'NPC2' in node: node_colors.append('#8e44ad')
    elif 'NPC1' in node: node_colors.append('#d35400')
    elif 'MES' in node: node_colors.append('#7f8c8d')
    elif 'AC' in node: node_colors.append('#f1c40f')
    elif 'OPC' in node: node_colors.append('#e67e22')
    else: node_colors.append('#bdc3c7')

# ==============================================================================
# 6. Render and export the interactive Plotly Sankey diagram and the SVG vector figure
# ==============================================================================
print("[5/5] Rendering and exporting the Fig 6H targeted Sankey diagram...")

fig = go.Figure(data=[go.Sankey(
    node = dict(
      pad = 15, thickness = 20, line = dict(color = "black", width = 0.5),
      label = all_nodes, color = node_colors,
      hovertemplate='%{label} has total interaction magnitude: %{value}<extra></extra>'
    ),
    link = dict(
      source = sources, target = targets, value = values, color = link_colors,
      hovertemplate='Signal from %{source.label} to %{target.label}<br>Magnitude: %{value}<extra></extra>'
    )
)])

fig.update_layout(
    title_text="Fig 6H: Subtype-Tropism of Neuro-Glioma Synaptic Networks<br><sup>Massive convergence of paracrine/synaptic signals onto the NPC2 subpopulation.</sup>",
    font_size=12, font_family="Arial", width=1000, height=700
)

config = {'toImageButtonOptions': {'format': 'svg', 'filename': 'Fig6H_Sankey_from_web'}}
out_html = os.path.join(PANEL_PIC_DIR, "Fig6H_Subtype_Targeted_Sankey.html")
fig.write_html(out_html, config=config)

try:
    out_svg = os.path.join(PANEL_PIC_DIR, "Fig6H_Subtype_Targeted_Sankey.svg")
    fig.write_image(out_svg, format='svg')
    print(f"High-resolution SVG vector figure automatically saved to: {out_svg}")
except Exception as e:
    pass

print(f"Interactive HTML version saved to: {out_html}")
