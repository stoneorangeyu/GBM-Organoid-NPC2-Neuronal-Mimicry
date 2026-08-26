# -*- coding: utf-8 -*-
"""
Preprocessing - Purifies malignant cells in the Cell 2020 GBO cohort by running per-patient InferCNV with adaptive reference-baseline selection and RNA-guided cluster-averaged CNV classification.

Manuscript: "Transcriptomic Rewiring of Glioblastoma Organoids Reveals an
NPC2-associated Neuronal Mimicry Program"
Source script: 01_Purify_Malignant_InferCNV.py
"""
import os
import scanpy as sc
import pandas as pd
import numpy as np
import scipy.sparse
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from gprofiler import GProfiler
import warnings

try:
    import infercnvpy as cnv
    import mygene
except ImportError:
    raise ImportError("Please install the dependencies first: pip install infercnvpy mygene")

warnings.filterwarnings("ignore")

def main():
    # ==============================================================================
    # 1. Path configuration and loading
    # ==============================================================================
    PROJECT_ROOT = r"D:\Documents\Digital Pathology\Organoid_Differential_Primary"
    DATA_DIR = os.path.join(PROJECT_ROOT, "data", "Cell_2020", "Cell2020_Raw")
    # Note: what is read here is the earliest cleaned data (you need to confirm the original input file name)
    # Assumed to be GSE141946_GBO_Temporal_QC.h5ad; modify it yourself if your input name differs
    h5ad_file = os.path.join(DATA_DIR, "GSE141946_GBO_Temporal_Purified.h5ad")

    # Final output file name (kept strictly unchanged)
    out_purified_h5ad = os.path.join(DATA_DIR, "GSE141946_GBO_Temporal_Purified.h5ad")

    print("[1/5] Loading the panoramic single-cell data...")
    if not os.path.exists(h5ad_file):
        raise FileNotFoundError(f"Input file not found: {h5ad_file}")
    adata = sc.read_h5ad(h5ad_file)
    adata.var_names_make_unique()

    if 'log1p' not in adata.uns:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

    # Identify the patient column
    obs_cols = adata.obs.columns
    samp_col = next((col for col in ['virtual_sample', 'sample', 'Sample', 'patient_id', 'Patient'] if col in obs_cols), None)
    if not samp_col:
        raise ValueError("Unable to identify the patient sample column in the data!")

    # ==============================================================================
    # 2. Force gene-name shuffling (convert to standard HGNC symbols)
    # ==============================================================================
    print("[2/5] Cleaning non-standard gene IDs and pulling human chromosome coordinates...")
    gp = GProfiler(return_dataframe=True)
    raw_genes = adata.var_names.tolist()
    clean_genes = [g.split('.')[0] for g in raw_genes]

    conversion = gp.convert(organism='hsapiens', query=clean_genes, target_namespace='HGNC')
    mapping_dict = dict(zip(conversion['incoming'], conversion['name']))

    new_var_names = []
    for g, clean_g in zip(raw_genes, clean_genes):
        sym = mapping_dict.get(clean_g)
        if pd.isna(sym) or sym == 'None' or not sym:
            new_var_names.append(g)
        else:
            new_var_names.append(sym)

    adata.var_names = new_var_names
    adata.var_names_make_unique()
    print("   -> Gene name standardization complete!")

    mg = mygene.MyGeneInfo()
    genes = adata.var_names.tolist()
    results = mg.querymany(genes, scopes='symbol,alias,ensembl.gene', fields='genomic_pos', species='human', verbose=False)

    adata.var['chromosome'] = np.nan
    adata.var['start'] = np.nan
    adata.var['end'] = np.nan
    valid_chroms = [str(i) for i in range(1, 23)] + ['X', 'Y']

    for res in results:
        gene = res.get('query')
        pos_data = res.get('genomic_pos')
        if gene in adata.var_names and pd.isna(adata.var.loc[gene, 'chromosome']):
            if pos_data is not None:
                if isinstance(pos_data, list) and len(pos_data) > 0: pos_data = pos_data[0]
                if isinstance(pos_data, dict):
                    chrom = str(pos_data.get('chr', ''))
                    if chrom in valid_chroms:
                        adata.var.loc[gene, 'chromosome'] = 'chr' + chrom
                        adata.var.loc[gene, 'start'] = float(pos_data.get('start', np.nan))
                        adata.var.loc[gene, 'end'] = float(pos_data.get('end', np.nan))
    print("   -> Chromosome coordinate mapping complete!")

    # ==============================================================================
    # 3. Core refactor: run InferCNV per patient (Per-Patient Analysis)
    # ==============================================================================
    print("[3/5] Starting the high-precision per-patient InferCNV engine (Per-Patient Analysis)...")

    # Remove genes without chromosome coordinates
    adata_valid = adata[:, ~adata.var['chromosome'].isna()].copy()
    adata_valid.var['start'] = adata_valid.var['start'].astype(int)
    adata_valid.var['end'] = adata_valid.var['end'].astype(int)

    adata_valid.obs['CNV_Burden'] = 0.0
    adata_valid.obs['Macro_Cell_Type'] = 'Unknown'

    patients = adata_valid.obs[samp_col].unique()
    processed_adatas = []

    for patient in patients:
        print(f"\n   > Processing patient: {patient}")
        ad_sub = adata_valid[adata_valid.obs[samp_col] == patient].copy()

        if ad_sub.n_obs < 100:
            print(f"      Too few cells ({ad_sub.n_obs}); conservatively labeled as tumor.")
            ad_sub.obs['Macro_Cell_Type'] = 'Malignant_Tumor'
            processed_adatas.append(ad_sub)
            continue

        # ---------------------------------------------------------
        # Adaptive baseline extraction algorithm (dynamic unsupervised clustering version)
        # ---------------------------------------------------------
        # 1. Score independently within the patient
        sc.tl.score_genes(ad_sub, gene_list=['PTPRC', 'CD68', 'AIF1', 'C1QA'], score_name='Immune_Score')
        sc.tl.score_genes(ad_sub, gene_list=['PECAM1', 'VWF', 'CD34'], score_name='Endo_Score')

        # 2. Quick dimensionality reduction and clustering (helps cells cluster naturally, resisting single-gene noise)
        ad_tmp = ad_sub.copy()
        sc.pp.highly_variable_genes(ad_tmp, n_top_genes=1500)
        ad_tmp = ad_tmp[:, ad_tmp.var.highly_variable].copy()
        sc.pp.scale(ad_tmp, max_value=10)
        sc.tl.pca(ad_tmp, svd_solver='arpack')
        sc.pp.neighbors(ad_tmp, n_neighbors=10, n_pcs=20)
        sc.tl.leiden(ad_tmp, resolution=0.8) # Higher resolution to carve out small, pure subpopulations

        ad_sub.obs['leiden_temp'] = ad_tmp.obs['leiden']

        # 3. Find the immune- and endothelial-enriched clusters
        cluster_immune_scores = ad_sub.obs.groupby('leiden_temp')['Immune_Score'].mean()
        cluster_endo_scores = ad_sub.obs.groupby('leiden_temp')['Endo_Score'].mean()

        top_immune_cluster = cluster_immune_scores.idxmax()
        top_endo_cluster = cluster_endo_scores.idxmax()

        ad_sub.obs['CNV_Reference'] = 'Malignant_Candidate'
        has_ref = False

        # As long as the cluster's mean score is positive (indicating enrichment relative to the whole) and only within Primary Tissue, adopt it as the baseline
        if cluster_immune_scores[top_immune_cluster] > 0:
            ad_sub.obs.loc[(ad_sub.obs['leiden_temp'] == top_immune_cluster) & (ad_sub.obs['Timepoint'] == 'Tumor'), 'CNV_Reference'] = 'Normal_Immune'
            has_ref = True

        if cluster_endo_scores[top_endo_cluster] > 0 and top_endo_cluster != top_immune_cluster:
            ad_sub.obs.loc[(ad_sub.obs['leiden_temp'] == top_endo_cluster) & (ad_sub.obs['Timepoint'] == 'Tumor'), 'CNV_Reference'] = 'Normal_Endothelial'
            has_ref = True

        # ---------------------------------------------------------
        # Launch InferCNV
        # ---------------------------------------------------------
        ref_cats = [c for c in ['Normal_Immune', 'Normal_Endothelial'] if c in ad_sub.obs['CNV_Reference'].unique()]

        if ref_cats:
            print(f"      Found valid reference baseline cell populations ({ref_cats}, {sum(ad_sub.obs['CNV_Reference'].isin(ref_cats))} in total); launching targeted InferCNV...")
            cnv.tl.infercnv(ad_sub, reference_key='CNV_Reference', reference_cat=ref_cats, window_size=100)
        else:
            print(f"      Extremely pure tumor sample (no microenvironment stroma detected); running reference-free InferCNV...")
            cnv.tl.infercnv(ad_sub, window_size=100)

        # Extract the variation burden
        cnv_mat = ad_sub.obsm['X_cnv']
        if scipy.sparse.issparse(cnv_mat): cnv_mat = cnv_mat.toarray()
        ad_sub.obs['CNV_Burden'] = np.abs(cnv_mat).mean(axis=1)

        # ---------------------------------------------------------
        # Ultimate high-order cutting: population-level CNV identification based on RNA expression clustering (RNA-guided Cluster-Averaged CNV)
        # ---------------------------------------------------------
        # 1. Compute each cell's raw CNV background noise
        cnv_mat = ad_sub.obsm['X_cnv']
        if scipy.sparse.issparse(cnv_mat):
            cnv_mat = cnv_mat.toarray()
        ad_sub.obs['CNV_Burden'] = np.abs(cnv_mat).mean(axis=1)

        # 2. Dimensionality-reduction strike: group by the previously extremely stable RNA expression clustering (leiden_temp) and take the median!
        # This completely flattens any long-tail extreme-value noise introduced by single-cell dropout
        cluster_burden = ad_sub.obs.groupby('leiden_temp')['CNV_Burden'].median()

        # 3. Binary classification (KMeans) of the clusters' mean variation scores
        # Because we are classifying a few pure population centroids, there is no long-tail effect, so KMeans is perfectly applicable
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=2, random_state=42).fit(cluster_burden.values.reshape(-1, 1))

        # Find the high-burden category; all the RNA clusters it corresponds to are the real tumor legion
        malignant_kmeans_label = np.argmax(kmeans.cluster_centers_.flatten())
        malignant_clusters = cluster_burden.index[kmeans.labels_ == malignant_kmeans_label].tolist()

        # 4. Map perfectly back to single cells
        ad_sub.obs['Macro_Cell_Type'] = np.where(
            ad_sub.obs['leiden_temp'].isin(malignant_clusters),
            'Malignant_Tumor',
            'Normal_Stromal_Immune'
        )

        # 5. Absolutely protect the baseline anchors (usually unnecessary, but a double safeguard)
        ref_mask = ad_sub.obs['CNV_Reference'].isin(['Normal_Immune', 'Normal_Endothelial'])
        ad_sub.obs.loc[ref_mask, 'Macro_Cell_Type'] = 'Normal_Stromal_Immune'

        num_mal = sum(ad_sub.obs['Macro_Cell_Type'] == 'Malignant_Tumor')
        num_str = sum(ad_sub.obs['Macro_Cell_Type'] == 'Normal_Stromal_Immune')
        print(f"      RNA-clustering-combined population CNV cutting complete: {num_mal} tumor cells, {num_str} normal stromal cells")

        processed_adatas.append(ad_sub)

    # ==============================================================================
    # 4. Seamless merging and mapping
    # ==============================================================================
    print("\n[4/5] Merging the high-resolution copy-number variation results across patients...")
    adata_cnv_full = processed_adatas[0].concatenate(processed_adatas[1:], index_unique=None)

    # Map the finely cut labels back to the adata holding the full gene set
    adata.obs['Macro_Cell_Type'] = adata_cnv_full.obs['Macro_Cell_Type']
    adata.obs['CNV_Burden'] = adata_cnv_full.obs['CNV_Burden']

    # Fault tolerance: cells missed during merging are conservatively labeled malignant
    adata.obs['Macro_Cell_Type'] = adata.obs['Macro_Cell_Type'].fillna('Malignant_Tumor')

    # ==============================================================================
    # 5. Write to disk and archive
    # ==============================================================================
    print("[5/5] Saving the high-precision CNV-purified data...")
    adata.write(out_purified_h5ad)
    print(f"Reconstruction complete! Data has been saved to: {out_purified_h5ad}")

if __name__ == "__main__":
    main()
