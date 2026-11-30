# Loss of the Native Microenvironment in Glioblastoma Organoids Is Associated with a Neuronal Program in the NPC2 State

This repository contains the analysis and figure-generation code for the manuscript:

> **Loss of the Native Microenvironment in Glioblastoma Organoids Is Associated with a Neuronal Program in the NPC2 State**
>
> Lei Chen (revised manuscript, R1)

The code reproduces every main and supplementary figure panel, from raw single-cell
data preprocessing (malignant-cell purification, cNMF gene-expression-program discovery,
cell–cell communication inference, and bulk deconvolution) through to the final
publication figures.

> **Revision (R1).** The code for the analyses added or changed during peer review is in
> [`revision_R1/`](revision_R1/README.md). It re-tests all tissue–model comparisons with the
> patient (or independent culture replicate) as the unit of analysis, confirms malignant identity
> by copy-number inference, adds independent single-cell, spatial and bulk validation cohorts,
> and regenerates the revised figure panels and Supplementary Tables S1–S3.
> The scripts in `code/` below belong to the initial submission; their panel names follow the
> original figure numbering. The original code is preserved as release `v1.0-submission`.

---

## Overview

Using paired primary-tissue and patient-derived glioblastoma organoid single-cell cohorts,
together with published immune and neuronal co-culture datasets, spatial transcriptomics and
bulk TCGA-GBM data, this study characterizes how isolation from the native microenvironment is
associated with changes in malignant cell states. Consensus non-negative matrix factorization
(cNMF) defines recurrent gene expression programs (GEPs); cell–cell communication analysis maps
the loss of stromal paracrine signaling; and patient-level analyses show that a synaptic
transmission program becomes coupled to the NPC2-like state in organoids, an association that is
conserved in malignant cells of patient tumors. Survival analyses are exploratory.

---

## Repository structure

```
.
├── README.md
├── LICENSE                     # MIT
├── requirements.txt            # Python dependencies
├── .gitignore
├── code/
│   ├── 00_preprocessing/       # Data purification, GEP/table generation, QC (run first)
│   ├── Figure1/                # Cellular ecosystem divergence (tissue vs organoid)
│   ├── Figure2/                # Sample-level ecosystem embedding & clustering
│   ├── Figure3/                # Cell–cell communication dropout & rewiring
│   ├── Figure4/                # cNMF gene expression programs (GEPs)
│   ├── Figure5/                # GEP dynamics across models, time and space
│   ├── Figure6/                # Co-culture (PBMC / neuron) validation & priming
│   └── Figure7/                # TCGA-GBM translation: GEP scores & survival
├── data/                       # Small processed tables consumed / produced by the scripts
└── revision_R1/                # Revision (R1): new analyses, revised panels, Supplementary Tables (see its README)
```

Each script is self-documented with a header describing the panel it produces. Scripts are
named by the figure panel they generate (e.g. `Fig4C_cNMF_Subtype_Heatmap.py`).

---

## Figure-to-script map

### Preprocessing (`code/00_preprocessing/`) — run in order, before the figure scripts
| Step | Script | Role |
| --- | --- | --- |
| 00 | `00_Check_Package_Versions.py` | Print Python & dependency versions for the Methods section |
| 01 | `01_Purify_Malignant_InferCNV.py` | Per-patient InferCNV purification of malignant cells (validation GBO cohort) |
| 02 | `02_Annotate_Stroma_FineGrained.py` | Fine-grained annotation of normal stroma; export annotated & pure-malignant objects |
| 03 | `03_Quantify_Neuron_Scarcity.py` | Tally microenvironment composition (quantifies mature-neuron scarcity) |
| 04 | `04_Build_Joint_Composition_Table.py` | Joint TME + Neftel-subtype composition across cohorts → `Fig1_Joint_Processed_Plot_Data.csv` |
| 05 | `05_Extract_GEP_TopGenes_TableS1.py` | Top-50 core genes per cNMF program → **Table S1** |
| 06 | `06_Deconvolve_TCGA_GBM.py` | NuSVR (CIBERSORT-style) deconvolution of TCGA-GBM → `TCGA_GBM_CancerCell2020_Deconvolution.csv` |
| 07 | `07_Compare_GEP9_NPC2_Genelists.py` | Overlap (Jaccard) of GEP6/GEP9 drivers with the Neftel NPC2-like signature |

### Figure 1 — Cellular ecosystem divergence
| Panel | Script | Description |
| --- | --- | --- |
| 1C | `Fig1C_Paired_Violin.py` | Split violins of patient-level cell-type proportions (tissue vs organoid), paired *t*-test |
| 1D | `Fig1D_Joint_Relative_Variance.py` | Per-cell-type relative variance (CV) tissue vs organoid, bubble-sized by mean abundance |

### Figure 2 — Sample-level ecosystem structure
| Panel | Script | Description |
| --- | --- | --- |
| 2A | `Fig2A_Joint_Nature_Style_UMAP.py` | Sample-level UMAP of patient ecosystems by dominant archetype / model origin |
| 2B–C | `Fig2BC_Joint_Clustering_Similarity.py` | Hierarchical clustering heatmap (2B) and cosine-similarity clustermap (2C) |

### Figure 3 — Cell–cell communication rewiring
| Panel | Script | Description |
| --- | --- | --- |
| 3A | `Fig3A_Global_CCC_Ligand_Dropout.py` | Global CCC dotplot: stromal ligand → malignant receptor dropout in organoids (discovery cohort) |
| 3B | `Fig3B_Validation_CCC_Targeted.py` | Validation-cohort CCC dotplot + dual-cohort conserved-interaction mining |
| 3C | `Fig3C_Receptor_Heatmap.py` | Conserved receptor expression on malignant cells (both cohorts) |
| 3D | `Fig3D_Receptor_Boxplot.py` | Core receptors (CD44, EGFR, PTPRF) across Neftel subtypes, Mann–Whitney |
| 3E | `Fig3E_Ligand_Dotplot.py` | Conserved ligand expression across TME cell types |

### Figure 4 — cNMF gene expression programs
| Panel | Script | Description |
| --- | --- | --- |
| 4A | `Fig4A_cNMF_K_Selection_Plot.py` | Program-number (K) selection: stability vs reconstruction error (K = 16) |
| 4B | `Fig4B_cNMF_UMAP.py` | UMAP from cNMF usage, colored by dominant program and Neftel subtype |
| 4C | `Fig4C_cNMF_Subtype_Heatmap.py` | Z-scored core-gene expression heatmap with annotation bars |
| 4D | `Fig4D_All_GEPs_Usage_Violin.py` | Per-patient program usage, tissue vs matched organoid (paired) |
| 4E | `Fig4E_All_GEPs_Subtype_Boxplot.py` | Program usage across Neftel subtypes, split by model |
| 4F | `Fig4F_GEP_Feature_UMAP.py` | UMAP feature plots of core marker genes |
| 4G | `Fig4G_Pathway_Enrichment.py` | GO:BP / KEGG enrichment per GEP |
| 4H | `Fig4H_Alluvial_Flow_Diagram.py` | Alluvial flow of subtype proportions & GEP usage across tissue/organoid/cell line |
| 4I | `Fig4I_Contour_Plot.py` | Paired primary → organoid shift trajectory in GEP6 vs GEP2 usage |
| 4J | `Fig4J_Correlation_Heatmap.py` | Program–subtype correlation heatmaps, split by model |
| 4K | `Fig4K_GEP_Correlation_Network.py` | Driver-gene specificity heatmap across the 16 meta-programs |
| 4L | `Fig4L_Receptor_GEP_Intersection.py` | Venn intersection of organoid up/down CCC receptors with GEP1/2/6 gene sets |

### Figure 5 — Program dynamics across models, time and space
| Panel | Script | Description |
| --- | --- | --- |
| 5A | `Fig5A_3Way_Gradient.py` | Subtype-specific paired GEP-usage evolution across tissue / organoid / cell line |
| 5B | `Fig5B_Explant_Dynamics.py` | Explant serial-passage dynamics of subtype ecology and GEP adaptation |
| 5C | `Fig5C_Spatial_Mapping.py` | Spatial co-localization of GEP scores and TME niche markers (Visium) |
| 5D–E | `Fig5DE_Cell2020_Timecourse.py` | Longitudinal subtype evolution (alluvial flow + time-gradient boxplots) |

### Figure 6 — Co-culture validation & synaptic priming
| Panel | Script | Description |
| --- | --- | --- |
| 6A | `Fig6A_Intracellular_Response.py` | Intracellular GEP response of purified GBM cells to PBMC co-culture |
| 6B | `Fig6B_Intercellular_Communication.py` | Overlap of PBMC → tumor ligand–receptor axes: iHOTT vs native niche |
| 6C | `Fig6C_iHOTT_CCC_Dotplot.py` | Top PBMC → tumor ligand–receptor pairs (iHOTT system) |
| 6D | `Fig6D_Coculture_Validation_PanGEP.py` | Neuron co-culture validation of GEP1/2/6/9 (violin, ECDF, responder bars) |
| 6E | `Fig6E_Subtype_GEP_Evolution.py` | Subtype-specific GEP evolution + proportion shift under co-culture |
| 6F | `Fig6F_Neuron_Tumor_Communication.py` | LIANA neuron → tumor ligand–receptor analysis |
| 6G | `Fig6G_Receptor_Priming_Dotplot.py` | Constitutive (primed) synaptic-receptor expression across conditions |
| 6H | `Fig6H_Subtype_Targeted_Sankey.py` | Sankey of neuron → ligand → receptor → subtype flow converging on NPC2-like cells |
| 6I | `Fig6I_Subtype_Receptor_Dotplot.py` | Subtype-specific receptor priming |

### Figure 7 — Clinical translation in TCGA-GBM
| Panel | Script | Description |
| --- | --- | --- |
| 7A–B | `Fig7A_B_All_GEPs_TCGA_Heatmap.py` | Hierarchical clustering of GEP meta-scores in TCGA-GBM (7A) + core correlation matrix for GEPs 1/2/6/9 (7B) |
| 7C | `Fig7C_All_GEPs_Correlation.py` | Correlation of GEP meta-scores with deconvolved niche cell-state fractions |
| 7D | `Fig7D_PanGEP_TCGA_Survival.py` | Pan-GEP Kaplan–Meier overall-survival landscape (median split, log-rank) |

---

## Data

The `data/` folder contains the small processed tables that the scripts read from or write
to (composition tables, conserved CCC interaction lists, TCGA deconvolution output, and
Supplementary Tables S1–S2).

Large raw inputs (single-cell count matrices in `.h5ad`, cNMF consensus outputs, spatial
data, and TCGA bulk/clinical matrices) are **not** included in this repository owing to
size and data-use terms.

### Data availability

This study re-analyzes publicly available datasets from previously published studies; no
new sequencing data were generated. The processed intermediate tables required to
regenerate the table-based figure panels are provided under `data/`.

| Dataset (role) | Source study | Accession |
| --- | --- | --- |
| Discovery cohort — paired primary GBM tissue, matched explants/organoids, and cell lines | LeBlanc VG, Trinh DL, *et al.* *Cancer Cell* 2022;40(4):379–392. doi:10.1016/j.ccell.2022.02.016 | GEO **GSE173278** |
| Validation cohort — patient-derived GBO biobank; longitudinal 2/8/24-week organoids | Jacob F, Salinas RD, Zhang DY, *et al.* *Cell* 2020;180(1):188–204. doi:10.1016/j.cell.2019.11.036 | GEO **GSE141946** |
| Immune co-culture (iHOTT tumor–immune organoid) | Baisiwala S, Fazzari E, Li MX, *et al.* *Cell Rep* 2026;45(1):116790. doi:10.1016/j.celrep.2025.116790 | See source study |
| Neural co-culture (Tumor only / +Conditioned Medium / +Neuron) | Sun Y, Wang X, Zhang Z, *et al.* *Stem Cell Rep* 2025;20(7):102534. doi:10.1016/j.stemcr.2025.102534 | See source study |
| Spatial transcriptomics — primary GBM section (Fig. 5E) | 10x Visium (see Methods) | See source study |
| Clinical validation — bulk RNA-seq + survival | TCGA-GBM | Broad GDAC Firehose / NCI GDC |
| Independent single-cell validation (revision) | Neftel C, *et al.* *Cell* 2019;178(4):835–849 | GEO **GSE131928** |
| Matched tumor–organoid bulk RNA-seq (revision) | Jacob F, *et al.* *Cell* 2020 | GEO **GSE141945** |
| Matched tumor–organoid bulk RNA-seq (revision) | — | GEO **GSE303683** |
| Matched tissue–neurosphere bulk RNA-seq (revision) | Human Cancer Models Initiative (HCMI) | NCI GDC |
| Spatial transcriptomics, all sections (revision) | GBM-space | https://www.gbmspace.org/ |
| TCGA IDH1, G-CIMP and MGMT annotations (revision) | cBioPortal `gbm_tcga_pub2013` | https://www.cbioportal.org |

Neftel meta-module gene sets used for malignant-subtype scoring are from Neftel *et al.*
(*Cell* 2019) supplementary table (`mmc2.xlsx`).

---

## Requirements & installation

The analysis is written in **Python 3**. Core dependencies are listed in
`requirements.txt` (`scanpy`, `anndata`, `infercnvpy`, `liana`, `cnmf`, `harmonypy`,
`scikit-learn`, `lifelines`, `gprofiler-official`, `mygene`, `matplotlib`, `seaborn`,
`plotly`, `matplotlib-venn`, …).

```bash
# create an isolated environment (recommended)
conda create -n gbo python=3.10 -y
conda activate gbo

# install dependencies
pip install -r requirements.txt
```

To record the exact package versions used in your environment (for the Methods section):

```bash
python code/00_preprocessing/00_Check_Package_Versions.py
```

---

## Usage

1. **Set the project root.** Each script defines a `PROJECT_ROOT` path near the top
   (currently the original author's local path). Edit this to point to your local copy of
   the data before running.
2. **Run preprocessing first** (`code/00_preprocessing/`) to purify malignant cells, run
   cNMF, and generate the processed tables used downstream.
3. **Run any figure script** to regenerate that panel, e.g.:

   ```bash
   python code/Figure4/Fig4C_cNMF_Subtype_Heatmap.py
   ```

Figure scripts are largely independent of one another but depend on the processed objects
and tables produced during preprocessing.

---

## Citation

If you use this code, please cite:

> Chen L. *Loss of the Native Microenvironment in Glioblastoma Organoids Is Associated with a Neuronal Program in the NPC2 State.* Discover Neuroscience (under review).

*(Journal, year and DOI will be added upon publication.)*

---

## License

This project is released under the [MIT License](LICENSE).

## Contact

For questions about the code, please open an issue on this repository or contact the
corresponding author.
