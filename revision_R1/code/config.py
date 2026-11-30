"""
Revision_R1 shared configuration.

All revision scripts import paths from here so the same code runs on the
author's Windows workstation and in any other environment.

Set environment variables to override defaults:
  GBM_PROJECT_ROOT  -> folder that contains data/ and Manuscript/ (default: parent of the revision folder)
  GBM_REV_DIR       -> output folder for the revision (default: the folder that contains code/)
  GBM_BIG_DATA      -> folder holding the large processed .h5ad objects
                       (default: their original locations under data/)
"""
import os
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent              # folder that contains code/, results/, figures/
PROJECT_ROOT = Path(os.environ.get("GBM_PROJECT_ROOT", _HERE.parent))
REV_DIR = Path(os.environ.get("GBM_REV_DIR", _HERE))

DATA = PROJECT_ROOT / "data"
LEBLANC_RAW = DATA / "Cancer_Cell_2022" / "CancerCell_2022_Raw"
JACOB_RAW = DATA / "Cell_2020" / "Cell2020_Raw"

_big = os.environ.get("GBM_BIG_DATA")
LEBLANC_H5AD = Path(_big) / "GSE173278_Malignant_ALL_GENES.h5ad" if _big else LEBLANC_RAW / "GSE173278_Malignant_ALL_GENES.h5ad"
JACOB_H5AD = Path(_big) / "GSE141946_Malignant_Purified_CNV.h5ad" if _big else JACOB_RAW / "GSE141946_Malignant_Purified_CNV.h5ad"

CNMF_DIR = LEBLANC_RAW / "cnmf_out" / "GSE173278_Malignant_cNMF"
USAGE_K16 = CNMF_DIR / "GSE173278_Malignant_cNMF.usages.k_16.dt_0_1.consensus.txt"
SPECTRA_K16 = CNMF_DIR / "GSE173278_Malignant_cNMF.gene_spectra_score.k_16.dt_0_1.txt"
NEFTEL_MMC2 = LEBLANC_RAW / "mmc2.xlsx"
GEP_TOP50 = PROJECT_ROOT / "Manuscript" / "Table_S1_GEP_Top50_Genes.csv"

RESULTS = REV_DIR / "results"
FIGURES = REV_DIR / "figures"
LOGS = REV_DIR / "logs"
for _d in (RESULTS, FIGURES, LOGS):
    _d.mkdir(parents=True, exist_ok=True)

# GEP labels used in the manuscript
GEP_LABELS = {1: "GEP1 hypoxia", 2: "GEP2 developmental/AC-like",
              6: "GEP6 neurogenesis", 9: "GEP9 synaptic"}
KEY_GEPS = [1, 2, 6, 9]
SUBTYPES6 = ["MES1", "MES2", "AC", "OPC", "NPC1", "NPC2"]

# Minimum malignant cells for a sample / patient-subtype cell to enter pseudobulk
MIN_CELLS_SAMPLE = 20
MIN_CELLS_SUBTYPE = 10

# LeBlanc recurrences: the 'patient' column maps these to the primary donor
RECURRENCE_TUMOURS = {"JK196": "JK142", "JK202": "JK136"}


def set_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "pdf.fonttype": 42, "svg.fonttype": "none",
        "axes.spines.top": False, "axes.spines.right": False,
    })


# ---------------------------------------------------------------- gene ID mapping
# GSE173278 objects use Ensembl IDs. The original pipeline converted them with
# g:Profiler (online). For offline reproducibility the revision uses the 10x
# GRCh38-2020-A features.tsv shipped with GSM8918958 (Ensembl ID -> HGNC symbol).
TENX_FEATURES = DATA / "NeuronTumor_Coculture" / "GSM8918958_features.tsv.gz"

def ensembl_to_symbol():
    import pandas as pd
    f = pd.read_csv(TENX_FEATURES, sep="\t", header=None)
    f["id"] = f[0].str.split(".").str[0]
    return f.drop_duplicates("id").set_index("id")[1]

def add_symbols(adata):
    """Return a view-safe copy with var_names = symbols (unique), Ensembl kept in var['ensembl']."""
    m = ensembl_to_symbol()
    adata.var["ensembl"] = adata.var_names
    sym = [m.get(x.split(".")[0], x) for x in adata.var_names]
    adata.var_names = sym
    adata.var_names_make_unique()
    return adata
