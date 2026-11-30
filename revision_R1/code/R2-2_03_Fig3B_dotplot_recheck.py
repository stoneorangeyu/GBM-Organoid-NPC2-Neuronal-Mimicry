"""
Re-draw original Fig 3B (receptor dot plot, malignant cells, Tissue vs Organoid) with offline Ensembl->symbol
mapping (10x GRCh38 features) instead of g:Profiler, to check gene-identity mapping. Same scanpy call as the
original script (standard_scale='var', cmap='Reds'). Jacob 'Organoid' = 2 wk only (paired with Tumor).
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import scanpy as sc, pandas as pd, numpy as np
import matplotlib.pyplot as plt
import config as cfg
warnings.filterwarnings("ignore")
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 12, "svg.fonttype": "none"})
FIG = cfg.FIGURES / "R2-2"; REC = ["DDR1", "LRP1", "PTPRF", "EGFR", "CD44"]
a = cfg.add_symbols(sc.read_h5ad(cfg.LEBLANC_H5AD))
a.obs["Model_Group"] = a.obs["sample"].str.extract(r"_(tis|org|cell)_")[0].map({"tis": "Primary Tissue", "org": "Derived Organoid"})
a = a[a.obs.Model_Group.notna(), REC].copy()
print("ENSG for PTPRF:", a.var.loc["PTPRF", "ensembl"])
print(pd.DataFrame(a.X.toarray(), columns=REC).groupby(a.obs.Model_Group.values).mean().round(3))
sc.pl.dotplot(a, REC, groupby="Model_Group", cmap="Reds", standard_scale="var", show=False,
              categories_order=["Primary Tissue", "Derived Organoid"], figsize=(4.5, 2.2))
plt.savefig(FIG / "Fig3B_recheck_CC22_dotplot.svg", bbox_inches="tight"); plt.savefig(FIG / "Fig3B_recheck_CC22_dotplot.png", dpi=200, bbox_inches="tight"); plt.close()
j = sc.read_h5ad(cfg.JACOB_H5AD); j.var_names = j.var_names.str.upper(); j.var_names_make_unique()
j.obs["Model_Group"] = j.obs.Timepoint.astype(str).map({"Tumor": "Primary Tissue", "2wk": "Derived Organoid (2 wk)"})
j = j[j.obs.Model_Group.notna(), REC].copy()
print(pd.DataFrame(j.X.toarray() if hasattr(j.X, "toarray") else j.X, columns=REC).groupby(j.obs.Model_Group.values).mean().round(3))
sc.pl.dotplot(j, REC, groupby="Model_Group", cmap="Reds", standard_scale="var", show=False,
              categories_order=["Primary Tissue", "Derived Organoid (2 wk)"], figsize=(4.5, 2.2))
plt.savefig(FIG / "Fig3B_recheck_C20_dotplot.svg", bbox_inches="tight"); plt.savefig(FIG / "Fig3B_recheck_C20_dotplot.png", dpi=200, bbox_inches="tight")
