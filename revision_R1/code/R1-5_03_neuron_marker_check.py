"""
Revision analysis — sanity check that malignant-cell objects do not contain normal neurons:
fraction of malignant cells co-expressing >=4 of 11 mature-neuron markers (RBFOX3, SYT1, GAD1, GAD2, SLC17A7,
NEFL, NEFM, GABRA1, SYN1, CAMK2A, NRGN) in LeBlanc (authors' CNV-based malignant annotation) and Jacob (inferCNV).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, scanpy as sc, config as cfg
G = ["RBFOX3", "SYT1", "GAD1", "GAD2", "SLC17A7", "NEFL", "NEFM", "GABRA1", "SYN1", "CAMK2A", "NRGN"]
rows = []
a = cfg.add_symbols(sc.read_h5ad(cfg.LEBLANC_H5AD))
arm = a.obs["sample"].str.extract(r"_(tis|org|cell)_")[0]
n = np.asarray((a[:, [g for g in G if g in a.var_names]].X > 0).sum(1)).ravel()
for k, v in pd.Series(n, index=a.obs_names).groupby(arm.values): rows.append(dict(dataset="LeBlanc", group=k, cells=len(v), frac_ge4=(v >= 4).mean()))
del a
j = sc.read_h5ad(cfg.JACOB_H5AD); j.var_names = j.var_names.str.upper(); j.var_names_make_unique()
n = np.asarray((j[:, [g for g in G if g in j.var_names]].X > 0).sum(1)).ravel()
for k, v in pd.Series(n, index=j.obs_names).groupby(j.obs.Timepoint.astype(str).values): rows.append(dict(dataset="Jacob", group=k, cells=len(v), frac_ge4=(v >= 4).mean()))
R = pd.DataFrame(rows); print(R.to_string(index=False))
R.to_csv(cfg.RESULTS / "R1-5" / "malignant_objects_mature_neuron_marker_check.csv", index=False)
