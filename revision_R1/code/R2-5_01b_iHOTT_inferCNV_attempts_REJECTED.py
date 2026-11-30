"""
Record of the two per-cell inferCNV designs tried on iHOTT and rejected (kept for transparency).
Logs: logs/R2-5_01_iHOTT_run1_PBMC_reference_REJECTED.log
      logs/R2-5_01_iHOTT_run2_crosspatient_reference_REJECTED.log

Design 1 (PBMC reference): reference = 1,500 PBMC_Input lymphocytes of the same patient;
  1,000 further lymphocytes held out; malignant = CNV magnitude AND correlation with the
  patient consensus profile > 99th percentile of held-out lymphocytes.
  Result: consensus profiles nearly identical across patients (r = 0.92-0.97; +18, +13, -19 in all),
  i.e. lymphocyte-vs-neural expression bias rather than copy number -> rejected.
Design 2 (cross-patient reference): reference = 2,500 tumour-sample cells of the other two patients,
  2,500 more as null; malignant = correlation with patient-private consensus > 99th pct of null.
  Result: weak private signal, 1-28% of cells called -> rejected.

Usage: python R2-5_01b_iHOTT_inferCNV_attempts_REJECTED.py <iHOTT_counts.h5ad> {pbmc|crosspatient}
"""
import sys, gc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, scanpy as sc, anndata as ad
import infercnvpy as cnv
import config as cfg

H5, MODE = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(0)
LYMPH = ["CD8 T cell", "CD4 T cell", "B cell", "NK", "Other T cell"]
A = sc.read_h5ad(H5)
A.obs["cond"] = A.obs.Co_Culture_Condition.astype(str); A.obs["stype"] = A.obs.Sample_Type.astype(str)
A.obs["anno"] = A.obs.Simple_Annotations.astype(str)
A.var["mt"] = A.var_names.str.startswith("MT-")
sc.pp.calculate_qc_metrics(A, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
sc.pp.normalize_total(A, target_sum=1e4); sc.pp.log1p(A)
pos = ad.read_h5ad(cfg.JACOB_H5AD, backed="r").var[["chromosome", "start", "end"]].copy()
pos = pos[~pos.index.duplicated()]; pos.index = pos.index.str.upper()
genes = [g for g in A.var_names if g in pos.index and pos.loc[g, "chromosome"] in [f"chr{i}" for i in range(1, 23)]]
TUM = A.obs[(A.obs.stype == "Tumor") & (A.obs.total_counts >= 1000) & (A.obs.pct_counts_mt < 20)]
cons_all = {}
for pid in sorted(A.obs.Patient_ID.unique()):
    qry = TUM.index[TUM.Patient_ID == pid]
    if MODE == "pbmc":
        o = A.obs[A.obs.Patient_ID == pid]
        lym = o.index[(o.cond == "PBMC_Input") & o.anno.isin(LYMPH)]
        ref = rng.choice(lym, 1500, replace=False); null = rng.choice(np.setdiff1d(lym, ref), 1000, replace=False)
    else:
        oth = rng.permutation(TUM.index[TUM.Patient_ID != pid])[:5000]; ref, null = oth[:2500], oth[2500:]
    c = A[np.concatenate([ref, null, qry]), genes].copy()
    c.var[["chromosome", "start", "end"]] = pos.loc[genes].values
    c.var["start"] = c.var.start.astype(float); c.var["end"] = c.var.end.astype(float)
    c.obs["role"] = "query"; c.obs.loc[ref, "role"] = "ref"; c.obs.loc[null, "role"] = "null"
    cnv.tl.infercnv(c, reference_key="role", reference_cat=["ref"], window_size=100, step=5, n_jobs=1)
    X = c.obsm["X_cnv"]; X = X.toarray() if hasattr(X, "toarray") else X
    mag = np.sqrt((X ** 2).mean(1)); q = (c.obs.role == "query").values; h = (c.obs.role == "null").values
    cons = X[q][mag[q] >= np.percentile(mag[q], 75)].mean(0); cons_all[pid] = cons
    cor = np.array([np.corrcoef(r, cons)[0, 1] for r in X])
    call = cor > np.percentile(cor[h], 99)
    if MODE == "pbmc": call &= mag > np.percentile(mag[h], 99)
    print(pid, "query called malignant:", f"{call[q].mean():.1%}", "null called:", f"{call[h].mean():.1%}")
    del c, X; gc.collect()
print("Between-patient correlation of consensus profiles\n", pd.DataFrame(cons_all).corr().round(2))
