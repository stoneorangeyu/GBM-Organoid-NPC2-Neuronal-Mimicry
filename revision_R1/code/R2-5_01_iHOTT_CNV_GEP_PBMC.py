"""
Revision analysis — iHOTT tumour–PBMC co-culture (3 patients)

Original pipeline (Fig 6A): non-immune cells -> Leiden -> clusters with tumour-marker score >
brain-resident score = malignant; per-cell Mann-Whitney Tumor vs Tumor_PBMC.

Revision
  1. Per-cell inferCNV was attempted and rejected for this dataset (see design note in code
     and logs/R2-5_01_iHOTT_run*_REJECTED.log); malignant cells = consensus of the original
     marker/cluster rule and the authors' meta-atlas annotation.
  2. Cross-tabulation of the original rule against the authors' annotations.
  3. GEP1/2/6/9 per patient (pseudobulk of CNV-malignant cells): Tumor vs Tumor_PBMC.
  4. PBMC activation (R2-5): PBMC_Input vs PBMCs recovered after co-culture, per patient and
     lineage: activation (CD69, HLA-DRA, IL2RA, TNFRSF9, ICOS), cytotoxic (GZMB, PRF1, NKG7,
     IFNG, GNLY), exhaustion (PDCD1, HAVCR2, LAG3, TOX, CTLA4), proliferation (MKI67, TOP2A).

Outputs -> results/R2-5/, figures/R2-5/
"""
import sys, warnings, gc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, scanpy as sc, anndata as ad
import infercnvpy as cnv
from sklearn.metrics import cohen_kappa_score
import matplotlib.pyplot as plt
import config as cfg

warnings.filterwarnings("ignore"); cfg.set_style()
OUT = cfg.RESULTS / "R2-5"; FIG = cfg.FIGURES / "R2-5"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
LOG = open(cfg.LOGS / "R2-5_01_iHOTT.log", "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
rng = np.random.default_rng(0)
H5 = Path(sys.argv[1]) if len(sys.argv) > 1 else cfg.DATA / "iHOTT" / "iHOTT_counts.h5ad"
LYMPH = ["CD8 T cell", "CD4 T cell", "B cell", "NK", "Other T cell"]

# memory-safe loading: open backed, compute QC from the sparse matrix, load subsets only when needed
Ab = sc.read_h5ad(H5, backed="r")
OBS = Ab.obs.copy()
OBS["cond"] = OBS.Co_Culture_Condition.astype(str); OBS["stype"] = OBS.Sample_Type.astype(str)
OBS["anno"] = OBS.Simple_Annotations.astype(str)
mt = Ab.var_names.str.startswith("MT-")
import scipy.sparse as sp
_top = pd.read_csv(cfg.GEP_TOP50)
_need = set(_top.stack().astype(str).str.upper()) | {"CHAT", "RBFOX3", "SYP", "MAP2", "SOX2", "PAX6", "SLC1A3",
        "EGFR", "CD44", "VIM", "PTEN", "MKI67", "CD69", "HLA-DRA", "IL2RA", "TNFRSF9", "ICOS", "GZMB", "PRF1",
        "NKG7", "IFNG", "GNLY", "PDCD1", "HAVCR2", "LAG3", "TOX", "CTLA4", "TOP2A"}
def load(idx, chunk=4000, n_hvg=5000):
    """Chunked load: per-cell QC and normalisation on ALL genes, then keep HVGs + needed genes."""
    idx = np.asarray(idx); vn = Ab.var_names
    # choose genes on a 8,000-cell subsample
    sub = Ab[np.sort(rng.choice(np.flatnonzero(OBS.index.isin(idx)), min(8000, len(idx)), replace=False))].to_memory()
    sc.pp.normalize_total(sub, target_sum=1e4); sc.pp.log1p(sub)
    sc.pp.highly_variable_genes(sub, n_top_genes=n_hvg)
    keep = np.flatnonzero(sub.var.highly_variable.values | vn.isin(list(_need))); del sub
    pos_i = np.flatnonzero(OBS.index.isin(idx)); blocks = []; qc = []
    for i in range(0, len(pos_i), chunk):
        x = Ab[pos_i[i:i + chunk]].to_memory().X.tocsr().astype(np.float32)
        tot = np.asarray(x.sum(1)).ravel(); mtc = np.asarray(x[:, mt].sum(1)).ravel()
        x = sp.diags(1e4 / np.maximum(tot, 1)) @ x; x.data = np.log1p(x.data)
        blocks.append(x[:, keep].tocsr()); qc.append(np.c_[tot, 100 * mtc / np.maximum(tot, 1)])
    qc = np.vstack(qc)
    a = ad.AnnData(sp.vstack(blocks).tocsr(), obs=OBS.iloc[pos_i].copy(), var=pd.DataFrame(index=vn[keep]))
    a.obs["total_counts"] = qc[:, 0]; a.obs["pct_counts_mt"] = qc[:, 1]
    a.uns["log1p"] = {"base": None}
    return a
class _A:                                   # minimal shim so downstream code can use A.obs
    obs = OBS
A = _A()
pos = ad.read_h5ad(cfg.JACOB_H5AD, backed="r").var[["chromosome", "start", "end"]].copy()
pos = pos[~pos.index.duplicated()]; pos.index = pos.index.str.upper()
genes = [g for g in Ab.var_names if g in pos.index and pos.loc[g, "chromosome"] in [f"chr{i}" for i in range(1, 23)]]

# ---------------------------------------------------------------- 1. per-patient inferCNV
RUN_CNV = False
# Per-cell inferCNV was attempted twice and REJECTED for this dataset (logs kept in logs/):
#  run 1, PBMC lymphocytes as reference: consensus "CNV" profiles were nearly identical in all three
#         patients (between-patient r = 0.92-0.97) -> lineage (lymphocyte vs neural) expression bias,
#         not copy number; 65-99% of cells "malignant" by construction.
#  run 2, cross-patient reference (other patients' tumour cells): weak private signal; only 1-28% called.
# iHOTT tumour fractions were FACS-sorted GFP+ cells from the transduced tumour suspension (Baisiwala
# et al.), so they are tumour-derived; non-malignant tumour-resident lineages are removed below using
# both the original marker/cluster rule and the authors' meta-atlas annotation. CNV-based validation
# of malignant identity is therefore provided by the Sun co-culture (R1-5_01) and the CNV-purified
# Jacob object, not by iHOTT.
NONMAL_AUTHOR = {"Microglia", "Oligodendrocyte"}
T = load(OBS.index[OBS.stype == "Tumor"])
TUM = T.obs[(T.obs.total_counts >= 1000) & (T.obs.pct_counts_mt < 20)]
calls = pd.DataFrame(index=TUM.index)
calls["cnv_malignant"] = ~TUM.anno.isin(NONMAL_AUTHOR)        # placeholder name kept for downstream code
# ---------------------------------------------------------------- 2. original rule (re-implemented, as Fig 6A) and concordance
T = T[calls.index].copy()
T.obs = T.obs.join(calls[["cnv_malignant"]])
T.obs = T.obs.rename(columns={"cnv_malignant": "author_tumour"})
T = T[T.obs.cond.isin(["Tumor", "Tumor_PBMC"])].copy()
# memory-safe re-implementation: regress/scale/PCA on 3,000 HVGs (the original scaled all genes);
# marker scores still use all genes (raw)
b = T.copy(); b.raw = b.copy()
sc.pp.highly_variable_genes(b, n_top_genes=3000, batch_key="Patient_ID"); b = b[:, b.var.highly_variable].copy()  # from the loaded gene set
sc.pp.regress_out(b, ["total_counts", "pct_counts_mt"]); sc.pp.scale(b, max_value=10)
sc.tl.pca(b, svd_solver="arpack"); sc.pp.neighbors(b, n_neighbors=15, n_pcs=30); sc.tl.leiden(b, resolution=0.5, random_state=0)
sc.tl.score_genes(b, [g for g in ["RBFOX3", "SYP", "MAP2", "SOX2", "PAX6", "SLC1A3"] if g in b.var_names], score_name="Brain", use_raw=True)
sc.tl.score_genes(b, [g for g in ["EGFR", "CD44", "VIM", "PTEN", "MKI67"] if g in b.var_names], score_name="Mal", use_raw=True)
mcl = [cl for cl, g in b.obs.groupby("leiden") if g.Mal.mean() > g.Brain.mean()]
T.obs["orig_malignant"] = b.obs.leiden.isin(mcl).values
del b; gc.collect()
T.obs["consensus_malignant"] = T.obs.orig_malignant & T.obs.author_tumour
ca = pd.crosstab(T.obs.anno, T.obs.orig_malignant)
log("\nOriginal marker/cluster rule by authors' annotation (columns: called malignant)\n" + ca.to_string())
log(f"Cells malignant by original rule: {T.obs.orig_malignant.mean():.1%}; by consensus of both: {T.obs.consensus_malignant.mean():.1%}")
ca.to_csv(OUT / "original_rule_by_author_annotation.csv")

# ---------------------------------------------------------------- 3. GEP per patient
top = pd.read_csv(cfg.GEP_TOP50)
for k in cfg.KEY_GEPS:
    sc.tl.score_genes(T, [g for g in top[f"GEP_{k}"].dropna().str.upper() if g in T.var_names], score_name=f"GEP{k}", random_state=0)
G = [f"GEP{k}" for k in cfg.KEY_GEPS]
rows = []
for lab, mask in [("consensus (rule & author annotation)", T.obs.consensus_malignant), ("original rule", T.obs.orig_malignant)]:
    pb = T.obs[mask].groupby(["Patient_ID", "cond"])[G].mean().unstack("cond")
    n = T.obs[mask].groupby(["Patient_ID", "cond"]).size().unstack("cond")
    for g in G:
        d = pb[(g, "Tumor_PBMC")] - pb[(g, "Tumor")]
        for pid in d.index:
            rows.append(dict(cells=lab, GEP=g, patient=pid, tumor=pb.loc[pid, (g, "Tumor")],
                             tumor_pbmc=pb.loc[pid, (g, "Tumor_PBMC")], delta=d[pid],
                             n_tumor=n.loc[pid, "Tumor"], n_tumor_pbmc=n.loc[pid, "Tumor_PBMC"]))
P = pd.DataFrame(rows); P.to_csv(OUT / "iHOTT_GEP_per_patient.csv", index=False)
log("\nGEP per patient, Tumor vs Tumor+PBMC (pseudobulk mean score)\n" + P.round(3).to_string(index=False))
log("\nDirection summary (patients with increase / 3)\n" + P.groupby(["cells", "GEP"]).delta.apply(lambda x: f"{(x > 0).sum()}/{len(x)} up, median {x.median():+.3f}").to_string())

# ---------------------------------------------------------------- 4. PBMC activation
SIG = {"activation": ["CD69", "HLA-DRA", "IL2RA", "TNFRSF9", "ICOS"],
       "cytotoxic": ["GZMB", "PRF1", "NKG7", "IFNG", "GNLY"],
       "exhaustion": ["PDCD1", "HAVCR2", "LAG3", "TOX", "CTLA4"],
       "proliferation": ["MKI67", "TOP2A"]}
TOBS = T.obs.copy(); del T; gc.collect()
I = load(OBS.index[OBS.stype == "PBMC"]); I = I[I.obs.total_counts >= 500].copy()
for k, gl in SIG.items():
    sc.tl.score_genes(I, [g for g in gl if g in I.var_names], score_name=k, random_state=0)
for gname in ["CD69", "HLA-DRA", "IFNG", "GZMB", "IL2RA", "PDCD1"]:
    I.obs[gname] = np.asarray(I[:, gname].X.todense()).ravel() if gname in I.var_names else np.nan
I.obs["lineage"] = I.obs.anno.replace({"Other T cell": "T other", "CD8 T cell": "CD8 T", "CD4 T cell": "CD4 T"})
cols = list(SIG) + ["CD69", "HLA-DRA", "IFNG", "GZMB", "IL2RA", "PDCD1"]
act = I.obs.groupby(["Patient_ID", "lineage", "cond"])[cols].mean()
act["n_cells"] = I.obs.groupby(["Patient_ID", "lineage", "cond"]).size()
act = act[act.n_cells >= 10]
act.to_csv(OUT / "PBMC_activation_per_patient_lineage.csv")
log("\nPBMC activation per patient x lineage (lineages with >=10 cells per condition)\n" + act.round(3).to_string())
comp = I.obs.groupby(["Patient_ID", "cond"]).lineage.value_counts(normalize=True).unstack(fill_value=0)
comp.to_csv(OUT / "PBMC_lineage_composition.csv")
log("\nPBMC lineage composition before/after co-culture\n" + comp.round(3).to_string())

# ---------------------------------------------------------------- figures
fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
cmp = TOBS.groupby(["Patient_ID", "cond"]).consensus_malignant.mean().unstack()
cmp.to_csv(OUT / "malignant_fraction_per_patient_condition.csv")
cmp.plot.bar(ax=axs[0], color=["#377eb8", "#e41a1c"]); axs[0].set_ylabel("fraction malignant (consensus)")
axs[0].set_title("Malignant fraction of sorted tumour cells"); axs[0].legend(frameon=False, fontsize=7)
sub = P[P.cells.str.startswith("consensus")]
for j, g in enumerate(G):
    for r in sub[sub.GEP == g].itertuples():
        axs[1].plot([j - 0.15, j + 0.15], [r.tumor, r.tumor_pbmc], "-o", ms=3, color="0.4")
axs[1].set_xticks(range(4)); axs[1].set_xticklabels(G); axs[1].set_ylabel("mean score (left Tumor, right +PBMC)")
axs[1].set_title("Malignant cells (consensus), per patient")
ac = act.reset_index(); ac = ac[ac.lineage.isin(["CD8 T", "CD4 T", "Myeloid", "B cell"])]
x = 0; ticks = []
for (pid, lin), g in ac.groupby(["Patient_ID", "lineage"]):
    if set(g.cond) >= {"PBMC_Input", "Tumor_PBMC"}:
        v = g.set_index("cond").activation
        axs[2].plot([x, x + 0.4], [v["PBMC_Input"], v["Tumor_PBMC"]], "-o", ms=3, color="#e41a1c")
        ticks.append((x + 0.2, f"{pid[-4:]}\n{lin}")); x += 1
axs[2].set_xticks([t[0] for t in ticks]); axs[2].set_xticklabels([t[1] for t in ticks], fontsize=6)
axs[2].set_ylabel("activation score (input → after co-culture)"); axs[2].set_title("PBMC activation")
fig.tight_layout(); fig.savefig(FIG / "R2-5_iHOTT_CNV_GEP_PBMC.svg"); fig.savefig(FIG / "R2-5_iHOTT_CNV_GEP_PBMC.pdf"); fig.savefig(FIG / "R2-5_iHOTT_CNV_GEP_PBMC.png", dpi=300)
log("Done."); LOG.close()
