"""
Revision analysis — independent single-cell validation in primary GBM tissue:
Neftel et al. 2019 (GSE131928; Smart-seq2, 28 IDH-wt tumours; 10x, 9 tumours).

The GEO TPM matrices contain malignant and non-malignant cells without labels, so:
  1. log2(TPM/10 + 1) (Smart-seq2, as in Neftel) / log2(TPM + 1) (10x); cells with
     <2,000 (SS2) or <500 (10x) detected genes removed.
  2. Non-malignant reference = clusters dominated by macrophage/microglia (PTPRC, CD14, AIF1,
     C1QB), T cell (CD3E, CD2) or oligodendrocyte (MOG, MBP, PLP1) markers.
  3. inferCNV (infercnvpy) with that reference; per tumour, malignant = CNV correlation with the
     tumour's consensus profile AND CNV magnitude above the 95th percentile of reference cells.
  4. In malignant cells: Neftel 6-state scores, GEP1/2/6/9 (Table S1 top-50 genes).
     Per tumour (>=50 malignant cells): Spearman rho of each GEP with each state score,
     state with highest mean GEP; tumour = unit, Wilcoxon signed-rank vs 0, BH.
Outputs -> results/R2-6a/, figures/R2-6a/
"""
import sys, warnings, gc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, scanpy as sc, anndata as ad
import infercnvpy as cnv
from scipy.stats import spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
import config as cfg

warnings.filterwarnings("ignore"); cfg.set_style()
OUT = cfg.RESULTS / "R2-6a"; FIG = cfg.FIGURES / "R2-6a"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
LOG = open(cfg.LOGS / "R2-6a_01_Neftel2019.log", "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
N = cfg.DATA / "Neftel_2019"
FILES = {"SmartSeq2": N / "GSM3828672_Smartseq2_GBM_IDHwt_processed_TPM.tsv.gz",
         "10x": N / "GSM3828673_10X_GBM_IDHwt_processed_TPM.tsv.gz"}

meta = pd.read_excel(N / "GSE131928_single_cells_tumor_name_and_adult_or_peidatric.xlsx", header=None)
h = meta.index[meta[0] == "Sample name"][0]
meta = meta.iloc[h + 1:, [0, 7, 8]]; meta.columns = ["cell", "tumour", "age_group"]
meta = meta.dropna(subset=["cell"]).set_index("cell")

top = pd.read_csv(cfg.GEP_TOP50)
GEPS = {f"GEP{k}": [g for g in top[f"GEP_{k}"].dropna().astype(str).str.upper()] for k in cfg.KEY_GEPS}
raw = pd.read_excel(cfg.NEFTEL_MMC2, header=None)
hdr = next(i for i in range(10) if raw.iloc[i].astype(str).str.contains("MES1|NPC2").any())
nef = raw.iloc[hdr + 1:].copy(); nef.columns = raw.iloc[hdr].astype(str).str.strip()
STATES = {st: sorted(set(nef[st].dropna().astype(str).str.strip().str.upper())) for st in cfg.SUBTYPES6}
pos = ad.read_h5ad(cfg.JACOB_H5AD, backed="r").var[["chromosome", "start", "end"]].copy()
pos = pos[~pos.index.duplicated()]; pos.index = pos.index.str.upper()
NONMAL = {"myeloid": ["PTPRC", "CD14", "AIF1", "C1QB", "CSF1R"], "T": ["CD3E", "CD2", "CD3D"],
          "oligo": ["MOG", "MBP", "PLP1", "MAG"]}

import scipy.sparse as sp
def read_tpm(path):
    """Memory-safe: read gene chunks and keep them sparse; returns AnnData cells x genes."""
    blocks, genes, cols = [], [], None
    for c in pd.read_csv(path, sep="\t", index_col=0, chunksize=1000, engine="c"):
        cols = c.columns if cols is None else cols
        blocks.append(sp.csr_matrix(c.values.astype(np.float32))); genes += list(c.index.astype(str).str.upper())
    X = sp.vstack(blocks).T.tocsr()
    a = ad.AnnData(X, obs=pd.DataFrame(index=cols.astype(str)), var=pd.DataFrame(index=genes))
    return a[:, ~a.var_names.duplicated()].copy()

all_rows, all_sum = [], []
for plat, path in FILES.items():
    if not path.exists():
        log(f"{plat}: file missing, skipped"); continue
    cache = OUT / f"{plat}_per_tumour.csv"
    if cache.exists():
        all_rows += pd.read_csv(cache).to_dict("records"); log(f"{plat}: using cached per-tumour results"); continue
    a = read_tpm(path); n_rows0 = len(all_rows)
    a.obs = a.obs.join(meta)
    a.X.data = np.log2(a.X.data / (10 if plat == "SmartSeq2" else 1) + 1).astype(np.float32)
    a.obs["n_genes"] = np.asarray((a.X > 0).sum(1)).ravel()
    a = a[a.obs.n_genes >= (2000 if plat == "SmartSeq2" else 500)].copy()
    # 10x matrix holds 16k cells: drop genes detected in <20 cells to save memory
    a = a[:, np.asarray((a.X > 0).sum(0)).ravel() >= 20].copy()
    log(f"\n=== {plat}: {a.n_obs} cells, {a.obs.tumour.nunique()} tumours after QC")
    # ---- non-malignant reference by cluster markers
    b = a.copy(); sc.pp.highly_variable_genes(b, n_top_genes=3000, flavor="seurat")
    b = b[:, b.var.highly_variable].copy(); sc.pp.scale(b, max_value=10)
    sc.tl.pca(b, n_comps=30); sc.pp.neighbors(b); sc.tl.leiden(b, resolution=1.0, random_state=0)
    a.obs["leiden"] = b.obs.leiden.values; del b; gc.collect()
    for k, g in NONMAL.items():
        sc.tl.score_genes(a, [x for x in g if x in a.var_names], score_name=f"nm_{k}", random_state=0)
    cl = a.obs.groupby("leiden")[[f"nm_{k}" for k in NONMAL]].mean()
    log("cluster mean marker scores\n" + cl.round(2).to_string())
    # reference = clusters whose best non-malignant marker score is >=0.5 and >=3 SD above the median cluster
    best = cl.max(1); thr_cl = max(0.5, best.median() + 3 * (best - best.median()).abs().median())
    ref_cl = cl.index[best >= thr_cl].tolist()
    a.obs["ref_type"] = np.where(a.obs.leiden.isin(ref_cl), cl.idxmax(1).reindex(a.obs.leiden).values, "candidate")
    log(f"reference clusters: {ref_cl}\n" + a.obs.ref_type.value_counts().to_string())
    # ---- inferCNV
    genes = [g for g in a.var_names if g in pos.index and pos.loc[g, "chromosome"] in [f"chr{i}" for i in range(1, 23)]]
    c = a[:, genes].copy()
    c.var[["chromosome", "start", "end"]] = pos.loc[genes].values
    c.var["start"] = c.var.start.astype(float); c.var["end"] = c.var.end.astype(float)
    c.obs["cnv_ref"] = np.where(c.obs.ref_type == "candidate", "query", "ref")
    cnv.tl.infercnv(c, reference_key="cnv_ref", reference_cat=["ref"], window_size=100, step=5, n_jobs=1)
    X = c.obsm["X_cnv"]; X = X.toarray() if hasattr(X, "toarray") else X
    mag = np.sqrt((X ** 2).mean(1))
    cor = np.full(len(mag), np.nan)
    for t in c.obs.tumour.unique():
        m = (c.obs.tumour == t).values; q = m & (c.obs.cnv_ref == "query").values
        if q.sum() < 20: continue
        cons = X[q][mag[q] >= np.percentile(mag[q], 50)].mean(0)
        cor[m] = [np.corrcoef(r, cons)[0, 1] for r in X[m]]
    r = (c.obs.cnv_ref == "ref").values
    t_mag, t_cor = np.nanpercentile(mag[r], 95), np.nanpercentile(cor[r], 95)
    a.obs["cnv_mag"], a.obs["cnv_cor"] = mag, cor
    a.obs["malignant"] = (a.obs.ref_type == "candidate") & (a.obs.cnv_mag > t_mag) & (a.obs.cnv_cor > t_cor)
    log(f"thresholds: magnitude>{t_mag:.4f}, correlation>{t_cor:.3f}; reference cells passing: "
        f"{((mag[r] > t_mag) & (cor[r] > t_cor)).mean():.1%}")
    log("malignant / total per tumour\n" + a.obs.groupby("tumour").malignant.agg(["sum", "size"]).to_string())
    del c, X; gc.collect()
    a.obs[["tumour", "age_group", "leiden", "ref_type", "cnv_mag", "cnv_cor", "malignant"]].to_csv(OUT / f"{plat}_cell_calls.csv.gz")
    # ---- scores in malignant cells
    m = a[a.obs.malignant].copy(); del a; gc.collect()
    for k, g in {**STATES, **GEPS}.items():
        sc.tl.score_genes(m, [x for x in g if x in m.var_names], score_name=k, random_state=0)
    for t, g in m.obs.groupby("tumour"):
        if len(g) < 50: continue
        row = dict(platform=plat, tumour=t, age_group=g.age_group.iloc[0], n_malignant=len(g),
                   frac_NPC2=(g[cfg.SUBTYPES6].idxmax(1) == "NPC2").mean())
        for gep in GEPS:
            for st in cfg.SUBTYPES6:
                row[f"{gep}~{st}"] = spearmanr(g[gep], g[st]).correlation
            lab = g[cfg.SUBTYPES6].idxmax(1); mm = g.groupby(lab)[gep].mean(); nn = lab.value_counts()
            mm = mm[nn.reindex(mm.index) >= 10]
            row[f"top_state_{gep}"] = mm.idxmax() if len(mm) else np.nan
        all_rows.append(row)
    m.obs.drop(columns=[c_ for c_ in m.obs.columns if c_.startswith("nm_")]).to_csv(OUT / f"{plat}_malignant_scores.csv.gz")
    pd.DataFrame(all_rows[n_rows0:]).to_csv(cache, index=False)
    del m; gc.collect()

T = pd.DataFrame(all_rows); T.to_csv(OUT / "per_tumour_GEP_state_rho.csv", index=False)
rows = []
for sub, d in [("all", T), ("adult", T[T.age_group == "adult"]), ("SmartSeq2", T[T.platform == "SmartSeq2"]), ("10x", T[T.platform == "10x"])]:
    for gep in GEPS:
        for st in cfg.SUBTYPES6:
            v = d[f"{gep}~{st}"].dropna()
            rows.append(dict(subset=sub, GEP=gep, state=st, n_tumours=len(v), median_rho=v.median(),
                             n_positive=int((v > 0).sum()), p=wilcoxon(v).pvalue if len(v) >= 5 else np.nan))
R = pd.DataFrame(rows)
R["BH_q"] = R.groupby("subset").p.transform(lambda p: multipletests(p.fillna(1), method="fdr_bh")[1])
R.to_csv(OUT / "per_tumour_tests.csv", index=False)
log("\nPer-tumour Spearman rho, GEP vs Neftel state (malignant cells), tumour = unit\n" +
    R[R.subset == "all"].pivot(index="GEP", columns="state", values="median_rho").round(2).to_string())
log("\nGEP9 / GEP6 vs NPC2 by subset\n" + R[R.state.eq("NPC2") & R.GEP.isin(["GEP6", "GEP9"])].round(4).to_string(index=False))
for gep in GEPS:
    log(f"top state for {gep}: " + T[f"top_state_{gep}"].value_counts().to_dict().__repr__())

# ---- figure
fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
for ax, gep in zip(axs, ["GEP9", "GEP6"]):
    for j, st in enumerate(cfg.SUBTYPES6):
        for k_, (plat, col) in enumerate([("SmartSeq2", "#4c72b0"), ("10x", "#dd8452")]):
            v = T[T.platform == plat][f"{gep}~{st}"]
            ax.scatter(np.full(len(v), j + (k_ - 0.5) * 0.25), v, s=10, color=col, label=plat if j == 0 else None)
        v = T[f"{gep}~{st}"]; ax.plot([j - 0.3, j + 0.3], [v.median()] * 2, color="k")
        q = R[(R.subset == "all") & (R.GEP == gep) & (R.state == st)].BH_q.iloc[0]
        if q < 0.05: ax.text(j, v.max() + 0.03, "*", ha="center")
    ax.axhline(0, color="0.6", lw=0.8); ax.set_xticks(range(6)); ax.set_xticklabels([s + "-like" for s in cfg.SUBTYPES6], rotation=30)
    ax.set_ylabel(f"per-tumour ρ ({gep} vs state)"); ax.set_title(f"{cfg.GEP_LABELS[int(gep[3:])]} — Neftel 2019 malignant cells")
axs[0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "R2-6a_Neftel2019_GEP_state.pdf"); fig.savefig(FIG / "R2-6a_Neftel2019_GEP_state.png", dpi=300)
log("Done."); LOG.close()
