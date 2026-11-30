"""
Revision analysis — Sun et al. 2025 cholinergic neuron–GBO co-culture
(GSM8918958; plate-based single-cell, one patient GBO UP-10072, one hiPSC line CW50065).

Original pipeline (Fig 6D): malignant cells = Leiden clusters NOT flagged as neuronal by a
4-gene cholinergic vs 4-gene tumour marker score; per-cell Mann-Whitney U tests.

Revision:
  1. Per-cell inferCNV (infercnvpy) with Neuron-1/-2 wells as the diploid reference.
     A CNV-only logistic classifier (per-chromosome mean inferCNV signal) is trained on
     GBM-only wells (tumour by design) vs held-out Neuron-3 wells, checked by 5-fold CV and
     on the independent conditioned-media wells (tumour by design), then applied to
     co-culture wells.
  2. Concordance of CNV-based calls with the original marker/cluster-based annotation.
  3. GEP1/2/6/9 scores in CNV-confirmed malignant cells, summarised per replicate well
     group (e.g. CoCulture-1 = wells 1A+1B) and compared between conditions with
     replicate-level tests (Welch t / Mann-Whitney on replicate means). Cell-level tests
     are reported only for reference. All conclusions are limited to one patient line.

Gene positions are taken from the GSE141946 object (var: chromosome/start/end).
Outputs -> results/R1-5/, figures/R1-5/
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, scanpy as sc, anndata as ad
import infercnvpy as cnv
from scipy.stats import mannwhitneyu, ttest_ind
from sklearn.metrics import cohen_kappa_score
import matplotlib.pyplot as plt
import config as cfg

warnings.filterwarnings("ignore"); cfg.set_style()
OUT = cfg.RESULTS / "R1-5"; FIG = cfg.FIGURES / "R1-5"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
LOG = open(cfg.LOGS / "R1-5_01_Coculture_inferCNV.log", "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.write(s + "\n")
D = cfg.DATA / "NeuronTumor_Coculture"

# ---------------------------------------------------------------- load (identical QC to original Fig 6D)
a = sc.read_mtx(D / "GSM8918958_matrix.mtx.gz").T
a.obs_names = pd.read_csv(D / "GSM8918958_barcodes.tsv.gz", header=None)[0].values
a.var_names = pd.read_csv(D / "GSM8918958_features.tsv.gz", header=None, sep="\t")[1].str.upper().values
a.var_names_make_unique()
meta = pd.read_csv(D / "GSM8918958_samplesheet.csv.gz").set_index("Cell_barcode")
a.obs = a.obs.join(meta[["Sample", "Well"]])
a.obs["condition"] = a.obs.Sample.str.split("-").str[0].map(
    {"GBO": "GBM only", "CondMedia": "GBM + CM", "CoCulture": "GBM + neurons", "Neuron": "Neurons only"})
a.obs["replicate"] = a.obs.Sample.str[:-1]          # e.g. CoCulture-1 (A+B halves pooled)
a.var["mt"] = a.var_names.str.startswith("MT-")
sc.pp.calculate_qc_metrics(a, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
n0 = a.n_obs
a = a[(a.obs.total_counts >= 1000) & (a.obs.pct_counts_mt < 20)].copy()
log(f"Cells after QC: {a.n_obs}/{n0}\n" + a.obs.groupby(["condition", "replicate"]).size().to_string())
a.layers["counts"] = a.X.copy()
sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)

# ---------------------------------------------------------------- original annotation (re-implemented)
b = a.copy(); b.raw = b.copy()
sc.pp.regress_out(b, ["total_counts", "pct_counts_mt"]); sc.pp.scale(b, max_value=10)
sc.tl.pca(b, svd_solver="arpack"); sc.pp.neighbors(b, n_neighbors=15, n_pcs=30); sc.tl.leiden(b, resolution=0.5, random_state=0)
sc.tl.score_genes(b, [g for g in ["CHAT", "SLC18A3", "ACHE", "ISL1"] if g in b.var_names], score_name="Chol", use_raw=True)
sc.tl.score_genes(b, [g for g in ["EGFR", "VIM", "CD44", "PTEN"] if g in b.var_names], score_name="Tum", use_raw=True)
neur_cl = [cl for cl, g in b.obs.groupby("leiden") if g.Sample.str.contains("CoCulture").mean() > 0.5 and g.Chol.mean() > g.Tum.mean()]
a.obs["orig_call"] = np.where(b.obs.leiden.isin(neur_cl), "neuron", "malignant")
a.obs.loc[a.obs.condition == "Neurons only", "orig_call"] = "neuron (neuron-only well)"
a.obs["leiden"] = b.obs.leiden.values
log(f"\nOriginal rule flagged neuronal clusters: {neur_cl}")

# ---------------------------------------------------------------- inferCNV
pos = ad.read_h5ad(cfg.JACOB_H5AD, backed="r").var[["chromosome", "start", "end"]].copy()
pos = pos[~pos.index.duplicated()]
pos.index = pos.index.str.upper()
common = [g for g in a.var_names if g in pos.index and str(pos.loc[g, "chromosome"]).startswith("chr")]
c = a[:, common].copy()
c.var[["chromosome", "start", "end"]] = pos.loc[common].values
c.var["start"] = c.var.start.astype(float); c.var["end"] = c.var.end.astype(float)
c = c[:, c.var.chromosome.isin([f"chr{i}" for i in list(range(1, 23)) + ["X"]])].copy()
log(f"Genes with genomic position: {c.n_vars}")
c.obs["cnv_ref"] = np.where(c.obs.replicate.isin(["Neuron-1", "Neuron-2"]), "ref", "query")
cnv.tl.infercnv(c, reference_key="cnv_ref", reference_cat=["ref"], window_size=100, step=1)
cnv.tl.pca(c); cnv.pp.neighbors(c); cnv.tl.leiden(c, resolution=0.5); cnv.tl.cnv_score(c)
X = c.obsm["X_cnv"]; X = X.toarray() if hasattr(X, "toarray") else X
c.obs["cnv_mag"] = np.sqrt((X ** 2).mean(1))       # per-cell CNV magnitude
# chr7 gain / chr10 loss, the canonical GBM CNA in this line?
chr_pos = c.uns["cnv"]["chr_pos"]
order = sorted(chr_pos.items(), key=lambda kv: kv[1])
bounds = {ch: (st, order[i + 1][1] if i + 1 < len(order) else X.shape[1]) for i, (ch, st) in enumerate(order)}
chr_mean = pd.DataFrame({ch: X[:, s:e].mean(1) for ch, (s, e) in bounds.items()}, index=c.obs_names)
# Ground truth by design: GBM-only and CM wells contain only tumour cells; neuron-only wells only neurons.
# Train a CNV-only classifier (logistic regression on per-chromosome mean inferCNV signal) on
# GBM-only wells (tumour) vs held-out Neuron-3 wells (neuron); validate on CM wells (expected tumour)
# by 5-fold CV and on the independent CM wells; then apply to co-culture wells.
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
log("\nMean inferCNV signal per chromosome by condition\n" + chr_mean.groupby(c.obs.condition).mean().T.round(3).to_string())
tr = c.obs.condition.eq("GBM only") | c.obs.replicate.eq("Neuron-3")
Xtr = chr_mean[tr].values; ytr = c.obs.loc[tr, "condition"].eq("GBM only").astype(int).values
clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
cvp = cross_val_predict(clf, Xtr, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
log(f"5-fold CV on GBM-only vs Neuron-3: AUC={roc_auc_score(ytr, cvp):.3f}, accuracy={((cvp > 0.5) == ytr).mean():.1%}")
clf.fit(Xtr, ytr)
c.obs["p_malignant_cnv"] = clf.predict_proba(chr_mean.values)[:, 1]
c.obs.loc[tr, "p_malignant_cnv"] = cvp                      # out-of-fold for training cells
c.obs["cnv_call"] = np.where(c.obs.p_malignant_cnv > 0.5, "malignant (CNV+)", "non-malignant (CNV-)")
coef = pd.Series(clf.coef_[0], index=chr_mean.columns).sort_values()
log("Classifier weights (most informative chromosomes)\n" + coef.round(2).to_string())
tab = pd.crosstab([c.obs.condition], c.obs.cnv_call); log("\nCNV call by condition\n" + tab.to_string())
log(f"Independent validation, CM wells (all tumour by design): {(c.obs.loc[c.obs.condition=='GBM + CM','cnv_call'].str.startswith('malignant')).mean():.1%} called malignant")
log(f"Neuron-1/2 wells (reference): {(c.obs.loc[c.obs.replicate.isin(['Neuron-1','Neuron-2']),'cnv_call'].str.startswith('malignant')).mean():.1%} called malignant")
cm = pd.crosstab(a.obs.orig_call, c.obs.cnv_call); log("\nOriginal marker/cluster call vs CNV call\n" + cm.to_string())
q = c.obs.condition == "GBM + neurons"
y1 = (a.obs.loc[q, "orig_call"] == "malignant").astype(int); y2 = (c.obs.loc[q, "cnv_call"].str.startswith("malignant")).astype(int)
kap = cohen_kappa_score(y1, y2)
log(f"Co-culture wells: original vs CNV agreement {(y1 == y2).mean():.1%}, kappa={kap:.2f}")
thr = 0.5
prof = chr_mean.groupby(c.obs.cnv_call).mean().T
log("\nMean inferCNV signal per chromosome (CNV+ vs CNV- cells)\n" + prof.round(3).to_string())

# ---------------------------------------------------------------- GEP scores in CNV-confirmed malignant cells
top = pd.read_csv(cfg.GEP_TOP50)
for k in cfg.KEY_GEPS:
    sc.tl.score_genes(a, [g for g in top[f"GEP_{k}"].dropna().str.upper() if g in a.var_names], score_name=f"GEP{k}", random_state=0)
a.obs["cnv_call"] = c.obs.cnv_call; a.obs["cnv_mag"] = c.obs.cnv_mag; a.obs["p_malignant_cnv"] = c.obs.p_malignant_cnv
mal = a.obs[(a.obs.cnv_call.str.startswith("malignant")) & (a.obs.condition != "Neurons only")]
rep = mal.groupby(["condition", "replicate"])[[f"GEP{k}" for k in cfg.KEY_GEPS]].mean()
rep["n_cells"] = mal.groupby(["condition", "replicate"]).size()
log("\nPer-replicate mean GEP scores (CNV-confirmed malignant cells)\n" + rep.round(3).to_string())
rows = []
for k in cfg.KEY_GEPS:
    g = f"GEP{k}"
    for a_, b_ in [("GBM only", "GBM + neurons"), ("GBM only", "GBM + CM"), ("GBM + CM", "GBM + neurons")]:
        x, y = rep.loc[a_, g], rep.loc[b_, g]
        xc, yc = mal.loc[mal.condition == a_, g], mal.loc[mal.condition == b_, g]
        rows.append(dict(GEP=g, contrast=f"{a_} -> {b_}", n_rep=f"{len(x)} vs {len(y)}",
                         delta_rep_mean=y.mean() - x.mean(), welch_p_rep=ttest_ind(y, x, equal_var=False).pvalue,
                         mwu_p_rep=mannwhitneyu(y, x).pvalue, n_cells=f"{len(xc)} vs {len(yc)}",
                         mwu_p_cells_reference_only=mannwhitneyu(yc, xc).pvalue))
R = pd.DataFrame(rows); R.to_csv(OUT / "coculture_GEP_replicate_level_tests.csv", index=False)
log("\nReplicate-level tests (unit = replicate well group; single patient line)\n" + R.round(4).to_string(index=False))
# same with original annotation for comparison
mo = a.obs[(a.obs.orig_call == "malignant")]
rep_o = mo.groupby(["condition", "replicate"])[[f"GEP{k}" for k in cfg.KEY_GEPS]].mean()
rep.to_csv(OUT / "coculture_GEP_per_replicate_CNV.csv"); rep_o.to_csv(OUT / "coculture_GEP_per_replicate_original_annotation.csv")
a.obs.to_csv(OUT / "coculture_cell_annotations_CNV_vs_original.csv.gz")
cm.to_csv(OUT / "confusion_original_vs_CNV.csv"); prof.to_csv(OUT / "chromosome_mean_CNV_signal.csv")

# ---------------------------------------------------------------- figures
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3))
for cond, col in zip(["Neurons only", "GBM only", "GBM + CM", "GBM + neurons"], ["#4daf4a", "#377eb8", "#984ea3", "#e41a1c"]):
    axs[0].hist(c.obs.loc[c.obs.condition == cond, "p_malignant_cnv"], bins=30, range=(0, 1), alpha=0.5, label=cond, color=col)
axs[0].axvline(thr, color="k", ls="--", lw=0.8); axs[0].set_xlabel("P(malignant | CNV profile)"); axs[0].set_ylabel("cells")
axs[0].legend(frameon=False, fontsize=6.5); axs[0].set_title("CNV-based malignant calling")
prof.plot(ax=axs[1], marker="o", ms=3); axs[1].axhline(0, color="0.6", lw=0.8)
axs[1].set_xticks(range(len(prof))); axs[1].set_xticklabels([s.replace("chr", "") for s in prof.index], fontsize=6)
axs[1].set_ylabel("mean CNV signal"); axs[1].set_title("Per-chromosome inferCNV profile"); axs[1].legend(fontsize=6, frameon=False)
cond = ["GBM only", "GBM + CM", "GBM + neurons"]
for j, k in enumerate(cfg.KEY_GEPS):
    for i, cd in enumerate(cond):
        v = rep.loc[cd, f"GEP{k}"]
        axs[2].scatter(np.full(len(v), j + (i - 1) * 0.25), v, s=14, color=["#377eb8", "#984ea3", "#e41a1c"][i],
                       label=cd if j == 0 else None)
axs[2].set_xticks(range(4)); axs[2].set_xticklabels([f"GEP{k}" for k in cfg.KEY_GEPS])
axs[2].set_ylabel("replicate mean score"); axs[2].legend(frameon=False, fontsize=6.5); axs[2].set_title("Per-replicate GEP scores")
fig.tight_layout(); fig.savefig(FIG / "R1-5_coculture_CNV_and_replicates.pdf"); fig.savefig(FIG / "R1-5_coculture_CNV_and_replicates.png", dpi=300)
try:
    cnv.pl.chromosome_heatmap(c, groupby="condition", show=False, save=False)
    plt.savefig(FIG / "R1-5_coculture_inferCNV_heatmap.png", dpi=200, bbox_inches="tight")
except Exception as ex:
    log(f"heatmap skipped: {ex}")
log("Done."); LOG.close()
