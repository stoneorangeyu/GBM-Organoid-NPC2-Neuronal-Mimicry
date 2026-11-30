"""
Revision analysis — TCGA-GBM bulk analyses (Fig 7)

Concern: bulk GEP scores (esp. GEP6/GEP9 neuronal genes) and the NuSVR NPC2
fraction may simply track non-malignant brain (normal neurons) and tumour purity;
survival tests were unadjusted and uncorrected for 16 GEPs.

Analyses
  A. GEP scores (mean z of Table S1 top-50 genes, as original Fig 7) for 16 GEPs;
     normal-neuron score (12 pan-neuronal markers minus any GEP9 gene); purity
     (Firehose 'Tumor_purity', ABSOLUTE-based).
  B. Correlation of each GEP with each deconvolved Neftel fraction (original Fig 7C),
     then partial Spearman correlation adjusting for purity + neuron score; BH over 16x6.
  C. Cox proportional hazards per GEP (per 1 SD), univariable and adjusted for age,
     sex, purity (+ IDH/MGMT when data/TCGA-GBM/*IDH*MGMT* clinical table is supplied);
     BH over 16 GEPs. Median-split log-rank with BH as in the original figure.

Outputs -> results/R1-6_R2-7/, figures/R1-6_R2-7/
"""
import sys, warnings, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr
from statsmodels.stats.multitest import multipletests
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test
import matplotlib.pyplot as plt
import config as cfg

warnings.filterwarnings("ignore"); cfg.set_style()
OUT = cfg.RESULTS / "R1-6_R2-7"; FIG = cfg.FIGURES / "R1-6_R2-7"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
LOG = open(cfg.LOGS / "R1-6_R2-7_01_TCGA.log", "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.write(s + "\n")
T = cfg.DATA / "TCGA-GBM"
bh = lambda p: multipletests(np.asarray(p, float), method="fdr_bh")[1]

# ---------------------------------------------------------------- A. data and scores
e = pd.read_csv(T / "Human__TCGA_GBM__UNC__RNAseq__HiSeq_RNA__01_28_2016__BI__Gene__Firehose_RSEM_log2.cct", sep="\t", index_col=0)
e.index = [str(i).split("|")[0].strip().upper() for i in e.index]
e = e[~e.index.duplicated()]
e.columns = e.columns.str[:12].str.replace(".", "-").str.upper()
e = e.T.groupby(level=0).mean().T.apply(pd.to_numeric, errors="coerce").fillna(0)
z = e.sub(e.mean(1), axis=0).div(e.std(1) + 1e-6, axis=0)
top = pd.read_csv(cfg.GEP_TOP50)
S = pd.DataFrame(index=z.columns)
for k in range(1, 17):
    g = [x for x in top[f"GEP_{k}"].dropna().astype(str).str.upper() if x in z.index]
    S[f"GEP{k}"] = z.loc[g].mean()
NEUR = {"RBFOX3", "SYT1", "GAD1", "GAD2", "SLC17A7", "NEFL", "NEFM", "GABRA1", "SYN1", "CAMK2A", "NRGN", "SNAP25"}
NEUR -= set(top["GEP_9"].dropna().str.upper()) | set(top["GEP_6"].dropna().str.upper())
S["NEURON_normal"] = z.loc[[g for g in NEUR if g in z.index]].mean()
log(f"Neuron reference genes used ({len(NEUR)}): {sorted(NEUR)}")

c = pd.read_csv(T / "Human__TCGA_GBM__MS__Clinical__Clinical__01_28_2016__BI__Clinical__Firehose.tsi.txt", sep="\t", index_col=0).T
c.index = c.index.str.replace(".", "-").str[:12].str.upper()
clin = pd.DataFrame(index=c.index)
clin["age"] = pd.to_numeric(c.years_to_birth, errors="coerce")
clin["male"] = (c.gender == "male").astype(float)
clin["purity"] = pd.to_numeric(c.Tumor_purity, errors="coerce")
os_ = c.overallsurvival.astype(str).str.split(",", expand=True)
clin["time"] = pd.to_numeric(os_[0], errors="coerce"); clin["event"] = pd.to_numeric(os_[1], errors="coerce")

# IDH1 / MGMT / G-CIMP from cBioPortal study gbm_tcga_pub2013 (Brennan et al., Cell 2013), read through the
# cBioPortal web API on 2026-11-21 and saved as results/R1-6_R2-7/TCGA_IDH_MGMT_cBioPortal_gbm_tcga_pub2013.tsv
idf = OUT / "TCGA_IDH_MGMT_cBioPortal_gbm_tcga_pub2013.tsv"
HAS_IDH = idf.exists()
if HAS_IDH:
    x = pd.read_csv(idf, sep="\t", index_col=0).reindex(clin.index)
    clin["IDH_or_GCIMP"] = np.where(x.IDH1_status.isna() & x.G_CIMP.isna(), np.nan,
                                    ((x.IDH1_status == "Mutant") | (x.G_CIMP == "G-CIMP")).astype(float))
    clin["MGMT_meth"] = x.MGMT_status.map({"METHYLATED": 1.0, "UNMETHYLATED": 0.0})
    log(f"IDH/G-CIMP and MGMT loaded from {idf.name}")
else:
    log("NOTE: IDH/MGMT annotations not supplied -> Cox models adjusted for age, sex, purity only.")

dec = pd.read_csv(T / "TCGA_GBM_CancerCell2020_Deconvolution.csv", index_col=0)[cfg.SUBTYPES6]
d = S.join(dec, how="inner").join(clin, how="left")
d.to_csv(OUT / "TCGA_scores_fractions_clinical.csv")
log(f"Samples with expression + deconvolution: {len(d)}; with purity: {d.purity.notna().sum()}; with OS: {d.time.notna().sum()}")

# ---------------------------------------------------------------- confounding check
conf = pd.DataFrame({k: [spearmanr(d[k], d["NEURON_normal"]).correlation,
                         spearmanr(d[k], d["purity"], nan_policy="omit").correlation]
                     for k in [f"GEP{i}" for i in range(1, 17)] + cfg.SUBTYPES6},
                    index=["rho_vs_neuron", "rho_vs_purity"]).T
conf.to_csv(OUT / "confounder_correlations.csv")
log("\nSpearman rho of each GEP / Neftel fraction with normal-neuron score and purity\n" + conf.round(2).to_string())

# ---------------------------------------------------------------- B. partial correlations
def partial_spearman(x, y, covs):
    m = pd.concat([x, y, covs], axis=1).dropna()
    r = m.rank()
    X = np.column_stack([np.ones(len(r)), r.iloc[:, 2:].values])
    res = lambda v: v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
    rx, ry = res(r.iloc[:, 0].values), res(r.iloc[:, 1].values)
    rho, p = pearsonr(rx, ry)
    return rho, p, len(m)

rows = []
for k in range(1, 17):
    g = f"GEP{k}"
    for st in cfg.SUBTYPES6:
        r0, p0 = pearsonr(d[g], d[st])
        s0 = spearmanr(d[g], d[st])
        r1, p1, n1 = partial_spearman(d[g], d[st], d[["purity"]])
        r2, p2, n2 = partial_spearman(d[g], d[st], d[["purity", "NEURON_normal"]])
        rows.append(dict(GEP=g, state=st, pearson_r=r0, pearson_p=p0, spearman_rho=s0.correlation, spearman_p=s0.pvalue,
                         partial_rho_purity=r1, p_purity=p1, partial_rho_purity_neuron=r2, p_purity_neuron=p2, n=n2))
B = pd.DataFrame(rows)
for col in ["pearson_p", "spearman_p", "p_purity", "p_purity_neuron"]:
    B[col.replace("p", "q", 1) if col.startswith("p_") else col.replace("_p", "_q")] = bh(B[col])
B.to_csv(OUT / "GEP_vs_Neftel_fraction_raw_and_partial.csv", index=False)
show = B[B.GEP.isin(["GEP1", "GEP2", "GEP6", "GEP9"])]
log("\n[B] GEP vs deconvolved state fraction: raw Pearson (original Fig 7C) vs partial Spearman (purity, purity+neuron)\n"
    + show[["GEP", "state", "pearson_r", "pearson_q", "partial_rho_purity", "q_purity",
            "partial_rho_purity_neuron", "q_purity_neuron", "n"]].round(3).to_string(index=False))

# ---------------------------------------------------------------- C. survival
sv = d.dropna(subset=["time", "event", "age", "purity"]).copy()
sv = sv[sv.time > 0]
covs = ["age", "male", "purity"] + (["IDH_or_GCIMP"] if HAS_IDH else [])
rowsC = []
for k in range(1, 17):
    g = f"GEP{k}"; sv["x"] = (sv[g] - sv[g].mean()) / sv[g].std()
    hi = sv[g] > sv[g].median()
    lr = logrank_test(sv.time[hi], sv.time[~hi], sv.event[hi], sv.event[~hi]).p_value
    cu = CoxPHFitter().fit(sv[["time", "event", "x"]], "time", "event")
    dd = sv[["time", "event", "x"] + covs].dropna()
    ca = CoxPHFitter(penalizer=0.0).fit(dd, "time", "event")
    ca2 = CoxPHFitter().fit(sv[["time", "event", "x", "age", "male", "purity", "NEURON_normal"]].dropna(), "time", "event")
    if HAS_IDH:
        dm = sv[["time", "event", "x"] + covs + ["MGMT_meth"]].dropna()
        cm_ = CoxPHFitter(penalizer=0.01).fit(dm, "time", "event")
        dw = sv[(sv.IDH_or_GCIMP == 0)][["time", "event", "x", "age", "male", "purity"]].dropna()
        cw = CoxPHFitter().fit(dw, "time", "event")
    rowsC.append(dict(GEP=g, n=len(sv), events=int(sv.event.sum()), logrank_median_split_p=lr,
                      HR_uni=cu.hazard_ratios_["x"], p_uni=cu.summary.loc["x", "p"],
                      HR_adj=ca.hazard_ratios_["x"], HR_adj_lo=np.exp(ca.summary.loc["x", "coef lower 95%"]),
                      HR_adj_hi=np.exp(ca.summary.loc["x", "coef upper 95%"]), p_adj=ca.summary.loc["x", "p"],
                      n_adj=len(dd), covariates="+".join(covs),
                      HR_adj_neuron=ca2.hazard_ratios_["x"], p_adj_neuron=ca2.summary.loc["x", "p"],
                      **({"HR_adj_MGMT": cm_.hazard_ratios_["x"], "p_adj_MGMT": cm_.summary.loc["x", "p"], "n_MGMT": len(dm),
                          "HR_IDHwt_only": cw.hazard_ratios_["x"], "p_IDHwt_only": cw.summary.loc["x", "p"], "n_IDHwt": len(dw)}
                         if HAS_IDH else {})))
Cx = pd.DataFrame(rowsC)
for col in [c for c in ["logrank_median_split_p", "p_uni", "p_adj", "p_adj_neuron", "p_adj_MGMT", "p_IDHwt_only"] if c in Cx]:
    Cx[col + "_BH"] = bh(Cx[col])
Cx.to_csv(OUT / "TCGA_survival_per_GEP.csv", index=False)
log("\n[C] Survival per GEP (per-SD Cox; BH across 16 GEPs)\n" + Cx.drop(columns=["covariates"]).round(3).to_string(index=False))
log(f"Adjusted model covariates: {covs}")

with pd.ExcelWriter(OUT / "R1-6_R2-7_TCGA_statistics.xlsx") as xw:
    conf.reset_index().to_excel(xw, sheet_name="confounders", index=False)
    B.to_excel(xw, sheet_name="GEP_vs_state_partial", index=False)
    Cx.to_excel(xw, sheet_name="survival", index=False)

# ---------------------------------------------------------------- figures
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.6), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
for ax, col, ttl in [(axs[0], "pearson_r", "Raw Pearson r (original Fig 7C)"),
                     (axs[1], "partial_rho_purity_neuron", "Partial ρ | purity + normal neuron")]:
    hm = B.pivot(index="GEP", columns="state", values=col).reindex(index=[f"GEP{k}" for k in range(1, 17)], columns=cfg.SUBTYPES6)
    qcol = "pearson_q" if col == "pearson_r" else "q_purity_neuron"
    qm = B.pivot(index="GEP", columns="state", values=qcol).reindex_like(hm)
    im = ax.imshow(hm.values, cmap="RdBu_r", vmin=-0.7, vmax=0.7, aspect="auto")
    for i in range(16):
        for j in range(6):
            if qm.values[i, j] < 0.05: ax.text(j, i, "*", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(6)); ax.set_xticklabels(cfg.SUBTYPES6, rotation=45); ax.set_yticks(range(16)); ax.set_yticklabels(hm.index, fontsize=7)
    ax.set_title(ttl, fontsize=8)
plt.colorbar(im, ax=axs[1], shrink=0.7)
ax = axs[2]; y = np.arange(16)
ax.errorbar(Cx.HR_adj, y, xerr=[Cx.HR_adj - Cx.HR_adj_lo, Cx.HR_adj_hi - Cx.HR_adj], fmt="o", ms=3, color="k", ecolor="0.5", capsize=1.5)
for i, r in Cx.iterrows():
    if r.p_adj_BH < 0.05: ax.text(r.HR_adj_hi * 1.02, i, "*", va="center")
ax.axvline(1, color="0.6", lw=0.8); ax.set_yticks(y); ax.set_yticklabels(Cx.GEP, fontsize=7); ax.invert_yaxis()
ax.set_xlabel("HR per SD (adjusted)"); ax.set_title(f"Cox: {'+'.join(covs)}", fontsize=8)
axs[0].invert_yaxis() if False else None
fig.tight_layout()
fig.savefig(FIG / "R1-6_R2-7_TCGA_partial_and_Cox.pdf"); fig.savefig(FIG / "R1-6_R2-7_TCGA_partial_and_Cox.png", dpi=300)
log("Done."); LOG.close()
