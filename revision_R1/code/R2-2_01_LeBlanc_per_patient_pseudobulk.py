"""
Revision analysis — LeBlanc et al. 2022 (GSE173278)

Re-tests every Tissue-vs-Organoid(PDE) claim with the PATIENT as the unit:
  A. Per-patient pseudobulk of all 16 cNMF GEP usages; paired Wilcoxon + BH.
  B. Per-patient Neftel 6-state composition; paired Wilcoxon + BH.
  C. Per-patient x Neftel-state pseudobulk: is a GEP shift present *within*
     a state (activation) or only via a change in state composition (selection)?
  D. Kitagawa decomposition of each patient's GEP change into
     composition (between-state) and within-state components.
  E. Sample-level linear mixed model (GEP ~ model + (1|patient)) as sensitivity.
  F. Sensitivity: recurrences (JK196, JK202) as separate tumours; reg1-only.

Usage normalisation: consensus usages are row-normalised to sum to 1 per cell
(fractional usage), the standard cNMF convention. Raw usages give the same
signs (checked in section G and written to the log).

Outputs -> results/R2-2/, figures/R2-2/
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import anndata as ad
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import config as C

warnings.filterwarnings("ignore")
C.set_style()
OUT = C.RESULTS / "R2-2"; FIG = C.FIGURES / "R2-2"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
LOG = open(C.LOGS / "R2-2_01_LeBlanc_per_patient.log", "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.write(s + "\n")

# ---------------------------------------------------------------- load
obs = ad.read_h5ad(C.LEBLANC_H5AD, backed="r").obs.copy()
U_raw = pd.read_csv(C.USAGE_K16, sep="\t", index_col=0)
assert (U_raw.index.values == obs.index.values).all(), "usage / obs order mismatch"
U_raw.columns = [f"GEP{c}" for c in U_raw.columns]
U = U_raw.div(U_raw.sum(1), axis=0)
GEPS = list(U.columns)

obs["model"] = obs["sample"].str.extract(r"_(tis|org|cell)_")[0].map(
    {"tis": "Tissue", "org": "PDE", "cell": "GS"})
obs["state"] = obs["Neftel_Subtype"].astype(str).str.replace("_like", "")
obs["tumour"] = obs["sample"].str.split("_").str[0]          # JK196/JK202 kept separate
obs["donor"] = obs["patient"].astype(str)                    # recurrences merged into donor
obs["region"] = obs["sample"].str.split("_").str[1]
df = pd.concat([obs[["sample", "model", "state", "tumour", "donor", "region"]], U], axis=1)
df = df[df.model.isin(["Tissue", "PDE"])]
log(f"Malignant cells Tissue/PDE: {len(df)}; donors {df.donor.nunique()}; samples {df['sample'].nunique()}")

def bh(p):
    p = np.asarray(p, float); q = np.full_like(p, np.nan); ok = ~np.isnan(p)
    if ok.any(): q[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return q

def paired_table(wide, a="Tissue", b="PDE", feats=None, label=""):
    rows = []
    for g in feats:
        x, y = wide[(g, a)], wide[(g, b)]; ok = x.notna() & y.notna()
        d = (y[ok] - x[ok]).values
        p = wilcoxon(d).pvalue if ok.sum() >= 5 and np.any(d != 0) else np.nan
        rows.append(dict(feature=g, n_patients=int(ok.sum()),
                         mean_tissue=x[ok].mean(), mean_pde=y[ok].mean(),
                         median_delta=np.median(d) if len(d) else np.nan,
                         n_up=int((d > 0).sum()), n_down=int((d < 0).sum()),
                         wilcoxon_p=p))
    t = pd.DataFrame(rows); t["BH_q"] = bh(t.wilcoxon_p); t.insert(0, "analysis", label)
    return t

def pseudobulk(d, unit, feats):
    """cells -> sample means (>=MIN cells) -> unit x model means of samples."""
    n = d.groupby([unit, "model", "sample"]).size()
    s = d.groupby([unit, "model", "sample"])[feats].mean()[n >= C.MIN_CELLS_SAMPLE]
    return s.groupby([unit, "model"]).mean().unstack("model"), s

# ---------------------------------------------------------------- A. GEP usage per patient
wide, smp = pseudobulk(df, "donor", GEPS)
tA = paired_table(wide, feats=GEPS, label="A_per_donor_all_regions")
log("\n[A] Per-donor pseudobulk, Tissue -> PDE (n=10 donors)\n" + tA.round(4).to_string(index=False))
wide.to_csv(OUT / "A_per_donor_GEP_usage.csv")

# ---------------------------------------------------------------- B. Neftel composition per patient
comp = (df.groupby(["donor", "model"]).state.value_counts(normalize=True)
          .unstack("state").fillna(0).reindex(columns=C.SUBTYPES6, fill_value=0))
compw = comp.unstack("model")
tB = paired_table(compw, feats=C.SUBTYPES6, label="B_state_fraction_per_donor")
log("\n[B] Neftel state fraction per donor, Tissue -> PDE\n" + tB.round(4).to_string(index=False))
comp.to_csv(OUT / "B_per_donor_state_fraction.csv")

# ---------------------------------------------------------------- C. within-state, per patient
rowsC = []
for st in C.SUBTYPES6:
    sub = df[df.state == st]
    n = sub.groupby(["donor", "model"]).size().unstack("model")
    keep = n.index[(n.get("Tissue", 0) >= C.MIN_CELLS_SUBTYPE) & (n.get("PDE", 0) >= C.MIN_CELLS_SUBTYPE)]
    if len(keep) == 0: continue
    w = sub[sub.donor.isin(keep)].groupby(["donor", "model"])[GEPS].mean().unstack("model")
    t = paired_table(w, feats=GEPS, label=f"C_within_{st}"); t.insert(1, "state", st)
    rowsC.append(t)
tC = pd.concat(rowsC); tC["BH_q_global"] = bh(tC.wilcoxon_p)
key = tC[tC.feature.isin([f"GEP{g}" for g in C.KEY_GEPS])]
log("\n[C] Within-state Tissue -> PDE, key GEPs (patients with >=10 cells of the state in both)\n"
    + key[["state", "feature", "n_patients", "median_delta", "n_up", "n_down", "wilcoxon_p", "BH_q_global"]]
      .round(4).to_string(index=False))

# ---------------------------------------------------------------- D. Kitagawa decomposition
# delta_mean = sum_s (p_org - p_tis) * (mu_tis+mu_org)/2  [composition]
#            + sum_s (mu_org - mu_tis) * (p_tis+p_org)/2  [within-state]
# Note: cell-weighted per donor (pooled over that donor's samples) so components sum exactly.
rowsD = []
for dn, g in df.groupby("donor"):
    t, o = g[g.model == "Tissue"], g[g.model == "PDE"]
    pt = t.state.value_counts(normalize=True).reindex(C.SUBTYPES6, fill_value=0)
    po = o.state.value_counts(normalize=True).reindex(C.SUBTYPES6, fill_value=0)
    mt = t.groupby("state")[GEPS].mean().reindex(C.SUBTYPES6)
    mo = o.groupby("state")[GEPS].mean().reindex(C.SUBTYPES6)
    # states absent in one arm: use the other arm's mean (contributes to composition only)
    mt = mt.fillna(mo).fillna(0); mo = mo.fillna(mt).fillna(0)
    for gep in GEPS:
        compo = ((po - pt) * (mt[gep] + mo[gep]) / 2).sum()
        within = ((mo[gep] - mt[gep]) * (pt + po) / 2).sum()
        total = o[gep].mean() - t[gep].mean()
        rowsD.append(dict(donor=dn, feature=gep, total=total, composition=compo, within_state=within))
tD = pd.DataFrame(rowsD)
sumD = tD.groupby("feature").agg(median_total=("total", "median"),
                                 median_composition=("composition", "median"),
                                 median_within=("within_state", "median")).reindex(GEPS)
for comp_ in ["composition", "within_state"]:
    sumD[f"p_{comp_}"] = [wilcoxon(tD[tD.feature == g][comp_]).pvalue for g in GEPS]
sumD["frac_within"] = (tD.assign(a=tD.within_state.abs(), b=tD.composition.abs())
                         .groupby("feature").apply(lambda x: x.a.sum() / (x.a.sum() + x.b.sum()))).reindex(GEPS)
log("\n[D] Decomposition of Tissue -> PDE change (per donor, medians; Wilcoxon vs 0)\n"
    + sumD.round(4).to_string())
tD.to_csv(OUT / "D_decomposition_per_donor.csv", index=False)
sumD.to_csv(OUT / "D_decomposition_summary.csv")

# ---------------------------------------------------------------- E. mixed model at sample level
rowsE = []
s = smp.reset_index(); s["is_PDE"] = (s["model"] == "PDE").astype(int)
for gep in GEPS:
    try:
        m = smf.mixedlm(f"{gep} ~ is_PDE", s, groups=s["donor"]).fit(reml=True)
        nm = "is_PDE"
        rowsE.append(dict(feature=gep, beta_PDE=m.params[nm], se=m.bse[nm], p=m.pvalues[nm],
                          n_samples=len(s), n_donors=s.donor.nunique()))
    except Exception as e:
        rowsE.append(dict(feature=gep, beta_PDE=np.nan, se=np.nan, p=np.nan, note=str(e)))
tE = pd.DataFrame(rowsE); tE["BH_q"] = bh(tE.p)
log("\n[E] Sample-level LMM: usage ~ model + (1|donor)\n" + tE.round(5).to_string(index=False))

# ---------------------------------------------------------------- F. sensitivity analyses
wideF1, _ = pseudobulk(df, "tumour", GEPS)
tF1 = paired_table(wideF1, feats=GEPS, label="F1_recurrences_separate_n12")
wideF2, _ = pseudobulk(df[df.region == "reg1"], "donor", GEPS)
tF2 = paired_table(wideF2, feats=GEPS, label="F2_reg1_only")
for t in (tF1, tF2):
    log(f"\n[{t.analysis.iloc[0]}] key GEPs\n" +
        t[t.feature.isin([f'GEP{g}' for g in C.KEY_GEPS])].round(4).to_string(index=False))

# ---------------------------------------------------------------- G. raw-usage sign check
dfr = pd.concat([obs[["sample", "model", "donor"]], U_raw], axis=1)
dfr = dfr[dfr.model.isin(["Tissue", "PDE"])]
wr, _ = pseudobulk(dfr, "donor", GEPS)
tG = paired_table(wr, feats=GEPS, label="G_raw_usage")
agree = (np.sign(tG.median_delta.values) == np.sign(tA.median_delta.values))
log(f"\n[G] Raw vs normalised usage: sign of median delta agrees for {agree.sum()}/16 GEPs")
log(tG[tG.feature.isin([f'GEP{g}' for g in C.KEY_GEPS])].round(4).to_string(index=False))


# ---------------------------------------------------------------- H. per-donor GEP-state association
# Replaces pooled-cell correlations (Fig 4J) and cell-level boxplots (Fig 4E):
# (i) within each donor x model, Spearman rho between GEP usage and each Neftel state score across cells;
# (ii) within each donor x model, which state has the highest mean usage of each key GEP.
from scipy.stats import spearmanr
score_cols = {st: f"{st}_like_Score" for st in C.SUBTYPES6}
sc_df = obs[list(score_cols.values())].rename(columns={v: k for k, v in score_cols.items()})
dfh = pd.concat([df, sc_df.loc[df.index]], axis=1)
rowsH = []
for (dn, md), g in dfh.groupby(["donor", "model"]):
    if len(g) < 100: continue
    means = g.groupby("state")[GEPS].mean()
    nst = g.state.value_counts()
    means = means[nst.reindex(means.index) >= C.MIN_CELLS_SUBTYPE]
    for gep in [f"GEP{k}" for k in C.KEY_GEPS]:
        top = means[gep].idxmax() if len(means) else np.nan
        for st in C.SUBTYPES6:
            rho = spearmanr(g[gep], g[st]).correlation
            rowsH.append(dict(donor=dn, model=md, feature=gep, state=st, rho=rho, top_state=top,
                              n_cells=len(g)))
tH = pd.DataFrame(rowsH)
sumH = (tH.groupby(["model", "feature", "state"]).rho
          .agg(median_rho="median", n_donors="size", n_positive=lambda x: int((x > 0).sum())).reset_index())
sumH["wilcoxon_p_vs0"] = [wilcoxon(tH[(tH.model == r.model) & (tH.feature == r.feature) & (tH.state == r.state)].rho).pvalue
                          for r in sumH.itertuples()]
sumH["BH_q"] = bh(sumH.wilcoxon_p_vs0)
topH = (tH.drop_duplicates(["donor", "model", "feature"])
          .groupby(["model", "feature"]).top_state.value_counts().unstack(fill_value=0))
log("\n[H] Per-donor Spearman rho (GEP usage vs state score), median across donors; NPC2 and AC rows\n" +
    sumH[sumH.state.isin(["NPC2", "NPC1", "AC", "MES1"])].round(3).to_string(index=False))
log("\n[H] Number of donors in which each state has the highest mean usage of the GEP\n" + topH.to_string())
tH.to_csv(OUT / "H_per_donor_GEP_state_spearman.csv", index=False)

# ---------------------------------------------------------------- write tables
with pd.ExcelWriter(OUT / "R2-2_LeBlanc_per_patient_statistics.xlsx") as xw:
    tA.to_excel(xw, sheet_name="A_GEP_per_donor", index=False)
    tB.to_excel(xw, sheet_name="B_state_fraction", index=False)
    tC.to_excel(xw, sheet_name="C_within_state", index=False)
    sumD.reset_index().to_excel(xw, sheet_name="D_decomposition", index=False)
    tE.to_excel(xw, sheet_name="E_mixed_model", index=False)
    tF1.to_excel(xw, sheet_name="F1_recurrence_sep", index=False)
    tF2.to_excel(xw, sheet_name="F2_reg1_only", index=False)
    tG.to_excel(xw, sheet_name="G_raw_usage", index=False)
    sumH.to_excel(xw, sheet_name="H_GEP_state_rho", index=False)
    topH.reset_index().to_excel(xw, sheet_name="H_top_state_counts", index=False)

# ---------------------------------------------------------------- figures
COL = {"Tissue": "#365ba4", "PDE": "#f28a30"}
def paired_panel(ax, wide, feat, title, q=None):
    x, y = wide[(feat, "Tissue")], wide[(feat, "PDE")]; ok = x.notna() & y.notna()
    for a, b in zip(x[ok], y[ok]):
        ax.plot([0, 1], [a, b], color="0.6", lw=0.8, zorder=1)
    ax.scatter(np.zeros(ok.sum()), x[ok], color=COL["Tissue"], s=18, zorder=2)
    ax.scatter(np.ones(ok.sum()), y[ok], color=COL["PDE"], s=18, zorder=2)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Tissue", "PDE"]); ax.set_xlim(-0.4, 1.4)
    ttl = title + (f"\nq={q:.2g}" if q is not None and not np.isnan(q) else "")
    ax.set_title(ttl)

# Fig R2-2a: key GEPs per donor
fig, axs = plt.subplots(1, 4, figsize=(8, 2.6))
for ax, g in zip(axs, C.KEY_GEPS):
    q = tA.set_index("feature").loc[f"GEP{g}", "BH_q"]
    paired_panel(ax, wide, f"GEP{g}", C.GEP_LABELS[g], q)
axs[0].set_ylabel("Mean usage per donor")
fig.tight_layout(); fig.savefig(FIG / "R2-2a_key_GEPs_per_donor.pdf"); fig.savefig(FIG / "R2-2a_key_GEPs_per_donor.png", dpi=300)

# Fig R2-2b: all 16 GEPs effect size per donor
fig, ax = plt.subplots(figsize=(7, 3))
dl = pd.DataFrame({g: wide[(g, "PDE")] - wide[(g, "Tissue")] for g in GEPS})
ax.axhline(0, color="0.5", lw=0.8)
for i, g in enumerate(GEPS):
    ax.scatter(np.full(len(dl), i) + np.random.uniform(-0.15, 0.15, len(dl)), dl[g], s=10, color="0.3")
    q = tA.set_index("feature").loc[g, "BH_q"]
    if q < 0.05: ax.text(i, dl[g].max() * 1.05 if dl[g].max() > 0 else 0.01, "*", ha="center")
ax.set_xticks(range(16)); ax.set_xticklabels([g.replace("GEP", "") for g in GEPS])
ax.set_xlabel("GEP"); ax.set_ylabel("Δ usage (PDE − Tissue) per donor")
ax.set_title("Per-donor change in GEP usage (* BH q<0.05, paired Wilcoxon, n=10)")
fig.tight_layout(); fig.savefig(FIG / "R2-2b_all_GEPs_delta_per_donor.pdf"); fig.savefig(FIG / "R2-2b_all_GEPs_delta_per_donor.png", dpi=300)

# Fig R2-2c: Neftel composition per donor
fig, axs = plt.subplots(1, 6, figsize=(10, 2.6))
for ax, st in zip(axs, C.SUBTYPES6):
    q = tB.set_index("feature").loc[st, "BH_q"]
    paired_panel(ax, compw, st, st + "-like", q)
axs[0].set_ylabel("Fraction of malignant cells")
fig.tight_layout(); fig.savefig(FIG / "R2-2c_state_fraction_per_donor.pdf"); fig.savefig(FIG / "R2-2c_state_fraction_per_donor.png", dpi=300)

# Fig R2-2d: within-state heatmap (median delta), key GEPs, annotated n and q
hm = key.pivot(index="feature", columns="state", values="median_delta").reindex(
    index=[f"GEP{g}" for g in C.KEY_GEPS], columns=C.SUBTYPES6)
qq = key.pivot(index="feature", columns="state", values="BH_q_global").reindex_like(hm)
nn = key.pivot(index="feature", columns="state", values="n_patients").reindex_like(hm)
fig, ax = plt.subplots(figsize=(5.2, 2.6))
v = np.nanmax(np.abs(hm.values))
im = ax.imshow(hm.values, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
for i in range(hm.shape[0]):
    for j in range(hm.shape[1]):
        if np.isnan(hm.values[i, j]): ax.text(j, i, "n/a", ha="center", va="center", fontsize=7); continue
        star = "*" if qq.values[i, j] < 0.05 else ""
        ax.text(j, i, f"{hm.values[i, j]:+.3f}{star}\nn={int(nn.values[i, j])}", ha="center", va="center", fontsize=6.5)
ax.set_xticks(range(6)); ax.set_xticklabels([s + "-like" for s in C.SUBTYPES6], rotation=30)
ax.set_yticks(range(4)); ax.set_yticklabels([C.GEP_LABELS[g] for g in C.KEY_GEPS])
plt.colorbar(im, ax=ax, label="median Δ usage")
ax.set_title("Within-state change, PDE − Tissue (per donor)")
fig.tight_layout(); fig.savefig(FIG / "R2-2d_within_state_heatmap.pdf"); fig.savefig(FIG / "R2-2d_within_state_heatmap.png", dpi=300)

# Fig R2-2e: decomposition bars
fig, ax = plt.subplots(figsize=(4.2, 2.6))
kk = [f"GEP{g}" for g in C.KEY_GEPS]; xx = np.arange(len(kk))
ax.bar(xx - 0.2, sumD.loc[kk, "median_composition"], 0.4, label="composition (state shift)", color="#9e9ac8")
ax.bar(xx + 0.2, sumD.loc[kk, "median_within"], 0.4, label="within-state", color="#41ab5d")
ax.axhline(0, color="0.4", lw=0.8)
ax.set_xticks(xx); ax.set_xticklabels([C.GEP_LABELS[g].replace(" ", "\n", 1) for g in C.KEY_GEPS], fontsize=7)
ax.set_ylabel("median Δ usage"); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "R2-2e_decomposition.pdf"); fig.savefig(FIG / "R2-2e_decomposition.png", dpi=300)
log("\nDone.")
LOG.close()
