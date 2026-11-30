"""
Revision analysis — Jacob et al. 2020 GBO single-cell data (GSE141946)

Design in the public data: 3 donors / 4 tumour sub-regions
  8036 (Tumor, 2wk, 8wk); 8165C and 8165PV (two sub-regions of one donor; Tumor, 2wk, 24wk);
  8167 (Tumor, 2wk, 24wk).
Main analysis: Tumor -> 2wk, paired within each sample unit (all 4 units have both).
Supplement: later time points (8wk, 24wk), descriptive per donor only.

With only 3 donors no between-donor significance test is meaningful. We report, per unit:
  - mean GEP score in each time point (pseudobulk of malignant cells)
  - Tumor->2wk difference with a cell-bootstrap 95% CI (1000 resamples)
  - Neftel state fractions and within-NPC2 GEP means
and the number of units / donors with a concordant direction.

GEP scores: sc.tl.score_genes on the Table S1 top-50 genes (identical to the original Fig 5D/E code).

Outputs -> results/R1-1/, figures/R1-1/
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, scanpy as sc
import matplotlib.pyplot as plt
import config as cfg

warnings.filterwarnings("ignore"); cfg.set_style()
OUT = cfg.RESULTS / "R1-1"; FIG = cfg.FIGURES / "R1-1"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
LOG = open(cfg.LOGS / "R1-1_01_Jacob_per_donor.log", "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.write(s + "\n")
rng = np.random.default_rng(0)

ad = sc.read_h5ad(cfg.JACOB_H5AD); ad.var_names_make_unique()
top = pd.read_csv(cfg.GEP_TOP50)
GEPS = []
for k in cfg.KEY_GEPS:
    genes = [g for g in top[f"GEP_{k}"].dropna().astype(str) if g in ad.var_names]
    sc.tl.score_genes(ad, genes, score_name=f"GEP{k}", random_state=0)
    GEPS.append(f"GEP{k}"); log(f"GEP{k}: {len(genes)}/50 genes present")

o = ad.obs.copy()
o["unit"] = o["Patient"].astype(str)
o["donor"] = o["unit"].str.replace(r"(C|PV)$", "", regex=True)
o["tp"] = pd.Categorical(o["Timepoint"].astype(str), ["Tumor", "2wk", "8wk", "24wk"], ordered=True)
o["state"] = o["Neftel_Subtype"].astype(str).str.replace("_like", "")
log("\nCells per unit x time point\n" + pd.crosstab(o.unit, o.tp).to_string())

# ---------------------------------------------------------------- pseudobulk per unit x time point
pb = o.groupby(["unit", "tp"], observed=True)[GEPS].mean()
fr = (o.groupby(["unit", "tp"], observed=True).state.value_counts(normalize=True)
        .unstack(fill_value=0).reindex(columns=cfg.SUBTYPES6, fill_value=0))
npc2 = o[o.state == "NPC2"].groupby(["unit", "tp"], observed=True)[GEPS].agg(["mean", "size"])
pb.to_csv(OUT / "Jacob_GEP_score_per_unit_timepoint.csv")
fr.to_csv(OUT / "Jacob_Neftel_fraction_per_unit_timepoint.csv")
npc2.to_csv(OUT / "Jacob_withinNPC2_GEP_per_unit_timepoint.csv")
log("\nMean GEP score per unit x time point\n" + pb.round(3).to_string())
log("\nNeftel state fraction per unit x time point\n" + fr.round(3).to_string())

# ---------------------------------------------------------------- main: Tumor -> 2wk with bootstrap CI
def boot_diff(a, b, n=1000):
    a, b = np.asarray(a), np.asarray(b)
    d = [rng.choice(b, len(b)).mean() - rng.choice(a, len(a)).mean() for _ in range(n)]
    return b.mean() - a.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)

rows = []
for u, g in o.groupby("unit"):
    t, w = g[g.tp == "Tumor"], g[g.tp == "2wk"]
    for gep in GEPS:
        d, lo, hi = boot_diff(t[gep], w[gep])
        rows.append(dict(unit=u, donor=g.donor.iloc[0], feature=gep, contrast="Tumor->2wk",
                         cells="all malignant", n_tumor=len(t), n_2wk=len(w), delta=d, ci_lo=lo, ci_hi=hi))
        tn, wn = t[t.state == "NPC2"], w[w.state == "NPC2"]
        if len(tn) >= cfg.MIN_CELLS_SUBTYPE and len(wn) >= cfg.MIN_CELLS_SUBTYPE:
            d, lo, hi = boot_diff(tn[gep], wn[gep])
            rows.append(dict(unit=u, donor=g.donor.iloc[0], feature=gep, contrast="Tumor->2wk",
                             cells="NPC2-like only", n_tumor=len(tn), n_2wk=len(wn), delta=d, ci_lo=lo, ci_hi=hi))
    for st in cfg.SUBTYPES6:
        rows.append(dict(unit=u, donor=g.donor.iloc[0], feature=f"{st} fraction", contrast="Tumor->2wk",
                         cells="all malignant", n_tumor=len(t), n_2wk=len(w),
                         delta=(w.state == st).mean() - (t.state == st).mean(), ci_lo=np.nan, ci_hi=np.nan))
main = pd.DataFrame(rows)
main["CI_excludes_0"] = (main.ci_lo > 0) | (main.ci_hi < 0)
main.to_csv(OUT / "Jacob_Tumor_to_2wk_per_unit.csv", index=False)
log("\nTumor -> 2wk per unit (delta of means, cell-bootstrap 95% CI)\n" + main.round(3).to_string(index=False))

# concordance summary
summ = (main.groupby(["feature", "cells"])
          .apply(lambda x: pd.Series(dict(units_up=int((x.delta > 0).sum()), units=len(x),
                                          donors_up=int((x.groupby("donor").delta.mean() > 0).sum()),
                                          donors=x.donor.nunique(),
                                          units_up_CI=int(((x.delta > 0) & x.CI_excludes_0).sum()),
                                          units_down_CI=int(((x.delta < 0) & x.CI_excludes_0).sum()))))
          .reset_index())
summ.to_csv(OUT / "Jacob_Tumor_to_2wk_concordance.csv", index=False)
log("\nDirection concordance Tumor -> 2wk\n" + summ.to_string(index=False))

# ---------------------------------------------------------------- figure: per-unit trajectories (supplementary)
COLS = {"8036": "#1b9e77", "8165C": "#d95f02", "8165PV": "#e6ab02", "8167": "#7570b3"}
TP = ["Tumor", "2wk", "8wk", "24wk"]
fig, axs = plt.subplots(2, 4, figsize=(10, 5))
for j, gep in enumerate(GEPS):
    ax = axs[0, j]
    for u in COLS:
        s = pb.loc[u, gep] if u in pb.index.get_level_values(0) else None
        if s is None: continue
        x = [TP.index(t) for t in s.index]
        ax.plot(x, s.values, "-o", color=COLS[u], ms=4, label=u)
        ax.plot(x[:2], s.values[:2], "-", color=COLS[u], lw=2.5)   # emphasise main contrast
    ax.set_xticks(range(4)); ax.set_xticklabels(TP); ax.set_title(cfg.GEP_LABELS[int(gep[3:])])
    if j == 0: ax.set_ylabel("mean score (all malignant)")
axs[0, 0].legend(frameon=False, fontsize=7)
for j, st in enumerate(["AC", "MES1", "NPC1", "NPC2"]):
    ax = axs[1, j]
    for u in COLS:
        s = fr.loc[u, st]; x = [TP.index(t) for t in s.index]
        ax.plot(x, s.values, "-o", color=COLS[u], ms=4)
    ax.set_xticks(range(4)); ax.set_xticklabels(TP); ax.set_title(f"{st}-like fraction")
    if j == 0: ax.set_ylabel("fraction of malignant cells")
fig.suptitle("Jacob et al. GBOs: per-donor trajectories (Tumor→2wk = main contrast; later points descriptive)", fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "R1-1_Jacob_per_donor_trajectories.pdf"); fig.savefig(FIG / "R1-1_Jacob_per_donor_trajectories.png", dpi=300)

# forest plot of Tumor->2wk
fig, axs = plt.subplots(1, 4, figsize=(10, 2.4), sharey=True)
for ax, gep in zip(axs, GEPS):
    d = main[(main.feature == gep)].reset_index(drop=True)
    lab = [f"{r.unit} {'(NPC2)' if r.cells != 'all malignant' else ''}" for r in d.itertuples()]
    y = np.arange(len(d))
    ax.errorbar(d.delta, y, xerr=[d.delta - d.ci_lo, d.ci_hi - d.delta], fmt="o", ms=4,
                color="k", ecolor="0.5", capsize=2)
    ax.axvline(0, color="0.6", lw=0.8); ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=7)
    ax.set_title(cfg.GEP_LABELS[int(gep[3:])], fontsize=8); ax.set_xlabel("Δ score 2wk − Tumor")
fig.tight_layout()
fig.savefig(FIG / "R1-1_Jacob_Tumor_to_2wk_forest.pdf"); fig.savefig(FIG / "R1-1_Jacob_Tumor_to_2wk_forest.png", dpi=300)
log("Done."); LOG.close()
