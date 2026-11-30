"""
Revision analysis — receptor changes (original Fig 3C, cell-level Mann-Whitney) re-tested per patient.

Discovery (LeBlanc, GSE173278): per donor x Neftel state pseudobulk (mean log-normalised expression of
CD44, EGFR, PTPRF in malignant cells; >=10 cells per donor-state-arm), Tissue vs PDE, paired Wilcoxon,
BH within each receptor. Also all malignant cells per donor.
Validation (Jacob, GSE141946): Tumor vs 2-week GBO per sample unit (3 donors / 4 sub-regions),
descriptive only (direction count), as agreed for R1-1.

Outputs: results/R2-2/Fig3C_receptor_per_patient*.csv, figures/R2-2/Fig3C_revised_receptor_per_patient.svg/.png
Plot style matches the original Fig 3C (blue #365ba4 tissue / orange #f28a30 model, grouped boxes by state),
but each box summarises patient-level means and points are individual patients.
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, scanpy as sc
import scipy.sparse as sp
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
import config as cfg

warnings.filterwarnings("ignore"); cfg.set_style()
plt.rcParams.update({"font.size": 11, "svg.fonttype": "none"})
OUT = cfg.RESULTS / "R2-2"; FIG = cfg.FIGURES / "R2-2"
REC = ["CD44", "EGFR", "PTPRF"]; ST = cfg.SUBTYPES6
REC_B = ["DDR1", "LRP1", "PTPRF", "EGFR", "CD44"]   # receptors shown in original Fig 3B (tested on all malignant cells)
BLUE, ORANGE = "#365ba4", "#f28a30"

def expr_table(ad, genes):
    X = ad[:, genes].X; X = X.toarray() if sp.issparse(X) else X
    return pd.DataFrame(X, index=ad.obs_names, columns=genes)

# ---------------------------------------------------------------- discovery
a = cfg.add_symbols(sc.read_h5ad(cfg.LEBLANC_H5AD))
o = a.obs.copy()
o["arm"] = o["sample"].str.extract(r"_(tis|org|cell)_")[0].map({"tis": "Tissue", "org": "PDE", "cell": "GS"})
o["state"] = o["Neftel_Subtype"].astype(str).str.replace("_like", "")
o["donor"] = o["patient"].astype(str)
E = expr_table(a, REC_B).join(o[["arm", "state", "donor"]]); del a
E = E[E.arm.isin(["Tissue", "PDE"])]
rows, pts = [], []
for st in ST + ["All"]:
    sub = E if st == "All" else E[E.state == st]
    n = sub.groupby(["donor", "arm"]).size().unstack()
    keep = n.index[(n.get("Tissue", 0) >= cfg.MIN_CELLS_SUBTYPE) & (n.get("PDE", 0) >= cfg.MIN_CELLS_SUBTYPE)]
    m = sub[sub.donor.isin(keep)].groupby(["donor", "arm"])[REC].mean().unstack("arm")
    for r in REC:
        d = (m[(r, "PDE")] - m[(r, "Tissue")]).dropna()
        p = wilcoxon(d).pvalue if len(d) >= 5 and (d != 0).any() else np.nan
        rows.append(dict(cohort="LeBlanc", receptor=r, state=st, n_patients=len(d), median_delta=d.median(),
                         n_up=int((d > 0).sum()), wilcoxon_p=p))
        for dn in d.index:
            pts.append(dict(cohort="LeBlanc", receptor=r, state=st, donor=dn,
                            Tissue=m.loc[dn, (r, "Tissue")], Model=m.loc[dn, (r, "PDE")]))
R = pd.DataFrame(rows)
R["BH_q"] = R.groupby("receptor").wilcoxon_p.transform(lambda p: pd.Series(multipletests(p.fillna(1), method="fdr_bh")[1], index=p.index).where(p.notna()))

# ---------------------------------------------------------------- validation (Jacob, Tumor vs 2wk)
j = sc.read_h5ad(cfg.JACOB_H5AD); j.var_names = j.var_names.str.upper(); j.var_names_make_unique()
oj = j.obs.copy(); oj["state"] = oj.Neftel_Subtype.astype(str).str.replace("_like", "")
oj["unit"] = oj.Patient.astype(str); oj["tp"] = oj.Timepoint.astype(str)
EJ = expr_table(j, REC_B).join(oj[["state", "unit", "tp"]]); del j
EJ = EJ[EJ.tp.isin(["Tumor", "2wk"])]
rowsJ = []
for st in ST + ["All"]:
    sub = EJ if st == "All" else EJ[EJ.state == st]
    n = sub.groupby(["unit", "tp"]).size().unstack()
    keep = n.index[(n.get("Tumor", 0) >= cfg.MIN_CELLS_SUBTYPE) & (n.get("2wk", 0) >= cfg.MIN_CELLS_SUBTYPE)]
    m = sub[sub.unit.isin(keep)].groupby(["unit", "tp"])[REC].mean().unstack("tp")
    for r in REC:
        d = (m[(r, "2wk")] - m[(r, "Tumor")]).dropna()
        rowsJ.append(dict(cohort="Jacob", receptor=r, state=st, n_units=len(d), median_delta=d.median(),
                          n_up=int((d > 0).sum()), wilcoxon_p=np.nan))
        for u in d.index:
            pts.append(dict(cohort="Jacob", receptor=r, state=st, donor=u,
                            Tissue=m.loc[u, (r, "Tumor")], Model=m.loc[u, (r, "2wk")]))
RJ = pd.DataFrame(rowsJ)
P = pd.DataFrame(pts)
# Fig 3B receptors, all malignant cells: discovery per donor (n=10) and validation per unit (Tumor vs 2wk, n=4)
rowsB = []
for coh, df, unit, a0, a1 in [("LeBlanc", E, "donor", "Tissue", "PDE"), ("Jacob", EJ, "unit", "Tumor", "2wk")]:
    col = "arm" if coh == "LeBlanc" else "tp"
    m = df.groupby([unit, col])[REC_B].mean().unstack(col)
    for r in REC_B:
        d = (m[(r, a1)] - m[(r, a0)]).dropna()
        rowsB.append(dict(cohort=coh, receptor=r, n=len(d), median_delta=d.median(), n_up=int((d > 0).sum()),
                          wilcoxon_p=wilcoxon(d).pvalue if len(d) >= 5 else np.nan))
RB = pd.DataFrame(rowsB); RB.to_csv(OUT / "Fig3B_receptor_all_malignant_per_patient.csv", index=False)
print(RB.round(4).to_string(index=False))
pd.concat([R, RJ]).to_csv(OUT / "Fig3C_receptor_per_patient_tests.csv", index=False)
P.to_csv(OUT / "Fig3C_receptor_per_patient_values.csv", index=False)
print(R.round(4).to_string(index=False)); print(RJ.round(3).to_string(index=False))

# ---------------------------------------------------------------- figure (original Fig 3C layout: 2 rows x 3 receptors)
def star(q):
    return "" if q is None or np.isnan(q) else ("***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else "ns")
fig, axs = plt.subplots(2, 3, figsize=(13.5, 8))
for i, (coh, lab) in enumerate([("LeBlanc", "Cancer Cell 2022 (n = 10 patients)"), ("Jacob", "Cell 2020 (Tumor vs 2 wk; 4 samples, 3 patients)")]):
    for k, r in enumerate(REC):
        ax = axs[i, k]
        top = P[(P.cohort == coh) & (P.receptor == r) & P.state.isin(ST)][["Tissue", "Model"]].values.max()
        off_y = 0.04 * top
        for s_i, st in enumerate(ST):
            d = P[(P.cohort == coh) & (P.receptor == r) & (P.state == st)]
            for arm, off, col in [("Tissue", -0.17, BLUE), ("Model", 0.17, ORANGE)]:
                if len(d) == 0: continue
                bp = ax.boxplot(d[arm], positions=[s_i + off], widths=0.3, patch_artist=True, showfliers=False,
                                medianprops=dict(color="k", lw=1), whiskerprops=dict(lw=1), capprops=dict(lw=1))
                bp["boxes"][0].set(facecolor=col, edgecolor="k", lw=1)
            for _, rr in d.iterrows():
                ax.plot([s_i - 0.17, s_i + 0.17], [rr.Tissue, rr.Model], color="0.45", lw=0.6, zorder=3)
                ax.scatter([s_i - 0.17, s_i + 0.17], [rr.Tissue, rr.Model], s=9, color="k", zorder=4)
            if coh == "LeBlanc":
                q = R[(R.receptor == r) & (R.state == st)].BH_q
                if len(q) and len(d):
                    ax.text(s_i, d[["Tissue", "Model"]].values.max() + off_y, star(q.iloc[0]), ha="center", fontsize=9)
            else:
                rj = RJ[(RJ.receptor == r) & (RJ.state == st)]
                if len(rj) and rj.n_units.iloc[0] > 0:
                    ax.text(s_i, d[["Tissue", "Model"]].values.max() + off_y,
                            f"{int(rj.n_up.iloc[0])}/{int(rj.n_units.iloc[0])}↑", ha="center", fontsize=8)
        ax.set_ylim(top=top * 1.15)
        ax.set_xticks(range(6)); ax.set_xticklabels(ST, rotation=30)
        ax.set_title(r if i == 0 else "", fontsize=13)
        if k == 0: ax.set_ylabel(f"{lab.split(' (')[0]}\nPatient-mean log-norm. expression")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
from matplotlib.patches import Patch
axs[0, 1].legend(handles=[Patch(facecolor=BLUE, edgecolor="k", label="Primary Tissue"),
                          Patch(facecolor=ORANGE, edgecolor="k", label="Derived Model")],
                 frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.28), ncol=2)
fig.text(0.01, 0.01, "Top: paired Wilcoxon across patients, BH within receptor. Bottom: patients/samples with increase (descriptive).",
         fontsize=8)
fig.tight_layout(rect=(0, 0.02, 1, 1))
for ext in ["svg", "png", "pdf"]:
    fig.savefig(FIG / f"Fig3C_revised_receptor_per_patient.{ext}", dpi=300)
print("saved")
