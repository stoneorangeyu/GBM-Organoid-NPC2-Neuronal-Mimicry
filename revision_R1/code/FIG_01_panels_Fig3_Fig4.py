"""
Revised panels for Fig 3B-C and Fig 4E-H (patient-level statistics), drawn at their final size (pt)
so they drop into the original Illustrator layout.
  Fig 3B: receptor dot plots on malignant cells (DDR1, LRP1, PTPRF, EGFR, CD44); offline gene mapping;
          Cell 2020 = Tumor vs 2-week GBO (paired timepoint).
  Fig 3C: CD44 / EGFR / PTPRF per patient within each Neftel state (from R2-2_02 outputs).
  Fig 4E-H: GEP1/2/6/9 usage per patient (left; violin = all cells, dots/lines = patient means) and within
          each Neftel state per patient (right); paired Wilcoxon, BH.
Outputs: figures/panels/*.svg
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, scanpy as sc, anndata as ad
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyBboxPatch
import config as cfg, figtools as ft

warnings.filterwarnings("ignore"); ft.style(6)
PAN = cfg.FIGURES / "panels"; PAN.mkdir(parents=True, exist_ok=True)
IN = 1 / 72
ST = cfg.SUBTYPES6

# ============================================================ Fig 3B
REC = ["DDR1", "LRP1", "PTPRF", "EGFR", "CD44"]
a = cfg.add_symbols(sc.read_h5ad(cfg.LEBLANC_H5AD))
a.obs["grp"] = a.obs["sample"].str.extract(r"_(tis|org|cell)_")[0].map({"tis": "Primary\nTissue", "org": "Derived\nOrganoid"})
a = a[a.obs.grp.notna(), REC].copy()
j = sc.read_h5ad(cfg.JACOB_H5AD); j.var_names = j.var_names.str.upper(); j.var_names_make_unique()
j.obs["grp"] = j.obs.Timepoint.astype(str).map({"Tumor": "Primary\nTissue", "2wk": "Derived\nOrganoid\n(2 wk)"})
j = j[j.obs.grp.notna(), REC].copy()

def dot_stats(x, genes):
    X = x.X.toarray() if hasattr(x.X, "toarray") else x.X
    df = pd.DataFrame(X, columns=genes); g = x.obs.grp.values
    mean = df.groupby(g).mean(); frac = (df > 0).groupby(g).mean()
    mean = (mean - mean.min()) / (mean.max() - mean.min() + 1e-9)      # standard_scale='var' as original
    return mean, frac

fig = plt.figure(figsize=(205 * IN, 200 * IN))
for k, (obj, lab, rows) in enumerate([(a, "Cancer Cell 2022", ["Primary\nTissue", "Derived\nOrganoid"]),
                                      (j, "Cell 2020", ["Primary\nTissue", "Derived\nOrganoid\n(2 wk)"])]):
    mean, frac = dot_stats(obj, REC)
    ax = fig.add_axes([0.30, 0.60 - k * 0.47, 0.44, 0.25])
    for r_i, r in enumerate(rows):
        ax.scatter(range(len(REC)), [r_i] * len(REC), s=frac.loc[r].values * 90 + 1, c=mean.loc[r].values,
                   cmap="Reds", vmin=0, vmax=1, edgecolors="k", linewidths=0.3)
    ax.set_xlim(-0.6, len(REC) - 0.4); ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xticks(range(len(REC))); ax.set_xticklabels(REC, rotation=45, ha="right")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(True)
    fig.text(0.04, 0.725 - k * 0.47, lab, rotation=90, va="center", fontsize=6.5)
    if k == 0: fig.text(0.42, 0.93, "Targeted Receptors on Malignant Cells", ha="center", fontsize=7)
    lx = fig.add_axes([0.78, 0.70 - k * 0.47, 0.2, 0.15]); lx.axis("off")
    for i_, f in enumerate([0.1, 0.3, 0.5, 0.7]):
        lx.scatter(i_, 0.6, s=f * 90 + 1, color="0.5", edgecolors="k", linewidths=0.3); lx.text(i_, 0.05, f"{int(f*100)}", ha="center", fontsize=5)
    lx.text(1.5, 1.25, "Fraction of cells\nin group (%)", ha="center", fontsize=5); lx.set_xlim(-0.5, 3.5); lx.set_ylim(-0.2, 1.6)
    cx = fig.add_axes([0.80, 0.62 - k * 0.47, 0.16, 0.025])
    cb = plt.colorbar(plt.cm.ScalarMappable(cmap="Reds", norm=plt.Normalize(0, 1)), cax=cx, orientation="horizontal")
    cb.set_ticks([0, 0.5, 1]); cb.ax.tick_params(labelsize=5); cx.set_title("Mean expression\nin group", fontsize=5)
fig.savefig(PAN / "Fig3B.svg"); plt.close(fig)
del a, j

# ============================================================ Fig 3C
P = pd.read_csv(cfg.RESULTS / "R2-2" / "Fig3C_receptor_per_patient_values.csv")
T = pd.read_csv(cfg.RESULTS / "R2-2" / "Fig3C_receptor_per_patient_tests.csv")
fig, axs = plt.subplots(2, 3, figsize=(310 * IN, 200 * IN))
for i, coh in enumerate(["LeBlanc", "Jacob"]):
    for k, r in enumerate(["CD44", "EGFR", "PTPRF"]):
        ax = axs[i, k]
        d0 = P[(P.cohort == coh) & (P.receptor == r) & P.state.isin(ST)]
        top = d0[["Tissue", "Model"]].values.max(); off = 0.05 * top
        for s_i, st in enumerate(ST):
            d = d0[d0.state == st]
            for arm, dx, col in [("Tissue", -0.18, ft.BLUE), ("Model", 0.18, ft.ORANGE)]:
                if len(d):
                    bp = ax.boxplot(d[arm], positions=[s_i + dx], widths=0.3, patch_artist=True, showfliers=False,
                                    medianprops=dict(color="k", lw=0.6), whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5),
                                    boxprops=dict(lw=0.5))
                    bp["boxes"][0].set_facecolor(col)
            for _, rr in d.iterrows():
                ax.plot([s_i - 0.18, s_i + 0.18], [rr.Tissue, rr.Model], color="0.4", lw=0.35, zorder=3)
            ax.scatter(np.r_[np.full(len(d), s_i - 0.18), np.full(len(d), s_i + 0.18)], np.r_[d.Tissue, d.Model], s=2, color="k", zorder=4)
            t = T[(T.cohort == coh) & (T.receptor == r) & (T.state == st)]
            if len(d) and len(t):
                lab = ft.stars(t.BH_q.iloc[0]) if coh == "LeBlanc" and t.n_patients.iloc[0] >= 5 else (
                      f"{int(t.n_up.iloc[0])}/{int(t.n_patients.iloc[0] if coh == 'LeBlanc' else t.n_units.iloc[0])}↑")
                ax.text(s_i, d[["Tissue", "Model"]].values.max() + off, lab, ha="center", fontsize=4.5)
        ax.set_ylim(top=top * 1.18); ax.set_xticks(range(6)); ax.set_xticklabels(ST, rotation=45, ha="right", fontsize=5)
        if i == 0: ax.set_title(r, fontsize=6.5)
        if k == 0: ax.set_ylabel(("Cancer Cell 2022" if i == 0 else "Cell 2020") + "\npatient-mean log-norm. expr.", fontsize=5.5)
axs[0, 1].legend(handles=[Patch(facecolor=ft.BLUE, edgecolor="k", lw=0.5, label="Primary Tissue"),
                          Patch(facecolor=ft.ORANGE, edgecolor="k", lw=0.5, label="Derived Organoid")],
                 frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.12), ncol=2, fontsize=5.5, handlelength=1)
fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.4)
fig.savefig(PAN / "Fig3C.svg"); plt.close(fig)

# ============================================================ Fig 4E-H
obs = ad.read_h5ad(cfg.LEBLANC_H5AD, backed="r").obs.copy()
U = pd.read_csv(cfg.USAGE_K16, sep="\t", index_col=0); U = U.div(U.sum(1), axis=0); U.columns = [f"GEP{c}" for c in U.columns]
obs["arm"] = obs["sample"].str.extract(r"_(tis|org|cell)_")[0].map({"tis": "Tissue", "org": "PDE"})
obs["state"] = obs.Neftel_Subtype.astype(str).str.replace("_like", ""); obs["donor"] = obs.patient.astype(str)
df = pd.concat([obs[["sample", "arm", "state", "donor"]], U], axis=1); df = df[df.arm.notna()]
ns = df.groupby("sample").size(); df = df[df["sample"].map(ns) >= cfg.MIN_CELLS_SAMPLE]
G = ["GEP1", "GEP2", "GEP6", "GEP9"]
pb = df.groupby(["donor", "arm", "sample"])[G].mean().groupby(["donor", "arm"]).mean().unstack("arm")
glob = {}
for g in G:
    d = pb[(g, "PDE")] - pb[(g, "Tissue")]; glob[g] = (wilcoxon(d).pvalue, int((d > 0).sum()), len(d))
qglob = dict(zip(G, multipletests([glob[g][0] for g in G], method="fdr_bh")[1]))
within = []
for st in ST:
    sub = df[df.state == st]; n = sub.groupby(["donor", "arm"]).size().unstack()
    keep = n.index[(n.get("Tissue", 0) >= cfg.MIN_CELLS_SUBTYPE) & (n.get("PDE", 0) >= cfg.MIN_CELLS_SUBTYPE)]
    m = sub[sub.donor.isin(keep)].groupby(["donor", "arm"])[G].mean().unstack("arm")
    for g in G:
        for dn in m.index:
            within.append(dict(state=st, GEP=g, donor=dn, Tissue=m.loc[dn, (g, "Tissue")], PDE=m.loc[dn, (g, "PDE")]))
W = pd.DataFrame(within)
wt = []
for (st, g), d in W.groupby(["state", "GEP"]):
    dd = d.PDE - d.Tissue
    wt.append(dict(state=st, GEP=g, n=len(dd), n_up=int((dd > 0).sum()), p=wilcoxon(dd).pvalue if len(dd) >= 5 else np.nan))
WT = pd.DataFrame(wt)
WT["q_within_GEP"] = WT.groupby("GEP").p.transform(lambda p: pd.Series(multipletests(p.fillna(1), method="fdr_bh")[1], index=p.index).where(p.notna()))
WT.to_csv(cfg.RESULTS / "R2-2" / "Fig4_right_within_state_tests.csv", index=False)
pd.DataFrame({g: dict(p=glob[g][0], q=qglob[g], n_up=glob[g][1], n=glob[g][2]) for g in G}).T.to_csv(cfg.RESULTS / "R2-2" / "Fig4_left_global_tests.csv")
print(WT.round(4).to_string(index=False)); print({g: (round(glob[g][0], 4), round(qglob[g], 4), glob[g][1]) for g in G})

fig = plt.figure(figsize=(270 * IN, 452 * IN))
rows = len(G); rh = 1 / rows
for r_i, g in enumerate(G):
    y0 = 1 - (r_i + 1) * rh
    fig.patches.append(FancyBboxPatch((0.005, y0 + 0.006), 0.99, rh - 0.012, boxstyle="round,pad=0,rounding_size=0.01",
                                      transform=fig.transFigure, fill=False, ls=(0, (4, 3)), lw=0.6, ec=ft.GEP_COL[g], alpha=0.8))
    axL = fig.add_axes([0.14, y0 + 0.055, 0.23, rh - 0.13])
    for arm, x, col in [("Tissue", 0, ft.BLUE), ("PDE", 1, ft.ORANGE)]:
        v = df[df.arm == arm][g].values
        vp = axL.violinplot(v, positions=[x], widths=0.8, showextrema=False)
        for b in vp["bodies"]: b.set_facecolor(col); b.set_alpha(0.18); b.set_edgecolor("none")
    for dn in pb.index:
        axL.plot([0, 1], [pb.loc[dn, (g, "Tissue")], pb.loc[dn, (g, "PDE")]], color="0.55", lw=0.4)
    axL.scatter(np.zeros(len(pb)), pb[(g, "Tissue")], s=5, color=ft.BLUE, zorder=3)
    axL.scatter(np.ones(len(pb)), pb[(g, "PDE")], s=5, color=ft.ORANGE, zorder=3)
    ymax = max(pb[(g, "Tissue")].max(), pb[(g, "PDE")].max())
    axL.set_ylim(-0.02, ymax * 1.35 + 0.02)
    p, nu, n = glob[g]
    axL.plot([0, 1], [ymax * 1.18 + 0.01] * 2, color="k", lw=0.5)
    axL.text(0.5, ymax * 1.21 + 0.012, f"P = {p:.2g}, q = {qglob[g]:.2g} {ft.stars(qglob[g])}\n{nu}/{n} patients ↑", ha="center", fontsize=4.8)
    axL.set_xticks([0, 1]); axL.set_xticklabels(["Primary\nTissue", "Derived\nOrganoid"]); axL.set_xlim(-0.6, 1.6)
    axL.set_ylabel("Usage fraction\n(patient mean)", fontsize=5.5)
    fig.text(0.235, y0 + rh - 0.028, ft.GEP_TITLE[g].split(":")[0], color=ft.GEP_COL[g], ha="center", fontsize=6.5)
    axR = fig.add_axes([0.52, y0 + 0.06, 0.45, rh - 0.12])
    w0 = W[W.GEP == g]; top = w0[["Tissue", "PDE"]].values.max()
    for s_i, st in enumerate(ST):
        d = w0[w0.state == st]
        for arm, dx, col in [("Tissue", -0.18, ft.BLUE), ("PDE", 0.18, ft.ORANGE)]:
            if len(d):
                bp = axR.boxplot(d[arm], positions=[s_i + dx], widths=0.3, patch_artist=True, showfliers=False,
                                 medianprops=dict(color="k", lw=0.6), whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5), boxprops=dict(lw=0.5))
                bp["boxes"][0].set_facecolor(col)
        for _, rr in d.iterrows():
            axR.plot([s_i - 0.18, s_i + 0.18], [rr.Tissue, rr.PDE], color="0.45", lw=0.3, zorder=3)
        axR.scatter(np.r_[np.full(len(d), s_i - 0.18), np.full(len(d), s_i + 0.18)], np.r_[d.Tissue, d.PDE], s=1.5, color="k", zorder=4)
        t = WT[(WT.state == st) & (WT.GEP == g)]
        if len(t):
            lab = ft.stars(t.q_within_GEP.iloc[0]) if t.n.iloc[0] >= 5 else f"n={int(t.n.iloc[0])}"
            axR.text(s_i, d[["Tissue", "PDE"]].values.max() + 0.05 * top, f"{lab}\n{int(t.n_up.iloc[0])}/{int(t.n.iloc[0])}↑", ha="center", fontsize=4.3)
    axR.set_ylim(-0.02, top * 1.3); axR.set_xticks(range(6)); axR.set_xticklabels(ST, rotation=45, ha="right")
    axR.set_ylabel("Usage fraction\n(patient mean, within state)", fontsize=5.5)
    if r_i == 0:
        axR.legend(handles=[Patch(facecolor=ft.BLUE, edgecolor="k", lw=0.5, label="Primary Tissue"),
                            Patch(facecolor=ft.ORANGE, edgecolor="k", lw=0.5, label="Derived Organoid")],
                   frameon=False, fontsize=5, loc="upper right", bbox_to_anchor=(1.02, 1.18), handlelength=1)
fig.savefig(PAN / "Fig4EH.svg"); plt.close(fig)
print("panels saved")
