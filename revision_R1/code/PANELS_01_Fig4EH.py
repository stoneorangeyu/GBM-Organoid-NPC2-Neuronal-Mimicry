"""
Revised Fig 4E-H panels in the ORIGINAL layout/style (Fig4D_All_GEPs_Usage_Violin.py, Fig4E_All_GEPs_Subtype_Boxplot.py),
for assembly in Adobe Illustrator. Metric unchanged: absolute (raw) cNMF usage.
Changes vs original:
  - left : patient = unit (sample means averaged per patient); paired Wilcoxon instead of paired t;
           BH across the 16 GEPs; number of patients with an increase is shown.
  - right: cell-level boxes kept (distribution); patient means overlaid as dots; within-state paired Wilcoxon
           (patients with >=10 cells of the state in both arms), BH across states within each GEP.
Outputs (figures/panels_AI/Fig4/): Fig4E-H_left_<GEP>.svg/pdf, Fig4E-H_right_<GEP>.svg/pdf,
         SuppFig_All16_left_violin.svg/pdf (all 16 GEPs, for the supplement),
         results/R2-2/Fig4_raw_usage_global_tests.csv, Fig4_raw_usage_within_state_tests.csv
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, anndata as ad, seaborn as sns
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
import config as cfg

warnings.filterwarnings("ignore")
plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "font.size": 11})
OUT = cfg.FIGURES / "panels_AI" / "Fig4"; OUT.mkdir(parents=True, exist_ok=True)
RES = cfg.RESULTS / "R2-2"
COL = {"Primary": "#365ba4", "Organoid": "#f28a30"}
ST = cfg.SUBTYPES6
GTITLE = {1: "GEP 1", 2: "GEP 2", 6: "GEP 6", 9: "GEP 9"}
GCOL = {1: "#1f77b4", 2: "#8c564b", 6: "#bcbd22", 9: "#7fc8d9"}

def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", transparent=True, dpi=300)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", transparent=True, dpi=300); plt.close(fig)

obs = ad.read_h5ad(cfg.LEBLANC_H5AD, backed="r").obs.copy()
U = pd.read_csv(cfg.USAGE_K16, sep="\t", index_col=0); U.columns = [int(c) for c in U.columns]
U = U.loc[U.index.intersection(obs.index)]
o = obs.loc[U.index]
df = U.copy()
df["sample"] = o["sample"].astype(str).values; df["patient"] = o["patient"].astype(str).values
df["Type"] = df["sample"].str.split("_").str[2].map({"tis": "Primary", "org": "Organoid"})
df["state"] = o["Neftel_Subtype"].astype(str).str.replace("_like", "").values
df = df[df.Type.notna()]
ns = df.groupby("sample").size(); df = df[df["sample"].map(ns) >= cfg.MIN_CELLS_SAMPLE]
G16 = list(range(1, 17))

# ---- patient pseudobulk (sample means -> patient mean)
pb = df.groupby(["patient", "Type", "sample"])[G16].mean().groupby(["patient", "Type"]).mean()
pri, org = pb.xs("Primary", level="Type"), pb.xs("Organoid", level="Type")
pts = sorted(set(pri.index) & set(org.index)); pri, org = pri.loc[pts], org.loc[pts]
glob = pd.DataFrame({g: dict(p=wilcoxon(org[g] - pri[g]).pvalue, n_up=int((org[g] > pri[g]).sum()), n=len(pts),
                             median_delta=float((org[g] - pri[g]).median())) for g in G16}).T
glob["q_BH16"] = multipletests(glob.p, method="fdr_bh")[1]
glob.index.name = "GEP"; glob.to_csv(RES / "Fig4_raw_usage_global_tests.csv")
print(glob.loc[[1, 2, 6, 9]].round(4))

# ---- within-state, patient level
rows, vals = [], []
for st in ST:
    sub = df[df.state == st]; n = sub.groupby(["patient", "Type"]).size().unstack(fill_value=0)
    keep = n.index[(n.get("Primary", 0) >= cfg.MIN_CELLS_SUBTYPE) & (n.get("Organoid", 0) >= cfg.MIN_CELLS_SUBTYPE)]
    m = sub[sub.patient.isin(keep)].groupby(["patient", "Type"])[G16].mean()
    for g in G16:
        if len(keep) == 0: continue
        a = m.xs("Primary", level="Type")[g]; b = m.xs("Organoid", level="Type")[g].loc[a.index]
        for p_ in a.index: vals.append(dict(state=st, GEP=g, patient=p_, Primary=a[p_], Organoid=b[p_]))
        rows.append(dict(state=st, GEP=g, n=len(a), n_up=int((b > a).sum()), median_delta=float((b - a).median()),
                         p=wilcoxon(b - a).pvalue if len(a) >= 5 else np.nan))
WT = pd.DataFrame(rows); WV = pd.DataFrame(vals)
WT["q_within_GEP"] = np.nan
for g, d in WT.groupby("GEP"):
    ok = d.p.notna()
    if ok.any(): WT.loc[d.index[ok], "q_within_GEP"] = multipletests(d.p[ok], method="fdr_bh")[1]
WT.to_csv(RES / "Fig4_raw_usage_within_state_tests.csv", index=False)
WV.to_csv(RES / "Fig4_raw_usage_within_state_values.csv", index=False)
print(WT[WT.GEP.isin([1, 2, 6, 9])].round(4).to_string(index=False))

def stars(p):
    return "ns" if (p != p or p >= 0.05) else ("***" if p < 0.001 else "**" if p < 0.01 else "*")

def left_panel(ax, g, title_color="black"):
    sub = df[df.patient.isin(pts)]
    sns.violinplot(data=sub, x="Type", y=g, order=["Primary", "Organoid"], palette=COL, ax=ax, inner=None, linewidth=0, alpha=0.25, cut=0)
    ax.scatter(np.zeros(len(pts)), pri[g], color=COL["Primary"], s=60, edgecolors="white", zorder=5)
    ax.scatter(np.ones(len(pts)), org[g], color=COL["Organoid"], s=60, edgecolors="white", zorder=5)
    for p_ in pts:
        yp, yo = pri.loc[p_, g], org.loc[p_, g]
        ax.plot([0, 1], [yp, yo], color="#d7191c" if yo > yp else "#2b83ba", alpha=0.4, lw=1.5, zorder=4)
    r = glob.loc[g]; ymax = max(sub[g].max(), pri[g].max(), org[g].max()); ann = ymax * 1.05
    ax.set_ylim(-ymax * 0.05, ann + ymax * 0.22); ax.plot([0, 1], [ann, ann], color="black", lw=1.2)
    bold = "bold" if r.q_BH16 < 0.05 else "normal"
    ax.text(0.5, ann + ymax * 0.02, f"P = {r.p:.2e}, q = {r.q_BH16:.2g} {stars(r.q_BH16)}\n{int(r.n_up)}/{int(r.n)} patients ↑",
            ha="center", va="bottom", fontweight=bold, fontsize=10)
    ax.set_xlabel(""); ax.set_xticks([0, 1]); ax.set_xticklabels(["Primary\nTissue", "Derived\nOrganoid"], fontsize=11)
    for c in ax.collections: c.set_rasterized(True)
    sns.despine(ax=ax)

# ---- main-figure panels, one file per GEP
for g in [1, 2, 6, 9]:
    fig, ax = plt.subplots(figsize=(3.6, 4.2)); left_panel(ax, g)
    ax.set_title(GTITLE[g], color=GCOL[g], fontsize=14, pad=12); ax.set_ylabel("Absolute Usage Score")
    save(fig, f"Fig4E-H_left_GEP{g}")

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    cells = df[df.patient.isin(pts)].rename(columns={"Type": "Model"})
    cells["Model"] = cells.Model.map({"Primary": "Primary Tissue", "Organoid": "Derived Organoid"})
    sns.boxplot(data=cells, x="state", y=g, hue="Model", order=ST, hue_order=["Primary Tissue", "Derived Organoid"],
                palette={"Primary Tissue": COL["Primary"], "Derived Organoid": COL["Organoid"]}, showfliers=False,
                linewidth=1.2, width=0.6, ax=ax)
    wv = WV[WV.GEP == g]; top = ax.get_ylim()[1]
    for s_i, st in enumerate(ST):
        d = wv[wv.state == st]
        for _, rr in d.iterrows():
            ax.plot([s_i - 0.15, s_i + 0.15], [rr.Primary, rr.Organoid], color="0.25", lw=0.6, alpha=0.7, zorder=5)
        ax.scatter(np.r_[np.full(len(d), s_i - 0.15), np.full(len(d), s_i + 0.15)], np.r_[d.Primary, d.Organoid],
                   s=9, color="black", zorder=6, linewidths=0)
        t = WT[(WT.GEP == g) & (WT.state == st)]
        if len(t):
            t = t.iloc[0]; lab = (stars(t.q_within_GEP) if t.n >= 5 else f"n={int(t.n)}") + f"\n{int(t.n_up)}/{int(t.n)}↑"
            ax.text(s_i, top * 1.02, lab, ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(top=top * 1.22); ax.set_xlabel(""); ax.set_ylabel("Absolute Usage Score")
    ax.set_xticklabels(ST, fontsize=10, rotation=45)
    ax.legend(loc="upper right", frameon=False, fontsize=9, bbox_to_anchor=(1.0, 1.25), ncol=2)
    sns.despine(ax=ax); save(fig, f"Fig4E-H_right_GEP{g}")

# ---- supplement: all 16 GEPs (original Supp Fig S2A layout)
fig, axes = plt.subplots(4, 4, figsize=(18, 18)); axes = axes.flatten()
for i, g in enumerate(G16):
    left_panel(axes[i], g); axes[i].set_title(f"GEP {g}", fontsize=14, pad=12,
                                              fontweight="bold" if glob.loc[g, "q_BH16"] < 0.05 else "normal")
    axes[i].set_ylabel("Absolute Usage Score" if i % 4 == 0 else "")
plt.subplots_adjust(wspace=0.35, hspace=0.55)
save(fig, "SuppFig_All16_left_violin")

# ---- supplement: all 16 GEPs within-state (original Supp Fig S2B layout), patient means
fig, axes = plt.subplots(4, 4, figsize=(20, 16)); axes = axes.flatten()
for i, g in enumerate(G16):
    ax = axes[i]; wv = WV[WV.GEP == g]
    for s_i, st in enumerate(ST):
        d = wv[wv.state == st]
        for arm, dx, c in [("Primary", -0.17, COL["Primary"]), ("Organoid", 0.17, COL["Organoid"])]:
            if len(d):
                bp = ax.boxplot(d[arm], positions=[s_i + dx], widths=0.3, patch_artist=True, showfliers=False,
                                medianprops=dict(color="k"), boxprops=dict(lw=1)); bp["boxes"][0].set_facecolor(c)
        for _, rr in d.iterrows(): ax.plot([s_i - 0.17, s_i + 0.17], [rr.Primary, rr.Organoid], color="0.4", lw=0.5)
        t = WT[(WT.GEP == g) & (WT.state == st)]
        if len(t) and len(d):
            t = t.iloc[0]; ax.text(s_i, d[["Primary", "Organoid"]].values.max() * 1.04,
                                   (stars(t.q_within_GEP) if t.n >= 5 else f"n={int(t.n)}") + f"\n{int(t.n_up)}/{int(t.n)}↑",
                                   ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(range(6)); ax.set_xticklabels(ST, rotation=45, fontsize=10); ax.set_title(f"GEP {g}", fontsize=13)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.2); ax.set_ylabel("Usage (patient mean)" if i % 4 == 0 else ""); sns.despine(ax=ax)
plt.tight_layout(); save(fig, "SuppFig_All16_within_state_patient")
print("Fig4 panels saved to", OUT)
