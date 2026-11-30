"""
Revised Fig 5A-D panels in the ORIGINAL style (Fig5A_3Way_Gradient.py, Fig5DE_Cell2020_Timecourse.py) for Illustrator.
  5A  alluvial gradient Primary Tissue -> Derived Organoid -> GS line (LeBlanc), restricted to the 5 patients with all
      three models; patient-weighted state proportions and mean usage.
  5B  paired dot-and-line plot per patient and Neftel state (unit = patient, regions merged; >=10 cells per state);
      numbers = patients with an increase (all malignant cells); stars removed (n = 5, minimum Wilcoxon P = 0.0625).
  5C  alluvial gradient Tumor -> 2-week organoid only (Jacob; matched in all 4 sample units; unit-weighted).
      8- and 24-week samples come from different donors and are shown per donor in the supplement.
  5D  grouped boxplots Tumor vs 2 wk per Neftel state (cells), with sample-unit means overlaid and n units increased.
Usage metric as in the original Fig 5: L1-normalised cNMF usage (LeBlanc) and score_genes module scores (Jacob).
Outputs: figures/panels_AI/Fig5/*.svg/pdf ; results/R1-2/Fig5AB_*.csv ; results/R1-1/Fig5CD_*.csv
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, anndata as ad, scanpy as sc, seaborn as sns
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.colors as mcolors, matplotlib.lines as mlines
import config as cfg

warnings.filterwarnings("ignore")
plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "font.size": 13})
OUT = cfg.FIGURES / "panels_AI" / "Fig5"; OUT.mkdir(parents=True, exist_ok=True)
ST = cfg.SUBTYPES6
SCOL = {"MES1": "#E31A1C", "MES2": "#FB9A99", "AC": "#FF7F00", "OPC": "#6A3D9A", "NPC1": "#1F78B4", "NPC2": "#33A02C"}
CMAP = {1: "Reds", 2: "Greens", 6: "Blues", 9: "Purples"}
TTL = {1: "GEP 1: Hypoxia", 2: "GEP 2: Dev. Signaling", 6: "GEP 6: Neurogenesis", 9: "GEP 9: Synaptic Trans."}

def save(fig, name):
    for ext in ["svg", "pdf"]:
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", transparent=True, dpi=300)
    plt.close(fig)

def flow(ax, x0, x1, yb0, yt0, yb1, yt1, v0, v1, cmap, norm, steps=100):
    x = np.linspace(x0, x1, steps); s = 1 / (1 + np.exp(-10 * ((x - x0) / (x1 - x0) - 0.5)))
    yb = yb0 + (yb1 - yb0) * s; yt = yt0 + (yt1 - yt0) * s; v = v0 + (v1 - v0) * s
    for i in range(steps - 1):
        ax.fill_between([x[i], x[i + 1] + 0.01], [yb[i], yb[i + 1]], [yt[i], yt[i + 1]], color=cmap(norm(v[i])), alpha=0.85, lw=0, rasterized=True)

def alluvial(props, means, order, labels, fname, cbar_label):
    """props: DataFrame (order x ST, %), means: dict gep -> DataFrame (order x ST)"""
    fig, axes = plt.subplots(1, 4, figsize=(7 * 4, 7) if len(order) > 2 else (5.2 * 4, 7))
    for k, g in enumerate([1, 2, 6, 9]):
        ax = axes[k]; cmap = plt.get_cmap(CMAP[g]); mg = means[g]
        norm = mcolors.Normalize(vmin=0, vmax=np.nanmax(mg.values) * 1.1)
        ycur = {j: 0 for j in range(len(order))}
        for st in ST:
            ynext = {}
            for j, tp in enumerate(order):
                p = props.loc[tp, st]; ynext[j] = ycur[j] + p
                if p > 3:
                    if j == 0: ax.text(-0.05, ycur[j] + p / 2, st, ha="right", va="center", fontsize=10)
                    elif j == len(order) - 1: ax.text(j + 0.05, ycur[j] + p / 2, st, ha="left", va="center", fontsize=10)
            for j in range(len(order) - 1):
                v0 = mg.loc[order[j], st]; v1 = mg.loc[order[j + 1], st]
                flow(ax, j, j + 1, ycur[j], ynext[j], ycur[j + 1], ynext[j + 1], 0 if v0 != v0 else v0, 0 if v1 != v1 else v1, cmap, norm)
            ycur = ynext
        ax.set_xlim(-0.3, len(order) - 0.7); ax.set_ylim(0, 100); ax.set_xticks(range(len(order))); ax.set_xticklabels(labels, fontsize=12)
        ax.set_title(TTL[g], fontsize=16, pad=15); ax.set_yticks([])
        for sp in ["top", "right", "left"]: ax.spines[sp].set_visible(False)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.12, orientation="horizontal").set_label(cbar_label, fontsize=11)
    plt.tight_layout(); save(fig, fname)

# ==================================================================== LeBlanc (5A, 5B)
obs = ad.read_h5ad(cfg.LEBLANC_H5AD, backed="r").obs.copy()
U = pd.read_csv(cfg.USAGE_K16, sep="\t", index_col=0); U.columns = [int(c) for c in U.columns]
U = U.loc[U.sum(1) > 0]; U = U.div(U.sum(1), axis=0); U = U.loc[U.index.intersection(obs.index)]
o = obs.loc[U.index]
df = U[[1, 2, 6, 9]].copy()
df["sample"] = o["sample"].astype(str).values; df["patient"] = o["patient"].astype(str).values
df["model"] = df["sample"].str.extract(r"_(tis|org|cell)_")[0].map({"tis": "Primary Tissue", "org": "Derived Organoid", "cell": "GS Line"}).values
df["state"] = o["Neftel_Subtype"].astype(str).str.replace("_like", "").values
df = df[df.model.notna()]
ns = df.groupby("sample").size(); df = df[df["sample"].map(ns) >= cfg.MIN_CELLS_SAMPLE]
MOD = ["Primary Tissue", "Derived Organoid", "GS Line"]
have = df.groupby("patient").model.nunique(); P5 = sorted(have.index[have == 3]); d5 = df[df.patient.isin(P5)]
print("patients with all three models:", P5)

# patient-weighted proportions and per-state means
pp = d5.groupby(["patient", "model"]).state.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=ST, fill_value=0)
props = pp.groupby("model").mean().reindex(MOD) * 100
cnt = d5.groupby(["patient", "model", "state"]).size()
pm = d5.groupby(["patient", "model", "state"])[[1, 2, 6, 9]].mean()[cnt >= cfg.MIN_CELLS_SUBTYPE]
means = {g: pm[g].groupby(["model", "state"]).mean().unstack().reindex(index=MOD, columns=ST) for g in [1, 2, 6, 9]}
props.to_csv(cfg.RESULTS / "R1-2" / "Fig5A_patient_weighted_state_proportions.csv")
pm.to_csv(cfg.RESULTS / "R1-2" / "Fig5B_patient_state_mean_usage.csv")
alluvial(props, means, MOD, ["Primary\nTissue", "Derived\nOrganoid", "GS\nLine"], "Fig5A_alluvial_Tissue_Organoid_GSline", "Mean Usage Score")

# 5B paired lines per patient and state
allm = d5.groupby(["patient", "model", "sample"])[[1, 2, 6, 9]].mean().groupby(["patient", "model"]).mean()
off = {"MES1": -0.25, "MES2": -0.15, "AC": -0.05, "OPC": 0.05, "NPC1": 0.15, "NPC2": 0.25}
fig, axes = plt.subplots(1, 4, figsize=(26, 7))
cnt_rows = []
for k, g in enumerate([1, 2, 6, 9]):
    ax = axes[k]; pmg = pm[g].reset_index()
    for st in ST:
        s = pmg[pmg.state == st]
        for p_ in P5:
            v = s[s.patient == p_].set_index("model")[g]
            for i in range(2):
                m1, m2 = MOD[i], MOD[i + 1]
                if m1 in v.index and m2 in v.index:
                    ax.plot([i + off[st], i + 1 + off[st]], [v[m1], v[m2]], color=SCOL[st], alpha=0.35, lw=1.5)
                    ax.scatter([i + off[st], i + 1 + off[st]], [v[m1], v[m2]], color=SCOL[st], s=35, alpha=0.8, edgecolors="white", linewidth=0.5)
    a = allm[g].unstack("model")[MOD]
    ymax = max(pmg[g].max(), a.values.max()); ax.set_ylim(-0.05 * ymax, ymax * 1.3)
    for i in range(2):
        nu = int((a[MOD[i + 1]] > a[MOD[i]]).sum())
        cnt_rows.append(dict(GEP=g, transition=f"{MOD[i]} -> {MOD[i+1]}", n_up=nu, n=len(a)))
        ax.text(i + 0.5, ymax * 1.15, f"{nu}/{len(a)} patients ↑", ha="center", fontsize=12)
    for i in range(3): ax.axvline(i, color="gray", ls="--", alpha=0.2, zorder=0)
    ax.set_xticks(range(3)); ax.set_xticklabels(["Primary\nTissue", "Derived\nOrganoid", "GS\nLine"], fontsize=12)
    ax.set_title(TTL[g], fontsize=16, pad=15); ax.set_ylabel("Mean Usage Score (by Subtype)" if k == 0 else "")
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
leg = [mlines.Line2D([], [], color="none", label=f"Patient-level means (n = {len(P5)})")] + \
      [mlines.Line2D([0], [0], marker="o", color="w", markerfacecolor=SCOL[s], markersize=10, label=s) for s in ST]
axes[3].legend(handles=leg, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=11)
plt.tight_layout(); save(fig, "Fig5B_paired_lines_per_patient")
pd.DataFrame(cnt_rows).to_csv(cfg.RESULTS / "R1-2" / "Fig5B_patients_increased_all_malignant.csv", index=False)
print(pd.DataFrame(cnt_rows).to_string(index=False))

# ==================================================================== Jacob (5C, 5D)
j = sc.read_h5ad(cfg.JACOB_H5AD); j.var_names_make_unique()
top = pd.read_csv(cfg.GEP_TOP50)
for g in [1, 2, 6, 9]:
    sc.tl.score_genes(j, [x for x in top[f"GEP_{g}"].dropna().astype(str) if x in j.var_names], score_name=f"S{g}", random_state=0)
jo = j.obs.copy(); del j
jo["unit"] = jo["Patient"].astype(str); jo["tp"] = jo["Timepoint"].astype(str)
jo["state"] = jo["Neftel_Subtype"].astype(str).str.replace("_like", "")
jo = jo[jo.tp.isin(["Tumor", "2wk"]) & jo.state.isin(ST)]
TP = ["Tumor", "2wk"]
up = jo.groupby(["unit", "tp"]).state.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=ST, fill_value=0)
jprops = up.groupby("tp").mean().reindex(TP) * 100
jc = jo.groupby(["unit", "tp", "state"]).size()
jm = jo.groupby(["unit", "tp", "state"])[[f"S{g}" for g in [1, 2, 6, 9]]].mean()[jc >= cfg.MIN_CELLS_SUBTYPE]
jmeans = {g: jm[f"S{g}"].groupby(["tp", "state"]).mean().unstack().reindex(index=TP, columns=ST) for g in [1, 2, 6, 9]}
jm.to_csv(cfg.RESULTS / "R1-1" / "Fig5D_unit_state_mean_scores_Tumor_2wk.csv")
alluvial(jprops, jmeans, TP, ["Tumor", "Org_2wk"], "Fig5C_alluvial_Jacob_Tumor_2wk", "Mean Score")

fig, axes = plt.subplots(2, 2, figsize=(20, 12)); axes = axes.flatten()
pal = {"Tumor": "#BDBDBD", "2wk": "#FCAE91"}
rows = []
for k, g in enumerate([1, 2, 6, 9]):
    ax = axes[k]; col = f"S{g}"
    sns.boxplot(data=jo, x="state", y=col, hue="tp", order=ST, hue_order=TP, palette=pal, showfliers=False, width=0.6, linewidth=1.2, ax=ax)
    m = jm[col].unstack("tp")
    ytop = ax.get_ylim()[1]
    for s_i, st in enumerate(ST):
        if st not in m.index.get_level_values("state"): continue
        d = m.xs(st, level="state").dropna()
        for _, rr in d.iterrows():
            ax.plot([s_i - 0.15, s_i + 0.15], [rr["Tumor"], rr["2wk"]], color="0.2", lw=0.8, alpha=0.8, zorder=5)
        ax.scatter(np.r_[np.full(len(d), s_i - 0.15), np.full(len(d), s_i + 0.15)], np.r_[d["Tumor"], d["2wk"]], s=14, color="k", zorder=6)
        nu = int((d["2wk"] > d["Tumor"]).sum()); rows.append(dict(GEP=g, state=st, units_up=nu, units=len(d)))
        ax.text(s_i, ytop * 1.01, f"{nu}/{len(d)}↑", ha="center", va="bottom", fontsize=11)
    ax.set_ylim(top=ytop * 1.15); ax.set_title(TTL[g], fontsize=16, pad=10); ax.set_ylabel("Enrichment Score"); ax.set_xlabel("")
    sns.despine(ax=ax)
    if k == 1: ax.legend(title="Culture Time", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, fontsize=12)
    elif ax.get_legend(): ax.get_legend().remove()
plt.tight_layout(); save(fig, "Fig5D_box_Jacob_Tumor_2wk")
pd.DataFrame(rows).to_csv(cfg.RESULTS / "R1-1" / "Fig5D_units_increased_by_state.csv", index=False)
print(pd.DataFrame(rows).pivot(index="state", columns="GEP", values="units_up").astype(str) + "/" +
      pd.DataFrame(rows).pivot(index="state", columns="GEP", values="units").astype(str))
print("Fig5 panels saved")
