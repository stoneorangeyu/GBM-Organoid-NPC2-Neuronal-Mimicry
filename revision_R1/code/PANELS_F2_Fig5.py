"""
EXACT-SIZE panels for Fig 5A-D (same content/statistics as PANELS_02_Fig5.py), drawn at the physical size and font
sizes measured in Fig5.ai (titles 6 pt, all other text 5 pt, significance 4.1 pt, axes 0.25 pt).
Placement (top-left, pt, in Fig5.ai): A 478 x 138 at (14.2, 15.2); B 472 x 128 at (21.1, 164.4);
                                      C 474 x 115 at (14.8, 305.5); D 458 x 251 at (19.7, 434.1)
Output: figures/panels_AI_final/Fig5/*.svg|pdf
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, anndata as ad, scanpy as sc
import matplotlib.pyplot as plt, matplotlib.colors as mcolors, matplotlib.lines as mlines
from matplotlib.patches import Patch
import config as cfg, figtools as ft

warnings.filterwarnings("ignore"); ft.final_rc(fs=5.0)
OUT = cfg.FIGURES / "panels_AI_final" / "Fig5"
ST = cfg.SUBTYPES6; T6 = 6.0
SCOL = {"MES1": "#E31A1C", "MES2": "#FB9A99", "AC": "#FF7F00", "OPC": "#6A3D9A", "NPC1": "#1F78B4", "NPC2": "#33A02C"}
CMAP = {1: "Reds", 2: "Greens", 6: "Blues", 9: "Purples"}
TTL = {1: "GEP 1: Hypoxia", 2: "GEP 2: Dev. Signaling", 6: "GEP 6: Neurogenesis", 9: "GEP 9: Synaptic Trans."}

def flow(ax, x0, x1, yb0, yt0, yb1, yt1, v0, v1, cmap, norm, steps=80):
    x = np.linspace(x0, x1, steps); s = 1 / (1 + np.exp(-10 * ((x - x0) / (x1 - x0) - 0.5)))
    yb = yb0 + (yb1 - yb0) * s; yt = yt0 + (yt1 - yt0) * s; v = v0 + (v1 - v0) * s
    for i in range(steps - 1):
        ax.fill_between([x[i], x[i + 1] + 0.01], [yb[i], yb[i + 1]], [yt[i], yt[i + 1]], color=cmap(norm(v[i])), alpha=0.85, lw=0, rasterized=True)

def alluvial(c, x0, props, means, order, labels, cbar_label, pw, ph):
    for k, g in enumerate([1, 2, 6, 9]):
        ax = c.ax(x0 + k * pw + 16, 10, pw - 34, ph); cmap = plt.get_cmap(CMAP[g]); mg = means[g]
        norm = mcolors.Normalize(vmin=0, vmax=np.nanmax(mg.values) * 1.1); ycur = {j: 0 for j in range(len(order))}
        for st in ST:
            ynext = {}
            for j, tp in enumerate(order):
                p = props.loc[tp, st]; ynext[j] = ycur[j] + p
                if p > 3:
                    if j == 0: ax.text(-0.04, ycur[j] + p / 2, st, ha="right", va="center")
                    elif j == len(order) - 1: ax.text(j + 0.04, ycur[j] + p / 2, st, ha="left", va="center")
            for j in range(len(order) - 1):
                v0 = mg.loc[order[j], st]; v1 = mg.loc[order[j + 1], st]
                flow(ax, j, j + 1, ycur[j], ynext[j], ycur[j + 1], ynext[j + 1], 0 if v0 != v0 else v0, 0 if v1 != v1 else v1, cmap, norm)
            ycur = ynext
        ax.set_xlim(-0.02, len(order) - 0.98); ax.set_ylim(0, 100); ax.set_xticks(range(len(order))); ax.set_xticklabels(labels)
        ax.set_title(TTL[g], fontsize=T6, pad=2); ax.set_yticks([])
        for sp in ["top", "right", "left"]: ax.spines[sp].set_visible(False)
        cax = c.ax(x0 + k * pw + 20, 10 + ph + (22 if len(order) > 2 else 12), pw - 42, 3.5)
        cb = plt.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax, orientation="horizontal")
        cb.outline.set_linewidth(ft.LW); cb.ax.tick_params(width=ft.LW, length=1.5, pad=1); cb.ax.locator_params(nbins=5)
        cb.set_label(cbar_label, labelpad=1)

# ==================================================================== LeBlanc (5A, 5B)
obs = ad.read_h5ad(cfg.LEBLANC_H5AD, backed="r").obs.copy()
U = pd.read_csv(cfg.USAGE_K16, sep="\t", index_col=0); U.columns = [int(c) for c in U.columns]
U = U.loc[U.sum(1) > 0]; U = U.div(U.sum(1), axis=0); U = U.loc[U.index.intersection(obs.index)]; o = obs.loc[U.index]
df = U[[1, 2, 6, 9]].copy()
df["sample"] = o["sample"].astype(str).values; df["patient"] = o["patient"].astype(str).values
df["model"] = df["sample"].str.extract(r"_(tis|org|cell)_")[0].map({"tis": "Primary Tissue", "org": "Derived Organoid", "cell": "GS Line"}).values
df["state"] = o["Neftel_Subtype"].astype(str).str.replace("_like", "").values
df = df[df.model.notna()]; ns = df.groupby("sample").size(); df = df[df["sample"].map(ns) >= cfg.MIN_CELLS_SAMPLE]
MOD = ["Primary Tissue", "Derived Organoid", "GS Line"]
have = df.groupby("patient").model.nunique(); P5 = sorted(have.index[have == 3]); d5 = df[df.patient.isin(P5)]
pp = d5.groupby(["patient", "model"]).state.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=ST, fill_value=0)
props = pp.groupby("model").mean().reindex(MOD) * 100
cnt = d5.groupby(["patient", "model", "state"]).size()
pm = d5.groupby(["patient", "model", "state"])[[1, 2, 6, 9]].mean()[cnt >= cfg.MIN_CELLS_SUBTYPE]
means = {g: pm[g].groupby(["model", "state"]).mean().unstack().reindex(index=MOD, columns=ST) for g in [1, 2, 6, 9]}
c = ft.PtCanvas(478, 138); alluvial(c, 0, props, means, MOD, ["Primary\nTissue", "Derived\nOrganoid", "GS\nLine"], "Mean Usage Score", 119.5, 84)
c.save(OUT / "Fig5A_alluvial_478x138pt")

allm = d5.groupby(["patient", "model", "sample"])[[1, 2, 6, 9]].mean().groupby(["patient", "model"]).mean()
off = {"MES1": -0.25, "MES2": -0.15, "AC": -0.05, "OPC": 0.05, "NPC1": 0.15, "NPC2": 0.25}
c = ft.PtCanvas(472, 128); pw = 98
for k, g in enumerate([1, 2, 6, 9]):
    ax = c.ax(22 + k * pw, 10, pw - 24, 96); pmg = pm[g].reset_index()
    for st in ST:
        s = pmg[pmg.state == st]
        for p_ in P5:
            v = s[s.patient == p_].set_index("model")[g]
            for i in range(2):
                m1, m2 = MOD[i], MOD[i + 1]
                if m1 in v.index and m2 in v.index:
                    ax.plot([i + off[st], i + 1 + off[st]], [v[m1], v[m2]], color=SCOL[st], alpha=0.4, lw=0.5)
                    ax.scatter([i + off[st], i + 1 + off[st]], [v[m1], v[m2]], color=SCOL[st], s=3, alpha=0.85, edgecolors="white", linewidths=0.15)
    a = allm[g].unstack("model")[MOD]; ymax = max(pmg[g].max(), a.values.max()); ax.set_ylim(-0.04 * ymax, ymax * 1.28)
    for i in range(2):
        nu = int((a[MOD[i + 1]] > a[MOD[i]]).sum()); ax.text(i + 0.5, ymax * 1.14, f"{nu}/{len(a)}↑", ha="center", fontsize=ft.FL)
    for i in range(3): ax.axvline(i, color="gray", ls="--", alpha=0.25, lw=0.4, zorder=0)
    ax.set_xticks(range(3)); ax.set_xticklabels(["Primary\nTissue", "Derived\nOrganoid", "GS\nLine"])
    ax.set_title(TTL[g], fontsize=T6, pad=2); ax.set_ylabel("Mean Usage Score (by Subtype)" if k == 0 else "")
leg = [mlines.Line2D([], [], color="none", label=f"Patients (n = {len(P5)});\nn/5↑ = all malignant")] + \
      [mlines.Line2D([0], [0], marker="o", color="w", markerfacecolor=SCOL[s], markersize=3, label=s) for s in ST]
c.fig.legend(handles=leg, loc="upper right", bbox_to_anchor=(1.0, 0.92), handlelength=0.8)
c.save(OUT / "Fig5B_paired_lines_472x128pt")

# ==================================================================== Jacob (5C, 5D)
j = sc.read_h5ad(cfg.JACOB_H5AD); j.var_names_make_unique(); top = pd.read_csv(cfg.GEP_TOP50)
for g in [1, 2, 6, 9]:
    sc.tl.score_genes(j, [x for x in top[f"GEP_{g}"].dropna().astype(str) if x in j.var_names], score_name=f"S{g}", random_state=0)
jo = j.obs.copy(); del j
jo["unit"] = jo["Patient"].astype(str); jo["tp"] = jo["Timepoint"].astype(str); jo["state"] = jo["Neftel_Subtype"].astype(str).str.replace("_like", "")
jo = jo[jo.tp.isin(["Tumor", "2wk"]) & jo.state.isin(ST)]; TP = ["Tumor", "2wk"]
up = jo.groupby(["unit", "tp"]).state.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=ST, fill_value=0)
jprops = up.groupby("tp").mean().reindex(TP) * 100
jc = jo.groupby(["unit", "tp", "state"]).size()
jm = jo.groupby(["unit", "tp", "state"])[[f"S{g}" for g in [1, 2, 6, 9]]].mean()[jc >= cfg.MIN_CELLS_SUBTYPE]
jmeans = {g: jm[f"S{g}"].groupby(["tp", "state"]).mean().unstack().reindex(index=TP, columns=ST) for g in [1, 2, 6, 9]}
c = ft.PtCanvas(474, 115); alluvial(c, 0, jprops, jmeans, TP, ["Tumor", "Org_2wk"], "Mean Score", 118.5, 62)
c.save(OUT / "Fig5C_alluvial_Tumor_2wk_474x115pt")

pal = {"Tumor": "#BDBDBD", "2wk": "#FCAE91"}
c = ft.PtCanvas(458, 251); pw, ph = 196, 98
for k, g in enumerate([1, 2, 6, 9]):
    r_, cc = divmod(k, 2); ax = c.ax(28 + cc * (pw + 34), 20 + r_ * (ph + 24), pw, ph - 8); col = f"S{g}"
    for s_i, st in enumerate(ST):
        for t, dx in [("Tumor", -0.18), ("2wk", 0.18)]:
            v = jo[(jo.state == st) & (jo.tp == t)][col].values
            if len(v):
                bp = ax.boxplot(v, positions=[s_i + dx], widths=0.32, patch_artist=True, showfliers=False,
                                medianprops=dict(color="k", lw=0.4), whiskerprops=dict(lw=ft.LW), capprops=dict(lw=ft.LW), boxprops=dict(lw=ft.LW))
                bp["boxes"][0].set_facecolor(pal[t])
    m = jm[col].unstack("tp"); ytop = ax.get_ylim()[1]
    for s_i, st in enumerate(ST):
        if st not in m.index.get_level_values("state"): continue
        d = m.xs(st, level="state").dropna()
        for _, rr in d.iterrows(): ax.plot([s_i - 0.18, s_i + 0.18], [rr["Tumor"], rr["2wk"]], color="0.2", lw=0.4, zorder=5)
        ax.scatter(np.r_[np.full(len(d), s_i - 0.18), np.full(len(d), s_i + 0.18)], np.r_[d["Tumor"], d["2wk"]], s=2, color="k", zorder=6, linewidths=0)
        ax.text(s_i, ytop * 1.02, f"{int((d['2wk'] > d['Tumor']).sum())}/{len(d)}↑", ha="center", va="bottom", fontsize=ft.FL)
    ax.set_ylim(top=ytop * 1.15); ax.set_xlim(-0.6, 5.6); ax.set_xticks(range(6)); ax.set_xticklabels(ST)
    ax.set_title(TTL[g], fontsize=T6, pad=2); ax.set_ylabel("Enrichment Score", fontsize=T6)
c.fig.legend(handles=[Patch(facecolor=pal[t], edgecolor="k", lw=ft.LW, label=l) for t, l in [("Tumor", "Tumor"), ("2wk", "Org_2wk")]],
             title=None, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, handleheight=0.7)
c.save(OUT / "Fig5D_box_Tumor_2wk_458x251pt")
print("Fig5 exact-size panels saved")
