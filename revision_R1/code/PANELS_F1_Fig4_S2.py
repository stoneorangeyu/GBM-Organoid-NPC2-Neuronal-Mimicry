"""
EXACT-SIZE panels for Fig 4E-H and Supp Fig S2A/B (same content/statistics as PANELS_01_Fig4EH.py),
drawn at the physical size and font sizes measured in Fig4.ai / Fig4_Supple_2.ai (6 pt labels, 5 pt annotations,
0.25 pt axes) so they can be placed at 100 % in Illustrator.
Placement (top-left, pt, in the original .ai artboards):
  Fig4 E/F/G/H left  : 96 x 100 at x 221, y = 407 / 521 / 634 / 747
  Fig4 E/F/G/H right : 142 x 100 at x 338, y = 405 / 519 / 632 / 745
  S2A (16 violins)   : 401 x 318 at x 16.5, y 17.9      S2B (16 within-subtype): 426 x 445 at x 17, y 348
Output: figures/panels_AI_final/Fig4/*.svg|pdf, figures/panels_AI_final/S2/*.svg|pdf
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, anndata as ad
from scipy.stats import wilcoxon, gaussian_kde
from statsmodels.stats.multitest import multipletests
import config as cfg, figtools as ft

warnings.filterwarnings("ignore"); ft.final_rc()
OUT = cfg.FIGURES / "panels_AI_final"
COL = {"Primary": "#365ba4", "Organoid": "#f28a30"}
GCOL = {1: "#1f77b4", 2: "#8c564b", 6: "#bcbd22", 9: "#7fc8d9"}
ST = cfg.SUBTYPES6

# ---------------------------------------------------------------- data (identical to PANELS_01)
obs = ad.read_h5ad(cfg.LEBLANC_H5AD, backed="r").obs.copy()
U = pd.read_csv(cfg.USAGE_K16, sep="\t", index_col=0); U.columns = [int(c) for c in U.columns]
U = U.loc[U.index.intersection(obs.index)]; o = obs.loc[U.index]
df = U.copy(); df["sample"] = o["sample"].astype(str).values; df["patient"] = o["patient"].astype(str).values
df["Type"] = df["sample"].str.split("_").str[2].map({"tis": "Primary", "org": "Organoid"})
df["state"] = o["Neftel_Subtype"].astype(str).str.replace("_like", "").values
df = df[df.Type.notna()]; ns = df.groupby("sample").size(); df = df[df["sample"].map(ns) >= cfg.MIN_CELLS_SAMPLE]
G16 = list(range(1, 17))
pb = df.groupby(["patient", "Type", "sample"])[G16].mean().groupby(["patient", "Type"]).mean()
pri, org = pb.xs("Primary", level="Type"), pb.xs("Organoid", level="Type")
pts = sorted(set(pri.index) & set(org.index)); pri, org = pri.loc[pts], org.loc[pts]
glob = pd.read_csv(cfg.RESULTS / "R2-2" / "Fig4_raw_usage_global_tests.csv", index_col=0)
WT = pd.read_csv(cfg.RESULTS / "R2-2" / "Fig4_raw_usage_within_state_tests.csv")
WV = pd.read_csv(cfg.RESULTS / "R2-2" / "Fig4_raw_usage_within_state_values.csv")
cells = df[df.patient.isin(pts)]

def stars(p): return "ns" if (p != p or p >= 0.05) else ("***" if p < 0.001 else "**" if p < 0.01 else "*")

def violin(ax, data, x, col, width=0.8):
    v = np.asarray(data, float); v = v[np.isfinite(v)]
    vp = ax.violinplot(v, positions=[x], widths=width, showextrema=False)
    for b in vp["bodies"]: b.set_facecolor(col); b.set_alpha(0.25); b.set_edgecolor("none"); b.set_rasterized(True)

def left_panel(ax, g, title=True):
    for x, t in [(0, "Primary"), (1, "Organoid")]: violin(ax, cells[cells.Type == t][g].values, x, COL[t])
    for p_ in pts:
        yp, yo = pri.loc[p_, g], org.loc[p_, g]
        ax.plot([0, 1], [yp, yo], color="#d7191c" if yo > yp else "#2b83ba", alpha=0.45, lw=0.6, zorder=4)
    ax.scatter(np.zeros(len(pts)), pri[g], color=COL["Primary"], s=6, edgecolors="white", linewidths=0.25, zorder=5)
    ax.scatter(np.ones(len(pts)), org[g], color=COL["Organoid"], s=6, edgecolors="white", linewidths=0.25, zorder=5)
    r = glob.loc[g]; ymax = cells[g].max(); ann = ymax * 1.04
    ax.set_ylim(-ymax * 0.04, ann + ymax * 0.30); ax.plot([0, 1], [ann, ann], color="k", lw=ft.LW)
    ax.text(0.5, ann + ymax * 0.02, f"P = {r.p:.2e}, q = {r.q_BH16:.2g} {stars(r.q_BH16)}\n{int(r.n_up)}/{int(r.n)} patients ↑",
            ha="center", va="bottom", fontsize=ft.FL, fontweight="bold" if r.q_BH16 < 0.05 else "normal", linespacing=1.1)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Primary\nTissue", "Derived\nOrganoid"]); ax.set_xlim(-0.55, 1.55)
    if title: ax.set_title(f"GEP {g}", color=GCOL.get(g, "k"), pad=1)

def right_panel(ax, g, legend=False):
    w = 0.36
    for s_i, st in enumerate(ST):
        for t, dx in [("Primary", -0.19), ("Organoid", 0.19)]:
            v = cells[(cells.state == st) & (cells.Type == t)][g].values
            if len(v) == 0: continue
            bp = ax.boxplot(v, positions=[s_i + dx], widths=w * 0.9, patch_artist=True, showfliers=False,
                            medianprops=dict(color="k", lw=0.4), whiskerprops=dict(lw=ft.LW), capprops=dict(lw=ft.LW), boxprops=dict(lw=ft.LW))
            bp["boxes"][0].set_facecolor(COL[t])
    ytop = ax.get_ylim()[1]; wv = WV[WV.GEP == g]
    for s_i, st in enumerate(ST):
        d = wv[wv.state == st]
        for _, rr in d.iterrows(): ax.plot([s_i - 0.19, s_i + 0.19], [rr.Primary, rr.Organoid], color="0.2", lw=0.3, alpha=0.7, zorder=5)
        ax.scatter(np.r_[np.full(len(d), s_i - 0.19), np.full(len(d), s_i + 0.19)], np.r_[d.Primary, d.Organoid], s=1.2, color="k", zorder=6, linewidths=0)
        t = WT[(WT.GEP == g) & (WT.state == st)]
        if len(t):
            t = t.iloc[0]; s_ = stars(t.q_within_GEP) if t.n >= 5 else f"n={int(t.n)}"
            ax.text(s_i, ytop * 1.03, f"{s_}\n{int(t.n_up)}/{int(t.n)}↑", ha="center", va="bottom", fontsize=ft.FSTAR + 0.4, linespacing=1.0)
    ax.set_ylim(0, ytop * 1.28); ax.set_xlim(-0.6, 5.6); ax.set_xticks(range(6)); ax.set_xticklabels(ST, rotation=45, ha="right", rotation_mode="anchor")
    if legend:
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(facecolor=COL["Primary"], edgecolor="k", lw=ft.LW, label="Primary Tissue"),
                           Patch(facecolor=COL["Organoid"], edgecolor="k", lw=ft.LW, label="Derived Organoid")],
                  loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, columnspacing=0.8, handleheight=0.7)

# ---------------------------------------------------------------- Fig 4E-H
for g in [1, 2, 6, 9]:
    c = ft.PtCanvas(96, 100); ax = c.ax(22, 9, 70, 68); left_panel(ax, g); ax.set_ylabel("Absolute Usage Score")
    c.save(OUT / "Fig4" / f"Fig4E-H_left_GEP{g}_96x100pt")
    c = ft.PtCanvas(142, 100); ax = c.ax(22, 12, 118, 66); right_panel(ax, g, legend=(g == 1)); ax.set_ylabel("Absolute Usage Score")
    c.save(OUT / "Fig4" / f"Fig4E-H_right_GEP{g}_142x100pt")

# ---------------------------------------------------------------- S2A: all 16 GEPs (4 x 4), 401 x 318 pt
c = ft.PtCanvas(401, 318); cw, rh = 100, 79.5
for i, g in enumerate(G16):
    r_, k = divmod(i, 4); ax = c.ax(24 + k * cw, 8 + r_ * rh, cw - 30, rh - 30)
    left_panel(ax, g, title=False); ax.set_title(f"GEP {g}", pad=1, fontweight="bold" if glob.loc[g, "q_BH16"] < 0.05 else "normal")
    if k == 0: ax.set_ylabel("Absolute Usage Score")
c.save(OUT / "S2" / "S2A_all16_violin_401x318pt")

# ---------------------------------------------------------------- S2B: all 16 GEPs within subtype, patient means (4 x 4), 426 x 445 pt
c = ft.PtCanvas(426, 445); cw, rh = 106, 111
for i, g in enumerate(G16):
    r_, k = divmod(i, 4); ax = c.ax(24 + k * cw, 12 + r_ * rh, cw - 28, rh - 40); wv = WV[WV.GEP == g]
    for s_i, st in enumerate(ST):
        d = wv[wv.state == st]
        for t, dx in [("Primary", -0.19), ("Organoid", 0.19)]:
            if len(d):
                bp = ax.boxplot(d[t], positions=[s_i + dx], widths=0.32, patch_artist=True, showfliers=False,
                                medianprops=dict(color="k", lw=0.4), whiskerprops=dict(lw=ft.LW), capprops=dict(lw=ft.LW), boxprops=dict(lw=ft.LW))
                bp["boxes"][0].set_facecolor(COL[t])
        for _, rr in d.iterrows(): ax.plot([s_i - 0.19, s_i + 0.19], [rr.Primary, rr.Organoid], color="0.35", lw=0.3)
        ax.scatter(np.r_[np.full(len(d), s_i - 0.19), np.full(len(d), s_i + 0.19)], np.r_[d.Primary, d.Organoid], s=1.2, color="k", zorder=6, linewidths=0)
    top = wv[["Primary", "Organoid"]].values.max()
    for s_i, st in enumerate(ST):
        t = WT[(WT.GEP == g) & (WT.state == st)]
        if len(t):
            t = t.iloc[0]; ax.text(s_i, top * 1.04, (stars(t.q_within_GEP) if t.n >= 5 else f"n={int(t.n)}") + f"\n{int(t.n_up)}/{int(t.n)}↑",
                                   ha="center", va="bottom", fontsize=ft.FSTAR, linespacing=1.0)
    ax.set_ylim(0, top * 1.32); ax.set_xlim(-0.6, 5.6); ax.set_xticks(range(6)); ax.set_xticklabels(ST, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_title(f"GEP {g}", pad=1)
    if k == 0: ax.set_ylabel("Usage (patient mean)")
c.save(OUT / "S2" / "S2B_all16_within_subtype_426x445pt")
print("Fig4 / S2 exact-size panels saved")
