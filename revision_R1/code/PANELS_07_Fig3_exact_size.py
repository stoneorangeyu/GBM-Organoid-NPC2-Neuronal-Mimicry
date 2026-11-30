"""
Fig 3B and 3C drawn at the exact physical size and font sizes of the panels in the original Fig3.ai,
so they can be placed in Illustrator at 100 % without rescaling or re-styling.
Measured from Fig3.ai (PDF-compatible) with PyMuPDF:
  panel letters 8 pt Arial Bold (kept from the .ai, not drawn here)
  3B: title 6.5 pt; gene / row / cohort labels 5.5 pt; legend text 5.0 pt; strokes 0.25 pt;
      content box x 29.7-197.0, y 282.2-448.2 pt  -> canvas 171 x 170 pt
  3C: subplot titles, tick labels, y label 5.5 pt; significance marks 3.77 pt bold; legend 5.0 pt; strokes 0.25 pt;
      content box x 205.7-475.1, y 277.9-456.7 pt -> canvas 273 x 182 pt
Data: as PANELS (FIG_01) - 3B pooled malignant cells, Cell 2020 = Tumor vs matched 2 wk; 3C per-patient means.
Output: figures/panels_AI/Fig3/Fig3B_exact.svg/pdf, Fig3C_exact.svg/pdf (place the top-left corner at the given position).
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, scanpy as sc
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import config as cfg

warnings.filterwarnings("ignore")
LW = 0.25
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 5.5,
                     "axes.linewidth": LW, "xtick.major.width": LW, "ytick.major.width": LW, "xtick.major.size": 1.5,
                     "ytick.major.size": 1.5, "xtick.major.pad": 1, "ytick.major.pad": 1, "lines.linewidth": LW,
                     "patch.linewidth": LW, "axes.spines.top": False, "axes.spines.right": False})
OUT = cfg.FIGURES / "panels_AI" / "Fig3"; OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE = "#365ba4", "#f28a30"
ST = cfg.SUBTYPES6

class Canvas:
    """figure in pt units, origin top-left"""
    def __init__(self, w, h): self.W, self.H = w, h; self.fig = plt.figure(figsize=(w / 72, h / 72))
    def ax(self, x, y, w, h): return self.fig.add_axes([x / self.W, 1 - (y + h) / self.H, w / self.W, h / self.H])
    def text(self, x, y, s, **kw): self.fig.text(x / self.W, 1 - y / self.H, s, **kw)
    def save(self, name):
        for ext in ["svg", "pdf"]: self.fig.savefig(OUT / f"{name}.{ext}", transparent=True)   # no bbox_inches: exact size
        plt.close(self.fig)

# ======================================================================== 3B
REC = ["DDR1", "LRP1", "PTPRF", "EGFR", "CD44"]
a = cfg.add_symbols(sc.read_h5ad(cfg.LEBLANC_H5AD))
a.obs["grp"] = a.obs["sample"].str.extract(r"_(tis|org|cell)_")[0].map({"tis": 0, "org": 1})
a = a[a.obs.grp.notna(), REC].copy()
j = sc.read_h5ad(cfg.JACOB_H5AD); j.var_names = j.var_names.str.upper(); j.var_names_make_unique()
j.obs["grp"] = j.obs.Timepoint.astype(str).map({"Tumor": 0, "2wk": 1})
j = j[j.obs.grp.notna(), REC].copy()
def dot_stats(x):
    X = x.X.toarray() if hasattr(x.X, "toarray") else x.X
    df = pd.DataFrame(X, columns=REC); g = x.obs.grp.values
    mean = df.groupby(g).mean(); frac = (df > 0).groupby(g).mean()
    return (mean - mean.min()) / (mean.max() - mean.min() + 1e-9), frac
stats = {"Cancer Cell 2022": dot_stats(a), "Cell 2020": dot_stats(j)}; del a, j

c = Canvas(171, 170)
c.text(85, 2, "Targeted Receptors on Malignant Cells", fontsize=6.5, ha="center", va="top")
SMAX = 60                                     # marker area (pt^2) for 100 % of cells
for k, (coh, (mean, frac)) in enumerate(stats.items()):
    y0 = 20 + k * 80
    ax = c.ax(36, y0, 76, 30)
    for r in (0, 1):
        ax.scatter(range(5), [r] * 5, s=frac.loc[r].values * SMAX + 0.5, c=mean.loc[r].values, cmap="Reds", vmin=0, vmax=1,
                   edgecolors="k", linewidths=LW)
    ax.set_xlim(-0.6, 4.6); ax.set_ylim(1.6, -0.6)
    ax.set_xticks(range(5)); ax.set_xticklabels(REC, rotation=45, ha="right", fontsize=5.5)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Primary\nTissue", "Derived\nOrganoid"], fontsize=5.5)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(True)
    ax.tick_params(length=0)
    c.text(1, y0 + 15, coh if coh != "Cell 2020" else "Cell 2020 (2 wk)", rotation=90, fontsize=5.5, va="center")
    # size legend: title, dots, numbers
    c.text(146, y0 + 2, "Fraction of cells\nin group (%)", ha="center", va="bottom", fontsize=5.0, multialignment="center")
    lx = c.ax(126, y0 + 3, 40, 8); lx.axis("off")
    for i_, f in enumerate([0.1, 0.3, 0.5, 0.7]):
        lx.scatter(i_, 0, s=f * SMAX + 0.5, color="0.6", edgecolors="k", linewidths=LW, clip_on=False)
    lx.set_xlim(-0.5, 3.5); lx.set_ylim(-1, 1)
    for i_, f in enumerate([10, 30, 50, 70]):
        c.text(126 + 40 * (i_ + 0.5) / 4, y0 + 12, f"{f}", ha="center", va="top", fontsize=5.0)
    # colour bar: title, bar, ticks
    c.text(146, y0 + 19, "Mean expression\nin group", ha="center", va="top", fontsize=5.0, multialignment="center")
    cx = c.ax(130, y0 + 32, 32, 3.5)
    cb = plt.colorbar(plt.cm.ScalarMappable(cmap="Reds", norm=plt.Normalize(0, 1)), cax=cx, orientation="horizontal")
    cb.set_ticks([0, 0.5, 1]); cb.ax.tick_params(labelsize=5.0, width=LW, length=1.5, pad=1); cb.outline.set_linewidth(LW)
c.save("Fig3B_exact")

# ======================================================================== 3C
P = pd.read_csv(cfg.RESULTS / "R2-2" / "Fig3C_receptor_per_patient_values.csv")
T = pd.read_csv(cfg.RESULTS / "R2-2" / "Fig3C_receptor_per_patient_tests.csv")
def stars(q):
    return "" if (q != q or q >= 0.05) else ("***" if q < 0.001 else "**" if q < 0.01 else "*")
c = Canvas(273, 182)
COLX = [27, 110, 193]; ROWY = [16, 102]; AW, AH = 72, 58
for i, coh in enumerate(["LeBlanc", "Jacob"]):
    for k, r in enumerate(["CD44", "EGFR", "PTPRF"]):
        ax = c.ax(COLX[k], ROWY[i], AW, AH)
        d0 = P[(P.cohort == coh) & (P.receptor == r) & P.state.isin(ST)]
        top = d0[["Tissue", "Model"]].values.max()
        for s_i, st in enumerate(ST):
            d = d0[d0.state == st]
            for arm, dx, col in [("Tissue", -0.19, BLUE), ("Model", 0.19, ORANGE)]:
                if len(d):
                    bp = ax.boxplot(d[arm], positions=[s_i + dx], widths=0.32, patch_artist=True, showfliers=False,
                                    medianprops=dict(color="k", lw=LW * 1.6), whiskerprops=dict(lw=LW), capprops=dict(lw=LW),
                                    boxprops=dict(lw=LW))
                    bp["boxes"][0].set_facecolor(col)
            for _, rr in d.iterrows():
                ax.plot([s_i - 0.19, s_i + 0.19], [rr.Tissue, rr.Model], color="0.35", lw=LW, zorder=3)
            ax.scatter(np.r_[np.full(len(d), s_i - 0.19), np.full(len(d), s_i + 0.19)], np.r_[d.Tissue, d.Model],
                       s=0.8, color="k", zorder=4, linewidths=0)
            t = T[(T.cohort == coh) & (T.receptor == r) & (T.state == st)]
            if len(d) and len(t):
                t = t.iloc[0]
                if coh == "LeBlanc":
                    lab = stars(t.BH_q) if t.n_patients >= 5 else ""
                    fs, fw = 3.77, "bold"
                else:
                    lab = f"{int(t.n_up)}/{int(t.n_units)}↑"; fs, fw = 3.77, "normal"
                ax.text(s_i, top * 1.04, lab, ha="center", va="bottom", fontsize=fs, fontweight=fw)
        ax.set_ylim(0, top * 1.18); ax.set_xlim(-0.6, 5.6)
        ax.set_xticks(range(6)); ax.set_xticklabels(ST, rotation=90, fontsize=5.5)
        ax.tick_params(axis="y", labelsize=5.5)
        if i == 0: ax.set_title(r, fontsize=5.5, pad=2)
    c.text(1, ROWY[i] + AH / 2, ("Cancer Cell 2022" if coh == "LeBlanc" else "Cell 2020") + "\nPatient-mean log-norm. expr.",
           rotation=90, fontsize=5.5, va="center", ha="left", multialignment="center")
lg = c.fig.legend(handles=[Patch(facecolor=BLUE, edgecolor="k", lw=LW, label="Primary Tissue"),
                           Patch(facecolor=ORANGE, edgecolor="k", lw=LW, label="Derived Organoid")],
                  loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=5.0,
                  handlelength=1.2, handleheight=0.8, columnspacing=1.2, borderaxespad=0)
c.save("Fig3C_exact")
print("saved Fig3B_exact (171 x 170 pt; place top-left at x = 29.7, y = 282.2 in Fig3.ai) and "
      "Fig3C_exact (273 x 182 pt; top-left at x = 204, y = 276)")
