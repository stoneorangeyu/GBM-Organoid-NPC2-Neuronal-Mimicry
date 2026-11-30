"""
Revised Figure 6 — cholinergic-neuron co-culture (Sun et al. 2025), CNV-confirmed malignant cells,
replicate well group as the unit (single patient-derived line; descriptive inference).
  A  CNV classifier output by condition; B per-chromosome inferCNV profile; C concordance with original calls
  D  GEP1/2/6/9 per replicate;  E  Neftel state composition per replicate
  F  GEP2 / GEP9 within Neftel states per replicate (replaces cell-level Fig 6E)
  G  neuron -> tumour ligand-receptor inference (original Fig 6F, unchanged; placed by the composer)
  H  receptor expression per replicate (replaces Fig 6G-H)
The immune co-culture panels (original Fig 6A-C) move to Supplementary Fig S4.
"""
import sys, os, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import config as cfg, figtools as ft

warnings.filterwarnings("ignore"); ft.style(6)
AI = Path(os.environ.get("GBM_AI_SVG", cfg.PROJECT_ROOT / "Manuscript"))
R5 = cfg.RESULTS / "R1-5"; OUT = cfg.FIGURES / "_superseded_full_rewrite_composites"; TMP = cfg.FIGURES / "panels"
IN = 1 / 72; W, H = 510.236, 690
COND = ["GBM only", "GBM + CM", "GBM + neurons"]; CL = ["Tumor Only", "Tumor+CM", "Tumor+Neuron"]
CC = {"GBM only": "#8c9696", "GBM + CM": "#d9a13b", "GBM + neurons": "#d9544d", "Neurons only": "#4daf4a"}
ann = pd.read_csv(R5 / "coculture_cell_annotations_CNV_vs_original.csv.gz", index_col=0)
prof = pd.read_csv(R5 / "chromosome_mean_CNV_signal.csv", index_col=0)
rep = pd.read_csv(R5 / "coculture_GEP_per_replicate_CNV.csv")
rt = pd.read_csv(R5 / "coculture_GEP_replicate_level_tests.csv")
comp = pd.read_csv(R5 / "coculture_state_composition_per_replicate.csv")
V = pd.read_csv(R5 / "coculture_state_level_replicate_values.csv")
T = pd.read_csv(R5 / "coculture_state_level_replicate_tests.csv")

fig = plt.figure(figsize=(W * IN, H * IN))
def L(x, y, s): fig.text(x, y, s, fontsize=9, fontweight="bold", va="top")
def ax_at(x, y, w, h): return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

# A
L(0, 0.995, "A"); ax = ax_at(32, 18, 120, 105)
for c in ["Neurons only"] + COND:
    ax.hist(ann.loc[ann.condition == c, "p_malignant_cnv"], bins=25, range=(0, 1), alpha=0.55, color=CC[c],
            label=c.replace("GBM", "Tumor"))
ax.axvline(0.5, color="k", ls="--", lw=0.5); ax.set_xlabel("P(malignant | inferCNV profile)"); ax.set_ylabel("Cells")
ax.legend(frameon=False, fontsize=5, loc="upper left"); ax.set_title("CNV classifier (CV AUC = 0.99)")
# B
L(0.33, 0.995, "B"); ax = ax_at(195, 18, 160, 105)
x = np.arange(len(prof)); ax.axhline(0, color="0.6", lw=0.5)
ax.plot(x, prof.iloc[:, 0], "-o", ms=1.8, color="#d9544d", label="Malignant (CNV+)")
ax.plot(x, prof.iloc[:, 1], "-o", ms=1.8, color="#4daf4a", label="Non-malignant (CNV−)")
ax.set_xticks(x); ax.set_xticklabels([c.replace("chr", "") for c in prof.index], fontsize=4.5)
ax.set_xlabel("Chromosome"); ax.set_ylabel("Mean inferCNV signal"); ax.legend(frameon=False, fontsize=5)
ax.set_title("Per-chromosome profile (+7, −10, +19, −18)")
# C
L(0.72, 0.995, "C"); ax = ax_at(410, 30, 85, 70)
co = ann[ann.condition == "GBM + neurons"]
cm = pd.crosstab(co.orig_call.replace({"malignant": "Malignant", "neuron": "Neuron"}),
                 co.cnv_call.str.split(" ").str[0].replace({"malignant": "CNV+", "non-malignant": "CNV−"}))
cm = cm.reindex(index=["Malignant", "Neuron"], columns=["CNV+", "CNV−"]).fillna(0).astype(int)
ax.imshow(cm.values, cmap="Greys", vmin=0, vmax=cm.values.max() * 1.6)
for i in range(2):
    for j in range(2): ax.text(j, i, cm.values[i, j], ha="center", va="center", fontsize=6)
ax.set_xticks([0, 1]); ax.set_xticklabels(cm.columns); ax.set_yticks([0, 1]); ax.set_yticklabels(cm.index)
ax.set_xlabel("CNV call"); ax.set_ylabel("Original call"); ax.set_title("Tumor+Neuron wells\n(κ = 0.78)", fontsize=5.5)
for sp in ["top", "right"]: ax.spines[sp].set_visible(True)

# D per replicate GEPs
L(0, 0.762, "D")
for i, g in enumerate(["GEP1", "GEP2", "GEP6", "GEP9"]):
    ax = ax_at(32 + i * 72, 175, 55, 90)
    for c_i, c in enumerate(COND):
        y = rep[rep.condition == c][g]
        ax.plot([c_i - 0.28, c_i + 0.28], [y.mean()] * 2, color="k", lw=0.9, zorder=4)
        ax.scatter(np.full(len(y), c_i) + np.linspace(-0.15, 0.15, len(y)), y, s=7, color=CC[c], edgecolors="k", linewidths=0.3, zorder=3)
    lo = rep[g].min(); hi = rep[g].max(); rng_ = hi - lo; ax.set_ylim(lo - 0.1 * rng_, hi + 0.45 * rng_)
    for k_, (a0, a1, yy) in enumerate([("GBM only", "GBM + neurons", 1.12), ("GBM + CM", "GBM + neurons", 1.25)]):
        p = rt[(rt.GEP == g) & (rt.contrast == f"{a0} -> {a1}")].welch_p_rep.iloc[0]
        x0, x1 = COND.index(a0), COND.index(a1); yv = hi + (0.1 + 0.15 * k_) * rng_
        ax.plot([x0, x1], [yv, yv], color="k", lw=0.4); ax.text((x0 + x1) / 2, yv, ft.stars(p), ha="center", va="bottom", fontsize=4.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(CL, rotation=45, ha="right", fontsize=5)
    ax.set_title(ft.GEP_TITLE[g].replace(": ", "\n"), fontsize=5.5)
    if i == 0: ax.set_ylabel("Module score\n(replicate mean)")
# E composition
L(0.60, 0.762, "E"); ax = ax_at(335, 175, 165, 90)
cp = comp.set_index(["condition", "replicate"]).loc[COND]
bottom = np.zeros(len(cp))
for st in cfg.SUBTYPES6:
    ax.bar(range(len(cp)), cp[st], bottom=bottom, color=ft.STATE_COL[st], width=0.8, label=st, edgecolor="white", lw=0.3)
    bottom += cp[st].values
ax.set_xticks(range(len(cp))); ax.set_xticklabels([r.split("-")[1] for r in cp.index.get_level_values(1)], fontsize=4.5)
pos = 0
for c, l in zip(COND, CL):
    n = (cp.index.get_level_values(0) == c).sum(); ax.text(pos + n / 2 - 0.5, -0.16, l, ha="center", fontsize=5, transform=ax.get_xaxis_transform()); pos += n
ax.set_ylabel("Fraction of malignant cells"); ax.legend(frameon=False, fontsize=4.8, bbox_to_anchor=(0.5, -0.22), loc="upper center", ncol=6, handlelength=0.8)
ax.set_title("Neftel state composition per replicate")

# F state-level GEP2 / GEP9
L(0, 0.53, "F")
for k, g in enumerate(["GEP2", "GEP9"]):
    ax = ax_at(45, 335 + k * 95, 255, 75)
    for s_i, st in enumerate(cfg.SUBTYPES6):
        v = V[V.state == st]
        for c_i, c in enumerate(COND):
            y = v[v.condition == c][g].dropna(); xx = s_i + (c_i - 1) * 0.26
            if len(y) == 0: continue
            if len(y) >= 3:
                bp = ax.boxplot(y, positions=[xx], widths=0.22, patch_artist=True, showfliers=False,
                                medianprops=dict(color="k", lw=0.6), whiskerprops=dict(lw=0.4), capprops=dict(lw=0.4), boxprops=dict(lw=0.4))
                bp["boxes"][0].set_facecolor(CC[c])
            ax.scatter(np.full(len(y), xx), y, s=3, color=CC[c] if len(y) < 3 else "k", edgecolors="k", linewidths=0.2, zorder=3)
    ax.set_xticks(range(6)); ax.set_xticklabels(cfg.SUBTYPES6 if k == 1 else [])
    ax.set_ylabel("Module score\n(replicate mean)"); ax.set_title(ft.GEP_TITLE[g], loc="left", fontsize=6)
    if k == 0:
        ax.legend(handles=[Patch(facecolor=CC[c], edgecolor="k", lw=0.4, label=l) for c, l in zip(COND, CL)],
                  frameon=False, fontsize=5, ncol=3, loc="upper right", bbox_to_anchor=(1, 1.2))
fig.text(32 / W, 1 - 520 / H, "States with ≥5 malignant cells per replicate; replicates with <3 values shown as points only.",
         fontsize=4.8, color="0.3")
# G placeholder (original 6F placed by composer)
L(0.60, 0.53, "G")
# H receptors per replicate
L(0, 0.215, "H")
REC = ["PTPRZ1", "PTPRA", "GPC1", "APLP2", "GRM4", "KCNQ1", "KCNQ5", "PDE1C", "HMMR", "LDLR", "NCL"]
va = V[V.state == "All"]
ax = ax_at(70, 560, 330, 75)
M = np.array([[va[va.condition == c][r].mean() for r in REC] for c in COND])
Z = (M - M.min(0)) / (M.max(0) - M.min(0) + 1e-9)
im = ax.imshow(Z, cmap="Reds", aspect="auto", vmin=0, vmax=1)
for j, r in enumerate(REC):
    for i, c in enumerate(COND[1:], start=1):
        t = T[(T.state == "All") & (T.feature == r) & (T.contrast == f"GBM only -> {c}")]
        if len(t): ax.text(j, i, ft.stars(t.welch_p.iloc[0]).replace("ns", ""), ha="center", va="center", fontsize=6,
                           color="white" if Z[i, j] > 0.6 else "k")
ax.set_xticks(range(len(REC))); ax.set_xticklabels(REC, rotation=45, ha="right")
ax.set_yticks(range(3)); ax.set_yticklabels(CL)
for sp in ["top", "right"]: ax.spines[sp].set_visible(True)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("Scaled mean of\nreplicate means", fontsize=5); cb.ax.tick_params(labelsize=4.5)
ax.set_title("Receptor expression in CNV-confirmed malignant cells (stars: vs Tumor Only, Welch t on replicate means)", fontsize=5.5)
fig.savefig(TMP / "Fig6_base.svg"); plt.close(fig)

c = ft.Composer(W, H)
c.place(TMP / "Fig6_base.svg")
c.place(AI / "Fig6.svg", crop=(18, 448, 160, 192), at=(322, 322), width=170)    # original Fig 6F (LIANA neuron -> tumour)
c.save(OUT / "Figure6")
print("saved")
