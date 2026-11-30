"""
Re-plot three supplementary panels from their saved result tables so that the SVGs carry live (editable) text
in Arial for Illustrator (the first versions were PDF->SVG conversions with outlined glyphs). Same content as:
  R1-1_01 (Jacob per-donor trajectories)        -> Supp/S_Jacob_all_timepoints_per_donor.svg      (Supp Fig S4A)
  R1-6_R2-7_01 (TCGA raw/partial + adjusted Cox) -> Supp/S_TCGA_B_partial_correlation_and_adjusted_Cox.svg (S7A/B)
  R1-6_03 (spatial, all sections)               -> Supp/S_spatial_B_all_sections.svg              (S8B/C)
Also normalises the font-family of every SVG in figures/panels_AI to Arial.
"""
import sys, re, subprocess
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as cfg

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
R = cfg.RESULTS; OUT = cfg.FIGURES / "panels_AI" / "Supp"
def save(fig, name):
    fig.savefig(OUT / f"{name}.svg"); fig.savefig(OUT / f"{name}.pdf"); plt.close(fig)

# ---------------- Jacob per-donor trajectories
pb = pd.read_csv(R / "R1-1" / "Jacob_GEP_score_per_unit_timepoint.csv", dtype={"unit": str}).set_index(["unit", "tp"])
fr = pd.read_csv(R / "R1-1" / "Jacob_Neftel_fraction_per_unit_timepoint.csv", dtype={"unit": str}).set_index(["unit", "tp"])
COLS = {"8036": "#1b9e77", "8165C": "#d95f02", "8165PV": "#e6ab02", "8167": "#7570b3"}
TP = ["Tumor", "2wk", "8wk", "24wk"]
TT = {"GEP1": "GEP 1: Hypoxia", "GEP2": "GEP 2: Dev. Signaling", "GEP6": "GEP 6: Neurogenesis", "GEP9": "GEP 9: Synaptic Trans."}
fig, axs = plt.subplots(2, 4, figsize=(10, 5))
for j, gep in enumerate(["GEP1", "GEP2", "GEP6", "GEP9"]):
    ax = axs[0, j]
    for u, c in COLS.items():
        s = pb.loc[u, gep].reindex([t for t in TP if (u, t) in pb.index])
        x = [TP.index(t) for t in s.index]
        ax.plot(x, s.values, "-o", color=c, ms=4, label=u); ax.plot(x[:2], s.values[:2], "-", color=c, lw=2.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(TP); ax.set_title(TT[gep])
    if j == 0: ax.set_ylabel("Mean score (all malignant)")
axs[0, 0].legend(frameon=False, fontsize=7)
for j, st in enumerate(["AC", "MES1", "NPC1", "NPC2"]):
    ax = axs[1, j]
    for u, c in COLS.items():
        s = fr.loc[u, st].reindex([t for t in TP if (u, t) in fr.index]); x = [TP.index(t) for t in s.index]
        ax.plot(x, s.values, "-o", color=c, ms=4)
    ax.set_xticks(range(4)); ax.set_xticklabels(TP); ax.set_title(f"{st}-like fraction")
    if j == 0: ax.set_ylabel("Fraction of malignant cells")
fig.suptitle("Cell 2020 organoids per donor (Tumor→2 wk = matched contrast, thick lines; later time points descriptive)", fontsize=9)
fig.tight_layout(); save(fig, "S_Jacob_all_timepoints_per_donor")

# ---------------- TCGA raw / partial + adjusted Cox
xl = pd.ExcelFile(R / "R1-6_R2-7" / "R1-6_R2-7_TCGA_statistics.xlsx")
B = xl.parse("GEP_vs_state_partial"); Cx = xl.parse("survival")
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.6), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
for ax, col, q, ttl in [(axs[0], "pearson_r", "pearson_q", "Pearson r (original Fig 7C)"),
                        (axs[1], "partial_rho_purity_neuron", "q_purity_neuron", "Partial ρ | purity + normal neuron")]:
    hm = B.pivot(index="GEP", columns="state", values=col).reindex(index=[f"GEP{k}" for k in range(1, 17)], columns=cfg.SUBTYPES6)
    qm = B.pivot(index="GEP", columns="state", values=q).reindex_like(hm)
    im = ax.imshow(hm.values, cmap="RdBu_r", vmin=-0.7, vmax=0.7, aspect="auto")
    for i in range(16):
        for j in range(6):
            if qm.values[i, j] < 0.05: ax.text(j, i, "*", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(6)); ax.set_xticklabels(cfg.SUBTYPES6, rotation=45); ax.set_yticks(range(16)); ax.set_yticklabels(hm.index, fontsize=7)
    ax.set_title(ttl, fontsize=8)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(True)
plt.colorbar(im, ax=axs[1], shrink=0.7).set_label("r / ρ")
ax = axs[2]; y = np.arange(len(Cx))
ax.errorbar(Cx.HR_adj, y, xerr=[Cx.HR_adj - Cx.HR_adj_lo, Cx.HR_adj_hi - Cx.HR_adj], fmt="o", ms=3, color="k", ecolor="0.5", capsize=1.5)
for i, r in Cx.iterrows():
    if r.p_adj_BH < 0.05: ax.text(r.HR_adj_hi * 1.02, i, "*", va="center")
ax.axvline(1, color="0.6", lw=0.8); ax.set_yticks(y); ax.set_yticklabels(Cx.GEP, fontsize=7); ax.invert_yaxis()
ax.set_xlabel("HR per SD (adjusted)"); ax.set_title("Cox: age + sex + purity + IDH/G-CIMP", fontsize=8)
fig.tight_layout(); save(fig, "S_TCGA_B_partial_correlation_and_adjusted_Cox")

# ---------------- spatial, all sections
D = R / "R1-6_spatial"
T = pd.read_csv(D / "spatial_per_tumour.csv", index_col=0); S = pd.read_csv(D / "spatial_per_section.csv")
Q = pd.read_csv(D / "spatial_per_tumour_tests.csv").set_index("test")
MODES = [("all", "all spots"), ("partial_neuron", "partial | neuron"), ("neuron_low", "neuron-low"), ("neuronlow_cnvhigh", "neuron-low & CNV-high")]
COL = ["#4c72b0", "#55a868", "#c44e52", "#8172b2"]
fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), gridspec_kw=dict(width_ratios=[1.3, 1.3, 1]))
for ax, gep in zip(axs[:2], ["GEP9", "GEP6"]):
    for j, st in enumerate(cfg.SUBTYPES6):
        for m, ((mode, lab), c) in enumerate(zip(MODES, COL)):
            v = T[f"{gep}~{st}|{mode}"].dropna(); x = j + (m - 1.5) * 0.18
            ax.scatter(np.full(len(v), x), v, s=6, color=c, alpha=0.7, label=lab if j == 0 else None)
            ax.plot([x - 0.07, x + 0.07], [v.median()] * 2, color="k", lw=1)
            if Q.loc[f"{gep}~{st}|{mode}", "BH_q"] < 0.05 and v.median() > 0: ax.text(x, v.max() + 0.03, "*", ha="center", fontsize=7)
    ax.axhline(0, color="0.6", lw=0.8); ax.set_xticks(range(6)); ax.set_xticklabels([s + "-like" for s in cfg.SUBTYPES6], rotation=30)
    ax.set_ylabel(f"Per-tumor Spearman ρ ({gep} vs subtype)"); ax.set_title(f"{TT[gep]} — 12 tumors, 97 sections", fontsize=8.5)
axs[0].legend(frameon=False, fontsize=6.5, loc="upper left")
ax = axs[2]
ax.scatter(S["GEP9~NPC2|all"], S["GEP9~NPC2|neuronlow_cnvhigh"], s=10, color="0.3")
ax.axhline(0, color="0.6", lw=0.8); ax.axvline(0, color="0.6", lw=0.8); ax.plot([-0.5, 1], [-0.5, 1], ls="--", color="0.7", lw=0.8)
ax.set_xlabel("ρ(GEP9, NPC2), all spots"); ax.set_ylabel("ρ, neuron-low & CNV-high spots"); ax.set_title("Per section (n = 97)", fontsize=8.5)
fig.tight_layout(); save(fig, "S_spatial_B_all_sections")

# ---------------- normalise font-family in all SVGs to Arial (Illustrator picks the first listed family)
n = 0
for f in (cfg.FIGURES / "panels_AI").rglob("*.svg"):
    t = f.read_text(encoding="utf-8")
    t2 = re.sub(r"font-family:\s*[^;\"]+", "font-family: Arial", t)
    t2 = re.sub(r'font-family="[^"]*"', 'font-family="Arial"', t2)
    if t2 != t: f.write_text(t2, encoding="utf-8"); n += 1
print("re-plotted 3 panels; font-family normalised in", n, "SVG files")
