"""
Revised Figure 7 — the GEP9-NPC2 association in primary tumours, with malignant identity / normal-neuron
content addressed in each modality.
  A  Neftel et al. 2019 single-cell (inferCNV-confirmed malignant cells): per-tumour Spearman rho of GEP9 and GEP6 with
     each Neftel state score (Smart-seq2 n=27, 10x n=5 tumours)              [R2-6a_01]
  B  Representative Visium section (original Fig 5E, unchanged)
  C  All GBM-space Visium sections (12 tumours, 97 sections): per-tumour rho of GEP9 / GEP6 with state scores in
     all spots, partialled on a normal-neuron score, neuron-low spots, neuron-low & CNV-high spots   [R1-6_02]
  D  TCGA-GBM: GEP vs deconvolved state fractions, raw Pearson (original Fig 7C) and partial Spearman adjusted for
     purity and normal-neuron score                                           [R1-6_R2-7_01]
Original Fig 7A, 7B and 7D (survival) move to Supplementary Fig S7.
"""
import sys, os, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import config as cfg, figtools as ft

warnings.filterwarnings("ignore"); ft.style(6)
AI = Path(os.environ.get("GBM_AI_SVG", cfg.PROJECT_ROOT / "Manuscript"))
OUT = cfg.FIGURES / "_superseded_full_rewrite_composites"; TMP = cfg.FIGURES / "panels"
IN = 1 / 72; W, H = 510.236, 700
ST = cfg.SUBTYPES6
fig = plt.figure(figsize=(W * IN, H * IN))
def L(x, y, s): fig.text(x / W, 1 - y / H, s, fontsize=9, fontweight="bold", va="top")
def ax_at(x, y, w, h): return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

# A Neftel
T = pd.read_csv(cfg.RESULTS / "R2-6a" / "per_tumour_GEP_state_rho.csv")
R = pd.read_csv(cfg.RESULTS / "R2-6a" / "per_tumour_tests.csv"); R = R[R.subset == "all"]
L(2, 4, "A")
for k, g in enumerate(["GEP9", "GEP6"]):
    ax = ax_at(40 + k * 240, 22, 205, 105)
    for j, st in enumerate(ST):
        for pi, (plat, col) in enumerate([("SmartSeq2", "#4c72b0"), ("10x", "#dd8452")]):
            v = T[T.platform == plat][f"{g}~{st}"]
            ax.scatter(np.full(len(v), j + (pi - 0.5) * 0.25) + np.random.default_rng(j).uniform(-0.05, 0.05, len(v)), v,
                       s=4, color=col, label=plat.replace("SmartSeq2", "Smart-seq2") if j == 0 else None, alpha=0.85)
        v = T[f"{g}~{st}"]; r = R[(R.GEP == g) & (R.state == st)].iloc[0]
        ax.plot([j - 0.3, j + 0.3], [v.median()] * 2, color="k", lw=1)
        ax.text(j, 0.88, f"{int(r.n_positive)}/{int(r.n_tumours)}\n{ft.stars(r.BH_q)}", ha="center", fontsize=4.6,
                transform=ax.get_xaxis_transform())
    ax.axhline(0, color="0.6", lw=0.5); ax.set_xticks(range(6)); ax.set_xticklabels([s + "-like" for s in ST])
    ax.set_ylim(-0.8, 1.05); ax.set_ylabel(f"Per-tumour Spearman ρ\n({g} vs state score)")
    ax.set_title(f"{ft.GEP_TITLE[g]} — Neftel 2019, malignant cells (n = 32 tumours)", fontsize=6)
    if k == 0: ax.legend(frameon=False, fontsize=5, loc="lower left", ncol=2)

# B placeholder (original Fig 5E)
fig.text(410 / W, 1 - 165 / H, "Representative section\n(AT15-BRA-4-FO-A2-S21)", fontsize=5.5, va="top")
# C spatial
S = pd.read_csv(cfg.RESULTS / "R1-6_spatial" / "spatial_per_tumour.csv", index_col=0)
RS = pd.read_csv(cfg.RESULTS / "R1-6_spatial" / "spatial_per_tumour_tests.csv").set_index("test")
MODES = [("all", "All spots", "#4c72b0"), ("partial_neuron", "Partial | neuron score", "#55a868"),
         ("neuron_low", "Neuron-low spots", "#c44e52"), ("neuronlow_cnvhigh", "Neuron-low & CNV-high", "#8172b2")]
L(2, 345, "C")
for k, g in enumerate(["GEP9", "GEP6"]):
    ax = ax_at(40 + k * 240, 362, 205, 105)
    for j, st in enumerate(ST):
        for m, (mode, lab, col) in enumerate(MODES):
            v = S[f"{g}~{st}|{mode}"].dropna(); x = j + (m - 1.5) * 0.18
            ax.scatter(np.full(len(v), x), v, s=2.5, color=col, alpha=0.75, label=lab if j == 0 else None)
            ax.plot([x - 0.07, x + 0.07], [v.median()] * 2, color="k", lw=0.8)
            q = RS.loc[f"{g}~{st}|{mode}", "BH_q"]
            if q < 0.05 and v.median() > 0: ax.text(x, v.max() + 0.03, "*", ha="center", fontsize=5)
    ax.axhline(0, color="0.6", lw=0.5); ax.set_xticks(range(6)); ax.set_xticklabels([s + "-like" for s in ST])
    ax.set_ylabel(f"Per-tumour Spearman ρ\n({g} vs state score)")
    ax.set_title(f"{ft.GEP_TITLE[g]} — Visium, 12 tumours / 97 sections", fontsize=6)
    if k == 0: ax.legend(frameon=False, fontsize=4.8, loc="lower left", ncol=2, handletextpad=0.2, columnspacing=0.6)

# D TCGA
B = pd.read_csv(cfg.RESULTS / "R1-6_R2-7" / "GEP_vs_Neftel_fraction_raw_and_partial.csv")
G = ["GEP1", "GEP2", "GEP6", "GEP9"]; SO = ["MES2", "MES1", "AC", "OPC", "NPC2", "NPC1"]   # original 7C order
L(2, 500, "D")
for k, (col, qcol, ttl) in enumerate([("pearson_r", "pearson_q", "Raw Pearson r (original analysis)"),
                                       ("partial_rho_purity_neuron", "q_purity_neuron", "Partial ρ | purity + normal-neuron score")]):
    ax = ax_at(62 + k * 150, 520, 100, 100)
    M = B.pivot(index="state", columns="GEP", values=col).loc[SO, G]
    Q = B.pivot(index="state", columns="GEP", values=qcol).loc[SO, G]
    im = ax.imshow(M.values, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    for i in range(len(SO)):
        for j in range(len(G)):
            ax.text(j, i, f"{M.values[i, j]:.2f}\n{ft.stars(Q.values[i, j]).replace('ns', '')}", ha="center", va="center",
                    fontsize=4.6, color="white" if abs(M.values[i, j]) > 0.4 else "k")
    ax.set_xticks(range(4)); ax.set_xticklabels([ft.GEP_TITLE[g].replace(": ", "\n(") + ")" for g in G], rotation=90, fontsize=4.8)
    ax.set_yticks(range(len(SO))); ax.set_yticklabels(SO); ax.set_title(ttl, fontsize=5.8)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(True)
    if k == 0: ax.set_ylabel("Reconstructed bulk tumour fractions")
cb = fig.colorbar(im, cax=ax_at(318, 535, 5, 70)); cb.ax.tick_params(labelsize=4.5); cb.set_label("r / ρ", fontsize=5)
fig.text(352 / W, 1 - 522 / H, "TCGA-GBM (n = 151)\nBH-adjusted q:\n* < 0.05, ** < 0.01, *** < 0.001\n\n"
         "GEP9 and GEP6 remain associated\nwith the NPC2 fraction after\nadjustment for tumour purity and\n"
         "a normal-neuron marker score.\n\nSurvival analyses: Supplementary\nFig. S7 (exploratory).", fontsize=5, va="top")
fig.savefig(TMP / "Fig7_base.svg"); plt.close(fig)

c = ft.Composer(W, H)
c.place(TMP / "Fig7_base.svg")
c.place_pdf_region(AI / "Fig5.pdf", crop=(24, 697, 392, 186), at=(14, 160), width=392)   # original Fig 5E (rasterised, 600 dpi)
c.rect(10, 158, 16, 16)                                                         # hide old 'E' letter
c.letter(2, 161, "B")
c.save(OUT / "Figure7")
print("saved")
