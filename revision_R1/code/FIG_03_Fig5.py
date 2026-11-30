"""
Revised Figure 5 — culture-associated program changes, patient by patient, across independent models.
  A  Tissue -> explant (PDE) -> gliomasphere (GS) line, 5 LeBlanc donors with all three (R1-2_01)
  B  Jacob GBOs: Tumor -> 2-week organoid per sample unit (3 donors / 4 sub-regions) (R1-1_01)
  C  Decomposition of each patient's Tissue -> PDE change into state-composition and within-state parts (R2-2_01 D)
  D  Matched bulk cohorts: median per-donor change and donors increased / total (R2-6b_01)
Replaces original Fig 5A-D (pooled alluvial plots / cell-level boxplots). Original Fig 5E moves to Fig 7.
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import config as cfg, figtools as ft

warnings.filterwarnings("ignore"); ft.style(6)
OUT = cfg.FIGURES / "_superseded_full_rewrite_composites"; OUT.mkdir(parents=True, exist_ok=True)
IN = 1 / 72; W, H = 510.236, 640
G = ["GEP1", "GEP2", "GEP6", "GEP9"]
fig = plt.figure(figsize=(W * IN, H * IN))
def L(x, y, s): fig.text(x, y, s, fontsize=9, fontweight="bold", va="top")

# ---------------- A
V = pd.read_csv(cfg.RESULTS / "R1-2" / "Tissue_PDE_GS_per_donor_values.csv")
R = pd.read_csv(cfg.RESULTS / "R1-2" / "Tissue_PDE_GS_per_donor_tests.csv")
ARMS = ["Tissue", "PDE", "GS"]; L(0.005, 0.995, "A")
for i, g in enumerate(G):
    ax = fig.add_axes([0.07 + i * 0.235, 0.80, 0.18, 0.15])
    for st in cfg.SUBTYPES6:
        for dn, d in V[(V.state == st) & (V.GEP == g)].groupby("donor"):
            d = d.set_index("arm").reindex(ARMS)
            ax.plot(range(3), d.usage.values, "-o", color=ft.STATE_COL[st], ms=1.8, lw=0.5, alpha=0.85)
    a = V[(V.state == "All") & (V.GEP == g)]
    for dn, d in a.groupby("donor"):
        d = d.set_index("arm").reindex(ARMS); ax.plot(range(3), d.usage.values, "-", color="k", lw=1.0, alpha=0.9)
    r1 = R[(R.state == "All") & (R.GEP == g) & (R.contrast == "Tissue->PDE")].iloc[0]
    r2 = R[(R.state == "All") & (R.GEP == g) & (R.contrast == "PDE->GS")].iloc[0]
    ax.text(0.5, 1.0, f"{int(r1.n_up)}/{int(r1.n_donors)}↑", transform=ax.get_xaxis_transform(), ha="center", fontsize=5)
    ax.text(1.5, 1.0, f"{int(r2.n_up)}/{int(r2.n_donors)}↑", transform=ax.get_xaxis_transform(), ha="center", fontsize=5)
    ax.set_title(ft.GEP_TITLE[g], pad=8); ax.set_xticks(range(3)); ax.set_xticklabels(["Primary\nTissue", "Explant\n(PDE)", "Glioma-\nsphere"])
    ax.set_xlim(-0.3, 2.3)
    if i == 0: ax.set_ylabel("Usage fraction\n(patient mean)")
fig.legend(handles=[Line2D([], [], color="k", lw=1, label="All malignant cells")] +
           [Line2D([], [], color=ft.STATE_COL[s], marker="o", ms=2, lw=0.5, label=s) for s in cfg.SUBTYPES6],
           loc="upper center", bbox_to_anchor=(0.5, 0.748), ncol=7, frameon=False, fontsize=5.5, handlelength=1.5)
fig.text(0.5, 0.975, "Cancer Cell 2022: 5 patients with tissue, explant and gliomasphere line (numbers: patients with an increase)",
         ha="center", fontsize=5.5, color="0.3")

# ---------------- B
pb = pd.read_csv(cfg.RESULTS / "R1-1" / "Jacob_GEP_score_per_unit_timepoint.csv")
main = pd.read_csv(cfg.RESULTS / "R1-1" / "Jacob_Tumor_to_2wk_per_unit.csv")
UC = {"8036": "#1b9e77", "8165C": "#d95f02", "8165PV": "#e6ab02", "8167": "#7570b3"}
L(0.005, 0.715, "B")
for i, g in enumerate(G):
    ax = fig.add_axes([0.07 + i * 0.235, 0.555, 0.18, 0.13])
    for u, c in UC.items():
        d = pb[(pb.unit.astype(str) == u) & pb.tp.isin(["Tumor", "2wk"])].set_index("tp").reindex(["Tumor", "2wk"])
        ax.plot([0, 1], d[g].values, "-o", color=c, ms=2.5, lw=0.8, label=u if i == 0 else None)
        ci = main[(main.unit.astype(str) == u) & (main.feature == g) & (main.cells == "all malignant")].iloc[0]
    m = main[(main.feature == g) & (main.cells == "all malignant")]
    ax.text(0.5, 1.0, f"{int((m.delta > 0).sum())}/4 samples ↑ ({int((m.groupby('donor').delta.mean() > 0).sum())}/3 patients)",
            transform=ax.transAxes, ha="center", fontsize=5)
    ax.set_title(ft.GEP_TITLE[g], pad=8); ax.set_xticks([0, 1]); ax.set_xticklabels(["Tumor", "Organoid\n2 wk"]); ax.set_xlim(-0.4, 1.4)
    if i == 0: ax.set_ylabel("Module score\n(sample mean)")
fig.legend(*fig.axes[-4].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.505), ncol=4,
           frameon=False, fontsize=5.5, title="Cell 2020 tumour sample (8165C/PV = two regions of one patient)", title_fontsize=5.5)

# ---------------- C
D = pd.read_csv(cfg.RESULTS / "R2-2" / "D_decomposition_per_donor.csv")
S = pd.read_csv(cfg.RESULTS / "R2-2" / "D_decomposition_summary.csv", index_col=0)
L(0.005, 0.45, "C")
ax = fig.add_axes([0.07, 0.10, 0.40, 0.30])
for i, g in enumerate(G):
    d = D[D.feature == g]
    for k, (comp, col, lab) in enumerate([("total", "0.6", "Total change"), ("composition", "#9e9ac8", "State composition"),
                                          ("within_state", "#41ab5d", "Within state")]):
        x = i + (k - 1) * 0.26
        ax.bar(x, d[comp].median(), 0.24, color=col, label=lab if i == 0 else None, edgecolor="k", lw=0.4)
        ax.scatter(np.full(len(d), x) + np.random.default_rng(i * 3 + k).uniform(-0.06, 0.06, len(d)), d[comp], s=2, color="k", zorder=3)
        if comp != "total":
            p = S.loc[g, f"p_{comp}"]; ax.text(x, max(d[comp].max(), 0) + 0.015, ft.stars(p), ha="center", fontsize=4.8)
ax.axhline(0, color="k", lw=0.5); ax.set_xticks(range(4)); ax.set_xticklabels([ft.GEP_TITLE[g].replace(": ", "\n") for g in G])
ax.set_ylabel("Δ usage fraction, Derived Organoid − Tissue\n(per patient; bar = median)")
ax.legend(frameon=False, fontsize=5.5, loc="lower left")
ax.set_title("Cancer Cell 2022 (n = 10 patients): composition vs within-state contribution", fontsize=6)

# ---------------- D
B = pd.read_csv(cfg.RESULTS / "R2-6b" / "bulk_matched_paired_tests.csv")
L(0.53, 0.45, "D")
rows = [("Jacob2020 GSE141945 (GBO)", "Tumor->2wk", "Cell 2020 bulk\nTumor → 2 wk (n=11)"),
        ("Jacob2020 GSE141945 (GBO)", "Tumor->12wk", "Cell 2020 bulk\nTumor → 12 wk (n=12)"),
        ("GSE303683 (GBM organoid)", "Tumor->GO", "GSE303683\nTumor → organoid (n=11)"),
        ("HCMI-CMDC brain (3D neurosphere)", "Tissue->Neurosphere", "HCMI\nTissue → neurosphere (n=17)")]
progs = ["GEP1", "GEP2", "GEP6", "GEP9", "NEURON_normal", "GEP6_neuronadj", "GEP9_neuronadj"]
plab = ["GEP1", "GEP2", "GEP6", "GEP9", "Normal\nneuron", "GEP6\n(neuron-adj.)", "GEP9\n(neuron-adj.)"]
M = np.array([[B[(B.cohort == c) & (B.contrast == t) & (B.program == p)].median_delta.iloc[0] for p in progs] for c, t, _ in rows])
ax = fig.add_axes([0.66, 0.13, 0.31, 0.25])
v = np.nanmax(np.abs(M)); im = ax.imshow(M, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
for i, (c, t, _) in enumerate(rows):
    for j, p in enumerate(progs):
        r = B[(B.cohort == c) & (B.contrast == t) & (B.program == p)].iloc[0]
        ax.text(j, i, f"{int(r.n_up)}/{int(r.n_donors)}" + ("*" if r.BH_q_within_cohort_contrast < 0.05 else ""),
                ha="center", va="center", fontsize=4.8, color="white" if abs(M[i, j]) > 0.6 * v else "k")
ax.set_xticks(range(len(progs))); ax.set_xticklabels(plab, rotation=45, ha="right", fontsize=5)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[2] for r in rows], fontsize=5)
for sp in ["top", "right"]: ax.spines[sp].set_visible(True)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.ax.tick_params(labelsize=5)
cb.set_label("median Δ score\n(model − tumour)", fontsize=5)
ax.set_title("Matched bulk cohorts: patients ↑ / total (* BH q<0.05)", fontsize=6)
fig.savefig(OUT / "Figure5.svg"); fig.savefig(OUT / "Figure5.pdf"); fig.savefig(OUT / "Figure5.png", dpi=600)
print("saved")
