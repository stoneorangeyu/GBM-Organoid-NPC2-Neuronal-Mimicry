"""
Supplementary Fig. S2 (revised) — discovery cohort, per-patient detail (replaces cell-level S2A-D).
  A  Per-patient change of all 16 GEPs (Derived Organoid − Tissue), paired Wilcoxon + BH (n = 10)
  B  Neftel state fractions per patient
  C  Within-state change of GEP1/2/6/9 per patient (median Δ; n patients; BH)
  D  Per-patient Spearman ρ between GEP6 / GEP9 usage and the NPC2 score, tissue vs derived organoid
  E  Overlap of Neftel meta-modules with GEP6/GEP9 top-50 genes and re-scoring without the overlapping genes
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import config as cfg, figtools as ft
from scipy.stats import spearmanr

warnings.filterwarnings("ignore"); ft.style(6)
R = cfg.RESULTS / "R2-2"; R4 = cfg.RESULTS / "R1-4"; OUT = cfg.FIGURES / "_superseded_full_rewrite_composites"
IN = 1 / 72; W, H = 510.236, 640
fig = plt.figure(figsize=(W * IN, H * IN))
def L(x, y, s): fig.text(x / W, 1 - y / H, s, fontsize=9, fontweight="bold", va="top")
def ax_at(x, y, w, h): return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

A = pd.read_csv(R / "A_per_donor_GEP_usage.csv", header=[0, 1], index_col=0)
xl = pd.ExcelFile(R / "R2-2_LeBlanc_per_patient_statistics.xlsx")
tA = xl.parse("A_GEP_per_donor"); tB = xl.parse("B_state_fraction"); tC = xl.parse("C_within_state")
GEPS = [f"GEP{i}" for i in range(1, 17)]
# A
L(2, 4, "A"); ax = ax_at(40, 18, 450, 100)
for i, g in enumerate(GEPS):
    d = A[(g, "PDE")] - A[(g, "Tissue")]
    ax.scatter(np.full(len(d), i) + np.linspace(-0.2, 0.2, len(d)), d, s=4, color=ft.ORANGE, edgecolors="k", linewidths=0.2)
    ax.plot([i - 0.3, i + 0.3], [d.median()] * 2, color="k", lw=0.8)
    q = tA.set_index("feature").loc[g, "BH_q"]; nu = tA.set_index("feature").loc[g, "n_up"]
    ax.text(i, 1.0, f"{int(nu)}/10\n{ft.stars(q)}", ha="center", fontsize=4.6, transform=ax.get_xaxis_transform())
ax.axhline(0, color="0.5", lw=0.5); ax.set_xticks(range(16)); ax.set_xticklabels([g.replace("GEP", "GEP ") for g in GEPS], rotation=45, ha="right")
ax.set_ylabel("Δ usage fraction per patient\n(Derived Organoid − Tissue)"); ax.set_ylim(top=ax.get_ylim()[1] * 1.25)
# B
F = pd.read_csv(R / "B_per_donor_state_fraction.csv", index_col=[0, 1])
L(2, 150, "B")
for j, st in enumerate(cfg.SUBTYPES6):
    ax = ax_at(40 + j * 76, 168, 58, 85)
    t = F[st].unstack()
    for dn in t.index: ax.plot([0, 1], [t.loc[dn, "Tissue"], t.loc[dn, "PDE"]], color="0.6", lw=0.4)
    ax.scatter(np.zeros(len(t)), t.Tissue, s=4, color=ft.BLUE, zorder=3); ax.scatter(np.ones(len(t)), t.PDE, s=4, color=ft.ORANGE, zorder=3)
    q = tB.set_index("feature").loc[st, "BH_q"]; nu = tB.set_index("feature").loc[st, "n_up"]
    ax.set_title(f"{st}-like\n{int(nu)}/10↑, q={q:.2g}", fontsize=5.5); ax.set_xticks([0, 1]); ax.set_xticklabels(["Tissue", "Organoid"], fontsize=5)
    ax.set_xlim(-0.4, 1.4)
    if j == 0: ax.set_ylabel("Fraction of malignant cells")
# C within-state heatmap (16 GEPs x 6 states? keep 4 key)
L(2, 285, "C"); ax = ax_at(80, 300, 150, 110)
key = tC[tC.feature.isin(["GEP1", "GEP2", "GEP6", "GEP9"])]
M = key.pivot(index="feature", columns="state", values="median_delta").reindex(index=["GEP1", "GEP2", "GEP6", "GEP9"], columns=cfg.SUBTYPES6)
N = key.pivot(index="feature", columns="state", values="n_patients").reindex_like(M)
WT = pd.read_csv(R / "Fig4_right_within_state_tests.csv")
Q = WT.pivot(index="GEP", columns="state", values="q_within_GEP").reindex(index=M.index, columns=M.columns)
v = np.nanmax(np.abs(M.values)); im = ax.imshow(M.values, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
for i in range(4):
    for j in range(6):
        ax.text(j, i, f"{M.values[i, j]:+.3f}\n{ft.stars(Q.values[i, j]) if N.values[i, j] >= 5 else 'n<5'}\nn={int(N.values[i, j])}",
                ha="center", va="center", fontsize=4.2, color="white" if abs(M.values[i, j]) > 0.6 * v else "k")
ax.set_xticks(range(6)); ax.set_xticklabels([s + "-like" for s in cfg.SUBTYPES6], rotation=45, ha="right")
ax.set_yticks(range(4)); ax.set_yticklabels([ft.GEP_TITLE[g] for g in M.index])
for sp in ["top", "right"]: ax.spines[sp].set_visible(True)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02); cb.set_label("median Δ usage", fontsize=5); cb.ax.tick_params(labelsize=4.5)
ax.set_title("Within-state change (per patient; paired Wilcoxon, BH within GEP)", fontsize=5.8)
# D per-donor rho
Hh = pd.read_csv(R / "H_per_donor_GEP_state_spearman.csv")
L(300, 285, "D")
for k, g in enumerate(["GEP6", "GEP9"]):
    ax = ax_at(330 + k * 95, 305, 75, 100)
    d = Hh[(Hh.feature == g) & (Hh.state == "NPC2")].pivot(index="donor", columns="model", values="rho")
    for dn in d.index: ax.plot([0, 1], [d.loc[dn, "Tissue"], d.loc[dn, "PDE"]], color="0.6", lw=0.4)
    ax.scatter(np.zeros(len(d)), d.Tissue, s=5, color=ft.BLUE, zorder=3); ax.scatter(np.ones(len(d)), d.PDE, s=5, color=ft.ORANGE, zorder=3)
    ax.axhline(0, color="0.5", lw=0.5); ax.set_xticks([0, 1]); ax.set_xticklabels(["Tissue", "Organoid"]); ax.set_xlim(-0.4, 1.4)
    ax.set_title(f"{g} vs NPC2 score\n{int((d.Tissue > 0).sum())}/10 → {int((d.PDE > 0).sum())}/10 patients ρ>0", fontsize=5.5)
    if k == 0: ax.set_ylabel("Per-patient Spearman ρ\n(malignant cells)")
# E R1-4
ov = pd.read_csv(R4 / "overlap_Neftel_vs_GEP6_GEP9_top50.csv")
cm = pd.read_csv(R4 / "confusion_original_vs_overlap_free.csv", index_col=0)
res = pd.read_csv(R4 / "per_donor_NPC2_analyses_original_vs_overlap_free.csv")
L(2, 450, "E")
ax = ax_at(40, 470, 120, 110)
x = np.arange(len(ov)); ax.bar(x - 0.2, ov.overlap_GEP6, 0.4, color=ft.GEP_COL["GEP6"], label="GEP6 top-50", edgecolor="k", lw=0.3)
ax.bar(x + 0.2, ov.overlap_GEP9, 0.4, color=ft.GEP_COL["GEP9"], label="GEP9 top-50", edgecolor="k", lw=0.3)
ax.set_xticks(x); ax.set_xticklabels(ov.state); ax.set_ylabel("Shared genes (of ~50 per module)"); ax.set_ylim(0, 6)
ax.legend(frameon=False, fontsize=5); ax.set_title("Neftel module ∩ GEP genes", fontsize=6)
ax = ax_at(195, 470, 110, 110)
cmn = cm.div(cm.sum(1), axis=0).reindex(index=cfg.SUBTYPES6, columns=cfg.SUBTYPES6)
ax.imshow(cmn.values, cmap="Blues", vmin=0, vmax=1)
for i in range(6):
    for j in range(6): ax.text(j, i, f"{cmn.values[i, j]:.2f}", ha="center", va="center", fontsize=4.2, color="white" if cmn.values[i, j] > 0.5 else "k")
ax.set_xticks(range(6)); ax.set_xticklabels(cfg.SUBTYPES6, rotation=45); ax.set_yticks(range(6)); ax.set_yticklabels(cfg.SUBTYPES6)
ax.set_xlabel("State, overlapping genes removed"); ax.set_ylabel("Original state"); ax.set_title("Re-assignment (κ = 0.92)", fontsize=6)
for sp in ["top", "right"]: ax.spines[sp].set_visible(True)
ax = ax_at(345, 470, 150, 110); ax.axis("off")
rows = [("NPC2 fraction ↑ (Organoid vs Tissue)", "NPC2 fraction PDE-Tissue"),
        ("ρ(GEP9, NPC2) > 0 in organoids", "rho(GEP9, NPC2 score) in PDE"),
        ("ρ(GEP9, NPC2) > 0 in tissue", "rho(GEP9, NPC2 score) in Tissue"),
        ("NPC2 = top GEP9 state (organoids)", "donors where NPC2 has highest GEP9 (PDE)"),
        ("Within-NPC2 GEP9 ↑", "within-NPC2 GEP9 PDE-Tissue")]
ax.text(0, 1.0, "Per-patient result      original   overlap-free", fontsize=5.3, fontweight="bold", va="top")
for i, (lab, key_) in enumerate(rows):
    o = res[(res.labels == "state_orig") & (res.analysis == key_)].iloc[0]
    n = res[(res.labels == "state_noGEP69") & (res.analysis == key_)].iloc[0]
    ax.text(0, 0.86 - i * 0.15, lab, fontsize=5, va="top")
    ax.text(0.68, 0.86 - i * 0.15, f"{int(o.n_up)}/{int(o.n)}", fontsize=5, va="top")
    ax.text(0.88, 0.86 - i * 0.15, f"{int(n.n_up)}/{int(n.n)}", fontsize=5, va="top")
fig.savefig(OUT / "SuppFig_S2.svg"); fig.savefig(OUT / "SuppFig_S2.pdf"); fig.savefig(OUT / "SuppFig_S2.png", dpi=600)
print("saved")
