"""
Re-drawn supplementary panels for a tighter layout (same data, statistics and style as FIG_04 / FIG_06 / PANELS_F5):
  S2F   per-patient Spearman rho of GEP6 / GEP9 with the NPC2 score, tissue vs organoid   255 x 230 pt
        (same height as the S2E crop so that E and F form one row)
  S6AB  row 1 of Supp. Fig. S6: A CNV classifier, B per-chromosome profile                510 x 160 pt
  S6CD  row 2 of Supp. Fig. S6: C concordance with original calls, D composition          510 x 172 pt
Columns of S6 start at x = 16 (A, C, E) and x = 262 (B, D, F), so the panel letters line up.
Output: figures/panels_AI_final/S2, S6
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import config as cfg, figtools as ft

warnings.filterwarnings("ignore"); ft.style(6)
OUT = cfg.FIGURES / "panels_AI_final"; R2 = cfg.RESULTS / "R2-2"; R5 = cfg.RESULTS / "R1-5"

# ------------------------------------------------------------------ S2F
Hh = pd.read_csv(R2 / "H_per_donor_GEP_state_spearman.csv")
c = ft.PtCanvas(255, 230)
for k, g in enumerate(["GEP6", "GEP9"]):
    ax = c.ax(48 + k * 108, 28, 88, 182)
    d = Hh[(Hh.feature == g) & (Hh.state == "NPC2")].pivot(index="donor", columns="model", values="rho")
    for dn in d.index: ax.plot([0, 1], [d.loc[dn, "Tissue"], d.loc[dn, "PDE"]], color="0.6", lw=0.4)
    ax.scatter(np.zeros(len(d)), d.Tissue, s=6, color=ft.BLUE, zorder=3); ax.scatter(np.ones(len(d)), d.PDE, s=6, color=ft.ORANGE, zorder=3)
    ax.axhline(0, color="0.5", lw=0.5); ax.set_xticks([0, 1]); ax.set_xticklabels(["Tissue", "Organoid"]); ax.set_xlim(-0.4, 1.4)
    ax.set_title(f"{g} vs NPC2 score\n{int((d.Tissue > 0).sum())}/10 → {int((d.PDE > 0).sum())}/10 patients ρ>0", fontsize=5.5)
    if k == 0: ax.set_ylabel("Per-patient Spearman ρ (malignant cells)")
c.save(OUT / "S2" / "S2F_GEP_NPC2_rho_per_patient_255x230pt")

# ------------------------------------------------------------------ S6 rows 1 and 2
COND = ["GBM only", "GBM + CM", "GBM + neurons"]; CL = ["Tumor Only", "Tumor+CM", "Tumor+Neuron"]
CC = {"GBM only": "#8c9696", "GBM + CM": "#d9a13b", "GBM + neurons": "#d9544d", "Neurons only": "#4daf4a"}
ann = pd.read_csv(R5 / "coculture_cell_annotations_CNV_vs_original.csv.gz", index_col=0)
prof = pd.read_csv(R5 / "chromosome_mean_CNV_signal.csv", index_col=0)
comp = pd.read_csv(R5 / "coculture_state_composition_per_replicate.csv")

c = ft.PtCanvas(510.236, 160)
ax = c.ax(48, 18, 186, 105); top = 0                                    # A
for k in ["Neurons only"] + COND:
    n, _, _ = ax.hist(ann.loc[ann.condition == k, "p_malignant_cnv"], bins=25, range=(0, 1), alpha=0.55, color=CC[k],
                      label=k.replace("GBM", "Tumor")); top = max(top, n.max())
ax.axvline(0.5, ymax=1.12 / 1.55, color="k", ls="--", lw=0.5); ax.set_ylim(0, top * 1.55)
ax.set_xlabel("P(malignant | inferCNV profile)"); ax.set_ylabel("Cells")
ax.legend(frameon=False, fontsize=5, loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.0, borderaxespad=0.2)
ax.set_title("CNV classifier (CV AUC = 0.99)")
ax = c.ax(296, 18, 198, 105); x = np.arange(len(prof))                 # B
ax.axhline(0, color="0.6", lw=0.5)
ax.plot(x, prof.iloc[:, 0], "-o", ms=1.8, color="#d9544d", label="Malignant (CNV+)")
ax.plot(x, prof.iloc[:, 1], "-o", ms=1.8, color="#4daf4a", label="Non-malignant (CNV−)")
ax.set_xticks(x); ax.set_xticklabels([s.replace("chr", "") for s in prof.index], fontsize=4.5)
ax.set_xlabel("Chromosome"); ax.set_ylabel("Mean inferCNV signal"); ax.legend(frameon=False, fontsize=5)
ax.set_title("Per-chromosome profile (+7, −10, +19, −18)")
c.save(OUT / "S6" / "S6AB_CNV_classifier_chromosome_profile_510x160pt")

c = ft.PtCanvas(510.236, 172)
ax = c.ax(92, 30, 110, 92)                                              # C
co = ann[ann.condition == "GBM + neurons"]
cm = pd.crosstab(co.orig_call.replace({"malignant": "Malignant", "neuron": "Neuron"}),
                 co.cnv_call.str.split(" ").str[0].replace({"malignant": "CNV+", "non-malignant": "CNV−"}))
cm = cm.reindex(index=["Malignant", "Neuron"], columns=["CNV+", "CNV−"]).fillna(0).astype(int)
ax.imshow(cm.values, cmap="Greys", vmin=0, vmax=cm.values.max() * 1.6, aspect="auto")
for i in range(2):
    for j in range(2): ax.text(j, i, cm.values[i, j], ha="center", va="center", fontsize=6)
ax.set_xticks([0, 1]); ax.set_xticklabels(cm.columns); ax.set_yticks([0, 1]); ax.set_yticklabels(cm.index)
ax.set_xlabel("CNV call"); ax.set_ylabel("Original call"); ax.set_title("Tumor+Neuron wells (κ = 0.78)", fontsize=6)
for sp in ["top", "right"]: ax.spines[sp].set_visible(True)
ax = c.ax(296, 18, 198, 100)                                            # D
cp = comp.set_index(["condition", "replicate"]).loc[COND]; bottom = np.zeros(len(cp))
for st in cfg.SUBTYPES6:
    ax.bar(range(len(cp)), cp[st], bottom=bottom, color=ft.STATE_COL[st], width=0.8, label=st, edgecolor="white", lw=0.3)
    bottom += cp[st].values
ax.set_xticks(range(len(cp))); ax.set_xticklabels([r.split("-")[1] for r in cp.index.get_level_values(1)], fontsize=4.5)
pos = 0
for k, l in zip(COND, CL):
    n = (cp.index.get_level_values(0) == k).sum(); ax.text(pos + n / 2 - 0.5, -0.15, l, ha="center", fontsize=5, transform=ax.get_xaxis_transform()); pos += n
ax.set_xlim(-0.6, len(cp) - 0.4); ax.set_ylabel("Fraction of malignant cells")
ax.legend(frameon=False, fontsize=4.8, bbox_to_anchor=(0.5, -0.22), loc="upper center", ncol=6, handlelength=0.8)
ax.set_title("Neftel state composition per replicate")
c.save(OUT / "S6" / "S6CD_concordance_composition_510x172pt")
print("S2F / S6AB / S6CD saved")
