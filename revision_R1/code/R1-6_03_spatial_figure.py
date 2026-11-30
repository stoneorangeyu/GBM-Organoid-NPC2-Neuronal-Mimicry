"""
Figure for the all-section spatial analysis (output of R1-6_02_spatial_all_sections.py).
Panel A: per-tumour rho(GEP9, state) under the four spot selections (12 tumours).
Panel B: same for GEP6.
Panel C: per-section rho(GEP9, NPC2), all spots vs neuron-low & CNV-high spots.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import config as cfg

cfg.set_style()
D = cfg.RESULTS / "R1-6_spatial"; FIG = cfg.FIGURES / "R1-6_spatial"; FIG.mkdir(parents=True, exist_ok=True)
T = pd.read_csv(D / "spatial_per_tumour.csv", index_col=0)
S = pd.read_csv(D / "spatial_per_section.csv")
R = pd.read_csv(D / "spatial_per_tumour_tests.csv").set_index("test")
MODES = [("all", "all spots"), ("partial_neuron", "partial | neuron"), ("neuron_low", "neuron-low"),
         ("neuronlow_cnvhigh", "neuron-low & CNV-high")]
COL = ["#4c72b0", "#55a868", "#c44e52", "#8172b2"]
fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), gridspec_kw=dict(width_ratios=[1.3, 1.3, 1]))
for ax, gep in zip(axs[:2], ["GEP9", "GEP6"]):
    for j, st in enumerate(cfg.SUBTYPES6):
        for m, ((mode, lab), c) in enumerate(zip(MODES, COL)):
            v = T[f"{gep}~{st}|{mode}"].dropna(); x = j + (m - 1.5) * 0.18
            ax.scatter(np.full(len(v), x), v, s=6, color=c, alpha=0.7, label=lab if j == 0 else None)
            ax.plot([x - 0.07, x + 0.07], [v.median()] * 2, color="k", lw=1)
            if R.loc[f"{gep}~{st}|{mode}", "BH_q"] < 0.05 and v.median() > 0:
                ax.text(x, v.max() + 0.03, "*", ha="center", fontsize=7)
    ax.axhline(0, color="0.6", lw=0.8); ax.set_xticks(range(6)); ax.set_xticklabels([s + "-like" for s in cfg.SUBTYPES6], rotation=30)
    ax.set_ylabel(f"per-tumour Spearman ρ ({gep} vs state)"); ax.set_title(f"{cfg.GEP_LABELS[int(gep[3:])]} — 12 tumours, 97 sections")
axs[0].legend(frameon=False, fontsize=6.5, loc="upper left")
ax = axs[2]
ax.scatter(S["GEP9~NPC2|all"], S["GEP9~NPC2|neuronlow_cnvhigh"], s=10, color="0.3")
ax.axhline(0, color="0.6", lw=0.8); ax.axvline(0, color="0.6", lw=0.8)
ax.plot([-0.5, 1], [-0.5, 1], ls="--", color="0.7", lw=0.8)
ax.set_xlabel("ρ(GEP9, NPC2), all spots"); ax.set_ylabel("ρ, neuron-low & CNV-high spots")
ax.set_title("Per section (n=97)")
fig.tight_layout()
fig.savefig(FIG / "R1-6_spatial_all_sections.pdf"); fig.savefig(FIG / "R1-6_spatial_all_sections.png", dpi=300)
print("saved")
