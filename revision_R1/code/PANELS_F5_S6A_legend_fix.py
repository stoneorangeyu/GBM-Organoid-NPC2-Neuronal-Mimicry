"""
Supplementary Fig. S6A redrawn at its exact size (168.4 x 163 pt) with the same data and style as the crop of
FIG_04_Fig6.py panel A, but with the y range extended so that the legend no longer overlaps the histograms.
The y label of S6B, which straddled the A/B crop boundary, is not drawn here (FINAL_01 redraws it next to S6B).
Output: figures/panels_AI_final/S6/S6A_CNV_classifier_168x163pt.svg|pdf
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import config as cfg, figtools as ft

warnings.filterwarnings("ignore"); ft.style(6)
R5 = cfg.RESULTS / "R1-5"
COND = ["GBM only", "GBM + CM", "GBM + neurons"]
CC = {"GBM only": "#8c9696", "GBM + CM": "#d9a13b", "GBM + neurons": "#d9544d", "Neurons only": "#4daf4a"}
ann = pd.read_csv(R5 / "coculture_cell_annotations_CNV_vs_original.csv.gz", index_col=0)

c = ft.PtCanvas(168.378, 163); ax = c.ax(32, 18, 120, 105)
top = 0
for k in ["Neurons only"] + COND:
    n, _, _ = ax.hist(ann.loc[ann.condition == k, "p_malignant_cnv"], bins=25, range=(0, 1), alpha=0.55, color=CC[k],
                      label=k.replace("GBM", "Tumor")); top = max(top, n.max())
ax.axvline(0.5, ymax=1.12 / 1.55, color="k", ls="--", lw=0.5); ax.set_xlabel("P(malignant | inferCNV profile)"); ax.set_ylabel("Cells")
ax.set_ylim(0, top * 1.55)                                   # headroom for the legend above the bars
ax.legend(frameon=False, fontsize=5, loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.0, borderaxespad=0.2)
ax.set_title("CNV classifier (CV AUC = 0.99)")
c.save(cfg.FIGURES / "panels_AI_final" / "S6" / "S6A_CNV_classifier_168x163pt")
print("S6A redrawn; y max", top)
