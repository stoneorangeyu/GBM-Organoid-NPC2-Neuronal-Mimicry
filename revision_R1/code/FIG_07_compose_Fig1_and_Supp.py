"""
Fig 1 (schematic text updated) and supplementary figures assembled from original pages + revision outputs.
  Figure1  : Fig1.ai with four text edits in panel A (claims aligned with revised conclusions)
  Figure2  : unchanged (re-exported)
  S1       : original Supplementary Fig S1 with neutral titles in panel B
  S3       : Cell 2020 per-donor trajectories incl. 8 / 24 wk (descriptive)          [R1-1_01]
  S4       : immune co-culture (iHOTT): original Fig 6A-C + per-patient GEPs and PBMC activation   [R2-5_01]
  S5       : spatial transcriptomics, per-section results                            [R1-6_03]
  S6       : TCGA extended: original Fig 7A-B, exploratory survival (Fig 7D) + adjusted Cox   [R1-6_R2-7_01]
(S2 is built by FIG_06_SuppFig_S2.py.)
"""
import sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg, figtools as ft
AI = Path(os.environ.get("GBM_AI_SVG", cfg.PROJECT_ROOT / "Manuscript"))
OUT = cfg.FIGURES / "_superseded_full_rewrite_composites"; F = cfg.FIGURES
BG = "#ecf2f9"

# ---------------- Figure 1
c = ft.Composer(510.236, 453.543); c.place(AI / "Fig1.svg")
c.rect(24, 178, 66, 44, BG)
for i, t in enumerate(["NICHE", "RECONSTITUTION", "(published", "co-cultures)"]):
    c.text(57, 187 + i * 9.5, t, size=7.2, anchor="middle")
c.rect(181, 237.5, 30, 8.5, BG); c.text(196, 244.5, "GEP 9 (trend)", size=5.6, anchor="middle")
c.rect(227, 214, 41, 15, "#ffffff"); c.text(247.5, 220, "candidate", size=5.6, anchor="middle"); c.text(247.5, 227, "receptors", size=5.6, anchor="middle")
c.rect(344, 153, 112, 20, BG)
c.text(400, 161.5, "IN VIVO VALIDATION", size=8, anchor="middle")
c.text(400, 171, "(scRNA-seq, spatial, TCGA)", size=7, anchor="middle")
c.rect(374, 224.5, 64, 9, BG); c.text(406, 231.5, "Survival (exploratory)", size=5.8, anchor="middle")
c.save(OUT / "Figure1")

# ---------------- Figure 2 (unchanged)
c = ft.Composer(510.236, 580.4); c.place(AI / "Fig2.svg"); c.save(OUT / "Figure2")

# ---------------- S1
c = ft.Composer(450.808, 440.558); c.place(AI / "Fig4_Supple_1.svg")
c.rect(38, 289, 96, 9); c.text(86, 296, "GEP 1 Core ∩ Receptors Higher in Organoid", size=5.2, anchor="middle")
c.rect(166, 280, 112, 9); c.text(222, 287, "GEP 6 Core ∩ Receptors Higher in Organoid", size=5.2, anchor="middle")
c.rect(306, 273, 100, 9); c.text(356, 280.5, "GEP 2 Core ∩ Receptors Lower in Organoid", size=5.2, anchor="middle")
c.save(OUT / "SuppFig_S1")

# ---------------- S3 Jacob per donor (all time points)
c = ft.Composer(510.236, 300)
c.letter(2, 12, "A"); c.place(F / "R1-1" / "R1-1_Jacob_per_donor_trajectories.svg", at=(10, 14), width=490)
c.save(OUT / "SuppFig_S3")

# ---------------- S4 iHOTT
c = ft.Composer(510.236, 330)
c.place(AI / "Fig6.svg", crop=(16, 12, 480, 110), at=(10, 4), width=490)          # original Fig 6A-C
c.letter(2, 120, "D"); c.place(F / "R2-5" / "R2-5_iHOTT_CNV_GEP_PBMC.svg", at=(10, 124), width=490)
c.save(OUT / "SuppFig_S4")

# ---------------- S5 spatial per section
c = ft.Composer(510.236, 170)
c.place(F / "R1-6_spatial" / "R1-6_spatial_all_sections.svg", at=(5, 5), width=500)
c.letter(2, 12, "A"); c.letter(178, 12, "B"); c.letter(352, 12, "C")
c.save(OUT / "SuppFig_S5")

# ---------------- S6 TCGA extended
c = ft.Composer(510.236, 600)
c.place(AI / "Fig7.svg", crop=(16, 10, 470, 160), at=(10, 4), width=490)          # original 7A-B
c.place(AI / "Fig7.svg", crop=(130, 178, 370, 222), at=(10, 175), width=360)      # original 7D (KM, nominal P)
c.rect(6, 174, 26, 22); c.letter(10, 190, "C")
c.text(380, 200, "Exploratory: nominal log-rank P shown;", size=5.5); c.text(380, 208, "after BH correction across 16 GEPs", size=5.5)
c.text(380, 216, "no GEP is significant (min q = 0.11;", size=5.5); c.text(380, 224, "see Table S3).", size=5.5)
c.letter(2, 405, "D"); c.place(F / "R1-6_R2-7" / "R1-6_R2-7_TCGA_partial_and_Cox.svg", at=(10, 408), width=490)
c.save(OUT / "SuppFig_S6")
print("done")
