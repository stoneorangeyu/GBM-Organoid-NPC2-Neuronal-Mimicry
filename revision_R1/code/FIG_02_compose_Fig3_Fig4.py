"""
Compose revised Fig 3 and Fig 4: original Illustrator pages (converted with pdftocairo -svg) are kept,
the replaced regions are whited out and the new patient-level panels are placed at the same positions.
Source pages: Manuscript/Fig3.ai, Fig4.ai (PDF-compatible) -> AI_SVG dir.
"""
import sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg, figtools as ft
AI = Path(os.environ.get("GBM_AI_SVG", cfg.PROJECT_ROOT / "Manuscript"))
PAN = cfg.FIGURES / "panels"; OUT = cfg.FIGURES / "_superseded_full_rewrite_composites"

# ---------------- Fig 3 (510.236 x 467.717 pt)
c = ft.Composer(510.236, 467.717)
c.place(AI / "Fig3.svg")
c.rect(0, 262, 510.236, 206)                       # remove old B and C
c.letter(6, 276, "B"); c.letter(203, 276, "C")
c.place(PAN / "Fig3B.svg", at=(8, 270), width=192)
c.place(PAN / "Fig3C.svg", at=(206, 268), width=302)
c.save(OUT / "Figure3")

# ---------------- Fig 4 (510.236 x 858.082 pt)
c = ft.Composer(510.236, 858.082)
c.place(AI / "Fig4.svg")
c.rect(214, 402, 297, 456)                         # remove old E-H
for i, L in enumerate("EFGH"):
    c.letter(222, 418 + i * 113, L)
c.place(PAN / "Fig4EH.svg", at=(226, 404), width=270)
c.save(OUT / "Figure4")
print("done")
