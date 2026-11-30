"""
Supplementary panels for Illustrator: each lettered sub-panel of the revision composites is written as its own
SVG/PDF (vector crop of the composite, Arial text kept editable), plus copies of the standalone analysis figures.
Sources: figures/_superseded_full_rewrite_composites/SuppFig_S2.svg (FIG_06), figures/_superseded_full_rewrite_composites/Figure5.svg (FIG_03, revision version),
         figures/panels/Fig7_base.svg (FIG_05), figures/panels/Fig6_base.svg (FIG_04), figures/_superseded_full_rewrite_composites/SuppFig_S4/S6 (FIG_07),
         figures/R*/ standalone figures.
Output: figures/panels_AI/Supp/<target supplementary figure>_<panel>.svg/pdf
"""
import sys, shutil, subprocess
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg, figtools as ft

F = cfg.FIGURES; OUT = F / "panels_AI" / "Supp"; OUT.mkdir(parents=True, exist_ok=True)
W = 510.236

def crop(src, box, name):
    x, y, w, h = box
    c = ft.Composer(w, h); c.place(src, crop=box, at=(0, 0), width=w)
    svg = OUT / f"{name}.svg"
    body = c  # Composer.save also renders PNG; keep SVG + PDF only
    s = ('<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
         f'width="{w}pt" height="{h}pt" viewBox="0 0 {w} {h}">' + "".join(c.items) + "</svg>")
    svg.write_text(s, encoding="utf-8")
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(OUT / f"{name}.pdf"), str(svg)], check=True)

S2 = F / "_superseded_full_rewrite_composites" / "SuppFig_S2.svg"
crop(S2, (0, 0, W, 145), "S_patient_level_A_all16_GEP_delta_per_patient")
crop(S2, (0, 145, W, 137), "S_patient_level_B_state_fraction_per_patient")
crop(S2, (0, 282, 300, 160), "S_patient_level_C_within_state_heatmap")
crop(S2, (300, 282, W - 300, 160), "S_patient_level_D_GEP_NPC2_rho_per_patient")
crop(S2, (0, 445, W, 150), "S_overlap_A-C_Neftel_GEP_gene_overlap_and_rescoring")

F5 = F / "_superseded_full_rewrite_composites" / "Figure5.svg"          # revision composite (FIG_03)
crop(F5, (0, 352, 270, 288), "S_patient_level_E_decomposition_composition_within_state")
crop(F5, (270, 352, W - 270, 288), "S_bulk_matched_cohorts_heatmap")

F7 = F / "panels" / "Fig7_base.svg"
crop(F7, (0, 0, W, 150), "S_Neftel2019_GEP9_GEP6_state_rho_per_tumour")
crop(F7, (0, 340, W, 160), "S_spatial_A_per_tumour_rho_four_spot_selections")
crop(F7, (0, 495, W, 165), "S_TCGA_A_raw_vs_partial_correlation")

F6 = F / "panels" / "Fig6_base.svg"; H6 = 690
crop(F6, (0, 0, 0.33 * W, 163), "S_coculture_A_CNV_classifier")
crop(F6, (0.33 * W, 0, 0.39 * W, 163), "S_coculture_B_chromosome_profile")
crop(F6, (0.72 * W, 0, 0.28 * W, 163), "S_coculture_C_concordance_original_calls")
crop(F6, (0.60 * W, 163, 0.40 * W, 165), "S_coculture_D_state_composition_per_replicate")

for src, name in [(F / "R1-1" / "R1-1_Jacob_per_donor_trajectories.svg", "S_Jacob_all_timepoints_per_donor"),
                  (F / "R1-6_spatial" / "R1-6_spatial_all_sections.svg", "S_spatial_B_all_sections"),
                  (F / "R2-5" / "R2-5_iHOTT_CNV_GEP_PBMC.svg", "S_iHOTT_per_patient_GEP_and_PBMC_activation"),
                  (F / "R1-6_R2-7" / "R1-6_R2-7_TCGA_partial_and_Cox.svg", "S_TCGA_B_partial_correlation_and_adjusted_Cox")]:
    shutil.copy(src, OUT / f"{name}.svg"); shutil.copy(src.with_suffix(".pdf"), OUT / f"{name}.pdf")
for f in (F / "panels_AI" / "Fig4").glob("SuppFig_*"): shutil.copy(f, OUT / f.name.replace("SuppFig_", "S_patient_level_F_"))
for f in (F / "panels_AI" / "Fig6").glob("SuppFig_*"): shutil.copy(f, OUT / f.name.replace("SuppFig_", "S_coculture_E_"))
for f in (F / "panels_AI" / "Fig7").glob("SuppFig_*"): shutil.copy(f, OUT / f.name.replace("SuppFig_", "S_TCGA_C_"))
print(sorted(p.name for p in OUT.glob("*.pdf")))
