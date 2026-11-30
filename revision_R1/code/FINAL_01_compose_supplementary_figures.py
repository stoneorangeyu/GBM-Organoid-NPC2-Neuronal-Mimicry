"""
Final Supplementary Figures S1-S8 (vector PDF + 600 dpi PNG) assembled from
  - the exact-size panels in figures/panels_AI_final (PANELS_F1/F3/F4),
  - vector crops of the revision composites in figures/_superseded_full_rewrite_composites (FIG_03, FIG_06),
  - the original supplementary .ai files (Manuscript/Fig4_Supple_1.ai, Fig4_Supple_2.ai, Fig6_Supple_1.ai).
Old 9-pt panel letters inside the crops are removed (PDF redaction) and every panel gets an 8-pt bold letter
(Liberation Sans Bold = Arial metrics), as in the original figures. Layout follows the panel order of the legends:
  S1  original (A, B) - Venn titles in B neutralised            S5  A original S3A, B iHOTT per patient
  S2  page 1: A, B new + C, D original; page 2: E-H              S6  A, B / C, D (rows) CNV + composition, E GEP1/6, F subtype GEP1/6
  S3  A-C gene overlap                                            S7  A, B TCGA partial / Cox, C KM all 16 GEPs
  S4  A Cell 2020 per donor, B matched bulk cohorts              S8  A Neftel 2019, B, C spatial
Also writes Supplementary_Information_Figures_S1-S8.pdf (one figure + legend per page; legends read from the clean
manuscript) and TIFF copies of the main figures.
Output: figures/final/
"""
import os, re, sys
from pathlib import Path
import pymupdf as fitz
import docx
from PIL import Image

REV = Path(__file__).resolve().parent.parent
FIG = REV / "figures"; PAN = FIG / "panels_AI_final"; OLD = FIG / "_superseded_full_rewrite_composites"
ORIG = Path(os.environ.get("GBM_PROJECT_ROOT", REV.parent)) / "Manuscript"
OUT = FIG / "final"; OUT.mkdir(parents=True, exist_ok=True)
MS = REV / "manuscript" / "Manuscript_R1_clean.docx"
FB = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
FR = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
W = 510.236
REDACT = dict(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE, text=fitz.PDF_REDACT_TEXT_REMOVE)


def spans(page):
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                yield s


def load(path, old_letters=True, remove_text=(), remove=None):
    """Open a source PDF/AI; remove old 9-pt bold panel letters and/or given text strings (vector redaction)."""
    d = fitz.open(path); p = d[0]; n = 0
    for s in spans(p):
        t = s["text"].strip(); r = fitz.Rect(s["bbox"])
        hit = old_letters and len(t) == 1 and t.isupper() and "Bold" in s["font"] and s["size"] > 8.5
        hit = hit or (t in remove_text) or bool(remove and remove(t, r))
        if hit:
            cy = (r.y0 + r.y1) / 2; r = fitz.Rect(r.x0 + 0.3, cy - r.height * 0.2, r.x1 - 0.3, cy + r.height * 0.2)
            p.add_redact_annot(r); n += 1
    if n: p.apply_redactions(**REDACT)
    return d


def place(page, src, x, y, clip=None):
    sp = src[0]; clip = fitz.Rect(clip) if clip else sp.rect
    page.show_pdf_page(fitz.Rect(x, y, x + clip.width, y + clip.height), src, 0, clip=clip)
    return clip


def letter(page, L, x, baseline):
    page.insert_text((x, baseline), L, fontsize=8, fontfile=FB, fontname="LSB")


def text_c(page, s, cx, baseline, size=6):
    w = fitz.Font(fontfile=FR).text_length(s, fontsize=size)
    page.insert_text((cx - w / 2, baseline), s, fontsize=size, fontfile=FR, fontname="LSR")


def first_span(path, pred, clip=None):
    d = fitz.open(path)
    for s in spans(d[0]):
        r = fitz.Rect(s["bbox"])
        if pred(s["text"].strip()) and (clip is None or fitz.Rect(clip).contains(fitz.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))): return r
    raise ValueError(path)


figs = {}          # name -> list of (doc) pages

# ------------------------------------------------------------------ S1 (original, neutral Venn titles)
src = ORIG / "Fig4_Supple_1.ai"
OLD_T = {"Hypoxia ∩ Receptor Activation": "GEP1 core ∩ gained receptors",
         "Compensatory ∩ Receptor Activation": "GEP6 core ∩ gained receptors",
         "Niche Loss ∩ Receptor Collapse": "GEP2 core ∩ lost receptors"}
pos = {s["text"].strip(): (fitz.Rect(s["bbox"]), s["origin"]) for s in spans(fitz.open(src)[0]) if s["text"].strip() in OLD_T}
s1 = load(src, old_letters=False, remove_text=tuple(OLD_T))
d = fitz.open(); pg = d.new_page(width=s1[0].rect.width, height=s1[0].rect.height); place(pg, s1, 0, 0)
for o, n in OLD_T.items():
    r, org = pos[o]; text_c(pg, n, (r.x0 + r.x1) / 2, org[1])
figs["S1"] = [d]

# ------------------------------------------------------------------ S2
src2 = ORIG / "Fig4_Supple_2.ai"; S2old = OLD / "SuppFig_S2.pdf"; F5old = OLD / "Figure5.pdf"
d1 = fitz.open(); pg = d1.new_page(width=W, height=989.51)
place(pg, fitz.open(PAN / "S2" / "S2A_all16_violin_401x318pt.pdf"), 16.5, 17.9); letter(pg, "A", 21.21, 20.46)
place(pg, fitz.open(PAN / "S2" / "S2B_all16_within_subtype_426x445pt.pdf"), 17, 348); letter(pg, "B", 21.21, 351.95)
place(pg, fitz.open(src2), 0, 796, clip=(0, 796, W, 989.51))                       # original C, D (with their letters)
d2 = fitz.open(); y0 = 12; hE = 230; y1 = y0 + hE + 10; y2 = y1 + 137 + 8   # row 1: E (crop, title removed) + F (redrawn, same height)
pg = d2.new_page(width=W, height=y2 + 145 + 6)
place(pg, load(F5old, remove=lambda t, r: t.startswith("Cancer Cell 2022 (n = 10 patients)")), 0, y0, clip=(0, 366, 245, 366 + hE))
letter(pg, "E", 3, y0 + 2.6)
place(pg, fitz.open(PAN / "S2" / "S2F_GEP_NPC2_rho_per_patient_255x230pt.pdf"), 255, y0); letter(pg, "F", 258, y0 + 2.6)
place(pg, load(S2old), 0, y1, clip=(0, 145, W, 282)); letter(pg, "G", 3, y1 + 8)
place(pg, load(S2old), 0, y2, clip=(0, 0, W, 145)); letter(pg, "H", 3, y2 + 8)
figs["S2"] = [d1, d2]

# ------------------------------------------------------------------ S3 (gene overlap; crop extended so the matrix labels are complete)
clip3 = fitz.Rect(0, 445, W, 630)
rb = first_span(S2old, lambda t: t == "Original state", clip3); rc = first_span(S2old, lambda t: t.startswith("Per-patient result"), clip3)
# panel C (table): the original header was one text run whose column titles did not sit over the value columns;
# the table text is removed and redrawn with the values centred under their column titles.
tab = [(s["text"].strip(), fitz.Rect(s["bbox"]), s["origin"]) for s in spans(fitz.open(S2old)[0])
       if 344 <= s["bbox"][0] and 465 < s["bbox"][1] < 560 and s["text"].strip()]
src3 = load(S2old, remove=lambda t, r: (344 <= r.x0 and 465 < r.y0 < 560) or t.startswith("Neftel module"))
d = fitz.open(); pg = d.new_page(width=W, height=clip3.height + 4); place(pg, src3, 0, 0, clip=clip3)
dy = -clip3.y0; COLS = (455.0, 488.0)                                   # centres of the 'Original' / 'Overlap-free' columns
fb, fr = fitz.Font(fontfile=FB), fitz.Font(fontfile=FR)
hdr = next(o for t, r, o in tab if t.startswith("Per-patient"))
pg.insert_text((345, hdr[1] + dy), "Per-patient result", fontsize=5.3, fontfile=FB, fontname="LSB")
for cx, t in zip(COLS, ("Original", "Overlap-free")):
    pg.insert_text((cx - fb.text_length(t, fontsize=5.3) / 2, hdr[1] + dy), t, fontsize=5.3, fontfile=FB, fontname="LSB")
pg.draw_line((345, hdr[1] + dy + 3), (507, hdr[1] + dy + 3), width=0.25)
rows = {}
for t, r, o in tab:
    if not t.startswith("Per-patient"): rows.setdefault(round(o[1], 1), []).append((r.x0, t))
for yb, cells in sorted(rows.items()):
    cells.sort(); label, vals = cells[0][1], [c[1] for c in cells[1:]]
    pg.insert_text((345, yb + dy), label, fontsize=5, fontfile=FR, fontname="LSR")
    for cx, v in zip(COLS, vals): pg.insert_text((cx - fr.text_length(v, fontsize=5) / 2, yb + dy), v, fontsize=5, fontfile=FR, fontname="LSR")
pg.draw_line((345, max(rows) + dy + 4), (507, max(rows) + dy + 4), width=0.25)
letter(pg, "A", 3, 9); letter(pg, "B", rb.x0 - 9, 9); letter(pg, "C", rc.x0 - 2, 9)
figs["S3"] = [d]

# ------------------------------------------------------------------ S4
d = fitz.open(); yA = 12; yB = yA + 220 + 14; pg = d.new_page(width=W, height=yB + 225 + 6)
place(pg, fitz.open(PAN / "S4" / "S4A_Cell2020_per_donor_478x220pt.pdf"), 16, yA); letter(pg, "A", 21.21, yA + 2.6)
place(pg, load(F5old), 16, yB, clip=(255, 372, W, 597)); letter(pg, "B", 21.21, yB + 8)
figs["S4"] = [d]

# ------------------------------------------------------------------ S5
src5 = ORIG / "Fig6_Supple_1.ai"      # row 1: the three original violins (panel A), each aligned with a column of panel B
A5 = load(src5, old_letters=False, remove=lambda t, r: t == "A" and r.y0 < 15)
yA, yB = 6, 6 + 112 + 10
d = fitz.open(); pg = d.new_page(width=W, height=yB + 150 + 4)
for (x0, x1), axis_left, col in [((12, 127), 41, 46), ((127, 221), 136, 191), ((221, 316), 231, 346)]:
    place(pg, A5, col - (axis_left - x0), yA, clip=(x0, 10, x1, 122))
letter(pg, "A", 21.21, yA + 8)
place(pg, fitz.open(PAN / "S5" / "S5B_iHOTT_per_patient_478x150pt.pdf"), 16, yB); letter(pg, "B", 21.21, yB + 2.6)
figs["S5"] = [d]

# ------------------------------------------------------------------ S6
P6 = PAN / "S6"; y1 = 6; y2 = y1 + 160 + 4; y3 = y2 + 172 + 8          # columns at x = 16 (A, C, E) and 262 (B, D, F)
d = fitz.open(); pg = d.new_page(width=W, height=y3 + 300 + 6)
place(pg, fitz.open(P6 / "S6AB_CNV_classifier_chromosome_profile_510x160pt.pdf"), 0, y1)
place(pg, fitz.open(P6 / "S6CD_concordance_composition_510x172pt.pdf"), 0, y2)
place(pg, fitz.open(P6 / "S6E_GEP1_GEP6_228x299pt.pdf"), 16, y3)
place(pg, fitz.open(P6 / "S6F_state_GEP1_GEP6_201x300pt.pdf"), 262, y3)
for L, x, y in [("A", 21.21, y1 + 6), ("B", 267.21, y1 + 6), ("C", 21.21, y2 + 6), ("D", 267.21, y2 + 6), ("E", 21.21, y3 + 2.6), ("F", 267.21, y3 + 2.6)]:
    letter(pg, L, x, y)
figs["S6"] = [d]

# ------------------------------------------------------------------ S7
f7 = PAN / "S7" / "S7AB_TCGA_partial_Cox_478x200pt.pdf"
rb = first_span(f7, lambda t: t == "GEP1", (250, 0, 478, 200))
d = fitz.open(); yC = 12 + 200 + 14; pg = d.new_page(width=W, height=yC + 400 + 6)
place(pg, fitz.open(f7), 16, 12); letter(pg, "A", 21.21, 14.6); letter(pg, "B", 16 + rb.x0 - 12, 14.6)
place(pg, fitz.open(PAN / "S7" / "S7C_KM_all16_478x400pt.pdf"), 16, yC); letter(pg, "C", 21.21, yC + 2.6)
figs["S7"] = [d]

# ------------------------------------------------------------------ S8
f8 = PAN / "S8" / "S8BC_spatial_478x165pt.pdf"
rc = first_span(f8, lambda t: t.startswith("Per section"), (330, 0, 478, 30))
yB = 6 + 150 + 14
d = fitz.open(); pg = d.new_page(width=W, height=yB + 165 + 6)
place(pg, load(PAN / "S8" / "S8A_Neftel2019_510x150pt.pdf"), 0, 6); letter(pg, "A", 3, 6 + 9)
xBC = 38.0 - 30.5                         # y axis of B aligned with the y axis of A (A axis at x 38, B axis at 30.5 in its file)
rcl = first_span(f8, lambda t: t.startswith("ρ, neuron-low"), (330, 0, 478, 165))
place(pg, fitz.open(f8), xBC, yB); letter(pg, "B", 3, yB + 2.6); letter(pg, "C", xBC + rcl.x0 - 3, yB + 2.6)
figs["S8"] = [d]

# ------------------------------------------------------------------ write PDF (vector) + 600 dpi PNG per figure
for name, docs in figs.items():
    out = fitz.open()
    for dd in docs: out.insert_pdf(dd)
    out.save(OUT / f"SuppFig_{name}.pdf", garbage=4, deflate=True)
    for i, pg in enumerate(out):
        suf = f"_{i + 1}" if len(out) > 1 else ""
        pg.get_pixmap(dpi=600, alpha=False).save(OUT / f"SuppFig_{name}{suf}.png")
        im = Image.open(OUT / f"SuppFig_{name}{suf}.png"); im.save(OUT / f"SuppFig_{name}{suf}.png", dpi=(600, 600))
print("supplementary figures:", sorted(p.name for p in OUT.glob("SuppFig_*")))

# ------------------------------------------------------------------ main figures: TIFF (LZW, 600 dpi) copies of the exported PNGs
for k in range(1, 8):
    png = OUT / f"Fig{k}.png"
    if png.exists(): Image.open(png).convert("RGB").save(OUT / f"Fig{k}.tif", compression="tiff_lzw", dpi=(600, 600))

# ------------------------------------------------------------------ combined ESM PDF with legends from the clean manuscript
paras = [p.text.strip() for p in docx.Document(MS).paragraphs]
i0 = paras.index("Supplementary Figure Legends"); leg = {}; cur = None
for t in paras[i0 + 1:]:
    if t.startswith("Supplementary Table") or t == "Figures": break
    m = re.match(r"Supplementary Figure (S\d)\.", t)
    if m: cur = m.group(1); leg[cur] = [t]
    elif cur and t: leg[cur].append(t)

def esc(s): return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
def bold_letters(s): return re.sub(r"(^|\s)\(([A-H](?:[-–][A-H])?)\)", r"\1<b>(\2)</b>", esc(s))

esm = fitz.open(); M = 42; PW = 595.28; AH = 841.89
CSS = "* {font-family: sans-serif; font-size: 8pt; line-height: 1.3;} p {margin: 0 0 3pt 0;} h1 {font-size: 11pt; margin: 0 0 8pt 0;}"

def html_height(body, width):
    tmpd = fitz.open(); tp = tmpd.new_page(width=width, height=3000)
    spare, scale = tp.insert_htmlbox(fitz.Rect(0, 0, width, 3000), body, css=CSS, scale_low=1)
    return 3000 - spare

cov = esm.new_page(width=PW, height=AH)
cov.insert_htmlbox(fitz.Rect(M, M, PW - M, AH - M),
    "<h1>Supplementary Information</h1><p><b>Loss of the Native Microenvironment in Glioblastoma Organoids Is Associated with a "
    "Neuronal Program in the NPC2 State</b></p><p>Lei Chen</p><p>&nbsp;</p><p>This file contains Supplementary Figures S1–S8 with their legends. "
    "Supplementary Tables S1–S3 are provided as separate Excel files.</p>", css=CSS)
for name, docs in figs.items():
    pages = [dd for dd in docs]
    for j, dd in enumerate(pages):
        sp = dd[0]; last = j == len(pages) - 1
        body = ("".join(f"<p>{'<b>' + esc(t) + '</b>' if k == 0 else bold_letters(t)}</p>" for k, t in enumerate(leg[name]))
                if last else f"<p><b>{esc(leg[name][0])}</b> (panels A–D; panels E–H on the next page)</p>")
        need = html_height(body, PW - 2 * M) + 4
        ph = max(AH, M + sp.rect.height + 14 + need + M)
        pg = esm.new_page(width=PW, height=ph); x0 = (PW - sp.rect.width) / 2
        pg.show_pdf_page(fitz.Rect(x0, M, x0 + sp.rect.width, M + sp.rect.height), dd, 0)
        pg.insert_htmlbox(fitz.Rect(M, M + sp.rect.height + 14, PW - M, ph - M + 2), body, css=CSS, scale_low=1)
esm.save(OUT / "Supplementary_Information_Figures_S1-S8.pdf", garbage=4, deflate=True)
print("ESM pdf pages:", esm.page_count)
