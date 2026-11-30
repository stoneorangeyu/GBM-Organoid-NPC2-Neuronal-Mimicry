"""
Figure utilities for the revision.

- STYLE: matplotlib rc matching the original figures (Arial, small fonts, open axes).
- Composer: builds a figure SVG (units = pt) by placing rectangular crops of other SVGs
  (original .ai pages converted with `pdftocairo -svg`, or new matplotlib panel SVGs), white-out
  boxes, panel letters and text; then renders PDF / PNG with rsvg-convert.
  IDs inside each embedded SVG are prefixed so glyph/clip definitions never collide.
"""
import re, subprocess, itertools
from pathlib import Path
import matplotlib as mpl

BLUE, ORANGE = "#365ba4", "#f28a30"          # Primary Tissue / Derived model (original palette)
STATE_COL = {"MES1": "#E31A1C", "MES2": "#FB9A99", "AC": "#FF7F00", "OPC": "#6A3D9A", "NPC1": "#1F78B4", "NPC2": "#33A02C"}
GEP_COL = {"GEP1": "#1f77b4", "GEP2": "#8c564b", "GEP6": "#bcbd22", "GEP9": "#7fc8d9"}
GEP_TITLE = {"GEP1": "GEP 1: Hypoxia", "GEP2": "GEP 2: Dev. Signaling", "GEP6": "GEP 6: Neurogenesis", "GEP9": "GEP 9: Synaptic Trans."}

def style(fs=6.5):
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": fs, "axes.titlesize": fs + 0.5, "axes.labelsize": fs, "xtick.labelsize": fs - 0.5,
        "ytick.labelsize": fs - 0.5, "legend.fontsize": fs - 0.5, "axes.linewidth": 0.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
        "lines.linewidth": 0.7, "patch.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none", "pdf.fonttype": 42, "savefig.transparent": False})

def stars(p):
    if p is None or p != p: return "n/a"
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"

_ctr = itertools.count()

def _read_svg(path):
    s = Path(path).read_text(encoding="utf-8")
    m = re.search(r"<svg\b([^>]*)>", s, re.S)
    attrs = m.group(1); body = s[m.end(): s.rfind("</svg>")]
    body = re.sub(r"<c2pa:[^>]*/>", "", body); body = re.sub(r"<c2pa:(\w+)[^>]*>.*?</c2pa:\1>", "", body, flags=re.S)
    vb = re.search(r'viewBox="([^"]+)"', attrs)
    if vb:
        vx, vy, vw, vh = map(float, vb.group(1).replace(",", " ").split())
    else:
        w = float(re.search(r'width="([\d.]+)', attrs).group(1)); h = float(re.search(r'height="([\d.]+)', attrs).group(1))
        vx, vy, vw, vh = 0, 0, w, h
    wpt = re.search(r'width="([\d.]+)(pt|px)?"', attrs)
    scale = 1.0
    if wpt:   # convert viewBox units to pt if width given in pt and differs from viewBox width
        scale = float(wpt.group(1)) / vw if vw else 1.0
    return body, (vx, vy, vw, vh), scale

def _prefix_ids(body, pre):
    ids = set(re.findall(r'\bid="([^"]+)"', body))
    if not ids: return body
    body = re.sub(r'\bid="([^"]+)"', lambda m: f'id="{pre}{m.group(1)}"', body)
    body = re.sub(r'(xlink:href|href)="#([^"]+)"', lambda m: f'{m.group(1)}="#{pre}{m.group(2)}"' if m.group(2) in ids else m.group(0), body)
    body = re.sub(r'url\(#([^)]+)\)', lambda m: f'url(#{pre}{m.group(1)})' if m.group(1) in ids else m.group(0), body)
    return body

class Composer:
    def __init__(self, width_pt, height_pt):
        self.W, self.H = width_pt, height_pt; self.items = []; self.top = []
    def place(self, svg_path, crop=None, at=(0, 0), width=None, height=None):
        """crop=(x,y,w,h) in the source's pt coordinates (None = whole page); placed at `at` (pt) scaled to width/height."""
        body, (vx, vy, vw, vh), sc = _read_svg(svg_path)
        pre = f"c{next(_ctr)}_"; body = _prefix_ids(body, pre)
        if crop is None: crop = (0, 0, vw * sc, vh * sc)
        cx, cy, cw, ch = crop
        if width is None and height is None: width = cw
        if width is None: width = cw * height / ch
        if height is None: height = ch * width / cw
        vb = f"{vx + cx / sc} {vy + cy / sc} {cw / sc} {ch / sc}"
        self.items.append(f'<svg x="{at[0]}" y="{at[1]}" width="{width}" height="{height}" viewBox="{vb}" '
                          f'preserveAspectRatio="none" overflow="hidden">{body}</svg>')
        return width, height
    def place_pdf_region(self, pdf_path, crop, at, width, dpi=600, tmpdir="/tmp"):
        """Rasterise a region of a PDF page (pt coords, origin top-left) with pdftoppm and embed it (for heavy pages)."""
        import base64, tempfile
        cx, cy, cw, ch = crop
        out = Path(tempfile.mkdtemp(dir=tmpdir)) / "crop"
        subprocess.run(["pdftoppm", "-r", str(dpi), "-png", "-singlefile", "-x", str(int(cx * dpi / 72)), "-y", str(int(cy * dpi / 72)),
                        "-W", str(int(cw * dpi / 72)), "-H", str(int(ch * dpi / 72)), str(pdf_path), str(out)], check=True)
        b64 = base64.b64encode(Path(str(out) + ".png").read_bytes()).decode()
        height = ch * width / cw
        self.items.append(f'<image x="{at[0]}" y="{at[1]}" width="{width}" height="{height}" preserveAspectRatio="none" '
                          f'xlink:href="data:image/png;base64,{b64}"/>')
        return width, height
    def rect(self, x, y, w, h, fill="#ffffff"):
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"/>')
    def text(self, x, y, s, size=7, weight="normal", anchor="start", color="#000000", family="Arial, Liberation Sans, sans-serif"):
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.items.append(f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{weight}" '
                          f'text-anchor="{anchor}" fill="{color}">{s}</text>')
    def letter(self, x, y, s, size=9):
        """panel letters are drawn last (on top of everything)"""
        n = len(self.items); self.text(x, y, s, size=size, weight="bold"); self.top.append(self.items.pop(n))
    def save(self, out_stem, dpi=600):
        out_stem = Path(out_stem); out_stem.parent.mkdir(parents=True, exist_ok=True)
        svg = (f'<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" '
               f'xmlns:xlink="http://www.w3.org/1999/xlink" width="{self.W}pt" height="{self.H}pt" '
               f'viewBox="0 0 {self.W} {self.H}"><rect width="100%" height="100%" fill="#ffffff"/>'
               + "".join(self.items) + "".join(self.top) + "</svg>")
        p = out_stem.with_suffix(".svg"); p.write_text(svg, encoding="utf-8")
        subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(out_stem.with_suffix(".pdf")), str(p)], check=True)
        subprocess.run(["rsvg-convert", "-f", "png", "--dpi-x", str(dpi), "--dpi-y", str(dpi),
                        "-o", str(out_stem.with_suffix(".png")), str(p)], check=True)
        return p


# ---------------------------------------------------------------- exact-size panels (fonts/lines as measured in the original .ai files)
FS, FL, FSTAR, LW = 6.0, 5.0, 4.1, 0.25      # labels/ticks/titles, legends/annotations, significance marks, axis lines (pt)

def final_rc(fs=FS):
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": fs, "axes.titlesize": fs, "axes.labelsize": fs, "xtick.labelsize": fs, "ytick.labelsize": fs,
        "legend.fontsize": FL, "legend.title_fontsize": FL, "axes.linewidth": LW, "xtick.major.width": LW,
        "ytick.major.width": LW, "xtick.major.size": 1.5, "ytick.major.size": 1.5, "xtick.major.pad": 1,
        "ytick.major.pad": 1, "axes.labelpad": 1.5, "axes.titlepad": 2.5, "lines.linewidth": 0.5,
        "patch.linewidth": LW, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
        "pdf.fonttype": 42, "savefig.transparent": True, "legend.frameon": False, "legend.handlelength": 1.0,
        "legend.borderaxespad": 0.2, "legend.labelspacing": 0.3})

class PtCanvas:
    """matplotlib figure of an exact physical size in pt (origin top-left); saved without bbox cropping."""
    def __init__(self, w, h):
        import matplotlib.pyplot as plt
        self.plt = plt; self.W, self.H = w, h; self.fig = plt.figure(figsize=(w / 72, h / 72))
    def ax(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / self.W, 1 - (y + h) / self.H, w / self.W, h / self.H], **kw)
    def text(self, x, y, s, **kw):
        self.fig.text(x / self.W, 1 - y / self.H, s, **kw)
    def save(self, path):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        for ext in ["svg", "pdf"]: self.fig.savefig(path.with_suffix("." + ext))
        self.plt.close(self.fig)
