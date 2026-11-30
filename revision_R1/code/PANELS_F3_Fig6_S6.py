"""
EXACT-SIZE panels for Fig 6D/E/G/H and Supp Fig S6E/F (same content/statistics as PANELS_03_Fig6.py),
at the physical size and font sizes measured in Fig6.ai / Fig6_Supple_1.ai (6 pt labels, 5 pt legends, 0.25 pt axes).
Dot plots are drawn directly (same quantities as scanpy dotplot: mean expression scaled 0-1 per gene, % cells > 0).
Placement (top-left, pt): Fig6 D 217 x 292 at (19.4, 132.8); E 202 x 298 at (259.4, 132.1);
                          G 73 x 214 at (186.5, 451.3); H 193 x 222 at (278.3, 451.6)
                          S6E (orig S3B) 228 x 299 at (23.5, 131.4); S6F (orig S3D) 201 x 300 at (261.3, 137.3) in Fig6_Supple_1.ai
Output: figures/panels_AI_final/Fig6/*, figures/panels_AI_final/S6/*
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, scanpy as sc, seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import ttest_ind
import config as cfg, figtools as ft

warnings.filterwarnings("ignore"); ft.final_rc(fs=6.0)
OUT = cfg.FIGURES / "panels_AI_final"; R5 = cfg.RESULTS / "R1-5"; D = cfg.DATA / "NeuronTumor_Coculture"
CMAP = {"GBM only": "Tumor Only", "GBM + CM": "Tumor+CM", "GBM + neurons": "Tumor+Neuron"}
CO = ["Tumor Only", "Tumor+CM", "Tumor+Neuron"]; XL = ["Tumor\nOnly", "Tumor\n+ CM", "Tumor\n+ Neuron"]
ST = cfg.SUBTYPES6
REC_G = ["PTPRZ1", "LDLR", "PTPRA", "NCL", "APLP2", "GPC1", "KCNQ1", "BEX3", "KCNQ5", "SCN2B", "PDE1C", "ITGAM", "HMMR", "CD63", "GRM4"]
REC_H = ["PTPRZ1", "PTPRA", "GPC1", "APLP2", "GRM4", "KCNQ1", "KCNQ5", "PDE1C", "HMMR", "LDLR", "NCL"]
def stars(p): return "ns" if (p != p or p >= 0.05) else ("***" if p < 0.001 else "**" if p < 0.01 else "*")

a = sc.read_mtx(D / "GSM8918958_matrix.mtx.gz").T
a.obs_names = pd.read_csv(D / "GSM8918958_barcodes.tsv.gz", header=None)[0].values
a.var_names = pd.read_csv(D / "GSM8918958_features.tsv.gz", header=None, sep="\t")[1].str.upper().values; a.var_names_make_unique()
ann = pd.read_csv(R5 / "coculture_cell_annotations_CNV_vs_original.csv.gz", index_col=0)
a = a[ann.index].copy(); a.obs = ann; sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
m = a[a.obs.cnv_call.str.startswith("malignant") & a.obs.condition.isin(CMAP)].copy(); del a
raw = pd.read_excel(cfg.NEFTEL_MMC2, header=None)
hdr = next(i for i in range(10) if raw.iloc[i].astype(str).str.contains("MES1|NPC2").any())
nef = raw.iloc[hdr + 1:].copy(); nef.columns = raw.iloc[hdr].astype(str).str.strip()
for st in ST:
    sc.tl.score_genes(m, [g for g in nef[st].dropna().astype(str).str.upper() if g in m.var_names], score_name=f"S_{st}", random_state=0)
m.obs["Subtype"] = m.obs[[f"S_{s}" for s in ST]].idxmax(1).str[2:]
m.obs["Condition"] = pd.Categorical(m.obs.condition.map(CMAP), CO, ordered=True); o = m.obs
cnt_tab = pd.crosstab([o.Condition, o.replicate], o.Subtype).reindex(columns=ST, fill_value=0)
cnt_tab["All"] = cnt_tab.sum(1)
tot = pd.crosstab(o.Condition, o.Subtype).reindex(columns=ST, fill_value=0); tot["All"] = tot.sum(1)
tot.index = pd.MultiIndex.from_tuples([(c_, "all replicates") for c_ in tot.index], names=cnt_tab.index.names)
pd.concat([cnt_tab, tot]).sort_index(level=0, sort_remaining=False).to_csv(R5 / "Fig6E_cells_per_condition_replicate_subtype.csv")

PAL = {1: sns.color_palette("Greys", 3), 2: sns.color_palette("mako", 3), 6: sns.color_palette("viridis", 3), 9: sns.color_palette("flare", 3)}
TT = {1: "GEP1: Hypoxia", 2: "GEP2: Dev. Signaling", 6: "GEP6: Neurogenesis", 9: "GEP9: Synaptic Trans."}

def triplet(c, x, w, g):
    """violin (+replicate means, Welch on replicates) / ECDF / % responsive bars, one GEP, stacked as in original Fig 6D"""
    col = f"GEP{g}"; d = o[["Condition", "replicate", col]].dropna(); pal = PAL[g]
    rep = d.groupby(["Condition", "replicate"], observed=True)[col].mean().reset_index()
    thr = np.percentile(d[d.Condition == "Tumor Only"][col], 90); d["resp"] = d[col] > thr
    rr = d.groupby(["Condition", "replicate"], observed=True).resp.mean().mul(100).reset_index()
    ax = c.ax(x, 14, w, 74)
    for i, cn in enumerate(CO):
        v = d[d.Condition == cn][col].values
        vp = ax.violinplot(v, positions=[i], widths=0.8, showextrema=False)
        for b in vp["bodies"]: b.set_facecolor(pal[i]); b.set_edgecolor("k"); b.set_linewidth(ft.LW); b.set_alpha(0.9)
        q1, q2, q3 = np.percentile(v, [25, 50, 75])
        for qq, ls in [(q1, (0, (2, 1))), (q2, "-"), (q3, (0, (2, 1)))]: ax.plot([i - 0.2, i + 0.2], [qq, qq], color="k", lw=0.4, ls=ls)
        y = rep[rep.Condition == cn][col]
        ax.scatter(np.full(len(y), i) + np.linspace(-0.12, 0.12, len(y)), y, s=4, color="white", edgecolors="k", linewidths=0.3, zorder=5)
    ymax = d[col].max(); yr = ymax - d[col].min(); step = 0.2 * yr
    for k, cn in enumerate(CO[1:], start=1):
        p = ttest_ind(rep[rep.Condition == cn][col], rep[rep.Condition == "Tumor Only"][col], equal_var=False).pvalue
        by = ymax + 0.05 * yr + (k - 1) * step
        ax.plot([0, 0, k, k], [by - 0.03 * yr, by, by, by - 0.03 * yr], lw=ft.LW, color="k")
        ax.text(k / 2, by, f"{stars(p)} (P = {p:.2g})", ha="center", va="bottom", fontsize=ft.FL)
    ax.set_ylim(top=ymax + 2.3 * step); ax.set_xticks(range(3)); ax.set_xticklabels(XL); ax.set_title(TT[g], pad=2)
    ax.set_ylabel(f"GEP{g} Score")
    ax = c.ax(x, 112, w, 62)
    for i, cn in enumerate(CO):
        v = np.sort(d[d.Condition == cn][col].values); ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=pal[i], lw=0.8, label=cn)
    ax.set_xlabel(f"GEP {g} Score"); ax.set_ylabel("Proportion of Cells"); ax.legend(loc="lower right", title="Condition", fontsize=ft.FL)
    ax = c.ax(x, 194, w, 66)
    mr = rr.groupby("Condition", observed=True).resp.mean().reindex(CO)
    ax.bar(range(3), mr.values, color=pal, edgecolor="k", linewidth=ft.LW, width=0.7)
    for i, cn in enumerate(CO):
        y = rr[rr.Condition == cn].resp
        ax.scatter(np.full(len(y), i) + np.linspace(-0.13, 0.13, len(y)), y, s=4, color="white", edgecolors="k", linewidths=0.3, zorder=5)
        ax.text(i, rr.resp.max() * 1.04, f"{mr[cn]:.1f}%", ha="center", fontsize=ft.FL)
    ax.set_ylim(0, rr.resp.max() * 1.2); ax.set_xticks(range(3)); ax.set_xticklabels(XL)
    ax.set_ylabel(f"% Highly Responsive Cells\n(Score > {thr:.2f}; per replicate)")

def state_boxes(c, gs, W):
    pal = {"Tumor Only": "#95a5a6", "Tumor+CM": "#f39c12", "Tumor+Neuron": "#e74c3c"}
    n_cells = o.groupby(["Subtype", "Condition", "replicate"], observed=True).size()
    for k, g in enumerate(gs):
        ax = c.ax(26, 30 + k * 136, W - 30, 100); col = f"GEP{g}"
        for s_i, st in enumerate(ST):
            for c_i, cn in enumerate(CO):
                v = o[(o.Subtype == st) & (o.Condition == cn)][col].values
                if len(v):
                    bp = ax.boxplot(v, positions=[s_i + (c_i - 1) * 0.27], widths=0.24, patch_artist=True, showfliers=False,
                                    medianprops=dict(color="k", lw=0.4), whiskerprops=dict(lw=ft.LW), capprops=dict(lw=ft.LW), boxprops=dict(lw=ft.LW))
                    bp["boxes"][0].set_facecolor(pal[cn])
        rep = o.groupby(["Subtype", "Condition", "replicate"], observed=True)[col].mean()[n_cells >= 5].reset_index()
        for s_i, st in enumerate(ST):
            for c_i, cn in enumerate(CO):
                y = rep[(rep.Subtype == st) & (rep.Condition == cn)][col]
                ax.scatter(np.full(len(y), s_i + (c_i - 1) * 0.27), y, s=1.5, color="k", zorder=6, linewidths=0)
        ytop = ax.get_ylim()[1]
        # cell numbers per subtype/condition: Supplementary Table S3 (not printed on the panel)
        ax.set_ylim(top=ytop * 1.06); ax.set_xticks(range(6)); ax.set_xticklabels(ST); ax.set_ylabel("Module Score")
        ax.set_title(TT[g], loc="left", pad=2)
        if k == 0:
            c.fig.legend(handles=[Patch(facecolor=pal[cn], edgecolor="k", lw=ft.LW, label=cn) for cn in CO],
                         loc="upper right", bbox_to_anchor=(1.0, 1.0), ncol=3, handleheight=0.7, columnspacing=0.6)

def dot_table(X, groups, genes):
    mean = X.groupby(groups, observed=True)[genes].mean(); frac = (X[genes] > 0).groupby(X[groups], observed=True).mean()
    sc_ = (mean - mean.min()) / (mean.max() - mean.min() + 1e-9)
    return sc_, frac

def size_cbar_legend(c, x, y, fr_levels, smax, w=40):
    c.text(x + w / 2, y, "Fraction of cells\nin group (%)", ha="center", va="top", fontsize=ft.FL, multialignment="center")
    lx = c.ax(x, y + 12, w, 7); lx.axis("off")
    for i_, f in enumerate(fr_levels): lx.scatter(i_, 0, s=f * smax + 0.3, color="0.6", edgecolors="k", linewidths=ft.LW, clip_on=False)
    lx.set_xlim(-0.5, len(fr_levels) - 0.5); lx.set_ylim(-1, 1)
    for i_, f in enumerate(fr_levels): c.text(x + w * (i_ + 0.5) / len(fr_levels), y + 20, f"{int(f * 100)}", ha="center", va="top", fontsize=ft.FL)
    c.text(x + w / 2, y + 28, "Mean expression\nin group", ha="center", va="top", fontsize=ft.FL, multialignment="center")
    cx = c.ax(x + 2, y + 41, w - 4, 3.5)
    cb = plt.colorbar(plt.cm.ScalarMappable(cmap="Reds", norm=plt.Normalize(0, 1)), cax=cx, orientation="horizontal")
    cb.set_ticks([0, 0.5, 1]); cb.ax.tick_params(labelsize=ft.FL, width=ft.LW, length=1.5, pad=1); cb.outline.set_linewidth(ft.LW)

# ---------------------------------------------------------------- Fig 6D (GEP2, GEP9) and S6E (GEP1, GEP6)
c = ft.PtCanvas(217, 292); triplet(c, 26, 80, 2); triplet(c, 134, 80, 9); c.save(OUT / "Fig6" / "Fig6D_GEP2_GEP9_217x292pt")
c = ft.PtCanvas(228, 299); triplet(c, 28, 84, 1); triplet(c, 141, 84, 6); c.save(OUT / "S6" / "S6E_GEP1_GEP6_228x299pt")
# ---------------------------------------------------------------- Fig 6E (GEP2, GEP9) and S6F (GEP1, GEP6)
c = ft.PtCanvas(202, 298); state_boxes(c, [2, 9], 202); c.save(OUT / "Fig6" / "Fig6E_state_GEP2_GEP9_202x298pt")
c = ft.PtCanvas(201, 300); state_boxes(c, [1, 6], 201); c.save(OUT / "S6" / "S6F_state_GEP1_GEP6_201x300pt")

# ---------------------------------------------------------------- receptor tables (replicate-level Welch vs Tumor Only)
RT = pd.read_csv(R5 / "Fig6GH_receptor_replicate_tests.csv")
genes = [g for g in REC_G if g in m.var_names]
X = pd.DataFrame(m[:, sorted(set(REC_G + REC_H) & set(m.var_names))].X.toarray(), index=m.obs_names,
                 columns=sorted(set(REC_G + REC_H) & set(m.var_names)))
X["Condition"] = o.Condition.values; X["Subtype"] = o.Subtype.values

# ---------------------------------------------------------------- Fig 6G: genes (rows) x conditions (cols), 73 x 214 pt
sc_, fr = dot_table(X, "Condition", genes); SMAX = 26
c = ft.PtCanvas(73, 214); ax = c.ax(24, 2, 30, len(genes) * 7.6)
for j, cn in enumerate(CO):
    ax.scatter(np.full(len(genes), j), range(len(genes)), s=fr.loc[cn, genes].values * SMAX + 0.3, c=sc_.loc[cn, genes].values,
               cmap="Reds", vmin=0, vmax=1, edgecolors="k", linewidths=ft.LW)
for i, gname in enumerate(genes):
    for j, cn in enumerate(CO[1:], start=1):
        t = RT[(RT.cells == "All") & (RT.receptor == gname) & (RT.contrast == f"Tumor Only -> {cn}")]
        if j == 2 and len(t) and t.welch_p_rep.iloc[0] < 0.05:
            ax.text(2.45, i, stars(t.welch_p_rep.iloc[0]) + ("↑" if t.delta.iloc[0] > 0 else "↓"), va="center", ha="left", fontsize=ft.FSTAR)
ax.set_xlim(-0.6, 2.6); ax.set_ylim(len(genes) - 0.5, -0.5); ax.set_yticks(range(len(genes))); ax.set_yticklabels(genes)
ax.set_xticks(range(3)); ax.set_xticklabels(CO, rotation=90); ax.tick_params(length=0)
for sp in ["top", "right"]: ax.spines[sp].set_visible(True)
size_cbar_legend(c, 14, 160, [0.2, 0.6, 1.0], SMAX, w=44)
c.save(OUT / "Fig6" / "Fig6G_dotplot_conditions_73x214pt")

# ---------------------------------------------------------------- Fig 6H: (condition | subtype) rows x genes (cols), 193 x 222 pt
X["grp"] = X.Condition.astype(str) + " | " + X.Subtype.astype(str)
cats = [f"{cn} | {s}" for cn in CO for s in ST if (X.grp == f"{cn} | {s}").any()]
cnt = X.grp.value_counts()
genes = [g for g in REC_H if g in X.columns]
sc_, fr = dot_table(X, "grp", genes); sc_, fr = sc_.loc[cats], fr.loc[cats]; SMAX = 20
c = ft.PtCanvas(193, 222); ax = c.ax(62, 2, len(genes) * 7.2, len(cats) * 9.4)
for i, cat in enumerate(cats):
    ax.scatter(range(len(genes)), [i] * len(genes), s=fr.loc[cat].values * SMAX + 0.3, c=sc_.loc[cat].values, cmap="Reds", vmin=0, vmax=1,
               edgecolors="k", linewidths=ft.LW)
ax.set_xlim(-0.6, len(genes) - 0.4); ax.set_ylim(len(cats) - 0.5, -0.5)
ax.set_yticks(range(len(cats))); ax.set_yticklabels([f"{k.split(' | ')[1]} (n={cnt[k]})" for k in cats])
ax.set_xticks(range(len(genes))); ax.set_xticklabels(genes, rotation=90); ax.tick_params(length=0)
for sp in ["top", "right"]: ax.spines[sp].set_visible(True)
pos = 0
for cn in CO:                                                       # condition brackets left of the row labels
    n = sum(1 for k in cats if k.startswith(cn + " |"))
    y0 = 2 + pos * 9.4; y1 = 2 + (pos + n) * 9.4
    c.text(3, (y0 + y1) / 2, cn, rotation=90, ha="center", va="center", fontsize=ft.FS)
    lx = c.ax(8, y0 + 1, 1, y1 - y0 - 2); lx.axis("off"); lx.plot([0, 0], [0, 1], color="k", lw=0.4, transform=lx.transAxes, clip_on=False)
    pos += n
size_cbar_legend(c, 62 + len(genes) * 7.2 + 5, 20, [0.2, 0.4, 0.6], SMAX, w=42)
c.save(OUT / "Fig6" / "Fig6H_dotplot_condition_subtype_193x222pt")
print("Fig6 / S6 exact-size panels saved")
