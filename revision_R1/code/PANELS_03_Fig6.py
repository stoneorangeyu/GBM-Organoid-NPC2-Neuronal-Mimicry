"""
Revised Fig 6D, 6E, 6G, 6H (neuron co-culture, Sun et al. 2025) in the ORIGINAL style
(Fig6D_Coculture_Validation_PanGEP.py, Fig6E_Subtype_GEP_Evolution.py, Fig6G_Receptor_Priming_Dotplot.py,
 Fig6I_Subtype_Receptor_Dotplot.py) for Illustrator.
Changes:
  - malignant cells = per-cell CNV-confirmed cells (R1-5_01) instead of cluster-purified cells;
  - statistics on replicate well groups (Welch t on replicate means), not on cells;
  - 6D bars: % responsive cells per replicate (threshold = 90th percentile of Tumor-only cells, as original);
  - 6E: cell-level boxes kept, replicate means overlaid (replicates with >=5 cells of the state);
  - 6G/6H: same dot plots, CNV-confirmed cells; 6G stars = replicate-level Welch vs Tumor Only;
           6H row labels carry cell numbers.
Outputs: figures/panels_AI/Fig6/*.svg/pdf ; results/R1-5/Fig6_*.csv
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, scanpy as sc, seaborn as sns
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind
import config as cfg

warnings.filterwarnings("ignore")
plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "font.size": 12})
OUT = cfg.FIGURES / "panels_AI" / "Fig6"; OUT.mkdir(parents=True, exist_ok=True)
R5 = cfg.RESULTS / "R1-5"; D = cfg.DATA / "NeuronTumor_Coculture"
CMAP = {"GBM only": "Tumor Only", "GBM + CM": "Tumor+CM", "GBM + neurons": "Tumor+Neuron"}
CO = ["Tumor Only", "Tumor+CM", "Tumor+Neuron"]
ST = cfg.SUBTYPES6
REC_G = ["PTPRZ1", "LDLR", "PTPRA", "NCL", "APLP2", "GPC1", "KCNQ1", "BEX3", "KCNQ5", "SCN2B", "PDE1C", "ITGAM", "HMMR", "CD63", "GRM4"]
REC_H = ["PTPRZ1", "PTPRA", "GPC1", "APLP2", "GRM4", "KCNQ1", "KCNQ5", "PDE1C", "HMMR", "LDLR", "NCL"]

def save(obj, name):
    for ext in ["svg", "pdf"]:
        obj.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", transparent=True, dpi=300)
    plt.close("all")

def stars(p):
    return "ns" if (p != p or p >= 0.05) else ("***" if p < 0.001 else "**" if p < 0.01 else "*")

# ---------------------------------------------------------------- data: CNV-confirmed malignant cells
a = sc.read_mtx(D / "GSM8918958_matrix.mtx.gz").T
a.obs_names = pd.read_csv(D / "GSM8918958_barcodes.tsv.gz", header=None)[0].values
a.var_names = pd.read_csv(D / "GSM8918958_features.tsv.gz", header=None, sep="\t")[1].str.upper().values
a.var_names_make_unique()
ann = pd.read_csv(R5 / "coculture_cell_annotations_CNV_vs_original.csv.gz", index_col=0)
a = a[ann.index].copy(); a.obs = ann
sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
m = a[a.obs.cnv_call.str.startswith("malignant") & a.obs.condition.isin(CMAP)].copy(); del a
raw = pd.read_excel(cfg.NEFTEL_MMC2, header=None)
hdr = next(i for i in range(10) if raw.iloc[i].astype(str).str.contains("MES1|NPC2").any())
nef = raw.iloc[hdr + 1:].copy(); nef.columns = raw.iloc[hdr].astype(str).str.strip()
for st in ST:
    sc.tl.score_genes(m, [g for g in nef[st].dropna().astype(str).str.upper() if g in m.var_names], score_name=f"S_{st}", random_state=0)
m.obs["Subtype"] = m.obs[[f"S_{s}" for s in ST]].idxmax(1).str[2:]
m.obs["Condition"] = pd.Categorical(m.obs.condition.map(CMAP), CO, ordered=True)
o = m.obs
print(pd.crosstab([o.Condition, o.replicate], o.Subtype))

# ---------------------------------------------------------------- 6D (GEP2, GEP9 main; GEP1, GEP6 supplement)
PAL = {1: sns.color_palette("Greys", 3), 2: sns.color_palette("mako", 3), 6: sns.color_palette("viridis", 3), 9: sns.color_palette("flare", 3)}
TT = {1: "GEP1: Hypoxia", 2: "GEP2: Dev. Signaling", 6: "GEP6: Neurogenesis", 9: "GEP9: Synaptic Trans."}
rows = []
for g in [1, 2, 6, 9]:
    col = f"GEP{g}"; d = o[["Condition", "replicate", col]].dropna()
    rep = d.groupby(["Condition", "replicate"], observed=True)[col].mean().reset_index()
    thr = np.percentile(d[d.Condition == "Tumor Only"][col], 90)
    d["resp"] = d[col] > thr
    rr = d.groupby(["Condition", "replicate"], observed=True).resp.mean().mul(100).reset_index()
    fig, axes = plt.subplots(3, 1, figsize=(4.2, 11.5))
    ax = axes[0]
    sns.violinplot(data=d, x="Condition", y=col, order=CO, palette=PAL[g], inner="quartile", density_norm="width", linewidth=1.2, ax=ax)
    for c_i, c in enumerate(CO):
        y = rep[rep.Condition == c][col]
        ax.scatter(np.full(len(y), c_i) + np.linspace(-0.12, 0.12, len(y)), y, s=22, color="white", edgecolors="black", linewidths=0.8, zorder=5)
    ymax = d[col].max(); yr = ymax - d[col].min(); step = 0.12 * yr
    for k, c in enumerate(CO[1:], start=1):
        x0 = rep[rep.Condition == "Tumor Only"][col]; x1 = rep[rep.Condition == c][col]
        p = ttest_ind(x1, x0, equal_var=False).pvalue
        rows.append(dict(GEP=g, contrast=f"Tumor Only -> {c}", n_rep=f"{len(x0)} vs {len(x1)}", delta=x1.mean() - x0.mean(), welch_p_rep=p,
                         pct_resp_ref=rr[rr.Condition == "Tumor Only"].resp.mean(), pct_resp=rr[rr.Condition == c].resp.mean(),
                         welch_p_resp=ttest_ind(rr[rr.Condition == c].resp, rr[rr.Condition == "Tumor Only"].resp, equal_var=False).pvalue))
        by = ymax + 0.05 * yr + (k - 1) * step
        ax.plot([0, 0, k, k], [by - 0.03 * yr, by, by, by - 0.03 * yr], lw=1.1, color="black")
        ax.text(k / 2, by + 0.01 * yr, f"{stars(p)} (P = {p:.2g})", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(top=ymax + 2.6 * step); ax.set_ylabel(f"GEP{g} Score"); ax.set_xlabel(""); ax.set_title(TT[g], fontsize=13)
    ax.set_xticklabels(["Tumor\nOnly", "Tumor\n+ CM", "Tumor\n+ Neuron"])
    ax = axes[1]
    sns.ecdfplot(data=d, x=col, hue="Condition", hue_order=CO, palette=PAL[g], linewidth=2.2, ax=ax)
    ax.set_ylabel("Proportion of Cells"); ax.set_xlabel(f"GEP {g} Score")
    leg = ax.get_legend()
    if leg: leg.set_title("Condition"); leg.set_frame_on(False)
    ax = axes[2]
    mean_r = rr.groupby("Condition", observed=True).resp.mean().reindex(CO)
    ax.bar(range(3), mean_r.values, color=PAL[g], edgecolor="black", linewidth=1.2)
    for c_i, c in enumerate(CO):
        y = rr[rr.Condition == c].resp
        ax.scatter(np.full(len(y), c_i) + np.linspace(-0.15, 0.15, len(y)), y, s=18, color="white", edgecolors="black", zorder=5)
        ax.text(c_i, max(mean_r.max(), rr.resp.max()) * 1.04, f"{mean_r[c]:.1f}%", ha="center", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels(["Tumor\nOnly", "Tumor\n+ CM", "Tumor\n+ Neuron"])
    ax.set_ylabel(f"% of Highly Responsive Tumor Cells\n(Score > {thr:.2f}; per replicate)"); ax.set_ylim(top=rr.resp.max() * 1.2)
    for ax in axes: sns.despine(ax=ax)
    plt.tight_layout(); save(fig, f"Fig6D_GEP{g}" if g in (2, 9) else f"SuppFig_coculture_GEP{g}")
pd.DataFrame(rows).to_csv(R5 / "Fig6D_replicate_level_tests.csv", index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))

# ---------------------------------------------------------------- 6E boxplots by state (GEP2, GEP9; GEP1/6 supplement)
pal = {"Tumor Only": "#95a5a6", "Tumor+CM": "#f39c12", "Tumor+Neuron": "#e74c3c"}
n_cells = o.groupby(["Subtype", "Condition", "replicate"], observed=True).size()
for gs, name in [([2, 9], "Fig6E_state_GEP2_GEP9"), ([1, 6], "SuppFig_coculture_state_GEP1_GEP6")]:
    fig, axes = plt.subplots(len(gs), 1, figsize=(8.5, 5.2 * len(gs)))
    for ax, g in zip(axes, gs):
        col = f"GEP{g}"
        sns.boxplot(data=o, x="Subtype", y=col, hue="Condition", order=ST, hue_order=CO, palette=pal, showfliers=False, linewidth=1.2, ax=ax)
        rep = o.groupby(["Subtype", "Condition", "replicate"], observed=True)[col].mean()[n_cells >= 5].reset_index()
        for s_i, st in enumerate(ST):
            for c_i, c in enumerate(CO):
                y = rep[(rep.Subtype == st) & (rep.Condition == c)][col]
                ax.scatter(np.full(len(y), s_i + (c_i - 1) * 0.27), y, s=14, color="black", zorder=6)
        ytop = ax.get_ylim()[1]
        for s_i, st in enumerate(ST):
            nn = [int((o.Subtype == st)[o.Condition == c].sum()) for c in CO]
            ax.text(s_i, ytop * 1.02, "/".join(map(str, nn)), ha="center", va="bottom", fontsize=8, color="0.3")
        ax.set_ylim(top=ytop * 1.15); ax.set_title(TT[g], loc="left", fontsize=14); ax.set_ylabel("Module Score"); ax.set_xlabel("")
        if g == gs[0]: ax.legend(title="Culture Condition", loc="upper right", bbox_to_anchor=(1.0, 0.95), frameon=True, edgecolor="black")
        elif ax.get_legend(): ax.get_legend().remove()
        sns.despine(ax=ax)
    fig.text(0.01, -0.01, "Numbers: CNV-confirmed malignant cells per condition (Tumor Only/Tumor+CM/Tumor+Neuron); "
             "black dots: replicate means (replicates with ≥5 cells of the state).", fontsize=8)
    plt.tight_layout(); save(fig, name)

# ---------------------------------------------------------------- receptor replicate tests
recs = sorted(set(REC_G + REC_H) & set(m.var_names))
X = pd.DataFrame(m[:, recs].X.toarray(), index=m.obs_names, columns=recs)
X["Condition"] = o.Condition.values; X["replicate"] = o.replicate.values; X["Subtype"] = o.Subtype.values
rt = []
for grp, sub in [("All", X)] + [(s, X[X.Subtype == s]) for s in ST]:
    n = sub.groupby(["Condition", "replicate"], observed=True).size()
    rm = sub.groupby(["Condition", "replicate"], observed=True)[recs].mean()[n >= 5]
    for r in recs:
        for c in CO[1:]:
            x0 = rm.xs("Tumor Only", level="Condition")[r] if "Tumor Only" in rm.index.get_level_values(0) else pd.Series(dtype=float)
            x1 = rm.xs(c, level="Condition")[r] if c in rm.index.get_level_values(0) else pd.Series(dtype=float)
            p = ttest_ind(x1, x0, equal_var=False).pvalue if len(x0) >= 2 and len(x1) >= 2 else np.nan
            rt.append(dict(cells=grp, receptor=r, contrast=f"Tumor Only -> {c}", n_rep=f"{len(x0)} vs {len(x1)}",
                           delta=x1.mean() - x0.mean() if len(x0) and len(x1) else np.nan, welch_p_rep=p))
RT = pd.DataFrame(rt); RT.to_csv(R5 / "Fig6GH_receptor_replicate_tests.csv", index=False)
print(RT[(RT.cells == "All") & (RT.contrast == "Tumor Only -> Tumor+Neuron")].round(4).to_string(index=False))

# ---------------------------------------------------------------- 6G dot plot (conditions), stars on the plot
sc.settings.set_figure_params(dpi=150, fontsize=12, facecolor="white")
genes = [g for g in REC_G if g in m.var_names]
dp = sc.pl.dotplot(m, var_names=genes, groupby="Condition", standard_scale="var", cmap="Reds", swap_axes=True, show=False, return_fig=True)
dp.style(cmap="Reds", dot_edge_color="black", dot_edge_lw=1.0)
dp.make_figure(); axm = dp.get_axes()["mainplot_ax"]
for i, gname in enumerate(genes):
    for j, c in enumerate(CO[1:], start=1):
        t = RT[(RT.cells == "All") & (RT.receptor == gname) & (RT.contrast == f"Tumor Only -> {c}")]
        if len(t) and t.welch_p_rep.iloc[0] < 0.05:
            sgn = "↑" if t.delta.iloc[0] > 0 else "↓"
            axm.text(j + 0.5 + 0.32, i + 0.5, stars(t.welch_p_rep.iloc[0]) + sgn, fontsize=7, va="center", ha="left", color="black")
save(dp.fig, "Fig6G_receptor_dotplot_conditions")

# ---------------------------------------------------------------- 6H dot plot (condition x state)
m.obs["Group_Subtype"] = m.obs.Condition.astype(str) + " | " + m.obs.Subtype.astype(str)
cats = [f"{c} | {s}" for c in CO for s in ST if (m.obs.Group_Subtype == f"{c} | {s}").any()]
cnt = m.obs.Group_Subtype.value_counts()
lab = {k: f"{k} (n={cnt[k]})" for k in cats}
m.obs["Group_Subtype"] = pd.Categorical(m.obs.Group_Subtype.map(lab), [lab[k] for k in cats], ordered=True)
genes = [g for g in REC_H if g in m.var_names]
dp = sc.pl.dotplot(m, var_names=genes, groupby="Group_Subtype", standard_scale="var", cmap="Reds", show=False, return_fig=True)
dp.style(cmap="Reds", dot_edge_color="black", dot_edge_lw=0.8, dot_max=0.6)
dp.make_figure(); save(dp.fig, "Fig6H_receptor_dotplot_condition_state")
pd.Series(cnt).to_csv(R5 / "Fig6H_cells_per_condition_state.csv")
print("Fig6 panels saved")
