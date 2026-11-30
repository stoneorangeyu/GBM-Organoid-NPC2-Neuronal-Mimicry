"""
Revision analysis — neuron co-culture subtype-level panels (original Fig 6E, 6G-H)
re-done in CNV-confirmed malignant cells (R1-5_01) with the replicate well group as the unit.

  - Neftel 6-state assignment in CNV-malignant cells (score_genes + argmax, as elsewhere)
  - state composition per replicate (original Fig S3C)
  - GEP2 / GEP9 per replicate within each state (original Fig 6E; states with >=5 cells per replicate)
  - receptor expression (PTPRZ1, PTPRA, GPC1, APLP2, GRM4, KCNQ1, KCNQ5, PDE1C, HMMR, LDLR, NCL; original 6G/6H)
    per replicate, all malignant cells and NPC2-like cells
  - replicate-level Welch t / Mann-Whitney between conditions; one patient line, so results are descriptive
Outputs: results/R1-5/coculture_*_per_replicate.csv, figures/R1-5/Fig6E_revised_*.svg/png
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, scanpy as sc
from scipy.stats import ttest_ind, mannwhitneyu
import matplotlib.pyplot as plt
import config as cfg

warnings.filterwarnings("ignore"); cfg.set_style()
plt.rcParams.update({"font.size": 11, "svg.fonttype": "none"})
OUT = cfg.RESULTS / "R1-5"; FIG = cfg.FIGURES / "R1-5"
D = cfg.DATA / "NeuronTumor_Coculture"
COND = ["GBM only", "GBM + CM", "GBM + neurons"]
CCOL = {"GBM only": "#8c9696", "GBM + CM": "#d9a13b", "GBM + neurons": "#d9544d"}   # grey / gold / red as original Fig 6E
REC = ["PTPRZ1", "PTPRA", "GPC1", "APLP2", "GRM4", "KCNQ1", "KCNQ5", "PDE1C", "HMMR", "LDLR", "NCL"]

a = sc.read_mtx(D / "GSM8918958_matrix.mtx.gz").T
a.obs_names = pd.read_csv(D / "GSM8918958_barcodes.tsv.gz", header=None)[0].values
a.var_names = pd.read_csv(D / "GSM8918958_features.tsv.gz", header=None, sep="\t")[1].str.upper().values
a.var_names_make_unique()
ann = pd.read_csv(OUT / "coculture_cell_annotations_CNV_vs_original.csv.gz", index_col=0)
a = a[ann.index].copy(); a.obs = ann
sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
m = a[a.obs.cnv_call.str.startswith("malignant") & a.obs.condition.isin(COND)].copy()
raw = pd.read_excel(cfg.NEFTEL_MMC2, header=None)
hdr = next(i for i in range(10) if raw.iloc[i].astype(str).str.contains("MES1|NPC2").any())
nef = raw.iloc[hdr + 1:].copy(); nef.columns = raw.iloc[hdr].astype(str).str.strip()
for st in cfg.SUBTYPES6:
    sc.tl.score_genes(m, [g for g in nef[st].dropna().astype(str).str.upper() if g in m.var_names], score_name=f"S_{st}", random_state=0)
m.obs["state"] = m.obs[[f"S_{s}" for s in cfg.SUBTYPES6]].idxmax(1).str[2:]
for r in REC:
    m.obs[r] = np.asarray(m[:, r].X.todense()).ravel() if r in m.var_names else np.nan
o = m.obs
comp = o.groupby(["condition", "replicate"]).state.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=cfg.SUBTYPES6, fill_value=0)
comp.to_csv(OUT / "coculture_state_composition_per_replicate.csv")
print("state composition per replicate\n", comp.round(2))

def rep_test(vals, a0, a1):
    x, y = vals.get(a0, pd.Series(dtype=float)).dropna(), vals.get(a1, pd.Series(dtype=float)).dropna()
    if len(x) < 2 or len(y) < 2: return np.nan, np.nan
    return ttest_ind(y, x, equal_var=False).pvalue, mannwhitneyu(y, x).pvalue

rows, R2 = [], []
for st in ["All"] + cfg.SUBTYPES6:
    sub = o if st == "All" else o[o.state == st]
    n = sub.groupby(["condition", "replicate"]).size()
    rep = sub.groupby(["condition", "replicate"])[["GEP1", "GEP2", "GEP6", "GEP9"] + REC].mean()[n >= 5]
    for feat in ["GEP1", "GEP2", "GEP6", "GEP9"] + REC:
        vals = {c: rep.loc[c, feat] if c in rep.index.get_level_values(0) else pd.Series(dtype=float) for c in COND}
        for a0, a1 in [("GBM only", "GBM + neurons"), ("GBM + CM", "GBM + neurons"), ("GBM only", "GBM + CM")]:
            pw, pm = rep_test(vals, a0, a1)
            rows.append(dict(state=st, feature=feat, contrast=f"{a0} -> {a1}",
                             n_rep=f"{len(vals[a0])} vs {len(vals[a1])}",
                             delta=(vals[a1].mean() - vals[a0].mean()) if len(vals[a0]) and len(vals[a1]) else np.nan,
                             welch_p=pw, mwu_p=pm))
    rep = rep.reset_index(); rep.insert(0, "state", st); R2.append(rep)
T = pd.DataFrame(rows); T.to_csv(OUT / "coculture_state_level_replicate_tests.csv", index=False)
V = pd.concat(R2); V.to_csv(OUT / "coculture_state_level_replicate_values.csv", index=False)
show = T[(T.contrast == "GBM only -> GBM + neurons") & T.feature.isin(["GEP2", "GEP9"])]
print(show.round(4).to_string(index=False))
print(T[(T.state.isin(["All", "NPC2"])) & T.feature.isin(REC) & (T.contrast != "GBM only -> GBM + CM")].round(3).to_string(index=False))

# ---- figure: original Fig 6E layout (GEP2, GEP9 by state x condition), boxes = replicate means, dots = replicates
fig, axs = plt.subplots(2, 1, figsize=(8.5, 8))
for ax, gep, ttl in [(axs[0], "GEP2", "GEP2: Dev. Signaling"), (axs[1], "GEP9", "GEP9: Synaptic Trans.")]:
    for s_i, st in enumerate(cfg.SUBTYPES6):
        v = V[V.state == st]
        for c_i, c in enumerate(COND):
            y = v[v.condition == c][gep].dropna(); x = s_i + (c_i - 1) * 0.26
            if len(y) == 0: continue
            bp = ax.boxplot(y, positions=[x], widths=0.22, patch_artist=True, showfliers=False,
                            medianprops=dict(color="k", lw=1))
            bp["boxes"][0].set(facecolor=CCOL[c], edgecolor="k")
            ax.scatter(np.full(len(y), x), y, s=8, color="k", zorder=3)
    ax.set_xticks(range(6)); ax.set_xticklabels(cfg.SUBTYPES6); ax.set_ylabel("Module Score (replicate mean)")
    ax.set_title(ttl, loc="left"); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
from matplotlib.patches import Patch
axs[0].legend(handles=[Patch(facecolor=CCOL[c], edgecolor="k", label=l) for c, l in
                       zip(COND, ["Tumor Only", "Tumor+CM", "Tumor+Neuron"])], title="Culture Condition", frameon=True)
fig.text(0.01, 0.005, "CNV-confirmed malignant cells; one replicate well group = one point; states with ≥5 cells per replicate.", fontsize=8)
fig.tight_layout(rect=(0, 0.02, 1, 1))
for ext in ["svg", "png", "pdf"]:
    fig.savefig(FIG / f"Fig6E_revised_state_GEP_per_replicate.{ext}", dpi=300)
print("saved")
