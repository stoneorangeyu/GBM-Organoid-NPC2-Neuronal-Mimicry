"""
Revised Fig 7D: the ORIGINAL Kaplan-Meier analysis (Fig7D_PanGEP_TCGA_Survival.py: Firehose RSEM log2, z-scored genes,
mean of Table S1 top-50 genes, median split, log-rank), unchanged except that the BH-adjusted q across all 16 GEPs
is added under each nominal P (survival analysis exploratory, multiple testing).
Offline: Table S1 already contains HGNC symbols, so the online g:Profiler conversion step is not needed.
Outputs: figures/panels_AI/Fig7/Fig7D_KM_with_BH.svg/pdf, SuppFig_KM_all16.svg/pdf ; results/R1-6_R2-7/Fig7D_logrank_all16_BH.csv
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, seaborn as sns
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from statsmodels.stats.multitest import multipletests
import config as cfg

warnings.filterwarnings("ignore")
plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "font.size": 11})
OUT = cfg.FIGURES / "panels_AI" / "Fig7"; OUT.mkdir(parents=True, exist_ok=True)
T = cfg.DATA / "TCGA-GBM"
exp = pd.read_csv(T / "Human__TCGA_GBM__UNC__RNAseq__HiSeq_RNA__01_28_2016__BI__Gene__Firehose_RSEM_log2.cct", sep="\t", index_col=0)
exp.index = [str(i).split("|")[0].strip().upper() for i in exp.index]
exp = exp[~exp.index.duplicated()]
exp = exp.T.groupby(exp.columns.str[:12].str.replace(".", "-").str.upper()).mean().T.apply(pd.to_numeric, errors="coerce").fillna(0)
clin = pd.read_csv(T / "Human__TCGA_GBM__MS__Clinical__Clinical__01_28_2016__BI__Clinical__Firehose.tsi.txt", sep="\t", index_col=0).T
clin.index = [str(i).replace(".", "-").strip()[:12].upper() for i in clin.index]
raw = clin["overallsurvival"].astype(str)
sv = pd.DataFrame({"Time": pd.to_numeric(raw.str.split(",").str[0], errors="coerce"),
                   "Event": pd.to_numeric(raw.str.split(",").str[1], errors="coerce")}, index=clin.index).dropna()
pts = sorted(set(exp.columns) & set(sv.index)); exp = exp[pts]; sv = sv.loc[pts]
z = exp.sub(exp.mean(1), axis=0).div(exp.std(1) + 1e-6, axis=0)
top = pd.read_csv(cfg.GEP_TOP50)
res = []
for g in range(1, 17):
    genes = [x for x in top[f"GEP_{g}"].dropna().astype(str).str.upper() if x in z.index]
    s = z.loc[genes].mean(0); sv[f"G{g}"] = np.where(s > s.median(), "High", "Low")
    hi = sv[f"G{g}"] == "High"
    p = logrank_test(sv.Time[hi], sv.Time[~hi], sv.Event[hi], sv.Event[~hi]).p_value
    res.append(dict(GEP=g, n=len(sv), n_high=int(hi.sum()), n_genes=len(genes), logrank_p=p))
R = pd.DataFrame(res); R["q_BH16"] = multipletests(R.logrank_p, method="fdr_bh")[1]
R.to_csv(cfg.RESULTS / "R1-6_R2-7" / "Fig7D_logrank_all16_BH.csv", index=False); print(R.round(4).to_string(index=False))

NAMES = {1: "GEP1: Hypoxia", 2: "GEP2: Dev. Signaling", 5: "GEP5: Cell Motility", 6: "GEP6: Neurogenesis",
         9: "GEP9: Synaptic Trans.", 16: "GEP16: Inflammation & Cytokine"}
COL = {"High": "#e74c3c", "Low": "#3498db"}
def km(ax, g, title):
    kmf = KaplanMeierFitter()
    for grp in ["High", "Low"]:
        mk = sv[f"G{g}"] == grp
        kmf.fit(sv.Time[mk], sv.Event[mk], label=f"{grp} ({int(mk.sum())})")
        kmf.plot_survival_function(ax=ax, color=COL[grp], linewidth=1.6, ci_show=False)
    r = R.set_index("GEP").loc[g]
    ax.text(0.5, 0.86, f"P = {r.logrank_p:.3f}", transform=ax.transAxes, fontsize=11,
            color="darkred" if r.logrank_p < 0.05 else "black", fontweight="bold" if r.logrank_p < 0.05 else "normal")
    ax.text(0.5, 0.77, f"q = {r.q_BH16:.2f} (BH, 16 GEPs)", transform=ax.transAxes, fontsize=10, color="0.25")
    ax.set_title(title, fontsize=12); ax.set_xlabel("Overall Survival (Days)"); ax.set_ylabel("Survival Probability")
    ax.grid(True, linestyle=":", alpha=0.6); ax.legend(loc="lower left", prop={"size": 8}); sns.despine(ax=ax)

fig, axes = plt.subplots(2, 3, figsize=(13, 8)); axes = axes.flatten()
for ax, g in zip(axes, [1, 2, 5, 6, 9, 16]): km(ax, g, NAMES[g])
plt.tight_layout()
for ext in ["svg", "pdf"]: fig.savefig(OUT / f"Fig7D_KM_with_BH.{ext}", bbox_inches="tight", transparent=True)
plt.close(fig)
fig, axes = plt.subplots(4, 4, figsize=(18, 16)); axes = axes.flatten()
for ax, g in zip(axes, range(1, 17)): km(ax, g, f"GEP {g}")
plt.tight_layout()
for ext in ["svg", "pdf"]: fig.savefig(OUT / f"SuppFig_KM_all16.{ext}", bbox_inches="tight", transparent=True)
print("Fig7D saved")
