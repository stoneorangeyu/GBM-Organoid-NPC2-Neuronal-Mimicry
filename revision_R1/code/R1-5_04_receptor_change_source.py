"""
Why did the co-culture receptor results (original Fig 6G/H) change?  Separate the two revision steps:
  (1) malignant-cell definition: original cluster rule (orig_call) vs per-cell CNV call
  (2) statistical unit: cells (Mann-Whitney, as original) vs replicate well groups (Welch t on replicate means)
for the receptors of original Fig 6G/6H, in all malignant cells and in NPC2-like cells.
Also reports mean expression and % expressing cells per condition (what the original dot plot showed).
Output: results/R1-5/receptor_change_source.csv ; logs/R1-5_04_receptor_change_source.log
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, scanpy as sc
from scipy.stats import mannwhitneyu, ttest_ind
import config as cfg

warnings.filterwarnings("ignore")
R5 = cfg.RESULTS / "R1-5"; D = cfg.DATA / "NeuronTumor_Coculture"
REC = ["PTPRZ1", "PTPRA", "GPC1", "APLP2", "GRM4", "KCNQ1", "KCNQ5", "PDE1C", "HMMR", "LDLR", "NCL", "CD63", "BEX3", "SCN2B", "ITGAM"]
COND = {"GBM only": "Tumor Only", "GBM + CM": "Tumor+CM", "GBM + neurons": "Tumor+Neuron"}

a = sc.read_mtx(D / "GSM8918958_matrix.mtx.gz").T
a.obs_names = pd.read_csv(D / "GSM8918958_barcodes.tsv.gz", header=None)[0].values
a.var_names = pd.read_csv(D / "GSM8918958_features.tsv.gz", header=None, sep="\t")[1].str.upper().values
a.var_names_make_unique()
ann = pd.read_csv(R5 / "coculture_cell_annotations_CNV_vs_original.csv.gz", index_col=0)
a = a[ann.index].copy(); a.obs = ann
sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
a = a[a.obs.condition.isin(COND)].copy()
raw = pd.read_excel(cfg.NEFTEL_MMC2, header=None)
hdr = next(i for i in range(10) if raw.iloc[i].astype(str).str.contains("MES1|NPC2").any())
nef = raw.iloc[hdr + 1:].copy(); nef.columns = raw.iloc[hdr].astype(str).str.strip()

def state_calls(m):
    for st in cfg.SUBTYPES6:
        sc.tl.score_genes(m, [g for g in nef[st].dropna().astype(str).str.upper() if g in m.var_names], score_name=f"S_{st}", random_state=0)
    return m.obs[[f"S_{s}" for s in cfg.SUBTYPES6]].idxmax(1).str[2:]

sets = {"original (cluster rule)": a.obs.orig_call.eq("malignant"), "CNV-confirmed": a.obs.cnv_call.str.startswith("malignant")}
rows = []
for label, mask in sets.items():
    m = a[mask.values].copy(); m.obs["state"] = state_calls(m).values; m.obs["cond"] = m.obs.condition.map(COND)
    rec = [r for r in REC if r in m.var_names]
    X = pd.DataFrame(m[:, rec].X.toarray(), index=m.obs_names, columns=rec)
    X["cond"] = m.obs.cond.values; X["rep"] = m.obs.replicate.values; X["state"] = m.obs.state.values
    for cells, sub in [("all malignant", X), ("NPC2-like", X[X.state == "NPC2"])]:
        n = sub.groupby(["cond", "rep"]).size()
        repm = sub.groupby(["cond", "rep"])[rec].mean()[n >= 5]
        for r in rec:
            ref = sub[sub.cond == "Tumor Only"][r]; co = sub[sub.cond == "Tumor+Neuron"][r]
            r0 = repm.xs("Tumor Only", level="cond")[r] if "Tumor Only" in repm.index.get_level_values(0) else pd.Series(dtype=float)
            r1 = repm.xs("Tumor+Neuron", level="cond")[r] if "Tumor+Neuron" in repm.index.get_level_values(0) else pd.Series(dtype=float)
            rows.append(dict(cells_def=label, cells=cells, receptor=r, n_cells=f"{len(ref)} vs {len(co)}",
                             mean_TumorOnly=ref.mean(), mean_TumorNeuron=co.mean(),
                             pct_TumorOnly=100 * (ref > 0).mean(), pct_TumorNeuron=100 * (co > 0).mean(),
                             direction="up" if co.mean() > ref.mean() else "down",
                             p_cells_MWU=mannwhitneyu(co, ref).pvalue if len(ref) > 2 and len(co) > 2 else np.nan,
                             n_rep=f"{len(r0)} vs {len(r1)}",
                             p_replicate_Welch=ttest_ind(r1, r0, equal_var=False).pvalue if len(r0) >= 2 and len(r1) >= 2 else np.nan))
T = pd.DataFrame(rows); T.to_csv(R5 / "receptor_change_source.csv", index=False)
with open(cfg.LOGS / "R1-5_04_receptor_change_source.log", "w") as f:
    for c in ["all malignant", "NPC2-like"]:
        piv = T[T.cells == c].pivot(index="receptor", columns="cells_def", values=["direction", "p_cells_MWU", "p_replicate_Welch"])
        s = f"\n== {c} (Tumor+Neuron vs Tumor Only) ==\n" + piv.round(4).to_string(); print(s); f.write(s + "\n")
