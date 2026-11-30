"""
Revision analysis — matched tumour -> model bulk RNA-seq cohorts (supplement)

Cohorts
  1. Jacob et al. 2020, GSE141945: GBOs, Tumor + 1/2/4(8)/12 wk; sub-regions collapsed to donor.
  2. GSE303683: 3D GBM organoids, Tumor vs GO (TPM).
  3. HCMI-CMDC brain: Solid Tissue vs 3D Neurosphere, same case and tumour descriptor (GDC STAR TPM;
     matrix built on the workstation by R2-6b_00_HCMI_extract_tpm.py).

Program score per sample: mean z-score (genes z-scored across all samples of a cohort) of the
Table S1 top-50 genes of GEP1/2/6/9, plus a normal-neuron marker score (NEURON_normal).
Because bulk tissue contains non-malignant neurons that are lost in culture, GEP6/GEP9 are also
reported after regressing out NEURON_normal (fit across all samples of the cohort).

Limitations (stated in the manuscript): bulk profiles mix malignant and non-malignant cells, so
they cannot resolve Neftel states, and purity differs systematically between tissue and models.

Outputs -> results/R2-6b/, figures/R2-6b/
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
import config as cfg

warnings.filterwarnings("ignore"); cfg.set_style()
OUT = cfg.RESULTS / "R2-6b"; FIG = cfg.FIGURES / "R2-6b"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
LOG = open(cfg.LOGS / "R2-6b_01_bulk_matched.log", "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.write(s + "\n")

top = pd.read_csv(cfg.GEP_TOP50)
SETS = {f"GEP{k}": set(top[f"GEP_{k}"].dropna().astype(str).str.upper()) for k in cfg.KEY_GEPS}
SETS["NEURON_normal"] = {"RBFOX3", "SNAP25", "SYT1", "GAD1", "GAD2", "SLC17A7", "NEFL", "NEFM",
                         "GABRA1", "SYN1", "CAMK2A", "NRGN"}
# SNAP25 is also a GEP9/NPC2 gene; drop it from the neuron reference to avoid circular adjustment
SETS["NEURON_normal"] -= SETS["GEP9"]

def score(logx):
    z = logx.sub(logx.mean(1), axis=0).div(logx.std(1) + 1e-9, axis=0)
    return pd.DataFrame({k: z.loc[[g for g in s if g in z.index]].mean() for k, s in SETS.items()})

def adjust(sc):
    out = sc.copy(); x = sc["NEURON_normal"].values
    for k in ["GEP6", "GEP9"]:
        b = np.polyfit(x, sc[k].values, 1); out[f"{k}_neuronadj"] = sc[k] - np.polyval(b, x)
    return out

def paired(sc, pairs, cohort, contrast, unit_of):
    """pairs: list of (tumour_col, model_col). unit_of: maps tumour col -> donor (collapse sub-regions)."""
    rows = []
    for k in sc.columns:
        d = pd.Series({t: sc.loc[m, k] - sc.loc[t, k] for t, m in pairs})
        d = d.groupby(d.index.map(unit_of)).mean()          # one value per donor
        p = wilcoxon(d).pvalue if len(d) >= 5 else np.nan
        rows.append(dict(cohort=cohort, contrast=contrast, program=k, n_donors=len(d),
                         median_delta=d.median(), n_up=int((d > 0).sum()), p=p))
    return rows

rows = []; corr = []
# ---------------------------------------------------------------- 1. Jacob bulk
c = pd.read_csv(cfg.JACOB_RAW / "GSE141945_RNAseq.counts.csv.gz", index_col=0)
c.index = c.index.astype(str).str.upper(); c = c.groupby(level=0).sum()
lc = np.log2(c.div(c.sum()) * 1e6 + 1); lc = lc[(lc > 1).sum(1) >= 5]
s1 = adjust(score(lc)); s1.to_csv(OUT / "Jacob_bulk_program_scores.csv")
src = sorted(set(x.rsplit("_", 1)[0] for x in c.columns))
donor = lambda col: "".join(ch for ch in col.split("_")[0] if ch.isdigit())
log(f"Jacob bulk: {len(src)} tumour sources from {len(set(donor(s) for s in src))} donors")
for tp in ["1wk", "2wk", "4wk", "12wk"]:
    pairs = [(f"{s}_Tumor", f"{s}_{tp}") for s in src if f"{s}_{tp}" in c.columns and f"{s}_Tumor" in c.columns]
    rows += paired(s1, pairs, "Jacob2020 GSE141945 (GBO)", f"Tumor->{tp}", donor)
corr.append(dict(cohort="Jacob", **{f"r({k},NEURON)": s1[k].corr(s1["NEURON_normal"]) for k in ["GEP1", "GEP2", "GEP6", "GEP9"]}))

# ---------------------------------------------------------------- 2. GSE303683
dd = []
for f in ["GSE303683_TPM_Values_17_36_37_38_39_41_42_43.xls.xlsx", "GSE303683_TPM_Values_54_57_58.xls.xlsx"]:
    x = pd.read_excel(cfg.DATA / "GSE303683_Paired_RNA-seq" / f); x["gene_symbol"] = x["gene_symbol"].astype(str).str.upper()
    dd.append(x.drop(columns=["st_gene_id", "gene_id"]).groupby("gene_symbol").sum())
t = pd.concat(dd, axis=1).fillna(0); lt = np.log2(t + 1); lt = lt[(lt > 1).sum(1) >= 4]
s2 = adjust(score(lt)); s2.to_csv(OUT / "GSE303683_program_scores.csv")
ids = [col[5:] for col in t.columns if col.startswith("Tumor")]
rows += paired(s2, [(f"Tumor{i}", f"GO{i}") for i in ids], "GSE303683 (GBM organoid)", "Tumor->GO", lambda x: x)
corr.append(dict(cohort="GSE303683", **{f"r({k},NEURON)": s2[k].corr(s2["NEURON_normal"]) for k in ["GEP1", "GEP2", "GEP6", "GEP9"]}))

# ---------------------------------------------------------------- 3. HCMI
hpath = cfg.RESULTS / "R2-6b" / "HCMI_brain_tpm_unstranded.tsv"
if not hpath.exists():
    hpath = cfg.PROJECT_ROOT / "Revision_R1" / "results" / "R2-6b" / "HCMI_brain_tpm_unstranded.tsv"
h = pd.read_csv(hpath, sep="\t")
h = h[h.gene_type == "protein_coding"].drop(columns=["gene_id", "gene_type"])
h["gene_name"] = h.gene_name.str.upper(); h = h.groupby("gene_name").sum()
meta = pd.DataFrame([col.split("|") for col in h.columns], columns=["case", "sample", "specimen", "descriptor"], index=h.columns)
lh = np.log2(h + 1); lh = lh[(lh > 1).sum(1) >= 5]
s3 = adjust(score(lh)); s3.join(meta).to_csv(OUT / "HCMI_program_scores.csv")
pairs = []
for (cs, ds), g in meta.groupby(["case", "descriptor"]):
    ti, ns = g[g.specimen == "Solid Tissue"].index, g[g.specimen == "3D Neurosphere"].index
    for a in ti:
        for b in ns: pairs.append((a, b))
log(f"HCMI: {len(pairs)} tissue-neurosphere pairs (same case and tumour descriptor), "
    f"{len(set(meta.loc[[p[0] for p in pairs], 'case']))} cases")
rows += paired(s3, pairs, "HCMI-CMDC brain (3D neurosphere)", "Tissue->Neurosphere",
               lambda col: meta.loc[col, "case"])
corr.append(dict(cohort="HCMI", **{f"r({k},NEURON)": s3[k].corr(s3["NEURON_normal"]) for k in ["GEP1", "GEP2", "GEP6", "GEP9"]}))

res = pd.DataFrame(rows)
res["BH_q_within_cohort_contrast"] = res.groupby(["cohort", "contrast"]).p.transform(
    lambda p: multipletests(p.fillna(1), method="fdr_bh")[1])
res.to_csv(OUT / "bulk_matched_paired_tests.csv", index=False)
log("\nPaired tumour -> model change per donor (mean z-score of top-50 genes)\n" + res.round(4).to_string(index=False))
cr = pd.DataFrame(corr); cr.to_csv(OUT / "bulk_program_vs_normal_neuron_correlation.csv", index=False)
log("\nPearson r of program score with normal-neuron score across all samples\n" + cr.round(2).to_string(index=False))

# ---------------------------------------------------------------- figure: forest of median delta with direction counts
progs = ["GEP1", "GEP2", "GEP6", "GEP9", "GEP6_neuronadj", "GEP9_neuronadj", "NEURON_normal"]
sel = res[res.contrast.isin(["Tumor->2wk", "Tumor->12wk", "Tumor->GO", "Tissue->Neurosphere"])]
fig, ax = plt.subplots(figsize=(7.5, 3.2))
labels = [f"{r.cohort.split(' ')[0]} {r.contrast}" for r in sel.drop_duplicates(["cohort", "contrast"]).itertuples()]
hm = sel.pivot_table(index=["cohort", "contrast"], columns="program", values="median_delta", sort=False)[progs]
nup = sel.pivot_table(index=["cohort", "contrast"], columns="program", values="n_up", sort=False)[progs]
nn = sel.pivot_table(index=["cohort", "contrast"], columns="program", values="n_donors", sort=False)[progs]
qq = sel.pivot_table(index=["cohort", "contrast"], columns="program", values="BH_q_within_cohort_contrast", sort=False)[progs]
v = np.nanmax(np.abs(hm.values))
im = ax.imshow(hm.values, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
for i in range(hm.shape[0]):
    for j in range(hm.shape[1]):
        ax.text(j, i, f"{int(nup.values[i, j])}/{int(nn.values[i, j])}" + ("*" if qq.values[i, j] < 0.05 else ""),
                ha="center", va="center", fontsize=7)
ax.set_xticks(range(len(progs))); ax.set_xticklabels(progs, rotation=30, ha="right")
ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
plt.colorbar(im, ax=ax, label="median Δ (model − tumour)")
ax.set_title("Matched bulk cohorts: donors up / donors (* BH q<0.05)")
fig.tight_layout(); fig.savefig(FIG / "R2-6b_bulk_matched_heatmap.pdf"); fig.savefig(FIG / "R2-6b_bulk_matched_heatmap.png", dpi=300)
log("Done."); LOG.close()
