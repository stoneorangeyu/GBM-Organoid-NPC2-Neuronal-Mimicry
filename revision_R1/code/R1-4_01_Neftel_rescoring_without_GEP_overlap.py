"""
Revision analysis — circularity between Neftel NPC2 genes and GEP6/GEP9.

1. Quantify overlap between Neftel meta-modules (Table S2, mmc2.xlsx) and the
   top-50 genes of GEP6 and GEP9 (Table S1).
2. Re-compute the six Neftel state scores with sc.tl.score_genes on the full
   lists (reproduction check against the stored labels), then again after
   REMOVING every GEP6/GEP9 top-50 gene from every meta-module.
3. Re-assign states (argmax, as in the original pipeline) and report
   concordance (confusion matrix, Cohen's kappa).
4. Re-run the key per-donor NPC2 analyses with the overlap-free labels:
   NPC2 fraction Tissue vs PDE; within-donor Spearman rho between GEP6/GEP9
   usage and the NPC2 score; state with the highest GEP9 usage per donor.

Outputs -> results/R1-4/, figures/R1-4/
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, scanpy as sc
from scipy.stats import wilcoxon, spearmanr
from sklearn.metrics import cohen_kappa_score
import matplotlib.pyplot as plt
import config as cfg

warnings.filterwarnings("ignore"); cfg.set_style()
OUT = cfg.RESULTS / "R1-4"; FIG = cfg.FIGURES / "R1-4"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
LOG = open(cfg.LOGS / "R1-4_01_Neftel_rescoring.log", "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.write(s + "\n")

# ---------------------------------------------------------------- gene sets
raw = pd.read_excel(cfg.NEFTEL_MMC2, header=None)
hdr = next(i for i in range(10) if raw.iloc[i].astype(str).str.contains("MES1|NPC2").any())
nef = raw.iloc[hdr + 1:].copy(); nef.columns = raw.iloc[hdr].astype(str).str.strip()
MODS = {st: sorted(set(nef[st].dropna().astype(str).str.strip())) for st in cfg.SUBTYPES6}
top = pd.read_csv(cfg.GEP_TOP50)
G6, G9 = set(top["GEP_6"].dropna()), set(top["GEP_9"].dropna())
EXCL = G6 | G9
rows = []
for st, genes in MODS.items():
    rows.append(dict(state=st, n_genes=len(genes), overlap_GEP6=len(set(genes) & G6),
                     overlap_GEP9=len(set(genes) & G9), overlap_union=len(set(genes) & EXCL),
                     genes_removed=", ".join(sorted(set(genes) & EXCL))))
ov = pd.DataFrame(rows); ov.to_csv(OUT / "overlap_Neftel_vs_GEP6_GEP9_top50.csv", index=False)
log("Overlap of Neftel meta-modules with GEP6/GEP9 top-50 genes\n" + ov.drop(columns="genes_removed").to_string(index=False))
for r in ov.itertuples():
    if r.overlap_union: log(f"  {r.state}: {r.genes_removed}")

# ---------------------------------------------------------------- data
ad = cfg.add_symbols(sc.read_h5ad(cfg.LEBLANC_H5AD))
for st, genes in MODS.items():
    miss = [g for g in genes if g not in ad.var_names]
    log(f"  {st}: {len(genes) - len(miss)}/{len(genes)} genes found" + (f"; missing {miss}" if miss else ""))
ad.obs["model"] = ad.obs["sample"].str.extract(r"_(tis|org|cell)_")[0].map({"tis": "Tissue", "org": "PDE", "cell": "GS"})
ad.obs["donor"] = ad.obs["patient"].astype(str)
U = pd.read_csv(cfg.USAGE_K16, sep="\t", index_col=0)
assert (U.index.values == ad.obs_names.values).all()
U = U.div(U.sum(1), axis=0); U.columns = [f"GEP{c}" for c in U.columns]

def score(gsets, tag):
    cols = []
    for st, genes in gsets.items():
        g = [x for x in genes if x in ad.var_names]
        sc.tl.score_genes(ad, g, score_name=f"{st}_{tag}", random_state=0)
        cols.append(f"{st}_{tag}")
    lab = ad.obs[cols].idxmax(axis=1).str.replace(f"_{tag}", "")
    return lab, cols

lab_full, cols_full = score(MODS, "full")
orig = ad.obs["Neftel_Subtype"].astype(str).str.replace("_like", "")
log(f"\nReproduction: re-computed full-list labels vs stored labels agree for "
    f"{(lab_full == orig).mean():.3%} of cells (kappa={cohen_kappa_score(orig, lab_full):.3f})")

MODS_X = {st: [g for g in genes if g not in EXCL] for st, genes in MODS.items()}
lab_x, cols_x = score(MODS_X, "noGEP69")
ad.obs["state_orig"] = orig; ad.obs["state_noGEP69"] = lab_x
cm = pd.crosstab(orig, lab_x).reindex(index=cfg.SUBTYPES6, columns=cfg.SUBTYPES6, fill_value=0)
kap = cohen_kappa_score(orig, lab_x)
log(f"\nOverlap-free vs original labels: agreement {(orig == lab_x).mean():.3%}, kappa={kap:.3f}")
log("Confusion (rows original, cols overlap-free)\n" + cm.to_string())
npc2_keep = cm.loc["NPC2", "NPC2"] / cm.loc["NPC2"].sum()
log(f"Original NPC2 cells still NPC2 after removal: {npc2_keep:.1%}")
cm.to_csv(OUT / "confusion_original_vs_overlap_free.csv")
r_npc2 = spearmanr(ad.obs["NPC2_full"], ad.obs["NPC2_noGEP69"]).correlation
log(f"Spearman rho NPC2 score full vs overlap-free (all cells): {r_npc2:.3f}")

# ---------------------------------------------------------------- per-donor analyses, both label sets
o = pd.concat([ad.obs[["sample", "model", "donor", "state_orig", "state_noGEP69", "NPC2_full", "NPC2_noGEP69"]], U], axis=1)
o = o[o.model.isin(["Tissue", "PDE"])]
res = []
for lab, scol in [("state_orig", "NPC2_full"), ("state_noGEP69", "NPC2_noGEP69")]:
    fr = o.groupby(["donor", "model"])[lab].apply(lambda x: (x == "NPC2").mean()).unstack()
    d = fr["PDE"] - fr["Tissue"]
    res.append(dict(labels=lab, analysis="NPC2 fraction PDE-Tissue", median=d.median(),
                    n_up=int((d > 0).sum()), n=len(d), p=wilcoxon(d).pvalue))
    for gep in ["GEP6", "GEP9"]:
        for md in ["Tissue", "PDE"]:
            rh = o[o.model == md].groupby("donor").apply(lambda g: spearmanr(g[gep], g[scol]).correlation)
            res.append(dict(labels=lab, analysis=f"rho({gep}, NPC2 score) in {md}", median=rh.median(),
                            n_up=int((rh > 0).sum()), n=len(rh), p=wilcoxon(rh).pvalue))
        for md in ["Tissue", "PDE"]:
            sub = o[o.model == md]
            tops = []
            for dn, g in sub.groupby("donor"):
                n = g[lab].value_counts(); m = g.groupby(lab)[gep].mean()
                m = m[n.reindex(m.index) >= cfg.MIN_CELLS_SUBTYPE]
                tops.append(m.idxmax())
            res.append(dict(labels=lab, analysis=f"donors where NPC2 has highest {gep} ({md})",
                            median=np.nan, n_up=int(sum(t == "NPC2" for t in tops)), n=len(tops), p=np.nan))
    # within-NPC2 GEP9 change per donor
    sub = o[o[lab] == "NPC2"]; n = sub.groupby(["donor", "model"]).size().unstack()
    keep = n.index[(n.get("Tissue", 0) >= cfg.MIN_CELLS_SUBTYPE) & (n.get("PDE", 0) >= cfg.MIN_CELLS_SUBTYPE)]
    for gep in ["GEP6", "GEP9"]:
        w = sub[sub.donor.isin(keep)].groupby(["donor", "model"])[gep].mean().unstack()
        d = w["PDE"] - w["Tissue"]
        res.append(dict(labels=lab, analysis=f"within-NPC2 {gep} PDE-Tissue", median=d.median(),
                        n_up=int((d > 0).sum()), n=len(d), p=wilcoxon(d).pvalue if len(d) >= 5 else np.nan))
res = pd.DataFrame(res)
log("\nKey per-donor NPC2 analyses with original vs overlap-free labels\n" + res.round(4).to_string(index=False))
res.to_csv(OUT / "per_donor_NPC2_analyses_original_vs_overlap_free.csv", index=False)
ad.obs[cols_full + cols_x + ["state_orig", "state_noGEP69"]].to_csv(OUT / "cell_scores_full_vs_overlap_free.csv.gz")

# ---------------------------------------------------------------- figure
fig, axs = plt.subplots(1, 3, figsize=(10, 3.1))
cmn = cm.div(cm.sum(1), axis=0)
im = axs[0].imshow(cmn.values, cmap="Blues", vmin=0, vmax=1)
for i in range(6):
    for j in range(6):
        axs[0].text(j, i, f"{cmn.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if cmn.values[i, j] > 0.5 else "black")
axs[0].set_xticks(range(6)); axs[0].set_xticklabels(cfg.SUBTYPES6, rotation=45)
axs[0].set_yticks(range(6)); axs[0].set_yticklabels(cfg.SUBTYPES6)
axs[0].set_xlabel("overlap-free label"); axs[0].set_ylabel("original label")
axs[0].set_title(f"State re-assignment (κ={kap:.2f})")
s = ad.obs.sample(20000, random_state=0)
axs[1].scatter(s["NPC2_full"], s["NPC2_noGEP69"], s=1, alpha=0.3, color="0.3", rasterized=True)
axs[1].set_xlabel("NPC2 score, full list"); axs[1].set_ylabel("NPC2 score, GEP6/9 genes removed")
axs[1].set_title(f"Spearman ρ = {r_npc2:.2f}")
for k, (lab, scol, c) in enumerate([("state_orig", "NPC2_full", "#4c72b0"), ("state_noGEP69", "NPC2_noGEP69", "#dd8452")]):
    for j, md in enumerate(["Tissue", "PDE"]):
        rh = o[o.model == md].groupby("donor").apply(lambda g: spearmanr(g["GEP9"], g[scol]).correlation)
        x = j * 1.0 + (k - 0.5) * 0.3
        axs[2].scatter(np.full(len(rh), x) + np.random.uniform(-0.05, 0.05, len(rh)), rh, s=12, color=c,
                       label=("original" if k == 0 else "overlap-free") if j == 0 else None)
axs[2].axhline(0, color="0.5", lw=0.8); axs[2].set_xticks([0, 1]); axs[2].set_xticklabels(["Tissue", "PDE"])
axs[2].set_ylabel("per-donor ρ (GEP9 usage, NPC2 score)"); axs[2].legend(frameon=False, fontsize=7)
axs[2].set_title("GEP9–NPC2 association per donor")
fig.tight_layout()
fig.savefig(FIG / "R1-4_Neftel_rescoring_overlap_free.pdf"); fig.savefig(FIG / "R1-4_Neftel_rescoring_overlap_free.png", dpi=300)
log("Done."); LOG.close()
