"""
Revision analysis — tissue -> PDE -> gliomasphere (GS) line, per patient.

The original Fig 5A-B treated each patient x region (and recurrences) as independent units and called the
GS lines "2D cell lines". In LeBlanc et al. the lines are gliomasphere (GS) lines grown in suspension
(NeuroCult NS-A + EGF/FGF2/heparin). Here:
  - unit = donor (regions and recurrence merged; >=20 malignant cells per sample, >=10 per donor-state),
  - only donors with all three arms (Tissue, PDE, GS),
  - fractional cNMF usage of GEP1/2/6/9, overall and within each Neftel state,
  - direction counts per donor; paired Wilcoxon reported only where n>=5 (minimum attainable p = 0.0625 at n=5,
    so these comparisons are descriptive).
Outputs: results/R1-2/, figures/R1-2/ (Fig 5B-style paired dot-and-line plot).
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, anndata as ad
from scipy.stats import wilcoxon
import matplotlib.pyplot as plt
import config as cfg

warnings.filterwarnings("ignore"); cfg.set_style()
plt.rcParams.update({"font.size": 11, "svg.fonttype": "none"})
OUT = cfg.RESULTS / "R1-2"; FIG = cfg.FIGURES / "R1-2"; OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
COL = {"MES1": "#E31A1C", "MES2": "#FB9A99", "AC": "#FF7F00", "OPC": "#6A3D9A", "NPC1": "#1F78B4", "NPC2": "#33A02C"}
ARMS = ["Tissue", "PDE", "GS"]; G = [f"GEP{k}" for k in cfg.KEY_GEPS]

obs = ad.read_h5ad(cfg.LEBLANC_H5AD, backed="r").obs.copy()
U = pd.read_csv(cfg.USAGE_K16, sep="\t", index_col=0); assert (U.index.values == obs.index.values).all()
U = U.div(U.sum(1), axis=0); U.columns = [f"GEP{c}" for c in U.columns]
obs["arm"] = obs["sample"].str.extract(r"_(tis|org|cell)_")[0].map({"tis": "Tissue", "org": "PDE", "cell": "GS"})
obs["state"] = obs.Neftel_Subtype.astype(str).str.replace("_like", ""); obs["donor"] = obs.patient.astype(str)
df = pd.concat([obs[["sample", "arm", "state", "donor"]], U[G]], axis=1)
ns = df.groupby("sample").size(); df = df[df["sample"].map(ns) >= cfg.MIN_CELLS_SAMPLE]
donors = [d for d, g in df.groupby("donor") if set(ARMS) <= set(g.arm)]
df = df[df.donor.isin(donors)]
print("donors with Tissue, PDE and GS:", donors)
print(df.groupby(["donor", "arm"]).size().unstack())

rows, vals = [], []
for st in ["All"] + cfg.SUBTYPES6:
    sub = df if st == "All" else df[df.state == st]
    n = sub.groupby(["donor", "arm"]).size().unstack().reindex(columns=ARMS)
    # sample means averaged per donor and arm (same weighting as the R2-2 pseudobulk and Fig 4/5 panels)
    m = sub.groupby(["donor", "arm", "sample"])[G].mean().groupby(["donor", "arm"]).mean().unstack("arm")
    for gep in G:
        for a0, a1 in [("Tissue", "PDE"), ("PDE", "GS"), ("Tissue", "GS")]:
            ok = (n[a0] >= cfg.MIN_CELLS_SUBTYPE) & (n[a1] >= cfg.MIN_CELLS_SUBTYPE)
            d = (m.loc[ok[ok].index, (gep, a1)] - m.loc[ok[ok].index, (gep, a0)]).dropna()
            rows.append(dict(state=st, GEP=gep, contrast=f"{a0}->{a1}", n_donors=len(d), median_delta=d.median() if len(d) else np.nan,
                             n_up=int((d > 0).sum()), n_down=int((d < 0).sum()),
                             wilcoxon_p=wilcoxon(d).pvalue if len(d) >= 5 and (d != 0).any() else np.nan))
        for dn in m.index:
            for a in ARMS:
                if n.loc[dn, a] >= cfg.MIN_CELLS_SUBTYPE:
                    vals.append(dict(state=st, GEP=gep, donor=dn, arm=a, usage=m.loc[dn, (gep, a)], n_cells=int(n.loc[dn, a])))
R = pd.DataFrame(rows); V = pd.DataFrame(vals)
R.to_csv(OUT / "Tissue_PDE_GS_per_donor_tests.csv", index=False); V.to_csv(OUT / "Tissue_PDE_GS_per_donor_values.csv", index=False)
print(R[R.contrast == "PDE->GS"].round(4).to_string(index=False))

# ---- figure in the style of original Fig 5B (paired dot-and-line by state)
fig, axs = plt.subplots(1, 4, figsize=(16, 4.2), sharey=False)
titles = {"GEP1": "GEP 1: Hypoxia", "GEP2": "GEP 2: Dev. Signaling", "GEP6": "GEP 6: Neurogenesis", "GEP9": "GEP 9: Synaptic Trans."}
for ax, gep in zip(axs, G):
    for st in cfg.SUBTYPES6:
        v = V[(V.state == st) & (V.GEP == gep)]
        for dn, g in v.groupby("donor"):
            g = g.set_index("arm").reindex(ARMS)
            ax.plot(range(3), g.usage.values, "-o", color=COL[st], ms=3.5, lw=0.8, alpha=0.85)
    ax.set_xticks(range(3)); ax.set_xticklabels(["Primary\nTissue", "Explant\n(PDE)", "Gliomasphere\nline"])
    ax.set_title(titles[gep]); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.set_xlim(-0.3, 2.3)
axs[0].set_ylabel("Mean usage (per patient, by subtype)")
from matplotlib.lines import Line2D
axs[-1].legend(handles=[Line2D([], [], color=COL[s], marker="o", label=s) for s in cfg.SUBTYPES6],
               title=f"Subtype (n = {len(donors)} patients)", frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
fig.tight_layout()
for ext in ["svg", "png", "pdf"]:
    fig.savefig(FIG / f"Fig5B_revised_Tissue_PDE_GS_per_patient.{ext}", dpi=300)
print("saved")
