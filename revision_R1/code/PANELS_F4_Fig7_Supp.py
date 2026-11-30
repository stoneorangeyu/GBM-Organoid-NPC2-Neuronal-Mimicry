"""
EXACT-SIZE panels for Fig 7D (Fig7.ai: 6 pt labels, 4.06 pt P values, 3.05 pt legend) and for the new supplementary
figures that have no original layout (drawn for a 510 pt-wide page, content width 478 pt, 6 pt labels / 5 pt annotations):
  Fig7D  342 x 200 at (137.4, 190.3) in Fig7.ai          S7C  KM, all 16 GEPs   478 x 400
  S4A    Cell 2020 per donor      478 x 220               S5B  iHOTT per patient 478 x 150
  S7A/B  TCGA raw/partial + Cox   478 x 200               S8B/C spatial          478 x 165
Same data/statistics as PANELS_04, PANELS_06 and R2-5_01.
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from statsmodels.stats.multitest import multipletests
import config as cfg, figtools as ft

warnings.filterwarnings("ignore"); ft.final_rc(fs=6.0)
OUT = cfg.FIGURES / "panels_AI_final"; R = cfg.RESULTS

# ======================================================================== Fig 7D and S7C (Kaplan-Meier)
T = cfg.DATA / "TCGA-GBM"
exp = pd.read_csv(T / "Human__TCGA_GBM__UNC__RNAseq__HiSeq_RNA__01_28_2016__BI__Gene__Firehose_RSEM_log2.cct", sep="\t", index_col=0)
exp.index = [str(i).split("|")[0].strip().upper() for i in exp.index]; exp = exp[~exp.index.duplicated()]
exp = exp.T.groupby(exp.columns.str[:12].str.replace(".", "-").str.upper()).mean().T.apply(pd.to_numeric, errors="coerce").fillna(0)
clin = pd.read_csv(T / "Human__TCGA_GBM__MS__Clinical__Clinical__01_28_2016__BI__Clinical__Firehose.tsi.txt", sep="\t", index_col=0).T
clin.index = [str(i).replace(".", "-").strip()[:12].upper() for i in clin.index]
raw = clin["overallsurvival"].astype(str)
sv = pd.DataFrame({"Time": pd.to_numeric(raw.str.split(",").str[0], errors="coerce"),
                   "Event": pd.to_numeric(raw.str.split(",").str[1], errors="coerce")}, index=clin.index).dropna()
pts = sorted(set(exp.columns) & set(sv.index)); exp = exp[pts]; sv = sv.loc[pts]
z = exp.sub(exp.mean(1), axis=0).div(exp.std(1) + 1e-6, axis=0); top = pd.read_csv(cfg.GEP_TOP50)
for g in range(1, 17):
    s = z.loc[[x for x in top[f"GEP_{g}"].dropna().astype(str).str.upper() if x in z.index]].mean(0)
    sv[f"G{g}"] = np.where(s > s.median(), "High", "Low")
KM = pd.read_csv(R / "R1-6_R2-7" / "Fig7D_logrank_all16_BH.csv").set_index("GEP")
NAMES = {1: "GEP1: Hypoxia", 2: "GEP2: Dev. Signaling", 5: "GEP5: Cell Motility", 6: "GEP6: Neurogenesis",
         9: "GEP9: Synaptic Trans.", 16: "GEP16: Inflammation & Cytokine"}
COL = {"High": "#e74c3c", "Low": "#3498db"}
def km(ax, g, title, fp=4.06, fl=3.05, ylab=True, xlab=True):
    kmf = KaplanMeierFitter()
    for grp in ["High", "Low"]:
        mk = sv[f"G{g}"] == grp; kmf.fit(sv.Time[mk], sv.Event[mk], label=f"{grp} ({int(mk.sum())})")
        kmf.plot_survival_function(ax=ax, color=COL[grp], linewidth=0.7, ci_show=False)
    r = KM.loc[g]
    ax.text(0.5, 0.92, f"P = {r.logrank_p:.3f}", transform=ax.transAxes, fontsize=fp,
            color="darkred" if r.logrank_p < 0.05 else "black", fontweight="bold" if r.logrank_p < 0.05 else "normal")
    ax.text(0.5, 0.82, f"q = {r.q_BH16:.2f} (BH, 16 GEPs)", transform=ax.transAxes, fontsize=fp, color="0.3")
    ax.set_title(title, pad=2); ax.set_xlabel("Overall Survival (Days)" if xlab else ""); ax.set_ylabel("Survival Probability" if ylab else "")
    ax.grid(True, linestyle=":", alpha=0.5, lw=0.3); ax.legend(loc="lower left", fontsize=fl, handlelength=1.2)
c = ft.PtCanvas(342, 200)
for i, g in enumerate([1, 2, 5, 6, 9, 16]):
    r_, k = divmod(i, 3); ax = c.ax(28 + k * 107, 10 + r_ * 98, 92, 68); km(ax, g, NAMES[g], ylab=(k == 0), xlab=(r_ == 1))
c.save(OUT / "Fig7" / "Fig7D_KM_342x200pt")
c = ft.PtCanvas(478, 400)
for i, g in enumerate(range(1, 17)):
    r_, k = divmod(i, 4); ax = c.ax(30 + k * 112, 10 + r_ * 98, 98, 70); km(ax, g, f"GEP {g}", fp=5.0, fl=4.0, ylab=(k == 0), xlab=(r_ == 3))
c.save(OUT / "S7" / "S7C_KM_all16_478x400pt")

# ======================================================================== S7A/B (TCGA raw/partial correlation, adjusted Cox)
xl = pd.ExcelFile(R / "R1-6_R2-7" / "R1-6_R2-7_TCGA_statistics.xlsx"); B = xl.parse("GEP_vs_state_partial"); Cx = xl.parse("survival")
c = ft.PtCanvas(478, 200)
for k, (col, q, ttl) in enumerate([("pearson_r", "pearson_q", "Pearson r (original Fig 7C)"),
                                   ("partial_rho_purity_neuron", "q_purity_neuron", "Partial ρ | purity + normal neuron")]):
    ax = c.ax(30 + k * 112, 14, 80, 160)
    hm = B.pivot(index="GEP", columns="state", values=col).reindex(index=[f"GEP{i}" for i in range(1, 17)], columns=cfg.SUBTYPES6)
    qm = B.pivot(index="GEP", columns="state", values=q).reindex_like(hm)
    im = ax.imshow(hm.values, cmap="RdBu_r", vmin=-0.7, vmax=0.7, aspect="auto")
    for i in range(16):
        for j in range(6):
            if qm.values[i, j] < 0.05: ax.text(j, i, "*", ha="center", va="center", fontsize=ft.FL)
    ax.set_xticks(range(6)); ax.set_xticklabels(cfg.SUBTYPES6, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(16)); ax.set_yticklabels(hm.index); ax.set_title(ttl, pad=2)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(True)
cx = c.ax(250, 40, 4, 100); cb = plt.colorbar(im, cax=cx); cb.set_label("r / ρ"); cb.outline.set_linewidth(ft.LW); cb.ax.tick_params(width=ft.LW)
ax = c.ax(312, 14, 150, 160); y = np.arange(len(Cx))
ax.errorbar(Cx.HR_adj, y, xerr=[Cx.HR_adj - Cx.HR_adj_lo, Cx.HR_adj_hi - Cx.HR_adj], fmt="o", ms=2, color="k", ecolor="0.5", elinewidth=0.5, capsize=1)
ax.axvline(1, color="0.6", lw=0.5); ax.set_yticks(y); ax.set_yticklabels(Cx.GEP); ax.invert_yaxis()
ax.set_xlabel("HR per SD (adjusted)"); ax.set_title("Cox: age + sex + purity + IDH/G-CIMP", pad=2)
c.save(OUT / "S7" / "S7AB_TCGA_partial_Cox_478x200pt")

# ======================================================================== S4A (Cell 2020 per donor, all time points)
pb = pd.read_csv(R / "R1-1" / "Jacob_GEP_score_per_unit_timepoint.csv", dtype={"unit": str}).set_index(["unit", "tp"])
fr = pd.read_csv(R / "R1-1" / "Jacob_Neftel_fraction_per_unit_timepoint.csv", dtype={"unit": str}).set_index(["unit", "tp"])
UC = {"8036": "#1b9e77", "8165C": "#d95f02", "8165PV": "#e6ab02", "8167": "#7570b3"}; TP = ["Tumor", "2wk", "8wk", "24wk"]
TT = {"GEP1": "GEP 1: Hypoxia", "GEP2": "GEP 2: Dev. Signaling", "GEP6": "GEP 6: Neurogenesis", "GEP9": "GEP 9: Synaptic Trans."}
c = ft.PtCanvas(478, 220)
for r_, (tab, keys, ylab) in enumerate([(pb, ["GEP1", "GEP2", "GEP6", "GEP9"], "Mean score (all malignant)"),
                                        (fr, ["AC", "MES1", "NPC1", "NPC2"], "Fraction of malignant cells")]):
    for k, key in enumerate(keys):
        ax = c.ax(32 + k * 114, 12 + r_ * 106, 96, 74)
        for u, col in UC.items():
            s = tab.loc[u, key].reindex([t for t in TP if (u, t) in tab.index]); x = [TP.index(t) for t in s.index]
            ax.plot(x, s.values, "-o", color=col, ms=2, lw=0.6, label=u); ax.plot(x[:2], s.values[:2], "-", color=col, lw=1.4)
        ax.set_xticks(range(4)); ax.set_xticklabels(TP); ax.set_title(TT.get(key, f"{key}-like fraction"), pad=2)
        if k == 0: ax.set_ylabel(ylab)
        if r_ == 0 and k == 0: ax.legend(fontsize=ft.FL, loc="upper left")
c.save(OUT / "S4" / "S4A_Cell2020_per_donor_478x220pt")

# ======================================================================== S5B (iHOTT per patient)
cmp = pd.read_csv(R / "R2-5" / "malignant_fraction_per_patient_condition.csv", index_col=0)
P_ = pd.read_csv(R / "R2-5" / "iHOTT_GEP_per_patient.csv"); act = pd.read_csv(R / "R2-5" / "PBMC_activation_per_patient_lineage.csv")
c = ft.PtCanvas(478, 150)
ax = c.ax(30, 12, 110, 100); x = np.arange(len(cmp))
ax.bar(x - 0.18, cmp["Tumor"], 0.36, color="#377eb8", label="Tumor", edgecolor="k", lw=ft.LW)
ax.bar(x + 0.18, cmp["Tumor_PBMC"], 0.36, color="#e41a1c", label="Tumor + PBMC", edgecolor="k", lw=ft.LW)
ax.set_xticks(x); ax.set_xticklabels(cmp.index); ax.set_ylabel("Fraction malignant (consensus)"); ax.legend(loc="upper right")
ax.set_title("Malignant fraction of sorted tumor cells", pad=2)
ax = c.ax(175, 12, 120, 100); sub = P_[P_.cells.str.startswith("consensus")]; G = ["GEP1", "GEP2", "GEP6", "GEP9"]
for j, g in enumerate(G):
    for r in sub[sub.GEP == g].itertuples(): ax.plot([j - 0.15, j + 0.15], [r.tumor, r.tumor_pbmc], "-o", ms=2, lw=0.6, color="0.35")
ax.set_xticks(range(4)); ax.set_xticklabels(G); ax.set_ylabel("Mean score (left Tumor, right + PBMC)"); ax.set_title("Malignant cells, per patient", pad=2)
ax = c.ax(330, 12, 140, 100); ac = act[act.lineage.isin(["CD8 T", "CD4 T", "Myeloid", "B cell"])]; xx = 0; ticks = []
for (pid, lin), g in ac.groupby(["Patient_ID", "lineage"]):
    if set(g.cond) >= {"PBMC_Input", "Tumor_PBMC"}:
        v = g.set_index("cond").activation
        ax.plot([xx, xx + 0.4], [v["PBMC_Input"], v["Tumor_PBMC"]], "-o", ms=2, lw=0.6, color="#e41a1c"); ticks.append((xx + 0.2, f"{pid[-4:]}\n{lin}")); xx += 1
ax.set_xticks([t[0] for t in ticks]); ax.set_xticklabels([t[1] for t in ticks], fontsize=ft.FL)
ax.set_ylabel("Activation score\n(input → after co-culture)"); ax.set_title("PBMC activation", pad=2)
c.save(OUT / "S5" / "S5B_iHOTT_per_patient_478x150pt")

# ======================================================================== S8B/C (spatial, all sections)
D = R / "R1-6_spatial"; Tt = pd.read_csv(D / "spatial_per_tumour.csv", index_col=0); S = pd.read_csv(D / "spatial_per_section.csv")
Q = pd.read_csv(D / "spatial_per_tumour_tests.csv").set_index("test")
MODES = [("all", "all spots"), ("partial_neuron", "partial | neuron"), ("neuron_low", "neuron-low"), ("neuronlow_cnvhigh", "neuron-low & CNV-high")]
MC = ["#4c72b0", "#55a868", "#c44e52", "#8172b2"]
c = ft.PtCanvas(478, 165)
for k, gep in enumerate(["GEP9", "GEP6"]):
    ax = c.ax(32 + k * 170, 12, 150, 110)
    for j, st in enumerate(cfg.SUBTYPES6):
        for m, ((mode, lab), col) in enumerate(zip(MODES, MC)):
            v = Tt[f"{gep}~{st}|{mode}"].dropna(); x = j + (m - 1.5) * 0.18
            ax.scatter(np.full(len(v), x), v, s=1.5, color=col, alpha=0.75, label=lab if j == 0 else None, linewidths=0)
            ax.plot([x - 0.07, x + 0.07], [v.median()] * 2, color="k", lw=0.6)
            if Q.loc[f"{gep}~{st}|{mode}", "BH_q"] < 0.05 and v.median() > 0: ax.text(x, v.max() + 0.03, "*", ha="center", fontsize=ft.FL)
    ax.axhline(0, color="0.6", lw=0.4); ax.set_xticks(range(6)); ax.set_xticklabels([s + "-like" for s in cfg.SUBTYPES6], rotation=30, ha="right", rotation_mode="anchor")
    ax.set_ylabel(f"Per-tumor Spearman ρ ({gep} vs subtype)"); ax.set_title(f"{TT[gep]} — 12 tumors, 97 sections", pad=2)
    if k == 0: ax.legend(loc="upper left", fontsize=ft.FL, markerscale=2)
ax = c.ax(380, 12, 92, 110)
ax.scatter(S["GEP9~NPC2|all"], S["GEP9~NPC2|neuronlow_cnvhigh"], s=3, color="0.3", linewidths=0)
ax.axhline(0, color="0.6", lw=0.4); ax.axvline(0, color="0.6", lw=0.4); ax.plot([-0.5, 1], [-0.5, 1], ls="--", color="0.7", lw=0.5)
ax.set_xlabel("ρ(GEP9, NPC2), all spots"); ax.set_ylabel("ρ, neuron-low & CNV-high spots"); ax.set_title("Per section (n = 97)", pad=2)
c.save(OUT / "S8" / "S8BC_spatial_478x165pt")
print("Fig7D and supplementary exact-size panels saved")
