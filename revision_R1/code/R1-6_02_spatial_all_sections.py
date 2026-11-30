"""
Revision analysis — spatial co-localisation across ALL GBM-space Visium sections
(replaces the single-section Fig 5C, AT15-BRA-4-FO-A2-S21).

For every section (data/GBM-Space/spatial_data_visium/anndata/*.h5ad):
  - in-tissue spots, library-size normalisation + log1p
  - spot scores (sc.tl.score_genes): GEP1/2/6/9 (Table S1 top-50), six Neftel states (mmc2),
    NEURON_normal (11 pan-neuronal markers, no GEP6/GEP9 genes), and a CNV proxy
    (mean expression of chr7 genes minus chr10 genes; +7/-10 is the commonest GBM CNA)
  - Spearman rho of GEP6/GEP9 with NPC2 (and other states) in
      (a) all spots, (b) all spots partialled on NEURON_normal,
      (c) neuron-low spots (NEURON_normal < section median),
      (d) neuron-low AND CNV-high spots (CNV proxy > section median)
Section results are averaged per tumour (patient ID = first token of the file name) and the
per-tumour values tested against 0 (Wilcoxon signed-rank; tumour = unit).

Runs on the workstation (needs scanpy); results -> Revision_R1/results/R1-6_spatial/.
Inputs prepared in the cloud: results/R1-6_spatial/neftel_modules.csv, chr7_chr10_genes.csv.
"""
import sys, glob, os, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, scanpy as sc
from scipy.stats import spearmanr, pearsonr, wilcoxon
import config as cfg

warnings.filterwarnings("ignore")
OUT = cfg.RESULTS / "R1-6_spatial"; OUT.mkdir(parents=True, exist_ok=True)
SP = Path(os.environ.get("GBM_SPATIAL_DIR", cfg.DATA / "GBM-Space" / "spatial_data_visium" / "anndata"))
files = sorted(glob.glob(str(SP / "*.h5ad")))
start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
stop = int(sys.argv[2]) if len(sys.argv) > 2 else len(files)

top = pd.read_csv(cfg.GEP_TOP50)
GEPS = {f"GEP{k}": [str(g).upper() for g in top[f"GEP_{k}"].dropna()] for k in cfg.KEY_GEPS}
NEF = pd.read_csv(OUT / "neftel_modules.csv")
STATES = {st: [str(g).upper() for g in NEF[st].dropna()] for st in cfg.SUBTYPES6}
NEUR = {"RBFOX3", "SYT1", "GAD1", "GAD2", "SLC17A7", "NEFL", "NEFM", "GABRA1", "SYN1", "CAMK2A", "NRGN", "SNAP25"}
NEUR = sorted(NEUR - set(GEPS["GEP6"]) - set(GEPS["GEP9"]))
pos = pd.read_csv(OUT / "chr7_chr10_genes.csv", index_col=0)
CHR7, CHR10 = set(pos.index[pos.chromosome == "chr7"]), set(pos.index[pos.chromosome == "chr10"])

def pr(x, y, z):
    """partial Spearman of x,y given z"""
    r = pd.DataFrame(dict(x=x, y=y, z=z)).rank()
    rx = r.x - np.polyval(np.polyfit(r.z, r.x, 1), r.z); ry = r.y - np.polyval(np.polyfit(r.z, r.y, 1), r.z)
    return pearsonr(rx, ry)[0]

rows = []
for f in files[start:stop]:
    name = os.path.basename(f).replace(".h5ad", "")
    out_f = OUT / "per_section" / f"{name}.csv"
    if out_f.exists():
        continue
    try:
        # read only X / obs / var (skip the large H&E images stored in uns)
        import h5py, anndata as ad
        from anndata.experimental import read_elem
        with h5py.File(f, "r") as h:
            obs = read_elem(h["obs"]); var = read_elem(h["var"])
            keep = np.flatnonzero(obs.in_tissue.values == 1) if "in_tissue" in obs else np.arange(len(obs))
            X = read_elem(h["X"])[keep].astype(np.float32)          # float32 to fit 4 GB RAM
        a = ad.AnnData(X=X, obs=obs.iloc[keep].copy(), var=var); del X
        a.var_names = a.var_names.astype(str).str.upper(); a.var_names_make_unique()
        sc.pp.filter_cells(a, min_counts=500)
        sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
        for k, g in {**GEPS, **STATES, "NEURON_normal": NEUR}.items():
            gg = [x for x in g if x in a.var_names]
            sc.tl.score_genes(a, gg, score_name=k, random_state=0)
        g7 = [x for x in a.var_names if x in CHR7]; g10 = [x for x in a.var_names if x in CHR10]
        Xd = a.X
        m7 = np.asarray(Xd[:, a.var_names.get_indexer(g7)].mean(1)).ravel()
        m10 = np.asarray(Xd[:, a.var_names.get_indexer(g10)].mean(1)).ravel()
        o = a.obs.copy(); o["CNV_proxy"] = m7 - m10
        neur_low = o.NEURON_normal < o.NEURON_normal.median()
        cnv_hi = o.CNV_proxy > o.CNV_proxy.median()
        res = dict(section=name, tumour=name.split("-")[0], n_spots=len(o),
                   n_neuronlow=int(neur_low.sum()), n_neuronlow_cnvhigh=int((neur_low & cnv_hi).sum()),
                   rho_CNVproxy_vs_neuron=spearmanr(o.CNV_proxy, o.NEURON_normal).correlation)
        for gep in ["GEP6", "GEP9", "GEP1", "GEP2"]:
            res[f"rho_{gep}_neuron"] = spearmanr(o[gep], o.NEURON_normal).correlation
            for st in cfg.SUBTYPES6:
                res[f"{gep}~{st}|all"] = spearmanr(o[gep], o[st]).correlation
                res[f"{gep}~{st}|partial_neuron"] = pr(o[gep], o[st], o.NEURON_normal)
                res[f"{gep}~{st}|neuron_low"] = spearmanr(o.loc[neur_low, gep], o.loc[neur_low, st]).correlation
                sel = neur_low & cnv_hi
                res[f"{gep}~{st}|neuronlow_cnvhigh"] = spearmanr(o.loc[sel, gep], o.loc[sel, st]).correlation if sel.sum() >= 30 else np.nan
        out_f.parent.mkdir(exist_ok=True)
        pd.DataFrame([res]).to_csv(out_f, index=False)
        print(name, len(o), "spots", f"GEP9~NPC2 all {res['GEP9~NPC2|all']:.2f} | neuron-low {res['GEP9~NPC2|neuron_low']:.2f}", flush=True)
        del a
    except Exception as ex:
        print("FAILED", name, ex, flush=True)

# ---------------------------------------------------------------- summary (when all sections done)
parts = sorted(glob.glob(str(OUT / "per_section" / "*.csv")))
if len(parts) == len(files):
    S = pd.concat([pd.read_csv(p) for p in parts])
    S.to_csv(OUT / "spatial_per_section.csv", index=False)
    T = S.drop(columns=["section"]).groupby("tumour").mean()
    T["n_sections"] = S.groupby("tumour").size()
    T.to_csv(OUT / "spatial_per_tumour.csv")
    rows = []
    for col in [c for c in T.columns if "~" in c]:
        v = T[col].dropna()
        rows.append(dict(test=col, n_tumours=len(v), median_rho=v.median(), n_positive=int((v > 0).sum()),
                         wilcoxon_p=wilcoxon(v).pvalue if len(v) >= 5 else np.nan))
    R = pd.DataFrame(rows)
    from statsmodels.stats.multitest import multipletests
    R["BH_q"] = multipletests(R.wilcoxon_p.fillna(1), method="fdr_bh")[1]
    R.to_csv(OUT / "spatial_per_tumour_tests.csv", index=False)
    print(R[R.test.str.contains("NPC2")].round(4).to_string(index=False))
