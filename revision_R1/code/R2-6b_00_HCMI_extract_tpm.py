"""
Build a gene x sample TPM matrix for the HCMI-CMDC brain cohort from the GDC
STAR 'augmented_star_gene_counts.tsv' files (column tpm_unstranded).
Standard library only, so it runs on any machine with Python 3.

Input : data/HCMI/Brain/gdc_sample_sheet.2026-06-04.tsv and the per-file folders
Output: Revision_R1/results/R2-6b/HCMI_brain_tpm_unstranded.tsv
        columns: gene_id, gene_name, gene_type, then one column per sample named
        "<Case ID>|<Sample ID>|<Specimen Type>|<Tumor Descriptor>"
"""
import csv, glob, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import config as cfg
    BRAIN = cfg.DATA / "HCMI" / "Brain"; OUT = cfg.RESULTS / "R2-6b"
except Exception:                                   # fallback without pandas/config
    BRAIN = Path("data/HCMI/Brain"); OUT = Path("Revision_R1/results/R2-6b")
OUT.mkdir(parents=True, exist_ok=True)
os.chdir(BRAIN)

rows = list(csv.DictReader(open("gdc_sample_sheet.2026-06-04.tsv"), delimiter="\t"))
path = {os.path.basename(f): f for f in glob.glob("**/*.rna_seq.augmented_star_gene_counts.tsv", recursive=True)}
genes, cols, data = None, [], []
for r in rows:
    tpm, names = {}, []
    for line in open(path[r["File Name"]]):
        if line.startswith(("#", "N_", "gene_id")):
            continue
        p = line.rstrip("\n").split("\t")
        names.append((p[0], p[1], p[2])); tpm[p[0]] = p[6]
    genes = genes or names
    cols.append(f"{r['Case ID']}|{r['Sample ID']}|{r['Specimen Type']}|{r['Tumor Descriptor']}")
    data.append(tpm)
with open(OUT / "HCMI_brain_tpm_unstranded.tsv", "w") as w:
    w.write("gene_id\tgene_name\tgene_type\t" + "\t".join(cols) + "\n")
    for g in genes:
        w.write("\t".join(g) + "\t" + "\t".join(d[g[0]] for d in data) + "\n")
print(len(genes), "genes x", len(cols), "samples")
