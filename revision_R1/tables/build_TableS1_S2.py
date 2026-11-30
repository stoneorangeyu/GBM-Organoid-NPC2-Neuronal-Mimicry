"""
Supplementary Tables S1 and S2 for the revision (content unchanged from the original submission):
  S1  top-50 genes of each cNMF GEP   (data/Table_S1_GEP_Top50_Genes.csv)
  S2  GO:BP / KEGG enrichment per GEP (data/Table_S2_GEPs_Enrichment.xlsx; the last sheet, originally named
      'GEPs_Enrichment', holds GEP16 and is renamed 'GEP_16_Enrichment')
A README sheet with the legend is added to each workbook.
"""
import os
from pathlib import Path
import pandas as pd
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

SRC = Path(os.environ.get("GBM_TABLE_SRC", Path(__file__).resolve().parent.parent.parent / "data"))
OUT = Path(__file__).resolve().parent

def fmt(w):
    for ws in w.book.worksheets:
        for c in ws[1]: c.font = Font(bold=True)
        for col in ws.columns:
            L = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
            ws.column_dimensions[get_column_letter(col[0].column)].width = min(max(9, L + 2), 90 if ws.title == "README" else 40)
        ws.freeze_panes = "A2"

t1 = pd.read_csv(SRC / "Table_S1_GEP_Top50_Genes.csv"); t1.index = range(1, len(t1) + 1); t1.index.name = "rank"
with pd.ExcelWriter(OUT / "Supplementary_Table_S1_GEP_top50_genes.xlsx", engine="openpyxl") as w:
    pd.DataFrame({"Supplementary Table S1": [
        "Top 50 defining genes of each of the 16 cNMF gene expression programs (GEPs) identified in discovery-cohort malignant cells (Cancer Cell 2022, GSE173278).",
        "Genes are ranked by their Z-score-normalized cNMF gene-spectrum weight (rank 1 = highest), as described in Methods. GEP annotations: GEP1 hypoxia, GEP2 developmental signaling, GEP6 neurogenesis, GEP9 synaptic transmission (see Fig. 4D)."]}
                 ).to_excel(w, sheet_name="README", index=False)
    t1.to_excel(w, sheet_name="GEP_top50_genes")
    fmt(w)

sh = pd.read_excel(SRC / "Table_S2_GEPs_Enrichment.xlsx", sheet_name=None)
with pd.ExcelWriter(OUT / "Supplementary_Table_S2_GEP_enrichment.xlsx", engine="openpyxl") as w:
    pd.DataFrame({"Supplementary Table S2": [
        "Functional enrichment (GO Biological Process and KEGG; g:Profiler) of the top 50 genes of each GEP (Supplementary Table S1), one sheet per GEP (top 10 terms; FDR < 0.05).",
        "Columns as exported by g:Profiler: source, term ID (native), term name, adjusted p_value, term_size, query_size, intersection_size, effective_domain_size, precision, recall, parents."]}
                 ).to_excel(w, sheet_name="README", index=False)
    for k, v in sh.items():
        v.to_excel(w, sheet_name="GEP_16_Enrichment" if k == "GEPs_Enrichment" else k, index=False)
    fmt(w)
print("saved S1/S2")
