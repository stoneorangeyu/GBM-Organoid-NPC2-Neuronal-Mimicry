"""
Memory-safe conversion of the iHOTT counts matrix (MatrixMarket, genes x cells, 181M non-zeros)
to a cells x genes sparse h5ad with the authors' metadata attached. Streams the file in chunks
so it runs with <3 GB RAM.
Usage: python R2-5_00_iHOTT_mtx_to_h5ad.py <counts_matrix.mtx.gz> <out.h5ad>
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gzip, numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad
import config as cfg

src = sys.argv[1] if len(sys.argv) > 1 else str(cfg.DATA / "iHOTT" / "counts_matrix.mtx.gz")
dst = sys.argv[2] if len(sys.argv) > 2 else str(cfg.DATA / "iHOTT" / "iHOTT_counts.h5ad")
D = cfg.DATA / "iHOTT"
with gzip.open(src, "rt") as f:
    f.readline(); line = f.readline()
    while line.startswith("%"): line = f.readline()
    ng, nc, nnz = map(int, line.split())
blocks = []
reader = pd.read_csv(src, sep=" ", comment="%", header=None, skiprows=2, names=["g", "c", "v"],
                     dtype={"g": np.int32, "c": np.int32, "v": np.float32}, chunksize=20_000_000)
for i, ch in enumerate(reader):
    blocks.append(sp.csr_matrix((ch.v.values, (ch.c.values - 1, ch.g.values - 1)), shape=(nc, ng), dtype=np.float32))
    print("chunk", i, flush=True)
X = blocks[0]
for b in blocks[1:]: X = X + b
del blocks
bc = pd.read_csv(D / "counts_barcodes.tsv.gz", header=None)[0].astype(str).values
ft = pd.read_csv(D / "counts_features.tsv.gz", header=None, sep="\t")
meta = pd.read_csv(D / "meta.tsv", sep="\t", index_col=0)
a = ad.AnnData(X=X, obs=meta.reindex(bc), var=pd.DataFrame(index=ft[1 if ft.shape[1] > 1 else 0].astype(str).str.upper().values))
a.obs_names = bc; a.var_names_make_unique()
print(a, "metadata matched:", a.obs.Patient_ID.notna().mean())
a.write_h5ad(dst, compression="gzip")
