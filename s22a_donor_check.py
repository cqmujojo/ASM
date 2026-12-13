"""Plan B data prep (s22a): expression-based donor checks used for de-duplication decisions.

Not a genotype test. Donor-specific residual profiles (log expression centred within each
dataset x treatment group, 1000 most variable expressed genes) are correlated across samples.
Within GSE58434, albuterol samples match their own donor's baseline (r 0.76-0.98) but vitamin-D
samples often do not, so cross-dataset matches are supportive only. Sex genes (XIST, RPS4Y1,
DDX3Y) are reported as a harder check. Output: data_ext/B/_donor_check.txt

    .venv-revision/Scripts/python -I 修订分析/scripts/s22a_donor_check.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "原始数据+代码+结果/结果/00_rawdata"
DL = ROOT / "修订分析/data_ext/B/_dl"
pd.set_option("display.width", 250)
log = []

ann = pd.read_csv(RAW / "GSE119580/Human.GRCh38.p13.annot.tsv.gz", sep="\t", index_col=0, usecols=["GeneID", "Symbol"])
c = pd.read_csv(RAW / "GSE58434/GSE58434_raw_counts_GRCh38.p13_NCBI.tsv.gz", sep="\t", index_col=0)
c = c.groupby(ann.Symbol.reindex(c.index).values).sum()
c = c / c.sum() * 1e6
m = pd.read_csv(DL / "GSE58434/geo_samples.tsv", sep="\t", index_col=0)
c.columns = (m["ch:donor"] + "|" + m["ch:treatment"].str[:3]).reindex(c.columns).values

t = pd.read_csv(DL / "GSE94335/gene_tpm_by_ensembl.tsv.gz", sep="\t", index_col=0)
e2s = pd.read_csv(DL / "GSE94335/ens2sym_sleuth.tsv", sep="\t").drop_duplicates("ens_gene").set_index("ens_gene").ext_gene
t = t.groupby(e2s.reindex(t.index).values).sum()
t.columns = [x.split("_")[-1] + "|" + ("BUD" if "BUD" in x else "veh") for x in t.columns]

f = pd.read_csv(DL / "GSE52778/GSE52778_All_Sample_FPKM_Matrix.txt.gz", sep=" ")
f = f.groupby("gene_short_name")[[x for x in f if "_LL" in x]].sum()
f.columns = ["LL" + x.split("_LL")[1] + "|" + x.split("_LL")[0] for x in f.columns]
f = f[sorted(f.columns)]

SEX = ["XIST", "RPS4Y1", "DDX3Y"]
log += ["== sex genes, GSE58434 baseline (CPM)", c.reindex(SEX)[[x for x in c if x.endswith("Bas")]].T.round(1).to_string(),
        "\n== sex genes and glucocorticoid markers, GSE52778 (FPKM)",
        f.reindex(SEX + ["FKBP5", "TSC22D3", "PER1"]).T.round(1).to_string(),
        "\n== sex genes, GSE94335 (TPM)", t.reindex(SEX).T.round(1).sort_index().to_string()]

genes = c.index.intersection(t.index).intersection(f.index)


def resid(x):
    x = np.log2(x.loc[genes] + 1)
    grp = [s.split("|")[1] for s in x.columns]
    return x.T.groupby(grp).transform(lambda d: d - d.mean()).T


rc, rt, rf = resid(c), resid(t), resid(f)
ok = ((np.log2(c.loc[genes] + 1).mean(axis=1) > 3) & (np.log2(t.loc[genes] + 1).mean(axis=1) > 3)
      & (np.log2(f.loc[genes] + 1).mean(axis=1) > 2))
v = rc[ok].std(axis=1).sort_values(ascending=False).index[:1000]
bas = rc.loc[v, [s for s in rc if s.endswith("Bas")]]


def best(X, ref, name):
    r = pd.DataFrame({s: [X.loc[v, s].corr(ref[d]) for d in ref] for s in X}, index=ref.columns).T
    out = r.apply(lambda row: f"{row.idxmax()} r={row.max():.2f} | 2nd r={row.drop(row.idxmax()).max():.2f}", axis=1)
    log.extend([f"\n== {name}", out.sort_index().to_string()])


best(rc[[s for s in rc if not s.endswith("Bas")]], bas, "GSE58434 treated -> best GSE58434 baseline (self-check)")
best(rt, bas, "GSE94335 -> best GSE58434 baseline")
best(rf, bas, "GSE52778 -> best GSE58434 baseline")
best(rt[[s for s in rt if s.endswith("BUD")]], rt.loc[v, [s for s in rt if s.endswith("veh")]],
     "GSE94335 budesonide -> best GSE94335 vehicle (pairing check vs Kan 2019 Table E1)")
(ROOT / "修订分析/data_ext/B/_donor_check.txt").write_text("\n".join(log), encoding="utf-8")
print("\n".join(log))
