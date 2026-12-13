"""Plan B shared helpers: load harmonised datasets and references, gene universe,
within-sample percentiles, reference marker selection (plan sections 1-3).

All scores are based on within-sample ranks, so the value type of each dataset
(counts, FPKM, log2 array signal) does not matter.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "修订分析/data_ext/B"
REF = B / "ref"
OUT = ROOT / "修订分析/结果/s23_planB"
OUT.mkdir(parents=True, exist_ok=True)

MATURITY = ["MYH11", "DES", "LMOD1", "MYOCD", "CNN1", "SMTN", "ACTG2"]
IN_VIVO = {"GSE38003"}
ARRAY = {"E-MTAB-7346", "GSE116845", "GSE13168", "GSE146374", "GSE18038", "GSE34313",
         "GSE35643", "GSE45251", "GSE5145", "GSE57764", "GSE58657", "GSE63383"}

# Madissoon classes used for marker selection (plan section 2); subtypes and
# not_in_plan columns are not used as separate classes
CLASS_OF_ROLE = {"airway_ASM": "airway_ASM", "pulmonary_vascular_SMC": "pulm_vasc_SMC",
                 "systemic_arterial_SMC": "syst_art_SMC", "pericyte": "pericyte",
                 "myofibroblast": "myofibroblast", "fibroblast_merged": "fibroblast"}


def load_datasets(roles=("baseline", "vehicle")):
    """Return {acc: (expr genes x samples, samples table)} for included samples with given roles."""
    out = {}
    for d in sorted(B.glob("*/expr.tsv.gz")):
        acc = d.parent.name
        s = pd.read_csv(d.parent / "samples.tsv", sep="\t", dtype=str)
        s = s[s.included.str.lower() == "true"]
        if roles is not None:
            s = s[s.role.isin(roles)]
        if s.empty:
            continue
        e = pd.read_csv(d, sep="\t", index_col=0)
        e = e.loc[~e.index.isna(), s.gsm.tolist()]
        out[acc] = (e.groupby(level=0).max(), s.set_index("gsm"))
    return out


def load_madissoon():
    c = pd.read_csv(REF / "madissoon_pseudobulk_counts.tsv.gz", sep="\t", index_col=0)
    m = pd.read_csv(REF / "madissoon_meta.tsv", sep="\t").set_index("column")
    m = m[m.plan_role.isin(CLASS_OF_ROLE)]
    m["cls"] = m.plan_role.map(CLASS_OF_ROLE)
    return c[m.index], m


def load_hlca():
    c = pd.read_csv(REF / "hlca_pseudobulk_counts.tsv.gz", sep="\t", index_col=0)
    m = pd.read_csv(REF / "hlca_meta.tsv", sep="\t").set_index("column")
    return c[m.index], m


def universe(datasets, refs, drop=()):
    """Genes present in every dataset (row present) and every reference matrix."""
    sets = [set(e.index) for a, (e, _) in datasets.items() if a not in drop]
    sets += [set(r.index) for r in refs]
    return sorted(set.intersection(*sets))


def pct(x, genes):
    """Within-sample percentile (0-100, average ranks) over the gene universe."""
    x = x.loc[genes]
    return x.rank(pct=True) * 100


def logcpm(c):
    return np.log2(c / c.sum() * 1e6 + 1)


def select_markers(counts, meta, genes, n=50, min_cpm=10, exclude_donor=None):
    """One-vs-rest on donor pseudobulk logCPM: class mean minus mean of the other
    class means; top n with class-mean CPM >= min_cpm, restricted to `genes`."""
    m = meta if exclude_donor is None else meta[meta.donor != exclude_donor]
    lc = logcpm(counts[m.index]).loc[genes]
    cpm = (counts[m.index] / counts[m.index].sum() * 1e6).loc[genes]
    means = lc.T.groupby(m.cls).mean().T
    cpm_means = cpm.T.groupby(m.cls).mean().T
    sets = {}
    for k in means.columns:
        fc = means[k] - means.drop(columns=k).mean(axis=1)
        ok = fc[cpm_means[k] >= min_cpm].sort_values(ascending=False)
        sets[k] = ok.index[:n].tolist()
    return sets


def scores(p, sets):
    """Cell identity scores: mean percentile of each marker set (samples x classes)."""
    return pd.DataFrame({k: p.loc[v].mean() for k, v in sets.items()})


def identity_index(sc):
    return sc["airway_ASM"] - sc[["fibroblast", "myofibroblast"]].max(axis=1)
