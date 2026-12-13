"""Plan B H1-H3 on baseline/vehicle samples.

H1 cultured vs in vivo (maturity score, ASM identity index; dataset medians, one-sided Wilcoxon)
H2 share of samples whose fibroblast/myofibroblast score exceeds the airway ASM score
H3 ICC of the identity index across cultured datasets (random intercept), cluster bootstrap CI
Variants: primary (Madissoon top 50), top 30 / top 100, HLCA reference (plan section 5).

    .venv-revision/Scripts/python -I 修订分析/scripts/s23b_h1_h3.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s23_common import (ARRAY, IN_VIVO, MATURITY, OUT, identity_index, load_datasets,
                        load_hlca, load_madissoon, logcpm, pct, scores, select_markers,
                        universe)

warnings.filterwarnings("ignore")
rng = np.random.default_rng(1)
log = []
ds = load_datasets()
mc, mm = load_madissoon()
hc, hm = load_hlca()
genes = universe(ds, [mc, hc])
mat = [g for g in MATURITY if g in genes]
log.append(f"universe {len(genes)} genes; maturity genes used {mat} (MYOCD absent from universe)")

# HLCA classes for the sensitivity reference (smooth muscle not split airway/vascular)
HCLS = {"Smooth muscle": "airway_ASM", "Myofibroblasts": "myofibroblast", "Pericytes": "pericyte",
        "Adventitial fibroblasts": "fibroblast", "Alveolar fibroblasts": "fibroblast",
        "Peribronchial fibroblasts": "fibroblast"}
hm = hm[hm.celltype.isin(HCLS)].assign(cls=lambda d: d.celltype.map(HCLS))

variants = {"primary": (mc, mm, 50), "top30": (mc, mm, 30), "top100": (mc, mm, 100),
            "HLCA": (hc, hm, 50)}

pcts = {a: pct(e, genes) for a, (e, _) in ds.items()}
rows = []
for a, (e, s) in ds.items():
    p = pcts[a]
    for g in s.index:
        rows.append({"dataset": a, "gsm": g, "in_vivo": a in IN_VIVO, "array": a in ARRAY,
                     "disease": s.loc[g, "disease"], "donor": s.loc[g, "donor_id"],
                     "maturity": p.loc[mat, g].mean()})
samp = pd.DataFrame(rows).set_index("gsm")
for v, (c, m, n) in variants.items():
    sets = select_markers(c, m, genes, n=n)
    for a in ds:
        sc = scores(pcts[a], sets)
        samp.loc[sc.index, f"ii_{v}"] = identity_index(sc)
        if v == "primary":
            for k in sc.columns:
                samp.loc[sc.index, f"sc_{k}"] = sc[k]
samp.to_csv(OUT / "B_sample_scores.csv")

# Madissoon airway ASM pseudobulk as a descriptive in vivo maturity anchor (not a test)
asm_cols = mm.index[mm.cls == "airway_ASM"]
log.append(f"Madissoon airway ASM pseudobulk maturity (descriptive): median "
           f"{pct(mc[asm_cols], genes).loc[mat].mean().median():.1f}")

def h1(col, sub):
    d = sub.groupby("dataset").agg(v=(col, "median"), iv=("in_vivo", "first"), n=(col, "size"))
    cult, viv = d[~d.iv].v, d[d.iv].v
    p = stats.mannwhitneyu(viv, cult, alternative="greater").pvalue
    cs, vs = sub[~sub.in_vivo][col], sub[sub.in_vivo][col]
    auc = stats.mannwhitneyu(vs, cs).statistic / (len(vs) * len(cs))
    above = (cult >= viv.min()).sum()
    return (f"{col}: in vivo dataset median {viv.round(1).tolist()}; cultured dataset medians "
            f"median {cult.median():.1f} (range {cult.min():.1f} to {cult.max():.1f}); "
            f"cultured datasets >= in vivo: {above}/{len(cult)}; dataset-level one-sided P = {p:.3g}; "
            f"sample-level AUC (in vivo > cultured) = {auc:.3f}"), d

log.append("\n== H1 (all baseline samples)")
for col in ["maturity", "ii_primary", "ii_top30", "ii_top100", "ii_HLCA"]:
    txt, d = h1(col, samp)
    log.append(txt)
    if col in ("maturity", "ii_primary"):
        d.to_csv(OUT / f"B_H1_dataset_{col}.csv")
log.append("-- sensitivity: RNA-seq/CAGE only")
for col in ["maturity", "ii_primary"]:
    log.append(h1(col, samp[~samp.array])[0])
log.append("-- sensitivity: maturity without MYH11")
samp["maturity_noMYH11"] = [pcts[a].loc[[g for g in mat if g != "MYH11"], i].mean()
                            for i, a in zip(samp.index, samp.dataset)]
log.append(h1("maturity_noMYH11", samp)[0])
log.append("-- post hoc: universe without GSE13168 (U133A shrinks universe)")
g2 = universe(ds, [mc, hc], drop=("GSE13168",))
s2 = select_markers(mc, mm, g2)
alt = samp[samp.dataset != "GSE13168"].copy()
for a in ds:
    if a == "GSE13168":
        continue
    alt.loc[ds[a][0].columns, "ii_u2"] = identity_index(scores(pct(ds[a][0], g2), s2))
log.append(h1("ii_u2", alt)[0])

log.append("\n== H2 (identity index < 0, i.e. fibroblast or myofibroblast score > airway ASM score)")
h2 = samp.groupby("dataset").agg(n=("ii_primary", "size"), neg=("ii_primary", lambda x: (x < 0).sum()),
                                 fib_gt=("sc_fibroblast", "median"), myo=("sc_myofibroblast", "median"),
                                 asm=("sc_airway_ASM", "median"), vasc=("sc_pulm_vasc_SMC", "median"),
                                 iv=("in_vivo", "first"))
h2.round(1).to_csv(OUT / "B_H2_dataset.csv")
log.append(h2.round(1).sort_values("asm").to_string())
c = samp[~samp.in_vivo]
log.append(f"cultured samples with index < 0: {(c.ii_primary < 0).sum()}/{len(c)}; "
           f"in vivo: {(samp[samp.in_vivo].ii_primary < 0).sum()}/{samp.in_vivo.sum()}")
log.append(f"HLCA reference: cultured < 0 {(c.ii_HLCA < 0).sum()}/{len(c)}; "
           f"in vivo < 0 {(samp[samp.in_vivo].ii_HLCA < 0).sum()}/{samp.in_vivo.sum()}")

log.append("\n== H3 ICC of identity index across cultured datasets")
def icc(df, col):
    r = smf.mixedlm(f"{col} ~ 1", df, groups=df["dataset"]).fit(reml=True)
    vb = float(r.cov_re.iloc[0, 0])
    return vb / (vb + r.scale)
for col in ["ii_primary", "maturity", "ii_HLCA"]:
    est = icc(c, col)
    dsn = c.dataset.unique()
    boot = []
    for _ in range(500):
        pick = rng.choice(dsn, len(dsn))
        bb = pd.concat([c[c.dataset == x].assign(dataset=f"{x}_{i}") for i, x in enumerate(pick)])
        try:
            boot.append(icc(bb, col))
        except Exception:
            pass
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    log.append(f"{col}: ICC = {est:.2f} (cluster bootstrap 95% CI {lo:.2f}-{hi:.2f}, {len(boot)} reps)")
desc = c.groupby("dataset").agg(n=("ii_primary", "size"), ii=("ii_primary", "median"),
                                mat=("maturity", "median"), array=("array", "first"))
log.append("cultured dataset medians (descriptive, with platform):\n" + desc.round(1).sort_values("ii").to_string())
log.append(f"platform (descriptive): RNA-seq/CAGE dataset median ii {desc[~desc.array].ii.median():.1f}, "
           f"array {desc[desc.array].ii.median():.1f}")

txt = "\n".join(log)
(OUT / "B_H1_H3_log.txt").write_text(txt, encoding="utf-8")
print(txt)
