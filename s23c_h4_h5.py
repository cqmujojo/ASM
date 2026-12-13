"""Plan B H4 (within-dataset passage / serum contrasts) and H5 (fidelity and asthma signatures).

H4 GSE18038 P9 vs P3 (n = 1 pair, descriptive); GSE63383 FBS vs BSA, GSE57764 FCS vs starved
   (paired one-sided t test; Stouffer combination of the two serum contrasts)
H5a genes associated with maturity across cultured baseline samples (gene percentile ~ maturity
   + (1 | dataset)); enrichment of the 36-gene and Roy signatures (hypergeometric)
H5b asthma vs control maturity within datasets; random-effects meta-analysis (Hedges g, DL)
H5c signature score ~ asthma (+ maturity) in GSE119578/9, GSE58434, GSE146374

    .venv-revision/Scripts/python -I 修订分析/scripts/s23c_h4_h5.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s23_common import (IN_VIVO, MATURITY, OUT, ROOT, identity_index, load_datasets,
                        load_hlca, load_madissoon, pct, scores, select_markers, universe)

warnings.filterwarnings("ignore")
log = []
base = load_datasets()
mc, mm = load_madissoon()
hc, _ = load_hlca()
genes = universe(base, [mc, hc])
mat = [g for g in MATURITY if g in genes]
sets = select_markers(mc, mm, genes)

# ---- H4 ----
log.append("== H4 within-dataset contrasts (higher = more mature / more ASM-like)")
allr = load_datasets(roles=None)
z = []
for acc, ref_lab in [("GSE18038", "baseline"), ("GSE63383", "baseline"), ("GSE57764", "baseline")]:
    e, s = allr[acc]
    s = s[s.role.isin(["baseline", "H4_contrast"])]
    p = pct(e[s.index], genes)
    d = pd.DataFrame({"maturity": p.loc[mat].mean(), "ii": identity_index(scores(p, sets)),
                      "role": s.role, "pair": s.get("pair_id", s.donor_id).fillna(s.donor_id)})
    d.to_csv(OUT / f"C_H4_{acc}.csv")
    w = d.pivot_table(index="pair", columns="role", values=["maturity", "ii"])
    for m in ["maturity", "ii"]:
        diff = (w[(m, "H4_contrast")] - w[(m, "baseline")]).dropna()
        if len(diff) > 1:
            t = stats.ttest_1samp(diff, 0, alternative="less")
            log.append(f"{acc} {m}: contrast - baseline mean {diff.mean():.2f} (each {diff.round(1).tolist()}), "
                       f"paired one-sided P = {t.pvalue:.3g}")
            if m == "ii":
                z.append((acc, stats.norm.isf(t.pvalue)))
        else:
            log.append(f"{acc} {m}: contrast - baseline {diff.round(2).tolist()} (n = 1, descriptive)")
zs = sum(v for _, v in z) / np.sqrt(len(z))
log.append(f"serum Stouffer (identity index, {[a for a, _ in z]}): Z = {zs:.2f}, one-sided P = {stats.norm.sf(zs):.3g}")
log.append("note: GSE63383 BSA sampled at 0 h vs FBS at 8 h (serum confounded with time/medium change)")

# ---- signatures ----
r1 = pd.read_csv(ROOT / "修订分析/结果/s07_replication/R1_replicated_genes_FDR05.csv", index_col=0)
sig36 = np.sign(r1.z_combined)
roy = pd.read_csv(ROOT / "修订分析/data_ext/Roy2026/Roy2026_genes.csv")
rh = pd.read_csv(ROOT / "修订分析/data_ext/Roy2026/Roy2026_hgnc.csv").set_index("gene_name").hgnc_symbol
sigroy = pd.Series(np.sign(roy.mean_log2FC.values), index=roy.gene_name.map(rh).fillna(roy.gene_name)).groupby(level=0).first()
SIGS = {"36-gene": sig36, "Roy150": sigroy}

# ---- H5a ----
log.append("\n== H5a maturity-associated genes (cultured baseline samples)")
cult = {a: v for a, v in base.items() if a not in IN_VIVO}
P = pd.concat([pct(e, genes) for e, _ in cult.values()], axis=1)
dsl = pd.concat([pd.Series(a, index=e.columns) for a, (e, _) in cult.items()])
matv = P.loc[mat].mean()
res = []
for g in genes:
    df = pd.DataFrame({"y": P.loc[g], "m": matv, "d": dsl})
    try:
        r = smf.mixedlm("y ~ m", df, groups=df["d"]).fit(reml=True)
        res.append((g, r.params["m"], r.pvalues["m"]))
    except Exception:
        res.append((g, np.nan, np.nan))
h5a = pd.DataFrame(res, columns=["gene", "beta", "p"]).set_index("gene").dropna()
h5a["fdr"] = multipletests(h5a.p, method="fdr_bh")[1]
h5a.to_csv(OUT / "C_H5a_gene_maturity.csv")
hits = set(h5a.index[(h5a.fdr < 0.05)]) - set(mat)
bg = set(h5a.index) - set(mat)
log.append(f"genes tested {len(bg)} (maturity genes excluded); FDR < 0.05: {len(hits)}")
for k, s in SIGS.items():
    inu = set(s.index) & bg
    k_hit = len(inu & hits)
    p = stats.hypergeom.sf(k_hit - 1, len(bg), len(hits), len(inu))
    log.append(f"{k}: {len(inu)}/{len(s)} in universe, {k_hit} maturity-associated "
               f"(expected {len(inu) * len(hits) / len(bg):.1f}), hypergeometric P = {p:.3g}; "
               f"genes: {sorted(inu & hits)}")

# ---- H5b ----
log.append("\n== H5b asthma vs control maturity within datasets (two-sided)")
eff = []
for a, (e, s) in base.items():
    lab = s.disease.str.lower()
    ia = lab.eq("asthma")
    ic = lab.isin(["control", "non-asthma", "healthy", "normal"])
    if ia.sum() < 2 or ic.sum() < 2:
        continue
    p = pct(e, genes)
    for m, v in [("maturity", p.loc[mat].mean()), ("ii", identity_index(scores(p, sets)))]:
        x, y = v[ia.values], v[ic.values]
        sp = np.sqrt(((len(x) - 1) * x.var() + (len(y) - 1) * y.var()) / (len(x) + len(y) - 2))
        gH = (x.mean() - y.mean()) / sp * (1 - 3 / (4 * (len(x) + len(y)) - 9))
        vg = (len(x) + len(y)) / (len(x) * len(y)) + gH ** 2 / (2 * (len(x) + len(y)))
        pw = stats.mannwhitneyu(x, y).pvalue
        eff.append({"dataset": a, "metric": m, "nA": len(x), "nC": len(y), "g": gH, "var": vg, "p": pw})
eff = pd.DataFrame(eff)
eff.round(3).to_csv(OUT / "C_H5b_asthma_maturity.csv", index=False)
log.append(eff.round(3).to_string(index=False))
for m in ["maturity", "ii"]:
    d = eff[eff.metric == m]
    w = 1 / d["var"]
    fe = (w * d.g).sum() / w.sum()
    q = (w * (d.g - fe) ** 2).sum()
    tau2 = max(0, (q - (len(d) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    wr = 1 / (d["var"] + tau2)
    re = (wr * d.g).sum() / wr.sum()
    se = 1 / np.sqrt(wr.sum())
    log.append(f"{m}: random-effects g = {re:.2f} (95% CI {re - 1.96 * se:.2f} to {re + 1.96 * se:.2f}), "
               f"P = {2 * stats.norm.sf(abs(re / se)):.3g}, tau2 = {tau2:.3f}, {len(d)} datasets")

# ---- H5c ----
log.append("\n== H5c signature score ~ asthma (+ maturity)")
for a in ["GSE119578", "GSE119579", "GSE58434", "GSE146374"]:
    e, s = base[a]
    x = np.log2(e / e.sum() * 1e6 + 1) if a != "GSE146374" else e
    x = x[(x.mean(axis=1) > x.mean(axis=1).quantile(0.25))]
    zx = x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1).replace(0, np.nan), axis=0)
    p = pct(e, genes)
    df = pd.DataFrame({"asthma": s.disease.str.lower().eq("asthma").astype(int).values,
                       "mat": p.loc[mat].mean().values}, index=s.index)
    for k, sg in SIGS.items():
        up = [g for g in sg.index[sg > 0] if g in zx.index]
        dn = [g for g in sg.index[sg < 0] if g in zx.index]
        df["sig"] = zx.loc[up].mean() - zx.loc[dn].mean()
        r0 = smf.ols("sig ~ asthma", df).fit()
        r1_ = smf.ols("sig ~ asthma + mat", df).fit()
        r2 = smf.ols("sig ~ asthma * mat", df).fit()
        log.append(f"{a} {k} ({len(up)} up/{len(dn)} down): asthma beta {r0.params.asthma:.3f} (P {r0.pvalues.asthma:.3g}) "
                   f"-> adjusted {r1_.params.asthma:.3f} (P {r1_.pvalues.asthma:.3g}); maturity beta "
                   f"{r1_.params.mat:.4f} (P {r1_.pvalues.mat:.3g}); interaction P {r2.pvalues['asthma:mat']:.3g} (exploratory)")

txt = "\n".join(log)
(OUT / "C_H4_H5_log.txt").write_text(txt, encoding="utf-8")
print(txt)
