"""Plan B (array part): harmonise the single-channel microarray datasets of cultured primary
human ASM into per-dataset gene x sample log2 matrices plus sample tables.

Inputs are downloaded by s22b_fetch_array.py / s22b_fetch_lit.py into 修订分析/data_ext/B.
Rules (plan sections 1-2): author-processed per-sample values (GEO series-matrix VALUE or
ArrayExpress processed files); probes -> HGNC approved symbols via the GPL annotation table
(column documented per platform; symbols updated with the HGNC complete set: approved >
unique previous symbol > unique alias); probes mapping to >1 symbol are dropped; several
probes per gene -> the probe with the highest mean over the included samples; values on log2
scale (linear values are log2-transformed). One untreated/vehicle/baseline sample per donor,
except the H4 datasets (GSE18038, GSE63383, GSE57764), which keep the contrast samples.
No plan scores or tests are computed here.

Outputs: data_ext/B/<ACC>/expr.tsv.gz, samples.tsv; data_ext/B/manifest_array.tsv;
data_ext/B/_qc_array.json (numbers for QC_array.md).

    .venv-revision/Scripts/python -I 修订分析/scripts/s22b_harmonize_array.py
"""
import gzip
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s22b_meta import sample_table
from gse146374_load import G as G146, probe_map as probe_map146

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "修订分析/data_ext/B"
GPL = B / "_GPL"
TBD = "待核实"
COLS = ["gsm", "donor_id", "included", "role", "condition", "disease", "age", "sex", "passage",
        "serum_condition", "tissue", "pair_id", "notes"]
qc = {}

# ---------------------------------------------------------------- HGNC symbol harmonisation
hg = pd.read_csv(GPL / "hgnc_complete_set.txt", sep="\t", dtype=str, usecols=["symbol", "prev_symbol", "alias_symbol", "entrez_id", "status"])
hg = hg[hg.status == "Approved"]
APPROVED = set(hg.symbol)


def _unique_map(col):
    m = hg[["symbol", col]].dropna().assign(k=lambda d: d[col].str.split("|")).explode("k")
    m = m[~m.k.isin(APPROVED)]
    n = m.groupby("k").symbol.nunique()
    return m[m.k.isin(n[n == 1].index)].drop_duplicates("k").set_index("k").symbol


PREV, ALIAS = _unique_map("prev_symbol"), _unique_map("alias_symbol")
ENTREZ = hg.dropna(subset=["entrez_id"]).set_index("entrez_id").symbol


def to_hgnc(sym):
    """Return (approved symbol or None, how)."""
    if not isinstance(sym, str) or not sym.strip():
        return None, "none"
    s = sym.strip()
    if s in APPROVED:
        return s, "approved"
    if s in PREV.index:
        return PREV[s], "previous"
    if s in ALIAS.index:
        return ALIAS[s], "alias"
    return None, "not_hgnc"


# ---------------------------------------------------------------- readers
def read_matrix(path):
    lines, inside = [], False
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                inside = True
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            if inside:
                lines.append(line)
    df = pd.read_csv(io.StringIO("".join(lines)), sep="\t", index_col=0, dtype={0: str})
    df.index = df.index.astype(str)
    return df.apply(pd.to_numeric, errors="coerce")


def read_soft_table(path, usecols):
    with open(path, encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            if line.startswith("!platform_table_begin"):
                break
    df = pd.read_csv(path, sep="\t", skiprows=i + 1, usecols=usecols, dtype=str, low_memory=False,
                     encoding="utf-8", encoding_errors="replace")
    return df[df.iloc[:, 0] != "!platform_table_end"]


def single_symbol(s, sep="///"):
    if not isinstance(s, str) or not s.strip() or s.strip() == "---":
        return None
    parts = {p.strip() for p in s.split(sep) if p.strip()}
    return parts.pop() if len(parts) == 1 else None


def annot_symbols(gpl):
    """NCBI GPL .annot.gz, column 'Gene symbol' (single-symbol probes only)."""
    with gzip.open(GPL / f"{gpl}.annot.gz", "rt", encoding="utf-8", errors="replace") as fh:
        txt = fh.read()
    body = txt.split("!platform_table_begin\n", 1)[1].split("!platform_table_end", 1)[0]
    df = pd.read_csv(io.StringIO(body), sep="\t", usecols=["ID", "Gene symbol"], dtype=str)
    return df.set_index("ID")["Gene symbol"].map(single_symbol), f"{gpl}.annot.gz: 'Gene symbol'"


def gpl13607_symbols():
    df = read_soft_table(GPL / "GPL13607.soft.txt", ["ID", "ControlType", "GeneName"])
    df = df[df.ControlType == "0"]
    return df.set_index("ID").GeneName, "GPL13607 SOFT: 'GeneName' (ControlType == 0)"


def gpl5188_symbols():
    df = read_soft_table(GPL / "GPL5188.soft.txt", ["ID", "gene_assignment"])

    def first_syms(s):
        if not isinstance(s, str) or s.strip() in ("", "---"):
            return None
        syms = {e.split(" // ")[1].strip() for e in s.split(" /// ") if len(e.split(" // ")) > 1}
        return syms.pop() if len(syms) == 1 else None

    return df.set_index("ID").gene_assignment.map(first_syms), "GPL5188 SOFT: 'gene_assignment' (2nd field; single symbol)"


def gpl17930_symbols(ids):
    entrez = pd.Series(ids, index=ids).str.replace("_at", "", regex=False)
    return entrez.map(ENTREZ), "GPL17930 (Brainarray ENTREZG) 'ORF' = Entrez ID -> HGNC entrez_id"


def collapse(vals, sym, samples):
    """probe x sample (log2) + probe->symbol -> gene x sample, highest-mean probe per gene."""
    vals = vals[samples]
    s = sym.reindex(vals.index)
    mapped = s.map(lambda x: to_hgnc(x)[0])
    how = s.map(lambda x: to_hgnc(x)[1])
    keep = mapped.notna() & vals.notna().all(axis=1)
    v = vals[keep].copy()
    v["gene"] = mapped[keep].values
    v["avg"] = v[samples].mean(axis=1)
    g = v.sort_values("avg", ascending=False).drop_duplicates("gene").set_index("gene")[samples]
    stats = {"n_probes_matrix": int(len(vals)), "n_probes_with_symbol": int(s.notna().sum()),
             "n_probes_hgnc": int(keep.sum()), "n_genes": int(len(g)),
             "symbol_update": {k: int(n) for k, n in how[s.notna()].value_counts().items()},
             "probes_MYH11": int((mapped == "MYH11").sum()), "probes_ACTA2": int((mapped == "ACTA2").sum())}
    return g.sort_index(), stats


def to_log2(df, kind):
    if kind == "log2":
        return df
    floor = float(df[df > 0].min().min())
    return np.log2(df.clip(lower=floor))


def frame(rows):
    df = pd.DataFrame(rows)
    for c in COLS:
        if c not in df:
            df[c] = TBD
    return df[COLS].fillna(TBD)


def write(acc, samples, expr=None, info=None):
    d = B / acc
    d.mkdir(parents=True, exist_ok=True)
    samples.to_csv(d / "samples.tsv", sep="\t", index=False)
    q = {"n_samples_listed": int(len(samples)), "n_included": int(samples.included.sum())}
    if expr is not None:
        expr.round(4).to_csv(d / "expr.tsv.gz", sep="\t", compression="gzip", index_label="gene")
        med = expr.median()
        cor = np.corrcoef(expr.values.T) if expr.shape[1] > 1 else np.array([[1.0]])
        q.update({"sample_median_range": [round(float(med.min()), 2), round(float(med.max()), 2)],
                  "sample_p01_range": [round(float(expr.quantile(0.01).min()), 2), round(float(expr.quantile(0.01).max()), 2)],
                  "sample_p99_range": [round(float(expr.quantile(0.99).min()), 2), round(float(expr.quantile(0.99).max()), 2)],
                  "min_pairwise_pearson": round(float(cor[np.triu_indices_from(cor, 1)].min()), 3) if expr.shape[1] > 1 else None,
                  "MYH11_in_expr": "MYH11" in expr.index, "ACTA2_in_expr": "ACTA2" in expr.index})
    q.update(info or {})
    qc[acc] = q
    print(acc, {k: v for k, v in q.items() if k != "symbol_update"})


def geo(acc, name=None):
    p = B / acc / "raw" / f"{name or acc}_series_matrix.txt.gz"
    return sample_table(p), read_matrix(p)


def ch(meta, key):
    """characteristics_ch1 'key: value' -> Series of values."""
    out = pd.Series([None] * len(meta), index=meta.index, dtype=object)
    for c in [c for c in meta.columns if c.startswith("characteristics_ch1")]:
        hit = meta[c].str.match(rf"(?i)^{key}\s*:")
        out[hit] = meta.loc[hit, c].str.split(":", n=1).str[1].str.strip()
    return out


def run(acc, rows, vals, sym, how, kind, extra=None):
    s = frame(rows)
    inc = s.loc[s.included, "gsm"].tolist()
    expr, st = collapse(to_log2(vals[inc], kind), sym, inc)
    write(acc, s, expr, {**st, "mapping": how, "value_input": kind, **(extra or {})})


# ---------------------------------------------------------------- GSE34313 (Agilent GPL6480)
m, v = geo("GSE34313")
rows = []
for _, r in m.iterrows():
    base = r.title.startswith("nodex")
    rows.append(dict(gsm=r.geo_accession, donor_id=TBD, included=base, role="baseline" if base else "other",
                     condition=ch(m.loc[[_]], "treatment").iloc[0], disease="no history of asthma",
                     passage=TBD, serum_condition="growth Ham's F12 + 10% FBS; serum at harvest 待核实",
                     tissue="airway (level 待核实)", pair_id=TBD,
                     notes=f"{r.title}; replicate number only, donor identity of replicates 待核实" +
                           ("" if base else "; dex-treated, excluded")))
sym, how = annot_symbols("GPL6480")
run("GSE34313", rows, v, sym, how, "log2", {"value_def": "VALUE = normalized signal intensity (log2 scale, quantile-like; FE v9.1)"})

# ---------------------------------------------------------------- GSE63383 (Affy HuGene 1.0 ST, GPL6244) H4 serum
m, v = geo("GSE63383")
rows = []
for _, r in m.iterrows():
    dis = "asthma" if r.title.startswith("Asthmatic") else "healthy"
    pt = re.search(r"patient (\d+)", r.title).group(1)
    donor = f"{'A' if dis == 'asthma' else 'H'}{pt}"
    trt = ch(m.loc[[_]], "treatment").iloc[0]
    hrs = re.search(r"for (\d+)H", r.title).group(1)
    if trt.startswith("BSA"):
        role, serum, note = "baseline", "quiesced 0.1% BSA 3 d (0 h)", "H4 serum reference (BSA)"
    elif trt.startswith("FBS"):
        role, serum, note = "H4_contrast", "10% FBS 8 h after 3 d 0.1% BSA quiescence", "H4 serum contrast (FBS)"
    else:
        role, serum, note = "other", "quiesced 0.1% BSA 3 d + stimulus 8 h (no serum)", "FLAGGED: cytokine-treated, not baseline/H4"
    rows.append(dict(gsm=r.geo_accession, donor_id=donor, included=True, role=role, condition=f"{trt} {hrs}h",
                     disease=dis, sex=ch(m.loc[[_]], "gender").iloc[0], passage="P3-4 (protocol)",
                     serum_condition=serum, tissue="bronchial biopsy or explanted lung (per donor 待核实)",
                     pair_id=donor, notes=f"{note}; title says {hrs}H, source_name says 24H (GEO inconsistency)"))
s = frame(rows)
sex_ok = bool((s.groupby("donor_id").sex.nunique() == 1).all())
sym, how = annot_symbols("GPL6244")
run("GSE63383", rows, v, sym, how, "log2", {"value_def": "VALUE = GCRMA log2", "sex_consistent_per_donor": sex_ok})

# ---------------------------------------------------------------- GSE35643 (GPL6244)
m, v = geo("GSE35643")
rows = []
for _, r in m.iterrows():
    one = m.loc[[_]]
    base = ch(one, "treatment").iloc[0] == "none"
    rows.append(dict(gsm=r.geo_accession, donor_id=ch(one, "patient identifier").iloc[0], included=base,
                     role="baseline" if base else "other", condition=("medium 2h" if base else "IL-17A 2h"),
                     disease="asthma" if ch(one, "health status").iloc[0] == "asthmatic" else "healthy",
                     age=ch(one, "age").iloc[0], sex=ch(one, "gender").iloc[0], passage="P3-5 (protocol)",
                     serum_condition="FBS-free ITS 48 h + 2 h fresh FBS-free medium",
                     tissue="bronchial (endobronchial biopsy)", pair_id=ch(one, "patient identifier").iloc[0],
                     notes=f"atopy={ch(one, 'atopy').iloc[0]}; therapy={ch(one, 'therapy').iloc[0]}; smoker={ch(one, 'smoker status').iloc[0]}"
                           + ("" if base else "; IL-17 treated, excluded")))
run("GSE35643", rows, v, *annot_symbols("GPL6244"), "log2", {"value_def": "VALUE = RMA signal (log2)"})

# ---------------------------------------------------------------- GSE45251 (Agilent GPL4133)
m, v = geo("GSE45251")
rows = []
for _, r in m.iterrows():
    one = m.loc[[_]]
    base = r.title.endswith("control")
    subj = re.search(r"Subject (\d+)", r.title).group(1)
    rows.append(dict(gsm=r.geo_accession, donor_id=f"S{subj}", included=base, role="baseline" if base else "other",
                     condition="unstimulated 8h" if base else "TNFa 20 ng/ml 8h", disease=TBD,
                     age=ch(one, "age").iloc[0], sex=ch(one, "gender").iloc[0], passage="P2-7 (protocol)",
                     serum_condition="serum-free 24 h + 8 h serum-free", tissue=TBD, pair_id=f"S{subj}",
                     notes="" if base else "TNF-treated, excluded"))
run("GSE45251", rows, v, *annot_symbols("GPL4133"), "linear",
    {"value_def": "VALUE = median normalized signal intensity (linear, per-sample median ~1) -> log2"})

# ---------------------------------------------------------------- GSE57764 (Agilent GPL13607) H4 serum
m, v = geo("GSE57764")
rows = []
for _, r in m.iterrows():
    desc = r["description.2"].split()
    rep, donor, cond = desc[1], desc[2], desc[3]
    dye = re.search(r"\((Cy[35])\)", r.description).group(1)
    arr = re.search(r"_(\d{12})_", r.description).group(1)
    if cond == "Control":
        role, inc, serum = "baseline", True, "FCS-deprived 24 h (0.1% BSA); control 24 h without FCS"
    elif cond == "FCS":
        role, inc, serum = "H4_contrast", True, "2.5% FCS 24 h after 24 h FCS deprivation"
    else:
        role, inc, serum = "other", False, "2.5% FCS 24 h + dexamethasone 1e-7 M"
    rows.append(dict(gsm=r.geo_accession, donor_id=donor, included=inc, role=role, condition=cond,
                     disease="healthy (paper: healthy subjects)", passage="P3-4 (paper)", serum_condition=serum,
                     tissue=TBD, pair_id=donor,
                     notes=f"sample {rep}; dye {dye}; array {arr} (two samples per 2-colour slide position, analysed per channel)"
                           + ("" if inc else "; dex-treated, excluded")))
run("GSE57764", rows, v, *gpl13607_symbols(), "linear",
    {"value_def": "VALUE = normalized signal (linear, Agilent FE, per channel) -> log2"})

# ---------------------------------------------------------------- GSE58657 (Affy Human Exon 1.0 ST, GPL5188)
m, v = geo("GSE58657")
rows = []
for _, r in m.iterrows():
    base = r.title.endswith("control")
    donor = ch(m.loc[[_]], "individual").iloc[0].replace("Donor ", "")
    rows.append(dict(gsm=r.geo_accession, donor_id=donor, included=base, role="baseline" if base else "other",
                     condition="medium 4h" if base else "S1P 100 nM 4h", disease="healthy",
                     passage=TBD, serum_condition="serum-starved 18 h + 4 h medium control",
                     tissue="bronchial (endobronchial biopsy, explant culture)", pair_id=donor,
                     notes="" if base else "S1P-treated, excluded"))
run("GSE58657", rows, v, *gpl5188_symbols(), "log2",
    {"value_def": "VALUE = quantile-normalised log2 (Partek RMA); rows are exon-level probesets (GPL5188 IDs)"})

# ---------------------------------------------------------------- GSE116845 (HuGene 2.0 ST Brainarray ENTREZG, GPL17930)
m, v = geo("GSE116845")
rows = []
for _, r in m.iterrows():
    one = m.loc[[_]]
    base = ch(one, "treatment").iloc[0] == "CTR"
    donor = ch(one, "donor id").iloc[0].replace("Donor ", "D")
    rows.append(dict(gsm=r.geo_accession, donor_id=donor, included=base, role="baseline" if base else "other",
                     condition="control medium 24h" if base else "BMS493 1 uM 24h", disease=TBD, passage=TBD,
                     serum_condition="growth DMEM/F12 + 10% FBS; serum in 24 h CTR medium 待核实",
                     tissue="airway (Gift of Hope; level 待核实)", pair_id=donor,
                     notes="Gift of Hope donor: possible overlap with GSE146374 (not verifiable)"
                           + ("" if base else "; BMS-treated, excluded")))
sym, how = gpl17930_symbols(v.index)
run("GSE116845", rows, v, sym, how, "log2", {"value_def": "VALUE = log2 RMA, Brainarray ENTREZG CDF v17"})

# ---------------------------------------------------------------- GSE13168 (Affy U133A, GPL96)
m, v = geo("GSE13168")
rows = []
for _, r in m.iterrows():
    base = r.title.startswith("GFP_basal")
    donor = re.search(r"donor(\d)", r.title).group(1)
    rows.append(dict(gsm=r.geo_accession, donor_id=f"D{donor}", included=base, role="baseline" if base else "other",
                     condition=r.title.rsplit("_", 1)[0], disease=TBD, passage="P5-8 (protocol)",
                     serum_condition="F12 + 10% FBS to confluence, serum-starved 24 h (+8 h)",
                     tissue="trachea", pair_id=f"D{donor}",
                     notes="lentiviral GFP-expressing control cells" if base else "PKI and/or stimulated, excluded"))
run("GSE13168", rows, v, *annot_symbols("GPL96"), "log2", {"value_def": "VALUE = GCRMA (log2)"})

# ---------------------------------------------------------------- GSE18038 (GPL6244 part; GPL9187 two-colour excluded) H4 passage
m, v = geo("GSE18038", "GSE18038-GPL6244")
m2 = sample_table(B / "GSE18038/raw/GSE18038-GPL9187_series_matrix.txt.gz")
rows = []
for _, r in m.iterrows():
    if r.title.startswith("lung fibroblasts"):
        rows.append(dict(gsm=r.geo_accession, donor_id="MRC5", included=False, role="other", condition="MRC5 P4",
                         disease="fetal lung fibroblast cell line", passage="4", tissue="fetal lung", pair_id="",
                         serum_condition="DMEM + 10% FCS", notes="cell line, excluded (plan section 1)"))
        continue
    p = re.search(r"Passage (\d+)", r.source_name_ch1).group(1)
    lp = p == "3"
    rows.append(dict(gsm=r.geo_accession, donor_id=TBD, included=True, role="baseline" if lp else "H4_contrast",
                     condition=f"{'low' if lp else 'high'} passage P{p}", disease="no history of asthma", passage=p,
                     serum_condition="DMEM + 10% FCS (growth; no starvation reported)", tissue="bronchus",
                     pair_id="LP-HP (same donor/culture 待核实)",
                     notes="H4 passage contrast; GEO: 'Biological & technical replicate' wording, donor number 待核实"))
for _, r in m2.iterrows():
    rows.append(dict(gsm=r.geo_accession, donor_id=TBD, included=False, role="other", condition=r.title,
                     passage=re.search(r"Passage (\d+)", r.source_name_ch1).group(1), tissue="bronchus", pair_id="",
                     notes="GPL9187 two-colour cDNA array vs MRC5 (log ratio), excluded (plan section 1)"))
run("GSE18038", rows, v, *annot_symbols("GPL6244"), "linear",
    {"value_def": "VALUE = RMA signal intensity (GeneSpring 9, linear) -> log2"})

# ---------------------------------------------------------------- GSE5145 (Affy U133 Plus 2, GPL570)
m, v = geo("GSE5145")
rows = []
for _, r in m.iterrows():
    ctrl = "control" in r.title
    first = r.title == "hBSMC_control_rep1"
    rows.append(dict(gsm=r.geo_accession, donor_id="single donor", included=first,
                     role="baseline" if first else "other", condition="vehicle 0.05% ethanol 24h" if ctrl else "1,25(OH)2D3 100 nM 24h",
                     disease=TBD, age=ch(m.loc[[_]], "Age").iloc[0], sex=ch(m.loc[[_]], "Gender").iloc[0], passage=TBD,
                     serum_condition="SmGM-2 (5% FBS); starved 0.1% FBS 24 h + 24 h growth-factor-free",
                     tissue="bronchial (commercial/primary 待核实)", pair_id="single donor",
                     notes=("one sample per donor: rep1 kept" if first else
                            ("same-donor replicate, excluded" if ctrl else "vitamin D treated, excluded"))))
run("GSE5145", rows, v, *annot_symbols("GPL570"), "log2", {"value_def": "VALUE = RMA (log2)"})


# ---------------------------------------------------------------- E-MTAB-7346 (Affy U133 Plus 2, A-AFFY-44 = GPL570; MAS5 processed)
def mas5(path):
    df = pd.read_csv(path, sep="\t", skiprows=2, usecols=["Probe Set Name", "Signal", "Detection"], dtype={"Signal": float})
    return df.dropna(subset=["Probe Set Name"]).drop_duplicates("Probe Set Name").set_index("Probe Set Name")


sd = pd.read_csv(B / "E-MTAB-7346/raw/E-MTAB-7346.sdrf.txt", sep="\t", dtype=str)
vals, rows = {}, []
for _, r in sd.iterrows():
    a = r["Assay Name"]
    vals[a] = mas5(B / "E-MTAB-7346/raw" / r["Derived Array Data File"]).Signal
    rows.append(dict(gsm=a, donor_id=r["Characteristics[individual]"], included=True, role="baseline",
                     condition="baseline (untreated)", disease=r["Characteristics[disease]"],
                     age=r["Characteristics[age]"], sex=r["Characteristics[sex]"], passage=TBD,
                     serum_condition=TBD, tissue="bronchus", pair_id="",
                     notes=f"SDRF 'cell line' code={r['Characteristics[cell line]']} (= donor number in E-MTAB-7406); "
                           f"clinical history={r['Characteristics[clinical history]']}; CEL {a}.CEL"))
v = pd.DataFrame(vals)
sizes = pd.read_csv(B / "E-MTAB-7346/raw/cel_sizes.tsv", sep="\t").set_index("file").bytes
rows = [dict(x, notes=x["notes"] + f" ({sizes[x['gsm'] + '.CEL'] / 1e6:.1f} MB)") for x in rows]
run("E-MTAB-7346", rows, v, *annot_symbols("GPL570"), "linear",
    {"value_def": "processed *_Metrics.txt 'Signal' = MAS5 signal (linear) -> log2",
     "cel_size_groups_MB": sorted({round(b / 1e6, 1) for b in sizes})})

# ---------------------------------------------------------------- E-MTAB-7406: duplicate check against E-MTAB-7346
sd7 = pd.read_csv(B / "E-MTAB-7406/raw/E-MTAB-7406.sdrf.txt", sep="\t", dtype=str)
s7 = pd.read_csv(B / "E-MTAB-7406/raw/cel_sizes.tsv", sep="\t").set_index("file").bytes
rows, dup = [], {}
for _, r in sd7.iterrows():
    a, comp = r["Assay Name"], r["Factor Value[compound]"]
    same_val = same_size = False
    if a in v.columns:
        x = mas5(B / "E-MTAB-7406/raw" / r["Derived Array Data File"]).Signal
        same_val = bool(np.allclose(x.reindex(v.index).values, v[a].values, equal_nan=True))
        same_size = bool(s7[a + ".CEL"] == sizes[a + ".CEL"])
    if comp == "none":
        dup[a] = {"identical_MAS5": same_val, "identical_CEL_size": same_size}
    note = (f"control; duplicate of E-MTAB-7346 {a} (identical MAS5 values={same_val}, CEL size={same_size})"
            if comp == "none" else f"{comp} treated; donor already in E-MTAB-7346")
    rows.append(dict(gsm=a, donor_id=r["Characteristics[individual]"], included=False, role="other",
                     condition=f"{comp} {r['Factor Value[dose]'].strip()}".strip(), disease=r["Characteristics[disease]"],
                     age=r["Characteristics[age]"], sex=r["Characteristics[sex]"], tissue="bronchus", pair_id="",
                     notes=note + "; excluded (plan section 1 de-dup: E-MTAB-7346 preferred)"))
write("E-MTAB-7406", frame(rows), None, {"duplicate_check": dup})

# ---------------------------------------------------------------- E-MTAB-9004: no genome-wide per-sample values
sd9 = pd.read_csv(B / "E-MTAB-9004/raw/E-MTAB-9004.sdrf.txt", sep="\t", dtype=str)
cg = pd.read_csv(B / "E-MTAB-9004/raw/control_gene_report.txt", sep="\t", skiprows=3)
rows = [dict(gsm=r["Source Name"], donor_id=TBD, included=False, role="other",
             condition=r["Characteristics[growth condition]"], disease=TBD, passage="P2-6 (protocol)",
             serum_condition="10% FBS growth; 0.5% FBS overnight before co-culture", tissue="bronchial", pair_id="",
             notes="excluded: only Illumina control-probe report and FDR table deposited, no genome-wide per-sample values")
        for _, r in sd9.iterrows()]
write("E-MTAB-9004", frame(rows), None, {"control_gene_report_rows": int(len(cg)), "fdr_table_rows": 386})

# ---------------------------------------------------------------- GSE146374 (Illumina HT-12 v4, GPL28226; on disk)
meta = pd.read_csv(G146 / "samples_vehicle.csv").set_index("plate")
raw = pd.read_csv(G146 / "GSE146374_RawExpData_67Indivs.csv.gz", index_col=0)
sig = raw[[c for c in raw.columns if c.endswith(".AVG_Signal")]]
sig.columns = [c.split(".")[0] for c in sig.columns]
keep = [c for c in sig.columns if c in meta.index]
sig = sig[keep].rename(columns=meta.gsm.to_dict())
x = np.log2(sig.clip(lower=1))
rows = [dict(gsm=r.gsm, donor_id=str(r.donor), included=True, role="vehicle", condition="vehicle",
             disease="asthma" if r.asthma == "Yes" else "non-asthma", age=r.age, sex=r.sex, passage=TBD,
             serum_condition=TBD, tissue=TBD, pair_id="",
             notes=f"plate {p}; race={r.race}; Gift of Hope donor: possible overlap with GSE116845")
        for p, r in meta.loc[keep].iterrows()]
mp = probe_map146()["targetHGNC"]
run("GSE146374", rows, x, mp, "GPL28226_HT-12v4_Probe_mapping.txt.gz: 'targetHGNC'", "log2",
    {"value_def": "AVG_Signal (non-normalised, as s14) -> log2(clip>=1); no quantile normalisation / detection filter"})

# ---------------------------------------------------------------- manifest
MAN = [
    # accession, PMID, platform, lab, passage, serum protocol
    ("GSE34313", "21257922", "Agilent 4x44K GPL6480", "National Jewish (Gerber)", "待核实", "10% FBS growth; untreated, harvest synchronised"),
    ("GSE63383", "27325752", "Affy HuGene 1.0 ST GPL6244", "Woolcock (Burgess/Oliver)", "P3-4", "5% FBS growth; 0.1% BSA 3 d; 10% FBS 8 h (H4)"),
    ("GSE35643", "24393021", "Affy HuGene 1.0 ST GPL6244", "Manitoba (Gounni)", "P3-5", "10% FBS growth; FBS-free ITS 48 h"),
    ("GSE45251", "23590298", "Agilent 4x44K GPL4133", "Bergmannsheil Bochum (Knobloch)", "P2-7", "10% FCS growth; serum-free 24 h + 8 h"),
    ("GSE57764", "24886442", "Agilent 8x60K GPL13607", "Imperial NHLI (Perry)", "P3-4", "10% FCS growth; FCS-deprived 24 h; 2.5% FCS 24 h (H4)"),
    ("GSE58657", "25041788", "Affy Exon 1.0 ST GPL5188", "King's College London (Woszczek)", "待核实", "serum-starved 18 h + 4 h"),
    ("GSE116845", "30135301", "Affy HuGene 2.0 ST Brainarray GPL17930", "Boston University (Chen)", "待核实", "DMEM/F12 10% FBS growth; CTR 24 h"),
    ("GSE13168", "19059887", "Affy U133A GPL96", "Wake Forest (Penn)", "P5-8", "10% FBS growth; serum-starved 24 h"),
    ("GSE18038", "20435685", "Affy HuGene 1.0 ST GPL6244 (GPL9187 cDNA excluded)", "Nottingham (Hall/Sayers)", "P3 vs P9 per sample", "10% FCS growth"),
    ("GSE5145", "17213369", "Affy U133 Plus 2 GPL570", "Laval/McGill (Bossé/Hudson)", "待核实", "SmGM-2 5% FBS; 0.1% FBS 24 h + 24 h"),
    ("E-MTAB-7346", "22108207", "Affy U133 Plus 2 A-AFFY-44 (GPL570 annot)", "Leicester (Brightling)", "待核实", "待核实"),
    ("E-MTAB-7406", "22108207", "Affy U133 Plus 2 A-AFFY-44", "Leicester (Brightling)", "待核实", "待核实"),
    ("E-MTAB-9004", "待核实", "Illumina HT-12 v4 A-MEXP-2087", "McGill", "P2-6", "10% FBS growth; 0.5% FBS overnight"),
    ("GSE146374", "32690065", "Illumina HT-12 v4 GPL28226", "Chicago (Gift of Hope)", "待核实", "待核实"),
]
man = []
for acc, pmid, plat, lab, pas, ser in MAN:
    q = qc[acc]
    s = pd.read_csv(B / acc / "samples.tsv", sep="\t", dtype=str)
    inc = s[s.included == "True"]
    if acc == "E-MTAB-7406":
        status, reason = "EXCLUDED", "all 6 control arrays identical to E-MTAB-7346 (CEL size + MAS5 values); 3 asthma + 3 normal donors all duplicated; no non-duplicate donor"
    elif acc == "E-MTAB-9004":
        status, reason = "EXCLUDED", "no genome-wide per-sample values (control-probe report + FDR table only); raw idat not deposited"
    else:
        status, reason = "INCLUDED", ""
        if acc in ("GSE34313", "GSE18038"):
            status, reason = "INCLUDED-flag", "donor identity of samples 待核实"
        if acc == "GSE5145":
            status, reason = "INCLUDED-flag", "single donor; 1 of 3 vehicle replicates kept"
        if acc == "GSE57764":
            status, reason = "INCLUDED-flag", "per-channel signals from 2-colour slides (dye differs between donors)"
        if acc == "GSE63383":
            reason = "H4: BSA baseline harvested at 0 h, FBS at 8 h (serum confounded with 8 h time/medium change)"
        if acc == "E-MTAB-7346":
            status, reason = "INCLUDED-flag", "MAS5 values; two CEL file formats (13.6 MB: ASM1-16; ~32 MB: ASM19-24) = possible scan batch, partly aligned with asthma"
        if acc == "GSE116845":
            reason = "Gift of Hope donors: possible overlap with GSE146374 (not verifiable)"
        if acc == "GSE146374":
            reason = "already on disk (non-blind); Gift of Hope, possible overlap with GSE116845"
    man.append(dict(accession=acc, PMID=pmid, platform=plat, value_type=q.get("value_def", ""),
                    n_included=len(inc), n_donors=inc.donor_id.nunique() if TBD not in set(inc.donor_id) else f"{TBD} ({len(inc[inc.role.isin(['baseline', 'vehicle'])])} baseline samples)",
                    n_baseline=int(inc.role.isin(["baseline", "vehicle"]).sum()),
                    n_H4_contrast=int((inc.role == "H4_contrast").sum()), n_genes=q.get("n_genes", 0),
                    lab=lab, passage_protocol=pas, serum_protocol=ser, status=status, reason=reason))
pd.DataFrame(man).to_csv(B / "manifest_array.tsv", sep="\t", index=False)
(B / "_qc_array.json").write_text(json.dumps(qc, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print(pd.DataFrame(man)[["accession", "n_included", "n_donors", "n_baseline", "n_H4_contrast", "n_genes", "status"]].to_string())
