"""Plan B data prep (s22a): harmonise sequencing-based ASM datasets (cultured + in vivo LCM).

For each dataset: read the per-sample processed values (author files; NCBI GEO recount for the
three datasets already on disk), map features to current HGNC symbols, aggregate duplicate
features (counts: sum; normalised values: keep the feature with the highest mean), select one
untreated / vehicle / baseline sample per donor, apply donor de-duplication rules of
方案B-预设分析计划.md section 1, and write

    data_ext/B/<ACC>/expr.tsv.gz     genes (HGNC symbol) x included samples
    data_ext/B/<ACC>/samples.tsv     all candidate samples with inclusion flag and metadata
    data_ext/B/manifest_seq.tsv      one row per dataset
    data_ext/B/_qc_seq.tsv           per-sample QC numbers used in QC_seq.md

No scores or tests of the analysis plan are computed here. GEO sample metadata come from
s22a_geo_meta.py (run first). Downloads live in data_ext/B/_dl/ (see QC_seq.md for sources).

    .venv-revision/Scripts/python -I 修订分析/scripts/s22a_geo_meta.py
    .venv-revision/Scripts/python -I 修订分析/scripts/s22a_build_seq.py
"""
import gzip
import io
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "原始数据+代码+结果/结果/00_rawdata"
EXT = ROOT / "修订分析/data_ext"
B = EXT / "B"
DL = B / "_dl"
TBD = "待核实"
COLS = ["gsm", "donor_id", "included", "role", "disease", "age", "sex", "passage",
        "serum_condition", "tissue", "notes"]

# ---------------------------------------------------------------- HGNC mapping
hg = pd.read_csv(DL / "HGNC/hgnc_complete_set.txt", sep="\t", dtype=str,
                 usecols=["symbol", "status", "alias_symbol", "prev_symbol", "entrez_id", "ensembl_gene_id"])
hg = hg[hg.status == "Approved"]
ENS2SYM = hg.dropna(subset=["ensembl_gene_id"]).drop_duplicates("ensembl_gene_id", keep=False).set_index("ensembl_gene_id").symbol
ENTREZ2SYM = hg.dropna(subset=["entrez_id"]).drop_duplicates("entrez_id", keep=False).set_index("entrez_id").symbol
APPROVED = set(hg.symbol)


def _unique_map(col):
    """previous/alias symbol -> approved symbol, keeping only unambiguous entries."""
    s = hg[["symbol", col]].dropna()
    s = s.assign(k=s[col].str.split("|")).explode("k")
    s = s[~s.k.isin(APPROVED)]
    n = s.groupby("k").symbol.nunique()
    return s[s.k.isin(n.index[n == 1])].drop_duplicates("k").set_index("k").symbol


PREV2SYM, ALIAS2SYM = _unique_map("prev_symbol"), _unique_map("alias_symbol")


def map_ids(ids, kind):
    """Return an array of approved HGNC symbols (NaN if unmapped) for feature ids."""
    ids = pd.Index(ids).astype(str)
    if kind == "ensembl":
        return ENS2SYM.reindex(ids.str.replace(r"\.\d+$", "", regex=True)).values
    if kind == "entrez":
        return ENTREZ2SYM.reindex(ids).values
    out = pd.Series(np.where(ids.isin(APPROVED), ids, None), index=ids, dtype=object)
    out = out.fillna(pd.Series(PREV2SYM.reindex(ids).values, index=ids))
    out = out.fillna(pd.Series(ALIAS2SYM.reindex(ids).values, index=ids))
    return out.values


def harmonise(x, kind, counts):
    """features x samples -> HGNC symbols x samples; returns (matrix, n_features_in, n_mapped)."""
    x = x.apply(pd.to_numeric, errors="coerce").fillna(0)
    sym = map_ids(x.index, kind)
    keep = pd.notna(sym)
    x, sym = x[keep], sym[keep]
    if counts:
        y = x.groupby(sym).sum()
    else:                                            # highest-mean feature per symbol
        x = x.assign(_s=sym, _m=x.mean(axis=1)).sort_values("_m", ascending=False)
        y = x.drop_duplicates("_s").set_index("_s").drop(columns="_m")
        y.index.name = None
    return y.sort_index(), len(keep), int(keep.sum())


def geo(acc):
    return pd.read_csv(DL / acc / "geo_samples.tsv", sep="\t", index_col=0, dtype=str)


def ncbi_counts(path):
    return pd.read_csv(path, sep="\t", index_col=0)


def read_454(f):
    """Roche GS Reference Mapper GeneStatus file -> unique reads per gene name (as in s14)."""
    lines = gzip.open(f, "rt", encoding="latin-1").read().splitlines()
    if not any(l.startswith("Gene  Name") for l in lines):
        return pd.Series(dtype=float)
    start = next(i for i, l in enumerate(lines) if l.startswith("Gene  Name"))
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])))
    df.columns = [re.sub(r"\s+", " ", x).strip() for x in df.columns]
    return df.groupby("Gene Name")["Num Unique Matching Reads"].sum()


DATA = {}     # acc -> dict(expr=raw features x samples, kind, counts, samples=DataFrame, meta=dict)


def add(acc, expr, kind, counts, samples, **meta):
    s = pd.DataFrame(samples)
    for c in COLS:
        if c not in s:
            s[c] = ""
    DATA[acc] = dict(expr=expr, kind=kind, counts=counts, samples=s[COLS], meta=meta)


# ---------------------------------------------------------------- GSE119578 / GSE119579 (Mayo)
for acc in ["GSE119578", "GSE119579"]:
    m = geo(acc)
    x = ncbi_counts(RAW / f"GSE119580/{acc}/{acc}_raw_counts_GRCh38.p13_NCBI.tsv.gz")
    rows = []
    for g, r in m.iterrows():
        rows.append(dict(gsm=g, donor_id=f"{acc}:{r.title}", included=True, role="baseline",
                         disease={"Asthmatic": "asthma", "Nonasthmatic": "control"}.get(r["ch:disease"], "unknown"),
                         age=r["ch:age"] if r["ch:age"] != "Unknown" else TBD,
                         sex=r["ch:Sex"] if r["ch:Sex"] != "Unknown" else TBD, passage="",
                         serum_condition="10% FBS growth; serum-free (0% FBS) 48 h before harvest (GEO); paper says 24 h",
                         tissue="bronchial (3rd-6th generation, Fong 2018)",
                         notes="untreated (Control); one individual per sample per GEO design; title is a sample label, not a documented donor ID"))
    add(acc, x, "entrez", True, rows, pmid="30385725", platform="Illumina HiSeq 2000 (GPL11154) polyA RNA-seq",
        value_type="counts (NCBI GEO RNA-seq recount, GRCh38.p13; not author RPKM)", lab="Mayo Clinic (Prakash)",
        in_vivo=False, passage="first or second culture (Fong 2018)", serum="10% FBS; 48 h serum-free before harvest")

# ---------------------------------------------------------------- GSE58434 (Penn, priority)
m = geo("GSE58434")
x = ncbi_counts(RAW / "GSE58434/GSE58434_raw_counts_GRCh38.p13_NCBI.tsv.gz")
rows = []
for g, r in m.iterrows():
    base = r["ch:treatment"] == "Baseline"
    rows.append(dict(gsm=g, donor_id=r["ch:donor"], included=base,
                     role="vehicle" if base else "other",
                     disease={"Asthma": "asthma", "Control": "control"}[r["ch:disease"]], age=TBD, sex=TBD,
                     passage="", serum_condition="Ham's F12 + 10% FBS growth; 48 h serum deprivation before 18 h treatment (Himes 2015)",
                     tissue=TBD,
                     notes=("'Baseline' = control vehicle 18 h (treatment_protocol)" if base else f"treatment: {r['ch:treatment']}")))
add("GSE58434", x, "entrez", True, rows, pmid="26207385", platform="Illumina HiSeq 2000 (GPL11154) polyA RNA-seq",
    value_type="counts (NCBI GEO RNA-seq recount, GRCh38.p13; not author FPKM)", lab="Univ. Pennsylvania (Himes/Panettieri)",
    in_vivo=False, passage="P4-7 (GEO) / up to P4 (Himes 2015)", serum="10% FBS; 48 h serum deprivation")
P58434 = set(m.loc[m["ch:treatment"] == "Baseline", "ch:donor"])

# ---------------------------------------------------------------- GSE52778 (Penn; FPKM, LL columns)
m = geo("GSE52778")
f = pd.read_csv(DL / "GSE52778/GSE52778_All_Sample_FPKM_Matrix.txt.gz", sep=" ")
f = f.set_index("gene_short_name")[[c for c in f if "_LL" in c]]
# LL01-04 / 05-08 / 09-12 / 13-16 = donors in GSM order (verified: block structure and treatment
# markers in FPKM; block LL01-04 matches GSE58434 N061311 baseline best, see QC_seq.md)
ll = {"N61311": "LL01", "N052611": "LL05", "N080611": "LL09", "N061011": "LL13"}
rows = []
for g, r in m.iterrows():
    d, trt = r["ch:cell line"], r["ch:treatment"]
    untreated = trt == "Untreated"
    overlap = untreated and d == "N61311"          # GSE58434 donor N061311-M23
    col = f"Untreated_{ll[d]}" if untreated else ""
    note = f"FPKM column {col}" if untreated else f"treatment: {trt}"
    if overlap:
        note += "; donor = GSE58434 N061311 (plan: GSE58434 priority) -> excluded"
    if d == "N061011":
        note += "; expression female (XIST+, RPS4Y1-) although Himes 2014 states four white male donors"
    rows.append(dict(gsm=g, donor_id=d, included=untreated and not overlap,
                     role="vehicle" if untreated else "other", disease="control", age=TBD, sex=TBD, passage="",
                     serum_condition="Ham's F12 + 10% FBS growth; 18 h vehicle (serum during treatment not stated)",
                     tissue=TBD, notes=note, _col=col))
smp = pd.DataFrame(rows)
f = f[[c for c in smp._col if c]]
f.columns = smp.loc[smp._col != "", "gsm"].values
add("GSE52778", f, "symbol", False, smp.drop(columns="_col"), pmid="24926665",
    platform="Illumina HiSeq 2000 (GPL11154) polyA RNA-seq", value_type="FPKM (author, Cufflinks hg19)",
    lab="Univ. Pennsylvania (Himes/Panettieri)", in_vivo=False, passage="P4-7", serum="10% FBS")

# ---------------------------------------------------------------- GSE94335 (Penn; kallisto est_counts)
m = geo("GSE94335")
e1 = pd.read_csv(DL / "Kan2019/kan_tableE1.tsv", sep="\t", dtype=str).set_index("sample")
x = pd.read_csv(DL / "GSE94335/gene_est_counts_by_ensembl.tsv.gz", sep="\t", index_col=0)
x.columns = [c.split("_")[-1] for c in x.columns]
rows = []
for g, r in m.iterrows():
    sid, veh = r["ch:donor"], r["ch:treatment"] == "vehicle"
    if sid in e1.index:
        d = e1.loc[sid, "cell_line"]
        dn = "cell line from Kan 2019 Table E1"
    else:
        d = TBD
        dn = ("sample absent from Kan 2019 Table E1 (E1 lists N012412 pair 28779/28782, which GEO excluded); "
              "expression is female, unlike N012412 (male in GSE58434); best residual-profile match = GSE58434 N120511 "
              "(r=0.64), possible but unverifiable overlap -> kept per plan rule (unverifiable overlap retained)")
    ov = ""
    if d in {p.rsplit("-", 1)[0] for p in P58434}:
        ov = "donor ID identical to GSE58434 -> excluded (plan: GSE58434 priority)"
    elif d == "N021712":
        ov = ("ID differs by one digit from GSE58434 N021612; same sex and best residual-profile match "
              "N021612 (r=0.52) -> treated as probable overlap, excluded")
    rows.append(dict(gsm=g, donor_id=d, included=veh and not ov, role="vehicle" if veh else "other",
                     disease={"asthma": "asthma", "non_asthma": "control"}[r["ch:disease state"]], age=TBD, sex=TBD,
                     passage="", serum_condition="10% FBS growth (Himes recipe); serum deprivation not reported; DMSO vehicle 24 h",
                     tissue=TBD,
                     notes="; ".join(z for z in [f"sample {sid}", dn, ov if veh else "", "" if veh else "budesonide"] if z),
                     _sid=sid))
smp = pd.DataFrame(rows)
x = x[smp._sid]
x.columns = smp.gsm.values
add("GSE94335", x, "ensembl", True, smp.drop(columns="_sid"), pmid="30694689",
    platform="Illumina HiSeq 2500 (GPL16791) stranded polyA RNA-seq",
    value_type="counts (author kallisto est_counts summed transcript->gene; from PostQC_all_sample_TPM file)",
    lab="Univ. Pennsylvania (Himes/Panettieri)", in_vivo=False, passage="P3-4 (Kan 2019)", serum="10% FBS; starvation not reported")

# ---------------------------------------------------------------- GSE179354 (Nationwide Children's; HTSeq counts)
m = geo("GSE179354")
cnt = {}
for fn in sorted((DL / "GSE179354/raw").glob("*.counts.txt.gz")):
    gsm = fn.name.split("_")[0]
    if m.loc[gsm, "ch:treatment"] != "Control":
        continue
    s = pd.read_csv(fn, sep="\t", header=None, index_col=0)[1]
    cnt[gsm] = s[~s.index.str.startswith("__")]
x = pd.DataFrame(cnt)
rows = []
for g, r in m.iterrows():
    ctl = r["ch:treatment"] == "Control"
    rows.append(dict(gsm=g, donor_id=f"{TBD} (sample {r.title})", included=ctl, role="vehicle" if ctl else "other",
                     disease="control", age=TBD, sex=TBD, passage="",
                     serum_condition="DMEM/F12 + 10% FBS growth; serum-starved 48 h (GEO; paper text 24 h); vehicle 0.01% DMSO 18 h",
                     tissue="trachea or lung/bronchus (per sample not reported)",
                     notes=("vehicle control; GEO: n=4 pediatric donors (0-21 y) per group; the 4 controls assumed to be 4 different donors (not documented per sample)"
                            if ctl else f"treatment: {r['ch:treatment']}")))
add("GSE179354", x, "ensembl", True, rows, pmid="35578269", platform="Illumina HiSeq 4000 (GPL18573/GPL20301) polyA RNA-seq",
    value_type="counts (author HTSeq, GRCh38)", lab="Nationwide Children's Hospital (Ohio)", in_vivo=False,
    passage=TBD, serum="10% FBS; 48 h serum-free")

# ---------------------------------------------------------------- GSE135730 (Cleveland Clinic; RPKM)
m = geo("GSE135730")
x = pd.read_csv(DL / "GSE135730/GSE135730_SMC_UT.txt.gz", sep="\t", index_col=0)[["SMC_UT1", "SMC_UT2", "SMC_UT3"]]
t2g = dict(zip(m.title, m.index))
x.columns = [t2g[c] for c in x.columns]
rows = []
for g, r in m.iterrows():
    ut = r["ch:treatment"] == "Unt"
    rows.append(dict(gsm=g, donor_id=TBD, included=ut and r.title == "SMC_UT1", role="baseline" if ut else "other",
                     disease="unknown", age=TBD, sex=TBD, passage="", serum_condition="DMEM/F-12 + 10% FCS (no starvation stated); untreated 4 h",
                     tissue=TBD,
                     notes=("untreated; 3 'biological replicates' with no donor information - only replicate 1 kept "
                            "(cannot confirm distinct donors)" if ut else f"treatment: {r['ch:treatment']}")))
add("GSE135730", x, "ensembl", False, rows, pmid="32051346", platform="Illumina GAIIx (GPL10999) RNA-seq",
    value_type="RPKM (author)", lab="Cleveland Clinic", in_vivo=False, passage=TBD, serum="10% FCS")

# ---------------------------------------------------------------- GSE206434 (Changzhou; TPM)
m = geo("GSE206434")
x = pd.read_csv(DL / "GSE206434/GSE206434_gene.tpm.matrix.txt.gz", sep="\t", index_col=0)[["Con_1", "Con_2", "Con_3"]]
x.columns = ["GSM6253614", "GSM6253615", "GSM6253616"]
rows = []
for g, r in m.iterrows():
    con = r.title.startswith("mRNAseq_con")
    rows.append(dict(gsm=g, donor_id=TBD, included=g == "GSM6253614", role="baseline" if con else "other",
                     disease="unknown", age=TBD, sex=TBD, passage="",
                     serum_condition="DMEM + 10% FBS growth; serum-deprived 24 h, then 72 h culture",
                     tissue=TBD,
                     notes=("control on standard 6-well plate (no stretch); 3 replicates with no donor information - only replicate 1 kept"
                            if con else ("static Bioflex plate (untreated, not the standard condition)" if "Sta" in r.title else "high stretch"))))
add("GSE206434", x, "ensembl", False, rows, pmid="36835223", platform="Illumina NovaSeq 6000 (GPL24676) RNA-seq",
    value_type="TPM (author, RSEM)", lab="Changzhou University", in_vivo=False, passage="P3-10", serum="10% FBS; 24 h serum deprivation")

# ---------------------------------------------------------------- GSE63744 (Salerno/Basel; CAGE)
m = geo("GSE63744")
x = pd.read_csv(DL / "GSE63744/GSE63744_Normalized_gene_expression_data.txt.gz", sep="\t", skiprows=2, index_col=0)
x = x.loc[:, ~x.columns.str.startswith("Unnamed")]
x.columns = [dict(zip(m.title, m.index))[c] for c in x.columns]
# asthma donor age/sex from Alevizos/Chiappetta table 1 (PMC5039037); controls not tabulated
t1 = {"638": ("34", "M"), "662": ("36", "M"), "667": ("51", "F"), "669": ("23", "M"), "670": ("37", "F"),
      "695": ("56", "M"), "738": ("77", "F"), "739": ("64", "M")}
rows = []
for g, r in m.iterrows():
    n = r.title.split("_")[1]
    rows.append(dict(gsm=g, donor_id=n, included=True, role="baseline",
                     disease={"asthma": "asthma", "healthy": "control"}[r["ch:disease state"]],
                     age=t1.get(n, (TBD, TBD))[0], sex=t1.get(n, (TBD, TBD))[1], passage="",
                     serum_condition="RPMI 1640 + 5% FCS (no starvation stated)", tissue="bronchial",
                     notes="untreated CAGE library"))
add("GSE63744", x, "symbol", False, rows, pmid="26863634", platform="CAGE, Illumina HiSeq 1500 (GPL18460)",
    value_type="DESeq-normalised CAGE tag counts (author, Ensembl 75 genes)", lab="Univ. Salerno / Univ. Hospital Basel",
    in_vivo=False, passage=TBD, serum="5% FCS")

# ---------------------------------------------------------------- ENCODE GSE78532 (bronchial) / GSE78546 (tracheal)
for acc, tis in [("GSE78532", "bronchial (main bronchus)"), ("GSE78546", "tracheal (paries membranaceus)")]:
    m = geo(acc)
    cnt = {}
    for fn in sorted((DL / acc).glob("GSM*_gene_quantifications_GRCh38.tsv.gz")):
        q = pd.read_csv(fn, sep="\t", index_col=0)
        cnt[fn.name.split("_")[0]] = q.loc[q.index.str.startswith("ENSG"), "expected_count"]
    rows = [dict(gsm=g, donor_id=r["ch:donor_id"], included=True, role="baseline", disease="unknown",
                 age=r["ch:age"].replace(" year", ""), sex=r["ch:Sex"], passage=r["ch:passage number"],
                 serum_condition=TBD, tissue=tis,
                 notes="commercial primary cells (ENCODE biosample " + r["ch:biosample encode accession"].split(" ")[0] + "); total RNA-seq (rRNA-depleted)")
            for g, r in m.iterrows()]
    add(acc, pd.DataFrame(cnt), "ensembl", True, rows, pmid="22955616",
        platform="Illumina HiSeq 2000 (GPL11154) total RNA-seq", value_type="counts (ENCODE RSEM expected_count, GRCh38)",
        lab="ENCODE, CSHL (Gingeras)", in_vivo=False, passage="P2", serum=TBD)

# ---------------------------------------------------------------- GSE138734 (RNA Atlas; bronchial + tracheal SMC)
m = geo("GSE138734")
x = pd.read_csv(DL / "GSE138734/GSE138734_RNAAtlas_polyA_counts_filtered.txt.gz", sep="\t", index_col=0,
                usecols=["gene_name", "RNAAtlas162", "RNAAtlas163"])
x.columns = ["GSM4117679", "GSM4117682"]
rows = []
for g, tis in [("GSM4117679", "bronchial"), ("GSM4117682", "tracheal")]:
    rows.append(dict(gsm=g, donor_id=TBD + f" ({m.loc[g, 'ch:sample id']})", included=True, role="baseline",
                     disease="unknown", age=TBD, sex=TBD, passage="", serum_condition=TBD, tissue=tis,
                     notes="polyA library; untreated; RNA from ScienCell or Ghent isolates (series-level text); total-RNA library of the same RNA not used"))
for g in ["GSM4117681", "GSM4117684", "GSM4117680", "GSM4117683"]:
    rows.append(dict(gsm=g, donor_id=TBD, included=False, role="other", disease="unknown", age=TBD, sex=TBD,
                     tissue="bronchial" if g in ("GSM4117681", "GSM4117680") else "tracheal",
                     notes="same RNA as the polyA library (total RNA / small RNA library) - not used"))
add("GSE138734", x, "symbol", True, rows, pmid="34140680", platform="Illumina NextSeq 500 / HiSeq 4000 (GPL20301) polyA RNA-seq",
    value_type="counts (author kallisto, gene level, Ensembl v86 gene names; filtered >=0.1 TPM in >=1 atlas sample)",
    lab="Ghent University (RNA Atlas)", in_vivo=False, passage=TBD, serum=TBD)

# ---------------------------------------------------------------- GSE38003 (AMC; in vivo LCM 454)
m = geo("GSE38003")
cnt = {}
for fn in sorted((EXT / "GSE38003/raw").glob("*_GeneStatus.csv.gz")):
    cnt[fn.name.split("_")[0]] = read_454(fn)
x = pd.DataFrame(cnt).fillna(0)
rows = []
for g, r in m.iterrows():
    sid = r.title.split()[-1]
    hs = r["ch:health status"]
    rows.append(dict(gsm=g, donor_id=sid, included=True, role="baseline",
                     disease="asthma" if hs == "Atopic asthma" else "control", age=TBD, sex=TBD, passage="",
                     serum_condition="not applicable (uncultured tissue)", tissue="bronchial (endobronchial biopsy, LCM ASM layer)",
                     notes=f"{hs}; glucocorticoid-free" + ("; identical file to GSE40996 pre-treatment sample (see GSE40996)" if sid.startswith("A") else "")))
add("GSE38003", x, "symbol", True, rows, pmid="24888725", platform="Roche 454 GS FLX+ (GPL14603)",
    value_type="counts (author GS Reference Mapper unique reads per gene, hg19)", lab="Academic Medical Center Amsterdam",
    in_vivo=True, passage="not applicable", serum="not applicable")

# ---------------------------------------------------------------- GSE40996 (AMC; in vivo LCM 454) - duplicate of GSE38003
m = geo("GSE40996")
pre = {"A1pre_plac": "A1", "A2pre_plac": "A2", "A3pre_plac": "A3", "A4pre_plac": "A6", "A5pre_plac": "A10",
       "A6pre_plac": "A11", "A1pre_pred": "A4", "A2pre_pred": "A5", "A3pre_pred": "A7", "A4pre_pred": "A8",
       "A5pre_pred": "A9", "A6pre_pred": "A12"}      # identical GeneStatus content (verified in this script)
g38 = geo("GSE38003")
g38 = dict(zip(g38.title.str.split().str[-1], g38.index))
cnt, rows = {}, []
for fn in sorted((DL / "GSE40996/raw").glob("*_GeneStatus.csv.gz")):
    gsm, sid = fn.name.split("_")[0], fn.name.split("_", 1)[1].replace("_GeneStatus.csv.gz", "")
    r = m.loc[gsm]
    is_pre = r["ch:treatment"].startswith("pre")
    s = read_454(fn)
    cnt[gsm] = s
    if is_pre:
        same = x[g38[pre[sid]]].reindex(s.index.union(x.index)).fillna(0)
        assert (s.reindex(same.index).fillna(0) == same).all(), f"{sid} not identical to GSE38003 {pre[sid]}"
    rows.append(dict(gsm=gsm, donor_id=f"{r['ch:subject']}-{r['ch:treatment'].split('-', 1)[1]} arm",
                     included=False, role="baseline" if is_pre else "other", disease="asthma", age=TBD, sex=TBD,
                     passage="", serum_condition="not applicable (uncultured tissue)",
                     tissue="bronchial (endobronchial biopsy, LCM ASM layer)",
                     notes=(f"pre-treatment; read counts identical gene-by-gene to GSE38003 {pre[sid]} ({g38[pre[sid]]}) -> duplicate, excluded"
                            if is_pre else f"{r['ch:treatment']} (post-treatment, not baseline)")))
add("GSE40996", pd.DataFrame(cnt).fillna(0).iloc[:, :0], "symbol", True, rows, pmid="23491407",
    platform="Roche 454 GS FLX+ (GPL14603)", value_type="counts (author GS Reference Mapper unique reads per gene, hg19)",
    lab="Academic Medical Center Amsterdam", in_vivo=True, passage="not applicable", serum="not applicable",
    status="EXCLUDED", reason="all 12 pre-treatment samples are the same files as GSE38003 asthma samples A1-A12 (identical counts); no new baseline donors")

# ---------------------------------------------------------------- write outputs
MARK = ["MYH11", "ACTA2"]
man, qc = [], []
for acc, d in DATA.items():
    s = d["samples"].copy()
    s["included"] = s.included.astype(bool)
    status = d["meta"].get("status", "INCLUDED")
    inc = s.loc[s.included, "gsm"].tolist()
    out = B / acc
    out.mkdir(parents=True, exist_ok=True)
    s.to_csv(out / "samples.tsv", sep="\t", index=False)
    n_in = n_map = 0
    if status == "INCLUDED":
        y, n_in, n_map = harmonise(d["expr"][inc], d["kind"], d["counts"])
        y.index.name = "gene"
        y.to_csv(out / "expr.tsv.gz", sep="\t", float_format="%.6g", compression="gzip")
        for g in inc:
            v = y[g]
            qc.append(dict(accession=acc, gsm=g, total=float(v.sum()), genes_gt0=int((v > 0).sum()),
                           genes_ge1=int((v >= 1).sum()), n_genes=len(v),
                           **{f"{k}_present": bool(k in v.index and v.get(k, 0) > 0) for k in MARK}))
    else:
        for f in ["expr.tsv.gz"]:
            (out / f).unlink(missing_ok=True)
    mt = d["meta"]
    man.append(dict(accession=acc, PMID=mt["pmid"], platform=mt["platform"], value_type=mt["value_type"],
                    id_mapping={"entrez": "NCBI GeneID->HGNC entrez_id", "ensembl": "Ensembl gene ID (version stripped)->HGNC ensembl_gene_id",
                                "symbol": "symbol->HGNC approved, else unique previous, else unique alias"}[d["kind"]],
                    features_in=n_in, features_mapped=n_map, n_included=len(inc),
                    n_donors=s.loc[s.included, "donor_id"].nunique() if status == "INCLUDED" else 0,
                    lab=mt["lab"], in_vivo=mt["in_vivo"], passage_protocol=mt["passage"], serum_protocol=mt["serum"],
                    status=status, reason=mt.get("reason", "")))
man = pd.DataFrame(man)
man.to_csv(B / "manifest_seq.tsv", sep="\t", index=False)
qc = pd.DataFrame(qc)
qc.to_csv(B / "_qc_seq.tsv", sep="\t", index=False)
pd.set_option("display.width", 250)
print(man[["accession", "value_type", "features_in", "features_mapped", "n_included", "n_donors", "status"]].to_string())
print(qc.groupby("accession").agg(n=("gsm", "size"), total_min=("total", "min"), total_max=("total", "max"),
                                  genes_ge1_med=("genes_ge1", "median"), genes_gt0_med=("genes_gt0", "median"),
                                  n_genes=("n_genes", "first"), MYH11=("MYH11_present", "mean"),
                                  ACTA2=("ACTA2_present", "mean")).round(1).to_string())
