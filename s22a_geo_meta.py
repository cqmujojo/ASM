"""Plan B data prep (s22a): parse GEO series_matrix sample metadata into a flat table.

Reads every *_series_matrix.txt.gz under 修订分析/data_ext/B/_dl/<ACC>/ and writes
_dl/<ACC>/geo_samples.tsv (one row per GSM, all !Sample_ fields; repeated
characteristics fields are split into key: value columns).

    .venv-revision/Scripts/python -I 修订分析/scripts/s22a_geo_meta.py [ACC ...]
"""
import gzip
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DL = ROOT / "修订分析/data_ext/B/_dl"


def parse_matrix(path):
    """Return a GSM-indexed DataFrame of !Sample_ lines from one series matrix."""
    rows = {}
    for line in gzip.open(path, "rt", encoding="utf-8", errors="replace"):
        if line.startswith("!series_matrix_table_begin"):
            break
        if not line.startswith("!Sample_"):
            continue
        key, *vals = line.rstrip("\n").split("\t")
        vals = [v.strip('"') for v in vals]
        key = key[len("!Sample_"):]
        if key.startswith("characteristics"):
            # split "key: value" so each characteristic becomes its own column
            k2 = {}
            for i, v in enumerate(vals):
                if ": " in v:
                    kk, vv = v.split(": ", 1)
                    k2.setdefault("ch:" + kk.strip(), [""] * len(vals))[i] = vv.strip()
            for kk, vv in k2.items():
                if kk in rows:   # same key in two characteristics lines: fill blanks only
                    rows[kk] = [a or b for a, b in zip(rows[kk], vv)]
                else:
                    rows[kk] = vv
            continue
        while key in rows:
            key += "+"
        rows[key] = vals
    df = pd.DataFrame(rows)
    return df.set_index("geo_accession")


if __name__ == "__main__":
    accs = sys.argv[1:] or sorted(p.name for p in DL.iterdir() if p.is_dir())
    for acc in accs:
        mats = sorted((DL / acc).glob("*series_matrix.txt.gz"))
        if not mats:
            continue
        df = pd.concat([parse_matrix(m) for m in mats])
        df.to_csv(DL / acc / "geo_samples.tsv", sep="\t")
        print(acc, df.shape)
