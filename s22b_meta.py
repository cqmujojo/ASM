"""Plan B (array part): GEO series-matrix sample header -> per-sample table (inspection aid).

    .venv-revision/Scripts/python -I 修订分析/scripts/s22b_meta.py <matrix.txt.gz> <out.tsv>
"""
import csv
import gzip
import sys

import pandas as pd


def sample_table(path):
    rows = {}
    counts = {}
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                break
            if not line.startswith("!Sample_"):
                continue
            parts = next(csv.reader([line.rstrip("\n")], delimiter="\t"))
            key = parts[0][8:]
            counts[key] = counts.get(key, 0) + 1
            if counts[key] > 1:
                key = f"{key}.{counts[key]}"
            rows[key] = parts[1:]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = sample_table(sys.argv[1])
    keep = [c for c in df.columns if c.split(".")[0] in ("title", "geo_accession", "source_name_ch1", "characteristics_ch1", "description", "supplementary_file", "platform_id")]
    df[keep].to_csv(sys.argv[2], sep="\t", index=False)
