"""Plan B (array part): download GEO series matrices, supplementary-file listings and
GPL annotation tables for the single-channel microarray datasets, plus ArrayExpress
SDRF/IDF and processed-file listings. Data only; nothing downloaded is executed.

    .venv-revision/Scripts/python -I 修订分析/scripts/s22b_fetch_array.py [ACC ...]
"""
import re
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "修订分析/data_ext/B"
GEO = ["GSE34313", "GSE63383", "GSE35643", "GSE45251", "GSE57764", "GSE58657",
       "GSE116845", "GSE13168", "GSE18038", "GSE5145"]
AE = ["E-MTAB-7346", "E-MTAB-7406", "E-MTAB-9004"]
FTP = "https://ftp.ncbi.nlm.nih.gov/geo"
S = requests.Session()


def get(url, dest, force=False):
    """Download url to dest (skip if present); return path or None on 404."""
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    for attempt in range(3):
        try:
            r = S.get(url, timeout=300, stream=True)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
            return dest
        except requests.RequestException as e:
            print("  retry", url, e)
            time.sleep(5)
    return None


def listing(url):
    r = S.get(url, timeout=60)
    if r.status_code != 200:
        return []
    return re.findall(r'href="([^"?/][^"]*)"', r.text)


def stub(acc):
    return acc[:-3] + "nnn"


def fetch_geo(acc):
    d = OUT / acc / "raw"
    base = f"{FTP}/series/{stub(acc)}/{acc}"
    for f in listing(base + "/matrix/"):
        if f.endswith(".txt.gz"):
            get(f"{base}/matrix/{f}", d / f)
    sup = [f for f in listing(base + "/suppl/") if not f.startswith("http")]
    (d / "suppl_listing.txt").write_text("\n".join(sup) + "\n")
    # GPL ids from the matrix headers
    gpls = set()
    for m in d.glob("*_series_matrix.txt.gz"):
        import gzip
        with gzip.open(m, "rt", encoding="latin-1") as fh:
            for line in fh:
                if line.startswith("!Series_platform_id"):
                    gpls.update(re.findall(r"GPL\d+", line))
                if line.startswith("!series_matrix_table_begin"):
                    break
    for gpl in sorted(gpls):
        fetch_gpl(gpl)
    print(acc, "matrices:", len(list(d.glob('*_series_matrix.txt.gz'))), "GPL:", sorted(gpls), "suppl:", sup)


def fetch_gpl(gpl):
    d = OUT / "_GPL"
    # full annotation table (SOFT, data view) from GEO
    url = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gpl}&targ=self&form=text&view=data"
    get(url, d / f"{gpl}.soft.txt")
    # NCBI-curated annot file, if one exists
    get(f"{FTP}/platforms/{stub(gpl)}/{gpl}/annot/{gpl}.annot.gz", d / f"{gpl}.annot.gz")


def fetch_ae(acc):
    d = OUT / acc / "raw"
    base = f"https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/{acc[-3:]}/{acc}/Files/"
    files = listing(base)
    if not files:  # alternative layout
        base = f"https://www.ebi.ac.uk/biostudies/files/{acc}/"
    (d.mkdir(parents=True, exist_ok=True))
    (d / "files_listing.txt").write_text("\n".join(files) + "\n")
    for f in files:
        # metadata and all author-processed text files; CEL files only listed (sizes)
        if f.endswith(".txt"):
            get(base + f, d / f)
    sizes = []
    for f in files:
        if f.upper().endswith(".CEL"):
            h = S.head(base + f, timeout=60, allow_redirects=True)
            sizes.append(f"{f}\t{h.headers.get('Content-Length', 'NA')}")
    (d / "cel_sizes.tsv").write_text("file\tbytes\n" + "\n".join(sizes) + "\n")
    print(acc, files)


if __name__ == "__main__":
    accs = sys.argv[1:] or GEO + AE
    for a in accs:
        (fetch_ae if a.startswith("E-") else fetch_geo)(a)
