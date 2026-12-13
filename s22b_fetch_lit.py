"""Plan B (array part): fetch Europe PMC full text (if open access) or abstracts for the
array datasets' source papers, plus the HGNC complete set and missing GPL annot files.
Used only to read donor / passage / serum metadata. Data only.

    .venv-revision/Scripts/python -I 修订分析/scripts/s22b_fetch_lit.py
"""
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "修订分析/data_ext/B"
PMIDS = ["21257922", "27325752", "24393021", "23590298", "24886442", "25041788", "30135301",
         "19059887", "20435685", "17213369", "22108207"]
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"


def save(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        return
    r = requests.get(url, timeout=300)
    if r.status_code == 200 and r.content:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(r.content)
    else:
        print("missing", url, r.status_code)


for pmid in PMIDS:
    meta = requests.get(f"{EPMC}/search", params={"query": f"EXT_ID:{pmid} AND SRC:MED", "format": "json",
                                                  "resultType": "core"}, timeout=60).json()
    res = meta["resultList"]["result"]
    if not res:
        print(pmid, "not found")
        continue
    r = res[0]
    (OUT / "_lit").mkdir(parents=True, exist_ok=True)
    (OUT / "_lit" / f"{pmid}_abstract.txt").write_text(
        f"{r.get('title')}\n{r.get('journalTitle')} {r.get('pubYear')}\n{r.get('pmcid')}\n\n{r.get('abstractText', '')}\n",
        encoding="utf-8")
    if r.get("pmcid"):
        save(f"{EPMC}/{r['pmcid']}/fullTextXML", OUT / "_lit" / f"{pmid}_{r['pmcid']}.xml")
    print(pmid, r.get("pmcid"), r.get("title", "")[:90])

save("https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt",
     OUT / "_GPL/hgnc_complete_set.txt")
save("https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL96/annot/GPL96.annot.gz", OUT / "_GPL/GPL96.annot.gz")
save("https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz",
     OUT / "_GPL/Homo_sapiens.gene_info.gz")
