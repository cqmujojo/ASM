"""Plan B section 3.5: calibration gate.

1. Leave-one-donor-out on Madissoon pseudobulk: markers reselected without the held-out
   donor, held-out columns classified by highest identity score; airway ASM accuracy >= 80%.
2. In vivo LCM ASM (GSE38003): ASM identity index > 0.

    .venv-revision/Scripts/python -I 修订分析/scripts/s23a_calibration.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s23_common import (OUT, identity_index, load_datasets, load_hlca, load_madissoon,
                        pct, scores, select_markers, universe)

log = []
ds = load_datasets()
mc, mm = load_madissoon()
hc, _ = load_hlca()

for drop in [(), ("GSE13168",)]:
    log.append(f"universe (drop {drop or 'none'}): {len(universe(ds, [mc, hc], drop))} genes")
for a, (e, s) in ds.items():
    log.append(f"  {a}: {e.shape[0]} genes, {e.shape[1]} samples")
genes = universe(ds, [mc, hc])
log.append(f"maturity genes in universe: {[g for g in ['MYH11','DES','LMOD1','MYOCD','CNN1','SMTN','ACTG2'] if g in genes]}")

# ---- 1. leave-one-donor-out ----
rows = []
for d in sorted(mm.donor.unique()):
    sets = select_markers(mc, mm, genes, exclude_donor=d)
    held = mm[mm.donor == d]
    sc = scores(pct(mc[held.index], genes), sets)
    for col, r in sc.iterrows():
        rows.append({"column": col, "donor": d, "true": held.loc[col, "cls"],
                     "pred": r.idxmax(), **r.round(2).to_dict()})
loo = pd.DataFrame(rows)
loo.to_csv(OUT / "A_calibration_loo.csv", index=False)
acc = loo.assign(ok=loo.true == loo.pred).groupby("true").ok.agg(["sum", "count"])
log.append("LOO accuracy by class:\n" + acc.to_string())
asm_acc = acc.loc["airway_ASM", "sum"] / acc.loc["airway_ASM", "count"]
log.append(f"GATE 1 airway ASM accuracy = {asm_acc:.0%} (threshold 80%) -> {'PASS' if asm_acc >= .8 else 'FAIL'}")
log.append("confusions:\n" + loo[loo.true != loo.pred][["column", "true", "pred"]].to_string())

# ---- 2. in vivo LCM ----
sets = select_markers(mc, mm, genes)
pd.Series({k: ";".join(v) for k, v in sets.items()}).to_csv(OUT / "A_marker_sets_top50.csv")
e, s = ds["GSE38003"]
sc = scores(pct(e, genes), sets)
ii = identity_index(sc)
sc.assign(identity_index=ii, disease=s.disease).to_csv(OUT / "A_calibration_lcm.csv")
log.append(f"GSE38003 identity index: median {ii.median():.2f}, range {ii.min():.2f} to {ii.max():.2f}, "
           f"{(ii > 0).sum()}/{len(ii)} > 0")
log.append(f"GATE 2 (median > 0) -> {'PASS' if ii.median() > 0 else 'FAIL'}")
log.append("GSE38003 class scores (median):\n" + sc.median().round(1).to_string())

txt = "\n".join(log)
(OUT / "A_calibration_log.txt").write_text(txt, encoding="utf-8")
print(txt)
