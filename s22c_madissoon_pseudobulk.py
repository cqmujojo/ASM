"""s22c_madissoon_pseudobulk.py
Build donor x cell-type pseudobulk references from Madissoon et al. 2023 (Nat Genet, PMID 36543915),
CELLxGENE collection c1241244-b22d-483d-875b-75699efb9f3c, subsets "Smooth muscle cells" and "Fibroblasts".

- Raw counts are taken from adata.raw.X (adata.X is log-normalised); integrality is checked.
- Pseudobulk = sum of raw counts per donor_id x original fine annotation (obs['Celltypes']).
- A merged "Fibroblast_merged" category = all Fibro_* subtypes except Fibro_myofibroblast.
- Donor x type combinations with < 20 cells are dropped (plan section 2).
- Genes: Ensembl IDs mapped to symbols via raw.var['feature_name'] (CELLxGENE GENCODE annotation);
  the few duplicated symbols are summed; full Ensembl->symbol map written alongside.
- No marker selection / scoring is done here (pseudobulk and QC only).

Usage: python s22c_madissoon_pseudobulk.py <ref_dir>
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad

REF = Path(sys.argv[1])
RAW = REF / "raw"
MIN_CELLS = 20
FILES = {"smooth_muscle": "madissoon_smooth_muscle.h5ad", "fibroblasts": "madissoon_fibroblasts.h5ad"}

# Plan roles (section 2 of the pre-registered plan); types not named in the plan are kept but flagged.
PLAN_ROLE = {
    "Muscle_smooth_airway_ASM": "airway_ASM",
    "Muscle_smooth_pulmonary": "pulmonary_vascular_SMC",
    "Muscle_smooth_systemic_arterial": "systemic_arterial_SMC",
    "Muscle_pericyte_pulmonary": "pericyte",
    "Muscle_pericyte_systemic": "pericyte",
    "Fibro_myofibroblast": "myofibroblast",
    "Fibro_adventitial": "fibroblast_subtype",
    "Fibro_alveolar": "fibroblast_subtype",
    "Fibro_peribronchial": "fibroblast_subtype",
    "Fibro_perichondrial": "fibroblast_subtype",
    "Fibro_immune_recruiting": "fibroblast_subtype",
    "Fibroblast_merged": "fibroblast_merged",
}

mats, metas, var_ref, qc = [], [], None, []
for subset, fn in FILES.items():
    a = ad.read_h5ad(RAW / fn)
    X = a.raw.X.tocsr() if a.raw is not None else a.X.tocsr()
    var = (a.raw.var if a.raw is not None else a.var).copy()
    is_int = bool(np.all(np.mod(X.data, 1) == 0)) and X.data.min() >= 0
    qc.append(dict(subset=subset, n_cells=a.n_obs, n_genes=X.shape[1], raw_integer=is_int,
                   X_max=float(a.X.max()), disease=";".join(a.obs.disease.astype(str).unique()),
                   tissue=";".join(a.obs.tissue.astype(str).unique())))
    assert is_int, f"{subset}: raw counts not integer"
    if var_ref is None:
        var_ref = var
    else:
        assert (var_ref.index == var.index).all()
    obs = a.obs.copy()
    obs["ct"] = obs["Celltypes"].astype(str)
    groups = [obs]
    if subset == "fibroblasts":
        fm = obs[obs.ct.str.startswith("Fibro_") & (obs.ct != "Fibro_myofibroblast")].copy()
        fm["ct"] = "Fibroblast_merged"
        groups.append(fm)
    for o in groups:
        for (donor, ct), idx in o.groupby(["donor_id", "ct"], observed=True).indices.items():
            rows = o.index[idx]
            ii = a.obs.index.get_indexer(rows)
            s = np.asarray(X[ii].sum(axis=0)).ravel()
            sub = a.obs.iloc[ii]
            col = f"{donor}|{ct}"
            mats.append(pd.Series(s, index=var.index, name=col))
            metas.append(dict(
                column=col, donor=donor, celltype=ct, subset=subset,
                plan_role=PLAN_ROLE.get(ct, "not_in_plan"), n_cells=len(ii),
                n_nuclei=int((sub.suspension_type.astype(str) == "nucleus").sum()),
                lib_size=int(s.sum()),
                tissue=";".join(f"{k}:{v}" for k, v in sub.tissue.astype(str).value_counts().items()),
                location=";".join(f"{k}:{v}" for k, v in sub.Loc_true.astype(str).value_counts().items()),
                assay=";".join(f"{k}:{v}" for k, v in sub.assay.astype(str).value_counts().items()),
                donor_id_2=sub.donor_id_2.astype(str).iloc[0],
                age=sub.development_stage.astype(str).iloc[0], sex=sub.sex.astype(str).iloc[0],
                smoking=sub["Smoking status"].astype(str).iloc[0],
                disease=";".join(sub.disease.astype(str).unique()),
            ))

meta_all = pd.DataFrame(metas)
meta_all["kept"] = meta_all.n_cells >= MIN_CELLS
meta_all.to_csv(REF / "madissoon_meta_all_combos.tsv", sep="\t", index=False)
meta = meta_all[meta_all.kept].drop(columns="kept").reset_index(drop=True)
M = pd.concat(mats, axis=1)[meta.column]

# Ensembl -> symbol; sum duplicated symbols
gmap = pd.DataFrame({"ensembl_id": var_ref.index, "symbol": var_ref["feature_name"].astype(str).values})
gmap["dup_symbol"] = gmap.symbol.duplicated(keep=False)
gmap.to_csv(REF / "madissoon_gene_map.tsv", sep="\t", index=False)
M.index = gmap.symbol.values
M = M.groupby(level=0, sort=False).sum().round().astype(np.int64)
M.index.name = "gene_symbol"
M.to_csv(REF / "madissoon_pseudobulk_counts.tsv.gz", sep="\t", compression="gzip")
meta.to_csv(REF / "madissoon_meta.tsv", sep="\t", index=False)
pd.DataFrame(qc).to_csv(REF / "madissoon_input_qc.tsv", sep="\t", index=False)
print(pd.DataFrame(qc).to_string())
print("genes", M.shape, "dup symbols summed:", int(gmap.dup_symbol.sum()))
print(meta_all.pivot_table(index="celltype", columns="donor", values="n_cells", fill_value=0).to_string())
