"""s22c_hlca_remote_pseudobulk.py
Donor x ann_finest_level pseudobulk from HLCA core (Sikkema 2023, PMID 37291214) by REMOTE row reading
of raw/X (CSR) in the CELLxGENE h5ad via h5py + fsspec (HTTP range requests). No full download.

Design:
- Target rows (selected labels) are grouped into contiguous segments (gap < GAP nnz merged), each read as
  one slice of raw/X/data + raw/X/indices, then split back into rows and summed per donor x label.
- Segments are processed in batches by a pool of worker processes (each with its own HTTP handle).
  Every finished batch is saved as a checkpoint (.npz); re-running skips finished batches (resume).
- Failed reads are retried with backoff; a failed batch is simply left for the next run.
- Row order of the local obs table is verified against the remote obs before starting.

Usage:
  python s22c_hlca_remote_pseudobulk.py run   <url> <obs_csv> <ckpt_dir> <n_workers>
  python s22c_hlca_remote_pseudobulk.py merge <url> <obs_csv> <ckpt_dir> <ref_dir>
Runs in the fsspec/h5py venv (tmp_hlca); merge needs pandas only + remote var.
"""
import sys, os, time, json
from pathlib import Path
import numpy as np
import pandas as pd

LABELS = ["Smooth muscle", "SM activated stress response", "Smooth muscle FAM83D+", "Myofibroblasts",
          "Pericytes", "Adventitial fibroblasts", "Peribronchial fibroblasts", "Alveolar fibroblasts"]
GAP = 10_000          # merge rows into one read if the nnz gap between them is below this
BATCH = 60            # segments per checkpoint batch
MIN_CELLS = 20


def open_h5(url):
    import fsspec, h5py
    fh = fsspec.filesystem("http").open(url, block_size=2 ** 20)
    return h5py.File(fh, "r")


def plan(obs_csv, ckpt):
    """Build segments/batches once and store them in the checkpoint dir."""
    pf = ckpt / "plan.npz"
    if pf.exists():
        z = np.load(pf, allow_pickle=True)
        return z["rows"], z["gid"], z["segs"], list(z["groups"])
    raise SystemExit("plan.npz missing; run 'prep' first")


def prep(url, obs_csv, ckpt):
    ckpt.mkdir(parents=True, exist_ok=True)
    obs = pd.read_csv(obs_csv)
    f = open_h5(url)
    # verify row order: compare remote ann_finest_level with local table
    g = f["obs/ann_finest_level"]
    cats = g["categories"][:].astype(str); codes = g["codes"][:]
    remote = np.where(codes >= 0, cats[codes], "NA")
    assert len(remote) == len(obs) and (remote == obs.ann_finest_level.astype(str).values).all(), "obs order mismatch"
    ip = f["raw/X/indptr"][:]
    rows = np.where(obs.ann_finest_level.isin(LABELS))[0]
    key = obs.donor_id.astype(str) + "|" + obs.ann_finest_level.astype(str)
    groups = sorted(key.iloc[rows].unique())
    gmap = {k: i for i, k in enumerate(groups)}
    gid = np.array([gmap[k] for k in key.iloc[rows]])
    segs = [[0, 0]]  # indices into rows (inclusive)
    for j in range(1, len(rows)):
        if ip[rows[j]] - ip[rows[segs[-1][1]] + 1] < GAP:
            segs[-1][1] = j
        else:
            segs.append([j, j])
    segs = np.array(segs)
    np.savez(ckpt / "plan.npz", rows=rows, gid=gid, segs=segs, groups=np.array(groups, dtype=object),
             ip=ip)
    var = pd.DataFrame({"ensembl_id": f["raw/var/_index"][:].astype(str)})
    fn = f["raw/var/feature_name"]
    if hasattr(fn, "keys"):
        c = fn["categories"][:].astype(str); k = fn["codes"][:]; var["symbol"] = c[k]
    else:
        var["symbol"] = fn[:].astype(str)
    var.to_csv(ckpt / "var.tsv", sep="\t", index=False)
    print("rows", len(rows), "groups", len(groups), "segments", len(segs),
          "batches", int(np.ceil(len(segs) / BATCH)), "genes", len(var))


def work(args):
    url, ckpt, b = args
    out = Path(ckpt) / f"b{b:05d}.npz"
    if out.exists():
        return b, "skip", 0.0
    z = np.load(Path(ckpt) / "plan.npz", allow_pickle=True)
    rows, gid, segs, ip = z["rows"], z["gid"], z["segs"], z["ip"]
    ng = int(pd.read_csv(Path(ckpt) / "var.tsv", sep="\t").shape[0])
    t = time.time()
    for attempt in range(6):
        try:
            f = open_h5(url)
            d, ix = f["raw/X/data"], f["raw/X/indices"]
            acc, ncell, nonint = {}, {}, 0
            for s0, s1 in segs[b * BATCH:(b + 1) * BATCH]:
                r0, r1 = rows[s0], rows[s1]
                base = ip[r0]
                dd = d[base:ip[r1 + 1]]; ii = ix[base:ip[r1 + 1]]
                for j in range(s0, s1 + 1):
                    r = rows[j]; a, e = ip[r] - base, ip[r + 1] - base
                    v = acc.setdefault(int(gid[j]), np.zeros(ng))
                    np.add.at(v, ii[a:e], dd[a:e])
                    ncell[int(gid[j])] = ncell.get(int(gid[j]), 0) + 1
                    nonint += int(np.any(np.mod(dd[a:e], 1) != 0))
            keys = np.array(sorted(acc), dtype=np.int64)
            tmp = out.with_suffix(".tmp.npz")
            np.savez(tmp, keys=keys, sums=np.vstack([acc[k] for k in keys]),
                     ncell=np.array([ncell[k] for k in keys]), nonint=nonint)
            os.replace(tmp, out)
            return b, "ok", time.time() - t
        except Exception as ex:  # network hiccup: back off and retry
            err = repr(ex)
            time.sleep(min(300, 10 * 2 ** attempt))
    return b, "fail:" + err[:200], time.time() - t


def run(url, obs_csv, ckpt, nw):
    from multiprocessing import Pool
    z = np.load(ckpt / "plan.npz", allow_pickle=True)
    nb = int(np.ceil(len(z["segs"]) / BATCH))
    todo = [b for b in range(nb) if not (ckpt / f"b{b:05d}.npz").exists()]
    t0 = time.time(); done = nb - len(todo)
    print(f"{time.ctime()} start: {len(todo)} batches todo of {nb}, workers {nw}", flush=True)
    with Pool(nw) as p:
        for b, st, dt in p.imap_unordered(work, [(url, str(ckpt), b) for b in todo]):
            done += st in ("ok", "skip")
            el = time.time() - t0
            print(f"{time.ctime()} batch {b} {st} {dt:.0f}s | done {done}/{nb} | elapsed {el/3600:.2f} h", flush=True)
    left = [b for b in range(nb) if not (ckpt / f"b{b:05d}.npz").exists()]
    print("REMAINING", len(left), flush=True)


def merge(obs_csv, ckpt, ref):
    z = np.load(ckpt / "plan.npz", allow_pickle=True)
    groups = list(z["groups"]); nb = int(np.ceil(len(z["segs"]) / BATCH))
    var = pd.read_csv(ckpt / "var.tsv", sep="\t")
    S = np.zeros((len(groups), len(var))); N = np.zeros(len(groups), int); nonint = 0
    for b in range(nb):
        q = np.load(ckpt / f"b{b:05d}.npz")  # fails loudly if any batch missing
        S[q["keys"]] += q["sums"]; N[q["keys"]] += q["ncell"]; nonint += int(q["nonint"])
    obs = pd.read_csv(obs_csv)
    obs["key"] = obs.donor_id.astype(str) + "|" + obs.ann_finest_level.astype(str)
    expect = obs.key.value_counts()
    assert all(expect[g] == N[i] for i, g in enumerate(groups)), "cell count mismatch"
    meta = []
    for i, g in enumerate(groups):
        sub = obs[obs.key == g]
        meta.append(dict(column=g, donor=sub.donor_id.iloc[0], celltype=sub.ann_finest_level.iloc[0],
                         n_cells=int(N[i]), lib_size=float(S[i].sum()),
                         study=";".join(sub.study.astype(str).unique()),
                         tissue=";".join(f"{k}:{v}" for k, v in sub.tissue.astype(str).value_counts().items()),
                         kept=bool(N[i] >= MIN_CELLS)))
    meta = pd.DataFrame(meta)
    meta.to_csv(ref / "hlca_meta_all_combos.tsv", sep="\t", index=False)
    keep = meta.kept.values
    M = pd.DataFrame(S[keep].T, index=var.symbol.values, columns=meta.column[keep])
    var["dup_symbol"] = var.symbol.duplicated(keep=False)
    var.to_csv(ref / "hlca_gene_map.tsv", sep="\t", index=False)
    M = M.groupby(level=0, sort=False).sum()
    M.index.name = "gene_symbol"
    isint = np.allclose(M.values, np.round(M.values))
    if isint:
        M = M.round().astype(np.int64)
    M.to_csv(ref / "hlca_pseudobulk_counts.tsv.gz", sep="\t", compression="gzip")
    meta[keep].drop(columns="kept").to_csv(ref / "hlca_meta.tsv", sep="\t", index=False)
    print("matrix", M.shape, "integer sums", isint, "non-integer cells", nonint,
          "dup symbols", int(var.dup_symbol.sum()))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        prep(sys.argv[2], sys.argv[3], Path(sys.argv[4]))
    elif cmd == "run":
        run(sys.argv[2], sys.argv[3], Path(sys.argv[4]), int(sys.argv[5]))
    elif cmd == "merge":
        merge(sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5]))
