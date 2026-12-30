"""Inspect an .h5ad file for SOPHIA: label columns, gene names, normalisation, embeddings.
Usage: python inspect_h5ad.py path\to\file.h5ad
Reads only with h5py; changes nothing in the file."""
import sys
import h5py
import numpy as np


def col_values(g):
    """Return (values array, is_categorical) for an obs/var column in any anndata encoding."""
    if isinstance(g, h5py.Group) and "categories" in g and "codes" in g:
        cats = np.array([c.decode() if isinstance(c, bytes) else str(c) for c in g["categories"][()]])
        codes = g["codes"][()]
        return np.where(codes >= 0, cats[np.clip(codes, 0, None)], "NA"), True
    if isinstance(g, h5py.Dataset):
        v = g[()]
        if v.dtype.kind in ("S", "O"):
            v = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in v])
        return v, False
    return None, False


def describe_matrix(f, key):
    if key not in f:
        return
    m = f[key]
    if isinstance(m, h5py.Group):
        data = m["data"][: 200000]
        shape = tuple(m.attrs.get("shape", m.attrs.get("h5sparse_shape", ())))
    else:
        data = m[: min(m.shape[0], 200), :].ravel()
        shape = m.shape
    data = data[data != 0]
    is_int = bool(len(data)) and np.allclose(data, np.round(data))
    print(f"\n[{key}] shape={shape}  nonzero sample: min={data.min():.3f} max={data.max():.3f} "
          f"all integers={is_int}" if len(data) else f"\n[{key}] shape={shape}  (no nonzero values in sample)")
    if len(data):
        print("   -> looks like RAW COUNTS" if is_int and data.max() > 20 else
              "   -> looks log-normalised" if data.max() < 15 else "   -> unclear, check")


path = sys.argv[1]
with h5py.File(path, "r") as f:
    print("Top-level keys:", list(f.keys()))
    describe_matrix(f, "X")
    describe_matrix(f, "raw/X")

    print("\n[obs] columns with few distinct values (candidate label columns):")
    obs = f["obs"]
    for c in obs.keys():
        if c.startswith("_"):
            continue
        v, _ = col_values(obs[c])
        if v is None:
            continue
        u, n = np.unique(v.astype(str), return_counts=True)
        if 1 < len(u) <= 40:
            order = np.argsort(-n)
            print(f"  {c} ({len(u)} values): " + ", ".join(f"{u[i]}={n[i]}" for i in order))

    print("\n[var] columns:", [c for c in f["var"].keys()])
    idx_name = f["var"].attrs.get("_index", "_index")
    idx, _ = col_values(f["var"][idx_name])
    print("  var index (first 5):", list(idx[:5]))
    for c in ("feature_name", "gene_symbols", "gene_name"):
        if c in f["var"]:
            v, _ = col_values(f["var"][c])
            print(f"  {c} (first 5):", list(v[:5]))

    print("\n[obsm] embeddings:", list(f["obsm"].keys()) if "obsm" in f else "none")
