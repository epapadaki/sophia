"""Prepare a CELLxGENE .h5ad for SOPHIA, on a COPY of the file.

Two changes only:
  1. X: raw counts -> log1p(counts / total counts of the cell * 10,000)   (log1p CP10k)
  2. gene names: Ensembl IDs -> gene symbols from var['feature_name']
     (a symbol that occurs more than once keeps its first gene; later copies get the suffix _2, _3, ...)
Labels (obs), the embedding (obsm) and everything else are left as they are.

Usage: python prepare_h5ad.py input.h5ad output.h5ad
"""
import shutil
import sys

import h5py
import numpy as np


def read_strings(ds):
    v = ds[()]
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in v], dtype=object)


def read_col(g):
    if isinstance(g, h5py.Group) and "categories" in g:
        cats = read_strings(g["categories"])
        return cats[g["codes"][()]]
    return read_strings(g)


def main(src, dst):
    if src == dst:
        sys.exit("Output must be a different file from the input.")
    shutil.copyfile(src, dst)
    with h5py.File(dst, "r+") as f:
        # ---- 1. log-normalise X
        X = f["X"]
        if not isinstance(X, h5py.Group):
            sys.exit("X is a dense matrix; this script handles sparse X only.")
        enc = X.attrs.get("encoding-type", "csr_matrix")
        enc = enc.decode() if isinstance(enc, bytes) else enc
        shape = tuple(int(s) for s in X.attrs["shape"])
        data = X["data"][()].astype(np.float32)
        if data.size and not np.allclose(data, np.round(data)):
            sys.exit("X does not contain integer counts; it may already be normalised. Nothing changed in the copy's X.")
        indptr = X["indptr"][()]
        if enc == "csr_matrix":
            rows = np.repeat(np.arange(shape[0]), np.diff(indptr))
        else:  # csc: row index of each value is in 'indices'
            rows = X["indices"][()]
        totals = np.bincount(rows, weights=data, minlength=shape[0])
        if np.any(totals[np.unique(rows)] == 0):
            sys.exit("Some cells have zero total counts.")
        scale = (1e4 / totals).astype(np.float32)       # per-cell factor, so no large float64 copy is made
        new = np.log1p(data * scale[rows])
        attrs = dict(X["data"].attrs)
        del X["data"]
        X.create_dataset("data", data=new, compression="gzip")
        for k, v in attrs.items():
            X["data"].attrs[k] = v

        # ---- 2. gene symbols as gene names
        var = f["var"]
        idx_key = var.attrs.get("_index", "_index")
        idx_key = idx_key.decode() if isinstance(idx_key, bytes) else idx_key
        if "feature_name" not in var:
            sys.exit("var has no 'feature_name' column.")
        sym = read_col(var["feature_name"])
        seen, out = {}, []
        for s in sym:
            n = seen.get(s, 0) + 1
            seen[s] = n
            out.append(s if n == 1 else f"{s}_{n}")
        ens = read_strings(var[idx_key])
        iattrs = dict(var[idx_key].attrs)
        del var[idx_key]
        var.create_dataset(idx_key, data=np.array(out, dtype=object), dtype=h5py.string_dtype())
        for k, v in iattrs.items():
            var[idx_key].attrs[k] = v
        if "gene_ids" not in var:          # keep the Ensembl IDs as a column
            var.create_dataset("gene_ids", data=ens, dtype=h5py.string_dtype())
            var["gene_ids"].attrs["encoding-type"] = "string-array"
            var["gene_ids"].attrs["encoding-version"] = "0.2.0"
            order = list(var.attrs.get("column-order", []))
            var.attrs["column-order"] = np.array(order + ["gene_ids"], dtype=object)

    n_dup = sum(1 for v in seen.values() if v > 1)
    print(f"Done: {dst}")
    print(f"  cells x genes: {shape[0]} x {shape[1]}")
    print(f"  X: log1p(CP10k); max value now {new.max():.2f}")
    print(f"  genes renamed to symbols; {n_dup} symbols occurred more than once (later copies suffixed _2, _3, ...)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
