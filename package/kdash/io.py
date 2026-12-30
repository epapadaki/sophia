"""A small AnnData-like container + readers that need only h5py (or nothing, for .npz).

kdash does not depend on anndata (or scanpy): on locked-down machines its native dependencies (zarr /
numcodecs) may not load. ``read_h5ad`` reads the anndata on-disk format (encoding-type attributes)
with h5py; ``Dataset.save_npz`` / ``load_npz`` give a portable cache that needs only numpy.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp


@dataclass
class Dataset:
    X: sp.csr_matrix                      # log1p(CP10k) (cells x genes)
    obs: pd.DataFrame                     # index = cell names
    var: pd.DataFrame                     # index = gene names
    layers: dict[str, sp.csr_matrix] = field(default_factory=dict)
    obsm: dict[str, np.ndarray] = field(default_factory=dict)
    uns: dict[str, Any] = field(default_factory=dict)

    @property
    def n_obs(self) -> int:
        return self.X.shape[0]

    @property
    def n_vars(self) -> int:
        return self.X.shape[1]

    @property
    def obs_names(self) -> pd.Index:
        return self.obs.index

    @property
    def var_names(self) -> pd.Index:
        return self.var.index

    def __repr__(self) -> str:
        return (f"Dataset {self.n_obs} x {self.n_vars}; obs: {list(self.obs.columns)}; "
                f"layers: {list(self.layers)}; obsm: {list(self.obsm)}; uns: {list(self.uns)}")

    def subset(self, cells: np.ndarray | pd.Series | list | None = None,
               genes: np.ndarray | pd.Series | list | None = None) -> "Dataset":
        """Row/column subset by boolean mask or integer positions or names."""
        ci = self._idx(cells, self.obs.index)
        gi = self._idx(genes, self.var.index)
        X = self.X[ci][:, gi]
        obs = self.obs.iloc[ci].copy()
        for c in obs.columns:
            if isinstance(obs[c].dtype, pd.CategoricalDtype):
                obs[c] = obs[c].cat.remove_unused_categories()
        return Dataset(sp.csr_matrix(X), obs, self.var.iloc[gi].copy(),
                       {k: sp.csr_matrix(v[ci][:, gi]) for k, v in self.layers.items()},
                       {k: v[ci] for k, v in self.obsm.items()}, self.uns)

    @staticmethod
    def _idx(sel, index: pd.Index) -> np.ndarray:
        if sel is None:
            return np.arange(len(index))
        sel = np.asarray(sel)
        if sel.dtype == bool:
            return np.where(sel)[0]
        if sel.dtype.kind in "iu":
            return sel
        return index.get_indexer(sel)

    # ------------------------------------------------------------------ npz cache
    def save_npz(self, path: str | Path) -> Path:
        arrs: dict[str, np.ndarray] = {}

        def put_csr(prefix: str, m: sp.csr_matrix) -> None:
            m = sp.csr_matrix(m)
            arrs[f"{prefix}/data"], arrs[f"{prefix}/indices"] = m.data, m.indices
            arrs[f"{prefix}/indptr"], arrs[f"{prefix}/shape"] = m.indptr, np.array(m.shape)

        put_csr("X", self.X)
        for k, v in self.layers.items():
            put_csr(f"layers/{k}", v)
        for k, v in self.obsm.items():
            arrs[f"obsm/{k}"] = np.asarray(v)
        meta = {"obs": _df_meta(self.obs), "var": _df_meta(self.var), "layers": list(self.layers),
                "obsm": list(self.obsm)}
        for name, df in (("obs", self.obs), ("var", self.var)):
            arrs[f"{name}/_index"] = df.index.to_numpy(dtype=str)
            for c in df.columns:
                s = df[c]
                arrs[f"{name}/{c}"] = (s.to_numpy() if _is_plain(s.dtype)
                                       else s.astype(str).to_numpy(dtype=str))
        arrs["_meta"] = np.array(json.dumps(meta))
        arrs["_uns"] = np.array(json.dumps(self.uns, default=_jsonable))
        path = Path(path)
        np.savez_compressed(path, **arrs)
        return path

    @classmethod
    def load_npz(cls, path: str | Path) -> "Dataset":
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["_meta"]))

        def csr(prefix: str) -> sp.csr_matrix:
            return sp.csr_matrix((z[f"{prefix}/data"], z[f"{prefix}/indices"], z[f"{prefix}/indptr"]),
                                 shape=tuple(z[f"{prefix}/shape"]))

        dfs = {}
        for name in ("obs", "var"):
            cols = {}
            for c, kind in meta[name]:
                v = z[f"{name}/{c}"]
                cols[c] = pd.Categorical(v) if kind == "category" else (v.astype(object) if kind == "object" else v)
            dfs[name] = pd.DataFrame(cols, index=pd.Index(z[f"{name}/_index"].astype(object)))
        return cls(csr("X"), dfs["obs"], dfs["var"], {k: csr(f"layers/{k}") for k in meta["layers"]},
                   {k: z[f"obsm/{k}"] for k in meta["obsm"]}, json.loads(str(z["_uns"])))


def _is_plain(d) -> bool:
    """numeric or bool numpy dtype (stored as is); everything else is stored as strings."""
    return isinstance(d, np.dtype) and d.kind in "biuf"


def _df_meta(df: pd.DataFrame) -> list[tuple[str, str]]:
    out = []
    for c in df.columns:
        d = df[c].dtype
        out.append((c, "category" if isinstance(d, pd.CategoricalDtype) else (str(d) if _is_plain(d) else "object")))
    return out


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        return x.item()
    return str(x)


# ====================================================================== h5ad via h5py
def _s(x) -> str:
    return x.decode() if isinstance(x, (bytes, bytearray)) else str(x)


def _enc(obj) -> str:
    return _s(obj.attrs.get("encoding-type", ""))


def _read_elem(obj):
    """Read one anndata element (h5py Group/Dataset) into numpy / pandas / dict."""
    import h5py  # type: ignore

    if isinstance(obj, h5py.Dataset):
        if obj.shape == ():
            v = obj[()]
            return _s(v) if isinstance(v, (bytes, str)) or obj.dtype.kind in "OS" else v
        if obj.dtype.kind in "OS":
            return np.array([_s(x) for x in obj.asstr()[()]], dtype=object)
        return obj[()]
    enc = _enc(obj)
    if enc in ("csr_matrix", "csc_matrix"):
        shape = tuple(int(x) for x in obj.attrs["shape"])
        cls = sp.csr_matrix if enc == "csr_matrix" else sp.csc_matrix
        return sp.csr_matrix(cls((obj["data"][()], obj["indices"][()], obj["indptr"][()]), shape=shape))
    if enc == "categorical":
        cats = _read_elem(obj["categories"])
        codes = obj["codes"][()]
        return pd.Categorical.from_codes(codes, categories=list(cats), ordered=bool(obj.attrs.get("ordered", False)))
    if enc in ("nullable-string-array", "nullable-integer", "nullable-boolean"):
        vals = _read_elem(obj["values"])
        if "mask" in obj:
            mask = obj["mask"][()]
            vals = np.where(mask, None, vals).astype(object) if vals.dtype == object else np.ma.masked_array(vals, mask)
        return vals
    if enc == "dataframe":
        idx_key = _s(obj.attrs.get("_index", "_index"))
        order = [_s(c) for c in obj.attrs.get("column-order", [])]
        cols = {c: _read_elem(obj[c]) for c in order}
        index = pd.Index(np.asarray(_read_elem(obj[idx_key]), dtype=object))
        return pd.DataFrame(cols, index=index)
    # dict / plain group
    return {k: _read_elem(obj[k]) for k in obj.keys()}


def read_h5ad(path: str | Path, layers: bool = True, uns: bool = True) -> Dataset:
    import h5py  # type: ignore

    with h5py.File(path, "r") as f:
        X = _read_elem(f["X"])
        if not sp.issparse(X):
            X = sp.csr_matrix(X)
        obs, var = _read_elem(f["obs"]), _read_elem(f["var"])
        lay = {k: sp.csr_matrix(_read_elem(f["layers"][k])) for k in f["layers"]} if layers and "layers" in f else {}
        obsm = {k: np.asarray(_read_elem(f["obsm"][k])) for k in f["obsm"]} if "obsm" in f else {}
        u = _read_elem(f["uns"]) if uns and "uns" in f else {}
    return Dataset(sp.csr_matrix(X, dtype=np.float32), obs, var, lay, obsm, u)


def load_dataset(path: str | Path) -> Dataset:
    """.npz cache or .h5ad (via h5py)."""
    path = Path(path)
    if path.suffix == ".npz":
        return Dataset.load_npz(path)
    return read_h5ad(path)
