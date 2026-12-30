"""Gene-set scoring (scanpy ``score_genes`` algorithm) and expression-matched random gene sets.

score_genes (Tirosh et al. 2016, as implemented in scanpy.tl.score_genes):
  genes are binned by their mean expression over all cells (n_bins = 25, equal-size bins by rank);
  for every bin that contains a gene of the set, ctrl_size = 50 genes are drawn from that bin;
  score(cell) = mean expression of the set genes - mean expression of the control genes.
The algorithm is reproduced without scanpy (anndata/scanpy cannot be installed on locked-down machines).
Random draws use numpy's Generator with a seed derived from the global seed and the item id, so an item's
score never depends on which other items are analysed.

The score is LINEAR in expression: score(cell) = x_cell . w, with w = +1/|G| on the set genes and -1/|C| on
the controls. Means of the score over any group of cells are therefore (group mean expression) . w, which makes
one-vs-rest effects for 1,000 random gene sets exact and fast.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp

N_BINS = 25
CTRL_SIZE = 50


def item_seed(seed: int, key: str) -> int:
    return int(hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()[:12], 16)


@dataclass
class ExpressionContext:
    """Expression matrix, gene bins and per-label sums for one label column."""
    X: sp.csr_matrix                 # cells x genes, log-normalised (e.g. log1p CP10k)
    genes: pd.Index
    labels: pd.Series                # one label per cell (string)
    seed: int = 0
    gene_pos: dict[str, int] = field(init=False)
    mean_expr: np.ndarray = field(init=False)
    bins: np.ndarray = field(init=False)
    label_names: list[str] = field(init=False)
    codes: np.ndarray = field(init=False)
    n_label: np.ndarray = field(init=False)
    label_sum: np.ndarray = field(init=False)     # labels x genes
    total_sum: np.ndarray = field(init=False)     # genes

    def __post_init__(self):
        self.X = sp.csr_matrix(self.X, dtype=np.float64)
        self.genes = pd.Index([str(g) for g in self.genes])
        self.gene_pos = {g: i for i, g in enumerate(self.genes)}
        self.mean_expr = np.asarray(self.X.mean(axis=0)).ravel()
        n_items = int(np.round(len(self.mean_expr) / (N_BINS - 1)))     # scanpy's binning
        rank = pd.Series(self.mean_expr).rank(method="min").to_numpy()
        self.bins = (rank // max(n_items, 1)).astype(int)
        self._bin_pool = {b: np.flatnonzero(self.bins == b) for b in np.unique(self.bins)}
        self.set_labels(self.labels)

    def set_labels(self, labels: pd.Series) -> None:
        lab = pd.Series(labels).astype(str).reset_index(drop=True)
        if len(lab) != self.X.shape[0]:
            raise ValueError("one label per cell is required")
        self.labels = lab
        self.codes, uniq = pd.factorize(lab, sort=True)
        self.label_names = [str(u) for u in uniq]
        ind = sp.csr_matrix((np.ones(len(self.codes)), (self.codes, np.arange(len(self.codes)))),
                            shape=(len(uniq), len(self.codes)))
        self.n_label = np.asarray(ind.sum(axis=1)).ravel()
        self.label_sum = np.asarray((ind @ self.X).todense())
        self.total_sum = self.label_sum.sum(axis=0)

    @classmethod
    def from_dataset(cls, ds, label_col: str, seed: int = 0) -> "ExpressionContext":
        return cls(ds.X, ds.var_names, ds.obs[label_col], seed=seed)

    @property
    def universe(self) -> set[str]:
        return set(self.genes)

    @property
    def n_cells(self) -> int:
        return self.X.shape[0]

    # ------------------------------------------------------------------ weights
    def _weights_idx(self, idx: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        in_set = np.zeros(len(self.genes), bool)
        in_set[idx] = True
        ctrl: list[int] = []
        for b in np.unique(self.bins[idx]):
            pool = self._bin_pool[b].copy()
            rng.shuffle(pool)
            ctrl.extend(pool[:CTRL_SIZE].tolist())
        ctrl_idx = np.array(sorted(c for c in set(ctrl) if not in_set[c]), dtype=int)
        w = np.zeros(len(self.genes))
        w[idx] = 1.0 / len(idx)
        if len(ctrl_idx):
            w[ctrl_idx] -= 1.0 / len(ctrl_idx)
        return w

    def idx(self, genes: list[str]) -> np.ndarray:
        return np.array([self.gene_pos[g] for g in genes], dtype=int)

    def item_weights(self, key: str, genes: list[str]) -> np.ndarray:
        return self._weights_idx(self.idx(genes), np.random.default_rng(item_seed(self.seed, key)))

    def signed_weights(self, key: str, genes: list[str], signs: list[float]) -> np.ndarray:
        """Signed activity (TF regulons): up-targets minus down-targets, each scored with its own controls."""
        sg = np.asarray(signs, float)
        rng = np.random.default_rng(item_seed(self.seed, key))
        idx = self.idx(genes)
        return self._signed_idx(idx[sg > 0], idx[sg < 0], rng)

    def _signed_idx(self, up: np.ndarray, dn: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = len(up) + len(dn)
        w = np.zeros(len(self.genes))
        if len(up):
            w += len(up) / n * self._weights_idx(up, rng)
        if len(dn):
            w -= len(dn) / n * self._weights_idx(dn, rng)
        return w

    def weights_for(self, key: str, genes: list[str], signs: list[float] | None = None) -> np.ndarray:
        """Item weights: unsigned score_genes, or the signed activity of a regulon if signs are given."""
        return self.item_weights(key, genes) if signs is None else self.signed_weights(key, genes, signs)

    def null_weights(self, key: str, genes: list[str], n: int, signs: list[float] | None = None) -> np.ndarray:
        """n random gene sets of the same size: every gene replaced by a random gene of the same expression bin
        (genes of the item excluded, no duplicates), each scored with its own controls. For a signed regulon the
        replacement keeps the sign of the gene it replaces (same number of activated and repressed targets).
        Returns genes x n."""
        rng = np.random.default_rng(item_seed(self.seed, "null|" + key))
        idx = self.idx(genes)
        excl = np.zeros(len(self.genes), bool)
        excl[idx] = True
        sg = np.ones(len(idx)) if signs is None else np.asarray(signs, float)
        bins = self.bins[idx]
        pools = {}
        all_bins = sorted(self._bin_pool)
        for b in np.unique(bins):
            need = int((bins == b).sum())
            near = sorted(all_bins, key=lambda x: (abs(x - b), x))   # widen to neighbouring bins if the bin is too small
            pool = np.array([], dtype=int)
            for k in range(1, len(near) + 1):
                cand = np.concatenate([self._bin_pool[x] for x in near[:k]])
                pool = cand[~excl[cand]]
                if len(pool) >= need:
                    break
            pools[b] = pool
        order = np.argsort(bins, kind="stable")
        W = np.zeros((len(self.genes), n))
        for j in range(n):
            chosen = np.empty(len(idx), dtype=int)
            for b in np.unique(bins):
                pos = order[bins[order] == b]
                chosen[pos] = rng.choice(pools[b], size=min(len(pos), len(pools[b])), replace=False)[:len(pos)] \
                    if len(pools[b]) >= len(pos) else rng.choice(pools[b], size=len(pos), replace=True)
            if signs is None:
                W[:, j] = self._weights_idx(chosen, rng)
            else:
                W[:, j] = self._signed_idx(chosen[sg > 0], chosen[sg < 0], rng)
        return W

    # ------------------------------------------------------------------ scores
    def cell_scores(self, W: np.ndarray) -> np.ndarray:
        """cells x columns of W (or a vector for one column)."""
        return np.asarray(self.X @ W)

    def label_effects(self, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(mean score per label, mean(label) - mean(rest)) for every column of W: labels x columns."""
        S = self.label_sum @ W
        T = self.total_sum @ W
        n = self.n_label[:, None]
        mean_l = S / n
        mean_rest = (T[None, :] - S) / (self.n_cells - n)
        return mean_l, mean_l - mean_rest
