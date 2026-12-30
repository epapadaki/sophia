"""Ligand-receptor (LR) pairs: loading, scoring between labels, and the label-permutation test.

Sources
  * OmniPath consensus (LIANA): ligand, receptor; complexes are written as SUBUNIT1_SUBUNIT2.
  * CellPhoneDB (interaction_input + complex_input + gene_input + protein_input): partners are UniProt ids or
    complex names; complexes have up to 5 UniProt subunits. Orientation: for 'Ligand-Receptor' interactions
    partner_a is the ligand and partner_b the receptor, unless partner_a is flagged as a receptor and partner_b is
    not (then they are swapped). Other interactions (adhesion, ligand-ligand, receptor-receptor, gap junctions)
    are kept as partner_a -> partner_b and marked undirected.
  A pair present in both sources (same ligand and receptor genes) is kept once, with both sources listed.

Scoring (for every sender label s and receiver label t)
  mean(side, label) = mean log-normalised expression over the label's cells; for a complex, the MINIMUM over
  its subunits.  score(s -> t) = mean(ligand, s) x mean(receptor, t).
  p = empirical one-sided p over N permutations of the label assignments of the cells (the same permutations for
      every pair, so a pair's p never depends on the other pairs): (1 + #perm >= observed) / (N + 1).
  fdr = Benjamini-Hochberg over all pairs x sender x receiver reported.
  pct_ligand / pct_receptor: % of cells of the sender (receiver) expressing the ligand (receptor), minimum over
  subunits. Marker: fdr < 0.05 and both pct >= min_pct (default 10 %, as in CellPhoneDB).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .scoring import ExpressionContext, item_seed
from .stats import bh

N_PERM = 1000
MIN_PCT = 0.10


@dataclass(frozen=True)
class LRPair:
    item_id: str
    ligand: str                    # display name (complex: subunits joined by '_')
    receptor: str
    ligand_genes: tuple[str, ...]
    receptor_genes: tuple[str, ...]
    sources: tuple[str, ...]
    directed: bool = True
    classification: str = ""

    @property
    def genes(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self.ligand_genes + self.receptor_genes))

    def present(self, universe: set[str]) -> list[str]:
        return [g for g in self.genes if g in universe]

    def complete(self, universe: set[str]) -> bool:
        return all(g in universe for g in self.genes)


def lr_item_id(ligand: str, receptor: str) -> str:
    return f"LR::{ligand} → {receptor}"


def load_lr(root: str | Path) -> dict[str, LRPair]:
    root = Path(root) / "ligand_receptor"
    pairs: dict[tuple, dict] = {}

    def add(lg: tuple, rg: tuple, src: str, directed: bool, cls: str = ""):
        lg = tuple(g for g in lg if g)
        rg = tuple(g for g in rg if g)
        if not lg or not rg:
            return
        key = (lg, rg)
        d = pairs.setdefault(key, {"sources": [], "directed": directed, "cls": cls})
        if src not in d["sources"]:
            d["sources"].append(src)
        d["directed"] = d["directed"] or directed
        d["cls"] = d["cls"] or cls

    op = root / "omnipath_consensus_LR_human.csv"
    if op.exists():
        for lig, rec in pd.read_csv(op)[["ligand", "receptor"]].astype(str).itertuples(index=False):
            add(tuple(lig.split("_")), tuple(rec.split("_")), "OmniPath", True)
    ii = root / "interaction_input.csv"
    if ii.exists():
        gi = pd.read_csv(root / "gene_input.csv")
        u2g: dict[str, str] = {}
        for u, sym, name in gi[["uniprot", "hgnc_symbol", "gene_name"]].itertuples(index=False):
            if isinstance(u, str) and u not in u2g:
                g = sym if isinstance(sym, str) and sym else name
                if isinstance(g, str) and g:
                    u2g[u] = g
        ci = pd.read_csv(root / "complex_input.csv")
        cx = {r["complex_name"]: [r[f"uniprot_{i}"] for i in range(1, 6) if isinstance(r.get(f"uniprot_{i}"), str)]
              for _, r in ci.iterrows()}
        pi = pd.read_csv(root / "protein_input.csv")
        is_rec = dict(zip(pi["uniprot"], pi["receptor"].astype(str).str.upper() == "TRUE"))
        is_rec.update(dict(zip(ci["complex_name"], ci["receptor"].astype(str).str.upper() == "TRUE")))

        def genes(p: str) -> tuple | None:
            us = cx.get(p, [p])
            gs = [u2g.get(u) for u in us]
            return None if any(g is None for g in gs) else tuple(gs)

        df = pd.read_csv(ii)
        for a, b, d, cls in df[["partner_a", "partner_b", "directionality", "classification"]].itertuples(index=False):
            ga, gb = genes(a), genes(b)
            if ga is None or gb is None:
                continue
            directed = d == "Ligand-Receptor"
            if directed and is_rec.get(a, False) and not is_rec.get(b, False):
                ga, gb = gb, ga
            add(ga, gb, "CellPhoneDB", directed, cls if isinstance(cls, str) else "")
    out = {}
    for (lg, rg), d in pairs.items():
        lig, rec = "_".join(lg), "_".join(rg)
        iid = lr_item_id(lig, rec)
        out[iid] = LRPair(iid, lig, rec, lg, rg, tuple(d["sources"]), d["directed"], d["cls"])
    return out


# ---------------------------------------------------------------------- scoring
def _side(M: np.ndarray, cols: list[list[int]]) -> np.ndarray:
    """labels x pairs: minimum over the subunit columns of M (labels x genes)."""
    return np.column_stack([M[:, c].min(axis=1) for c in cols])


def lr_scores(ctx: ExpressionContext, pairs: list[LRPair], n_perm: int = N_PERM, min_pct: float = MIN_PCT,
              senders: list[str] | None = None, receivers: list[str] | None = None,
              progress=None) -> tuple[pd.DataFrame, list[dict]]:
    universe = ctx.universe
    usable, skipped = [], []
    for p in pairs:
        miss = [g for g in p.genes if g not in universe]
        if miss:
            skipped.append({"item_id": p.item_id, "category": "lr", "n_genes": len(p.genes),
                            "n_present": len(p.genes) - len(miss),
                            "reason": "not all ligand/receptor genes are in the dataset: " + ", ".join(miss)})
        else:
            usable.append(p)
    if not usable:
        return pd.DataFrame(), skipped
    genes = list(dict.fromkeys(g for p in usable for g in p.genes))
    gpos = {g: i for i, g in enumerate(genes)}
    Xg = ctx.X[:, ctx.idx(genes)]
    Xd = np.asarray(Xg.todense())
    Bd = (Xd > 0).astype(np.float64)
    L = len(ctx.label_names)
    n = ctx.n_label.astype(float)

    def means(codes):
        ind = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(L, len(codes)))
        return np.asarray(ind @ Xd) / n[:, None]

    lc = [[gpos[g] for g in p.ligand_genes] for p in usable]
    rc = [[gpos[g] for g in p.receptor_genes] for p in usable]
    M = means(ctx.codes)
    lig, rec = _side(M, lc), _side(M, rc)                       # labels x pairs
    obs = lig[:, None, :] * rec[None, :, :]                     # sender x receiver x pairs
    ind = sp.csr_matrix((np.ones(len(ctx.codes)), (ctx.codes, np.arange(len(ctx.codes)))), shape=(L, len(ctx.codes)))
    P = np.asarray(ind @ Bd) / n[:, None]
    pl, pr = _side(P, lc), _side(P, rc)
    count = np.zeros_like(obs)
    rng = np.random.default_rng(item_seed(ctx.seed, "lr-permutations"))
    for k in range(n_perm):
        if progress and k % 100 == 0:
            progress(k, n_perm, f"label permutation {k}/{n_perm}")
        Mp = means(rng.permutation(ctx.codes))
        count += (_side(Mp, lc)[:, None, :] * _side(Mp, rc)[None, :, :]) >= obs - 1e-12
    pval = (1 + count) / (n_perm + 1)
    S = senders or ctx.label_names
    R = receivers or ctx.label_names
    rows = []
    for j, p in enumerate(usable):
        for s in S:
            si = ctx.label_names.index(s)
            for t in R:
                ti = ctx.label_names.index(t)
                rows.append({"item_id": p.item_id, "category": "lr", "ligand": p.ligand, "receptor": p.receptor,
                             "sources": "+".join(p.sources), "directed": p.directed, "sender": s, "receiver": t,
                             "pair": f"{s} → {t}", "ligand_mean": lig[si, j], "receptor_mean": rec[ti, j],
                             "score": obs[si, ti, j], "pct_ligand": pl[si, j], "pct_receptor": pr[ti, j],
                             "p_perm": pval[si, ti, j], "n_perm": n_perm})
    df = pd.DataFrame(rows)
    df["fdr"] = bh(df["p_perm"].to_numpy())
    df["expressed"] = (df["pct_ligand"] >= min_pct) & (df["pct_receptor"] >= min_pct)
    df["star"] = (df["fdr"] < 0.05) & df["expressed"]
    return df, skipped
