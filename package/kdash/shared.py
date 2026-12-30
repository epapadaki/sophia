"""Shared signal among findings.

Several items can be marked as findings in the same populations because they reflect one underlying signal rather
than several independent ones. This module groups the findings that move together and checks how much of each
finding depends on genes it shares with the other items of its group.

Step 1, groups. For every item with at least one finding, the per-cell scores are computed. Two items are linked when
the Spearman correlation of their scores over all cells is at least ``rho_min``; a group is a connected set of linked
items. An item without links forms a group of its own.

Step 2, shared genes. For every finding of an item in a group of two or more items, the genes that the item shares
with the other items of its group are removed, and the remaining genes are scored again with the same statistics as
the main analysis (AUROC, competitive null of expression-matched random sets). The p values of these re-tests are
corrected by Benjamini-Hochberg over all re-tests. A finding "persists" when it still meets the criterion of a finding
(FDR < 0.05 and AUROC >= 0.6 or <= 0.4, on the same side as before).

Step 3, detected genes. For every item, the Spearman correlation of its score with the number of genes detected per
cell is reported, as a simple indicator of a cell-level property shared by many items.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .knowledge import MIN_PRESENT
from .scoring import ExpressionContext
from .stats import ALPHA, AUROC_HI, AUROC_LO, N_NULL, _null, auroc_wilcoxon, bh

RHO_MIN = 0.5


def _spearman_matrix(S: np.ndarray) -> np.ndarray:
    R = rankdata(S, axis=0)
    return np.corrcoef(R, rowvar=False) if S.shape[1] > 1 else np.ones((1, 1))


def _components(adj: np.ndarray) -> list[list[int]]:
    n = len(adj)
    seen, groups = set(), []
    for i in range(n):
        if i in seen:
            continue
        stack, comp = [i], []
        seen.add(i)
        while stack:
            k = stack.pop()
            comp.append(k)
            for j in np.flatnonzero(adj[k]):
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
        groups.append(sorted(comp))
    return groups


def _genes(s: str) -> list[str]:
    return [g.strip().replace("(−)", "") for g in str(s).split(",") if g.strip()]


def _signed(s: str, gene_pos) -> tuple[list[str], list[float] | None]:
    """Genes of a results row that are in the dataset, with their signs if the item is a signed regulon
    (repressed targets are written with "(−)" in the results table)."""
    raw = [g.strip() for g in str(s).split(",") if g.strip()]
    pairs = [(g.replace("(−)", ""), -1.0 if g.endswith("(−)") else 1.0) for g in raw]
    pairs = [(g, v) for g, v in pairs if g in gene_pos]
    genes = [g for g, _ in pairs]
    signs = [v for _, v in pairs]
    return genes, (signs if any(v < 0 for v in signs) else None)


def shared_signal(ctx: ExpressionContext, results: pd.DataFrame, rho_min: float = RHO_MIN,
                  n_null: int = N_NULL, min_present: int = MIN_PRESENT) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (items, retests).

    items:   one row per item with a finding: group number, group size, the other items of the group with their
             correlation, and the correlation of the score with the number of detected genes per cell.
    retests: one row per finding of an item in a group of two or more: genes removed, AUROC and FDR before and
             after their removal, and whether the finding persists.
    Signed regulons keep their signs; ligand-receptor pairs are not included.
    """
    res = results.copy()
    res["star"] = res["star"].astype(bool)
    fnd = res[res["star"]]
    item_ids = list(dict.fromkeys(fnd["item_id"]))
    if not item_ids:
        return pd.DataFrame(), pd.DataFrame()
    first = res.drop_duplicates("item_id").set_index("item_id")
    gs = {i: _signed(first.loc[i, "genes"], ctx.gene_pos) for i in item_ids}
    genes = {i: gs[i][0] for i in item_ids}
    signs = {i: gs[i][1] for i in item_ids}

    W = np.column_stack([ctx.weights_for(i, genes[i], signs[i]) for i in item_ids])
    S = ctx.cell_scores(W)
    rho = _spearman_matrix(S)
    adj = (rho >= rho_min) & ~np.eye(len(item_ids), dtype=bool)
    groups = _components(adj)
    gid = {}
    for g, comp in enumerate(sorted(groups, key=lambda c: (-len(c), c)), start=1):
        for k in comp:
            gid[k] = g

    detected = np.asarray((ctx.X > 0).sum(axis=1)).ravel()
    rd = rankdata(detected)
    rows = []
    for k, i in enumerate(item_ids):
        mates = [j for j in range(len(item_ids)) if gid[j] == gid[k] and j != k]
        rows.append({"item_id": i, "group": gid[k], "group_size": len(mates) + 1,
                     "linked_items": "; ".join(f"{item_ids[j]} ({rho[k, j]:.2f})"
                                               for j in sorted(mates, key=lambda j: -rho[k, j])),
                     "rho_detected_genes": float(np.corrcoef(rankdata(S[:, k]), rd)[0, 1]) if np.ptp(rd) > 0 else np.nan,
                     "n_findings": int((fnd["item_id"] == i).sum())})
    items = pd.DataFrame(rows).sort_values(["group", "item_id"]).reset_index(drop=True)

    ret = []
    for k, i in enumerate(item_ids):
        mates = [j for j in range(len(item_ids)) if gid[j] == gid[k] and j != k]
        if not mates:
            continue
        other = set().union(*(genes[item_ids[j]] for j in mates))
        shared = [g for g in genes[i] if g in other]
        keep = [g for g in genes[i] if g not in other]
        sg = None if signs[i] is None else [v for g, v in zip(genes[i], signs[i]) if g not in other]
        if sg is not None and not any(v < 0 for v in sg):
            sg = None
        for _, r in fnd[fnd["item_id"] == i].iterrows():
            base = {"item_id": i, "group": gid[k], "label": r["label"], "auroc": r["auroc"],
                    "fdr_null": r["fdr_null"], "n_genes": len(genes[i]), "n_shared": len(shared),
                    "shared_genes": ", ".join(shared)}
            if len(keep) < min_present:
                ret.append({**base, "n_kept": len(keep), "auroc_wo_shared": np.nan, "p_null_wo_shared": np.nan,
                            "note": f"fewer than {min_present} genes left"})
                continue
            key = i + "|without shared"
            w = ctx.weights_for(key, keep, sg)
            li = ctx.label_names.index(r["label"])
            auc, _ = auroc_wilcoxon(ctx.cell_scores(w), ctx.codes == li)
            W0 = ctx.null_weights(key, keep, n_null, sg)
            _, eff = ctx.label_effects(np.column_stack([w, W0]))
            nul = _null(eff[li, 0], eff[li, 1:])
            ret.append({**base, "n_kept": len(keep), "auroc_wo_shared": auc,
                        "p_null_wo_shared": nul["p_null"], "note": ""})
    retests = pd.DataFrame(ret)
    if len(retests):
        retests["fdr_wo_shared"] = bh(retests["p_null_wo_shared"].to_numpy())
        hi = retests["auroc"] >= 0.5
        same = np.where(hi, retests["auroc_wo_shared"] >= AUROC_HI, retests["auroc_wo_shared"] <= AUROC_LO)
        persists = ((retests["fdr_wo_shared"] < ALPHA) & same).astype(object)
        persists[retests["auroc_wo_shared"].isna()] = None
        retests["persists"] = persists
    return items, retests
