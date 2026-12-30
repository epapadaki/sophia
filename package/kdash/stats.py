"""Label statistics for knowledge items: one-vs-rest (default) or label A vs label B.

The cell is the unit of observation. For every item and label:
  mean_score   mean item score of the label's cells
  effect       mean(label) - mean(rest)
  auroc        AUROC of the score, label vs rest (0.5 = no difference; 1 = every label cell scores higher)
  p_wilcoxon   Wilcoxon rank-sum p (normal approximation with tie correction). With hundreds of cells it is
               almost always tiny: it is reported, NEVER used to rank or colour.
  p_null       competitive gene-set null: empirical two-sided p of the effect against N random gene sets of the
               same size matched by mean-expression bins ("is this item more specific to the label than random
               genes?"); smallest possible value 1/(N+1)
  fdr_null     Benjamini-Hochberg of p_null within each category (over items x labels)
  star         fdr_null < 0.05 AND (auroc >= 0.6, enrichment, or auroc <= 0.4, depletion)
TF regulons (items with signs): the score is the signed activity = (activated targets' score_genes score) x share
of activated targets - (repressed targets' score) x share of repressed targets; their random sets keep the number of
activated and repressed targets. Everything else is identical.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from .knowledge import MIN_PRESENT, Item
from .scoring import ExpressionContext

N_NULL = 1000
ALPHA = 0.05
AUROC_HI, AUROC_LO = 0.6, 0.4


def bh(p) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    if len(q) == 0:
        return out
    order = np.argsort(q)
    adj = q[order] * len(q) / np.arange(1, len(q) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    res = np.empty(len(q))
    res[order] = np.minimum(adj, 1.0)
    out[ok] = res
    return out


def auroc_wilcoxon(score: np.ndarray, in_label: np.ndarray, rest: np.ndarray | None = None):
    """AUROC and two-sided Wilcoxon rank-sum p of `score` for in_label vs rest (default: all other cells)."""
    if rest is None:
        rest = ~in_label
    sel = in_label | rest
    s = score[sel]
    lab = in_label[sel]
    n1, n0 = int(lab.sum()), int((~lab).sum())
    if n1 == 0 or n0 == 0:
        return np.nan, np.nan
    r = rankdata(s)
    U = r[lab].sum() - n1 * (n1 + 1) / 2
    auc = U / (n1 * n0)
    _, cnt = np.unique(s, return_counts=True)
    n = n1 + n0
    tie = (cnt ** 3 - cnt).sum() / (n * (n - 1)) if n > 1 else 0.0
    sd = np.sqrt(n1 * n0 / 12 * ((n + 1) - tie))
    if sd == 0:
        return float(auc), 1.0
    z = (U - n1 * n0 / 2) / sd
    return float(auc), float(min(1.0, 2 * norm.sf(abs(z))))


def star(df: pd.DataFrame) -> pd.Series:
    s = (df["fdr_null"] < ALPHA) & ((df["auroc"] >= AUROC_HI) | (df["auroc"] <= AUROC_LO))
    return s.fillna(False).astype(bool)


N_DRIVERS = 5


def gene_shifts(ctx: ExpressionContext, pres: list[str], signs, li: int, ref: int | None = None) -> np.ndarray:
    """Per gene of an item: mean expression in label `li` minus the mean in the rest (or in label `ref`), times the
    gene's sign (repressed TF targets count down). The item's effect is the weighted sum of these shifts, so they say
    which genes drive the result."""
    idx = ctx.idx(pres)
    m_l = ctx.label_sum[li, idx] / ctx.n_label[li]
    if ref is None:
        n_rest = ctx.n_label.sum() - ctx.n_label[li]
        m_r = (ctx.total_sum[idx] - ctx.label_sum[li, idx]) / max(n_rest, 1)
    else:
        m_r = ctx.label_sum[ref, idx] / ctx.n_label[ref]
    d = np.asarray(m_l - m_r, dtype=float)
    if signs is not None:
        d = d * np.asarray(signs, dtype=float)
    return d


def drivers_text(pres: list[str], shifts: np.ndarray, auroc: float, signs=None, k: int = N_DRIVERS) -> str:
    """The k genes that push the score the way the AUROC goes (up if AUROC >= 0.5, else down), with their shift."""
    up = auroc >= 0.5
    order = np.argsort(-shifts if up else shifts)
    out = []
    for j in order[:k]:
        v = shifts[j]
        if (up and v < 0.005) or (not up and v > -0.005):
            break
        neg = signs is not None and signs[j] < 0
        out.append(f"{pres[j]}{'(−)' if neg else ''} {v:+.2f}")
    return " · ".join(out)


def score_items(ctx: ExpressionContext, items: list[Item], n_null: int = N_NULL,
                contrast: tuple[str, str] | None = None, progress=None,
                min_present: int = MIN_PRESENT) -> tuple[pd.DataFrame, list[dict]]:
    """Statistics for every item x label (one-vs-rest), or for label A vs label B if `contrast` is given.
    Returns (results table, skipped items with the reason)."""
    universe = ctx.universe
    usable, skipped = [], []
    for it in items:
        pres = it.present(universe)
        if len(pres) < min_present:
            skipped.append({"item_id": it.item_id, "category": it.category, "n_genes": len(it.genes),
                            "n_present": len(pres), "reason": f"fewer than {min_present} genes in the dataset"})
        else:
            usable.append((it, pres))
    if contrast is not None:
        a, b = contrast
        for x in (a, b):
            if x not in ctx.label_names:
                raise ValueError(f"unknown label {x!r}")
    rows = []
    codes = ctx.codes
    for i, (it, pres) in enumerate(usable):
        if progress:
            progress(i, len(usable), it.term)
        sg = it.present_signs(universe)
        w = ctx.weights_for(it.item_id, pres, sg)
        s = ctx.cell_scores(w)
        W0 = ctx.null_weights(it.item_id, pres, n_null, sg) if n_null else None
        base = {"item_id": it.item_id, "category": it.category, "library": it.library, "term": it.term,
                "n_genes": len(it.genes), "n_present": len(pres), "coverage": round(len(pres) / len(it.genes), 3),
                "genes": ", ".join(f"{g}(−)" if sg is not None and sg[j] < 0 else g for j, g in enumerate(pres))}
        if contrast is None:
            mean_l, eff = ctx.label_effects(np.column_stack([w, W0]) if W0 is not None else w[:, None])
            for li, lab in enumerate(ctx.label_names):
                auc, p = auroc_wilcoxon(s, codes == li)
                e = eff[li, 0]
                null = eff[li, 1:]
                rows.append({**base, "label": lab, "n_cells": int(ctx.n_label[li]), "mean_score": float(mean_l[li, 0]),
                             "effect": float(e), "auroc": auc, "p_wilcoxon": p, **_null(e, null),
                             "drivers": drivers_text(pres, gene_shifts(ctx, pres, sg, li), auc, sg)})
        else:
            a, b = contrast
            ia, ib = ctx.label_names.index(a), ctx.label_names.index(b)
            WW = np.column_stack([w, W0]) if W0 is not None else w[:, None]
            mean_l = (ctx.label_sum @ WW) / ctx.n_label[:, None]
            e_all = mean_l[ia] - mean_l[ib]
            auc, p = auroc_wilcoxon(s, codes == ia, codes == ib)
            rows.append({**base, "label": f"{a} vs {b}", "n_cells": int(ctx.n_label[ia]),
                         "mean_score": float(mean_l[ia, 0]), "effect": float(e_all[0]), "auroc": auc,
                         "p_wilcoxon": p, **_null(e_all[0], e_all[1:]),
                         "drivers": drivers_text(pres, gene_shifts(ctx, pres, sg, ia, ib), auc, sg)})
    df = pd.DataFrame(rows)
    if len(df):
        df["fdr_null"] = np.nan
        for cat, idx in df.groupby("category").groups.items():
            df.loc[idx, "fdr_null"] = bh(df.loc[idx, "p_null"].to_numpy())
        df["star"] = star(df)
    return df, skipped


def auroc_matrix(S: np.ndarray, codes: np.ndarray, n_labels: int) -> np.ndarray:
    """AUROC label-vs-rest for every column of S (cells x items): labels x items. Ties get average ranks."""
    R = rankdata(S, axis=0)
    N = S.shape[0]
    out = np.empty((n_labels, S.shape[1]))
    for li in range(n_labels):
        m = codes == li
        n1 = m.sum()
        U = R[m].sum(axis=0) - n1 * (n1 + 1) / 2
        out[li] = U / (n1 * (N - n1))
    return out


def screen_items(ctx: ExpressionContext, items: list[Item], batch: int = 500, progress=None,
                 min_present: int = MIN_PRESENT) -> pd.DataFrame:
    """Fast screen of many items (no null): AUROC, effect and mean score for every item x label.
    Used to rank whole libraries (tests T4/T5, "data suggests"); the null is then run on the candidates."""
    universe = ctx.universe
    usable = [(it, it.present(universe)) for it in items]
    usable = [(it, p) for it, p in usable if len(p) >= min_present]
    rows = []
    for b0 in range(0, len(usable), batch):
        chunk = usable[b0:b0 + batch]
        if progress:
            progress(b0, len(usable), f"items {b0 + 1}-{b0 + len(chunk)}")
        W = np.column_stack([ctx.weights_for(it.item_id, p, it.present_signs(universe)) for it, p in chunk])
        S = ctx.cell_scores(W)
        A = auroc_matrix(S, ctx.codes, len(ctx.label_names))
        mean_l, eff = ctx.label_effects(W)
        for j, (it, p) in enumerate(chunk):
            for li, lab in enumerate(ctx.label_names):
                rows.append({"item_id": it.item_id, "category": it.category, "library": it.library, "term": it.term,
                             "n_genes": len(it.genes), "n_present": len(p), "label": lab,
                             "mean_score": float(mean_l[li, j]), "effect": float(eff[li, j]), "auroc": float(A[li, j])})
    return pd.DataFrame(rows)


def _null(e: float, null: np.ndarray) -> dict:
    n = len(null)
    if n == 0:
        return {"p_null": np.nan, "z_null": np.nan, "n_null": 0}
    sd = null.std(ddof=1) if n > 1 else 0.0
    return {"p_null": float((1 + np.sum(np.abs(null) >= abs(e) - 1e-12)) / (n + 1)),
            "z_null": float((e - null.mean()) / sd) if sd > 0 else np.nan, "n_null": n}


# ---------------------------------------------------------------------- per-item detail
def dotplot_table(ctx: ExpressionContext, genes: list[str]) -> pd.DataFrame:
    """Per gene x label: mean expression, % expressing cells, scaled mean (0-1 across labels)."""
    idx = ctx.idx(genes)
    sub = ctx.X[:, idx]
    mean = ctx.label_sum[:, idx] / ctx.n_label[:, None]
    nz = sub.copy()
    nz.data = (nz.data > 0).astype(float)
    import scipy.sparse as sp
    ind = sp.csr_matrix((np.ones(len(ctx.codes)), (ctx.codes, np.arange(len(ctx.codes)))),
                        shape=(len(ctx.label_names), len(ctx.codes)))
    pct = np.asarray((ind @ nz).todense()) / ctx.n_label[:, None] * 100
    lo, hi = mean.min(axis=0), mean.max(axis=0)
    scaled = (mean - lo) / np.where(hi > lo, hi - lo, 1)
    rows = []
    for li, lab in enumerate(ctx.label_names):
        for gi, g in enumerate(genes):
            rows.append({"gene": g, "label": lab, "mean_expr": mean[li, gi], "pct_expressing": pct[li, gi],
                         "scaled_mean": scaled[li, gi]})
    return pd.DataFrame(rows)


def item_cell_scores(ctx: ExpressionContext, item: Item) -> pd.DataFrame:
    pres = item.present(ctx.universe)
    w = ctx.weights_for(item.item_id, pres, item.present_signs(ctx.universe))
    return pd.DataFrame({"label": ctx.labels.to_numpy(), "score": ctx.cell_scores(w)})
