"""Consistency of findings across donors.

The main analysis treats the cell as the unit of observation, so a finding can be carried by the cells of a few
donors. For every finding, the AUROC of the population against the rest is computed again within each donor that
has at least ``min_cells`` cells in the population and in the rest. The table reports how many of these donors show
the difference in the same direction as the finding, their median AUROC, and a two-sided sign test of the
directions (binomial test against 1/2), which uses the donor, not the cell, as the unit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .scoring import ExpressionContext
from .shared import _signed
from .stats import auroc_wilcoxon

MIN_CELLS = 20


def per_donor(ctx: ExpressionContext, results: pd.DataFrame, donors, min_cells: int = MIN_CELLS) -> pd.DataFrame:
    res = results.copy()
    res["star"] = res["star"].astype(bool)
    fnd = res[res["star"]]
    donors = pd.Series(donors).astype(str).to_numpy()
    if len(donors) != ctx.n_cells:
        raise ValueError("one donor per cell is required")
    scores = {}
    rows = []
    for _, r in fnd.iterrows():
        i = r["item_id"]
        if i not in scores:
            g, sg = _signed(r["genes"], ctx.gene_pos)
            scores[i] = ctx.cell_scores(ctx.weights_for(i, g, sg))
        s = scores[i]
        in_lab = ctx.codes == ctx.label_names.index(r["label"])
        up = r["auroc"] >= 0.5
        aucs = []
        for d in np.unique(donors):
            m = donors == d
            if (m & in_lab).sum() >= min_cells and (m & ~in_lab).sum() >= min_cells:
                a, _ = auroc_wilcoxon(s, m & in_lab, m & ~in_lab)
                aucs.append(a)
        aucs = np.array(aucs)
        n = len(aucs)
        same = int(((aucs > 0.5) if up else (aucs < 0.5)).sum())
        rows.append({"item_id": i, "label": r["label"], "auroc": r["auroc"], "n_donors": n, "n_same_direction": same,
                     "median_auroc_donors": float(np.median(aucs)) if n else np.nan,
                     "min_auroc_donors": float(aucs.min()) if n else np.nan,
                     "max_auroc_donors": float(aucs.max()) if n else np.nan,
                     "p_sign": binomtest(same, n, 0.5).pvalue if n else np.nan})
    return pd.DataFrame(rows)
