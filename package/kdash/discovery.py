"""Stage 6: "data suggests" — items the data points to, that nobody asked for.

1. Screen: every usable gene set and TF regulon of the chosen categories is scored in every label (fast AUROC, no
   null; ligand-receptor pairs are not screened).
2. Shortlist: for each label and category, the `shortlist` items with the highest AUROC (enrichment only), leaving
   out items that are already selected and near-duplicates (gene overlap, Jaccard >= `max_jaccard`, with an item
   already kept for that label).
3. Null: the shortlist gets the full competitive null (1,000 expression-matched random sets, same as a normal run).
4. Correction for the search: the shortlist was picked by looking at the same data, so its own p-values are too
   optimistic. Each shortlisted p-value (normal approximation of the null z) is corrected with BH as if *every*
   screened item of that category had been tested in that label (the unscreened ones count as p = 1). This is
   ``fdr_search``; a suggestion needs fdr_search < 0.05 and AUROC >= 0.6.
5. The suggestions go to a checkpoint: nothing is added to the selection until the user approves.

Uses only the expression matrix, the chosen label column and the knowledge files (never gt_* or .uns).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from .knowledge import CATEGORY_LABEL, MIN_PRESENT, Item, KnowledgeBase
from .scoring import ExpressionContext
from .stats import ALPHA, AUROC_HI, N_NULL, bh, score_items, screen_items

DISCOVERY_CATEGORIES = ("cell_marker", "pathway", "go", "disease", "drug_target", "tf", "other")


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def discover(ctx: ExpressionContext, kb: KnowledgeBase, categories=DISCOVERY_CATEGORIES, exclude=(),
             shortlist: int = 3, per_label: int = 1, n_null: int = N_NULL, min_present: int = MIN_PRESENT,
             max_jaccard: float = 0.5, progress=None) -> tuple[pd.DataFrame, dict]:
    """Returns (suggestions, info). One row per suggested item x label, best first within each label."""
    exclude = set(exclude)
    universe = ctx.universe
    items = [it for it in kb.items.values() if it.category in categories and it.category != "lr"
             and it.item_id not in exclude and len(it.present(universe)) >= min_present]
    n_screened = pd.Series([it.category for it in items]).value_counts().to_dict()
    if progress:
        progress(0, 3, f"screening {len(items)} items in {len(ctx.label_names)} labels")
    sc = screen_items(ctx, items, min_present=min_present)
    if sc.empty:
        return pd.DataFrame(), {"n_screened": n_screened, "n_shortlist": 0}
    present = {it.item_id: set(it.present(universe)) for it in items}

    # 2. shortlist per label x category, enrichment only, no near-duplicates
    short = []
    for (lab, cat), d in sc[sc["auroc"] >= AUROC_HI].groupby(["label", "category"], sort=False):
        kept: list[str] = []
        for r in d.sort_values(["auroc", "n_present"], ascending=[False, False]).itertuples():
            if any(_jaccard(present[r.item_id], present[k]) >= max_jaccard for k in kept):
                continue
            kept.append(r.item_id)
            if len(kept) == shortlist:
                break
        short += [(lab, cat, i) for i in kept]
    ids = sorted({i for _, _, i in short})
    if progress:
        progress(1, 3, f"random gene sets for {len(ids)} shortlisted items")
    full, _ = score_items(ctx, [kb.get(i) for i in ids], n_null=n_null, min_present=min_present)
    full = full.set_index(["item_id", "label"])

    # 3-4. null, then BH over the whole search (label x category)
    rows = []
    for lab, cat, iid in short:
        r = full.loc[(iid, lab)]
        z = r["z_null"]
        p = float(2 * norm.sf(abs(z))) if np.isfinite(z) else 1.0
        rows.append({"label": lab, "category": cat, "item_id": iid, "term": r["term"], "library": r["library"],
                     "n_genes": int(r["n_genes"]), "n_present": int(r["n_present"]), "auroc": r["auroc"],
                     "effect": r["effect"], "z_null": z, "p_null": r["p_null"], "p_z": p})
    out = pd.DataFrame(rows)
    out["fdr_search"] = np.nan
    for (lab, cat), d in out.groupby(["label", "category"]):
        m = int(n_screened.get(cat, len(d)))
        padded = np.concatenate([d["p_z"].to_numpy(), np.ones(max(0, m - len(d)))])
        out.loc[d.index, "fdr_search"] = bh(padded)[: len(d)]
    out["suggest"] = (out["fdr_search"] < ALPHA) & (out["auroc"] >= AUROC_HI)

    # keep the best `per_label` suggestions per label and category
    out = out[out["suggest"]].sort_values(["label", "category", "z_null"], ascending=[True, True, False])
    out = out.groupby(["label", "category"], sort=False).head(per_label)
    out["reason"] = [f"data suggests: AUROC {a:.2f} in {lab} (null z {z:.1f}, search-corrected FDR {f:.2g}); "
                     f"one of {n_screened.get(c, 0)} {CATEGORY_LABEL.get(c, c).lower()} screened"
                     for a, lab, z, f, c in zip(out["auroc"], out["label"], out["z_null"], out["fdr_search"],
                                                out["category"])]
    if progress:
        progress(3, 3, "done")
    info = {"n_screened": {k: int(v) for k, v in n_screened.items()}, "n_screened_total": len(items),
            "n_shortlist": len(ids), "n_suggested": int(out["item_id"].nunique()), "n_null": n_null,
            "shortlist": shortlist, "per_label": per_label, "max_jaccard": max_jaccard, "min_present": min_present}
    return out.reset_index(drop=True), info
