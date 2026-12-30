"""Validation of the human review: what the AI proposed (before) against what the user kept and added (after).

Both sides are scored with the same statistics in the same run (`Session._a_run` also scores the proposed items the
user removed), so the two sides differ only by the human's choices. Nothing here is a new test: it counts what the
results table already says, side by side.
"""
from __future__ import annotations

import pandas as pd

from .knowledge import CATEGORY_LABEL


def best_cell(g: pd.DataFrame) -> dict:
    """The strongest result of one item: a starred row first, then the largest |AUROC - 0.5|."""
    g = g.assign(dev=(g["auroc"] - 0.5).abs()).sort_values(["star", "dev"], ascending=[False, False])
    r = g.iloc[0]
    return {"label": str(r["label"]), "auroc": round(float(r["auroc"]), 3), "star": bool(r["star"]),
            "n_star_labels": int(g["star"].sum())}


def side_stats(df: pd.DataFrame, ids: list[str], lr: pd.DataFrame | None = None) -> dict:
    d = df[df["item_id"].isin(ids)] if len(df) else df
    lr_d = lr[lr["item_id"].isin(ids)] if lr is not None and len(lr) else pd.DataFrame()
    scored = list(dict.fromkeys(d["item_id"])) if len(d) else []
    star_items = sorted(set(d.loc[d["star"], "item_id"])) if len(d) else []
    per_label = (d[d["star"]].groupby("label")["item_id"].nunique().to_dict() if len(d) else {})
    per_cat = []
    if len(d):
        for c, g in d.groupby("category", sort=False):
            per_cat.append({"category": CATEGORY_LABEL.get(c, c), "n_items": int(g["item_id"].nunique()),
                            "n_star_items": int(g.loc[g["star"], "item_id"].nunique())})
    best = d.groupby("item_id").apply(lambda g: (g["auroc"] - 0.5).abs().max()) if len(d) else pd.Series(dtype=float)
    return {"n_items": len(ids), "n_scored": len(scored),
            "n_star_items": len(star_items), "pct_star_items": round(100 * len(star_items) / len(scored), 1) if scored else 0.0,
            "n_star_rows": int(d["star"].sum()) if len(d) else 0,
            "mean_best_dev": round(float(best.mean()), 3) if len(best) else None,
            "per_label": {str(k): int(v) for k, v in per_label.items()}, "per_category": per_cat,
            "n_lr": int(lr_d["item_id"].nunique()) if len(lr_d) else 0,
            "n_lr_star": int(lr_d["star"].sum()) if len(lr_d) else 0}


def validation(review: dict, results: pd.DataFrame | None, extra: pd.DataFrame | None,
               lr: pd.DataFrame | None, lr_extra: pd.DataFrame | None, terms: dict) -> dict:
    before, after = list(review["before"]), list(review["after"])
    B, A = set(before), set(after)
    res = results if results is not None else pd.DataFrame()
    allr = pd.concat([x for x in (res, extra) if x is not None and len(x)], ignore_index=True) \
        if (len(res) or (extra is not None and len(extra))) else pd.DataFrame()
    all_lr = pd.concat([x for x in (lr, lr_extra) if x is not None and len(x)], ignore_index=True) \
        if ((lr is not None and len(lr)) or (lr_extra is not None and len(lr_extra))) else None
    bests = {iid: best_cell(g) for iid, g in allr.groupby("item_id")} if len(allr) else {}
    if all_lr is not None and len(all_lr):          # ligand-receptor pairs: the best sender -> receiver
        for iid, g in all_lr.groupby("item_id"):
            r = g.sort_values(["star", "score"], ascending=[False, False]).iloc[0]
            bests[iid] = {"label": f"{r['sender']} → {r['receiver']}", "auroc": None, "score": round(float(r["score"]), 3),
                          "star": bool(r["star"]), "n_star_labels": int(g["star"].sum())}

    def entry(iid, who):
        return {"item_id": iid, "term": terms.get(iid, iid), "who": who, "best": bests.get(iid)}

    plan = set(review.get("plan", []))
    src = lambda i: "assistant" if i in plan else "data"
    kept = [entry(i, src(i)) for i in before if i in A]
    removed = [entry(i, src(i)) for i in before if i not in A]
    added = [entry(i, "you") for i in after if i not in B]
    sb, sa = side_stats(allr, before, all_lr), side_stats(res, after, lr)
    lost = [e for e in removed if e["best"] and e["best"]["star"]]
    gained = [e for e in added if e["best"] and e["best"]["star"]]
    summary = (f"Pre-review: {sb['n_items']} items, {sb['n_star_items']} of {sb['n_scored']} scored with a star "
               f"({sb['pct_star_items']}%). Post-review: {sa['n_items']} items, {sa['n_star_items']} of {sa['n_scored']} "
               f"with a star ({sa['pct_star_items']}%). Kept {len(kept)}; removed {len(removed)} ({len(lost)} starred); "
               f"added {len(added)} ({len(gained)} starred).")
    return {"goal": review.get("goal", ""), "before": sb, "after": sa, "kept": kept, "removed": removed,
            "added": added, "summary": summary,
            "before_df": allr[allr["item_id"].isin(B)] if len(allr) else allr,
            "after_df": res[res["item_id"].isin(A)] if len(res) else res,
            "before_lr": all_lr[all_lr["item_id"].isin(B)] if all_lr is not None and len(all_lr) else pd.DataFrame(),
            "after_lr": lr[lr["item_id"].isin(A)] if lr is not None and len(lr) else pd.DataFrame()}


GENE_COLS = ["item_id", "term", "category", "library", "origin", "label", "auroc", "fdr_null", "star", "drivers",
             "n_present", "n_genes"]
LR_COLS = ["ligand", "receptor", "sender", "receiver", "score", "pct_ligand", "pct_receptor", "fdr", "star"]


def side_tables(df: pd.DataFrame, lr: pd.DataFrame) -> dict:
    """All result rows of one side, as in the Results tab: gene sets / TFs (genes behind) and ligand-receptor."""
    g = df[[c for c in GENE_COLS if c in df.columns]] if len(df) else pd.DataFrame(columns=GENE_COLS)
    if len(g):
        g = g.assign(_d=(g["auroc"] - 0.5).abs()).sort_values(["star", "_d"], ascending=[False, False]).drop(columns="_d")
    l = lr[LR_COLS].sort_values(["star", "score"], ascending=[False, False]).head(300) if len(lr) else pd.DataFrame(columns=LR_COLS)
    return {"rows": g, "lr_rows": l, "n_lr_rows": int(len(lr))}
