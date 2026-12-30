"""Shared definitions of the stage-2 checks (used by tests/ and benchmarks/; ground truth only here)."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .knowledge import Item, KnowledgeBase
from .scoring import ExpressionContext
from .stats import score_items, screen_items

# T5: keywords of the processes the spec names (microglial activation, phagocytosis, lysosome, lipid metabolism,
# DAP12/TYROBP) plus Alzheimer's disease for the disease libraries.
T5_KEYWORDS = (r"microgl|myeloid cell activation|macrophage activation|phagocyt|engulf|clearance|lysosom|lipid|"
               r"lipoprotein|cholesterol|DAP12|TYROBP|TREM2|alzheimer")


def random_go_items(kb: KnowledgeBase, universe: set[str], n: int = 50, seed: int = 0) -> list[Item]:
    go = sorted(i for i, it in kb.items.items()
                if it.library == "GO_Biological_Process_2026" and len(it.present(universe)) >= 5)
    rng = np.random.default_rng(seed)
    return [kb.get(i) for i in rng.choice(go, n, replace=False)]


def t4_random_go(ctx: ExpressionContext, kb: KnowledgeBase, n: int = 50, seed: int = 0, n_null: int = 1000):
    df, _ = score_items(ctx, random_go_items(kb, ctx.universe, n, seed), n_null=n_null)
    return df


def t5_subtype(ds, kb: KnowledgeBase, top: int = 20, n_null: int = 1000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Microglia only; label = gt_state (DAM vs homeostatic), built INSIDE the benchmark/test.
    Screens every GO / pathway / disease item (AUROC for DAM), then runs the null on the top items."""
    m = (ds.obs["cell_type"].astype(str) == "Microglia").to_numpy()
    lab = ds.obs.loc[m, "gt_state"].astype(str).to_numpy()
    sub = ExpressionContext(ds.X[m], ds.var_names, lab, seed=0)
    cand = [it for it in kb.items.values() if it.category in ("go", "pathway", "disease")]
    sc = screen_items(sub, cand)
    d = sc[sc["label"] == "DAM"].sort_values(["auroc", "item_id"], ascending=[False, True]).reset_index(drop=True)
    d["rank"] = np.arange(1, len(d) + 1)
    planted = set(ds.uns["planted_programs"]["DAM_up"])
    d["overlap_planted"] = d["item_id"].map(lambda i: len(set(kb.get(i).genes) & planted))
    d["keyword_match"] = d["term"].str.contains(T5_KEYWORDS, flags=re.I, regex=True)
    head = d.head(top).copy()
    full, _ = score_items(sub, [kb.get(i) for i in head["item_id"]], n_null=n_null)
    full = full[full["label"] == "DAM"].set_index("item_id")
    head["p_null"] = head["item_id"].map(full["p_null"])
    head["fdr_null"] = head["item_id"].map(full["fdr_null"])
    head["star"] = head["item_id"].map(full["star"])
    return head, d


# ---------------------------------------------------------------------------------------------- T7 (agent end to end)
T7_TEXT = "I study microglia and neurons in Alzheimer's disease: inflammation, synapse loss and drug targets"
T7_KEYWORDS = {"microglia / DAM": r"microgl|DAP12|TYROBP|TREM2|phagocyt|alzheimer",
               "synapse": r"synap"}


def t7_agent(session, text: str = T7_TEXT, planner: str = "auto", discover_categories=None, n_null: int = 1000):
    """Plan (agent) -> approve all -> run -> data suggests -> interpret. Reports where the T4/T5-type items came from:
    the agent's plan or 'data suggests'. The session must have a label column set."""
    import re
    plan = session.do("plan", actor="agent", goal=text, planner=planner)
    plan_df = pd.DataFrame([i.model_dump() for i in plan.items])
    session.do("approve_plan", item_ids=[i.item_id for i in plan.items])
    session.do("run", n_null=n_null)
    sugg = session.do("discover", actor="agent", categories=discover_categories, n_null=n_null)
    interp = session.do("interpret", actor="agent", interpreter=planner if planner != "heuristic" else "template")
    rows = []
    for theme, rx in T7_KEYWORDS.items():
        p = plan_df[plan_df["term"].str.contains(rx, case=False, regex=True)] if len(plan_df) else plan_df
        s = sugg[sugg["term"].str.contains(rx, case=False, regex=True)] if len(sugg) else sugg
        res = session.results
        hit = res[res["item_id"].isin(p["item_id"]) & res["star"]] if len(p) else res.iloc[:0]
        rows.append({"theme": theme, "n_in_plan": len(p), "plan_terms": "; ".join(p["term"].head(8)) if len(p) else "",
                     "n_plan_starred": int(hit["item_id"].nunique()),
                     "n_in_data_suggests": int(s["item_id"].nunique()) if len(s) else 0,
                     "data_suggests_terms": "; ".join(s["term"].drop_duplicates().head(8)) if len(s) else ""})
    return {"planner": plan.planner, "model": plan.model, "plan": plan_df, "themes": pd.DataFrame(rows),
            "interpretation": interp, "suggestions": sugg}
