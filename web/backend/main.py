"""kdash web application (Starlette + Jinja2 templates + Alpine.js + Plotly.js).

Stages 1-2: load a dataset, choose the label column, select items from every gene-set library (or a custom gene
list), run the one-vs-rest (or label A vs B) statistics, summary matrix, per-item dot plot + score violin.

API (JSON)
  GET  /api/state                         session summary
  GET  /api/jobs/{id}                     background job status
  POST /api/upload                        multipart .h5ad / .npz upload -> server path
  POST /api/load                          {data_path, kb_path, libraries}                    (job)
  POST /api/label                         {column}
  GET  /api/items/search?q=&category=     search local knowledge items
  POST /api/selection                     {add: [...]} | {remove: [...]}
  POST /api/custom                        {name, genes}
  POST /api/run                           {n_null, contrast}                                 (job)
  GET  /api/results                       summary matrix + table + skipped items + CSV
  GET  /api/item?item_id=                 dot plot + score violin + per-label table
  GET  /api/lr?senders=a|b&receivers=c    ligand-receptor dot plot + table (filters by sender / receiver)
  GET  /api/knowledge/coverage           items and genes per library, coverage of the dataset genes
  GET  /api/log
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "package") not in sys.path:
    sys.path.insert(0, str(ROOT / "package"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from starlette.applications import Starlette  # noqa: E402
from starlette.requests import Request  # noqa: E402
from starlette.responses import JSONResponse  # noqa: E402
from starlette.routing import Mount, Route  # noqa: E402
from starlette.staticfiles import StaticFiles  # noqa: E402
from starlette.templating import Jinja2Templates  # noqa: E402

from kdash.agent import llm_available  # noqa: E402
from kdash.knowledge import CATEGORIES, CATEGORY_LABEL  # noqa: E402
from kdash.stats import dotplot_table, item_cell_scores  # noqa: E402

from . import figures as F  # noqa: E402
from .state import STATE, clean  # noqa: E402

FRONT = Path(__file__).resolve().parents[1] / "frontend"
templates = Jinja2Templates(directory=str(FRONT / "templates"))
DATA_DIR = ROOT / "data"
DEFAULT_KB = DATA_DIR / "prior_knowledge"
def _h5py_ok() -> bool:
    try:
        import h5py  # noqa: F401
        return True
    except ImportError:
        return False


DEFAULT_DATA = next((p for p in ((DATA_DIR / "toy_AD_brain.h5ad") if _h5py_ok() else None, DATA_DIR / "toy_AD_brain.npz")
                     if p is not None and p.exists()), DATA_DIR / "toy_AD_brain.h5ad")
UPLOADS = DATA_DIR / "uploads"
ALL_LIBRARIES = None                         # stage 2: every gene-set library of the bundle
ASSET_V = "38"


class ApiError(Exception):
    def __init__(self, msg: str, status: int = 400):
        super().__init__(msg)
        self.status = status


def ok(payload: Any = None) -> JSONResponse:
    return JSONResponse(clean(payload if payload is not None else {}))


def S():
    return STATE.session


def need(what: str = "loaded"):
    if not S().loaded:
        raise ApiError("Load a dataset first.", 409)
    if what == "label" and S().ctx is None:
        raise ApiError("Choose the label column first.", 409)


async def body(request: Request) -> dict:
    try:
        return await request.json()
    except Exception:
        return {}


def do(action: str, **params):
    try:
        return S().do(action, actor="user", **params)
    except Exception as e:
        raise ApiError(f"{type(e).__name__}: {e}") from e


def start_job(kind: str, fn) -> JSONResponse:
    try:
        job = STATE.start(kind, fn)
    except RuntimeError as e:
        raise ApiError(str(e), 409) from e
    return ok({"job": job.id})


# ====================================================================== pages
async def page_welcome(request: Request):
    return templates.TemplateResponse(request, "welcome.html", {"active": "", "page": "welcome", "v": ASSET_V})


async def page_dashboard(request: Request):
    return templates.TemplateResponse(request, "dashboard.html", {"active": "chat", "page": "chat", "v": ASSET_V})


async def page_browse(request: Request):
    return templates.TemplateResponse(request, "browse.html", {"active": "browse", "page": "browse", "v": ASSET_V})


async def page_results(request: Request):
    return templates.TemplateResponse(request, "dashboard.html", {"active": "results", "page": "results", "v": ASSET_V})


async def page_classic(request: Request):
    return templates.TemplateResponse(request, "dashboard.html", {"active": "classic", "page": "classic", "v": ASSET_V})


_TREE: dict = {}


async def api_knowledge_tree(request: Request):
    """The Browse tab's tree (cached per dataset) plus what the assistant and the data proposed."""
    from kdash.browse import build_tree
    need("label")
    s = S()
    key = (s.content_sha, id(s.kb))
    if key not in _TREE:
        _TREE.clear()
        _TREE[key] = build_tree(s.kb, s.ctx.universe)
    sugg = sorted(set(s.suggestions["item_id"])) if s.suggestions is not None and len(s.suggestions) else []
    return ok({"tree": _TREE[key], "plan": [i.item_id for i in s.plan.items] if s.plan is not None else [],
               "plan_reasons": {i.item_id: i.reason for i in s.plan.items} if s.plan is not None else {},
               "plan_planner": s.plan.planner if s.plan is not None else None,
               "suggestions": sugg, "selection": list(s.selection),
               "suggestion_reasons": ({iid: "data: " + "; ".join(f"{r.label} AUROC {r.auroc:.2f}" + (f" (genes: {', '.join(x.split(' ')[0] for x in str(getattr(r, 'drivers', '') or '').split(' · ')[:3] if x)})" if getattr(r, 'drivers', '') else "") for r in g.itertuples())
                                       for iid, g in s.suggestions.groupby("item_id")} if sugg else {}), "origin": s.origin, "goal": s.goal})


async def api_browse_review(request: Request):
    need("label")
    b = await body(request)
    ids = [str(x) for x in b.get("item_ids", [])]
    if not ids:
        raise ApiError("Tick at least one item.")
    do("review_selection", item_ids=ids)
    return ok({"n": len(S().selection)})


# ====================================================================== state
async def api_state(request: Request):
    s = S()
    ctx = s.ctx
    return ok({"loaded": s.loaded, "data_path": s.data_path, "kb_path": s.kb_path,
               "defaults": {"data_path": str(DEFAULT_DATA), "kb_path": str(DEFAULT_KB), "libraries": "all"},
               "n_cells": s.ds.n_obs if s.ds is not None else None, "n_genes": s.ds.n_vars if s.ds is not None else None,
               "libraries": s.kb.versions if s.kb is not None else {},
               "label_columns": s.label_columns(), "label_col": s.label_col,
               "labels": [{"label": l, "n_cells": int(n)} for l, n in zip(ctx.label_names, ctx.n_label)] if ctx else [],
               "selection": [_item_view(i) for i in s.selection] if s.loaded else [],
               "categories": [{"key": c, "label": CATEGORY_LABEL[c]} for c in list(CATEGORIES) + ["tf", "lr"]
                              if (c != "lr" or (s.kb is not None and s.kb.lr))],
               "label_names": ctx.label_names if ctx else [],
               "has_results": s.results is not None, "has_review": s.review is not None, "busy": bool(STATE.busy()), "llm": llm_available(),
               "plan": s.plan.model_dump() if s.plan is not None else None,
               "suggestions": _suggestions_view(),
               "interpretation": s.interpretation.model_dump() if s.interpretation is not None else None,
               "discussion": s.discussion.model_dump() if s.discussion is not None else None,
               "feedback": s.feedback, "goal": s.goal,
               "replay_report": getattr(STATE, "replay_report", None),
               "n_log": len(s.log), "embeddings": s.embeddings(),
               "chat": s.chat, "chat_results_due": s.chat_results_due,
               "n_selection": len(s.selection),
               "workflow": {"data": s.loaded, "label": ctx is not None, "items": bool(s.selection),
                            "results": s.results is not None}})


def _suggestions_view():
    s = S()
    if s.suggestions is None:
        return None
    d = s.suggestions
    groups = []
    for lab in (s.ctx.label_names if s.ctx else []):
        g = d[d["label"] == lab]
        groups.append({"label": lab, "items": [{**r, "category_label": CATEGORY_LABEL.get(r["category"], r["category"])}
                                               for r in g.to_dict("records")]})
    return {"info": s.suggestions_info, "groups": groups, "n_items": int(d["item_id"].nunique()) if len(d) else 0}


def _item_view(iid: str) -> dict:
    it = S().kb.get(iid)
    return {"item_id": iid, "category": it.category, "category_label": CATEGORY_LABEL.get(it.category, it.category),
            "library": it.library, "term": it.term, "n_genes": len(it.genes),
            "n_present": len(it.present(set(S().ds.var_names))), "origin": S().origin.get(iid, "user")}


async def api_job(request: Request):
    job = STATE.jobs.get(request.path_params["jid"])
    if job is None:
        raise ApiError("unknown job", 404)
    return ok(job.view())


async def api_upload(request: Request):
    form = await request.form()
    f = form.get("file")
    if f is None or not getattr(f, "filename", ""):
        raise ApiError("no file")
    name = re.sub(r"[^\w.-]+", "_", Path(f.filename).name)
    if not name.endswith((".h5ad", ".npz")):
        raise ApiError("upload an .h5ad (or a kdash .npz cache)")
    UPLOADS.mkdir(parents=True, exist_ok=True)
    dest = UPLOADS / name
    with open(dest, "wb") as out:
        while chunk := await f.read(1 << 20):
            out.write(chunk)
    return ok({"path": str(dest)})


async def api_load(request: Request):
    b = await body(request)
    STATE.replay_report = None
    data_path = b.get("data_path") or str(DEFAULT_DATA)
    kb_path = b.get("kb_path") or str(DEFAULT_KB)
    libs = b.get("libraries") or ALL_LIBRARIES

    def run(job):
        job.message = "reading the dataset and the knowledge libraries"
        S().do("load", actor="user", data_path=data_path, kb_path=kb_path, libraries=libs)
        cols = S().label_columns()
        pref = next((c["column"] for c in cols if c["column"] in ("cell_type", "celltype", "cell_types", "leiden",
                                                                   "louvain", "cluster", "clusters")), None)
        if pref:
            S().do("set_label", actor="user", column=pref)
        return {"n_cells": S().ds.n_obs, "label_col": S().label_col}
    return start_job("load", run)


async def api_label(request: Request):
    need()
    do("set_label", column=(await body(request)).get("column", ""))
    return await api_state(request)


async def api_search(request: Request):
    need()
    q = request.query_params.get("q", "")
    cat = request.query_params.get("category") or None
    res = S().kb.search(q, category=cat, universe=set(S().ds.var_names), top=int(request.query_params.get("top", 40)))
    sel = set(S().selection)
    for r in res:
        r["selected"] = r["item_id"] in sel
    return ok({"results": res})


async def api_selection(request: Request):
    need()
    b = await body(request)
    if b.get("add"):
        do("select", item_ids=list(b["add"]))
    if b.get("remove"):
        do("deselect", item_ids=list(b["remove"]))
    return ok({"selection": [_item_view(i) for i in S().selection]})


async def api_custom(request: Request):
    need()
    b = await body(request)
    name = (b.get("name") or "").strip() or "custom gene set"
    genes = [g for g in re.split(r"[\s,;]+", b.get("genes") or "") if g]
    if not genes:
        raise ApiError("paste at least one gene symbol")
    it = do("custom_item", name=name, genes=genes)
    return ok({"item": _item_view(it.item_id), "selection": [_item_view(i) for i in S().selection]})


async def api_run(request: Request):
    need("label")
    b = await body(request)
    n_null = int(b.get("n_null", 1000))
    n_perm = int(b.get("n_perm", 1000))
    min_pct = float(b.get("min_pct", 0.10))
    min_present = int(b.get("min_present", 5))
    if not (0 <= min_pct <= 1):
        raise ApiError("the expression threshold must be between 0 and 100 %")
    if min_present < 1:
        raise ApiError("the minimum number of genes must be at least 1")
    contrast = b.get("contrast") or None

    def run(job):
        def prog(i, n, term):
            job.progress, job.message = i / max(n, 1), f"item {i + 1}/{n}: {term[:60]}"
        S().do("run", actor="user", n_null=n_null, contrast=contrast, n_perm=n_perm, min_pct=min_pct,
               min_present=min_present, progress=prog)
        return {"n_rows": len(S().results), "n_lr_rows": len(S().lr_results)}
    return start_job("run", run)


async def api_results(request: Request):
    need("label")
    s = S()
    if s.results is None:
        return ok({"results": None})
    df = s.results
    lr = s.lr_results if s.lr_results is not None else pd.DataFrame()
    if not len(df):
        return ok({"results": True, "labels": s.ctx.label_names, "figure": None, "table": [], "best_label": [],
                   "skipped": s.skipped, "params": s.run_params, "csv": "", "has_lr": bool(len(lr))})
    labels = sorted(df["label"].unique().tolist(), key=lambda x: s.ctx.label_names.index(x) if x in s.ctx.label_names else 0)
    fig = F.summary_matrix(df, labels) if len(df) else None
    cols = ["item_id", "category", "library", "term", "origin", "label", "n_cells", "n_present", "n_genes", "coverage", "mean_score", "effect",
            "auroc", "p_wilcoxon", "p_null", "z_null", "fdr_null", "star", "drivers", "genes"]
    cols = [c for c in cols if c in df.columns]
    top = (df.sort_values("auroc", ascending=False).groupby("item_id").head(1)
           .sort_values("auroc", ascending=False)[["item_id", "term", "label", "auroc", "fdr_null", "star"]]) if len(df) else []
    tf = F.tf_heatmap(df, labels) if (df["category"] == "tf").any() and not s.run_params.get("contrast") else None
    return ok({"results": True, "labels": labels, "figure": fig, "tf_figure": tf, "table": df[cols] if len(df) else [],
               "best_label": top, "skipped": s.skipped, "params": s.run_params,
               "csv": df.to_csv(index=False) if len(df) else "", "has_lr": bool(len(lr))})


async def api_validation(request: Request):
    """Before vs after the human review (Results > Validation)."""
    need("label")
    s = S()
    if s.review is None:
        return ok({"available": False, "reason": "The assistant did not propose anything that you then reviewed, "
                   "so there is no 'before'. Ask the assistant for a plan (tab 1) or use ◆ Look at the data (tab 2), "
                   "review it in Prior knowledge and run the analysis again."})
    if s.results is None:
        return ok({"available": False, "reason": "Score the selection first."})
    from kdash.validation import validation
    terms = {i: s.kb.get(i).term for i in set(s.review["before"]) | set(s.review["after"]) if i in s.kb.items}
    v = validation(s.review, s.results, s.review_extra, s.lr_results, s.review_lr_extra, terms)
    labels = s.ctx.label_names
    if s.run_params.get("contrast"):
        labels = sorted(set(v["after_df"]["label"]) | set(v["before_df"]["label"])) if len(v["after_df"]) or len(v["before_df"]) else []
    A, B = set(s.review["after"]), set(s.review["before"])
    # both matrices have the same rows in the same order (all items of both sides), so they line up;
    # an item that is not on a side keeps its row there, empty
    union = pd.concat([x for x in (v["before_df"], v["after_df"]) if len(x)]).drop_duplicates(["item_id", "label"]) \
        if (len(v["before_df"]) or len(v["after_df"])) else pd.DataFrame()
    pre = {**{i: "✕ " for i in B - A}, **{i: "+ " for i in A - B}}
    fb = fa = None
    if len(union):
        fb = F.summary_matrix(union, labels, prefix=pre, compact=True, blank=set(union["item_id"]) - B,
                              title="Pre-review (✕ removed)")
        fa = F.summary_matrix(union, labels, prefix=pre, compact=True, blank=set(union["item_id"]) - A,
                              title="Post-review (+ added)")
    from kdash.validation import side_tables
    tables = {}
    tf_u = union[union["category"] == "tf"] if len(union) else union
    tf_rows = list(dict.fromkeys(tf_u.sort_values("term")["term"])) if len(tf_u) else []
    for side, keep in (("before", B), ("after", A)):
        d, l = v.pop(f"{side}_df"), v.pop(f"{side}_lr")
        t = side_tables(d, l)
        t["tf_figure"] = (F.tf_heatmap(tf_u, labels, rows=tf_rows,
                                       blank=set(tf_u.loc[~tf_u["item_id"].isin(keep), "term"]))
                          if len(tf_u) and not s.run_params.get("contrast") else None)
        t["lr_figure"] = F.lr_dotplot(l, s.ctx.label_names, s.ctx.label_names, max_pairs=30) if len(l) else None
        tables[side] = t
    return ok({"available": True, **v, "before_figure": fb, "after_figure": fa, "tables": tables})


async def api_robustness_run(request: Request):
    """Robustness checks of the findings (Results > Robustness): shared signal and, optionally, donors."""
    need("label")
    b = await body(request)
    donor = b.get("donor_col") or None

    def run(job):
        def prog(i, n, term):
            job.progress, job.message = i / max(n, 1), term
        S().do("robustness", actor="user", donor_col=donor, progress=prog)
        return {"ok": True}
    return start_job("robustness", run)


def _records(df):
    if df is None or not len(df):
        return []
    return json.loads(df.to_json(orient="records"))


async def api_robustness(request: Request):
    need("label")
    s = S()
    base = {"donor_columns": s.donor_columns() if s.ds is not None else [],
            "has_results": s.results is not None and len(s.results) > 0,
            "contrast": bool(s.run_params.get("contrast"))}
    r = s.robust
    if r is None:
        return ok({"available": False, **base})
    terms = {i: s.kb.get(i).term for i in s.results["item_id"].unique() if i in s.kb.items}
    def t(df):
        return df.assign(term=df["item_id"].map(lambda i: terms.get(i, i))) if df is not None and len(df) else df
    groups, retests, donors = t(r["groups"]), t(r["retests"]), t(r["donors"])
    fnd = s.results[s.results["star"].astype(bool)][["item_id", "label", "auroc"]].copy()
    fnd["dir"] = np.where(fnd["auroc"] >= 0.5, "higher", "lower")
    keys = set(zip(retests["item_id"], retests["label"])) if len(retests) else set()
    ok_keys = set(zip(retests.loc[retests["persists"] == True, "item_id"],  # noqa: E712
                      retests.loc[retests["persists"] == True, "label"])) if len(retests) else set()  # noqa: E712
    pair = list(zip(fnd["item_id"], fnd["label"]))
    fnd["shared_ok"] = [p not in keys or p in ok_keys for p in pair]
    if donors is not None and len(donors):
        fnd = fnd.merge(donors[["item_id", "label", "p_sign"]], on=["item_id", "label"], how="left")
        fnd["donor_ok"] = fnd["p_sign"] < 0.05
    summary = {"n_findings": len(fnd), "n_higher": int((fnd["dir"] == "higher").sum()),
               "n_groups": int(groups["group"].nunique()) if len(groups) else 0,
               "n_in_groups": len(retests),
               "n_persist": int((retests["persists"] == True).sum()) if len(retests) else 0,  # noqa: E712
               "n_shared_ok": int(fnd["shared_ok"].sum()),
               "n_donor_ok": int(fnd["donor_ok"].sum()) if "donor_ok" in fnd else None,
               "n_both": int((fnd["shared_ok"] & fnd["donor_ok"]).sum()) if "donor_ok" in fnd else None}
    return ok({"available": True, **base, "params": r["params"], "summary": summary,
               "groups": _records(groups), "retests": _records(retests), "donors": _records(donors)})


async def api_lr(request: Request):
    need("label")
    s = S()
    lr = s.lr_results
    if lr is None or not len(lr):
        return ok({"lr": None})
    names = s.ctx.label_names
    snd = [x for x in request.query_params.get("senders", "").split("|") if x in names] or names
    rcv = [x for x in request.query_params.get("receivers", "").split("|") if x in names] or names
    sub = lr[lr["sender"].isin(snd) & lr["receiver"].isin(rcv)]
    cols = ["ligand", "receptor", "sources", "sender", "receiver", "score", "ligand_mean", "receptor_mean",
            "pct_ligand", "pct_receptor", "p_perm", "fdr", "star"]
    top = sub.sort_values(["star", "score"], ascending=[False, False])[cols].head(300)
    return ok({"lr": True, "labels": names, "senders": snd, "receivers": rcv,
               "figure": F.lr_dotplot(lr, snd, rcv, per_pair=request.query_params.get("scale") == "pair"), "table": top, "n_rows": len(sub),
               "n_star": int(sub["star"].sum()), "csv": sub[cols].to_csv(index=False)})


async def api_item(request: Request):
    need("label")
    s = S()
    iid = request.query_params.get("item_id", "")
    try:
        it = s.kb.get(iid)
    except KeyError as e:
        raise ApiError(str(e), 404) from e
    pres = it.present(s.ctx.universe)
    if it.category == "lr":
        raise ApiError("ligand-receptor pairs are shown in the ligand-receptor panel")
    if len(pres) < 1:
        raise ApiError("none of the genes of this item are in the dataset")
    labels = s.ctx.label_names
    tab = dotplot_table(s.ctx, pres)
    sc = item_cell_scores(s.ctx, it)
    rows = s.results[s.results["item_id"] == iid] if s.results is not None else pd.DataFrame()
    if not len(rows) and s.review_extra is not None and len(s.review_extra):      # removed in the review
        rows = s.review_extra[s.review_extra["item_id"] == iid]
    signs = dict(zip(it.genes, it.signs)) if it.signs else None
    what = "targets" if signs else "genes"
    return ok({"item": _item_view(iid), "missing": [g for g in it.genes if g not in s.ctx.universe],
               "dotplot": F.dotplot(tab, labels, f"{it.term}: {what}", signs=signs),
               "violin": F.score_violin(sc, labels, f"{it.term}: score"),
               "stats": rows, "csv": tab.to_csv(index=False),
               "umap": _item_umap(sc, it.term, request.query_params.get("emb"))})


def _item_umap(sc: pd.DataFrame, term: str, key: str | None):
    s = S()
    if not s.embeddings():
        return None
    key, xy = s.embedding(key)
    return F.embedding_score(xy, sc["score"].to_numpy(), sc["label"].to_numpy(), key, str(term))


async def api_embedding(request: Request):
    need("label")
    s = S()
    key, xy = s.embedding(request.query_params.get("key") or None)
    return ok({"key": key, "figure": F.embedding_labels(xy, s.ctx.labels.to_numpy(), s.ctx.label_names, key,
                                                            label_col=s.label_col or "")})


# ====================================================================== agent: plan + checkpoint
async def api_agent_plan(request: Request):
    need("label")
    b = await body(request)
    goal = str(b.get("goal", "")).strip()
    if not goal:
        raise ApiError("Write what you want to look at first.")
    cats = b.get("categories") or None
    per = int(b.get("per_category", 3))
    min_present = int(b.get("min_present", 5))

    def run(job):
        job.message = "the assistant is choosing knowledge items"
        p = S().do("plan", actor="agent", goal=goal, categories=cats, per_category=per, min_present=min_present)
        return {"n_items": len(p.items), "planner": p.planner}
    return start_job("plan", run)


async def api_agent_approve(request: Request):
    need("label")
    b = await body(request)
    ids = [str(x) for x in b.get("item_ids", [])]
    if not ids:
        raise ApiError("Tick at least one item to approve, or discard the plan.")
    sel = do("approve_plan", item_ids=ids, replace=bool(b.get("replace", True)))
    return ok({"selection": [_item_view(i) for i in sel]})


async def api_agent_discard(request: Request):
    do("discard_plan")
    return ok({})


async def api_agent_discover(request: Request):
    need("label")
    b = await body(request)
    cats = b.get("categories") or None
    per = int(b.get("per_label", 1))
    min_present = int(b.get("min_present", 5))
    n_null = int(b.get("n_null", 1000))

    def run(job):
        def prog(i, n, msg):
            job.progress, job.message = (i / max(n, 1)), msg
        S().do("discover", actor="agent", categories=cats, per_label=per, min_present=min_present, n_null=n_null,
               progress=prog)
        return {"n_items": int(S().suggestions["item_id"].nunique()) if len(S().suggestions) else 0}
    return start_job("discover", run)


async def api_agent_approve_suggestions(request: Request):
    need("label")
    b = await body(request)
    ids = [str(x) for x in b.get("item_ids", [])]
    if not ids:
        raise ApiError("Tick at least one suggestion, or discard them.")
    sel = do("approve_suggestions", item_ids=ids)
    return ok({"selection": [_item_view(i) for i in sel]})


async def api_agent_discard_suggestions(request: Request):
    do("discard_suggestions")
    return ok({})


async def api_agent_interpret(request: Request):
    need("label")
    b = await body(request)
    kind = b.get("interpreter", "auto")
    if S().results is None or not len(S().results):
        raise ApiError("Run the analysis on some gene sets first.")

    def run(job):
        job.message = "the assistant is reading the results table"
        i = S().do("interpret", actor="agent", interpreter=kind)
        return {"n_claims": i.n_claims, "n_issues": len(i.issues)}
    return start_job("interpret", run)


async def api_agent_discussion(request: Request):
    """Paper-style discussion with PubMed references (job)."""
    need("label")
    b = await body(request)
    kind = b.get("writer", "auto")
    if S().results is None or not len(S().results):
        raise ApiError("Run the analysis on some gene sets first.")

    def run(job):
        job.message = "searching PubMed"

        def prog(i, n, m):
            job.progress, job.message = i / max(n, 1), m
        d = S().do("discussion", actor="agent", writer=kind, progress=prog)
        return {"n_references": len(d.references), "n_issues": len(d.issues)}
    return start_job("discussion", run)


async def api_discussion_md(request: Request):
    s = S()
    if s.discussion is None:
        raise ApiError("No discussion yet.", 404)
    return ok({"markdown": s.discussion.markdown()})


async def api_agent_feedback(request: Request):
    need("label")
    b = await body(request)
    rec = do("feedback", text=str(b.get("text", "")), label=b.get("label") or None, verdict=b.get("verdict") or None)
    return ok({"feedback": S().feedback, "added": rec})


# ====================================================================== chat front door
async def api_chat(request: Request):
    """The user writes in the chat. Some button texts start app actions; everything else goes to the assistant."""
    from kdash.chat import EXAMPLE_DATA, NEXT_DISCOVER, NEXT_INTERPRET
    b = await body(request)
    text = str(b.get("text", "")).strip()
    if not text:
        raise ApiError("Write something first.")

    def run(job):
        s = S()
        if text == EXAMPLE_DATA:
            job.message = "loading the example dataset and the knowledge base"
            s.do("chat_note", role="user", kind="text", text=text)
            chat = list(s.chat)
            s.do("load", data_path=str(DEFAULT_DATA), kb_path=str(DEFAULT_KB), libraries=ALL_LIBRARIES)
            s.chat = chat                                   # loading keeps the conversation
            s.do("chat_note", text=f"Loaded the example dataset: {s.ds.n_obs} cells × {s.ds.n_vars} genes, "
                                   f"{len(s.kb.items):,} knowledge items.", kind="note")
            job.message = "the assistant is thinking"
            s.do("chat", text="(The user loaded the example dataset. Continue the conversation.)", show=False)
            return {}
        if text == NEXT_DISCOVER and s.ctx is not None:
            s.do("chat_note", role="user", kind="text", text=text)
            job.message = "screening every gene set and TF regulon (about a minute)"
            def prog(i, n, m):
                job.progress, job.message = i / max(n, 1), m
            d = s.do("discover", actor="agent", progress=prog)
            n = int(d["item_id"].nunique()) if len(d) else 0
            s.do("chat_note", kind="suggestions",
                 text=(f"Data-driven search: {n} item(s) (strongest per label and category, corrected for the size "
                       "of the search); see Prior knowledge." if n else
                       "Data-driven search: no item passes the correction for the size of the search."))
            return {}
        if text == NEXT_INTERPRET and s.results is not None:
            s.do("chat_note", role="user", kind="text", text=text)
            job.message = "the assistant is reading the results table"
            i = s.do("interpret", actor="agent")
            s.do("chat_note", kind="interpretation",
                 text=(i.overall + "\n\n" if i.overall and i.interpreter != "template" else "")
                 + "\n".join(f"**{n.label}**: {n.text}" for n in i.labels)
                 + f"\n\nChecked against the table: {i.n_claims} claims, {len(i.issues)} problem(s)."
                 + ("\n" + "\n".join("⚠ " + x for x in i.issues) if i.issues else ""))
            return {}
        job.message = "the assistant is thinking"
        s.do("chat", text=text, show=not bool(b.get("hidden")))
        return {}
    return start_job("chat", run)


async def api_chat_results(request: Request):
    need("label")

    def run(job):
        job.message = "the assistant is reading the results"
        S().do("chat_results", actor="agent")
        return {}
    return start_job("chat_results", run)


async def api_chat_note(request: Request):
    b = await body(request)
    S().do("chat_note", text=str(b.get("text", ""))[:2000], kind=str(b.get("kind", "note")),
           role="user" if b.get("role") == "user" else "assistant")
    return ok({})


async def api_coverage(request: Request):
    need()
    cov = pd.DataFrame(S().kb.coverage(set(S().ds.var_names)))
    cov["category_label"] = cov["category"].map(CATEGORY_LABEL)
    cov = cov.sort_values(["category", "library"])
    return ok({"table": cov, "csv": cov.to_csv(index=False), "versions": S().kb.versions})


async def api_log(request: Request):
    return ok({"log": S().log})


# ====================================================================== provenance (stage 8)
async def api_session_export(request: Request):
    from kdash.provenance import export_session
    if not S().loaded:
        raise ApiError("nothing to export yet")
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M")
    return JSONResponse(export_session(S()), headers={
        "Content-Disposition": f'attachment; filename="kdash_session_{stamp}.json"'})


async def api_export_bundle(request: Request):
    from starlette.responses import Response
    from kdash.provenance import export_bundle
    if not S().loaded:
        raise ApiError("nothing to export yet")
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M")
    return Response(export_bundle(S()), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="kdash_export_{stamp}.zip"'})


async def api_session_replay(request: Request):
    from kdash.provenance import replay
    form = await request.form()
    f = form.get("file")
    if f is None or not getattr(f, "filename", ""):
        raise ApiError("choose a saved session file (.json)")
    try:
        record = json.loads((await f.read()).decode("utf-8"))
    except Exception:
        raise ApiError("this file is not a kdash session (not JSON)")
    cur = S()
    data_path = cur.data_path if cur.data_path and Path(cur.data_path).exists() else None
    kb_path = cur.kb_path if cur.kb_path and Path(cur.kb_path).exists() else None
    client = cur.planner_client

    def run(job):
        def prog(i, n, msg):
            job.progress, job.message = i / max(n, 1), msg
        new, report = replay(record, data_path=data_path, kb_path=kb_path, progress=prog, planner_client=client)
        STATE.session = new
        STATE.replay_report = report
        return report
    return start_job("replay", run)


async def on_error(request: Request, exc: Exception):
    status = getattr(exc, "status", 500)
    return JSONResponse({"error": str(exc) or type(exc).__name__}, status_code=status)


routes = [
    Route("/", page_welcome),
    Route("/chat", page_dashboard),
    Route("/browse", page_browse),
    Route("/results", page_results),
    Route("/classic", page_classic),
    Route("/api/knowledge/tree", api_knowledge_tree),
    Route("/api/browse/review", api_browse_review, methods=["POST"]),
    Route("/api/state", api_state), Route("/api/jobs/{jid}", api_job),
    Route("/api/upload", api_upload, methods=["POST"]), Route("/api/load", api_load, methods=["POST"]),
    Route("/api/label", api_label, methods=["POST"]), Route("/api/items/search", api_search),
    Route("/api/selection", api_selection, methods=["POST"]), Route("/api/custom", api_custom, methods=["POST"]),
    Route("/api/run", api_run, methods=["POST"]),
    Route("/api/robustness/run", api_robustness_run, methods=["POST"]), Route("/api/robustness", api_robustness), Route("/api/results", api_results), Route("/api/validation", api_validation),
    Route("/api/agent/discussion", api_agent_discussion, methods=["POST"]), Route("/api/discussion.md", api_discussion_md), Route("/api/item", api_item),
    Route("/api/lr", api_lr),
    Route("/api/embedding", api_embedding),
    Route("/api/agent/plan", api_agent_plan, methods=["POST"]),
    Route("/api/agent/approve", api_agent_approve, methods=["POST"]),
    Route("/api/agent/discard", api_agent_discard, methods=["POST"]),
    Route("/api/agent/discover", api_agent_discover, methods=["POST"]),
    Route("/api/chat", api_chat, methods=["POST"]),
    Route("/api/chat/results", api_chat_results, methods=["POST"]),
    Route("/api/chat/note", api_chat_note, methods=["POST"]),
    Route("/api/session/export", api_session_export),
    Route("/api/export/bundle", api_export_bundle),
    Route("/api/session/replay", api_session_replay, methods=["POST"]),
    Route("/api/agent/interpret", api_agent_interpret, methods=["POST"]),
    Route("/api/agent/feedback", api_agent_feedback, methods=["POST"]),
    Route("/api/agent/suggestions/approve", api_agent_approve_suggestions, methods=["POST"]),
    Route("/api/agent/suggestions/discard", api_agent_discard_suggestions, methods=["POST"]),
    Route("/api/knowledge/coverage", api_coverage), Route("/api/log", api_log),
    Mount("/static", app=StaticFiles(directory=str(FRONT / "static")), name="static"),
]
app = Starlette(routes=routes, exception_handlers={ApiError: on_error, Exception: on_error})
