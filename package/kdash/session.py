"""One analysis session: dataset, label column, knowledge base, selected items, results, and the action log.

Every state change goes through ``Session.do(action, actor, **params)`` and is logged (timestamp, actor,
parameters, seed, summary). The full provenance module (export / re-run) is stage 8; the log is kept from the start.
"""
from __future__ import annotations

import datetime as _dt
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from .io import Dataset, load_dataset
from .knowledge import KnowledgeBase, file_sha
from .scoring import ExpressionContext
from .lr import MIN_PCT, N_PERM, lr_scores
from .knowledge import MIN_PRESENT
from .stats import N_NULL, score_items

HIDDEN_PREFIX = "gt_"          # validation columns: never shown, never used
ACTORS = ("user", "agent", "replay")
MAX_LABELS = 200


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


@dataclass
class Session:
    seed: int = 0
    data_path: str | None = None
    kb_path: str | None = None
    ds: Dataset | None = None
    kb: KnowledgeBase | None = None
    ctx: ExpressionContext | None = None
    label_col: str | None = None
    selection: list[str] = field(default_factory=list)       # item ids, in order of selection
    results: pd.DataFrame | None = None
    lr_results: pd.DataFrame | None = None
    skipped: list[dict] = field(default_factory=list)
    run_params: dict = field(default_factory=dict)
    log: list[dict] = field(default_factory=list)
    data_sha: str | None = None
    plan: Any = None                 # the agent's last proposal (agent.Plan), waiting for the user's approval
    planner_client: Any = None       # tests can inject a fake Claude client
    suggestions: pd.DataFrame | None = None    # "data suggests" (stage 6), waiting for the user's approval
    suggestions_info: dict = field(default_factory=dict)
    origin: dict = field(default_factory=dict)  # item id -> who added it: user / agent plan / data suggests
    goal: str = ""                               # the user's last goal sentence
    feedback: list[dict] = field(default_factory=list)   # the user's feedback to the agent (stage 7)
    interpretation: Any = None                   # interpret.Interpretation of the last results
    content_sha: str | None = None               # expression + gene names + cell names (same for .h5ad and .npz)
    chat: list[dict] = field(default_factory=list)   # the conversation of the chat front door
    chat_results_due: bool = False                   # a run finished that the chat has not commented on yet
    discussion: Any = None           # discussion.Discussion: a paper-style discussion with PubMed references
    pubmed: Any = None               # tests inject a fake PubMed client
    review: dict | None = None       # before/after the human review: what the AI proposed vs what the user kept
    review_extra: pd.DataFrame | None = None     # scores of proposed items the user removed (for the validation)
    review_lr_extra: pd.DataFrame | None = None
    robust: dict | None = None       # robustness checks of the findings: shared signal and donors

    # ------------------------------------------------------------------ dispatcher
    def do(self, action: str, actor: str = "user", **params) -> Any:
        if actor not in ACTORS:
            raise ValueError(f"actor must be one of {ACTORS}")
        fn: Callable = getattr(self, f"_a_{action}")
        t0 = time.time()
        rec = {"step": len(self.log), "timestamp": _now(), "actor": actor, "action": action,
               "params": {k: v for k, v in params.items() if k != "progress"}, "seed": self.seed}
        try:
            out, summary = fn(**params)
            rec.update(status="ok", summary=summary)
            return out
        except Exception as e:
            rec.update(status="error", error=f"{type(e).__name__}: {e}")
            raise
        finally:
            rec["seconds"] = round(time.time() - t0, 3)
            self.log.append(rec)

    @property
    def loaded(self) -> bool:
        return self.ds is not None and self.kb is not None

    def label_columns(self) -> list[dict]:
        if self.ds is None:
            return []
        out = []
        for c in self.ds.obs.columns:
            if str(c).startswith(HIDDEN_PREFIX):
                continue
            s = self.ds.obs[c]
            if pd.api.types.is_float_dtype(s.dtype):
                continue
            n = s.astype(str).nunique()
            if 2 <= n <= MAX_LABELS:
                out.append({"column": str(c), "n_labels": int(n)})
        return out

    def embeddings(self) -> list[str]:
        """2-D embeddings stored in the file (.obsm), UMAP first, then t-SNE, then others; never computed here."""
        if self.ds is None:
            return []
        keys = [k for k, v in self.ds.obsm.items() if getattr(v, "ndim", 0) == 2 and v.shape[1] >= 2
                and v.shape[0] == self.ds.n_obs]
        rank = lambda k: (0 if "umap" in k.lower() else 1 if "tsne" in k.lower() else 3 if "pca" in k.lower() else 2, k)
        return sorted(keys, key=rank)

    def embedding(self, key: str | None = None) -> tuple[str, np.ndarray]:
        keys = self.embeddings()
        if not keys:
            raise ValueError("the file has no 2-D embedding in .obsm (e.g. X_umap); kdash does not compute one")
        key = key or keys[0]
        if key not in keys:
            raise ValueError(f"no embedding {key!r}; available: {keys}")
        return key, np.asarray(self.ds.obsm[key])[:, :2].astype(float)

    # ------------------------------------------------------------------ actions
    def _a_load(self, data_path: str, kb_path: str, libraries: list[str] | None = None):
        ds = load_dataset(data_path)
        kb = KnowledgeBase.load(kb_path, libraries)
        self.ds, self.kb, self.data_path, self.kb_path = ds, kb, str(data_path), str(kb_path)
        self.data_sha = file_sha(Path(data_path))
        self.content_sha = content_sha(ds)
        self.ctx, self.label_col, self.selection, self.results, self.skipped = None, None, [], None, []
        self.origin, self.plan, self.suggestions = {}, None, None
        self.review, self.review_extra, self.review_lr_extra = None, None, None
        self.robust = None
        self.interpretation, self.feedback = None, []
        self.lr_results = None
        return self, {"n_cells": ds.n_obs, "n_genes": ds.n_vars, "data_sha256": self.data_sha,
                      "content_sha": self.content_sha, "libraries": kb.versions, "n_items": len(kb.items)}

    def _a_set_label(self, column: str):
        if self.ds is None:
            raise ValueError("load a dataset first")
        if column.startswith(HIDDEN_PREFIX) or column not in self.ds.obs.columns:
            raise ValueError(f"{column!r} is not an available label column")
        self.ctx = ExpressionContext.from_dataset(self.ds, column, seed=self.seed)
        self.label_col, self.results, self.skipped, self.lr_results = column, None, [], None
        self.review, self.review_extra, self.review_lr_extra = None, None, None
        self.robust = None
        self.suggestions = None          # suggestions belong to the old labels
        counts = dict(zip(self.ctx.label_names, self.ctx.n_label.astype(int).tolist()))
        return self.ctx, {"label_col": column, "labels": counts}

    def _a_select(self, item_ids: list[str]):
        added = []
        for iid in item_ids:
            self.kb.get(iid)
            if iid not in self.selection:
                self.selection.append(iid)
                self.origin.setdefault(iid, "user")
                added.append(iid)
        return self.selection, {"added": added}

    def _a_deselect(self, item_ids: list[str]):
        self.selection = [x for x in self.selection if x not in set(item_ids)]
        return self.selection, {"removed": item_ids}

    def _a_custom_item(self, name: str, genes: list[str]):
        it = self.kb.add_custom(name, genes)
        if it.item_id not in self.selection:
            self.selection.append(it.item_id)
        self.origin[it.item_id] = "user"
        return it, {"item_id": it.item_id, "n_genes": len(it.genes),
                    "n_present": len(it.present(set(self.ds.var_names)))}

    # ------------------------------------------------------------------ agent: plan + checkpoint
    def agent_tools(self, min_present: int = MIN_PRESENT):
        from .agent import Tools
        if self.ctx is None:
            raise ValueError("choose a label column first")
        labels = dict(zip(self.ctx.label_names, self.ctx.n_label.astype(int).tolist()))
        return Tools(self.kb, self.ctx.universe, labels, min_present)

    def _a_plan(self, goal: str, categories: list[str] | None = None, per_category: int = 3,
                planner: str = "auto", min_present: int = MIN_PRESENT, markers_per_label: bool = True):
        """The agent proposes items. Nothing is selected or run: the plan waits for approve_plan."""
        from .agent import make_planner
        if not goal or not goal.strip():
            raise ValueError("write a goal first")
        cats = categories or [c for c in ("cell_marker", "pathway", "go", "disease", "drug_target", "tf", "other")]
        p = make_planner(planner, self.planner_client)
        self.goal = goal.strip()
        self.plan = p.plan(self.agent_tools(min_present), self.goal, cats, int(per_category), markers_per_label,
                           feedback=self.feedback_texts())
        return self.plan, {"planner": self.plan.planner, "model": self.plan.model, "n_items": len(self.plan.items),
                           "item_ids": [i.item_id for i in self.plan.items], "notes": self.plan.notes,
                           "plan": self.plan.model_dump()}

    def _a_approve_plan(self, item_ids: list[str], replace: bool = True):
        """Checkpoint: the user approves some or all of the proposed items; they become the selection."""
        if self.plan is None:
            raise ValueError("there is no plan to approve")
        proposed = {i.item_id for i in self.plan.items}
        extra = [i for i in item_ids if i not in proposed]
        if extra:
            raise ValueError(f"not in the plan: {extra[:5]}")
        rejected = [i for i in proposed if i not in set(item_ids)]
        self.selection = list(item_ids) if replace else self.selection + [i for i in item_ids if i not in self.selection]
        for i in item_ids:
            self.origin.setdefault(i, "agent plan")
        self.plan = None
        return self.selection, {"approved": list(item_ids), "rejected": rejected, "replace": replace}

    def _a_review_selection(self, item_ids: list[str]):
        """Human in the loop (Browse knowledge): the ticked items become the selection. Logged against what the
        assistant proposed (plan) and what the data suggested: approved / rejected / added by the user."""
        ticked = list(dict.fromkeys(str(i) for i in item_ids))
        for iid in ticked:
            self.kb.get(iid)                                     # unknown ids are refused
        plan = {i.item_id for i in self.plan.items} if self.plan is not None else set()
        sugg = set(self.suggestions["item_id"]) if self.suggestions is not None and len(self.suggestions) else set()
        T = set(ticked)
        prev = set(self.selection)
        for iid in ticked:
            if iid not in self.origin or iid not in prev:
                self.origin[iid] = "agent plan" if iid in plan else ("data suggests" if iid in sugg else "user")
        self.selection = ticked
        if plan or sugg:          # a new AI proposal was reviewed: this is the "before" of the validation
            before = ([i.item_id for i in self.plan.items] if plan else []) + \
                     ([i for i in dict.fromkeys(self.suggestions["item_id"]) if i not in plan] if sugg else [])
            self.review = {"before": before, "plan": sorted(plan), "suggestions": sorted(sugg - plan),
                           "after": ticked, "goal": self.goal}
        elif self.review is not None:   # a later edit without a new proposal: the "after" moves, the "before" stays
            self.review = {**self.review, "after": ticked}
        self.plan = None if plan else self.plan
        self.suggestions = None if sugg else self.suggestions
        summ = {"n_selected": len(ticked),
                "plan_approved": sorted(plan & T), "plan_rejected": sorted(plan - T),
                "suggestions_accepted": sorted(sugg & T), "suggestions_rejected": sorted(sugg - T),
                "added_by_user": sorted(T - plan - sugg - prev), "removed_by_user": sorted(prev - T - plan - sugg)}
        return self.selection, summ

    def _a_discard_plan(self):
        n = len(self.plan.items) if self.plan else 0
        self.plan = None
        return None, {"discarded_items": n}

    # ------------------------------------------------------------------ agent: "data suggests" (stage 6)
    def _a_discover(self, categories: list[str] | None = None, shortlist: int = 3, per_label: int = 1,
                    n_null: int = N_NULL, min_present: int = MIN_PRESENT, progress=None):
        """Screen the knowledge base against the data and propose items nobody selected. Nothing is selected."""
        from .discovery import DISCOVERY_CATEGORIES, discover
        if self.ctx is None:
            raise ValueError("choose a label column first")
        cats = tuple(c for c in (categories or DISCOVERY_CATEGORIES) if c != "lr")
        df, info = discover(self.ctx, self.kb, cats, exclude=self.selection, shortlist=shortlist,
                            per_label=per_label, n_null=n_null, min_present=min_present, progress=progress)
        self.suggestions, self.suggestions_info = df, {**info, "label_col": self.label_col, "categories": list(cats)}
        return df, {**info, "item_ids": sorted(set(df["item_id"])) if len(df) else []}

    def _a_approve_suggestions(self, item_ids: list[str]):
        """Checkpoint: approved suggestions are added to the selection (marked as 'data suggests')."""
        if self.suggestions is None or self.suggestions.empty:
            raise ValueError("there are no suggestions to approve")
        known = set(self.suggestions["item_id"])
        extra = [i for i in item_ids if i not in known]
        if extra:
            raise ValueError(f"not among the suggestions: {extra[:5]}")
        added = [i for i in dict.fromkeys(item_ids) if i not in self.selection]
        self.selection += added
        for i in added:
            self.origin[i] = "data suggests"
        rejected = sorted(known - set(item_ids))
        self.suggestions = None
        return self.selection, {"approved": added, "rejected": rejected}

    def _a_discard_suggestions(self):
        n = 0 if self.suggestions is None else int(self.suggestions["item_id"].nunique())
        self.suggestions = None
        return None, {"discarded_items": n}

    # ------------------------------------------------------------------ agent: interpretation + feedback (stage 7)
    def feedback_texts(self) -> list[str]:
        out = []
        for f in self.feedback:
            head = f"[{f['label']}] " if f.get("label") else ""
            head += f"({f['verdict']}) " if f.get("verdict") else ""
            out.append((head + f.get("text", "")).strip())
        return out

    def _a_feedback(self, text: str = "", label: str | None = None, verdict: str | None = None):
        if not (text or "").strip() and not verdict:
            raise ValueError("write something or choose agree / disagree")
        if verdict not in (None, "agree", "disagree"):
            raise ValueError("verdict must be agree or disagree")
        rec = {"timestamp": _now(), "label": label or None, "verdict": verdict, "text": (text or "").strip()[:2000]}
        self.feedback.append(rec)
        return rec, rec

    def _a_interpret(self, interpreter: str = "auto"):
        """The agent reads the results table (numbers only) and writes an interpretation per label, checked
        against the table. Proposed next items become a plan waiting at the checkpoint."""
        from .agent import Plan, make_planner
        from .interpret import llm_interpretation, template_interpretation
        if self.results is None or not len(self.results):
            raise ValueError("run the analysis on some gene sets first")
        labels = [l for l in self.ctx.label_names if l in set(self.results["label"])]
        fb = self.feedback_texts()
        if interpreter == "template":
            interp = template_interpretation(self.results, labels, fb)
        else:
            model = make_planner(interpreter, self.planner_client)
            if model.name == "heuristic":
                interp = template_interpretation(self.results, labels, fb)
            else:
                interp = llm_interpretation(model, self.agent_tools(), self.results, labels, self.goal, fb)
        self.interpretation = interp
        if interp.next_items:
            self.plan = Plan(goal=self.goal or "(next items after the interpretation)",
                             planner="claude" if interp.interpreter == "claude" else "gemini",
                             items=interp.next_items, model=interp.model,
                             notes=["Proposed by the assistant after reading the results."])
        return interp, {"interpreter": interp.interpreter, "model": interp.model, "n_claims": interp.n_claims,
                        "issues": interp.issues, "next_items": [i.item_id for i in interp.next_items],
                        "feedback_used": interp.feedback_used,
                        "text": {n.label: n.text for n in interp.labels}, "overall": interp.overall,
                        "interpretation": interp.model_dump()}

    # ------------------------------------------------------------------ chat front door
    def _a_chat(self, text: str, interpreter: str = "auto", show: bool = True):
        """The user writes in the chat; the assistant answers with a question, a plan (checkpoint) or a reply.
        show=False: an app event (e.g. 'dataset loaded') that the assistant should react to, not shown as a bubble."""
        from .chat import chat_model, llm_turn, msg, scripted_turn
        text = (text or "").strip()
        if not text:
            raise ValueError("write something first")
        if show:
            self.chat.append(msg("user", text))
        model = chat_model(self, interpreter)
        try:
            out = llm_turn(self, model, text) if model is not None else scripted_turn(self, text)
        except Exception as e:
            who = "the language model" if model is not None else "the assistant"
            out = msg("assistant", f"Sorry, {who} failed ({type(e).__name__}: {e}). You can try again in a minute.",
                      "error")
        self.chat.append(out)
        return out, {"kind": out["kind"], "text": out["text"][:500], "options": out.get("options", [])}

    def _a_chat_note(self, text: str, kind: str = "note", role: str = "assistant", **extra):
        """A message the app itself posts (dataset loaded, analysis finished, ...)."""
        from .chat import msg
        m = msg(role, text, kind, **extra)
        self.chat.append(m)
        return m, {"kind": kind, "text": text[:500]}

    def _a_chat_results(self, interpreter: str = "auto"):
        from .chat import chat_model, results_message
        if self.results is None or not len(self.results):
            raise ValueError("no results yet")
        self.chat_results_due = False
        m = results_message(self, chat_model(self, interpreter))
        self.chat.append(m)
        return m, {"kind": m["kind"], "text": m["text"][:500]}

    # ------------------------------------------------------------------ replay of agent steps (stage 8)
    def _a_restore_plan(self, plan: dict):
        """Re-run: the language model is not asked again; its recorded plan is put back at the checkpoint."""
        from .agent import Plan
        p = Plan.model_validate(plan)
        missing = [i.item_id for i in p.items if i.item_id not in self.kb.items]
        if missing:
            raise ValueError(f"the recorded plan has items that are not in this knowledge base: {missing[:5]}")
        self.plan, self.goal = p, p.goal
        return p, {"n_items": len(p.items), "planner": p.planner}

    def _a_discussion(self, writer: str = "auto", progress=None):
        """A paper-style Discussion of the results, with references from PubMed (see discussion.py)."""
        from .agent import make_planner
        from .discussion import PubMed, llm_discussion, template_discussion
        if self.results is None or not len(self.results):
            raise ValueError("run the analysis on some gene sets first")
        pm = self.pubmed or PubMed()
        model = None if writer == "template" else make_planner(writer, self.planner_client)
        if model is None or model.name == "heuristic":
            d = template_discussion(self.results, self.goal, pm, progress, review=self.review)
        else:
            d = llm_discussion(model, self.agent_tools(), self.results, self.goal, pm, progress)
        self.discussion = d
        return d, {"writer": d.writer, "model": d.model, "n_references": len(d.references),
                   "pmids": [r.pmid for r in d.references], "queries": d.queries, "issues": d.issues,
                   "discussion": d.model_dump()}

    def _a_restore_discussion(self, discussion: dict):
        from .discussion import Discussion
        self.discussion = Discussion.model_validate(discussion)
        return self.discussion, {"writer": self.discussion.writer}

    def _a_restore_interpretation(self, interpretation: dict):
        from .agent import Plan
        from .interpret import Interpretation
        i = Interpretation.model_validate(interpretation)
        self.interpretation = i
        if i.next_items:
            self.plan = Plan(goal=self.goal or "(next items after the interpretation)",
                             planner="claude" if i.interpreter == "claude" else "gemini",
                             items=i.next_items, model=i.model, notes=["Proposed by the assistant after reading the results."])
        return i, {"interpreter": i.interpreter, "n_claims": i.n_claims}

    def donor_columns(self) -> list[str]:
        """Columns that can name the donor of each cell, the most likely first (by name)."""
        cols = [c["column"] for c in self.label_columns() if c["column"] != self.label_col]
        hint = ("donor", "individual", "patient", "subject", "sample")
        return sorted(cols, key=lambda c: (next((i for i, h in enumerate(hint) if h in c.lower()), len(hint)), c))

    def _a_robustness(self, donor_col: str | None = None, rho_min: float | None = None, n_null: int | None = None,
                      min_cells: int | None = None, progress=None):
        """Two checks of the findings of the last run: shared signal (kdash.shared) and, if a donor column is
        given, consistency across donors (kdash.donors). They do not change the results table."""
        from .donors import MIN_CELLS, per_donor
        from .shared import RHO_MIN, shared_signal
        if self.results is None or not len(self.results):
            raise ValueError("run the analysis first")
        if self.run_params.get("contrast"):
            raise ValueError("the checks apply to the comparison of each label with the rest")
        if donor_col is not None and donor_col not in self.ds.obs.columns:
            raise ValueError(f"unknown column {donor_col!r}")
        if donor_col == self.label_col:
            raise ValueError("the donor column must differ from the label column")
        rho_min = RHO_MIN if rho_min is None else float(rho_min)
        n_null = int(self.run_params.get("n_null", N_NULL)) if n_null is None else int(n_null)
        min_cells = MIN_CELLS if min_cells is None else int(min_cells)
        if progress:
            progress(0, 2, "shared signal")
        groups, retests = shared_signal(self.ctx, self.results, rho_min=rho_min, n_null=n_null,
                                        min_present=int(self.run_params.get("min_present", MIN_PRESENT)))
        donors = None
        if donor_col:
            if progress:
                progress(1, 2, "donors")
            donors = per_donor(self.ctx, self.results, self.ds.obs[donor_col].to_numpy(), min_cells=min_cells)
        self.robust = {"groups": groups, "retests": retests, "donors": donors,
                       "params": {"donor_col": donor_col, "rho_min": rho_min, "n_null": n_null, "min_cells": min_cells}}
        summ = {"n_findings": int(self.results["star"].sum()),
                "n_groups": int(groups["group"].nunique()) if len(groups) else 0,
                "n_retests": len(retests),
                "n_persist": int((retests["persists"] == True).sum()) if len(retests) else 0,  # noqa: E712
                "n_donor_consistent": int((donors["p_sign"] < 0.05).sum()) if donors is not None and len(donors) else None,
                "fingerprint": _fp(retests[["item_id", "label", "auroc_wo_shared", "p_null_wo_shared"]])
                if len(retests) else None}
        return self.robust, summ

    def _a_run(self, n_null: int = N_NULL, contrast: list[str] | None = None, n_perm: int = N_PERM,
               min_pct: float = MIN_PCT, min_present: int = MIN_PRESENT, progress=None):
        if self.ctx is None:
            raise ValueError("choose a label column first")
        if not self.selection:
            raise ValueError("select at least one item")
        sets = [self.kb.get(i) for i in self.selection if self.kb.get(i).category != "lr"]
        lrs = [self.kb.lr[i] for i in self.selection if i in self.kb.lr]
        df, skipped = (score_items(self.ctx, sets, n_null=n_null, contrast=tuple(contrast) if contrast else None,
                                   progress=progress, min_present=min_present) if sets else (pd.DataFrame(), []))
        lr_df, lr_skipped = lr_scores(self.ctx, lrs, n_perm=n_perm, min_pct=min_pct, progress=progress) if lrs \
            else (pd.DataFrame(), [])
        if len(df):
            df = df.assign(origin=df["item_id"].map(lambda i: self.origin.get(i, "user")))
        self.results, self.lr_results, self.skipped = df, lr_df, skipped + lr_skipped
        # validation of the human review: also score what the AI proposed and the user removed
        self.review_extra, self.review_lr_extra = None, None
        if self.review:
            gone = [i for i in self.review["before"] if i not in set(self.selection)]
            gsets = [self.kb.get(i) for i in gone if i in self.kb.items and self.kb.get(i).category != "lr"]
            glrs = [self.kb.lr[i] for i in gone if i in self.kb.lr]
            if gsets:
                ex, _ = score_items(self.ctx, gsets, n_null=n_null, contrast=tuple(contrast) if contrast else None,
                                    min_present=min_present)
                plan_ids = set(self.review["plan"])
                self.review_extra = ex.assign(origin=ex["item_id"].map(
                    lambda i: "agent plan" if i in plan_ids else "data suggests")) if len(ex) else ex
            if glrs:
                self.review_lr_extra, _ = lr_scores(self.ctx, glrs, n_perm=n_perm, min_pct=min_pct)
        self.interpretation = None
        self.discussion = None
        self.robust = None
        self.chat_results_due = bool(self.chat)
        self.run_params = {"n_null": n_null, "contrast": contrast, "n_perm": n_perm, "min_pct": min_pct,
                           "min_present": min_present,
                           "label_col": self.label_col, "seed": self.seed}
        summ = {"n_items": len(sets), "n_lr": len(lrs), "skipped": self.skipped, "n_rows": len(df),
                "n_star": int(df["star"].sum()) if len(df) else 0,
                "n_lr_star": int(lr_df["star"].sum()) if len(lr_df) else 0,
                "fingerprint": _fp(df[["item_id", "label", "auroc", "effect", "p_null"]]) if len(df) else None,
                "lr_fingerprint": _fp(lr_df[["item_id", "pair", "score", "p_perm"]]) if len(lr_df) else None}
        return df, summ


def content_sha(ds: Dataset) -> str:
    """Fingerprint of what the analysis reads: the expression matrix, gene names, cell names and the obs columns
    (not the file format, so an .h5ad and its .npz copy agree)."""
    import hashlib
    h = hashlib.sha256()
    X = ds.X.tocsr()
    for a in (X.indptr.astype(np.int64), X.indices.astype(np.int64), X.data.astype(np.float32)):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update("\n".join(map(str, ds.var_names)).encode())
    h.update("\n".join(map(str, ds.obs.index)).encode())
    for c in sorted(ds.obs.columns):
        h.update(f"{c}:".encode() + "\n".join(map(str, ds.obs[c].astype(str))).encode())
    return h.hexdigest()[:16]


def _fp(df: pd.DataFrame) -> str:
    import hashlib
    return hashlib.sha256(df.round(10).to_csv(index=False).encode()).hexdigest()[:16]
