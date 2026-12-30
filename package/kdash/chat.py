"""The chat front door: the user describes a topic, the assistant asks questions, concludes with a plan, and keeps going.

Every assistant turn ends in exactly one of:
* ask_user(question, options)      - a question, with optional answer buttons;
* propose_plan(conclusion, items)  - its conclusion in words + items, shown as a checkpoint card (nothing runs until
                                     the user approves);
* reply(text, next_steps)          - a plain answer (e.g. after results), with optional follow-up buttons.

What the assistant sees: the conversation, the dataset's shape, its label-column names with their values and cell
counts (never gt_* columns, never expression values), the knowledge base through the read-only tools, and - after a
run - the results table (numbers only). It may set the label column (logged as an agent step); it cannot run the
analysis or add items to the selection.

Without an API key a fixed script asks the same questions in order (dataset, label column, topic) and uses the
keyword planner; after results it summarises them with the fixed template.
"""
from __future__ import annotations

import datetime as _dt
import json

from .agent import TOOL_SPECS, HeuristicPlanner, build_plan, make_planner, run_tool
from .interpret import results_for_agent, template_interpretation

MAX_HISTORY = 24

CHAT_SYSTEM = """You are the assistant of kdash, a tool that scores knowledge items (pathways, GO terms, disease and
drug-target gene sets, cell markers, TF regulons, ligand-receptor pairs) in the labels (cell types or clusters) of a
single-cell RNA-seq dataset; each item is compared one label vs the rest by AUROC against random gene sets.
How to talk with the user:
- FIRST find out what the user is researching: their research question or hypothesis, the disease or condition, the
  cells they care about. Unless they have already told you, your first question is always about that (e.g. "What are
  you researching? What question do you want this dataset to answer?") - before any technical question. When you
  understand it, record it with set_topic (one or two sentences in the user's terms).
- Then ask SHORT questions, one at a time (offer 2-5 answer options when you can; the user can tick several, and
  then wants ALL the ticked ones covered), about what matters: which
  labels/cell types, which biology (processes, diseases, drugs, TFs, cell-cell signalling), and what they expect.
  Two or three questions are usually enough; do not interrogate.
- If the label column is not set, ask which column holds the cell types or clusters (use list_label_columns), or set
  it yourself with set_label_column when the user's answer makes it clear.
- Your proposed items are shown to the user in the "Prior knowledge" tab, ticked, where they review them, add their
  own and start the scoring. Say so briefly in your conclusion.
- When you know enough, state your conclusion (what you understood and what you will test, 2-4 sentences) and call
  propose_plan with items found by search_items (only returned item_ids; prefer usable=true; 10-25 items).
  Include one cell-marker set for EVERY label (to check its identity), and cover every kind of knowledge the user
  asked for. If the user wants "all" or "everything", include items from each category: cell_marker, pathway, go,
  disease, drug_target, tf (TF regulons, e.g. SPI1 for microglia) and lr (ligand-receptor pairs, searched by gene
  name, e.g. APOE, TREM2). Put several search_items calls in the same round to save rounds.
- After results you get the results table: explain in 2-5 sentences what it shows (cite AUROC values exactly, never
  call something significant unless star is true), then suggest what to do next (next_steps buttons) or ask a question.
- Never invent terms, genes or numbers. Be brief and plain. Answer in the user's language."""

CHAT_TOOL_SPECS = [s for s in TOOL_SPECS if s["name"] in ("list_categories", "search_items", "get_item")] + [
    {"name": "list_label_columns", "description": "Columns of the dataset that can be the labels, with their values "
     "and cell counts.", "input_schema": {"type": "object", "properties": {}}},
    {"name": "set_label_column", "description": "Use this column as the labels (cell types or clusters).",
     "input_schema": {"type": "object", "properties": {"column": {"type": "string"}}, "required": ["column"]}},
    {"name": "set_topic", "description": "Record the user's research topic / question (1-2 sentences).",
     "input_schema": {"type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"]}},
    {"name": "ask_user", "description": "Ask the user one short question; ends your turn.",
     "input_schema": {"type": "object", "properties": {
         "question": {"type": "string"},
         "options": {"type": "array", "items": {"type": "string"}},
         "multiple": {"type": "boolean", "description": "true (default) if the user may pick several options; "
                      "false if only one makes sense"}}, "required": ["question"]}},
    {"name": "propose_plan", "description": "State your conclusion and propose items; the user approves before "
     "anything runs. Ends your turn.",
     "input_schema": {"type": "object", "properties": {
         "conclusion": {"type": "string"},
         "items": {"type": "array", "items": {"type": "object", "properties": {
             "item_id": {"type": "string"}, "reason": {"type": "string"}}, "required": ["item_id", "reason"]}},
         "notes": {"type": "array", "items": {"type": "string"}}}, "required": ["conclusion", "items"]}},
    {"name": "reply", "description": "Answer in words; ends your turn.",
     "input_schema": {"type": "object", "properties": {
         "text": {"type": "string"},
         "next_steps": {"type": "array", "items": {"type": "string"}}}, "required": ["text"]}},
]
FINALS = ("ask_user", "propose_plan", "reply")

# button texts the app understands without a language model
NEXT_DISCOVER = "Data-driven search"
NEXT_INTERPRET = "Generate interpretation"
EXAMPLE_DATA = "Load example dataset"


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def msg(role: str, text: str, kind: str = "text", **kw) -> dict:
    return {"role": role, "text": text, "kind": kind, "ts": _now(), **kw}


# ---------------------------------------------------------------------------------------------- context
def context_text(s) -> str:
    """What the assistant is told about the current state (no expression values, no gt_*)."""
    if not s.loaded:
        return ("State: no dataset loaded yet (the user can attach an .h5ad or use the example dataset).\n"
                "Research topic: " + (s.goal or "NOT STATED YET - ask the user what they are researching."))
    out = [f"State: dataset {s.ds.n_obs} cells x {s.ds.n_vars} genes.",
           "Research topic: " + (s.goal if s.goal else "NOT STATED YET - ask the user what they are researching first.")]
    out.append("Label column: " + (f"{s.label_col}; labels and cells: "
                                   + json.dumps(dict(zip(s.ctx.label_names, s.ctx.n_label.astype(int).tolist())))
                                   if s.label_col else "not chosen yet."))
    if s.selection:
        out.append(f"Selected items: {len(s.selection)}.")
    if s.plan is not None:
        out.append(f"A plan with {len(s.plan.items)} items is waiting for the user's approval.")
    if s.results is not None and len(s.results):
        tab = results_for_agent(s.results, max_rows=120)
        out.append("Results table (CSV; star = null FDR < 0.05 and AUROC >= 0.6 or <= 0.4):\n" + tab.to_csv(index=False))
    if s.feedback:
        out.append("User feedback so far: " + " | ".join(s.feedback_texts()))
    return "\n".join(out)


def label_columns(s) -> list[dict]:
    if not s.loaded:
        return []
    out = []
    for c in (x["column"] for x in s.label_columns()):
        vc = s.ds.obs[c].astype(str).value_counts()
        out.append({"column": c, "n_values": int(len(vc)), "values": {k: int(v) for k, v in vc.head(30).items()}})
    return out


def _history(chat: list[dict]) -> list[dict]:
    """Text history for the model: user/assistant alternating, starting with the user."""
    h = []
    for m in chat[-MAX_HISTORY:]:
        if m["role"] not in ("user", "assistant") or not m.get("text"):
            continue
        t = m["text"] + (("\n[options: " + " | ".join(m["options"]) + "]") if m.get("options") else "")
        if h and h[-1]["role"] == m["role"]:
            h[-1]["text"] += "\n" + t
        else:
            h.append({"role": m["role"], "text": t})
    if h and h[0]["role"] == "assistant":
        h.insert(0, {"role": "user", "text": "(conversation start)"})
    if h and h[-1]["role"] == "user":          # the newest user message is sent separately with the state
        h = h[:-1]
    return h


# ---------------------------------------------------------------------------------------------- language model turn
def llm_turn(s, model, user_text: str) -> dict:
    tools = s.agent_tools() if s.ctx is not None else None

    def dispatch(name, args):
        if name == "list_label_columns":
            return label_columns(s)
        if name == "set_topic":
            s.goal = str(args.get("topic", "")).strip()[:500]
            return {"ok": True, "topic": s.goal}
        if name == "set_label_column":
            try:
                s.do("set_label", actor="agent", column=str(args.get("column", "")))
                return {"ok": True, "labels": dict(zip(s.ctx.label_names, s.ctx.n_label.astype(int).tolist()))}
            except Exception as e:
                return {"error": str(e)}
        if tools is None and s.ctx is not None:
            return run_tool(s.agent_tools(), name, args)
        if tools is None:
            return {"error": "choose the label column first (list_label_columns, set_label_column)"}
        return run_tool(tools, name, args)

    first = f"{context_text(s)}\n\nUser: {user_text}"
    args = model.converse(tools, CHAT_SYSTEM, first, CHAT_TOOL_SPECS, FINALS, dispatch=dispatch,
                          history=_history(s.chat))
    kind = args.pop("_tool")
    if kind == "ask_user":
        opts = [str(o) for o in (args.get("options") or [])][:6]
        return msg("assistant", str(args.get("question", "")), "question", options=opts,
                   multi=bool(args.get("multiple", True)) and len(opts) > 1)
    if kind == "reply":
        return msg("assistant", str(args.get("text", "")), "text",
                   options=[str(o) for o in (args.get("next_steps") or [])][:6])
    # propose_plan
    if s.ctx is None:
        return msg("assistant", str(args.get("conclusion", "")) + "\n\n(Choose the label column first, then I can "
                   "propose items.)", "question", options=[c["column"] for c in label_columns(s)][:6])
    goal = str(s.goal or args.get("conclusion") or user_text)[:400]   # the user's topic, not the model's summary
    p = build_plan(s.agent_tools(), goal, args, model.name, model.model)
    # say plainly what the plan leaves out (checked by the app, not by the model)
    from .knowledge import CATEGORY_LABEL
    have = {i.category for i in p.items}
    missing = [CATEGORY_LABEL.get(c, c) for c in ("cell_marker", "pathway", "go", "disease", "drug_target", "tf", "lr")
               if c not in have and (c != "lr" or s.kb.lr)]
    if missing:
        p.notes.append("Not covered by this plan: " + ", ".join(missing) + ". Ask for them in the chat if you want them.")
    s.do("restore_plan", actor="agent", plan=p.model_dump())
    extra = ("\n\n" + " ".join(p.notes)) if p.notes else ""
    return msg("assistant", str(args.get("conclusion", "")) + extra, "plan", n_items=len(p.items))


# ---------------------------------------------------------------------------------------------- scripted turn
def scripted_turn(s, user_text: str) -> dict:
    """No API key: the same questions in a fixed order, then the keyword planner."""
    if not s.loaded:
        return msg("assistant", "Which dataset? Attach an .h5ad file with the paperclip, or use the example "
                   "(a small Alzheimer's-like brain dataset).", "question", options=[EXAMPLE_DATA])
    if not s.goal:
        t = user_text.strip()
        if t and not t.startswith("(") and t != EXAMPLE_DATA and len(t.split()) >= 3:
            s.goal = t
        else:
            return msg("assistant", "What are you researching? Tell me your question in a sentence: the disease or "
                       "condition, the cells and the processes you care about.", "question",
                       options=["microglial activation and phagocytosis in Alzheimer's disease",
                                "myelination and oligodendrocytes", "synapse loss in neurons"])
        if s.label_col is None:
            return msg("assistant", "Got it. Which column holds your cell types or clusters?", "question",
                       options=[c["column"] for c in label_columns(s)][:6])
    if s.label_col is None:
        cols = label_columns(s)
        hit = next((c["column"] for c in cols if c["column"].lower() == user_text.strip().lower()), None)
        if not hit:
            return msg("assistant", "Which column holds your cell types or clusters?", "question",
                       options=[c["column"] for c in cols][:6])
        s.do("set_label", actor="user", column=hit)
    p = HeuristicPlanner().plan(s.agent_tools(), s.goal,
                                ["cell_marker", "pathway", "go", "disease", "drug_target", "tf", "other"], 3)
    s.do("restore_plan", actor="agent", plan=p.model_dump())
    concl = (f"You want to look at “{s.goal}” in the {len(s.ctx.label_names)} labels of '{s.label_col}'. "
             f"I picked {len(p.items)} knowledge items whose names match your words, plus a marker set per label to "
             "check their identity. They are ticked for you in Prior knowledge: untick what you do not want, add your own, "
             "then score; nothing runs before that. "
             "(Keyword planner: with a Gemini key I would ask more and choose by meaning.)")
    return msg("assistant", concl, "plan", n_items=len(p.items))


def results_message(s, use_llm_model=None) -> dict:
    """Posted after a run: what the table shows, and what could come next."""
    nexts = [NEXT_DISCOVER, NEXT_INTERPRET]
    if use_llm_model is not None:
        try:
            m = llm_turn(s, use_llm_model, "(The analysis has finished. Explain the results table briefly and "
                         "suggest what to do next.)")
            if m["kind"] == "text":
                m["options"] = (m.get("options") or []) + [x for x in nexts if x not in (m.get("options") or [])]
            return m
        except Exception as e:      # fall back to the template, but say so
            note = f" (The language model failed: {e}; this summary is from the fixed template.)"
        else:
            note = ""
    else:
        note = ""
    labels = [l for l in s.ctx.label_names if l in set(s.results["label"])]
    i = template_interpretation(s.results, labels)
    lines = [f"**{n.label}**: {n.text}" for n in i.labels]
    return msg("assistant", "The analysis has finished." + note + "\n\n" + "\n".join(lines)
               + (f"\n\n{i.agreement}" if i.agreement else ""), "results", options=nexts)


def chat_model(s, kind: str = "auto"):
    m = make_planner(kind, s.planner_client)
    return None if m.name == "heuristic" else m
