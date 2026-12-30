"""Stage 5: the agent proposes a plan (which knowledge items to score), the user approves it (checkpoint).

What the agent may see: the user's goal text, the label names and their cell counts, and the knowledge base through
three read-only tools (``list_categories``, ``search_items``, ``get_item``). It never sees expression values, the
``gt_*`` columns or ``.uns`` (those are for tests only). It cannot run anything: a plan only becomes a selection when
the user approves it (``Session.do("approve_plan", actor="user", ...)``).

Every item in a plan is rebuilt from the knowledge base by its id, so term names, libraries and genes always come
from the files, never from the model; ids the model makes up are dropped and reported in ``plan.notes``.

Two planners:
* ``HeuristicPlanner`` (no API key): keyword matching of the goal against item names, plus one cell-marker set per
  label name. Deterministic.
* ``GeminiPlanner`` (``GEMINI_API_KEY`` set; free key from Google AI Studio): Gemini calls the same tools through
  the REST API (no extra package) and finishes with ``propose_plan``.
* ``ClaudePlanner`` (``ANTHROPIC_API_KEY`` set and the ``anthropic`` package installed): same, with Claude.
"""
from __future__ import annotations

import json
import os
import re
from typing import Literal

from pydantic import BaseModel, Field

from .knowledge import CATEGORY_LABEL, MIN_PRESENT, KnowledgeBase

DEFAULT_MODEL = os.environ.get("KDASH_MODEL", "claude-sonnet-5-5")
STOP = set("""a an and are as at be between by can cell cells compare data do does for from how in into is it its
labels label my of on or our show the their them these this those to type types vs versus we what which with within
would there any all role roles involved study look looking find check score scoring dataset sample samples""".split())


class PlanItem(BaseModel):
    item_id: str
    category: str
    library: str
    term: str
    n_genes: int
    n_present: int
    usable: bool
    reason: str


class Plan(BaseModel):
    goal: str
    planner: Literal["heuristic", "claude", "gemini"]
    items: list[PlanItem] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    model: str | None = None


# ---------------------------------------------------------------------------------------------- tools
class Tools:
    """The only window the agent has on the data: knowledge items and label names. Read-only."""

    def __init__(self, kb: KnowledgeBase, universe: set[str], labels: dict[str, int], min_present: int = MIN_PRESENT):
        self.kb, self.universe, self.labels, self.min_present = kb, universe, labels, min_present

    def _usable(self, it) -> tuple[int, bool]:
        if it.category == "lr":
            ok = all(g in self.universe for g in it.genes)
            return (len(it.genes) if ok else 0), ok
        n = len(it.present(self.universe))
        return n, n >= self.min_present

    def list_categories(self) -> list[dict]:
        cats = {}
        for it in self.kb.items.values():
            cats[it.category] = cats.get(it.category, 0) + 1
        return [{"category": c, "label": CATEGORY_LABEL.get(c, c), "n_items": n} for c, n in sorted(cats.items())]

    def search_items(self, query: str, category: str | None = None, top: int = 20) -> list[dict]:
        out = []
        for h in self.kb.search(query, category or None, self.universe, top=max(top * 5, 50)):
            n, ok = self._usable(self.kb.get(h["item_id"]))
            out.append({**h, "n_present": n, "usable": ok})
        out.sort(key=lambda h: (not h["usable"],))      # stable: keep relevance order, usable first
        return out[:top]

    def get_item(self, item_id: str) -> dict:
        it = self.kb.get(item_id)
        n, ok = self._usable(it)
        pres = it.present(self.universe)
        return {"item_id": it.item_id, "category": it.category, "library": it.library, "term": it.term,
                "n_genes": len(it.genes), "n_present": n, "usable": ok, "genes_in_data": pres[:50],
                "genes_missing": [g for g in it.genes if g not in self.universe][:50]}

    def label_names(self) -> dict[str, int]:
        return dict(self.labels)

    def plan_item(self, item_id: str, reason: str) -> PlanItem:
        it = self.kb.get(item_id)                      # KeyError for an invented id
        n, ok = self._usable(it)
        return PlanItem(item_id=it.item_id, category=it.category, library=it.library, term=it.term,
                        n_genes=len(it.genes), n_present=n, usable=ok, reason=reason.strip()[:300])


# ---------------------------------------------------------------------------------------------- heuristic
def gene_tokens(goal: str) -> list[str]:
    return [t for t in re.findall(r"\b[A-Z][A-Z0-9\-]*\d[A-Z0-9\-]*\b|\b[A-Z]{3,}\d*\b", goal)]


def keywords(goal: str) -> list[str]:
    """Words of the goal, lower case, stop words dropped, long words cut to a stem (microglial -> microgl).
    Gene-like tokens (upper case with a digit, e.g. TREM2, SPI1) are kept whole."""
    out = []
    for raw in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", goal):
        w = raw.lower()
        if w in STOP or len(w) < 3:
            continue
        if re.fullmatch(r"[A-Z][A-Z0-9\-]*\d[A-Z0-9\-]*|[A-Z]{3,}\d*", raw):
            stem = w
        else:
            stem = w[:7] if len(w) > 7 else (w[:-1] if w.endswith("s") and len(w) > 4 else w)
        if stem not in out:
            out.append(stem)
    return out


class HeuristicPlanner:
    name = "heuristic"

    def plan(self, tools: Tools, goal: str, categories: list[str], per_category: int = 3,
             markers_per_label: bool = True, feedback: list[str] | None = None) -> Plan:
        import math
        kws = keywords(goal)
        genes = gene_tokens(goal)
        if genes and "lr" not in categories and tools.kb.lr:
            categories = list(categories) + ["lr"]          # gene names in the goal: look for their LR pairs too
        notes = [f"Heuristic planner (no API key): matched the words {', '.join(kws) or '(none)'} against item "
                 f"names (rare words count more); up to {per_category} usable items per category."]
        # rarer words weigh more (a word in 5 item names beats one in 500)
        n_match = {kw: max(1, len(tools.kb.search(kw, None, None, top=100000))) for kw in kws}
        weight = {kw: 1.0 / math.log(2 + n_match[kw]) for kw in kws}
        chosen: dict[str, PlanItem] = {}
        for cat in categories:
            hits: dict[str, tuple[set, dict]] = {}
            for kw in kws:
                for h in tools.search_items(kw, cat, top=300):
                    if h["usable"]:
                        hits.setdefault(h["item_id"], (set(), h))[0].add(kw)
            ranked = sorted(hits.values(), key=lambda x: (-round(sum(weight[k] for k in x[0]), 6),
                                                          -x[1]["n_present"], x[1]["term"]))
            for words, h in ranked[:per_category]:
                chosen.setdefault(h["item_id"], tools.plan_item(
                    h["item_id"], f"name matches '{', '.join(sorted(words))}'; {h['n_present']}/{h['n_genes']} "
                                  f"genes in the dataset"))
            if not ranked and kws:
                notes.append(f"{CATEGORY_LABEL.get(cat, cat)}: no usable item matches these words.")
        if markers_per_label and "cell_marker" in categories:
            cands: dict[str, list[dict]] = {}
            for lab in tools.label_names():
                stem = keywords(lab)
                cands[lab] = [h for h in tools.search_items(stem[0], "cell_marker", top=100) if h["usable"]] \
                    if stem else []
            # tissue context shared by the labels (e.g. 'brain'): a word found in the candidates of many labels
            ctx_words: dict[str, int] = {}
            for lab, cs in cands.items():
                for w in {w for h in cs for w in h["term"].lower().split()}:
                    ctx_words[w] = ctx_words.get(w, 0) + 1
            for lab, cs in cands.items():
                if not cs:
                    notes.append(f"No cell-marker set name matches the label '{lab}' (search it by hand if it is "
                                 f"an abbreviation).")
                    continue
                stem = keywords(lab)[0]
                ctx = lambda h: max([ctx_words.get(w, 0) for w in h["term"].lower().split()
                                     if not w.startswith(stem) and w not in ("cell", "human", "mouse")] or [0])
                cs = sorted(cs, key=lambda h: (not h["term"].lower().startswith(stem), -ctx(h),
                                               "human" not in h["term"].lower(), len(h["term"].split()),
                                               -h["n_present"], h["term"]))
                h = cs[0]
                chosen.setdefault(h["item_id"], tools.plan_item(
                    h["item_id"], f"marker set for the label '{lab}' (name matches '{stem}'); "
                                  f"{h['n_present']}/{h['n_genes']} genes in the dataset"))
        if not chosen:
            notes.append("Nothing matched. Rephrase the goal with words that appear in term names "
                         "(e.g. 'microglia', 'phagocytosis', 'synapse') or search manually.")
        return Plan(goal=goal, planner="heuristic", items=list(chosen.values()), notes=notes)


# ---------------------------------------------------------------------------------------------- Claude
SYSTEM = """You plan a knowledge-guided analysis of single-cell RNA-seq labels (cell types or clusters).
The user states a goal. Using ONLY the tools, choose knowledge items (gene sets, TF regulons, ligand-receptor pairs)
that would test or illuminate the goal. Each item is later scored separately in every label (one-vs-rest AUROC
against a competitive null). Rules:
- Use only item_ids returned by the tools; never invent terms or genes.
- Prefer items with usable=true (enough genes in the dataset).
- Cover the relevant categories; include cell-marker sets that check the identity of the labels involved.
- Keep the plan focused (typically 5-25 items) and give a one-sentence reason per item.
- You cannot see expression data; do not claim results.
Finish by calling propose_plan exactly once."""

TOOL_SPECS = [
    {"name": "list_categories", "description": "Knowledge categories and how many items each has.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "search_items", "description": "Search knowledge items by words in their name (all words must match; "
     "for ligand-receptor pairs also gene names). Returns item_id, term, library, n_genes, n_present (genes in the "
     "dataset) and usable.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"},
                                                       "category": {"type": "string"},
                                                       "top": {"type": "integer", "default": 20}},
                      "required": ["query"]}},
    {"name": "get_item", "description": "One item with its genes present and missing in the dataset.",
     "input_schema": {"type": "object", "properties": {"item_id": {"type": "string"}}, "required": ["item_id"]}},
    {"name": "propose_plan", "description": "Submit the plan for the user's approval.",
     "input_schema": {"type": "object", "properties": {
         "items": {"type": "array", "items": {"type": "object", "properties": {
             "item_id": {"type": "string"}, "reason": {"type": "string"}}, "required": ["item_id", "reason"]}},
         "notes": {"type": "array", "items": {"type": "string"}}}, "required": ["items"]}},
]


BUDGET_NOTE = ("\n\nYou have at most {n} rounds of tool calls (several searches can go in one round). "
               "Search efficiently, then call {final}.")


def run_tool(tools: Tools, name: str, args: dict) -> object:
    try:
        if name == "list_categories":
            return tools.list_categories()
        if name == "search_items":
            return tools.search_items(str(args["query"]), args.get("category") or None, int(args.get("top", 20)))
        if name == "get_item":
            return tools.get_item(str(args["item_id"]))
        return {"error": f"unknown tool {name}"}
    except KeyError as e:
        return {"error": f"not found: {e}"}


def build_plan(tools: Tools, goal: str, spec: dict, planner: str, model: str | None) -> Plan:
    """Rebuild every proposed item from the knowledge base; ids that are not there are dropped and reported."""
    items, notes, bad = [], [str(n) for n in (spec.get("notes") or [])][:10], []
    for x in spec.get("items") or []:
        try:
            pi = tools.plan_item(str(x["item_id"]), str(x.get("reason", "")))
        except KeyError:
            bad.append(str(x.get("item_id")))
            continue
        if pi.item_id not in {i.item_id for i in items}:
            items.append(pi)
    if bad:
        notes.append(f"Dropped {len(bad)} item id(s) that are not in the knowledge base: {', '.join(bad[:10])}")
    return Plan(goal=goal, planner=planner, items=items, notes=notes, model=model)


def first_message(tools: Tools, goal: str, categories: list[str], per_category: int,
                  feedback: list[str] | None = None) -> str:
    fb = ("\nThe user's earlier feedback (take it into account):\n- " + "\n- ".join(feedback)) if feedback else ""
    return (f"Goal: {goal}\nLabels (cells): {json.dumps(tools.label_names())}\nCategories to consider: {categories}\n"
            f"About {per_category} items per category is a good size.{fb}")


def gemini_key() -> str | None:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def llm_available() -> str | None:
    """Which language model the 'auto' planner will use: 'gemini', 'claude' or None (keyword planner)."""
    if gemini_key():
        return "gemini"
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            import anthropic  # noqa: F401
            return "claude"
        except ImportError:
            return None
    return None


class ClaudePlanner:
    name = "claude"

    def __init__(self, client=None, model: str = DEFAULT_MODEL, max_turns: int = 8):
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        self.client, self.model, self.max_turns = client, model, max_turns

    def converse(self, tools: Tools, system: str, first_text: str, specs: list[dict], final,
                 dispatch=None, history: list[dict] | None = None) -> dict:
        """Tool-using conversation; returns the arguments of the final tool call (its name in '_tool').
        `final` is one tool name or a tuple of names; `history` = earlier [{'role': 'user'|'assistant', 'text'}]."""
        finals = (final,) if isinstance(final, str) else tuple(final)
        dispatch = dispatch or (lambda n, a: run_tool(tools, n, a))
        messages = [{"role": m["role"], "content": m["text"]} for m in (history or []) if m.get("text")]
        messages.append({"role": "user", "content": first_text + BUDGET_NOTE.format(n=self.max_turns - 1,
                                                                                      final=" or ".join(finals))})
        for turn in range(self.max_turns):
            extra = {}
            if turn == self.max_turns - 1:
                extra = {"tool_choice": {"type": "tool", "name": finals[0]} if len(finals) == 1 else {"type": "any"}}
            r = self.client.messages.create(model=self.model, max_tokens=6000, system=system, tools=specs,
                                            messages=messages, **extra)
            messages.append({"role": "assistant", "content": r.content})
            uses = [b for b in r.content if getattr(b, "type", None) == "tool_use"]
            if not uses:
                raise RuntimeError(f"the model stopped without calling {final}")
            results = []
            for u in uses:
                if u.name in finals:
                    return {**dict(u.input), "_tool": u.name}
                out = dispatch(u.name, u.input)
                results.append({"type": "tool_result", "tool_use_id": u.id, "content": json.dumps(out)[:20000]})
            messages.append({"role": "user", "content": results})
        raise RuntimeError(f"no answer after {self.max_turns} turns")

    def plan(self, tools: Tools, goal: str, categories: list[str], per_category: int = 3,
             markers_per_label: bool = True, feedback: list[str] | None = None) -> Plan:
        spec = self.converse(tools, SYSTEM, first_message(tools, goal, categories, per_category, feedback),
                             TOOL_SPECS, "propose_plan")
        return build_plan(tools, goal, spec, "claude", self.model)


# ---------------------------------------------------------------------------------------------- Gemini (REST)
GEMINI_MODELS = [m for m in [os.environ.get("KDASH_GEMINI_MODEL")] if m] + \
    ["gemini-3.5-flash", "gemini-3.1-flash-lite", "gemini-3-flash-preview", "gemini-2.5-flash", "gemini-2.5-flash-lite"]
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def _gemini_schema(sch: dict) -> dict | None:
    """Gemini takes an OpenAPI subset: drop 'default', and an object with no properties has no schema at all."""
    if sch.get("type") == "object" and not sch.get("properties"):
        return None
    out = {k: v for k, v in sch.items() if k != "default"}
    if "properties" in out:
        out["properties"] = {k: _gemini_schema(v) or {"type": "object"} for k, v in out["properties"].items()}
    if "items" in out:
        out["items"] = _gemini_schema(out["items"])
    return out


def _http_post(url: str, payload: dict, key: str, timeout: int = 180) -> dict:
    import socket
    import urllib.error
    import urllib.request
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:600]
        raise GeminiHTTPError(e.code, body) from None
    except (TimeoutError, socket.timeout) as e:          # slow answer: retried by the caller
        raise GeminiHTTPError(408, f"no answer within {timeout} s ({e})") from None
    except urllib.error.URLError as e:                   # no connection
        raise GeminiHTTPError(0, f"cannot reach Google ({e.reason}); check the internet connection") from None


class GeminiHTTPError(RuntimeError):
    def __init__(self, code: int, body: str):
        super().__init__(f"Gemini API error {code}: {body}")
        self.code = code
        self.body = body

    @property
    def retry_after(self) -> float | None:
        """Seconds Google asks us to wait ('Please retry in 24.03s'), if it says so."""
        m = re.search(r"retry in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", self.body)
        if not m:
            return None
        return int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + float(m.group(3))

    @property
    def daily_quota(self) -> bool:
        """429 because the free daily quota of this model is used up (waiting a minute will not help)."""
        b = self.body.lower()
        return self.code == 429 and ("per day" in b or "perday" in b or re.search(r"retry in \d+h", b) is not None)


import time as _time

_PACE = {"last": -1e9, "gap": 0.0}     # shared by all Gemini calls of this process


class GeminiPlanner:
    name = "gemini"

    def __init__(self, key: str | None = None, post=None, models: list[str] | None = None, max_turns: int = 8,
                 wait=None):
        self.key = key or gemini_key()
        if not self.key:
            raise RuntimeError("set GEMINI_API_KEY (free key from Google AI Studio)")
        self.post, self.models, self.max_turns = post or _http_post, models or GEMINI_MODELS, max_turns
        self.wait = wait or __import__("time").sleep
        self.model = self.models[0]
        self.exhausted: list[str] = []

    @staticmethod
    def _decls(specs: list[dict]) -> list[dict]:
        decls = []
        for t in specs:
            d = {"name": t["name"], "description": t["description"]}
            sch = _gemini_schema(t["input_schema"])
            if sch:
                d["parameters"] = sch
            decls.append(d)
        return [{"functionDeclarations": decls}]

    def _call(self, contents: list, system: str = SYSTEM, specs: list[dict] | None = None,
              only: list[str] | None = None) -> dict:
        fc = {"mode": "ANY"}
        if only:
            fc["allowedFunctionNames"] = list(only)
        payload = {"systemInstruction": {"parts": [{"text": system}]}, "contents": contents,
                   "tools": self._decls(specs or TOOL_SPECS), "toolConfig": {"functionCallingConfig": fc}}
        tries = 0
        while True:
            gap = _PACE["gap"] - (_time.monotonic() - _PACE["last"])
            if gap > 0:                        # free tier: a few requests per minute, keep a distance once warned
                self.wait(gap)
            _PACE["last"] = _time.monotonic()
            try:
                return self.post(GEMINI_URL.format(model=self.model), payload, self.key)
            except GeminiHTTPError as e:
                if e.code == 429 and not e.daily_quota and tries < 4:      # per-minute limit: wait as asked
                    tries += 1
                    _PACE["gap"] = 13.0
                    self.wait(min(90.0, (e.retry_after or 20.0) + 2.0))
                    continue
                # model retired, or its free daily quota is used up: each model has its own quota, try the next one
                if (e.code == 404 or e.daily_quota) and self.model != self.models[-1]:
                    self.exhausted.append(self.model)
                    self.model = self.models[self.models.index(self.model) + 1]
                    tries = 0
                    continue
                if e.daily_quota:
                    raise RuntimeError("The free daily Gemini quota is used up for every model tried ("
                                       + ", ".join(self.exhausted + [self.model]) + "). It resets after about a day; "
                                       "until then the keyword planner and the template work without a key.") from None
                if e.code in (408, 429, 500, 502, 503, 504) and tries < 2:  # slow / busy / free-tier limit
                    tries += 1
                    self.wait(10 * tries)
                    continue
                if e.code in (408, 500, 502, 503, 504) and self.model != self.models[-1]:   # still busy: next model
                    self.exhausted.append(self.model)
                    self.model = self.models[self.models.index(self.model) + 1]
                    tries = 0
                    continue
                if e.code in (500, 502, 503, 504):
                    raise RuntimeError("Google's Gemini servers are busy for every model tried ("
                                       + ", ".join(self.exhausted + [self.model]) + "). This is on Google's side and "
                                       "usually passes: try again in a few minutes.") from None
                if e.code == 408:
                    raise RuntimeError("Gemini did not answer in time, 5 tries. Google may be busy: try again in a "
                                       "few minutes, or set KDASH_GEMINI_MODEL=gemini-3.1-flash-lite (faster).") from None
                raise

    def converse(self, tools: Tools, system: str, first_text: str, specs: list[dict], final,
                 dispatch=None, history: list[dict] | None = None) -> dict:
        """Tool-using conversation; returns the arguments of the final function call (its name in '_tool')."""
        finals = (final,) if isinstance(final, str) else tuple(final)
        dispatch = dispatch or (lambda n, a: run_tool(tools, n, a))
        contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["text"]}]}
                    for m in (history or []) if m.get("text")]
        contents.append({"role": "user", "parts": [{"text": first_text + BUDGET_NOTE.format(
            n=self.max_turns - 1, final=" or ".join(finals))}]})
        for turn in range(self.max_turns):
            last = turn == self.max_turns - 1          # last turn: only the final function is allowed
            if last:
                contents.append({"role": "user", "parts": [{"text": f"No more searches: call {' or '.join(finals)} "
                                                                    "now with what you have."}]})
            r = self._call(contents, system, specs, only=list(finals) if last else None)
            cands = r.get("candidates") or []
            if not cands:
                raise RuntimeError(f"Gemini returned no answer: {json.dumps(r)[:300]}")
            parts = (cands[0].get("content") or {}).get("parts") or []
            contents.append({"role": "model", "parts": parts})       # returned unchanged (keeps thought signatures)
            calls = [p["functionCall"] for p in parts if "functionCall" in p]
            if not calls:
                raise RuntimeError(f"Gemini stopped without calling {final}")
            replies = []
            for c in calls:
                args = c.get("args") or {}
                if c["name"] in finals:
                    return {**dict(args), "_tool": c["name"]}
                out = dispatch(c["name"], args)
                replies.append({"functionResponse": {"name": c["name"], "response": {"result": out}}})
            contents.append({"role": "user", "parts": replies})
        raise RuntimeError(f"no answer after {self.max_turns} turns")

    def plan(self, tools: Tools, goal: str, categories: list[str], per_category: int = 3,
             markers_per_label: bool = True, feedback: list[str] | None = None) -> Plan:
        spec = self.converse(tools, SYSTEM, first_message(tools, goal, categories, per_category, feedback),
                             TOOL_SPECS, "propose_plan")
        return build_plan(tools, goal, spec, "gemini", self.model)


def make_planner(kind: str = "auto", client=None):
    if kind == "auto":
        kind = llm_available() or ("claude" if client is not None else "heuristic")
    if kind == "heuristic":
        return HeuristicPlanner()
    if kind == "gemini":
        return GeminiPlanner(post=client) if client is not None else GeminiPlanner()
    return ClaudePlanner(client=client)
