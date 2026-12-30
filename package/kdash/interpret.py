"""Stage 7: the agent interprets the results per label, the user gives feedback, the agent revises.

The agent receives the RESULTS TABLE only (numbers per item x label: AUROC, effect, null FDR, star, where the item
came from), the user's goal and the user's feedback; never expression values, gt_* or .uns.

Every statement the agent makes about an item must come with a *claim* (item, label, AUROC, star). All claims and
every "AUROC x" written in the text are checked against the table; a wrong number is replaced by the table's value
and reported, a claim of significance that the table does not show is reported, unknown items are dropped. The
checks are shown next to the text ("checked against the table: n claims, k problems").

Next items the agent proposes go through the same knowledge-base check as a plan, and to the same checkpoint.
Without an API key a fixed-template interpreter writes the text from the table (it cannot read feedback).
"""
from __future__ import annotations

import datetime as _dt
import re
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from .agent import TOOL_SPECS, PlanItem, Tools
from .stats import AUROC_HI, AUROC_LO

TOL = 0.006          # numbers may be rounded to 2 decimals
AUROC_RX = re.compile(r"AUROC\s*(?:of|=|:|was|is)?\s*(\d?\.\d+|1(?:\.0+)?)\b")


def _key(term: str) -> str:
    """The part of a term name a text is likely to repeat: GO id if there is one, else the name."""
    m = re.search(r"\(GO:\d+\)", term)
    return (m.group(0)[1:-1] if m else term).lower()


class Claim(BaseModel):
    item_id: str
    label: str
    auroc: float
    star: bool
    term: str = ""
    ok: bool = True
    problem: str = ""


class LabelNote(BaseModel):
    label: str
    text: str
    claims: list[Claim] = Field(default_factory=list)


class Interpretation(BaseModel):
    interpreter: Literal["template", "claude", "gemini"]
    model: str | None = None
    created: str
    overall: str = ""
    agreement: str = ""
    labels: list[LabelNote] = Field(default_factory=list)
    next_items: list[PlanItem] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)       # what the checks against the table found
    n_claims: int = 0
    feedback_used: list[str] = Field(default_factory=list)


def results_for_agent(df: pd.DataFrame, max_rows: int = 400) -> pd.DataFrame:
    """The numbers the agent sees: one row per item x label, rounded; starred rows first."""
    cols = ["item_id", "term", "category", "origin", "label", "auroc", "effect", "fdr_null", "star"]
    d = df.assign(origin=df["origin"] if "origin" in df else "user",
                  drivers=df["drivers"] if "drivers" in df else "")[cols + ["drivers"]].copy()
    d["auroc"], d["effect"] = d["auroc"].round(3), d["effect"].round(3)
    d["fdr_null"] = d["fdr_null"].map(lambda x: float(f"{x:.2g}"))
    d["dev"] = (d["auroc"] - 0.5).abs()
    d = d.sort_values(["star", "dev"], ascending=[False, False]).head(max_rows).drop(columns="dev")
    return d.reset_index(drop=True)


# ---------------------------------------------------------------------------------------------- checks
def check(interp: Interpretation, df: pd.DataFrame, tools: Tools | None = None,
          next_spec: list[dict] | None = None) -> Interpretation:
    tab = df.set_index(["item_id", "label"])
    issues, n = [], 0
    for note in interp.labels:
        kept = []
        for c in note.claims:
            n += 1
            if (c.item_id, c.label) not in tab.index:
                issues.append(f"{c.label}: '{c.item_id}' is not in the results table (claim dropped).")
                continue
            r = tab.loc[(c.item_id, c.label)]
            c.term = str(r["term"])
            if abs(c.auroc - float(r["auroc"])) > TOL:
                c.ok, c.problem = False, f"AUROC written {c.auroc:.3f}, table {float(r['auroc']):.3f}"
                issues.append(f"{c.label} · {c.term}: {c.problem} (corrected).")
                c.auroc = float(r["auroc"])
            if c.star and not bool(r["star"]):
                c.ok, c.problem = False, (c.problem + "; " if c.problem else "") + "called significant, the table is not"
                issues.append(f"{c.label} · {c.term}: called significant but the table has no star.")
                c.star = False
            kept.append(c)
        note.claims = kept
        # every 'AUROC x' in the text must exist in this label's rows; the item it belongs to becomes a claim too
        # (models often write the numbers in the text and leave the claims list empty)
        lab_rows = df[df["label"] == note.label]
        have = {(c.item_id, round(c.auroc, 3)) for c in note.claims}
        for m in AUROC_RX.finditer(note.text):
            v = float(m.group(1))
            near = lab_rows[(lab_rows["auroc"] - v).abs() <= TOL]
            if near.empty:
                issues.append(f"{note.label}: the text says AUROC {m.group(1)}, no row of this label has it.")
                continue
            if len(near) > 1:                                   # several rows with this value: use the name
                before = note.text[max(0, m.start() - 220): m.start()].lower()
                hit = [r for _, r in near.iterrows()
                       if _key(r["term"]) in before or r["item_id"].lower() in before]
                near = pd.DataFrame(hit) if hit else near.iloc[:0]
                if len(near) != 1:
                    continue
            r = near.iloc[0]
            after = note.text[m.end(): m.end() + 30]
            st = re.match(r"\s*,\s*star\s*=\s*(true|false)", after, re.I)
            claimed_star = bool(r["star"]) if st is None else st.group(1).lower() == "true"
            n += 1
            c = Claim(item_id=r["item_id"], label=note.label, auroc=float(r["auroc"]), star=bool(r["star"]),
                      term=str(r["term"]))
            if claimed_star and not bool(r["star"]):
                c.ok, c.problem = False, "called significant, the table is not"
                issues.append(f"{note.label} · {c.term}: called significant but the table has no star.")
            if (c.item_id, round(c.auroc, 3)) not in have:
                note.claims.append(c)
                have.add((c.item_id, round(c.auroc, 3)))
        if re.search(r"\bsignifican", note.text, re.I) and not any(c.star for c in note.claims):
            issues.append(f"{note.label}: the text speaks of significance but none of its claims is starred.")
    interp.n_claims = n
    if tools is not None and next_spec:
        items, bad = [], []
        for x in next_spec:
            try:
                pi = tools.plan_item(str(x["item_id"]), str(x.get("reason", "")))
                if pi.item_id not in {i.item_id for i in items}:
                    items.append(pi)
            except KeyError:
                bad.append(str(x.get("item_id")))
        interp.next_items = items
        if bad:
            issues.append(f"Dropped {len(bad)} proposed next item(s) not in the knowledge base: {', '.join(bad[:8])}")
    interp.issues = issues
    return interp


# ---------------------------------------------------------------------------------------------- template
def driver_genes(text: str, k: int = 3) -> list[str]:
    """Gene names from a 'drivers' cell ("TREM2 +0.85 · TYROBP +0.62"), without the numbers."""
    return [x.strip().split(" ")[0] for x in str(text or "").split("·") if x.strip()][:k]


def _fmt(r) -> str:
    g = driver_genes(r.get("drivers", ""))
    return f"{r['term']} (AUROC {r['auroc']:.2f}" + (f"; driven by {', '.join(g)}" if g else "") + ")"


def template_interpretation(df: pd.DataFrame, labels: list[str], feedback: list[str] | None = None) -> Interpretation:
    d = results_for_agent(df, max_rows=100000)
    notes = []
    for lab in labels:
        g = d[d["label"] == lab]
        up = (g[g["star"] & (g["auroc"] >= AUROC_HI)].sort_values("auroc", ascending=False)
              .groupby("category", sort=False).head(1).head(4))          # the best of each category, up to 4
        dn = g[g["star"] & (g["auroc"] <= AUROC_LO)].sort_values("auroc").head(2)
        parts = []
        if len(up):
            parts.append("Higher than in the other labels: " + "; ".join(_fmt(r) for _, r in up.iterrows()) + ".")
        if len(dn):
            parts.append("Lower: " + "; ".join(_fmt(r) for _, r in dn.iterrows()) + ".")
        if not parts:
            parts.append("No selected item passes the star rule (null FDR < 0.05 and AUROC ≥ 0.6 or ≤ 0.4) here.")
        claims = [Claim(item_id=r["item_id"], label=lab, auroc=float(r["auroc"]), star=True, term=r["term"])
                  for _, r in pd.concat([up, dn]).iterrows()]
        notes.append(LabelNote(label=lab, text=" ".join(parts), claims=claims))
    star_items = set(d.loc[d["star"], "item_id"])
    agree = []
    for origin, name in [("agent plan", "Proposed"), ("data suggests", "Data-driven"), ("user", "Added manually")]:
        ids = set(d.loc[d["origin"] == origin, "item_id"])
        if ids:
            agree.append(f"{name}: {len(ids & star_items)} of {len(ids)} items with a star.")
    fb = ["Feedback recorded; the template interpreter cannot read it (needs a language model)."] if feedback else []
    interp = Interpretation(interpreter="template", created=_now(), labels=notes, agreement=" ".join(agree),
                            overall="Written from the results table by a fixed template (no language model).",
                            feedback_used=list(feedback or []))
    interp = check(interp, d)
    interp.issues = fb + interp.issues
    return interp


# ---------------------------------------------------------------------------------------------- language model
INTERPRET_SYSTEM = """You interpret a knowledge-guided analysis of single-cell RNA-seq labels (cell types or clusters).
You receive ONLY a results table: for each knowledge item and label, the one-vs-rest AUROC (0.5 = no difference,
> 0.5 higher in that label), the effect, the competitive-null FDR, and star = (FDR < 0.05 and AUROC >= 0.6 or <= 0.4).
'origin' says who chose the item: 'agent plan' (your earlier plan), 'data suggests' (found by screening the data)
or 'user'. Rules:
- For each label write 1-3 plain sentences on what the table shows, citing AUROC values exactly as in the table.
- Every item you mention must also be listed in that label's claims (item_id, label, auroc, star copied from the
  table). Do not leave claims empty when the text mentions items.
- 'drivers' lists the genes of the item that move its score most in that label (mean expression in the label minus
  the rest; (−) = repressed target). Name the genes behind a result, but ONLY genes from that row's 'drivers'.
- Never call something significant unless star is true. Say plainly when nothing is starred.
- Say where the items of the plan agree or disagree with the data.
- Propose up to 5 next items to look at, found with search_items (use only returned item_ids), with a reason.
- Take the user's feedback into account and say how you used it.
Finish by calling submit_interpretation exactly once."""

INTERPRET_SPECS = [s for s in TOOL_SPECS if s["name"] in ("list_categories", "search_items", "get_item")] + [
    {"name": "submit_interpretation", "description": "Submit the interpretation.",
     "input_schema": {"type": "object", "properties": {
         "overall": {"type": "string"},
         "agreement": {"type": "string"},
         "labels": {"type": "array", "items": {"type": "object", "properties": {
             "label": {"type": "string"}, "text": {"type": "string"},
             "claims": {"type": "array", "items": {"type": "object", "properties": {
                 "item_id": {"type": "string"}, "label": {"type": "string"}, "auroc": {"type": "number"},
                 "star": {"type": "boolean"}}, "required": ["item_id", "label", "auroc", "star"]}}},
             "required": ["label", "text", "claims"]}},
         "next_items": {"type": "array", "items": {"type": "object", "properties": {
             "item_id": {"type": "string"}, "reason": {"type": "string"}}, "required": ["item_id", "reason"]}},
         "feedback_used": {"type": "string"}},
         "required": ["overall", "labels"]}},
]


def llm_interpretation(model, tools: Tools, df: pd.DataFrame, labels: list[str], goal: str = "",
                       feedback: list[str] | None = None) -> Interpretation:
    tab = results_for_agent(df)
    text = (f"User's goal: {goal or '(none given)'}\nLabels: {labels}\n"
            + (("User's feedback so far:\n- " + "\n- ".join(feedback) + "\n") if feedback else "")
            + "Results table (CSV):\n" + tab.to_csv(index=False))
    spec = model.converse(tools, INTERPRET_SYSTEM, text, INTERPRET_SPECS, "submit_interpretation")
    notes = []
    for x in spec.get("labels") or []:
        claims = []
        for c in x.get("claims") or []:
            try:
                claims.append(Claim(item_id=str(c["item_id"]), label=str(c.get("label", x.get("label"))),
                                    auroc=float(c["auroc"]), star=bool(c["star"])))
            except (KeyError, TypeError, ValueError):
                continue
        notes.append(LabelNote(label=str(x.get("label", "")), text=str(x.get("text", ""))[:1500], claims=claims))
    fb_used = str(spec.get("feedback_used") or "")
    interp = Interpretation(interpreter=model.name, model=model.model, created=_now(),
                            overall=str(spec.get("overall", ""))[:2000], agreement=str(spec.get("agreement", ""))[:1500],
                            labels=notes, feedback_used=list(feedback or []) + ([f"(model) {fb_used}"] if fb_used else []))
    return check(interp, df, tools, spec.get("next_items") or [])


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
