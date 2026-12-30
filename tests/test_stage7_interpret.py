"""Stage 7: interpretation checked against the results table; feedback reaches the agent; next items -> checkpoint."""
import inspect
import re

import pytest

import kdash.interpret as interp_mod
from kdash.agent import GeminiHTTPError  # noqa: F401  (same module family)
from kdash.session import Session

from conftest import KB, data_path

GOAL = "microglial activation and phagocytosis in Alzheimer's disease"


@pytest.fixture(scope="module")
def sess():
    s = Session()
    s.do("load", data_path=str(data_path()), kb_path=str(KB))
    s.do("set_label", column="cell_type")
    p = s.do("plan", actor="agent", goal=GOAL, planner="heuristic")
    s.do("approve_plan", item_ids=[i.item_id for i in p.items])
    s.do("run", n_null=200)
    return s


def test_interpreter_sees_only_the_table():
    src = inspect.getsource(interp_mod)
    assert "planted" not in src and ".obs" not in src and "ctx.X" not in src and "uns[" not in src


def test_template_is_grounded(sess):
    i = sess.do("interpret", actor="agent", interpreter="template")
    assert i.interpreter == "template" and i.n_claims > 0 and i.issues == []
    tab = sess.results.set_index(["item_id", "label"])
    for n in i.labels:
        for c in n.claims:
            assert abs(c.auroc - tab.loc[(c.item_id, c.label), "auroc"]) < 0.006 and tab.loc[(c.item_id, c.label), "star"]
        for v in re.findall(r"AUROC (\d\.\d+)", n.text):
            assert any(abs(float(v) - c.auroc) < 0.006 for c in n.claims)
    mic = next(n for n in i.labels if n.label == "Microglia")
    assert "Microglial Cell Activation" in mic.text or "Microglial Cell" in mic.text


class FakeGemini:
    """Interprets with one correct claim, one wrong AUROC, one false star, one invented item; checks the feedback."""
    def __init__(self, sess):
        self.sess, self.prompts = sess, []

    def __call__(self, url, payload, key):
        first = payload["contents"][0]["parts"][0]["text"]
        self.prompts.append(first)
        assert "Results table (CSV)" in first and "auroc" in first
        r = self.sess.results
        good = r[(r["label"] == "Microglia") & r["star"]].sort_values("auroc", ascending=False).iloc[0]
        nostar = r[(r["label"] == "Astrocyte") & ~r["star"]].iloc[0]
        args = {"overall": "Microglia stand out.", "agreement": "Most plan items agree.",
                "labels": [
                    {"label": "Microglia", "text": f"{good['term']} is high (AUROC {good['auroc']:.2f}); "
                                                   f"another item has AUROC 0.42.",
                     "claims": [{"item_id": good["item_id"], "label": "Microglia", "auroc": round(good["auroc"], 2), "star": True},
                                {"item_id": good["item_id"], "label": "Microglia", "auroc": 0.42, "star": True},
                                {"item_id": "GO_Biological_Process_2026::Invented (GO:1)", "label": "Microglia", "auroc": 0.9, "star": True}]},
                    {"label": "Astrocyte", "text": "Significant enrichment of nothing in particular.",
                     "claims": [{"item_id": nostar["item_id"], "label": "Astrocyte", "auroc": float(nostar["auroc"]), "star": True}]}],
                "next_items": [{"item_id": "GO_Biological_Process_2026::Synapse Pruning (GO:0098883)", "reason": "pruning"},
                               {"item_id": "nope::nope", "reason": "x"}],
                "feedback_used": "focused on microglia as asked"}
        return {"candidates": [{"content": {"role": "model", "parts": [
            {"functionCall": {"name": "submit_interpretation", "args": args}}]}}]}


def test_llm_interpretation_is_checked_and_feedback_is_used(sess, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    sess.do("feedback", label="Endothelial", verdict="disagree", text="CEBPB in endothelium looks odd")
    sess.do("feedback", text="focus on microglia and synapses")
    fake = FakeGemini(sess)
    sess.planner_client = fake
    i = sess.do("interpret", actor="agent", interpreter="gemini")
    assert "CEBPB in endothelium looks odd" in fake.prompts[-1] and "focus on microglia" in fake.prompts[-1]
    joined = " | ".join(i.issues)
    assert "AUROC written 0.420" in joined                    # wrong number caught and corrected
    assert "no row of this label has it" in joined            # 'AUROC 0.42' in the text caught
    assert "not in the results table" in joined               # invented item dropped
    assert "called significant but the table has no star" in joined
    assert "speaks of significance" in joined
    assert [x.term for x in i.next_items] == ["Synapse Pruning (GO:0098883)"] and "not in the knowledge base" in joined
    assert sess.plan is not None and [x.item_id for x in sess.plan.items] == [i.next_items[0].item_id]   # checkpoint
    assert any("focused on microglia" in f for f in i.feedback_used)
    acts = [(r["actor"], r["action"]) for r in sess.log]
    assert ("user", "feedback") in acts and ("agent", "interpret") in acts
    sess.planner_client = None


def test_t7_end_to_end_without_key(monkeypatch):
    """T7 with the keyword planner (the real run, with a key, is benchmarks/t7_agent.py)."""
    from kdash.benchmarks_lib import t7_agent
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    s = Session()
    s.do("load", data_path=str(data_path()), kb_path=str(KB))
    s.do("set_label", column="cell_type")
    r = t7_agent(s, planner="heuristic", discover_categories=["go", "pathway"], n_null=200)
    th = r["themes"].set_index("theme")
    print("\n" + r["themes"].to_string(index=False))
    assert th.loc["microglia / DAM", "n_in_plan"] > 0 and th.loc["microglia / DAM", "n_plan_starred"] > 0
    assert th.loc["synapse", "n_in_plan"] + th.loc["synapse", "n_in_data_suggests"] > 0
    assert r["interpretation"].issues == []


def test_claims_are_read_from_the_text():
    """Gemini once wrote all numbers in the text and left the claims empty (real run, 9 Dec 2026)."""
    import pandas as pd
    from kdash.interpret import Interpretation, LabelNote, check
    df = pd.DataFrame([
        ("GO::Microglial Cell Activation (GO:0001774)", "Microglial Cell Activation (GO:0001774)", "Microglia", 0.997, True),
        ("MSigDB::Complement", "Complement", "Microglia", 0.858, False),
        ("DoRothEA::SPI1", "SPI1", "Microglia", 0.922, True),
        ("CM::Astro", "Astrocyte Brain Human", "Microglia", 0.858, True)],
        columns=["item_id", "term", "label", "auroc", "star"])
    text = ("Microglia strongly express activation signatures (GO:0001774, AUROC = 0.997, star = True) and SPI1 "
            "(DoRothEA::SPI1, AUROC = 0.922, star = True). Complement (AUROC = 0.858, star = True) is significant.")
    i = check(Interpretation(interpreter="gemini", created="x", labels=[LabelNote(label="Microglia", text=text)]), df)
    terms = {c.term: c for c in i.labels[0].claims}
    assert set(terms) == {"Microglial Cell Activation (GO:0001774)", "SPI1", "Complement"} and i.n_claims == 3
    assert not terms["Complement"].ok and any("Complement: called significant" in x for x in i.issues)
    assert not any("speaks of significance" in x for x in i.issues)
