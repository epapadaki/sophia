"""Stage 5: the agent proposes a plan; nothing is selected or run until the user approves (checkpoint)."""
import inspect
from types import SimpleNamespace

import pytest

import kdash.agent as agent
from kdash.agent import ClaudePlanner, keywords
from kdash.session import Session

from conftest import KB, data_path


@pytest.fixture(autouse=True)
def _reset_pacing():
    agent._PACE.update(last=-1e9, gap=0.0)
    yield
    agent._PACE.update(last=-1e9, gap=0.0)


@pytest.fixture()
def sess():
    s = Session()
    s.do("load", data_path=str(data_path()), kb_path=str(KB))
    s.do("set_label", column="cell_type")
    return s


def test_agent_never_reads_validation_columns():
    src = inspect.getsource(agent)
    assert "gt_" not in src.replace("``gt_*``", "") and "planted" not in src and ".obs" not in src


def test_keywords():
    assert keywords("Microglial activation in Alzheimer's disease") == ["microgl", "activat", "alzheim", "disease"]
    assert "trem2" in keywords("TREM2 and APOE signalling")


def test_heuristic_plan_is_real_and_relevant(sess):
    p = sess.do("plan", actor="agent", goal="microglial activation and phagocytosis in Alzheimer's disease")
    assert p.planner == "heuristic" and len(p.items) >= 8
    for i in p.items:                                    # every item exists, with the knowledge base's own name
        it = sess.kb.get(i.item_id)
        assert it.term == i.term and it.category == i.category and i.usable
    terms = " ".join(i.term.lower() for i in p.items)
    assert "microglial cell activation" in terms and "alzheimer" in terms and "phagocyt" in terms
    assert {i.category for i in p.items} >= {"cell_marker", "go", "pathway", "disease"}
    # one marker set per label whose name can be matched
    assert any(i.term == "Microglial Cell Brain Human" for i in p.items)


def test_checkpoint(sess):
    assert sess.selection == []
    p = sess.do("plan", actor="agent", goal="myelination")
    assert sess.selection == [] and sess.results is None             # proposing selects and runs nothing
    keep = [i.item_id for i in p.items][:3]
    with pytest.raises(ValueError):
        sess.do("approve_plan", item_ids=keep + ["GO_Biological_Process_2026::Not a real term"])
    sess.do("approve_plan", item_ids=keep)
    assert sess.selection == keep and sess.plan is None
    sess.do("run", n_null=50)
    assert set(sess.results["item_id"]) == set(keep)
    acts = [(r["actor"], r["action"], r["status"]) for r in sess.log]
    assert ("agent", "plan", "ok") in acts and ("user", "approve_plan", "ok") in acts
    rec = next(r for r in sess.log if r["action"] == "approve_plan" and r["status"] == "ok")
    assert len(rec["summary"]["rejected"]) == len(p.items) - 3


def _block(type_, **kw):
    return SimpleNamespace(type=type_, **kw)


class FakeClient:
    """Plays a Claude conversation: search, then propose two real ids and one invented one."""
    def __init__(self):
        self.calls = 0
        self.messages = self

    def create(self, **kw):
        self.calls += 1
        if self.calls == 1:
            return SimpleNamespace(content=[_block("tool_use", id="t1", name="search_items",
                                                   input={"query": "microglial cell activation", "category": "go"})])
        res = kw["messages"][-1]["content"][0]["content"]
        assert "Microglial Cell Activation" in res
        return SimpleNamespace(content=[_block("tool_use", id="t2", name="propose_plan", input={"items": [
            {"item_id": "GO_Biological_Process_2026::Microglial Cell Activation (GO:0001774)", "reason": "goal"},
            {"item_id": "CellMarker_2024::Microglial Cell Brain Human", "reason": "identity"},
            {"item_id": "GO_Biological_Process_2026::Made-up term (GO:9999999)", "reason": "invented"}]})])


def test_claude_planner_drops_invented_items(sess):
    sess.planner_client = FakeClient()
    p = sess.do("plan", actor="agent", goal="microglia", planner="claude")
    assert p.planner == "claude" and [i.term for i in p.items] == ["Microglial Cell Activation (GO:0001774)",
                                                                     "Microglial Cell Brain Human"]
    assert any("not in the knowledge base" in n for n in p.notes)
    assert sess.selection == []


class FakeGemini:
    """Plays a Gemini REST conversation: one search, then propose_plan with one invented id."""
    def __init__(self, fail_first=None):
        self.n, self.fail_first, self.urls = 0, fail_first, []

    def __call__(self, url, payload, key):
        self.urls.append(url)
        assert key == "test-key" and payload["tools"][0]["functionDeclarations"]
        if self.fail_first:
            code, self.fail_first = self.fail_first, None
            raise agent.GeminiHTTPError(code, "x")
        self.n += 1
        if self.n == 1:
            return {"candidates": [{"content": {"role": "model", "parts": [{"functionCall": {
                "name": "search_items", "args": {"query": "myelination", "category": "go"}}, "thoughtSignature": "abc"}]}}]}
        last = payload["contents"][-1]["parts"][0]["functionResponse"]
        assert last["name"] == "search_items" and any("Myelination" in h["term"] for h in last["response"]["result"])
        assert payload["contents"][-2]["parts"][0]["thoughtSignature"] == "abc"     # model turn sent back unchanged
        return {"candidates": [{"content": {"role": "model", "parts": [{"functionCall": {"name": "propose_plan", "args": {
            "items": [{"item_id": "GO_Biological_Process_2026::Myelination (GO:0042552)", "reason": "goal"},
                      {"item_id": "GO_Biological_Process_2026::Invented (GO:1)", "reason": "x"}],
            "notes": ["focus on oligodendrocytes"]}}}]}}]}


def test_gemini_planner(sess, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    assert agent.llm_available() == "gemini"
    fake = FakeGemini(fail_first=404)                    # first model retired -> falls back to the next model
    sess.planner_client = fake
    p = sess.do("plan", actor="agent", goal="myelination", planner="gemini")
    assert p.planner == "gemini" and [i.term for i in p.items] == ["Myelination (GO:0042552)"]
    assert "focus on oligodendrocytes" in p.notes and any("not in the knowledge base" in n for n in p.notes)
    assert fake.urls[0] != fake.urls[1] and p.model in fake.urls[-1]
    assert sess.selection == []


def test_gemini_rate_limit_waits(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    waits = []
    g = agent.GeminiPlanner(post=FakeGemini(fail_first=429), wait=waits.append)
    assert g._call([{"role": "user", "parts": [{"text": "hi"}]}]) and waits[0] == 22.0   # no "retry in": 20 + 2


def test_claude_planner_without_key_falls_back(sess, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert sess.do("plan", actor="agent", goal="synapse").planner == "heuristic"


def test_gemini_timeout_is_retried(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    waits = []
    g = agent.GeminiPlanner(post=FakeGemini(fail_first=408), wait=waits.append)
    assert g._call([{"role": "user", "parts": [{"text": "hi"}]}]) and waits == [10]


def test_gemini_daily_quota_moves_to_next_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    calls = []

    def post(url, payload, key):
        calls.append(url)
        if len(calls) == 1:
            raise agent.GeminiHTTPError(429, "Generate content requests per day limit exceeded. Please retry in 20h1m")
        return {"ok": 1}
    waits = []
    g = agent.GeminiPlanner(post=post, wait=waits.append)
    assert g._call([{"role": "user", "parts": [{"text": "hi"}]}]) == {"ok": 1}
    assert waits == [] and calls[0] != calls[1] and g.exhausted == [agent.GEMINI_MODELS[0]]


def test_gemini_busy_moves_to_next_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    calls = []

    def post(url, payload, key):
        calls.append(url)
        if len(calls) <= 3:
            raise agent.GeminiHTTPError(503, "This model is currently experiencing high demand.")
        return {"ok": 1}
    waits = []
    g = agent.GeminiPlanner(post=post, wait=waits.append)
    assert g._call([{"role": "user", "parts": [{"text": "hi"}]}]) == {"ok": 1}
    assert waits == [10, 20] and len(set(calls[:3])) == 1 and calls[3] != calls[0]


def test_gemini_per_minute_limit_waits_as_asked(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    e = agent.GeminiHTTPError(429, "limit: 5 ... requests per minute ... Please retry in 24.035768858s.")
    assert not e.daily_quota and abs(e.retry_after - 24.04) < 0.01
    assert agent.GeminiHTTPError(429, "per day limit. Please retry in 20h1m40.5s").daily_quota
    n = []

    def post(url, payload, key):
        n.append(url)
        if len(n) == 1:
            raise e
        return {"ok": 1}
    waits = []
    g = agent.GeminiPlanner(post=post, wait=waits.append)
    assert g._call([{"role": "user", "parts": [{"text": "hi"}]}]) == {"ok": 1}
    assert abs(waits[0] - 26.04) < 0.01 and n[0] == n[1] and agent._PACE["gap"] == 13.0


def test_gemini_is_made_to_finish(monkeypatch):
    """A model that only ever searches is forced to call the final function on the last turn."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    seen = []

    def post(url, payload, key):
        fc = payload["toolConfig"]["functionCallingConfig"]
        seen.append(fc.get("allowedFunctionNames"))
        if fc.get("allowedFunctionNames") == ["propose_plan"]:
            return {"candidates": [{"content": {"parts": [{"functionCall": {"name": "propose_plan", "args": {
                "items": [{"item_id": "DoRothEA::SPI1", "reason": "x"}]}}}]}}]}
        return {"candidates": [{"content": {"parts": [{"functionCall": {"name": "search_items",
                                                                        "args": {"query": "microglia"}}}]}}]}
    g = agent.GeminiPlanner(post=post, wait=lambda s: None)
    s = Session()
    s.do("load", data_path=str(data_path()), kb_path=str(KB))
    s.do("set_label", column="cell_type")
    p = g.plan(s.agent_tools(), "microglia", ["tf"])
    assert [i.term for i in p.items] == ["SPI1"] and len(seen) == 8 and seen[-1] == ["propose_plan"]
    assert all(x is None for x in seen[:-1])
