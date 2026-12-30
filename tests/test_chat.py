"""Chat front door: questions -> conclusion (plan at the checkpoint) -> results -> next steps."""
import inspect

import pytest

import kdash.agent as agent
import kdash.chat as chat_mod
from kdash.session import Session

from conftest import KB, data_path


@pytest.fixture(autouse=True)
def _no_keys(monkeypatch):
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    agent._PACE.update(last=-1e9, gap=0.0)


def _loaded():
    s = Session()
    s.do("load", data_path=str(data_path()), kb_path=str(KB))
    return s


def test_chat_never_sees_validation_columns():
    src = inspect.getsource(chat_mod)
    assert "planted" not in src and "ctx.X" not in src and "uns[" not in src
    s = _loaded()
    cols = chat_mod.label_columns(s)
    assert cols and not any(c["column"].startswith("gt_") for c in cols)
    assert "gt_" not in chat_mod.context_text(s)


def test_scripted_chat_asks_then_concludes():
    s = _loaded()
    m = s.do("chat", text="I study microglia in Alzheimer's disease")
    assert m["kind"] == "question" and "cell_type" in m["options"]
    m = s.do("chat", text="cell_type")                     # the topic was given in the first message
    assert m["kind"] == "plan" and s.label_col == "cell_type" and s.goal.startswith("I study microglia")
    assert s.plan is not None and len(s.plan.items) >= 5
    assert s.selection == [] and s.results is None                 # checkpoint: nothing selected or run
    s.do("approve_plan", item_ids=[i.item_id for i in s.plan.items])
    s.do("run", n_null=200)
    r = s.do("chat_results", actor="agent")
    assert r["kind"] == "results" and "Microglia" in r["text"] and chat_mod.NEXT_DISCOVER in r["options"]
    roles = [m["role"] for m in s.chat]
    assert roles.count("user") == 2 and roles.count("assistant") == 3


def test_scripted_chat_asks_the_research_question_first():
    s = _loaded()
    m = s.do("chat", text="hi")
    assert m["kind"] == "question" and "What are you researching" in m["text"]
    m = s.do("chat", text="myelination and oligodendrocytes")
    assert m["kind"] == "question" and "column" in m["text"] and s.goal == "myelination and oligodendrocytes"
    m = s.do("chat", text="cell_type")
    assert m["kind"] == "plan" and any("Myelination" in i.term for i in s.plan.items)


class FakeGeminiChat:
    """Turn 1: asks a question. Turn 2: lists columns, sets the label column, searches, proposes a plan."""
    def __init__(self):
        self.turn, self.payloads = 0, []

    def __call__(self, url, payload, key):
        self.payloads.append(payload)
        names = [p.get("functionResponse", {}).get("name") for c in payload["contents"] for p in c["parts"]]
        last_user = payload["contents"][-1]["parts"][0].get("text", "")
        fc = lambda n, a: {"candidates": [{"content": {"role": "model", "parts": [{"functionCall": {"name": n, "args": a}}]}}]}
        if "neurons" in last_user and "synapse" not in last_user:
            return fc("ask_user", {"question": "Which processes matter most?", "options": ["inflammation", "synapse loss"]})
        if "list_label_columns" not in names:
            return fc("list_label_columns", {})
        if "set_label_column" not in names:
            return fc("set_label_column", {"column": "cell_type"})
        if "search_items" not in names:
            return fc("search_items", {"query": "synapse pruning", "category": "go"})
        return fc("propose_plan", {"conclusion": "You care about synapse loss by microglia; I will test pruning.",
                                   "items": [{"item_id": "GO_Biological_Process_2026::Synapse Pruning (GO:0098883)", "reason": "pruning"},
                                             {"item_id": "made::up", "reason": "x"}]})


def test_gemini_chat(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    s = _loaded()
    fake = FakeGeminiChat()
    s.planner_client = fake
    m = s.do("chat", text="I study microglia and neurons in Alzheimer's disease")
    assert m["kind"] == "question" and m["options"] == ["inflammation", "synapse loss"]
    m = s.do("chat", text="synapse loss")
    assert m["kind"] == "plan" and m["text"].startswith("You care about synapse loss")
    assert s.label_col == "cell_type" and [i.term for i in s.plan.items] == ["Synapse Pruning (GO:0098883)"]
    assert any("not in the knowledge base" in n for n in s.plan.notes)
    assert "Not covered by this plan" in m["text"] and "TF regulons" in m["text"]
    first = fake.payloads[0]
    assert "NOT STATED YET" in first["contents"][0]["parts"][0]["text"]
    assert "set_topic" in [d["name"] for d in first["tools"][0]["functionDeclarations"]]
    assert "FIRST find out what the user is researching" in first["systemInstruction"]["parts"][0]["text"]
    hist = fake.payloads[-1]["contents"]
    assert hist[0]["role"] == "user" and any(c["role"] == "model" for c in hist)    # the conversation is sent
    acts = [(r["actor"], r["action"]) for r in s.log]
    assert ("agent", "set_label") in acts and ("agent", "restore_plan") in acts and ("user", "chat") in acts
