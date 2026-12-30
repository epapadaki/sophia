"""Stage 8: export a session to JSON and re-run it from the log with identical results."""
import json

import numpy as np
import pytest

import kdash.agent as agent
from kdash.provenance import export_session, replay, save_session
from kdash.session import Session

from conftest import KB, data_path
from test_stage7_interpret import FakeGemini


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    s = Session(seed=7)
    s.do("load", data_path=str(data_path()), kb_path=str(KB))
    s.do("set_label", column="cell_type")
    p = s.do("plan", actor="agent", goal="microglial activation and synapse", planner="heuristic")
    s.do("approve_plan", item_ids=[i.item_id for i in p.items][:6])
    s.do("select", item_ids=["DoRothEA::SPI1", "LR::APOE → TREM2"] if "LR::APOE → TREM2" in s.kb.items else ["DoRothEA::SPI1"])
    s.do("deselect", item_ids=[p.items[0].item_id])
    try:
        s.do("select", item_ids=["not::an item"])           # a failed step is logged but not replayed
    except Exception:
        pass
    s.do("run", n_null=200, n_perm=100)
    d = s.do("discover", actor="agent", categories=["cell_marker"], n_null=100)
    s.do("approve_suggestions", item_ids=list(d["item_id"].iloc[:2]))
    s.do("run", n_null=200, n_perm=100)
    s.do("feedback", label="Microglia", verdict="agree", text="as expected")
    s.do("interpret", actor="agent", interpreter="template")
    path = save_session(s, tmp_path_factory.mktemp("sess") / "session.json")
    return s, path


def test_export_holds_everything(saved):
    s, path = saved
    rec = json.loads(path.read_text())
    assert rec["format"] == "kdash-session/1" and rec["seed"] == 7 and rec["label_col"] == "cell_type"
    assert rec["data"]["content_sha"] and rec["data"]["file_sha"] and len(rec["knowledge"]["versions"]) > 10
    acts = [(r["actor"], r["action"], r["status"]) for r in rec["log"]]
    assert ("agent", "plan", "ok") in acts and ("user", "select", "error") in acts and ("user", "feedback", "ok") in acts
    plan_step = next(r for r in rec["log"] if r["action"] == "plan")
    assert plan_step["params"]["goal"].startswith("microglial") and plan_step["summary"]["plan"]["items"]
    assert {x["origin"] for x in rec["selection"]} == {"agent plan", "user", "data suggests"}
    assert len(rec["results"]) == len(s.results) and rec["interpretation"]["n_claims"] > 0


def test_rerun_is_identical(saved):
    s, path = saved
    new, rep = replay(json.loads(path.read_text()))
    print(f"\nre-run: {rep}")
    assert rep["identical"] and rep["final_table_identical"] and len(rep["runs"]) == 2
    assert all(r["identical"] for r in rep["runs"])
    assert new.selection == s.selection and new.origin == s.origin and new.feedback[0]["text"] == "as expected"
    assert new.seed == 7 and all(r["actor"] == "replay" for r in new.log)
    assert np.array_equal(new.results["auroc"].to_numpy(), s.results["auroc"].to_numpy())


def test_rerun_refuses_other_data(saved, tmp_path):
    _, path = saved
    rec = json.loads(path.read_text())
    next(r for r in rec["log"] if r["action"] == "load")["summary"]["content_sha"] = "0000000000000000"
    with pytest.raises(ValueError, match="not the same"):
        replay(rec)
    _, rep = replay(rec, allow_other_data=True)
    assert not rep["identical"] and any("not the same" in x for x in rep["problems"])


def test_language_model_is_not_asked_again(saved, monkeypatch):
    """A Gemini plan + interpretation are restored from the file; no request is made on re-run."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    s = Session()
    s.do("load", data_path=str(data_path()), kb_path=str(KB))
    s.do("set_label", column="cell_type")
    p = s.do("plan", actor="agent", goal="microglial activation and phagocytosis in Alzheimer's disease", planner="heuristic")
    s.do("approve_plan", item_ids=[i.item_id for i in p.items])
    s.do("run", n_null=100)
    s.planner_client = FakeGemini(s)
    s.do("interpret", actor="agent", interpreter="gemini")
    rec = json.loads(json.dumps(export_session(s)))

    def boom(*a, **k):
        raise AssertionError("the language model was called during the re-run")
    new, rep = replay(rec, planner_client=boom)
    assert rep["identical"] and new.interpretation.interpreter == "gemini"
    assert new.interpretation.model_dump() == s.interpretation.model_dump()
    assert any("not asked again" in n for n in rep["notes"])
