"""Validation of the human review: the 'before' side is the AI's proposal (including what the user removed, scored in
the same run), the 'after' side is what the user scored."""
from kdash.session import Session
from kdash.validation import validation

from conftest import KB, data_path


def test_before_after_the_review():
    s = Session()
    s.do("load", data_path=str(data_path()), kb_path=str(KB))
    s.do("set_label", column="cell_type")
    p = s.do("plan", actor="agent", goal="microglial activation and synapse pruning in Alzheimer's disease",
             planner="heuristic")
    proposed = [i.item_id for i in p.items]
    removed, added = proposed[:2], "DoRothEA::SPI1"
    assert added not in proposed
    s.do("review_selection", item_ids=proposed[2:] + [added])
    assert s.review["before"] == proposed and s.review["after"] == proposed[2:] + [added]
    s.do("run", n_null=50)
    assert set(s.review_extra["item_id"]) <= set(removed) and len(s.review_extra)       # the removed items were scored
    assert set(s.results["item_id"]).isdisjoint(removed)                               # ...but are not in the results
    terms = {i: s.kb.get(i).term for i in proposed + [added]}
    v = validation(s.review, s.results, s.review_extra, s.lr_results, s.review_lr_extra, terms)
    assert [e["item_id"] for e in v["removed"]] == removed and [e["item_id"] for e in v["added"]] == [added]
    assert len(v["kept"]) == len(proposed) - 2
    assert v["before"]["n_items"] == len(proposed) and v["after"]["n_items"] == len(proposed) - 1
    assert set(v["before_df"]["item_id"]) <= set(proposed) and added in set(v["after_df"]["item_id"])
    # a later edit without a new proposal moves only the 'after'
    s.do("review_selection", item_ids=proposed[2:])
    assert s.review["before"] == proposed and s.review["after"] == proposed[2:]


def test_no_proposal_no_before():
    s = Session()
    s.do("load", data_path=str(data_path()), kb_path=str(KB))
    s.do("set_label", column="cell_type")
    s.do("review_selection", item_ids=["DoRothEA::SPI1"])
    assert s.review is None


def test_chat_question_can_take_several_answers():
    from kdash.chat import CHAT_TOOL_SPECS
    spec = next(s for s in CHAT_TOOL_SPECS if s["name"] == "ask_user")
    assert "multiple" in spec["input_schema"]["properties"]
