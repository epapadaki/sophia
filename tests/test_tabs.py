"""Three tabs: Assistant (chat), Browse knowledge (tree + human review), Results."""
from kdash.browse import build_tree
from kdash.session import Session

from conftest import KB, data_path


def _sess():
    s = Session()
    s.do("load", data_path=str(data_path()), kb_path=str(KB))
    s.do("set_label", column="cell_type")
    return s


def test_tree_holds_every_item():
    s = _sess()
    t = build_tree(s.kb, s.ctx.universe)
    assert [c["id"] for c in t] == ["pathway", "go", "disease", "drug_target", "cell_marker", "tf", "lr", "other"]
    ids = [i[3] for c in t for src in c["src"] for g in src["groups"] for i in g["i"]]
    assert len(ids) == len(set(ids)) == sum(c["total"] for c in t) == len(s.kb.items)
    cm = next(c for c in t if c["id"] == "cell_marker")
    groups = {g["g"] for src in cm["src"] for g in src["groups"]}
    assert "Human › Brain" in groups and any(g.startswith("Motor Cortex") for g in groups)
    lr = next(c for c in t if c["id"] == "lr")
    assert any(g["g"] == "Signaling by Chemokines" for src in lr["src"] if src["s"] == "CellPhoneDB" for g in src["groups"])


def test_review_logs_the_human_decisions():
    s = _sess()
    p = s.do("plan", actor="agent", goal="microglial activation and phagocytosis in Alzheimer's disease", planner="heuristic")
    d = s.do("discover", actor="agent", categories=["cell_marker"], n_null=100)
    plan = [i.item_id for i in p.items]
    sugg = sorted(set(d["item_id"]))
    keep = plan[:-2] + sugg[:1] + ["DoRothEA::SPI1"]
    s.do("review_selection", item_ids=keep)
    rec = s.log[-1]["summary"]
    assert rec["plan_rejected"] == sorted(plan[-2:]) and rec["suggestions_accepted"] == sugg[:1]
    assert "DoRothEA::SPI1" in rec["added_by_user"] or "DoRothEA::SPI1" in rec["plan_approved"]
    assert s.selection == list(dict.fromkeys(keep)) and s.plan is None and s.suggestions is None
    assert s.origin[sugg[0]] == "data suggests" and s.origin[plan[0]] == "agent plan"
    s.do("run", n_null=50)
    assert set(s.results["item_id"]) <= set(keep)


def test_official_hierarchies_place_the_terms():
    s = _sess()
    t = {c["id"]: c for c in build_tree(s.kb, s.ctx.universe)}
    g = lambda cat, src, term: next(x["g"] for sv in t[cat]["src"] if sv["s"] == src for x in sv["groups"]
                                    if any(i[0] == term for i in x["i"]))
    assert g("pathway", "KEGG", "ALZHEIMER DISEASE") == "Human Diseases › Neurodegenerative disease"
    assert g("pathway", "Reactome", "Neuronal System") == "Neuronal System"
    assert g("go", "GO Biological Process", "Microglial Cell Activation (GO:0001774)") == "immune system process › leukocyte activation"
    assert g("go", "GO Biological Process", "Regulation of Microglial Cell Activation (GO:1903978)") == "immune system process › leukocyte activation"
    kegg_missing = sum(len(x["i"]) for sv in t["pathway"]["src"] if sv["s"] == "KEGG" for x in sv["groups"]
                       if x["g"].startswith("Not in the official"))
    assert kegg_missing <= 4
