"""Discussion with PubMed references: queries, numbering of citations, removal of PMIDs that were not retrieved,
the AUROC check, and the template without a language model. PubMed is replaced by a fake (no network)."""
import json
import urllib.parse

import pandas as pd

from kdash.discussion import (Discussion, PubMed, clean_term, llm_discussion, number_citations, queries_for,
                              template_discussion, topic_terms)

PAPERS = {"11111111": ("Complement C1q drives microglial synapse pruning in Alzheimer disease models.", "2016"),
          "22222222": ("TREM2 and microglial activation in neurodegeneration.", "2019"),
          "33333333": ("SPI1 (PU.1) regulates microglial genes and Alzheimer risk.", "2017")}


def fake_fetch(url: str) -> bytes:
    q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))
    if "esearch" in url:
        t = q["term"].lower()
        ids = [p for p, (title, _) in PAPERS.items()
               if any(w in title.lower() for w in ("pruning", "trem2", "spi1") if w in t) or "microglia" in t]
        return json.dumps({"esearchresult": {"idlist": ids[:4]}}).encode()
    if "esummary" in url:
        ids = q["id"].split(",")
        res = {i: {"title": PAPERS[i][0], "authors": [{"name": "Smith J"}, {"name": "Lee K"}, {"name": "Ng A"}],
                   "source": "J Neurosci", "pubdate": PAPERS[i][1] + " Jan",
                   "articleids": [{"idtype": "doi", "value": f"10.1000/{i}"}]} for i in ids if i in PAPERS}
        return json.dumps({"result": res}).encode()
    ids = q["id"].split(",")
    arts = "".join(f"<PubmedArticle><MedlineCitation><PMID>{i}</PMID><Article><Abstract><AbstractText>Abstract of {i} "
                   f"about microglia.</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle>" for i in ids)
    return f"<PubmedArticleSet>{arts}</PubmedArticleSet>".encode()


def _df():
    return pd.DataFrame([
        {"item_id": "GO::Synapse Pruning (GO:0098883)", "term": "Synapse Pruning (GO:0098883)", "category": "go",
         "library": "GO_Biological_Process_2026", "label": "Microglia", "auroc": 1.0, "fdr_null": 0.01, "star": True,
         "drivers": "C1QA +3.37 · ITGAM +2.42 · C1QC +2.04"},
        {"item_id": "DoRothEA::SPI1", "term": "SPI1", "category": "tf", "library": "DoRothEA_A", "label": "Microglia",
         "auroc": 0.922, "fdr_null": 0.03, "star": True, "drivers": "PTPRC +2.49 · ITGAM +2.42"},
        {"item_id": "KEGG::X", "term": "ALZHEIMER DISEASE", "category": "pathway", "library": "KEGG_2026",
         "label": "Microglia", "auroc": 0.55, "fdr_null": 0.6, "star": False, "drivers": ""}])


def test_queries_and_topic():
    assert topic_terms("microglia in Alzheimer's disease and Parkinson") == ["Alzheimer", "Parkinson"]
    assert clean_term("Synapse Pruning (GO:0098883)") == "Synapse Pruning"
    q = queries_for(_df().iloc[0], ["Alzheimer"])
    assert q[0] == '"Synapse Pruning" AND (C1QA OR ITGAM OR C1QC) AND (Alzheimer)' and q[-1] == '"Synapse Pruning"'


def test_numbering_drops_unretrieved_pmids():
    pool = {"11111111": None, "22222222": None}
    paras, refs, issues = number_citations(
        ["A [PMID:22222222] and B [PMID:11111111, PMID:22222222].", "C [PMID:99999999]."], pool)
    assert paras == ["A [1] and B [1, 2].", "C."] and refs == [None, None]
    assert any("99999999" in x for x in issues)


def test_template_discussion_cites_pubmed_records():
    d = template_discussion(_df(), "microglia in Alzheimer's disease", PubMed(fetch=fake_fetch))
    assert isinstance(d, Discussion) and d.writer == "template" and len(d.paragraphs) == 5
    text = " ".join(d.paragraphs)
    assert "Synapse Pruning" in text and "SPI1" in text                     # every starred item is discussed
    assert d.references and all(r.pmid in PAPERS for r in d.references)
    assert "[1]" in " ".join(d.paragraphs) and "ALZHEIMER DISEASE" not in d.paragraphs[0]   # unstarred not a finding
    assert "PMID:" in d.markdown() and d.references[0].doi.startswith("10.1000/")


class FakeModel:
    name, model = "gemini", "fake-1"

    def converse(self, tools, system, text, specs, final, dispatch=None, history=None):
        assert "PMID:11111111" in text and "AUROC = 1.000" in text
        found = dispatch("search_pubmed", {"query": "TREM2 microglia"})
        assert found["papers"]
        self.calls = getattr(self, "calls", 0) + 1
        if self.calls == 1:      # first draft: 3 paragraphs and SPI1 missing -> a revision is asked
            return {"paragraphs": ["Synapse pruning separated microglia (AUROC = 1.000) [PMID:11111111].",
                                   "TREM2 [PMID:22222222].", "Limitations."]}
        assert "does not discuss these starred items: SPI1" in text and "it must have 4 or 5" in text
        return {"paragraphs": ["Synapse pruning separated microglia (AUROC = 1.000) [PMID:11111111].",
                               "TREM2 [PMID:22222222]; an invented paper [PMID:12345678]; wrong AUROC = 0.71.",
                               "SPI1 regulates microglia.", "More.", "Even more.", "Too many.", "Limitations."],
                "title": "Discussion"}


def test_llm_discussion_checks():
    d = llm_discussion(FakeModel(), None, _df(), "microglia in Alzheimer's disease", PubMed(fetch=fake_fetch))
    assert d.paragraphs[0].endswith("[1].") and "[2]" in d.paragraphs[1]
    assert [r.pmid for r in d.references] == ["11111111", "22222222"]
    assert any("12345678" in x for x in d.issues) and any("0.71" in x for x in d.issues)
    assert any(q["finding"] == "(assistant's own search)" for q in d.queries)
    assert len(d.paragraphs) == 5 and d.paragraphs[-1].endswith("Limitations.")     # 7 joined down to 5
    assert not any("not discussed" in x for x in d.issues)


def test_to_five_and_coverage():
    from kdash.discussion import findings, missing_findings, to_five
    assert len(to_five(list("abcdefgh"))) == 5 and to_five(["a", "b", "c"]) == ["a", "b", "c"]
    f = findings(_df())
    assert list(f["term"]) == ["Synapse Pruning (GO:0098883)", "SPI1"]
    assert missing_findings(["Complement-mediated synapse pruning (GO:0098883) in microglia."], f) == ["SPI1"]


def test_session_discussion_and_replay(tmp_path):
    from conftest import KB, data_path
    from kdash.provenance import export_session, replay
    from kdash.session import Session
    s = Session()
    s.pubmed = PubMed(fetch=fake_fetch)
    s.do("load", data_path=str(data_path()), kb_path=str(KB))
    s.do("set_label", column="cell_type")
    s.goal = "microglia in Alzheimer's disease"
    s.do("review_selection", item_ids=["GO_Biological_Process_2026::Synapse Pruning (GO:0098883)", "DoRothEA::SPI1"])
    s.do("run", n_null=50)
    d = s.do("discussion", writer="template")
    assert d.references
    rec = export_session(s)
    s2, rep = replay(rec, data_path=str(data_path()), kb_path=str(KB))
    assert s2.discussion is not None and [r.pmid for r in s2.discussion.references] == [r.pmid for r in d.references]
