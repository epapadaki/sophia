"""A Discussion section, as in a paper, written from the results and the literature in PubMed.

How it works
1. Queries: for the strongest starred findings (item x label), a PubMed query is built from the item's name, the
   genes that drive it (`drivers`) and the disease of the user's topic. Each query is relaxed step by step when
   PubMed finds nothing.
2. PubMed (NCBI E-utilities, no key needed): esearch -> PMIDs, esummary -> title/authors/journal/year/DOI,
   efetch -> abstracts. With a language model, the model may also run a few searches of its own (tool
   `search_pubmed`).
3. Writing: the model gets the starred results (AUROC, FDR, driver genes), the user's topic and the abstracts, and
   writes 4-5 paragraphs. It cites papers ONLY as [PMID:12345678].
4. Checks: the reference list is built by this code from PubMed's own records, never by the model; a cited PMID
   that was not retrieved is removed and reported; every "AUROC = x" in the text is compared with the table.
   Without a language model a fixed template writes a short discussion from the same records.
The model reads abstracts only: a citation means "this paper's abstract is related", not "this paper proves it".
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Callable

import pandas as pd
from pydantic import BaseModel, Field

from .interpret import AUROC_RX, TOL, driver_genes

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
N_QUERY = 12            # starred items that get their own PubMed query (all are given to the model)
PER_QUERY = 4           # papers kept per query
MAX_PAPERS = 30


# ---------------------------------------------------------------------------------------------- models
class Paper(BaseModel):
    pmid: str
    title: str = ""
    authors: list[str] = Field(default_factory=list)
    journal: str = ""
    year: str = ""
    doi: str = ""
    abstract: str = ""
    query: str = ""            # the query that found it

    def citation(self) -> str:
        a = self.authors
        who = (a[0] + (" et al." if len(a) > 2 else (" & " + a[1] if len(a) == 2 else ""))) if a else "Anonymous"
        return f"{who} ({self.year}). {self.title} {self.journal}." + (f" doi:{self.doi}" if self.doi else "") \
            + f" PMID:{self.pmid}"


class Discussion(BaseModel):
    writer: str                                   # gemini / claude / template
    model: str | None = None
    created: str = ""
    title: str = "Discussion"
    paragraphs: list[str] = Field(default_factory=list)       # text with [1], [2] ... after numbering
    references: list[Paper] = Field(default_factory=list)     # numbered in order of first citation
    queries: list[dict] = Field(default_factory=list)         # {query, n_found, pmids}
    issues: list[str] = Field(default_factory=list)
    n_papers_read: int = 0
    n_items: int = 0              # items of the final selection (after the human review)
    n_star_items: int = 0         # starred items: all of them must be discussed
    n_discussed: int = 0          # starred items the text names

    def markdown(self) -> str:
        out = [f"## {self.title}", ""]
        out += [p + "\n" for p in self.paragraphs]
        out += ["### References", ""]
        out += [f"{i}. {r.citation()}" for i, r in enumerate(self.references, 1)]
        out += ["", f"_Written by: {self.writer}{' (' + self.model + ')' if self.model else ''}, {self.created}. "
                    f"{self.n_papers_read} PubMed abstracts were read; references come from PubMed records._"]
        if self.issues:
            out += ["", "Checks:"] + [f"- {x}" for x in self.issues]
        return "\n".join(out)


# ---------------------------------------------------------------------------------------------- PubMed
class PubMed:
    """Small NCBI E-utilities client. `fetch(url) -> bytes` can be replaced in tests."""

    def __init__(self, fetch: Callable[[str], bytes] | None = None):
        self.fetch = fetch or self._http
        self.key = os.environ.get("NCBI_API_KEY", "").strip()
        self.email = os.environ.get("NCBI_EMAIL", "").strip()
        self._last = 0.0

    def _http(self, url: str) -> bytes:
        gap = 0.12 if self.key else 0.4          # NCBI: 3 requests/s without a key, 10 with one
        wait = self._last + gap - time.time()
        if wait > 0:
            time.sleep(wait)
        last_err = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "kdash/1.0"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    self._last = time.time()
                    return r.read()
            except Exception as e:  # noqa: BLE001 - network errors are retried, then raised
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"PubMed could not be reached ({type(last_err).__name__}: {last_err}). "
                           "Check the internet connection.")

    def _url(self, tool: str, **params) -> str:
        params = {k: v for k, v in params.items() if v not in (None, "")}
        params["tool"] = "kdash"
        if self.email:
            params["email"] = self.email
        if self.key:
            params["api_key"] = self.key
        return EUTILS + tool + "?" + urllib.parse.urlencode(params)

    def search(self, query: str, n: int = PER_QUERY) -> list[str]:
        raw = self.fetch(self._url("esearch.fcgi", db="pubmed", term=query, retmax=n, sort="relevance",
                                   retmode="json"))
        return list(json.loads(raw)["esearchresult"].get("idlist", []))

    def papers(self, pmids: list[str]) -> list[Paper]:
        if not pmids:
            return []
        summ = json.loads(self.fetch(self._url("esummary.fcgi", db="pubmed", id=",".join(pmids), retmode="json")))
        res = summ.get("result", {})
        out = {}
        for p in pmids:
            r = res.get(p)
            if not r:
                continue
            doi = next((a["value"] for a in r.get("articleids", []) if a.get("idtype") == "doi"), "")
            out[p] = Paper(pmid=p, title=str(r.get("title", "")).strip(),
                           authors=[a.get("name", "") for a in r.get("authors", [])][:6],
                           journal=str(r.get("source", "")), year=str(r.get("pubdate", ""))[:4], doi=doi)
        xml = self.fetch(self._url("efetch.fcgi", db="pubmed", id=",".join(pmids), rettype="abstract", retmode="xml"))
        try:
            root = ET.fromstring(xml)
            for art in root.iter("PubmedArticle"):
                pm = art.findtext(".//PMID")
                parts = ["".join(t.itertext()).strip() for t in art.iter("AbstractText")]
                if pm in out:
                    out[pm].abstract = " ".join(x for x in parts if x)[:2500]
        except ET.ParseError:
            pass
        return [out[p] for p in pmids if p in out]


# ---------------------------------------------------------------------------------------------- queries
DISEASE_RX = re.compile(r"(alzheimer|parkinson|huntington|multiple sclerosis|amyotrophic|als\b|schizophreni|autism|"
                        r"epilep|glioblastoma|glioma|stroke|cancer|carcinoma|tumou?r|leukemi|lymphoma|melanoma|"
                        r"diabet|obesity|fibrosis|asthma|arthritis|lupus|crohn|colitis|sepsis|covid|infection|"
                        r"atheroscler|heart failure|psoriasis|dementia)", re.I)


def topic_terms(goal: str) -> list[str]:
    """Disease words of the user's topic, as PubMed terms (e.g. 'Alzheimer')."""
    found = []
    for m in DISEASE_RX.finditer(goal or ""):
        w = m.group(1).lower()
        w = {"alzheimer": "Alzheimer", "parkinson": "Parkinson", "schizophreni": "schizophrenia", "autism": "autism",
             "epilep": "epilepsy", "diabet": "diabetes", "leukemi": "leukemia", "tumor": "tumor", "tumour": "tumor",
             "atheroscler": "atherosclerosis"}.get(w, w)
        if w not in found:
            found.append(w)
    return found[:2]


def clean_term(term: str) -> str:
    t = re.sub(r"\((GO|R-HSA)[:\-][^)]*\)", "", term)
    t = re.sub(r"\b(Human|Mouse|human|mouse|CC|BP|MF)\b", "", t)
    t = re.sub(r"[^A-Za-z0-9\- ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def findings(df: pd.DataFrame) -> pd.DataFrame:
    """ALL starred items of the final selection, one row per item (its strongest label), with every starred label
    in 'star_labels'. Order: the best of each category first, then the rest by strength."""
    if df is None or not len(df):
        return pd.DataFrame()
    d = df[df["star"]].copy()
    if not len(d):
        return d
    d["dev"] = (d["auroc"] - 0.5).abs()
    d = d.sort_values("dev", ascending=False)
    labs = d.groupby("item_id").apply(lambda g: "; ".join(f"{r['label']} {r['auroc']:.3f}" for _, r in g.iterrows()))
    d = d.drop_duplicates("item_id").assign(star_labels=lambda x: x["item_id"].map(labs))
    first = d.drop_duplicates("category")
    rest = d.drop(first.index)
    return pd.concat([first, rest])


def queries_for(row, topic: list[str]) -> list[str]:
    """From specific to general: term + genes + disease, term + disease, genes + disease, term."""
    term = clean_term(str(row["term"]))
    genes = driver_genes(row.get("drivers", ""), 3)
    g = "(" + " OR ".join(genes) + ")" if genes else ""
    dis = "(" + " OR ".join(topic) + ")" if topic else ""
    tq = f'"{term}"' if len(term.split()) <= 4 and row["category"] not in ("tf", "drug_target") else term
    if row["category"] == "tf":
        tq = f"{term} transcription factor"
    out = [" AND ".join(x for x in (tq, g, dis) if x), " AND ".join(x for x in (tq, dis) if x),
           " AND ".join(x for x in (g, dis) if x), tq]
    return [q for i, q in enumerate(out) if q and q not in out[:i]]


def gather(pm: PubMed, df: pd.DataFrame, goal: str, progress=None) -> tuple[list[Paper], list[dict], pd.DataFrame]:
    topic = topic_terms(goal)
    f = findings(df)
    papers: dict[str, Paper] = {}
    log = []
    fq = f.head(N_QUERY)
    for k, (_, row) in enumerate(fq.iterrows()):
        if progress:
            progress(k, len(fq), f"PubMed: {row['term'][:50]}")
        for q in queries_for(row, topic):
            ids = pm.search(q)
            if ids:
                new = [i for i in ids if i not in papers]
                for p in pm.papers(new):
                    p.query = q
                    papers[p.pmid] = p
                log.append({"finding": f"{row['term']} in {row['label']}", "query": q, "n_found": len(ids), "pmids": ids})
                break
            log.append({"finding": f"{row['term']} in {row['label']}", "query": q, "n_found": 0, "pmids": []})
        if len(papers) >= MAX_PAPERS:
            break
    return list(papers.values()), log, f


# ---------------------------------------------------------------------------------------------- writing
DISCUSSION_SYSTEM = """You write the Discussion section of a research paper about a single-cell RNA-seq analysis.
You receive: the researcher's topic, the starred results (each a knowledge item that separates one cell label from
the others: AUROC, FDR from a competitive null of random gene sets, and the genes that drive it), and PubMed
abstracts. Rules:
- Write EXACTLY 4 or 5 paragraphs (the 'paragraphs' array has 4 or 5 strings), like a paper's Discussion:
  (1) the main findings in relation to the question; (2-4) what the findings mean, compared with the literature
  (agreement, novelty, disagreement); (5) limitations (gene-set scores, one-vs-rest design, cells as units,
  abstracts only) and next steps.
- The results are the researcher's FINAL selection, after they reviewed the assistant's proposal (human in the
  loop). Discuss EVERY starred item listed at least once (group related ones in one sentence when there are many);
  mention the main unstarred items briefly as negative results. Do not discuss items that are not listed.
- Cite papers ONLY as [PMID:12345678], using only PMIDs you were given or that search_pubmed returned. Never
  invent a paper, an author or a finding that the abstract does not state. Cite only what the abstract supports.
- Quote AUROC values exactly as in the table ("AUROC = 0.93"). Do not call anything significant unless it is
  starred. Name genes only from the 'drivers' column.
- You may call search_pubmed (at most 3 times) for a specific point that the given abstracts do not cover.
- Plain scientific English, no headings inside paragraphs, no bullet lists.
Finish by calling submit_discussion exactly once."""

DISCUSSION_SPECS = [
    {"name": "search_pubmed", "description": "Search PubMed; returns up to 4 papers with PMID, title, year and "
     "abstract.", "input_schema": {"type": "object", "properties": {"query": {"type": "string"}},
                                   "required": ["query"]}},
    {"name": "submit_discussion", "description": "Submit the discussion.",
     "input_schema": {"type": "object", "properties": {
         "title": {"type": "string"},
         "paragraphs": {"type": "array", "items": {"type": "string"}}},
         "required": ["paragraphs"]}},
]

CITE_RX = re.compile(r"\[\s*PMID\s*:?\s*(\d{5,9})(?:\s*[,;]\s*(?:PMID\s*:?\s*)?\d{5,9})*\s*\]", re.I)
PMID_RX = re.compile(r"(\d{5,9})")


def results_text(f: pd.DataFrame) -> str:
    rows = []
    for _, r in f.iterrows():
        who = {"agent plan": "proposed by the assistant", "data suggests": "suggested by the data",
               "user": "added by the researcher"}.get(str(r.get("origin", "user")), "")
        rows.append(f"- {r['term']} ({r['category']}, {r['library']}; {who}): strongest in {r['label']} "
                    f"(AUROC = {r['auroc']:.3f}, null FDR = {r['fdr_null']:.2g}); starred labels: "
                    f"{r.get('star_labels', r['label'])}; drivers in {r['label']}: {r.get('drivers', '') or '-'}")
    return "\n".join(rows)


def other_text(df: pd.DataFrame, f: pd.DataFrame) -> str:
    """Items of the final selection with no star anywhere (negative results are findings too)."""
    if df is None or not len(df):
        return "(none)"
    rest = df[~df["item_id"].isin(set(f["item_id"]) if len(f) else set())]
    if not len(rest):
        return "(none)"
    b = rest.assign(dev=(rest["auroc"] - 0.5).abs()).sort_values("dev", ascending=False).drop_duplicates("item_id")
    return "\n".join(f"- {r['term']} ({r['category']}): best {r['label']} AUROC = {r['auroc']:.3f}, no star"
                     for _, r in b.iterrows())


def mentioned(term: str, text: str) -> bool:
    """Is an item discussed in the text? Its cleaned name, its GO id, or most of its words."""
    t, low = clean_term(term).lower(), text.lower()
    m = re.search(r"GO:\d+", term)
    if (t and t in low) or (m and m.group(0).lower() in low):
        return True
    words = [w for w in re.findall(r"[a-z0-9]+", t) if len(w) > 3 or any(c.isdigit() for c in w)]
    return bool(words) and sum(w in low for w in words) / len(words) >= 0.6


def missing_findings(paragraphs: list[str], f: pd.DataFrame) -> list[str]:
    text = " ".join(paragraphs)
    return [str(r["term"]) for _, r in f.iterrows() if not mentioned(str(r["term"]), text)] if len(f) else []


def to_five(paragraphs: list[str]) -> list[str]:
    """At most 5 paragraphs: the shortest neighbouring middle paragraphs are joined (first and last stay)."""
    p = list(paragraphs)
    while len(p) > 5:
        mids = range(1, len(p) - 2)
        j = min(mids, key=lambda i: len(p[i]) + len(p[i + 1])) if len(p) > 3 else 0
        p[j:j + 2] = [p[j] + " " + p[j + 1]]
    return p


def papers_text(papers: list[Paper]) -> str:
    return "\n\n".join(f"PMID:{p.pmid} | {p.title} | {p.journal} {p.year}\n{p.abstract or '(no abstract)'}"
                       for p in papers)


def number_citations(paragraphs: list[str], pool: dict[str, Paper]) -> tuple[list[str], list[Paper], list[str]]:
    """[PMID:x] -> [n] in order of first citation; unknown PMIDs are dropped and reported."""
    order: list[str] = []
    issues: list[str] = []

    def repl(m):
        ids = PMID_RX.findall(m.group(0))
        nums = []
        for i in ids:
            if i not in pool:
                issues.append(f"PMID {i} was cited but not retrieved from PubMed: citation removed.")
                continue
            if i not in order:
                order.append(i)
            nums.append(order.index(i) + 1)
        return ("[" + ", ".join(str(n) for n in sorted(set(nums))) + "]") if nums else ""

    out = [re.sub(r"\s+([.,;])", r"\1", CITE_RX.sub(repl, p)).strip() for p in paragraphs]
    return out, [pool[i] for i in order], issues


def check_numbers(paragraphs: list[str], df: pd.DataFrame) -> list[str]:
    issues = []
    vals = df["auroc"].to_numpy() if len(df) else []
    for k, p in enumerate(paragraphs, 1):
        for m in AUROC_RX.finditer(p):
            v = float(m.group(1))
            if not len(vals) or min(abs(vals - v)) > TOL:
                issues.append(f"Paragraph {k}: AUROC {v} is not in the results table.")
    return issues


def llm_discussion(model, tools, df: pd.DataFrame, goal: str, pm: PubMed, progress=None) -> Discussion:
    papers, log, f = gather(pm, df, goal, progress)
    pool = {p.pmid: p for p in papers}
    n_search = {"n": 0}

    def dispatch(name, args):
        if name != "search_pubmed":
            return {"error": f"unknown tool {name}"}
        if n_search["n"] >= 3:
            return {"error": "no more searches: write the discussion now"}
        n_search["n"] += 1
        q = str(args.get("query", ""))[:300]
        if progress:
            progress(0, 1, f"PubMed (assistant): {q[:60]}")
        ids = pm.search(q)
        new = [i for i in ids if i not in pool]
        for p in pm.papers(new):
            p.query = q
            pool[p.pmid] = p
        log.append({"finding": "(assistant's own search)", "query": q, "n_found": len(ids), "pmids": ids})
        return {"papers": [{"pmid": i, "title": pool[i].title, "year": pool[i].year,
                            "abstract": pool[i].abstract[:1500]} for i in ids if i in pool]}

    text = (f"Researcher's topic: {goal or '(not stated)'}\n\n"
            f"Starred results of the final selection ({len(f)} items, strongest first):\n{results_text(f)}\n\n"
            f"Items of the final selection without a star:\n{other_text(df, f)}\n\n"
            f"PubMed abstracts ({len(papers)}):\n\n{papers_text(papers)}")
    if progress:
        progress(0, 1, "the assistant is writing the discussion")
    spec = model.converse(tools, DISCUSSION_SYSTEM, text, DISCUSSION_SPECS, "submit_discussion", dispatch=dispatch)
    paras = [str(p).strip() for p in (spec.get("paragraphs") or []) if str(p).strip()]
    miss = missing_findings(paras, f)
    if miss or not 4 <= len(paras) <= 5:          # one revision round
        if progress:
            progress(0, 1, "the assistant is revising the discussion")
        fix = []
        if miss:
            fix.append("It does not discuss these starred items: " + "; ".join(miss) + ".")
        if not 4 <= len(paras) <= 5:
            fix.append(f"It has {len(paras)} paragraphs; it must have 4 or 5.")
        spec2 = model.converse(tools, DISCUSSION_SYSTEM, text + "\n\nYour draft:\n" + "\n\n".join(paras)
                               + "\n\nRevise it. " + " ".join(fix) + " Keep the citations as [PMID:...].",
                               DISCUSSION_SPECS, "submit_discussion", dispatch=dispatch)
        p2 = [str(p).strip() for p in (spec2.get("paragraphs") or []) if str(p).strip()]
        if p2:
            paras, spec = p2, {**spec, **{k: v for k, v in spec2.items() if v}}
    paras = to_five(paras)
    paras, refs, issues = number_citations(paras, pool)
    still = missing_findings(paras, f)
    if still:
        issues.append(f"{len(still)} starred item(s) are not discussed: " + "; ".join(still[:10]))
    if len(paras) < 4:
        issues.append(f"Only {len(paras)} paragraphs (4-5 were asked).")
    issues += check_numbers(paras, df)
    if not refs:
        issues.append("The text cites no paper.")
    return Discussion(writer=model.name, model=model.model, created=_now(), title=str(spec.get("title") or "Discussion")[:200],
                      paragraphs=paras, references=refs, queries=log, issues=issues, n_papers_read=len(pool),
                      n_items=int(df["item_id"].nunique()), n_star_items=len(f), n_discussed=len(f) - len(still))


def template_discussion(df: pd.DataFrame, goal: str, pm: PubMed, progress=None, review: dict | None = None) -> Discussion:
    """No language model: always 5 paragraphs, every starred item of the final selection named, related PubMed
    papers cited by title (titles only: the template reads nothing)."""
    papers, log, f = gather(pm, df, goal, progress)
    pool = {p.pmid: p for p in papers}
    by_item = {}
    for e in log:
        if e["n_found"]:
            by_item[e["finding"]] = [i for i in e["pmids"] if i in pool]
    n_items = df["item_id"].nunique() if df is not None and len(df) else 0
    # 1. the question and the overview
    p1 = f"This analysis asked: {goal or 'which knowledge items separate the cell labels'}. "
    if review:
        A, B = set(review.get("after", [])), set(review.get("before", []))
        p1 += (f"The final selection was decided after a human review of the assistant's proposal: of {len(B)} "
               f"proposed items {len(A & B)} were kept, {len(B - A)} removed and {len(A - B)} added by the researcher. ")
    p1 += f"Of the {n_items} items scored, {len(f)} passed the star rule (null FDR < 0.05 and AUROC ≥ 0.6 or ≤ 0.4)"
    p1 += (": the strongest were " + "; ".join(f"{r['term']} in {r['label']} (AUROC = {r['auroc']:.3f})"
                                              for _, r in f.head(3).iterrows()) + ".") if len(f) else "."

    def sentence(r) -> str:
        genes = ", ".join(driver_genes(r.get("drivers", ""), 3))
        x = (f"{r['term']} was strongest in {r['label']} (AUROC = {r['auroc']:.3f}, null FDR = {r['fdr_null']:.2g}"
             + (f"; driven by {genes}" if genes else "") + ")")
        others = [z for z in str(r.get("star_labels", "")).split("; ") if z and not z.startswith(str(r["label"]) + " ")]
        if others:
            x += f" and was also starred in {', '.join(z.rsplit(' ', 1)[0] for z in others[:4])}"
        ids = by_item.get(f"{r['term']} in {r['label']}", [])
        if ids:
            x += "; related work: " + "; ".join(f"“{pool[i].title.rstrip('.')}” [PMID:{i}]" for i in ids[:2])
        return x + "."
    # 2-4. every starred item, split over three paragraphs by category order
    rows = [r for _, r in f.iterrows()]
    k = max(1, -(-len(rows) // 3))
    chunks = [rows[i:i + k] for i in range(0, len(rows), k)][:3] if rows else []
    middle = []
    for c in chunks:
        cats = ", ".join(dict.fromkeys(str(r["category"]) for r in c))
        middle.append(f"Findings ({cats}): " + " ".join(sentence(r) for r in c))
    unst = other_text(df, f)
    if len(middle) < 3:
        middle.append("Items without a star (no clear separation from random gene sets of the same size): "
                      + (unst.replace("\n- ", "; ").lstrip("- ") if unst != "(none)" else "none") + ".")
    while len(middle) < 3:
        middle.append("No further starred findings. Items where PubMed returned no paper for the combination of "
                      "term, genes and disease may point to less studied links and are worth a closer look.")
    # 5. limitations
    p5 = ("Limitations: the scores summarise gene sets and do not test single genes; each label is compared with all "
          "other cells; cells, not donors, are the unit, so the FDR is not a between-donor test; and the related papers "
          "were found by keyword search and are cited by title only. A language model (Gemini key) writes a fuller "
          "discussion from the abstracts.")
    paras, refs, issues = number_citations([p1] + middle[:3] + [p5], pool)
    return Discussion(writer="template", created=_now(), paragraphs=paras, references=refs, queries=log,
                      issues=issues, n_papers_read=len(pool), n_items=n_items, n_star_items=len(f),
                      n_discussed=len(f) - len(missing_findings(paras, f)))


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
