"""The knowledge tree of the Browse tab: kind -> source -> group -> items.

Groups come from what the files themselves hold (nothing is invented):
* CellMarker: species > tissue, read from the term name ("Microglial Cell Brain Human").
* Azimuth: atlas > level, read from the term name ("Motor Cortex-class-...").
* CellPhoneDB pairs: CellPhoneDB's own classification ("Signaling by Chemokines"); OmniPath-only pairs: by ligand A-Z.
* DoRothEA: best confidence of the TF (A, B, C).
* SynGO: cellular component / biological process.
* miRTarBase: miRNA family by first digit.
* KEGG, Reactome, GO, diseases, drugs, TRRUST, CORUM: A-Z (official hierarchies need their own files).
Each item: [term, genes in the dataset, genes in the set, item_id].
"""
from __future__ import annotations

import collections
import re
from pathlib import Path

from . import hierarchies as H
from .knowledge import KnowledgeBase

KINDS = [
    ("pathway", "Pathways", "#0F766E", "KEGG: class › subclass (BRITE br08901). Reactome: top-level pathway › sub-pathway. Hallmark: all 50."),
    ("go", "GO processes", "#2F6FB2", "GO: level-1 process › level-2 process (go-basic.obo); “regulation of X” sits with X."),
    ("disease", "Disease genes", "#B4532A", "No hierarchy in these files: A–Z."),
    ("drug_target", "Drug targets", "#7A4CB0", "No hierarchy in DGIdb: A–Z."),
    ("cell_marker", "Cell markers", "#2E8B57", "CellMarker: species › tissue. Azimuth: atlas › level. Read from the names."),
    ("tf", "TF regulons", "#A3366C", "DoRothEA, grouped by the best confidence of each TF."),
    ("lr", "Ligand–receptor", "#B07A12", "CellPhoneDB: its own classes. OmniPath-only pairs: by ligand, A–Z."),
    ("other", "Other gene sets", "#5B636B", "SynGO: placed in the GO tree. TRRUST, CORUM: A–Z. miRTarBase: by family."),
]
LIBNAME = {"Reactome_Pathways_2024": "Reactome", "KEGG_2026": "KEGG", "MSigDB_Hallmark_2020": "MSigDB Hallmark",
           "GO_Biological_Process_2026": "GO Biological Process", "GWAS_Catalog_2025": "GWAS Catalog",
           "Jensen_DISEASES_Curated_2025": "Jensen DISEASES", "DGIdb_Drug_Targets_2024": "DGIdb",
           "CellMarker_2024": "CellMarker", "Azimuth_2023": "Azimuth", "SynGO_2024": "SynGO", "CORUM": "CORUM",
           "TRRUST_Transcription_Factors_2019": "TRRUST", "miRTarBase_2017": "miRTarBase"}
_CELL_WORDS = {"Cell", "Cells", "Neuron", "T", "B", "Stem", "Progenitor", "Fibroblast", "Macrophage", "Monocyte",
               "Lymphocyte"}


def _az(t: str) -> str:
    c = t.strip().lstrip("'\"(")[:1].upper()
    return c if c.isalpha() else "0–9"


def build_tree(kb: KnowledgeBase, universe: set[str]) -> list[dict]:
    cm = [it.term for it in kb.items.values() if it.library == "CellMarker_2024"]
    two = collections.Counter(" ".join(t.rsplit(" ", 1)[0].split(" ")[-2:]) for t in cm if len(t.split(" ")) > 3)
    tissues2 = {k for k, v in two.items() if v >= 4 and k.split(" ")[0] not in _CELL_WORDS
                and not k.split(" ")[0].endswith(("cyte", "blast", "phage", "ell"))}

    def tissue(t: str) -> str:
        w = t.rsplit(" ", 1)[0].split(" ")
        return " ".join(w[-2:]) if " ".join(w[-2:]) in tissues2 else w[-1]

    hdir = str(Path(kb.root) / "hierarchies")
    kegg, reac = H.kegg(hdir), H.reactome(hdir)
    NOT_FOUND = "Not in the official hierarchy"

    def go_of(term: str):
        m = re.search(r"\((GO:\d+)\)", term)
        return H.go_group(hdir, m.group(1)) if m else None

    tree: dict = collections.defaultdict(lambda: collections.defaultdict(list))
    for it in kb.items.values():
        c = it.category
        if c not in {k for k, *_ in KINDS}:
            continue
        if c == "lr":
            p = kb.lr[it.item_id]
            N = len(it.genes)
            n = N if all(g in universe for g in it.genes) else 0
            src, grp = (("CellPhoneDB", p.classification) if ("CellPhoneDB" in p.sources and p.classification)
                        else ("OmniPath", "Ligand " + _az(p.ligand)))
            term = f"{p.ligand} → {p.receptor}"
        else:
            n, N, term = len(it.present(universe)), len(it.genes), it.term
            src = LIBNAME.get(it.library, "DoRothEA" if c == "tf" else it.library)
            if c == "tf":
                grp = "Confidence " + it.library.split("_")[1][0] + " (best)"
            elif it.library == "CellMarker_2024":
                grp = term.rsplit(" ", 1)[-1] + " › " + tissue(term)
            elif it.library == "Azimuth_2023":
                ps = term.split("-")
                grp = " › ".join(ps[:2]) if len(ps) > 2 else ps[0]
            elif it.library == "SynGO_2024":
                grp = go_of(term) or ("Cellular component" if term.endswith(" CC") else "Biological process")
            elif it.library == "KEGG_2026" and kegg:
                grp = kegg.get(H.norm(term), NOT_FOUND + " › " + _az(term))
            elif it.library == "Reactome_Pathways_2024" and reac:
                grp = reac.get(H.norm(term), NOT_FOUND + " › " + _az(term))
            elif it.library == "GO_Biological_Process_2026":
                grp = go_of(term) or (NOT_FOUND + " › " + _az(term))
            elif it.library == "MSigDB_Hallmark_2020":
                grp = "All 50 hallmarks"
            elif it.library == "miRTarBase_2017":
                m = re.search(r"miR-(\d)", term)
                grp = ("miR-" + m.group(1) + "…") if m else "other"
            else:
                grp = _az(term)
        tree[c][(src, grp)].append([term, n, N, it.item_id])
    out = []
    for c, name, color, note in KINDS:
        srcs: dict = {}
        for (s, g), items in sorted(tree[c].items(), key=lambda kv: (kv[0][0], kv[0][1].startswith(NOT_FOUND),
                                                                     kv[0][1].lower())):
            srcs.setdefault(s, []).append({"g": g, "i": sorted(items, key=lambda x: x[0].lower())})
        all_items = [i for v in srcs.values() for x in v for i in x["i"]]
        usable = sum(1 for i in all_items if (i[1] > 0 if c == "lr" else i[1] >= 5))
        out.append({"id": c, "name": name, "color": color, "note": note, "total": len(all_items), "usable": usable,
                    "src": [{"s": s, "groups": v} for s, v in srcs.items()]})
    return out
