"""Local knowledge databases -> knowledge items.

An item is one gene set from one library (pathway, GO term, disease, drug, ...). Items keep their exact
library and term name; ``item_id`` = "<library>::<term>" is what the agent and the user refer to.
Gene names: the ",weight" suffix some Enrichr libraries carry is stripped.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

# category -> libraries (spec §2A). Ignored for item selection: GTEx, Chromosome_Location, LINCS_*, Allen atlas.
CATEGORIES: dict[str, list[str]] = {
    "pathway": ["Reactome_Pathways_2024", "MSigDB_Hallmark_2020", "KEGG_2026"],
    "go": ["GO_Biological_Process_2026"],
    "disease": ["Jensen_DISEASES_Curated_2025", "GWAS_Catalog_2025"],
    "drug_target": ["DGIdb_Drug_Targets_2024"],
    "cell_marker": ["CellMarker_2024", "Azimuth_2023"],
    "other": ["SynGO_2024", "CORUM", "TRRUST_Transcription_Factors_2019", "miRTarBase_2017"],
}
OPTIONAL_LIBRARIES = {"KEGG_2026"}          # used if present in the bundle
CATEGORY_LABEL = {"pathway": "Pathways", "go": "GO biological process", "disease": "Disease gene sets",
                  "drug_target": "Drug targets", "cell_marker": "Cell markers", "other": "Other gene sets",
                  "tf": "TF regulons (DoRothEA A–C)", "lr": "Ligand–receptor pairs", "custom": "Custom gene sets"}
TF_CONFIDENCE = ("A", "B", "C")
LIB_CATEGORY = {lib: cat for cat, libs in CATEGORIES.items() for lib in libs}
MIN_PRESENT = 5


@dataclass(frozen=True)
class Item:
    item_id: str
    category: str
    library: str
    term: str
    genes: tuple[str, ...]
    signs: tuple[float, ...] | None = None      # TF regulons: mode of regulation per target (+1 / -1)

    def present(self, universe: set[str]) -> list[str]:
        return [g for g in self.genes if g in universe]

    def present_signs(self, universe: set[str]) -> list[float] | None:
        if self.signs is None:
            return None
        return [s for g, s in zip(self.genes, self.signs) if g in universe]


def item_id(library: str, term: str) -> str:
    return f"{library}::{term}"


def read_gmt(path: Path) -> list[tuple[str, list[str]]]:
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3 or not p[0]:
                continue
            genes = list(dict.fromkeys(g.split(",")[0].strip() for g in p[2:] if g.strip()))
            out.append((p[0], genes))
    return out


def load_dorothea(path: Path, confidence: tuple[str, ...] = TF_CONFIDENCE) -> list[Item]:
    """DoRothEA signed regulons, confidence A-C only: one item per TF; signs = mode of regulation."""
    import pandas as pd
    df = pd.read_csv(path)
    df = df[df["confidence"].isin(confidence)].drop_duplicates(["tf", "target"])
    out = []
    for tf, g in df.groupby("tf", sort=True):
        conf = "".join(sorted(set(g["confidence"])))
        out.append(Item(item_id("DoRothEA", tf), "tf", f"DoRothEA_{conf}", tf, tuple(g["target"].astype(str)),
                        tuple(float(np.sign(m)) or 1.0 for m in g["mor"])))
    return out


def file_sha(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


@dataclass
class KnowledgeBase:
    root: Path
    items: dict[str, Item] = field(default_factory=dict)
    versions: dict[str, str] = field(default_factory=dict)   # library -> sha256 prefix
    lr: dict = field(default_factory=dict)                    # item_id -> kdash.lr.LRPair

    @classmethod
    def load(cls, root: str | Path, libraries: Iterable[str] | None = None, lr: bool = True,
             tf: bool = True) -> "KnowledgeBase":
        root = Path(root)
        kb = cls(root)
        tf_path = root / "tf_regulons" / "dorothea_hs_signed.csv"
        if tf and tf_path.exists():
            kb.versions["tf_regulons/dorothea_hs_signed.csv"] = file_sha(tf_path)
            for it in load_dorothea(tf_path):
                kb.items[it.item_id] = it
        if lr and (root / "ligand_receptor").exists():
            from .lr import load_lr
            for f in sorted((root / "ligand_receptor").glob("*.csv")):
                kb.versions[f"ligand_receptor/{f.name}"] = file_sha(f)
            kb.lr = load_lr(root)
            for iid, p in kb.lr.items():
                kb.items[iid] = Item(iid, "lr", "+".join(p.sources), f"{p.ligand} → {p.receptor}", p.genes)
        libs = list(libraries) if libraries is not None else [l for ls in CATEGORIES.values() for l in ls]
        for lib in libs:
            path = root / f"{lib}.txt"
            if not path.exists() and lib in OPTIONAL_LIBRARIES:
                continue
            if not path.exists():
                raise FileNotFoundError(f"library {lib} not found in {root}")
            kb.versions[lib] = file_sha(path)
            cat = LIB_CATEGORY.get(lib, "other")
            for term, genes in read_gmt(path):
                iid = item_id(lib, term)
                kb.items[iid] = Item(iid, cat, lib, term, tuple(genes))
        return kb

    def add_custom(self, name: str, genes: Iterable[str]) -> Item:
        it = Item(item_id("custom", name), "custom", "custom", name, tuple(dict.fromkeys(genes)))
        self.items[it.item_id] = it
        return it

    def get(self, iid: str) -> Item:
        if iid not in self.items:
            raise KeyError(f"unknown item {iid!r}")
        return self.items[iid]

    def search(self, query: str, category: str | None = None, universe: set[str] | None = None,
               top: int = 30) -> list[dict]:
        words = [w for w in query.lower().split() if w]
        res = []
        for it in self.items.values():
            if category and it.category != category:
                continue
            t = it.term.lower()
            if it.category == "lr":
                t = t + " " + " ".join(g.lower() for g in it.genes)
            if not all(w in t for w in words):
                continue
            n_in = len(it.present(universe)) if universe is not None else None
            if it.category == "lr" and universe is not None:
                n_in = len(it.genes) if all(g in universe for g in it.genes) else 0
            score = sum(t.count(w) for w in words) - 0.001 * len(t)
            res.append((score, it, n_in))
        res.sort(key=lambda x: (-x[0], x[1].term))
        return [{"item_id": it.item_id, "category": it.category, "library": it.library, "term": it.term,
                 "n_genes": len(it.genes), "n_present": n} for _, it, n in res[:top]]

    def coverage(self, universe: set[str]) -> list[dict]:
        rows = {}
        for it in self.items.values():
            r = rows.setdefault(it.library, {"library": it.library, "category": it.category, "n_items": 0,
                                             "n_items_ge5": 0, "genes": set()})
            r["n_items"] += 1
            r["genes"].update(it.genes)
            if (it.category == "lr" and all(g in universe for g in it.genes)) or \
                    (it.category != "lr" and len(it.present(universe)) >= MIN_PRESENT):
                r["n_items_ge5"] += 1
        out = []
        for r in rows.values():
            g = r.pop("genes")
            out.append({**r, "n_genes": len(g), "n_genes_in_data": len(g & universe),
                        "pct_data_genes_covered": round(100 * len(g & universe) / max(len(universe), 1), 1)})
        return out
