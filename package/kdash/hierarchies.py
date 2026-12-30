"""Official hierarchies for the Browse tab (read from files in prior_knowledge/hierarchies/, nothing invented).

* KEGG: kegg_br08901.json (KEGG BRITE br08901, "KEGG pathway maps"): class › subclass for each map name.
* Reactome: ReactomePathways.txt (id, name, species) + ReactomePathwaysRelation.txt (parent, child), human only:
  top-level pathway › its child on the way down to the pathway.
* GO: go-basic.obo (is_a only): level-1 term › level-2 term below the root of the term's namespace. Where a term sits
  under several level-1 terms, the most specific branch wins (fewest descendants), so "immune system process" is
  preferred to "cellular process".
Each function returns {normalised name or GO id: "Level 1 › Level 2"}; a term not found stays in A–Z.
"""
from __future__ import annotations

import collections
import json
import re
from functools import lru_cache
from pathlib import Path

GO_ROOTS = {"GO:0008150": "biological_process", "GO:0005575": "cellular_component", "GO:0003674": "molecular_function"}


def norm(name: str) -> str:
    """Case and punctuation-insensitive key, so 'FC GAMMA R-MEDIATED...' matches 'Fc gamma R-mediated...'."""
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


@lru_cache(maxsize=4)
def kegg(folder: str) -> dict[str, str]:
    p = Path(folder) / "kegg_br08901.json"
    if not p.exists():
        return {}
    out = {}
    for a in json.loads(p.read_text())["children"]:
        for b in a["children"]:
            for c in b.get("children", []):
                name = re.sub(r"^\d+\s+", "", c["name"])
                out[norm(name)] = f"{a['name']} › {b['name']}"
    return out


@lru_cache(maxsize=4)
def reactome(folder: str) -> dict[str, str]:
    f = Path(folder)
    pw, rel = f / "ReactomePathways.txt", f / "ReactomePathwaysRelation.txt"
    if not (pw.exists() and rel.exists()):
        return {}
    name, ids_by_name = {}, collections.defaultdict(list)
    for line in pw.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and parts[2] == "Homo sapiens":
            name[parts[0]] = parts[1]
            ids_by_name[norm(parts[1])].append(parts[0])
    parents = collections.defaultdict(list)
    for line in rel.read_text().splitlines():
        p, c = (line.split("\t") + [""])[:2]
        if p in name and c in name:
            parents[c].append(p)

    def path_to_root(i: str) -> list[str]:          # shortest path, deterministic
        best, frontier, seen = None, [[i]], {i}
        while frontier and best is None:
            nxt = []
            for path in sorted(frontier):
                ps = sorted(parents.get(path[-1], []))
                if not ps:
                    best = path
                    break
                for p in ps:
                    if p not in seen:
                        seen.add(p)
                        nxt.append(path + [p])
            frontier = nxt
        return list(reversed(best or [i]))

    out = {}
    for key, ids in ids_by_name.items():
        path = path_to_root(sorted(ids)[0])
        top = name[path[0]]
        out[key] = f"{top} › {name[path[1]]}" if len(path) > 2 else top
    return out


@lru_cache(maxsize=2)
def _go(folder: str):
    p = Path(folder) / "go-basic.obo"
    if not p.exists():
        return None
    names, ns, parents, regulates = {}, {}, collections.defaultdict(set), {}
    cur, obsolete = None, False
    for line in p.open(encoding="utf-8"):
        line = line.rstrip("\n")
        if line == "[Term]":
            cur, obsolete = {}, False
            continue
        if line.startswith("[") and line.endswith("]"):
            cur = None
            continue
        if cur is None or not line:
            continue
        k, _, v = line.partition(": ")
        if k == "id":
            cur["id"] = v
        elif k == "name":
            names[cur["id"]] = v
        elif k == "namespace":
            ns[cur["id"]] = v
        elif k == "is_a":
            parents[cur["id"]].add(v.split(" ")[0])
        elif k == "relationship":
            rel, tgt = (v.split(" ") + ["", ""])[:2]
            if rel == "part_of":
                parents[cur["id"]].add(tgt)
            elif rel in ("regulates", "positively_regulates", "negatively_regulates"):
                regulates[cur["id"]] = tgt
        elif k == "is_obsolete" and v == "true":
            names.pop(cur["id"], None)
    children = collections.defaultdict(set)
    for c, ps in parents.items():
        for q in ps:
            children[q].add(c)

    @lru_cache(maxsize=None)
    def anc(t: str) -> frozenset:
        out = set()
        for q in parents.get(t, ()):
            out.add(q)
            out |= anc(q)
        return frozenset(out)

    @lru_cache(maxsize=None)
    def n_desc(t: str) -> int:
        seen, stack = set(), [t]
        while stack:
            for c in children.get(stack.pop(), ()):
                if c not in seen:
                    seen.add(c)
                    stack.append(c)
        return len(seen)

    return names, ns, children, anc, n_desc, regulates


GENERIC = {"GO:0009987", "GO:0065007", "GO:0008152", "GO:0110165"}   # cellular process, biological regulation,
#                                                                   metabolic process, cellular anatomical structure


def go_group(folder: str, go_id: str, _depth: int = 0) -> str | None:
    g = _go(folder)
    if g is None:
        return None
    names, ns, children, anc, n_desc, regulates = g
    if go_id not in names:
        return None
    if go_id in regulates and _depth < 3:            # "regulation of X" sits with X
        tg = go_group(folder, regulates[go_id], _depth + 1)
        if tg:
            return tg
    root = next((r for r, n in GO_ROOTS.items() if n == ns.get(go_id)), None)
    if root is None or go_id == root:
        return None
    A = anc(go_id) | {go_id}
    l1 = [t for t in children[root] if t in A and t in names]
    if not l1:
        return None
    t1 = min(l1, key=lambda t: (t in GENERIC, n_desc(t), t))
    l2 = [t for t in children[t1] if t in A and t in names]
    if not l2 or t1 == go_id:
        return names[t1]
    t2 = min(l2, key=lambda t: (t in GENERIC, n_desc(t), t))
    return f"{names[t1]} › {names[t2]}" if t2 != go_id else names[t1]
