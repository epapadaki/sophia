"""Stage 6: "data suggests" - screen, shortlist, null, search-corrected FDR, checkpoint."""
import inspect
import re

import numpy as np

import kdash.discovery as disc
from kdash.benchmarks_lib import T5_KEYWORDS
from kdash.discovery import discover
from kdash.scoring import ExpressionContext
from kdash.session import Session

from conftest import KB, data_path


def test_discovery_never_reads_validation_columns():
    src = inspect.getsource(disc)
    assert "planted" not in src and ".obs" not in src and "uns[" not in src


def test_shuffled_labels_suggest_nothing(ds, kb_all):
    lab = ds.obs["cell_type"].astype(str).to_numpy().copy()
    np.random.default_rng(0).shuffle(lab)
    ctx = ExpressionContext(ds.X, ds.var_names, lab, seed=0)
    d, info = discover(ctx, kb_all, categories=("go", "pathway"))
    print(f"\nshuffled labels: {info['n_screened_total']} screened, {info['n_shortlist']} shortlisted, {len(d)} suggested")
    assert len(d) == 0


def test_dam_subtype_is_found(ds, kb_all):
    """T5 in discovery form: microglia split by the planted state (built here, in the test only)."""
    m = (ds.obs["cell_type"] == "Microglia").to_numpy()
    ctx = ExpressionContext(ds.X[m], ds.var_names, ds.obs.loc[m, "gt_state"].astype(str).to_numpy(), seed=0)
    d, _ = discover(ctx, kb_all, categories=("go", "pathway", "disease"), per_label=2)
    dam = d[d["label"] == "DAM"]
    hits = [t for t in dam["term"] if re.search(T5_KEYWORDS, t, re.I)]
    print(f"\nDAM suggestions: {list(dam['term'])}")
    assert len(dam) >= 3 and len(hits) >= 2


def test_cell_types_and_checkpoint():
    s = Session()
    s.do("load", data_path=str(data_path()), kb_path=str(KB))
    s.do("set_label", column="cell_type")
    s.do("select", item_ids=["CellMarker_2024::Microglial Cell Brain Human"])
    d = s.do("discover", actor="agent", categories=["cell_marker", "go"], n_null=300)
    assert "CellMarker_2024::Microglial Cell Brain Human" not in set(d["item_id"])          # already selected
    for lab, stem in [("Microglia", r"microgl|myeloid|macrophage"), ("Astrocyte", "astrocyte"),
                      ("OPC", "oligodendrocyte (progenitor|precursor)")]:
        top = d[(d["label"] == lab) & (d["category"] == "cell_marker")]["term"].tolist()
        assert top and re.search(stem, top[0], re.I), (lab, top)
    assert (d["auroc"] >= 0.6).all() and (d["fdr_search"] < 0.05).all()
    assert s.selection == ["CellMarker_2024::Microglial Cell Brain Human"]                   # nothing added yet
    pick = d["item_id"].iloc[:2].tolist()
    s.do("approve_suggestions", item_ids=pick)
    assert s.selection[1:] == pick and s.suggestions is None
    s.do("run", n_null=50)
    org = s.results.drop_duplicates("item_id").set_index("item_id")["origin"]
    assert org["CellMarker_2024::Microglial Cell Brain Human"] == "user" and (org[pick] == "data suggests").all()
    acts = [(r["actor"], r["action"]) for r in s.log]
    assert ("agent", "discover") in acts and ("user", "approve_suggestions") in acts
