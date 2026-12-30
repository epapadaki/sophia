"""Shared signal among findings: items driven by the same genes are grouped and lose their finding once the shared
genes are removed; items with their own signal keep it."""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from kdash.scoring import ExpressionContext
from kdash.shared import shared_signal
from kdash.stats import score_items
from kdash.knowledge import Item


def _ctx(seed=0):
    rng = np.random.default_rng(seed)
    n_cells, n_genes = 600, 400
    X = rng.gamma(2.0, 0.5, size=(n_cells, n_genes))
    labels = np.array(["A"] * 200 + ["B"] * 200 + ["C"] * 200)
    X[labels == "A", 0:8] += 2.0          # "core": up in A
    X[labels == "B", 20:30] += 2.0        # independent signal: up in B
    genes = [f"G{i}" for i in range(n_genes)]
    return ExpressionContext(sp.csr_matrix(X), pd.Index(genes), pd.Series(labels)), genes


def _item(name, genes):
    return Item(item_id=f"T::{name}", category="pathway", library="T", term=name, genes=list(genes))


def test_shared_genes_are_grouped_and_retested():
    ctx, g = _ctx()
    core = g[0:8]
    items = [_item("core_plus_1", core + g[100:110]),          # core genes + noise
             _item("core_plus_2", core + g[200:210]),          # same core genes + other noise
             _item("own", g[20:30] + g[300:305])]              # own signal, no shared genes
    df, _ = score_items(ctx, items, n_null=200)
    assert df.loc[df.label == "A"].query("term != 'own'")["star"].all()
    items_df, ret = shared_signal(ctx, df, n_null=200)
    grp = items_df.set_index("item_id")["group"]
    assert grp["T::core_plus_1"] == grp["T::core_plus_2"] != grp["T::own"]
    r = ret[ret.label == "A"].set_index("item_id")
    assert set(r.loc["T::core_plus_1", "shared_genes"].split(", ")) == set(core)
    assert not r["persists"].any()                            # without the core genes, nothing is left in A
    assert "T::own" not in set(ret["item_id"])                # own group: not re-tested


def test_session_robustness_action_and_export(ds, kb_all):
    """The checks run as a logged session action, are cleared by a new run and go into the export."""
    import io, zipfile
    from kdash.session import Session
    from kdash.provenance import export_bundle as export_zip
    s = Session()
    s.ds, s.kb = ds, kb_all
    s.do("set_label", column="cell_type")
    ids = [i for i in kb_all.items if "Microglial" in kb_all.get(i).term][:3] + \
          [i for i in kb_all.items if kb_all.get(i).library == "MSigDB_Hallmark_2020"][:4]
    s.do("select", item_ids=ids)
    s.do("run", n_null=100)
    assert "donor" in s.donor_columns()[:1]
    rb = s.do("robustness", donor_col="donor")
    assert rb["params"]["donor_col"] == "donor" and rb["donors"] is not None
    assert len(rb["donors"]) == int(s.results["star"].sum())
    assert s.log[-1]["action"] == "robustness" and s.log[-1]["status"] == "ok"
    names = zipfile.ZipFile(io.BytesIO(export_zip(s))).namelist()
    assert "robustness_groups.csv" in names and "robustness_donors.csv" in names
    s.do("run", n_null=100)
    assert s.robust is None
