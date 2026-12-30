"""Stage 4: TF regulons (DoRothEA A-C, signed activity)."""
import numpy as np
import pandas as pd

from kdash.knowledge import Item
from kdash.scoring import ExpressionContext
from kdash.stats import score_items


def test_dorothea_loading(kb_all, ds):
    tfs = [it for it in kb_all.items.values() if it.category == "tf"]
    U = set(ds.var_names)
    n5 = sum(len(it.present(U)) >= 5 for it in tfs)
    print(f"\nTF regulons: {len(tfs)} (A-C); with >= 5 targets in the dataset: {n5}")
    assert len(tfs) > 200 and n5 > 150
    assert all(it.signs is not None and len(it.signs) == len(it.genes) for it in tfs)
    assert all(set(it.signs) <= {1.0, -1.0} for it in tfs)
    assert all(set(it.library.split("_")[1]) <= set("ABC") for it in tfs)


def _signed_ctx():
    rng = np.random.default_rng(1)
    lab = np.repeat(["A", "B"], 300)
    genes = [f"G{i}" for i in range(400)]
    X = rng.poisson(1.0, (600, 400)).astype(float)
    X[lab == "A", :10] += 3      # activated targets up in A
    X[lab == "B", 10:20] += 3    # repressed targets up in B (i.e. down in A)
    return ExpressionContext(np.log1p(X), genes, lab, seed=0)


def test_signed_activity_direction():
    ctx = _signed_ctx()
    g = tuple(f"G{i}" for i in range(20))
    right = Item("TF::X", "tf", "test", "X", g, tuple([1.0] * 10 + [-1.0] * 10))
    wrong = Item("TF::Y", "tf", "test", "Y", g, tuple([-1.0] * 10 + [1.0] * 10))
    df, _ = score_items(ctx, [right, wrong], n_null=200)
    a = df.set_index(["term", "label"])
    assert a.loc[("X", "A"), "auroc"] > 0.95 and a.loc[("X", "A"), "star"]
    assert a.loc[("Y", "A"), "auroc"] < 0.05 and a.loc[("Y", "A"), "effect"] < 0
    # an unsigned score of the same 20 genes cancels out (no direction) -> signs matter
    flat = Item("custom::Z", "custom", "test", "Z", g)
    d2, _ = score_items(ctx, [flat], n_null=0)
    assert abs(d2.set_index("label").loc["A", "auroc"] - 0.5) < abs(a.loc[("X", "A"), "auroc"] - 0.5)


def test_toy_tfs_point_to_the_right_cells(kb_all, ctx_celltype):
    want = {"SPI1": "Microglia", "SOX10": "Oligodendrocyte"}
    items = [kb_all.get(f"DoRothEA::{t}") for t in want]
    df, _ = score_items(ctx_celltype, items, n_null=1000)
    for tf, ct in want.items():
        d = df[df["term"] == tf].sort_values("auroc", ascending=False)
        print(f"\n{tf}: top label {d['label'].iloc[0]} AUROC {d['auroc'].iloc[0]:.3f} star {d['star'].iloc[0]}")
        assert d["label"].iloc[0] == ct and bool(d["star"].iloc[0])


def test_min_present_setting(ctx_celltype, kb_all):
    it = kb_all.get("DoRothEA::SOX10")
    n = len(it.present(ctx_celltype.universe))
    df, sk = score_items(ctx_celltype, [it], n_null=0, min_present=n + 1)
    assert df.empty and sk[0]["n_present"] == n
