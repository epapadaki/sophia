"""Stage 3: ligand-receptor module."""
import numpy as np
import pandas as pd
import pytest

from kdash.lr import LRPair, load_lr, lr_scores
from kdash.scoring import ExpressionContext
from conftest import KB


@pytest.fixture(scope="module")
def lr_db():
    if not (KB / "ligand_receptor").exists():
        pytest.skip("ligand_receptor folder not found")
    return load_lr(KB)


def test_lr_loading_and_complexes(lr_db, ds):
    U = set(ds.var_names)
    src = pd.Series(["+".join(p.sources) for p in lr_db.values()]).value_counts()
    complete = sum(p.complete(U) for p in lr_db.values())
    print(f"\nLR pairs: {len(lr_db)} ({src.to_dict()}); complete in the dataset: {complete}")
    assert {"OmniPath", "CellPhoneDB", "OmniPath+CellPhoneDB"} <= set(src.index)
    # OmniPath complexes are split into subunits
    p = lr_db.get("LR::NRG2 → ERBB2_ERBB3")
    assert p is not None and p.receptor_genes == ("ERBB2", "ERBB3")
    # CellPhoneDB complexes (UniProt subunits) are mapped to gene symbols
    assert any(len(p.receptor_genes) > 1 and "CellPhoneDB" in p.sources for p in lr_db.values())
    # orientation: no CellPhoneDB ligand-receptor pair has a well-known receptor on the ligand side
    assert not any(p.ligand_genes == ("CXCR4",) for p in lr_db.values())


def _toy_ctx():
    """3 labels x 200 cells; L1 only in A, R1 only in B; complex receptor R2a+R2b with R2b only in C."""
    rng = np.random.default_rng(0)
    n = 600
    lab = np.repeat(["A", "B", "C"], 200)
    genes = ["L1", "R1", "R2a", "R2b", "N1", "N2"]
    X = rng.poisson(0.2, (n, len(genes))).astype(float)
    X[lab == "A", 0] += 3
    X[lab == "B", 1] += 3
    X[:, 2] += 2
    X[lab == "C", 3] += 3
    return ExpressionContext(np.log1p(X), genes, lab, seed=0)


def test_lr_permutation_finds_planted_pair():
    ctx = _toy_ctx()
    pairs = [LRPair("LR::L1 → R1", "L1", "R1", ("L1",), ("R1",), ("test",)),
             LRPair("LR::L1 → R2a_R2b", "L1", "R2a_R2b", ("L1",), ("R2a", "R2b"), ("test",))]
    df, skipped = lr_scores(ctx, pairs, n_perm=500)
    assert not skipped
    a = df[(df.item_id == "LR::L1 → R1")].set_index("pair")
    assert a.loc["A → B", "star"] and a.loc["A → B", "score"] == a["score"].max()
    assert not a.loc["B → A", "star"] and not a.loc["C → C", "star"]
    # complex: the minimum subunit decides; R2b is only in C, so A -> C is the best receiver
    c = df[(df.item_id == "LR::L1 → R2a_R2b")].set_index("pair")
    assert c["score"].idxmax() == "A → C"
    m = ctx.label_sum / ctx.n_label[:, None]
    assert np.isclose(c.loc["A → B", "receptor_mean"], min(m[1, 2], m[1, 3]))


def test_lr_missing_genes_are_skipped_and_reported():
    ctx = _toy_ctx()
    df, skipped = lr_scores(ctx, [LRPair("LR::L1 → ZZZ", "L1", "ZZZ", ("L1",), ("ZZZ",), ("test",))], n_perm=10)
    assert df.empty and "ZZZ" in skipped[0]["reason"]


def test_lr_reproducible_and_independent(lr_db, ctx_celltype):
    U = ctx_celltype.universe
    pairs = [p for p in lr_db.values() if p.complete(U)][:6]
    a, _ = lr_scores(ctx_celltype, pairs[:2], n_perm=200)
    b, _ = lr_scores(ctx_celltype, pairs, n_perm=200)
    b = b[b.item_id.isin(a.item_id)].reset_index(drop=True)
    assert np.allclose(a["score"], b["score"]) and np.allclose(a["p_perm"], b["p_perm"])
