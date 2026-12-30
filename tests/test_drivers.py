"""The genes behind a result: per-gene shifts add up to the item's mean-score difference direction, and the listed
drivers push the score the way the AUROC goes."""
import numpy as np

from kdash.stats import drivers_text, gene_shifts


def test_drivers_text_direction_and_sign():
    pres = ["A", "B", "C", "D"]
    sh = np.array([1.5, -0.4, 0.3, 0.0])
    assert drivers_text(pres, sh, 0.9) == "A +1.50 · C +0.30"
    assert drivers_text(pres, sh, 0.2) == "B -0.40"
    assert drivers_text(pres, -sh, 0.2, signs=[1, 1, -1, 1]).startswith("A -1.50 · C(−) -0.30")


def test_gene_shifts_match_label_means(ctx_celltype):
    ctx = ctx_celltype
    genes = list(ctx.universe)[:6]
    d = gene_shifts(ctx, genes, None, 0)
    idx = ctx.idx(genes)
    X = ctx.X[:, idx].toarray() if hasattr(ctx.X, "toarray") else np.asarray(ctx.X[:, idx])
    m_l = X[ctx.codes == 0].mean(axis=0); m_r = X[ctx.codes != 0].mean(axis=0)
    assert np.allclose(d, m_l - m_r)
    d2 = gene_shifts(ctx, genes, [-1] * 6, 0)
    assert np.allclose(d2, -(m_l - m_r))


def test_matrix_has_one_header_row_per_category(ctx_celltype, kb_all):
    import sys
    sys.path.insert(0, "web/backend")
    import figures as F
    from kdash.stats import score_items
    ids = ["CellMarker_2024::Microglial Cell Brain Human", "GO_Biological_Process_2026::Synapse Pruning (GO:0098883)",
           "DoRothEA::SPI1"]
    df, _ = score_items(ctx_celltype, [kb_all.get(i) for i in ids if i in kb_all.items], n_null=20)
    fig = F.summary_matrix(df, ctx_celltype.label_names)
    names = [a["text"] for a in fig["layout"]["annotations"] if a["text"].startswith("<b>")]
    assert len(names) == df["category"].nunique() and len(set(names)) == len(names)
    assert fig["item_ids"] == list(dict.fromkeys(fig["item_ids"])) and len(fig["item_ids"]) == df["item_id"].nunique()
    assert all(a["x"] < 0.5 for a in fig["layout"]["annotations"])     # headers (and the legend) on the left only
