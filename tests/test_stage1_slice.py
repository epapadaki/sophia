"""Stage 1 (thin slice): scoring + one-vs-rest statistics on the toy dataset (label = cell_type).

T2: the planted DAM_up gene list (manual item) has its highest AUROC in Microglia, with '*'.
T3: real CellMarker_2024 marker items, one per cell type, chosen by a fixed rule written below (the
    '<cell type> Brain Human' term; the inhibitory neurons have no human-brain term with >= 5 genes in the data,
    so the 'GABAergic Neuron Brain Mouse' term is used): the correct label has the highest AUROC for >= 6 of 7.
"""
import numpy as np
import pandas as pd
import pytest

from kdash.knowledge import Item
from kdash.stats import auroc_wilcoxon, bh, score_items

T3_TERMS = {"Microglia": "Microglial Cell Brain Human", "Astrocyte": "Astrocyte Brain Human",
            "Oligodendrocyte": "Oligodendrocyte Brain Human", "OPC": "Oligodendrocyte Precursor Cell Brain Human",
            "ExN": "Excitatory Neuron Brain Human", "InN": "GABAergic Neuron Brain Mouse",
            "Endothelial": "Endothelial Cell Brain Human"}


def test_T2_planted_DAM_top_in_microglia(ctx_celltype, planted):
    it = Item("custom::planted DAM_up", "custom", "custom", "planted DAM_up", tuple(planted["DAM_up"]))
    df, skipped = score_items(ctx_celltype, [it], n_null=1000)
    assert not skipped
    top = df.sort_values("auroc", ascending=False).iloc[0]
    print("\nT2", df[["label", "auroc", "effect", "p_null", "fdr_null", "star"]].round(4).to_string(index=False))
    assert top["label"] == "Microglia"
    assert bool(top["star"]) and top["auroc"] >= 0.6


def test_T3_markers_identify_cell_types(ctx_celltype, kb_markers):
    items = [kb_markers.get("CellMarker_2024::" + t) for t in T3_TERMS.values()]
    df, skipped = score_items(ctx_celltype, items, n_null=1000)
    assert not skipped
    rows = []
    for ct, term in T3_TERMS.items():
        d = df[df["term"] == term].sort_values("auroc", ascending=False)
        rows.append({"cell_type": ct, "term": term, "n_present": int(d["n_present"].iloc[0]),
                     "top_label": d["label"].iloc[0], "auroc_true": float(d.loc[d["label"] == ct, "auroc"].iloc[0]),
                     "star_true": bool(d.loc[d["label"] == ct, "star"].iloc[0])})
    rep = pd.DataFrame(rows)
    print("\nT3\n" + rep.round(3).to_string(index=False))
    assert (rep["top_label"] == rep["cell_type"]).sum() >= 6


def test_reproducible_and_independent_of_other_items(ctx_celltype, kb_markers):
    a = kb_markers.get("CellMarker_2024::Astrocyte Brain Human")
    b = kb_markers.get("CellMarker_2024::Microglial Cell Brain Human")
    d1, _ = score_items(ctx_celltype, [a], n_null=200)
    d2, _ = score_items(ctx_celltype, [b, a], n_null=200)
    x = d2[d2["item_id"] == a.item_id].reset_index(drop=True)
    for c in ("auroc", "effect", "p_null"):
        assert np.allclose(d1[c].to_numpy(), x[c].to_numpy())


def test_skip_small_items(ctx_celltype):
    it = Item("custom::tiny", "custom", "custom", "tiny", ("APOE", "TREM2", "NOT_A_GENE"))
    df, skipped = score_items(ctx_celltype, [it], n_null=10)
    assert len(df) == 0 and skipped[0]["n_present"] == 2


def test_auroc_and_bh_basics():
    s = np.array([1, 2, 3, 4, 5, 6.0])
    lab = np.array([0, 0, 0, 1, 1, 1], bool)
    auc, p = auroc_wilcoxon(s, lab)
    assert auc == 1.0 and p < 0.1
    assert np.allclose(bh([0.01, 0.04, 0.03]), [0.03, 0.04, 0.04])


def test_effect_matches_cell_level_means(ctx_celltype, kb_markers):
    """The linear (label-sum) shortcut equals the mean of per-cell scores."""
    it = kb_markers.get("CellMarker_2024::Astrocyte Brain Human")
    pres = it.present(ctx_celltype.universe)
    w = ctx_celltype.item_weights(it.item_id, pres)
    s = ctx_celltype.cell_scores(w)
    mean_l, eff = ctx_celltype.label_effects(w[:, None])
    for i, lab in enumerate(ctx_celltype.label_names):
        m = ctx_celltype.codes == i
        assert np.isclose(mean_l[i, 0], s[m].mean())
        assert np.isclose(eff[i, 0], s[m].mean() - s[~m].mean())
