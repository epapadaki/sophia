"""Stage 2: all gene-set libraries, the competitive null on many items, T1, T4, T5."""
import numpy as np
import pandas as pd

from kdash.benchmarks_lib import t4_random_go, t5_subtype
from kdash.knowledge import CATEGORIES, OPTIONAL_LIBRARIES
from kdash.stats import score_items, screen_items


def test_T1_all_libraries_load(kb_all, ds):
    cov = pd.DataFrame(kb_all.coverage(set(ds.var_names))).sort_values(["category", "library"])
    print("\nT1\n" + cov.to_string(index=False))
    expected = {l for ls in CATEGORIES.values() for l in ls} - OPTIONAL_LIBRARIES
    assert expected <= set(cov["library"])
    assert (cov["n_items"] > 0).all() and (cov["n_items_ge5"] > 0).all()
    # ',weight' suffixes are stripped: no gene name contains a comma
    assert not any("," in g for it in kb_all.items.values() for g in it.genes)


def test_T4_random_go_false_positives(ctx_celltype, kb_all):
    df = t4_random_go(ctx_celltype, kb_all, n=50, seed=0)
    frac = df["star"].mean()
    print(f"\nT4: {int(df['star'].sum())} of {len(df)} item x label cells starred ({100 * frac:.1f}%)")
    assert df["item_id"].nunique() == 50
    assert frac < 0.05


def test_T5_dam_subtype(ds, kb_all):
    head, full = t5_subtype(ds, kb_all, top=20)
    print("\nT5 top 20 for DAM (microglia only)\n" +
          head[["rank", "library", "term", "n_present", "auroc", "fdr_null", "star", "overlap_planted",
                "keyword_match"]].round(3).to_string(index=False))
    first = full.loc[full["keyword_match"], "rank"].min()
    print(f"best keyword-matching item at rank {first}; {int(head['keyword_match'].sum())} of the top 20 match")
    assert first <= 10
    assert head["keyword_match"].sum() >= 5
    assert head.loc[head["keyword_match"], "star"].sum() >= 3


def test_screen_matches_full_statistics(ctx_celltype, kb_all):
    its = [kb_all.get("CellMarker_2024::Astrocyte Brain Human"), kb_all.get("Reactome_Pathways_2024::DAP12 Signaling")]
    a = screen_items(ctx_celltype, its).sort_values(["item_id", "label"]).reset_index(drop=True)
    b, _ = score_items(ctx_celltype, its, n_null=0)
    b = b.sort_values(["item_id", "label"]).reset_index(drop=True)
    assert np.allclose(a["auroc"], b["auroc"]) and np.allclose(a["effect"], b["effect"])
