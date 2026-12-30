"""Stage 9: stored embedding (never computed), zip export, page sections."""
import io
import json
import zipfile

import numpy as np

from kdash.provenance import export_bundle, interpretation_markdown
from kdash.session import Session

from conftest import KB, data_path


def _sess():
    s = Session()
    s.do("load", data_path=str(data_path()), kb_path=str(KB))
    s.do("set_label", column="cell_type")
    return s


def test_embedding_is_read_not_computed():
    s = _sess()
    keys = s.embeddings()
    assert keys[0] == "X_umap_baseline" and "X_pca_baseline" in keys          # UMAP first, PCA last
    key, xy = s.embedding()
    assert np.array_equal(xy, np.asarray(s.ds.obsm["X_umap_baseline"])[:, :2])
    s.ds.obsm.clear()
    assert s.embeddings() == []


def test_bundle_has_everything():
    s = _sess()
    s.do("select", item_ids=["DoRothEA::SPI1", "CellMarker_2024::Microglial Cell Brain Human"])
    s.do("run", n_null=300)
    s.do("feedback", text="looks right")
    s.do("interpret", actor="agent", interpreter="template")
    z = zipfile.ZipFile(io.BytesIO(export_bundle(s)))
    names = set(z.namelist())
    assert {"session.json", "results_gene_sets.csv", "interpretation.md", "log.csv", "README.txt"} <= names
    assert json.loads(z.read("session.json"))["format"] == "kdash-session/1"
    md = z.read("interpretation.md").decode()
    assert "## Microglia" in md and "SPI1" in md and "looks right" in md
    assert md == interpretation_markdown(s)
