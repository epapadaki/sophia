import importlib.util
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "package")]
DATA = ROOT / "data"
KB = Path(os.environ.get("KDASH_KB", DATA / "prior_knowledge"))


def data_path() -> Path:
    if os.environ.get("KDASH_DATA"):
        return Path(os.environ["KDASH_DATA"])
    h5 = DATA / "toy_AD_brain.h5ad"
    if h5.exists() and importlib.util.find_spec("h5py") is not None:
        return h5
    return DATA / "toy_AD_brain.npz"


@pytest.fixture(scope="session")
def ds():
    from kdash.io import load_dataset
    p = data_path()
    if not p.exists():
        pytest.skip(f"dataset not found: {p}")
    return load_dataset(p)


@pytest.fixture(scope="session")
def planted(ds):
    """Ground truth: used ONLY inside tests."""
    return ds.uns["planted_programs"]


@pytest.fixture(scope="session")
def ctx_celltype(ds):
    from kdash.scoring import ExpressionContext
    return ExpressionContext.from_dataset(ds, "cell_type", seed=0)


@pytest.fixture(scope="session")
def kb_markers():
    from kdash.knowledge import KnowledgeBase
    if not KB.exists():
        pytest.skip("knowledge folder not found")
    return KnowledgeBase.load(KB, ["CellMarker_2024"])


@pytest.fixture(scope="session")
def kb_all():
    from kdash.knowledge import KnowledgeBase
    if not KB.exists():
        pytest.skip("knowledge folder not found")
    return KnowledgeBase.load(KB)
