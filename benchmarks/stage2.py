"""Stage 2 benchmark: writes CSVs for the paper into benchmarks/results/.
Usage: python benchmarks/stage2.py [path/to/toy_AD_brain.h5ad] [path/to/prior_knowledge]"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "package"))

import pandas as pd  # noqa: E402

from kdash.benchmarks_lib import t4_random_go, t5_subtype  # noqa: E402
from kdash.io import load_dataset  # noqa: E402
from kdash.knowledge import KnowledgeBase  # noqa: E402
from kdash.scoring import ExpressionContext  # noqa: E402

data = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "toy_AD_brain.h5ad"
kbp = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data" / "prior_knowledge"
out = ROOT / "benchmarks" / "results"
out.mkdir(parents=True, exist_ok=True)
t0 = time.time()
ds = load_dataset(data)
kb = KnowledgeBase.load(kbp)
pd.DataFrame(kb.coverage(set(ds.var_names))).to_csv(out / "T1_library_coverage.csv", index=False)
ctx = ExpressionContext.from_dataset(ds, "cell_type")
t4 = t4_random_go(ctx, kb)
t4.to_csv(out / "T4_random_go.csv", index=False)
head, full = t5_subtype(ds, kb)
head.to_csv(out / "T5_dam_top20.csv", index=False)
full.to_csv(out / "T5_dam_all_items.csv", index=False)
print(f"T4: {int(t4['star'].sum())}/{len(t4)} starred; T5: best keyword item at rank "
      f"{int(full.loc[full['keyword_match'], 'rank'].min())}; written to {out} in {time.time() - t0:.0f} s")
