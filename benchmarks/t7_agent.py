"""T7: the agent end to end on the toy data. Uses Gemini/Claude if a key is set, else the keyword planner.

    python benchmarks/t7_agent.py            # writes benchmarks/results/T7_*.csv and T7_interpretation.json
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "package"))

from kdash.benchmarks_lib import T7_TEXT, t7_agent  # noqa: E402
from kdash.session import Session  # noqa: E402

try:
    import h5py  # noqa: F401
    data = ROOT / "data" / "toy_AD_brain.h5ad"
except ImportError:
    data = ROOT / "data" / "toy_AD_brain.npz"
out = ROOT / "benchmarks" / "results"
out.mkdir(parents=True, exist_ok=True)
t = time.time()
s = Session()
s.do("load", data_path=str(data), kb_path=str(ROOT / "data" / "prior_knowledge"))
s.do("set_label", column="cell_type")
r = t7_agent(s, T7_TEXT)
r["plan"].to_csv(out / "T7_agent_plan.csv", index=False)
r["themes"].to_csv(out / "T7_themes.csv", index=False)
r["suggestions"].to_csv(out / "T7_data_suggests.csv", index=False)
s.results.to_csv(out / "T7_results.csv", index=False)
(out / "T7_interpretation.json").write_text(json.dumps(r["interpretation"].model_dump(), indent=2))
(out / "T7_log.json").write_text(json.dumps(s.log, indent=2, default=str))
print(f"T7 planner: {r['planner']} {r['model'] or ''}; {len(r['plan'])} items in the plan")
print(r["themes"].to_string(index=False))
print(f"interpretation: {r['interpretation'].n_claims} claims, {len(r['interpretation'].issues)} problem(s)")
print(f"written to {out} in {time.time() - t:.0f} s")
