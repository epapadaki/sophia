"""Two checks of the findings of a SOPHIA analysis, run on the same dataset:

  1. shared signal: findings that move together, and whether each one persists without the genes it shares with
     the other items of its group (kdash.shared);
  2. donors: whether each finding holds within the individual donors (kdash.donors).

Usage (PowerShell, from C:\\kdash_new\\kdash):
  python check_findings.py --data data\\uploads\\kamath2022_DA_neurons_sophia.h5ad --label author_cell_type
         --donor donor_id --results results_gene_sets.csv --out check_out

--results is the results_gene_sets.csv of the exported session. The output folder receives four CSV files and a
summary.txt; nothing else is changed.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "package")]

import pandas as pd  # noqa: E402

from kdash.donors import MIN_CELLS, per_donor  # noqa: E402
from kdash.io import load_dataset  # noqa: E402
from kdash.scoring import ExpressionContext  # noqa: E402
from kdash.shared import RHO_MIN, shared_signal  # noqa: E402
from kdash.stats import N_NULL  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--donor", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default="check_out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rho", type=float, default=RHO_MIN)
    ap.add_argument("--n-null", type=int, default=N_NULL)
    ap.add_argument("--min-cells", type=int, default=MIN_CELLS)
    a = ap.parse_args(argv)

    t0 = time.time()
    ds = load_dataset(a.data)
    for c in (a.label, a.donor):
        if c not in ds.obs.columns:
            sys.exit(f"column {c!r} not found; columns: {', '.join(map(str, ds.obs.columns))}")
    ctx = ExpressionContext.from_dataset(ds, a.label, seed=a.seed)
    res = pd.read_csv(a.results)
    res = res[res["category"] != "ligand_receptor"] if "category" in res else res
    print(f"dataset {ctx.n_cells} cells, {len(ctx.genes)} genes; findings: {int(res['star'].astype(bool).sum())}")

    items, retests = shared_signal(ctx, res, rho_min=a.rho, n_null=a.n_null)
    print("shared signal done")
    donors = per_donor(ctx, res, ds.obs[a.donor].to_numpy(), min_cells=a.min_cells)
    print("donors done")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items.to_csv(out / "shared_groups.csv", index=False)
    retests.to_csv(out / "shared_retests.csv", index=False)
    donors.to_csv(out / "donors.csv", index=False)
    lines = [f"cells {ctx.n_cells}, genes {len(ctx.genes)}, label {a.label}, donor {a.donor}, seed {a.seed}",
             f"rho_min {a.rho}, n_null {a.n_null}, min_cells per donor {a.min_cells}", "",
             "GROUPS (items with findings)"]
    for g, d in items.groupby("group"):
        lines.append(f"  group {g}: " + " | ".join(d["item_id"]))
    if len(retests):
        lines += ["", f"RE-TESTS without shared genes: {len(retests)}; persist: "
                  f"{int((retests['persists'] == True).sum())}; do not persist: "  # noqa: E712
                  f"{int((retests['persists'] == False).sum())}; not testable: "  # noqa: E712
                  f"{int(retests['persists'].isna().sum())}"]
    lines += ["", f"DONORS: findings {len(donors)}; same direction in all donors: "
              f"{int((donors['n_same_direction'] == donors['n_donors']).sum())}; sign test p < 0.05: "
              f"{int((donors['p_sign'] < 0.05).sum())}",
              f"donors per finding: min {donors['n_donors'].min()}, max {donors['n_donors'].max()}",
              "", f"time {time.time() - t0:.0f} s"]
    (out / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
