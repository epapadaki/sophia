"""Re-run a saved SOPHIA session, run the robustness checks and write the full report, in one command.

Usage (PowerShell, from C:\\kdash_new\\kdash):
  python rerun_case.py
By default the session file is case_study\\session.json (else session.json in Downloads), the donor column donor_id and the report
C:\\kdash_new\\case_rerun.zip. Other values: --session PATH --donor COLUMN --out PATH.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "package")]

from kdash.provenance import export_bundle, replay  # noqa: E402


def _default_session() -> Path:
    here = ROOT / "case_study" / "session.json"          # the session of the case study, shipped with the code
    if here.exists():
        return here
    return Path(os.environ.get("USERPROFILE", str(Path.home()))) / "Downloads" / "session.json"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=str(_default_session()))
    ap.add_argument("--data", default=None, help="the dataset, if not at the path recorded in the session")
    ap.add_argument("--donor", default="donor_id")
    ap.add_argument("--out", default=str(ROOT.parent / "case_rerun.zip"))
    a = ap.parse_args(argv)

    sess = Path(a.session)
    if not sess.exists():
        sys.exit(f"STOP: the session file was not found: {sess}\n"
                 f"Download session.json from the chat into Downloads, or give its path with --session.")
    record = json.loads(sess.read_text(encoding="utf-8"))
    n_runs = sum(1 for r in record.get("log", []) if r.get("action") == "run" and r.get("status") == "ok")
    print(f"session: {sess}  ({len(record.get('log', []))} logged steps, {n_runs} analysis run(s))")
    if not n_runs:
        sys.exit("STOP: this session file has no analysis run. Use the session.json of the case study.")

    t0 = time.time()

    def prog(i, n, msg):
        print(f"  [{time.time() - t0:5.0f} s] {msg}", flush=True)

    try:
        s, report = replay(record, data_path=a.data, progress=prog)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"STOP: {e}")
    print(f"re-run: {report['steps']} steps; analysis runs identical: "
          f"{sum(r['identical'] for r in report['runs'])}/{len(report['runs'])}; "
          f"final table identical: {report.get('final_table_identical')}")
    for x in report["problems"] + report["notes"]:
        print("  -", x)

    if a.donor and a.donor not in s.ds.obs.columns:
        print(f"note: no column {a.donor!r}; donors are not checked. Columns: {', '.join(map(str, s.ds.obs.columns))}")
        a.donor = None
    print("robustness checks ...", flush=True)
    s.do("robustness", actor="user", donor_col=a.donor)
    rb = s.robust
    rt, dn = rb["retests"], rb["donors"]
    print(f"  groups: {rb['groups']['group'].nunique() if len(rb['groups']) else 0}; "
          f"persist without shared genes: {int((rt['persists'] == True).sum()) if len(rt) else 0}/{len(rt)}; "  # noqa: E712
          f"consistent across donors: {int((dn['p_sign'] < 0.05).sum()) if dn is not None else '-'}"
          f"/{len(dn) if dn is not None else '-'}")

    out = Path(a.out)
    out.write_bytes(export_bundle(s))
    print(f"\nDONE in {time.time() - t0:.0f} s. Send this file: {out}")


if __name__ == "__main__":
    main()
