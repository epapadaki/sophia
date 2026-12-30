"""Stage 8: export a session and re-run it from its log.

The export is one JSON file: dataset (path, file sha, content sha), knowledge base (path, file sha of every library),
seed, label column, the full action log (timestamp, actor, user text, agent plan, user edits, parameters), the
selection with who added each item, the feedback, the interpretation and the results tables.

Re-run (``replay``) loads the same data and knowledge files, repeats every successful step in order with
actor = "replay", and compares each analysis run with the recorded one (fingerprint of item, label, AUROC, effect,
null p). Steps of a language model are not asked again (the answer would differ): the recorded plan and
interpretation are put back. Discovery and the template interpretation are deterministic and are recomputed.
"""
from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .session import Session

FORMAT = "kdash-session/1"
SKIP = {"restore_interpretation", "restore_discussion"}       # replay-only actions are re-created from the originals


def export_session(s: Session) -> dict:
    res = s.results.to_dict("records") if s.results is not None else None
    lr = s.lr_results.to_dict("records") if s.lr_results is not None and len(s.lr_results) else None
    return _clean({
        "format": FORMAT,
        "exported": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "seed": s.seed,
        "data": {"path": s.data_path, "file_sha": s.data_sha, "content_sha": s.content_sha},
        "knowledge": {"path": s.kb_path, "versions": s.kb.versions if s.kb else {}},
        "label_col": s.label_col,
        "selection": [{"item_id": i, "origin": s.origin.get(i, "user")} for i in s.selection],
        "run_params": s.run_params,
        "goal": s.goal,
        "feedback": s.feedback,
        "interpretation": s.interpretation.model_dump() if s.interpretation is not None else None,
        "chat": s.chat,
        "log": s.log,
        "results": res,
        "lr_results": lr,
    })


def save_session(s: Session, path: str | Path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(export_session(s), indent=1))
    return path


def replay(record: dict, data_path: str | None = None, kb_path: str | None = None,
           allow_other_data: bool = False, progress=None, planner_client=None) -> tuple[Session, dict]:
    """Re-run a saved session. Returns (new session, report)."""
    if record.get("format") != FORMAT:
        raise ValueError(f"not a kdash session file (format {record.get('format')!r})")
    steps = [r for r in record["log"] if r.get("status") == "ok" and r["action"] not in SKIP]
    s = Session(seed=int(record.get("seed", 0)))
    s.planner_client = planner_client
    report = {"steps": len(steps), "runs": [], "problems": [], "notes": []}
    for k, r in enumerate(steps):
        a, p = r["action"], dict(r.get("params") or {})
        if progress:
            progress(k, len(steps), f"step {k + 1}/{len(steps)}: {a}")
        if a == "load":
            p["data_path"] = data_path or p["data_path"]
            p["kb_path"] = kb_path or p["kb_path"]
            if not Path(p["data_path"]).exists():
                raise FileNotFoundError(f"dataset not found: {p['data_path']} (load it first, then re-run)")
            s.do("load", actor="replay", **p)
            rec = r.get("summary") or {}
            if rec.get("content_sha") and rec["content_sha"] != s.content_sha:
                msg = "the dataset is not the same as in the saved session (content fingerprint differs)"
                if not allow_other_data:
                    raise ValueError(msg)
                report["problems"].append(msg)
            elif rec.get("data_sha256") and rec["data_sha256"] != s.data_sha:
                report["notes"].append("same data, different file (e.g. .h5ad vs .npz copy): content fingerprint matches")
            diff = {k2: (v, s.kb.versions.get(k2)) for k2, v in (rec.get("libraries") or {}).items()
                    if s.kb.versions.get(k2) != v}
            if diff:
                report["problems"].append(f"{len(diff)} knowledge file(s) differ from the saved session: "
                                          + ", ".join(list(diff)[:6]))
        elif a == "plan":
            plan = (r.get("summary") or {}).get("plan")
            if plan is None:
                report["problems"].append(f"step {r['step']}: the plan was not recorded in full; skipped")
                continue
            s.do("restore_plan", actor="replay", plan=plan)
            report["notes"].append(f"step {r['step']}: plan of the {plan['planner']} planner restored, not asked again")
        elif a == "interpret":
            summ = r.get("summary") or {}
            if summ.get("interpreter") == "template":
                s.do("interpret", actor="replay", interpreter="template")
            elif summ.get("interpretation"):
                s.do("restore_interpretation", actor="replay", interpretation=summ["interpretation"])
                report["notes"].append(f"step {r['step']}: {summ['interpreter']} interpretation restored, not asked again")
        elif a == "discussion":
            summ = r.get("summary") or {}
            if summ.get("discussion"):          # PubMed and the model are not asked again
                s.do("restore_discussion", actor="replay", discussion=summ["discussion"])
                report["notes"].append(f"step {r['step']}: discussion ({summ.get('writer')}) restored, PubMed not asked again")
        elif a in ("chat", "chat_results", "chat_note"):
            pass                                    # conversation: restored below, the model is not asked again
        elif a == "run":
            out = s.do("run", actor="replay", **p)
            want = (r.get("summary") or {}).get("fingerprint")
            got = s.log[-1]["summary"].get("fingerprint")
            want_lr = (r.get("summary") or {}).get("lr_fingerprint")
            got_lr = s.log[-1]["summary"].get("lr_fingerprint")
            same = want == got and want_lr == got_lr
            report["runs"].append({"step": r["step"], "identical": same, "recorded": want, "replayed": got,
                                   "n_rows": len(out)})
            if not same:
                report["problems"].append(f"step {r['step']}: the run gave different numbers than recorded")
        elif a == "discover":
            out = s.do("discover", actor="replay", **p)
            want = sorted((r.get("summary") or {}).get("item_ids") or [])
            got = sorted(set(out["item_id"])) if len(out) else []
            if want != got:
                report["problems"].append(f"step {r['step']}: 'data suggests' gave other items than recorded")
        else:
            s.do(a, actor="replay", **p)
    s.chat = list(record.get("chat") or [])
    # the final results table against the exported one
    if record.get("results") is not None and s.results is not None:
        old = pd.DataFrame(record["results"])
        cols = ["item_id", "label", "auroc", "effect", "p_null", "fdr_null", "star"]
        a_, b_ = old[cols].sort_values(["item_id", "label"]).reset_index(drop=True), \
            s.results[cols].sort_values(["item_id", "label"]).reset_index(drop=True)
        same = a_.shape == b_.shape and (a_[["item_id", "label", "star"]].astype(str).values
                                         == b_[["item_id", "label", "star"]].astype(str).values).all() and \
            np.allclose(a_[["auroc", "effect", "p_null", "fdr_null"]].to_numpy(float),
                        b_[["auroc", "effect", "p_null", "fdr_null"]].to_numpy(float), rtol=0, atol=1e-12)
        report["final_table_identical"] = bool(same)
        if not same:
            report["problems"].append("the final results table differs from the exported one")
    report["identical"] = not report["problems"] and all(x["identical"] for x in report["runs"])
    if not report["runs"]:
        report["notes"].append("the saved session contains no analysis run, so there were no results to compare")
    if progress:
        progress(len(steps), len(steps), "done")
    return s, report


def _clean(x):
    """JSON-safe: numpy numbers, NaN -> None, tuples -> lists."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if not np.isfinite(v) else v
    if isinstance(x, pd.Timestamp):
        return x.isoformat()
    return x


def interpretation_markdown(s: Session) -> str:
    i = s.interpretation
    if i is None:
        return ""
    who = "fixed template (no language model)" if i.interpreter == "template" else f"{i.interpreter} ({i.model})"
    out = [f"# Interpretation ({who})", "", f"Goal: {s.goal or '(none)'}", f"Label column: {s.label_col}",
           f"Checked against the results table: {i.n_claims} claims, {len(i.issues)} problem(s).", ""]
    out += [f"- {x}" for x in i.issues] + ([""] if i.issues else [])
    if i.overall:
        out += [i.overall, ""]
    if i.agreement:
        out += [f"**Plan vs data:** {i.agreement}", ""]
    for n in i.labels:
        out += [f"## {n.label}", "", n.text, ""]
        out += [f"- {c.term}: AUROC {c.auroc:.3f}{' *' if c.star else ''}{'' if c.ok else ' (corrected: ' + c.problem + ')'}"
                for c in n.claims] + [""]
    if s.feedback:
        out += ["## Your feedback", ""] + [f"- {f['timestamp']} {f.get('label') or 'all'}: "
                                           f"{('(' + f['verdict'] + ') ') if f.get('verdict') else ''}{f['text']}"
                                           for f in s.feedback] + [""]
    return "\n".join(out)


N_FIGURE_ITEMS = 6


def figure_cells(s: Session, k: int = N_FIGURE_ITEMS) -> bytes | None:
    """Per cell, for figures outside the app: the stored embedding (first key, never recomputed), the label and
    the score of the k starred items with the largest |AUROC - 0.5| (gzipped CSV; None without results)."""
    import gzip
    from kdash.stats import item_cell_scores
    if s.results is None or not len(s.results) or s.ctx is None or not s.embeddings():
        return None
    r = s.results.assign(dist=(s.results["auroc"] - 0.5).abs())
    r = r[r["star"].astype(bool)] if r["star"].astype(bool).any() else r
    top = r.sort_values("dist", ascending=False).drop_duplicates("item_id")["item_id"].head(k).tolist()
    key, xy = s.embedding(None)
    out = pd.DataFrame({"x": np.round(xy[:, 0], 4), "y": np.round(xy[:, 1], 4), "label": s.ctx.labels.to_numpy()})
    for iid in top:
        try:
            out[f"score::{iid}"] = np.round(item_cell_scores(s.ctx, s.kb.get(iid))["score"].to_numpy(), 5)
        except (KeyError, ValueError):
            continue
    out.attrs["embedding"] = key
    return gzip.compress(f"# embedding: {key}\n".encode() + out.to_csv(index=False).encode())


def export_bundle(s: Session) -> bytes:
    """One zip with everything a person needs to report the analysis: tables, interpretation, session file."""
    import io
    import zipfile
    buf = io.BytesIO()
    rec = export_session(s)
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("session.json", json.dumps(rec, indent=1))
        if s.results is not None and len(s.results):
            z.writestr("results_gene_sets.csv", s.results.to_csv(index=False))
        if s.lr_results is not None and len(s.lr_results):
            z.writestr("results_ligand_receptor.csv", s.lr_results.to_csv(index=False))
        if s.skipped:
            z.writestr("skipped_items.csv", pd.DataFrame(s.skipped).to_csv(index=False))
        if s.suggestions is not None and len(s.suggestions):
            z.writestr("data_suggests.csv", s.suggestions.to_csv(index=False))
        # the review: which proposed items were kept, removed or added, and the scores of those removed,
        # so that the pre-review set can be compared with the post-review set outside the app
        if getattr(s, "review", None):
            z.writestr("review.json", json.dumps(_clean(s.review), indent=1, default=str))
        if getattr(s, "review_extra", None) is not None and len(s.review_extra):
            z.writestr("results_removed_items.csv", s.review_extra.to_csv(index=False))
        if getattr(s, "review_lr_extra", None) is not None and len(s.review_lr_extra):
            z.writestr("results_removed_ligand_receptor.csv", s.review_lr_extra.to_csv(index=False))
        rb = getattr(s, "robust", None)
        if rb:
            for name, key in (("robustness_groups.csv", "groups"), ("robustness_shared_genes.csv", "retests"),
                              ("robustness_donors.csv", "donors")):
                if rb.get(key) is not None and len(rb[key]):
                    z.writestr(name, rb[key].to_csv(index=False))
        cells = figure_cells(s)
        if cells is not None:
            z.writestr("figure_cells.csv.gz", cells)
        if s.interpretation is not None:
            z.writestr("interpretation.md", interpretation_markdown(s))
        if getattr(s, "discussion", None) is not None:
            z.writestr("discussion.md", s.discussion.markdown())
        z.writestr("log.csv", pd.DataFrame([{k: (json.dumps(v, default=str) if isinstance(v, (dict, list)) else v)
                                             for k, v in r.items()} for r in s.log]).to_csv(index=False))
        z.writestr("README.txt", "\n".join([
            "kdash export", f"exported: {rec['exported']}",
            f"dataset: {s.data_path}  (file sha {s.data_sha}, content {s.content_sha})",
            f"knowledge folder: {s.kb_path}  ({len(rec['knowledge']['versions'])} files, sha in session.json)",
            f"label column: {s.label_col}   seed: {s.seed}   run parameters: {json.dumps(s.run_params, default=str)}",
            "",
            "results_gene_sets.csv   one row per item x label: AUROC (ranking and colour), effect, Wilcoxon p (reported,",
            "                        not used to rank), competitive null p / z / BH-FDR within category, star, origin",
            "results_ligand_receptor.csv   ligand-receptor pairs per sender x receiver (permutation p, BH-FDR)",
            "data_suggests.csv       items found by screening the data (search-corrected FDR), if any are pending",
            "review.json             the review: proposed items (plan), data-driven suggestions, pre- and post-review sets",
            "results_removed_items.csv   scores of the proposed items the researcher removed (for the comparison)",
            "figure_cells.csv.gz     per cell: stored embedding, label, score of the top starred items (for figures)",
            "robustness_groups.csv   items with findings grouped by the correlation of their per-cell scores",
            "robustness_shared_genes.csv   each finding of a group re-tested without the genes shared with the group",
            "robustness_donors.csv   each finding: AUROC within each donor, same-direction count, sign test",
            "interpretation.md       the assistant's interpretation and the checks against the table",
            "discussion.md           paper-style discussion with PubMed references (if written)",
            "session.json            everything needed to re-run the session in kdash (Provenance -> Re-run)",
            "log.csv                 every step: time, actor (user / agent / replay), action, parameters, status"]))
    return buf.getvalue()
