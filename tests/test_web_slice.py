"""Stage 1 web slice: load -> label -> select -> run -> results/item over HTTP (no browser needed)."""
import json
import urllib.parse
import socket
import threading
import time
import urllib.request

import pytest

uvicorn = pytest.importorskip("uvicorn")
pytest.importorskip("starlette")

from conftest import KB, data_path  # noqa: E402


@pytest.fixture(scope="module")
def base():
    from web.backend.main import app
    from web.backend.state import STATE
    STATE.__init__()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=srv.run, daemon=True).start()
    while not srv.started:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True


def api(base, path, body=None):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 method="POST" if body is not None else "GET", headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=600).read())


def job(base, path, body):
    j = api(base, path, body)["job"]
    while True:
        v = api(base, f"/api/jobs/{j}")
        if v["status"] != "running":
            assert v["status"] == "done", v
            return v["result"]
        time.sleep(0.2)


def test_slice_over_http(base):
    assert b"SOPHIA" in urllib.request.urlopen(base + "/").read()
    job(base, "/api/load", {"data_path": str(data_path()), "kb_path": str(KB)})
    st = api(base, "/api/state")
    assert st["loaded"] and st["label_col"] == "cell_type"
    # every searchable category is offered in the Category menu, ligand-receptor pairs included
    assert {"pathway", "go", "disease", "drug_target", "cell_marker", "other", "tf", "lr"} <= {c["key"] for c in st["categories"]}
    assert not any(c["column"].startswith("gt_") for c in st["label_columns"])
    hits = api(base, "/api/items/search?q=microglial%20brain%20human")["results"]
    assert hits and hits[0]["n_present"] >= 5
    api(base, "/api/selection", {"add": [hits[0]["item_id"]]})
    api(base, "/api/custom", {"name": "pasted", "genes": "GFAP AQP4 SLC1A3 ALDH1L1 SLC1A2 S100B"})
    lr = [h for h in api(base, "/api/items/search?q=&category=lr&top=300")["results"] if h["n_present"]][:3]
    api(base, "/api/selection", {"add": [h["item_id"] for h in lr] + ["DoRothEA::SPI1", "DoRothEA::SOX10"]})
    job(base, "/api/run", {"n_null": 100, "n_perm": 100, "min_pct": 0.05, "min_present": 5})
    r = api(base, "/api/results")
    assert r["figure"]["data"] and len(r["figure"]["item_ids"]) == 4 and r["csv"].startswith("item_id")
    assert r["tf_figure"]["data"] and r["params"]["min_pct"] == 0.05
    tf = api(base, "/api/item?item_id=" + urllib.parse.quote("DoRothEA::SPI1"))
    assert tf["dotplot"]["data"] and "targets" in tf["dotplot"]["layout"]["title"]["text"]
    assert r["has_lr"]
    l = api(base, "/api/lr?senders=Microglia|Astrocyte&receivers=ExN&scale=pair")
    assert l["lr"] and l["n_rows"] == 3 * 2 and l["figure"]["data"] and l["csv"].startswith("ligand")
    it = api(base, "/api/item?item_id=" + urllib.parse.quote(hits[0]["item_id"]))
    assert it["dotplot"]["data"] and it["violin"]["data"] and len(it["stats"]) == 7
    # switch the label column: results are cleared, labels change
    cols = [c["column"] for c in api(base, "/api/state")["label_columns"]]
    if "leiden_baseline" in cols:
        st = api(base, "/api/label", {"column": "leiden_baseline"})
        assert st["label_col"] == "leiden_baseline" and not st["has_results"]
    log = api(base, "/api/log")["log"]
    assert [r["action"] for r in log][:2] == ["load", "set_label"]


def test_plan_checkpoint_over_http(base):
    job(base, "/api/agent/plan", {"goal": "myelination", "per_category": 2})
    st = api(base, "/api/state")
    plan = st["plan"]
    assert plan and plan["planner"] in ("heuristic", "claude") and plan["items"]
    ids = [i["item_id"] for i in plan["items"]][:2]
    r = api(base, "/api/agent/approve", {"item_ids": ids, "replace": True})
    assert [x["item_id"] for x in r["selection"]] == ids
    st = api(base, "/api/state")
    assert st["plan"] is None and [x["item_id"] for x in st["selection"]] == ids
    log = api(base, "/api/log")
    acts = [(x["actor"], x["action"]) for x in (log["log"] if isinstance(log, dict) else log)]
    assert ("agent", "plan") in acts and ("user", "approve_plan") in acts


def test_data_suggests_over_http(base):
    api(base, "/api/label", {"column": "cell_type"})
    job(base, "/api/agent/discover", {"categories": ["cell_marker"], "n_null": 200})
    sg = api(base, "/api/state")["suggestions"]
    assert sg and sg["n_items"] > 0 and {g["label"] for g in sg["groups"]} >= {"Microglia", "Astrocyte"}
    iid = next(i["item_id"] for g in sg["groups"] for i in g["items"])
    r = api(base, "/api/agent/suggestions/approve", {"item_ids": [iid]})
    assert any(x["item_id"] == iid and x["origin"] == "data suggests" for x in r["selection"])
    job(base, "/api/run", {"n_null": 50})
    res = api(base, "/api/results")
    assert any(y.startswith("◆ ") for y in res["figure"]["data"][0]["y"])


def test_export_and_rerun_over_http(base):
    import urllib.request
    with urllib.request.urlopen(base + "/api/session/export") as r:
        assert "attachment" in r.headers["Content-Disposition"]
        raw = r.read()
    rec = json.loads(raw)
    assert rec["format"] == "kdash-session/1" and rec["log"]
    boundary = "----kdashtest"
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"s.json\"\r\n"
            f"Content-Type: application/json\r\n\r\n").encode() + raw + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(base + "/api/session/replay", data=body, method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req) as r:
        jid = json.loads(r.read())["job"]
    import time
    while True:
        j = api(base, f"/api/jobs/{jid}")
        if j["status"] != "running":
            break
        time.sleep(0.3)
    assert j["status"] == "done", j
    st = api(base, "/api/state")
    assert st["replay_report"]["identical"] and st["n_log"] > 0


def test_embedding_and_bundle_over_http(base):
    import urllib.request
    api(base, "/api/label", {"column": "cell_type"})
    st = api(base, "/api/state")
    assert st["embeddings"][0] == "X_umap_baseline"
    e = api(base, "/api/embedding")
    assert e["key"] == "X_umap_baseline" and len(e["figure"]["data"]) == len(st["label_names"])
    api(base, "/api/selection", {"add": ["DoRothEA::SPI1"]})
    job(base, "/api/run", {"n_null": 50})
    it = api(base, "/api/item?item_id=" + urllib.parse.quote("DoRothEA::SPI1"))
    assert it["umap"]["data"][0]["type"] == "scattergl" and len(it["umap"]["data"][0]["x"]) == 3800
    with urllib.request.urlopen(base + "/api/export/bundle") as r:
        assert r.headers["Content-Type"] == "application/zip" and r.read(2) == b"PK"


def test_chat_over_http(base):
    job(base, "/api/chat", {"text": "Load example dataset"})
    st = api(base, "/api/state")
    assert st["loaded"] and any(m["kind"] == "note" and "example dataset" in m["text"] for m in st["chat"])
    job(base, "/api/chat", {"text": "myelination and oligodendrocytes"})
    st = api(base, "/api/state")
    assert st["chat"][-1]["role"] == "assistant"


def test_three_tabs_over_http(base):
    import urllib.request
    for path, text in [("/", "Start analysis"), ("/chat", "Research question"), ("/browse", "Prior knowledge"), ("/results", "Results"),
                       ("/classic", "Manual controls")]:
        with urllib.request.urlopen(base + path) as r:
            assert text in r.read().decode()
    api(base, "/api/label", {"column": "cell_type"})
    t = api(base, "/api/knowledge/tree")
    assert len(t["tree"]) == 8 and isinstance(t["plan"], list)
    some = t["tree"][4]["src"][0]["groups"][0]["i"][0][3]
    api(base, "/api/browse/review", {"item_ids": [some, "DoRothEA::SPI1"]})
    assert api(base, "/api/state")["n_selection"] == 2


def test_robustness_over_http(base):
    job(base, "/api/run", {"n_null": 50})
    r = api(base, "/api/robustness")
    assert not r["available"] and r["donor_columns"][0] == "donor"
    job(base, "/api/robustness/run", {"donor_col": "donor"})
    r = api(base, "/api/robustness")
    assert r["available"] and r["params"]["donor_col"] == "donor"
    assert r["summary"]["n_findings"] == len(r["donors"])
    assert b"Robustness checks" in urllib.request.urlopen(base + "/results").read()
