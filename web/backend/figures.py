"""Figures as plain Plotly.js specs, rendered (and exported to PNG/SVG) in the browser."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

NAVY, NAVY_DEEP, CORAL, TEAL = "#0369a1", "#0c3f66", "#ea580c", "#0d9488"
DIVERGING = [[0.0, "#0c3f66"], [0.25, "#7fb3d5"], [0.5, "#f5f4f0"], [0.75, "#f0a876"], [1.0, "#c2410c"]]
SEQUENTIAL = [[0.0, "#e6f0f8"], [0.35, "#9cc3dd"], [0.7, NAVY], [1.0, NAVY_DEEP]]
CAT_ORDER = ["cell_marker", "pathway", "go", "disease", "drug_target", "tf", "other", "custom"]

Spec = dict[str, Any]


def _layout(title: str = "", **kw) -> dict:
    lay = {"title": {"text": title, "x": 0.01, "xanchor": "left", "font": {"size": 14}},
           "margin": {"l": 60, "r": 20, "t": 44 if title else 16, "b": 60}, "hovermode": "closest"}
    lay.update(kw)
    return lay


def _short(s: str, n: int = 60) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


def summary_matrix(df: pd.DataFrame, labels: list[str], order: str = "data", agent_rank: dict | None = None,
                   prefix: dict | None = None, title: str | None = None, compact: bool = False,
                   blank: set | None = None) -> Spec:
    """Items (rows, grouped by category) x labels; colour = AUROC; '*' = null FDR < 0.05 and AUROC >= 0.6 / <= 0.4.
    `blank`: items whose row is kept (same rows and order as another matrix) but left empty."""
    if "origin" not in df:
        df = df.assign(origin="user")
    items = df.drop_duplicates("item_id")[["item_id", "category", "library", "term", "origin"]].copy()
    best = df.groupby("item_id")["auroc"].agg(lambda s: np.nanmax(np.abs(s - 0.5)))
    items["best"] = items["item_id"].map(best)
    items["cat_rank"] = items["category"].map({c: i for i, c in enumerate(CAT_ORDER)}).fillna(99)
    if order == "agent" and agent_rank:
        items["r"] = items["item_id"].map(agent_rank).fillna(1e9)
        items = items.sort_values(["cat_rank", "r"])
    else:
        items = items.sort_values(["cat_rank", "best"], ascending=[True, False])
    piv = df.pivot_table(index="item_id", columns="label", values="auroc", aggfunc="first").reindex(
        index=items["item_id"], columns=labels)
    st = df.pivot_table(index="item_id", columns="label", values="star", aggfunc="first").reindex(
        index=items["item_id"], columns=labels).fillna(False).astype(bool)
    fdr = df.pivot_table(index="item_id", columns="label", values="fdr_null", aggfunc="first").reindex(
        index=items["item_id"], columns=labels)
    eff = df.pivot_table(index="item_id", columns="label", values="effect", aggfunc="first").reindex(
        index=items["item_id"], columns=labels)
    if "drivers" in df.columns:
        drv = df.pivot_table(index="item_id", columns="label", values="drivers", aggfunc="first").reindex(
            index=items["item_id"], columns=labels)
    else:
        drv = pd.DataFrame("", index=items["item_id"], columns=labels)
    from kdash.knowledge import CATEGORY_LABEL
    mark = {"data suggests": "◆ ", "agent plan": "▲ "}
    short = items["library"].map(lambda l: l.split("_")[0])
    # the source is written after the term only where a category mixes sources (the category itself is the header)
    mixed = short.groupby(items["category"]).transform("nunique") > 1
    prefix = prefix or {}
    item_lab = [f"{prefix.get(iid, '')}{mark.get(o, '')}{_short(t, 36 if compact else 55)}" + (f" · {sh}" if mx else "")
                for iid, t, o, sh, mx in zip(items["item_id"], items["term"], items["origin"], short, mixed)]
    cats = items["category"].tolist()
    z = piv.to_numpy(float).copy()
    stars = st.to_numpy().copy()
    E, Q, D = eff.to_numpy(float), fdr.to_numpy(float), drv.to_numpy(object)
    nl = len(labels)
    blank = blank or set()
    for i, iid in enumerate(items["item_id"]):
        if iid in blank:
            z[i, :] = np.nan
            stars[i, :] = False
    ylab, zz, text, custom, heads, ranks = [], [], [], [], [], []
    for i, (iid, c) in enumerate(zip(items["item_id"], cats)):
        if i == 0 or c != cats[i - 1]:        # an empty header row that names the category
            heads.append((len(ylab), CATEGORY_LABEL.get(c, c)))
            ylab.append("\u200b" * (len(heads)))
            zz.append([None] * nl); text.append([""] * nl); custom.append([["", "", "", ""]] * nl); ranks.append(None)
        ylab.append(item_lab[i])
        zz.append([None if not np.isfinite(v) else round(float(v), 4) for v in z[i]])
        text.append(["*" if x else "" for x in stars[i]])
        custom.append([[iid, f"{e:.3f}" if np.isfinite(e) else "", f"{q:.3g}" if np.isfinite(q) else "",
                        (str(dv).replace(" · ", "<br>  ") if isinstance(dv, str) and dv else "–")]
                       for e, q, dv in zip(E[i], Q[i], D[i])])
        ranks.append(agent_rank.get(iid) if agent_rank else None)
    h = max(340, 30 * len(ylab) + 140)
    trace = {"type": "heatmap", "z": zz, "x": labels, "y": ylab, "zmin": 0, "zmax": 1, "colorscale": DIVERGING,
             "colorbar": {"title": {"text": "AUROC"}, "thickness": 12, "len": min(1, 300 / h), "x": 1.02},
             "text": text, "texttemplate": "%{text}", "textfont": {"size": 16, "color": "#1a1a1a"},
             "customdata": custom, "xgap": 2, "ygap": 2, "hoverongaps": False,
             "hovertemplate": "%{y}<br>label %{x}<br>AUROC %{z:.3f}<br>effect %{customdata[1]}<br>"
                              "null FDR %{customdata[2]}<br>genes behind it:<br>  %{customdata[3]}<extra></extra>"}
    data = [trace]
    if agent_rank:
        data.append({"type": "heatmap", "z": [[0] for _ in ranks], "x": ["agent rank"], "y": ylab, "xaxis": "x2",
                     "showscale": False, "colorscale": [[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]],
                     "text": [[(str(r) if r else "–") if j not in {k for k, _ in heads} else ""] for j, r in enumerate(ranks)],
                     "texttemplate": "%{text}", "hoverinfo": "skip"})
    # category headers: a line above and the category name across the empty row
    shapes, annos = [], []
    for k, name in heads:
        if k:
            shapes.append({"type": "line", "xref": "paper", "x0": 0, "x1": 1.0, "yref": "y", "y0": k - 0.5,
                           "y1": k - 0.5, "line": {"color": "#ea580c", "width": 1.5}})
        annos.append({"x": 0.005, "xref": "paper", "xanchor": "left", "y": ylab[k], "yref": "y", "yanchor": "middle",
                      "showarrow": False, "text": f"<b>{name}</b>", "font": {"size": 12, "color": "#ea580c"}})
    annos.append({"x": 0, "xref": "paper", "xanchor": "left", "y": 1.0, "yref": "paper", "yanchor": "bottom",
                  "yshift": 4, "showarrow": False, "font": {"size": 11, "color": "#5f5e5a"},
                  "text": ("* null FDR < 0.05 and AUROC ≥ 0.6 or ≤ 0.4<br>▲ model-proposed    ◆ data-driven" if compact else
                           "* null FDR < 0.05 and AUROC ≥ 0.6 or ≤ 0.4    ▲ model-proposed    ◆ data-driven")})
    lay = _layout(title or "AUROC", height=h,
                  margin={"l": 230 if compact else 330, "r": 60 if compact else 80, "t": 86 if compact else 66, "b": 90},
                  xaxis={"side": "bottom", "tickangle": -35, "domain": [0, 0.92 if agent_rank else 1]},
                  yaxis={"autorange": "reversed", "tickfont": {"size": 11}, "automargin": True})
    lay["shapes"], lay["annotations"] = shapes, annos
    if agent_rank:
        lay["xaxis2"] = {"domain": [0.94, 1], "tickangle": -35}
    return {"data": data, "layout": lay, "item_ids": items["item_id"].tolist()}


def cluster_order(mat: np.ndarray) -> list[int]:
    if mat.shape[0] < 3:
        return list(range(mat.shape[0]))
    from scipy.cluster.hierarchy import leaves_list, linkage
    return leaves_list(linkage(mat, "average", metric="euclidean", optimal_ordering=True)).tolist()


def dotplot(tab: pd.DataFrame, labels: list[str], title: str, max_genes: int = 60,
            signs: dict | None = None) -> Spec:
    """Member genes x labels: size = % expressing cells, colour = scaled mean expression; genes clustered."""
    genes = list(dict.fromkeys(tab["gene"]))
    sc = tab.pivot(index="gene", columns="label", values="scaled_mean").reindex(index=genes, columns=labels)
    if len(genes) > max_genes:   # keep the most label-variable genes
        keep = sc.max(axis=1).sub(sc.min(axis=1)).sort_values(ascending=False).index[:max_genes]
        sc = sc.loc[keep]
    ordered = sc.index[cluster_order(np.nan_to_num(sc.to_numpy(float)))].tolist()
    t = tab[tab["gene"].isin(ordered)].copy()
    t["gi"] = t["gene"].map({g: i for i, g in enumerate(ordered)})
    t = t.sort_values(["gi", "label"])
    if signs:   # regulon targets: mark repressed targets
        ren = {g: (f"{g} (−)" if signs.get(g, 1) < 0 else g) for g in ordered}
        t["gene"] = t["gene"].map(ren)
        ordered = [ren[g] for g in ordered]
    size = 4 + 18 * np.sqrt(t["pct_expressing"].to_numpy() / 100)
    trace = {"type": "scatter", "mode": "markers", "x": t["label"].tolist(), "y": t["gene"].tolist(),
             "marker": {"size": np.round(size, 2).tolist(), "color": np.round(t["scaled_mean"], 3).tolist(),
                        "colorscale": SEQUENTIAL, "cmin": 0, "cmax": 1, "line": {"width": 0.5, "color": "#b4b2a9"},
                        "colorbar": {"title": {"text": "scaled<br>mean"}, "thickness": 12}},
             "customdata": np.column_stack([t["pct_expressing"].round(1), t["mean_expr"].round(3)]).tolist(),
             "hovertemplate": "%{y} in %{x}<br>%{customdata[0]}% expressing<br>mean %{customdata[1]}<extra></extra>"}
    note = f" (top {max_genes} of {len(genes)})" if len(genes) > max_genes else ""
    return {"data": [trace], "layout": _layout(title + note, height=max(300, 16 * len(ordered) + 140),
                                               margin={"l": 90, "r": 30, "t": 50, "b": 90},
                                               xaxis={"categoryorder": "array", "categoryarray": labels, "tickangle": -35},
                                               yaxis={"categoryorder": "array", "categoryarray": ordered[::-1],
                                                      "tickfont": {"size": 10}})}


def score_violin(scores: pd.DataFrame, labels: list[str], title: str, max_points: int = 20000, seed: int = 0) -> Spec:
    s = scores
    if len(s) > max_points:
        s = s.sample(max_points, random_state=seed)
    data = []
    for lab in labels:
        v = s.loc[s["label"] == lab, "score"]
        data.append({"type": "violin", "x": [lab] * len(v), "y": np.round(v, 4).tolist(), "name": lab,
                     "box": {"visible": True}, "meanline": {"visible": True}, "points": False,
                     "line": {"color": NAVY, "width": 1}, "fillcolor": "rgba(3,105,161,0.18)", "showlegend": False,
                     "spanmode": "hard"})
    return {"data": data, "layout": _layout(title, height=340, xaxis={"tickangle": -35}, yaxis={"title": {"text": "item score"}})}


def lr_dotplot(df: pd.DataFrame, senders: list[str], receivers: list[str], max_pairs: int = 60,
               per_pair: bool = False) -> Spec:
    """LR pairs (rows) x sender -> receiver (columns): colour = interaction score, size = expression
    (min % of sender cells expressing the ligand and receiver cells expressing the receptor), ring = FDR < 0.05
    with both sides expressed in >= 10 % of cells."""
    d = df[df["sender"].isin(senders) & df["receiver"].isin(receivers)].copy()
    if d.empty:
        return {"data": [], "layout": _layout("No ligand–receptor results for this filter", height=200)}
    d["lr"] = d["ligand"] + " → " + d["receptor"]
    order = d.groupby("lr")["score"].max().sort_values(ascending=False)
    keep = order.index[:max_pairs].tolist()
    d = d[d["lr"].isin(keep)]
    cols = [f"{s} → {t}" for s in senders for t in receivers]
    d["colour"] = d["score"] / d.groupby("lr")["score"].transform("max").replace(0, np.nan) if per_pair else d["score"]
    d["colour"] = d["colour"].fillna(0)
    pct = np.minimum(d["pct_ligand"], d["pct_receptor"]).to_numpy()
    size = 3 + 16 * np.sqrt(pct)
    hover = ("%{y}<br>%{x}<br>score %{customdata[4]}<br>ligand in sender %{customdata[0]}%"
             "<br>receptor in receiver %{customdata[1]}%<br>p %{customdata[2]} · FDR %{customdata[3]}<extra></extra>")
    cd = np.column_stack([(100 * d["pct_ligand"]).round(0), (100 * d["pct_receptor"]).round(0),
                          d["p_perm"].map(lambda v: f"{v:.3g}"), d["fdr"].map(lambda v: f"{v:.3g}"),
                          d["score"].map(lambda v: f"{v:.3f}")]).tolist()
    data = [{"type": "scatter", "mode": "markers", "x": d["pair"].tolist(), "y": d["lr"].tolist(),
             "marker": {"size": np.round(size, 2).tolist(), "color": np.round(d["colour"], 4).tolist(),
                        "colorscale": SEQUENTIAL, "line": {"width": 0},
                        "colorbar": {"title": {"text": "score /<br>pair max" if per_pair else "score"}, "thickness": 12}},
             "customdata": cd, "hovertemplate": hover, "name": "score", "showlegend": False}]
    sig = d[d["star"]]
    if len(sig):
        data.append({"type": "scatter", "mode": "markers", "x": sig["pair"].tolist(), "y": sig["lr"].tolist(),
                     "marker": {"size": (np.round(3 + 16 * np.sqrt(np.minimum(sig["pct_ligand"], sig["pct_receptor"])), 2) + 5).tolist(),
                                "symbol": "circle-open", "color": CORAL, "line": {"width": 2, "color": CORAL}},
                     "hoverinfo": "skip", "name": "FDR < 0.05", "showlegend": True})
    note = f" (top {max_pairs} of {len(order)} pairs by score)" if len(order) > max_pairs else ""
    what = "score scaled to each pair's maximum" if per_pair else "mean(ligand in sender) × mean(receptor in receiver)"
    return {"data": data, "layout": _layout("Ligand–receptor pairs" + note,
                                            height=max(320, 18 * len(keep) + 180),
                                            margin={"l": 190, "r": 30, "t": 60, "b": 150},
                                            legend={"orientation": "h", "y": 1.02, "x": 1, "xanchor": "right"},
                                            xaxis={"categoryorder": "array", "categoryarray": cols, "tickangle": -55,
                                                   "tickfont": {"size": 10}},
                                            yaxis={"categoryorder": "array", "categoryarray": keep[::-1], "tickfont": {"size": 10}})}


def tf_heatmap(df: pd.DataFrame, labels: list[str], rows: list[str] | None = None, blank: set | None = None) -> Spec:
    """TF regulons x labels: colour = mean signed activity, z-scored across labels for each TF; '*' as in the
    summary matrix."""
    t = df[df["category"] == "tf"]
    piv = t.pivot_table(index="term", columns="label", values="mean_score", aggfunc="first").reindex(columns=labels)
    au = t.pivot_table(index="term", columns="label", values="auroc", aggfunc="first").reindex(index=piv.index, columns=labels)
    st = t.pivot_table(index="term", columns="label", values="star", aggfunc="first").reindex(index=piv.index, columns=labels)
    z = piv.sub(piv.mean(axis=1), axis=0).div(piv.std(axis=1, ddof=0).replace(0, np.nan), axis=0).fillna(0)
    order = z.index[cluster_order(z.to_numpy())] if len(z) > 2 else z.index
    if rows is not None:              # the same rows as another heatmap; terms in `blank` stay empty
        order = pd.Index([r for r in rows if r in z.index])
    z, au, st = z.loc[order], au.loc[order], st.loc[order].fillna(False).astype(bool)
    if blank:
        m = order.isin(list(blank))
        z.loc[m] = np.nan
        st.loc[m] = False
    lim = float(max(1.0, np.nanmax(np.abs(z.to_numpy(float))))) if len(z) and np.isfinite(z.to_numpy(float)).any() else 1.0
    data = [{"type": "heatmap", "z": [[None if not np.isfinite(v) else round(float(v), 3) for v in r] for r in z.to_numpy(float)],
             "x": labels, "y": list(order), "hoverongaps": False,
             "zmin": -lim, "zmax": lim, "colorscale": DIVERGING, "xgap": 2, "ygap": 2,
             "text": np.where(st.to_numpy(), "*", "").tolist(), "texttemplate": "%{text}",
             "textfont": {"size": 16, "color": "#1a1a1a"}, "customdata": np.round(au.to_numpy(), 3).tolist(),
             "colorbar": {"title": {"text": "activity<br>(z across<br>labels)"}, "thickness": 12, "len": 1},
             "hovertemplate": "%{y} in %{x}<br>activity z %{z:.2f}<br>AUROC %{customdata:.3f}<extra></extra>"}]
    return {"data": data, "layout": _layout("TF regulon activity (DoRothEA A–C)", height=max(320, 30 * len(order) + 150),
                                            margin={"l": 110, "r": 30, "t": 50, "b": 90},
                                            xaxis={"tickangle": -35}, yaxis={"autorange": "reversed"})}


# Okabe-Ito, the colour-blind-safe palette journals recommend (grey takes the place of its yellow, which
# vanishes on white); past nine labels, Paul Tol's muted palette continues it
QUAL = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#7F7F7F", "#000000", "#F0E442",
        "#332288", "#88CCEE", "#44AA99", "#117733", "#DDCC77", "#CC6677", "#AA4499", "#882255", "#999933"]


def _subsample(n: int, max_points: int, seed: int = 0) -> np.ndarray:
    if n <= max_points:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, max_points, replace=False))


def axis_name(key: str) -> str:
    """'X_umap_baseline' -> 'UMAP': the method's usual axis name, for the corner arrows."""
    k = key.lower()
    for pat, name in (("umap", "UMAP"), ("tsne", "t-SNE"), ("t-sne", "t-SNE"), ("pca", "PC"), ("diffmap", "DC"),
                      ("phate", "PHATE"), ("draw_graph", "FA"), ("fa", "FA")):
        if pat in k:
            return name
    return key[2:] if key.startswith("X_") else key


EMB_AREA = 430                               # height of the framed panel, in px; its width follows the data


def _pretty(col: str) -> str:
    """'cell_type' -> 'Cell type'."""
    t = str(col).replace("_", " ").strip()
    return t[:1].upper() + t[1:] if t else ""


def _embed_layout(xy: np.ndarray, key: str, title: str, bottom: int) -> tuple[dict, int]:
    """One square-cornered panel as in a journal figure: a thin frame, no ticks or grid, equal scales, the axis
    names under and beside the frame, a bold title centred above. Returns the layout and its total width."""
    lo, hi = (np.nanmin(xy, axis=0), np.nanmax(xy, axis=0)) if len(xy) else (np.zeros(2), np.ones(2))
    pad = 0.05 * float(np.max(np.maximum(hi - lo, 1e-9)))
    xr, yr = [float(lo[0] - pad), float(hi[0] + pad)], [float(lo[1] - pad), float(hi[1] + pad)]
    area_w = int(np.clip(EMB_AREA * (xr[1] - xr[0]) / (yr[1] - yr[0]), 0.7 * EMB_AREA, 1.6 * EMB_AREA))
    mar = {"l": 36, "r": 24, "t": 46, "b": bottom}
    frame = {"showticklabels": False, "ticks": "", "showgrid": False, "zeroline": False, "showline": True,
             "mirror": True, "linecolor": "#222", "linewidth": 1}
    name = axis_name(key)
    lay = {"title": {"text": f"<b>{_short(title, 70)}</b>", "x": 0.5, "xanchor": "center", "font": {"size": 14}},
           "font": {"family": "Arial, Helvetica, sans-serif", "size": 13},
           "height": EMB_AREA + mar["t"] + mar["b"], "margin": mar, "hovermode": "closest",
           "xaxis": {**frame, "range": xr, "constrain": "domain"},
           "yaxis": {**frame, "range": yr, "scaleanchor": "x", "scaleratio": 1, "constrain": "domain"},
           "annotations": [
               {"xref": "paper", "yref": "paper", "x": 0.5, "y": 0, "yanchor": "top", "yshift": -6,
                "text": f"{name} 1", "showarrow": False},
               {"xref": "paper", "yref": "paper", "x": 0, "y": 0.5, "xanchor": "right", "xshift": -6,
                "textangle": -90, "text": f"{name} 2", "showarrow": False}]}
    return lay, area_w + mar["l"] + mar["r"]


_EMB_CONFIG = {"displayModeBar": False}       # PNG / SVG buttons sit beside the figure


def embedding_labels(xy: np.ndarray, labels: np.ndarray, order: list[str], key: str, max_points: int = 50000,
                     label_col: str = "") -> Spec:
    """Cells on the embedding stored in the file (never recomputed), one colour per label, the legend in rows
    under the panel."""
    idx = _subsample(len(xy), max_points)
    xy, labels = xy[idx], np.asarray(labels)[idx]
    present = [lab for lab in order if (labels == lab).any()]
    rows = -(-len(present) // 3)                       # about three names to a legend row
    lay, width = _embed_layout(xy, key, _pretty(label_col) or "Label", bottom=46 + 22 * rows)
    data = []
    for k, lab in enumerate(order):
        m = labels == lab
        if not m.any():
            continue
        data.append({"type": "scattergl", "mode": "markers", "name": str(lab),
                     "x": np.round(xy[m, 0], 3).tolist(), "y": np.round(xy[m, 1], 3).tolist(),
                     "marker": {"size": 3.2, "opacity": 0.9, "color": QUAL[k % len(QUAL)]},
                     "hovertemplate": f"{lab} · {int(m.sum())} cells<extra></extra>"})
    lay["legend"] = {"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.06, "yanchor": "top",
                     "itemsizing": "constant", "font": {"size": 12}}
    lay["showlegend"] = True
    return {"data": data, "layout": lay, "maxWidth": width, "config": _EMB_CONFIG}


def embedding_score(xy: np.ndarray, score: np.ndarray, labels: np.ndarray, key: str, title: str,
                    max_points: int = 50000) -> Spec:
    """Per-cell item score on the stored embedding, high scores drawn on top; the colour bar lies under the
    panel."""
    idx = _subsample(len(xy), max_points)
    xy, score, labels = xy[idx], np.asarray(score, float)[idx], np.asarray(labels)[idx]
    o = np.argsort(score, kind="stable")
    lo, hi = np.nanpercentile(score, [1, 99]) if len(score) else (0, 1)
    lay, width = _embed_layout(xy, key, title, bottom=96)
    data = [{"type": "scattergl", "mode": "markers", "x": np.round(xy[o, 0], 3).tolist(),
             "y": np.round(xy[o, 1], 3).tolist(), "text": labels[o].tolist(),
             "marker": {"size": 3.2, "color": np.round(score[o], 4).tolist(), "colorscale": SEQUENTIAL,
                        "cmin": float(lo), "cmax": float(hi),
                        "colorbar": {"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.1, "yanchor": "top",
                                     "len": 0.5, "thickness": 10, "outlinewidth": 0.5, "outlinecolor": "#222",
                                     "ticks": "outside", "ticklen": 3, "tickfont": {"size": 11},
                                     "title": {"text": "Score", "side": "left", "font": {"size": 12}}}},
             "hovertemplate": "%{text}<br>score %{marker.color:.3f}<extra></extra>"}]
    lay["showlegend"] = False
    return {"data": data, "layout": lay, "maxWidth": width, "config": _EMB_CONFIG}
