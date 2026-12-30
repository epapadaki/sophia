/* kdash — shared browser helpers: API calls, background jobs, Plotly rendering + export, theme. */
(function () {
  "use strict";

  async function api(path, opts) {
    opts = opts || {};
    const init = { method: opts.method || "GET", headers: {} };
    if (opts.body instanceof FormData) init.body = opts.body;
    else if (opts.body !== undefined) { init.body = JSON.stringify(opts.body); init.headers["Content-Type"] = "application/json"; }
    const r = await fetch(path, init);
    let data = null;
    try { data = await r.json(); } catch (e) { data = null; }
    if (!r.ok) throw new Error((data && data.error) || (r.status + " " + r.statusText));
    return data;
  }

  /* Poll a background job until it finishes. onProgress(job) is called on every poll. */
  async function waitJob(id, onProgress) {
    for (;;) {
      const j = await api("/api/jobs/" + id);
      if (onProgress) onProgress(j);
      if (j.status === "done") return j.result;
      if (j.status === "error") throw new Error(j.error);
      await new Promise(res => setTimeout(res, 500));
    }
  }

  /* Start a job (POST) and wait for it; `ctx.job` (if given) receives progress for the UI. */
  async function runJob(path, body, ctx) {
    const start = await api(path, { method: "POST", body: body });
    if (ctx) ctx.job = { status: "running", progress: 0, message: "starting" };
    try {
      return await waitJob(start.job, j => { if (ctx) ctx.job = j; });
    } finally {
      if (ctx) setTimeout(() => { ctx.job = null; }, 300);
    }
  }

  function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

  function themed(layout) {
    const text = cssVar("--plot-text"), grid = cssVar("--plot-grid"), line = cssVar("--plot-line");
    const L = Object.assign({}, layout || {});
    L.paper_bgcolor = cssVar("--plot-paper"); L.plot_bgcolor = cssVar("--plot-paper");
    L.font = Object.assign({ family: "Inter, -apple-system, Segoe UI, Roboto, sans-serif", size: 12, color: text }, L.font || {});
    L.hoverlabel = { font: { family: "Inter, sans-serif", size: 12 } };
    Object.keys(L).filter(k => /^[xy]axis\d*$/.test(k)).concat(["xaxis", "yaxis"]).forEach(k => {
      L[k] = Object.assign({ gridcolor: grid, linecolor: line, zerolinecolor: grid, tickcolor: line }, L[k] || {});
    });
    if (L.title && L.title.font) L.title.font.color = text;
    return L;
  }

  const CONFIG = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d"] };

  /* Render a {data, layout} spec into element `el` (id or node). */
  function plot(el, spec) {
    const node = typeof el === "string" ? document.getElementById(el) : el;
    if (!node || !spec) return;
    node._spec = spec;
    // a figure with its own aspect (an embedding) is not stretched to the card: it keeps its width, centred
    node.style.maxWidth = spec.maxWidth ? spec.maxWidth + "px" : "";
    node.style.margin = spec.maxWidth ? "0 auto" : "";
    Plotly.react(node, spec.data, themed(spec.layout), Object.assign({}, CONFIG, spec.config || {}));
    // a plot drawn while its card was still hidden gets Plotly's default 700 px width: resize when it becomes visible
    if (!node._ro && window.ResizeObserver) {
      node._ro = new ResizeObserver(() => fitWidth(node));
      node._ro.observe(node);
    }
    requestAnimationFrame(() => fitWidth(node));
  }

  function fitWidth(node) {   // follow the card's width, keep the figure's own height
    const w = node.offsetWidth, fl = node._fullLayout;
    if (!w || !fl || Math.abs(fl.width - w) < 2) return;
    Plotly.relayout(node, { width: w, height: (node._spec.layout && node._spec.layout.height) || fl.height });
  }

  /* Client-side export (no server dependency): PNG or SVG at 2x. */
  function exportPlot(el, fmt, filename) {
    const node = typeof el === "string" ? document.getElementById(el) : el;
    if (!node) return;
    Plotly.downloadImage(node, { format: fmt, filename: (filename || "kdash_figure").replace(/[^\w.-]+/g, "_"),
      scale: 2, width: node.offsetWidth || 900, height: node.offsetHeight || 500 });
  }

  function download(text, filename, mime) {
    const blob = new Blob([text], { type: mime || "text/plain" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = filename; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }

  function fmt(v, d) {
    if (v === null || v === undefined || v === "") return "";
    if (typeof v === "number") {
      if (Number.isInteger(v)) return v.toLocaleString("en-US");
      const a = Math.abs(v);
      if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(2);
      return v.toFixed(d === undefined ? 3 : d);
    }
    if (typeof v === "boolean") return v ? "yes" : "no";
    if (Array.isArray(v)) return v.join(", ");
    if (typeof v === "object") return JSON.stringify(v);
    return String(v);
  }

  function setTheme(t) {
    document.documentElement.setAttribute("data-theme", t);
    try { localStorage.setItem("kdash-theme", t); } catch (e) {}
    document.querySelectorAll(".plot").forEach(n => { if (n._spec) plot(n, n._spec); });
  }

  function clip(v, n) { const s = String(v ?? ""); n = n || 120; return s.length > n ? s.slice(0, n) + "…" : s; }
  window.KG = { api, waitJob, runJob, plot, exportPlot, download, fmt, clip, setTheme };

  /* Global Alpine store: session state shared by the top bar and pages. */
  document.addEventListener("alpine:init", () => {
    Alpine.store("kg", {
      state: null, error: null, theme: document.documentElement.getAttribute("data-theme") || "light",
      async refresh() {
        try { this.state = await api("/api/state"); } catch (e) { this.error = e.message; }
        return this.state;
      },
      toggleTheme() { this.theme = this.theme === "dark" ? "light" : "dark"; setTheme(this.theme); },
    });
    Alpine.store("kg").refresh();
  });
})();
