// Analysis view: rank shifts, engine by engine, against the public OCR boards.
//
// Every number here is read from viewer/analysis.json, which is generated from the published run
// and the boards' own published tables. Nothing is recomputed in the browser. Our side is the same
// per-leg mean the Results view shows; their side is the board column named on each row.
//
// Our side defaults to the leg score. Each pairing also carries the leg's other metrics (the ones
// the Results view lists: CER, WER, Word F1 ... for text), as the same mean over the same pages,
// with the rank correlation of each against the board column. "Our metric" swaps the left column
// to one of them.
//
// A pairing is one of our legs against one board column, over the engines that appear on both
// sides. Each engine row carries how closely the two versions match:
//   same model / same model family  — the version we run is the version they ranked
//   version gap                     — the same product at another version, tier or size
// Rows whose system identity is unresolved are not in the file at all.
const Analysis = (() => {
  let D = null;                       // {run, generated, pairings[]}
  const st = {pair: null, metric: "score", sort: "our", gaps: true, focus: null};

  const el = id => document.getElementById(id);
  const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
  const f3 = v => (v == null ? "—" : Number(v).toFixed(3));
  // Board columns are on their own scales: edit distances run 0–1, pass rates 0–100.
  const fb = v => (v == null ? "—" : Math.abs(v) < 1.001 ? Number(v).toFixed(3) : Number(v).toFixed(1));
  const f4 = v => (v == null ? "—" : Number(v).toFixed(4));
  const sgn = v => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(2);

  let loading = null;
  async function init() {
    if (D) return D;                  // one fetch per page load, whoever asks first
    if (loading) return loading;
    loading = fetchData();
    return loading;
  }
  async function fetchData() {
    const res = await fetch(new URL("analysis.json", document.baseURI) + "?t=" + Date.now());
    if (!res.ok) throw new Error("analysis.json did not load (" + res.status + ")");
    D = await res.json();
    st.pair = D.pairings[0]?.id || null;
    return D;
  }

  // The metric our side is ranked by: null for the leg score, else the pairing's entry for it
  // ({k, label, lower, n, rho}). A metric the pairing's leg does not have falls back to the score.
  const metricOf = p => (st.metric === "score" ? null : (p.metrics || []).find(m => m.k === st.metric) || null);
  const visible = () => {
    const p = D.pairings.find(x => x.id === st.pair) || D.pairings[0];
    if (!p) return null;
    const metric = metricOf(p);
    // ov = our value on the chosen metric. An engine with no value for it is not ranked.
    const all = p.engines.map(e => ({...e, ov: metric ? e.m?.[metric.k] : e.os})).filter(e => e.ov != null);
    const engines = st.gaps ? all : all.filter(e => e.match !== "version_gap");
    return {...p, metric, shown: engines, unranked: p.engines.length - all.length};
  };

  // The metric and the marked engine are both optional; the metric is written as m:<key> so the
  // two cannot be confused, and the marked engine stays last.
  function toHash() {
    return ["analysis", st.pair, st.sort, st.gaps ? "gaps" : "nogaps",
      ...(st.metric !== "score" ? ["m:" + st.metric] : []), ...(st.focus ? [st.focus] : [])].join("/");
  }
  function fromHash(parts) {
    const [pair, sort, gaps, ...rest] = parts;
    if (pair && D?.pairings.some(p => p.id === pair)) st.pair = pair;
    if (["our", "board", "shift"].includes(sort)) st.sort = sort;
    if (gaps === "gaps" || gaps === "nogaps") st.gaps = gaps === "gaps";
    const m = rest.find(x => x.startsWith("m:"));
    st.metric = m ? m.slice(2) : "score";
    if (!metricOf(D?.pairings.find(p => p.id === st.pair) || {})) st.metric = "score";
    st.focus = rest.find(x => !x.startsWith("m:")) || null;
  }

  // The sidebar stays the engine list in every view. In this one, picking an engine marks it in the
  // chart instead of leaving for the page view, and an engine the current pairing does not contain
  // is shown as out of the selection rather than being silently unclickable.
  const inPairing = e => !!visible()?.shown.some(r => r.e === e);

  // Document types. Only PureDocBench publishes per-domain scores, so a type is comparable only
  // where one of its ten domains covers the same kind of page. The six that nothing covers are
  // shown as out of the selection rather than hidden: that they have no counterpart anywhere is
  // the point.
  const docTypes = () => D?.docTypes || [];
  const typeDomain = t => (docTypes().find(x => x.t === t) || {}).domain || null;
  const scopeOf = () => new Set(visible()?.scope || []);
  function pickType(t) {
    const dom = typeDomain(t);
    if (!dom) return;
    const want = `PureDocBench \u00b7 ${dom}`;
    const here = D.pairings.filter(p => p.board === want);
    const p = here.find(x => x.leg === visible()?.leg) || here[0];
    if (p) update({pair: p.id, focus: null});
  }
  const focused = () => st.focus;
  function focus(e) { update({focus: st.focus === e ? null : e}); }
  function update(patch) {
    Object.assign(st, patch);
    // The metric is kept from one pairing to the next while the new pairing's leg has it.
    if (!metricOf(D.pairings.find(x => x.id === st.pair) || {})) st.metric = "score";
    // A marked engine the new pairing does not contain stops being marked.
    if (st.focus && !inPairing(st.focus)) st.focus = null;
    location.hash = toHash();
    render();
    // The sidebar shows which engines the current pairing contains and which one is marked, so it
    // is redrawn with every change, not only when the view is entered.
    try { renderSidebar(); } catch { /* the engine list needs the run; the boot draws it when ready */ }
  }

  // Sample size, stated on every pairing. Our corpus is 93 pages, 1-6 per document type; every
  // board here is an order of magnitude larger, and a coefficient computed over our side moves
  // easily. The ratio is shown rather than left to be worked out from two numbers.
  function sample(p) {
    const g = p.pages;
    if (!g) return "";
    if (!g.theirs) return `<span class="chip size" title="${esc(g.note || "")}">`
      + `${g.ours} of our pages &middot; theirs not published</span>`;
    const ratio = Math.round(g.theirs / g.ours);
    return `<span class="chip size ${ratio >= 10 ? "wide" : ""}" title="${esc(g.note || "")}">`
      + `${g.ours} of our pages vs ${g.theirs} of theirs${ratio >= 2 ? ` &middot; 1:${ratio}` : ""}</span>`;
  }

  // ---------- slope chart ----------
  // Left column = our rank on this leg, right column = the board's rank on its column, over the
  // engines shown. Ranks are within this set, never the board's full table: engines we do not run
  // are not on either side.
  function slope(p) {
    const rows = p.shown.slice();
    const n = rows.length;
    if (!n) return '<div class="empty">No engines at this strictness.</div>';
    const rowH = 30, T = 54, B = 30, LP = 250, RP = 250, SPAN = 480;
    const xL = LP, xR = xL + SPAN;
    // Each header is anchored to its own label column, never to the canvas edge: end-anchored
    // headers at the far edge drifted left over the chart when a board name was long. A long
    // right header widens the canvas instead (the wrapper scrolls).
    const rightHead = `${p.board} — ${p.task}`;
    const W = Math.max(xR + RP, xR + 14 + Math.ceil(rightHead.length * 8.2));
    const H = T + n * rowH + B;
    // Two engines on the same score must not be drawn on the same line. Ranking gives ties the
    // same rank, so rank cannot double as a row position: each engine gets its own slot in the
    // sorted order, and the rank it shows is the competition rank (1, 2, 2, 4), which ties share.
    // The coefficient in the header is unaffected; it is computed from average ranks, as it should
    // be, before the file is written.
    const ladder = (key, lower) => {
      const v = rows.map(r => [r.e, key(r)]).sort((a, b) => (lower ? a[1] - b[1] : b[1] - a[1]));
      const slot = {}, rank = {};
      v.forEach(([e], i) => { slot[e] = i; });
      let i = 0;
      while (i < v.length) {
        let j = i;
        while (j + 1 < v.length && v[j + 1][1] === v[i][1]) j++;
        for (let k = i; k <= j; k++) rank[v[k][0]] = i + 1;
        i = j + 1;
      }
      return {slot, rank};
    };
    const L = ladder(r => r.ov, !!p.metric?.lower), R = ladder(r => r.bs, p.lowerBetter);
    const fo = p.metric ? f4 : f3, ours = p.leg + (p.metric ? " " + p.metric.label : "");
    const ro = L.rank, rb = R.rank;                       // shown, ties shared
    const y = slot => T + slot * rowH + rowH / 2;         // position, always distinct
    const col = s => (Math.abs(s) <= 1 ? "var(--na)" : s > 0 ? "var(--c6)" : "var(--c4)");
    shiftOf = e => rb[e] - ro[e];
    slotOf = {our: L.slot, board: R.slot};

    const order = rows.slice().sort((a, b) =>
      st.sort === "board" ? R.slot[a.e] - R.slot[b.e]
        : st.sort === "shift" ? shiftOf(a.e) - shiftOf(b.e)
          : L.slot[a.e] - L.slot[b.e]);

    let s = `<svg viewBox="0 0 ${W} ${H}" class="slope" role="img" aria-label="Rank shift from our ${esc(ours)} to ${esc(p.board)} ${esc(p.task)}">`;
    s += `<text x="${xL - 14}" y="30" class="ax" text-anchor="end">our rank — ${esc(ours)}</text>`;
    s += `<text x="${xR + 14}" y="30" class="ax">${esc(rightHead)}</text>`;
    s += `<line x1="${xL}" y1="${T - 14}" x2="${xL}" y2="${H - B + 6}" class="axl"/>`;
    s += `<line x1="${xR}" y1="${T - 14}" x2="${xR}" y2="${H - B + 6}" class="axl"/>`;
    for (const r of order) {
      const y1 = y(L.slot[r.e]), y2 = y(R.slot[r.e]), sh = shiftOf(r.e), c = col(sh);
      const gap = r.match === "version_gap";
      const dim = st.focus && st.focus !== r.e ? " dim" : "";
      const on = st.focus === r.e ? " on" : "";
      s += `<line class="sl${dim}${on}" x1="${xL}" y1="${y1}" x2="${xR}" y2="${y2}" stroke="${c}" stroke-width="${on ? 5 : 3}"`
        + `${gap ? ' stroke-dasharray="7 5"' : ""} stroke-linecap="round"><title>${esc(r.e)}`
        + ` — ours ${fo(r.ov)} (rank ${ro[r.e]}), theirs ${fb(r.bs)} (rank ${rb[r.e]})`
        + `${r.gap ? " — " + esc(r.gap) : ""}</title></line>`;
      s += `<circle cx="${xL}" cy="${y1}" r="5" fill="${c}" class="pt${dim}"/><circle cx="${xR}" cy="${y2}" r="5" fill="${c}" class="pt${dim}"/>`;
      s += `<text x="${xL - 14}" y="${y1 + 4}" class="lab${dim}${on}" text-anchor="end"><tspan class="rk">${ro[r.e]}.</tspan> ${esc(r.e)} <tspan class="num">${fo(r.ov)}</tspan></text>`;
      s += `<text x="${xR + 14}" y="${y2 + 4}" class="lab${dim}${on}"><tspan class="rk">${rb[r.e]}.</tspan> ${esc(r.e)} <tspan class="num">${fb(r.bs)}</tspan></text>`;
    }
    s += `</svg>`;
    return s;
  }

  let shiftOf = e => 0;   // set by slope() so the table shows the ranks the chart drew
  let slotOf = {our: {}, board: {}};   // and lists its rows in the order the chart drew them

  function table(p) {
    const rows = p.shown.slice().sort((a, b) =>
      st.sort === "board" ? slotOf.board[a.e] - slotOf.board[b.e] : st.sort === "shift" ? shiftOf(a.e) - shiftOf(b.e) : slotOf.our[a.e] - slotOf.our[b.e]);
    return `<table class="an"><thead><tr><th>engine</th><th>their row</th><th>version match</th>`
      + `<th class="n">our ${esc(p.leg)}${p.metric ? " " + esc(p.metric.label) : ""}</th><th class="n">their ${esc(p.task)}</th><th class="n">shift</th></tr></thead><tbody>`
      + rows.map(r => {
        const sh = shiftOf(r.e);
        const c = Math.abs(sh) <= 1 ? "" : sh > 0 ? "up" : "down";
        // Both sides are named the same way: our engine key with the version the run pinned,
        // their board row with the version they ranked.
        return `<tr data-e="${esc(r.e)}" class="${st.focus === r.e ? "on" : ""}">`
          + `<td>${esc(r.e)}${r.ours ? `<span class="vn">${esc(r.ours)}</span>` : ""}</td>`
          + `<td class="mut">${esc(r.their || "")}${r.gap ? `<span class="vn">${esc(r.gap)}</span>` : ""}</td>`
          + `<td><span class="chip ${r.match === "version_gap" ? "gap" : ""}">${esc(r.match.replace("_", " "))}</span></td>`
          + `<td class="n">${(p.metric ? f4 : f3)(r.ov)}</td><td class="n">${fb(r.bs)}</td>`
          + `<td class="n sh ${c}">${sh > 0 ? "+" : ""}${sh}</td></tr>`;
      }).join("") + `</tbody></table>`;
  }

  function render() {
    const p = visible();
    const c = el("content");
    // The topbar belongs to the other views: the document picker and the leg tabs are axes this
    // view does not have, and leaving the previous view's tabs there navigates away on a click.
    // Results clears and repopulates them; this view clears both.
    // #engine-head too: the other views write their heading block there, and it is not cleared
    // by writing #content, so it was left standing above this view.
    for (const id of ["doc-tabs", "leg-tabs", "engine-head"]) {
      const n = el(id);
      if (n) n.innerHTML = "";
    }
    el("topbar")?.classList.add("bare");
    if (!p) { c.innerHTML = '<div class="empty">No analysis data.</div>'; return; }
    const byLeg = {};
    for (const x of D.pairings) (byLeg[x.leg] ||= []).push(x);
    // The coefficient for the metric in use: the pairing's own for the leg score, the metric's
    // entry otherwise. It is null when fewer than three engines have the metric or all tie.
    const stat = x => metricOf(x) || x;
    const rho = v => (v == null ? "—" : sgn(v));
    const opts = Object.entries(byLeg).map(([leg, xs]) =>
      `<optgroup label="${esc(leg)}">` + xs.map(x =>
        `<option value="${esc(x.id)}" ${x.id === p.id ? "selected" : ""}>${esc(x.board)} · ${esc(x.task)} (n=${stat(x).n}, rho ${rho(stat(x).rho)})</option>`).join("") + `</optgroup>`).join("");
    const arrow = m => (m.lower ? " ↓" : " ↑");
    const mopts = `<option value="score" ${p.metric ? "" : "selected"}>score</option>` + (p.metrics || []).map(m =>
      `<option value="${esc(m.k)}" ${p.metric?.k === m.k ? "selected" : ""}>${esc(m.label)}${arrow(m)}</option>`).join("");
    const cur = stat(p);
    const nGap = p.engines.filter(e => e.match === "version_gap").length;
    const chart = slope(p);        // also sets shiftOf, which the table reads

    c.innerHTML = `<div class="an-wrap">
      <div class="an-bar">
        <label class="fld">Pairing <select id="an-pair">${opts}</select></label>
        <label class="fld" title="what our side is ranked by: the ${esc(p.leg)} leg score, or one of the leg's other metrics as the Results view lists them (↓ lower is better, ↑ higher is better)">Our metric <select id="an-metric">${mopts}</select></label>
        <label class="fld">Order by <select id="an-sort">
          <option value="our" ${st.sort === "our" ? "selected" : ""}>our rank</option>
          <option value="board" ${st.sort === "board" ? "selected" : ""}>their rank</option>
          <option value="shift" ${st.sort === "shift" ? "selected" : ""}>size of shift</option></select></label>
        ${nGap ? `<label class="chk"><input type="checkbox" id="an-gaps" ${st.gaps ? "checked" : ""}> include ${nGap} version-gap row${nGap === 1 ? "" : "s"}</label>` : ""}
      </div>
      <div class="an-head">
        <span class="rho ${cur.rho < 0 ? "neg" : ""}">${rho(cur.rho)}</span>
        <div class="an-meta"><b>${esc(p.leg)}${p.metric ? " " + esc(p.metric.label) : ""}</b> against <b>${esc(p.board)}</b> &ldquo;${esc(p.task)}&rdquo;
          &middot; ${p.shown.length} of ${p.engines.length} engines shown${p.unranked ? ` &middot; ${p.unranked} have no ${esc(p.metric.label)}` : ""}
          ${sample(p)}
          ${p.strength === "weak" ? '<span class="chip warn">weak pairing</span>' : ""}
          ${st.focus ? `<button type="button" class="mini" id="an-clear">showing ${esc(st.focus)} &times;</button>` : ""}
          <div class="mut">${esc(p.note)}${p.metric?.lower ? ` · lower is better on our ${esc(p.metric.label)}, so our rank 1 is the lowest` : ""}${p.lowerBetter ? " · lower is better on their column, so their ranks are inverted before comparing" : ""}</div></div>
      </div>
      <div class="an-scroll">${chart}</div>
      <div class="an-key">
        <span><i style="background:var(--c6)"></i>we rank it higher</span>
        <span><i style="background:var(--c4)"></i>they rank it higher</span>
        <span><i style="background:var(--na)"></i>within one rank</span>
        <span><i class="dash"></i>version-gap row</span>
      </div>
      <div class="an-scroll">${table(p)}</div>
      <p class="an-src">${esc(p.source)}${p.date ? " · " + esc(p.date) : ""}${p.caveat ? " · " + esc(p.caveat) : ""}</p>
      <p class="an-src"><strong>${esc(D.sampleNote || "")}</strong></p>
      <p class="an-src">Our side: run ${esc(D.run)}, the same per-leg means the Results view shows. Ranks are within the engines on both sides, not the board's full table.</p>
    </div>`;

    el("an-pair").onchange = e => update({pair: e.target.value});
    el("an-metric").onchange = e => update({metric: e.target.value});
    el("an-sort").onchange = e => update({sort: e.target.value});
    const g = el("an-gaps");
    if (g) g.onchange = e => update({gaps: e.target.checked});
    const clr = el("an-clear");
    if (clr) clr.onclick = () => update({focus: null});
  }

  return {init, render, toHash, fromHash, update, inPairing, focus, focused,
    docTypes, typeDomain, scopeOf, pickType,
    get pairings() { return D?.pairings || []; }};
})();

// This view reads only analysis.json, so it paints straight away instead of waiting for the run's
// 24 MB of result rows. The main boot re-renders the sidebar once the rest has loaded.
Analysis.init().then(() => {
  if (decodeURIComponent(location.hash.slice(1)).split("/")[0] !== "analysis") return;
  state.view = "analysis";
  Analysis.fromHash(decodeURIComponent(location.hash.slice(1)).split("/").slice(1));
  Analysis.render();
  try { renderSidebar(); } catch { /* the engine list needs the run; the boot draws it when ready */ }
}).catch(err => console.warn("analysis unavailable:", err.message));
