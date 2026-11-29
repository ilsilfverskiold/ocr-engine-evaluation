// Loaded by viewer.js when the address has ?sweep. Writes one JSON line per view into <pre id="audit">.
//   ?sweep          renders every engine × leg on the first page of every document family, with every section
//                   open, for checks/verify.py: the score shown on the leg tab, the call file shown, and any
//                   broken values in the page text. ?sweep=all takes every page (slow: it fetches every call file).
//   ?sweep=results  renders the Results view under a set of filters (every leg × tier, every document type, a cost
//                   sort, a linear time axis, tier and engine colouring, three score-axis starts) and dumps every
//                   table cell and sidebar dot, for checks/verify_results.py.
(async () => {
  await ready;
  const out = [], bad = /\bundefined\b|\bNaN\b|\[object Object\]/g;
  const broken = text => [...text.matchAll(bad)].map(m => text.slice(Math.max(0, m.index - 60), m.index + 40).replace(/\s+/g, " "));
  const mode = new URLSearchParams(location.search).get("sweep");
  if (mode === "results") {
    const views = [];
    for (const leg of ["all", ...D.legs]) for (const tier of ["all", "easy", "medium", "hard"]) views.push({leg, tier});
    for (const t of Results.docTypes()) views.push({leg: "all", type: t.type});
    views.push({leg: "markdown", sort: "cost", dir: "asc"}, {leg: "all", x: "rec", xlog: "0"}, {leg: "geometry", strip: "rec", color: "tier"},
      {leg: "text", ymin: "0.8", color: "engine"}, {leg: "all", ymin: "auto"}, {leg: "tables", ymin: "0.5", labels: "on"},
      {leg: "all", vol: "1000", top: "5"}, {leg: "all", tier: "hard", vol: "100000", top: "3"}, {leg: "all", type: "receipt", vol: "10000", top: "3"}, {leg: "all", near: "0.05", top: "2"}, {leg: "all", type: "invoice", near: "0.15", top: "1"}, {leg: "all", sleg: "tables", near: "0.15", top: "5"});
    for (const etype of ["general_vlm", "ocr_model", "pipeline", "document_api"]) views.push({leg: "all", etype}, {leg: "tables", etype});
    views.push({leg: "text", etype: "pipeline", tier: "hard"}, {leg: "all", etype: "ocr_model", type: "invoice", near: "0.15", top: "3"});
    views.push({leg: "text", ftypes: "invoice,receipt,payslip,form", fm: "score,cer,wer", fx: "cost,rec"},
      {leg: "geometry", fm: "score,geometry_line_score,geometry_block_score"}, {leg: "key_value", fm: "missing_rate,wrong_rate"},
      {leg: "all", ftypes: "invoice,receipt,financial_table", flegs: "text,tables,key_value", fx: "cost"},
      {leg: "all", etype: "pipeline", flegs: "geometry", fx: "rec"}, {leg: "tables", ftypes: ""}, {leg: "schema", tier: "hard", fm: "score,schema_valid_json"});
    views.push({leg: "text", fflip: "1", feng: "gemini_flash,tesseract", fm: "score,cer"}, {leg: "all", fflip: "1", feng: "mineru", flegs: "text,markdown,tables"},
      {leg: "geometry", fflip: "1"});
    views.push({leg: "text", fbelow: "0.75", fshare: "third"}, {leg: "tables", fbelow: "0.25", fshare: "all"}, {leg: "markdown", tier: "hard", fshare: "twothirds"});
    for (const v of views) {
      const view = {filter: v};
      try {
        Results.set({...Results.DEFAULTS, ...v});
        state.view = "results";
        await render();
        Object.assign(view, Results.dump());
        view.broken = broken(el("main").innerText);
      } catch (err) { view.exception = String(err && err.stack || err); }
      out.push(JSON.stringify(view));
    }
  } else {
    const firstOfFamily = new Set(), seen = new Set();
    for (const d of docs) { const t = D.docs[d].doc_type; if (!seen.has(t)) { seen.add(t); firstOfFamily.add(d); } }
    const pages = mode === "all" ? docs : docs.filter(d => firstOfFamily.has(d));
    for (const engine of engines) for (const doc of pages) for (const leg of D.legs) {
      const view = {engine, doc, leg};
      try {
        Object.assign(state, {view: "page", engine, doc, leg, howOpen: true, filter: "all"});
        await render();
        document.querySelectorAll("details").forEach(x => x.open = true);
        const text = el("main").innerText;
        view.tab = el("leg-tabs").querySelector(".tab.active .sc").textContent;
        view.call = el("content").querySelector(".panel.prompt > div.muted:last-child")?.textContent ?? null;
        view.call_problem = el("content").querySelector(".panel.prompt > p.warn")?.textContent ?? null;
        view.broken = broken(text);
        view.chars = text.length;
        // Geometry: draw each level the page offers and count what is on the image.
        if (leg === "geometry" && legRow(engine, doc, leg) && !legRow(engine, doc, leg).error) {
          view.levels = {};
          for (const level of ["word", "line", "block"]) {
            state.geoLevel = level;
            await renderContent();
            view.levels[level] = {shown: el("content").querySelector(".geo-levels button.on")?.dataset.geo ?? null,
              rects: el("content").querySelectorAll(".imgwrap svg rect").length, broken: broken(el("main").innerText)};
          }
          state.geoLevel = "word";
        }
      } catch (err) { view.exception = String(err && err.stack || err); }
      out.push(JSON.stringify(view));
    }
  }
  const pre = document.createElement("pre");
  pre.id = "audit";
  pre.textContent = out.join("\n");
  document.body.innerHTML = "";
  document.body.appendChild(pre);
})();
