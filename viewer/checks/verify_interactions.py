"""End-to-end interaction checks for the Results view: drive the viewer's own controls in one
headless Chrome and assert on what the page then shows (rendered cells, tick labels, headers),
never on recomputed data — checks/verify_results.py already audits every value.

Covers each control with the regressions that have actually happened: row filters that compare
in displayed units and apply while typing, the "score axis from" select with a metric on the
y axis, the Main score picker on the Text leg, Show / hide persistence across re-renders,
sorting, leg tabs, the Filters panel, and navigation to a page view. Any uncaught page error
fails the run.

Serve the repository first (python -m http.server 8000 in the repository directory), then:

    python viewer/checks/verify_interactions.py [--port 8000]

Needs the `websockets` package and Google Chrome. One browser, scenarios in sequence.
"""
import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify  # noqa: E402  (chrome_page: the repo's own CDP harness)

# Shared JS helpers, installed once per page load. Numbers are read exactly as displayed.
HELPERS = """
window.__pageErrors = window.__pageErrors || [];
window.addEventListener("error", e => __pageErrors.push(String(e.message)));
window.addEventListener("unhandledrejection", e => __pageErrors.push("unhandledrejection: " + String(e.reason)));
window.sleep = ms => new Promise(r => setTimeout(r, ms));
window.rows = sel => [...document.querySelectorAll(`table[data-table='${sel}'] tbody tr`)];
window.colIndex = (sel, key) => [...document.querySelectorAll(`table[data-table='${sel}'] thead tr:last-child th`)].findIndex(th => th.dataset.key === key);
window.colText = (sel, key) => { const i = colIndex(sel, key); return rows(sel).map(tr => tr.children[i]?.textContent.trim()); };
window.colNum = (sel, key) => colText(sel, key).map(t => +String(t).replace(/[^0-9.eE+-]/g, "")).filter(Number.isFinite);
window.setSelect = (o, v) => { const n = document.querySelector(`select[data-o='${o}']`); if (!n) return false;
  n.value = v; n.dispatchEvent(new Event("change")); return n.value === v; };
window.yTicks = () => [...document.querySelectorAll("#scatter svg text.tick")].filter(t => t.getAttribute("text-anchor") === "end").map(t => +t.textContent).filter(Number.isFinite);
window.yCaption = () => [...document.querySelectorAll("#scatter svg text.tick")].map(t => t.textContent).find(t => /score|better/.test(t)) || "";
window.broken = () => { const t = document.getElementById("content").textContent;
  return ["undefined", "NaN", "[object Object]"].filter(b => t.includes(b)); };
// Scenarios navigate by clicking the leg tabs, as a reader does.
window.toLeg = async l => { if (!document.querySelector("#leg-tabs .tab")) { go({view: "results"}); await sleep(200); }
  document.querySelector(`#leg-tabs .tab[data-v='${l}']`)?.click(); await sleep(400); };
"""

# Each scenario: (name, JS async body). The body runs in the page and returns a list of problem
# strings; an empty list is a pass. Scenarios run in order on the same page and leave the view
# roughly where they found it, so each states its own navigation first.
SCENARIOS = [
    ("results view renders", """
      location.hash = "#results"; await sleep(400);
      const p = [];
      const n = rows("glance").length;
      if (n < 2) p.push(`glance table has ${n} rows`);
      if (!document.querySelector("#filters-slot details.filters")) p.push("no Filters panel in the slot");
      p.push(...broken().map(b => "broken text: " + b));
      return p;
    """),

    ("leg tabs all render", """
      const p = [];
      for (const tab of [...document.querySelectorAll("#leg-tabs .tab")]) {
        const name = tab.textContent.trim();
        tab.click(); await sleep(350);
        const active = document.querySelector("#leg-tabs .tab.active");
        if (!active || active.textContent.trim() !== name) p.push(`${name}: tab not active after click`);
        if (!document.querySelector("#content table[data-table]")) p.push(`${name}: no table rendered`);
        if (!name.startsWith("0") && !document.querySelector("#scatter svg")) p.push(`${name}: no scatter chart`);
        p.push(...broken().map(b => `${name}: broken text: ${b}`));
      }
      return p;
    """),

    ("sorting by a clicked column", """
      await toLeg("text");
      const p = [], tbl = "leg:text";
      const th = document.querySelector(`table[data-table='${tbl}'] th[data-key='m:cer']`);
      if (!th) return ["no CER header on the text leg"];
      th.click(); await sleep(300);
      const asc = colNum(tbl, "m:cer");
      if (asc.some((v, i) => i && v < asc[i - 1])) p.push("first click: CER not ascending (lower is better sorts best-first)");
      document.querySelector(`table[data-table='${tbl}'] th[data-key='m:cer']`).click(); await sleep(300);
      const desc = colNum(tbl, "m:cer");
      if (desc.some((v, i) => i && v > desc[i - 1])) p.push("second click: CER not descending");
      document.querySelector(`table[data-table='${tbl}'] th[data-key='score']`).click(); await sleep(300);
      return p;
    """),

    ("show/hide survives a re-render", """
      const p = [], tbl = "leg:text";
      const chip = document.querySelector(`input[data-hide='cols'][data-tbl='${tbl}'][value='m:wer']`);
      if (!chip) return ["no WER chip under Show / hide"];
      if (chip.checked) { chip.click(); await sleep(300); }
      if (colIndex(tbl, "m:wer") !== -1) p.push("WER column still drawn after unticking");
      document.querySelector(`table[data-table='${tbl}'] th[data-key='score']`)?.click(); await sleep(300);  // re-render
      if (colIndex(tbl, "m:wer") !== -1) p.push("WER column came back after a re-render");
      const back = document.querySelector(`input[data-hide='cols'][data-tbl='${tbl}'][value='m:wer']`);
      if (back && !back.checked) { back.click(); await sleep(300); }
      if (colIndex(tbl, "m:wer") === -1) p.push("WER column did not come back after re-ticking");
      return p;
    """),

    # Regression 2026-12-01: thresholds must compare in DISPLAYED units and apply while typing.
    ("row filters work while typing, in displayed units", """
      const p = [], tbl = "leg:text";
      const panel = document.querySelector(`details[data-k='rowfilter:${tbl}']`);
      if (!panel) return ["no Filter rows panel"];
      if (panel.open) p.push("Filter rows panel not collapsed by default");
      const before = rows(tbl).length;
      const scores = colNum(tbl, "score"), want = scores.filter(v => v >= 0.9).length;
      const inp = document.querySelector(`input[data-rowf='${tbl}'][data-key='score']`);
      if (!inp) return ["no Score threshold input"];
      inp.value = "0.9"; inp.dispatchEvent(new Event("input")); await sleep(800);  // input only: no blur, no Enter
      let n = rows(tbl).length;
      if (n !== want) p.push(`Score >= 0.9 typed: ${n} rows drawn, the table showed ${want} such rows`);
      // Cost filters in the column's displayed units ($/1k pages), not the stored per-page value.
      const costs = colNum(tbl, "cost");
      const limit = Math.ceil((costs.sort((a, b) => a - b)[Math.floor(costs.length / 2)] || 1));
      const kept = colText(tbl, "cost");  // recompute from the CURRENT (score-filtered) table
      const wantCost = rows(tbl).filter(tr => { const t = tr.children[colIndex(tbl, "cost")].textContent;
        const v = +String(t).replace(/[^0-9.eE+-]/g, ""); return !Number.isFinite(v) || v <= limit; }).length;
      const ci = document.querySelector(`input[data-rowf='${tbl}'][data-key='cost']`);
      ci.value = String(limit); ci.dispatchEvent(new Event("input")); await sleep(800);
      n = rows(tbl).length;
      if (n !== wantCost) p.push(`cost <= ${limit} typed: ${n} rows drawn, expected ${wantCost} (displayed $/1k units)`);
      const sum = document.querySelector(`details[data-k='rowfilter:${tbl}'] summary`).textContent;
      if (!/2 filters/.test(sum)) p.push(`summary does not state 2 filters: ${sum.trim()}`);
      document.querySelector(`[data-rowfclear='${tbl}']`)?.click(); await sleep(300);
      if (rows(tbl).length !== before) p.push(`clear left ${rows(tbl).length} rows, expected ${before}`);
      return p;
    """),

    # Regression 2026-12-02: "score axis from" with a metric on the y axis.
    ("score axis from works with Word F1 on the y axis", """
      await toLeg("text");
      const p = [];
      if (!setSelect("ym", "word_f1")) return ["no y select or no Word F1 option"];
      await sleep(350);
      if (!setSelect("ymin", "0.5")) p.push("score-axis-from select missing with Word F1 on y");
      await sleep(350);
      const ticks = yTicks();
      if (!ticks.length || Math.min(...ticks) !== 0.5) p.push(`y ticks start at ${Math.min(...ticks)}, expected 0.5`);
      if (!/from 0.5/.test(yCaption())) p.push(`y caption does not state the floor: "${yCaption()}"`);
      setSelect("ym", "cer"); await sleep(350);  // lower-is-better: its own scale, the select hides
      // Only the scatter's own control row: the strip chart legitimately keeps its select while on score.
      if (document.querySelector("select[data-o='ym']")?.closest(".chart-controls")?.querySelector("select[data-o='ymin']"))
        p.push("score-axis-from select still offered with CER on y");
      if (!document.querySelector("#scatter svg")) p.push("no chart with CER on y");
      setSelect("ym", "score"); await sleep(300);
      setSelect("ymin", "0"); await sleep(300);
      return p;
    """),

    ("main score picker swaps CER and Coverage", """
      const p = [], tbl = "leg:text";
      const panel = document.querySelector("details[data-k='mainscore:leg:text']");
      if (!panel) return ["no Main score panel on the text leg"];
      if (panel.open) p.push("Main score panel not collapsed by default");
      if (!/Main score · Coverage/.test(panel.querySelector("summary").textContent)) p.push("summary does not name Coverage as current");
      const cer = document.querySelector("input[data-mainm][value='cer']");
      if (!cer) return ["no CER option in the Main score panel"];
      cer.click(); await sleep(400);
      const heads = [...document.querySelectorAll(`table[data-table='${tbl}'] thead tr:last-child th`)];
      if (heads[2]?.dataset.key !== "m:cer") p.push(`main column is ${heads[2]?.dataset.key}, expected m:cer`);
      const covHead = heads.find(th => th.textContent.trim().startsWith("Coverage"));
      if (!covHead) p.push("no Coverage column after picking CER");
      const cers = colNum(tbl, "m:cer");
      if (cers.some((v, i) => i && v < cers[i - 1])) p.push("table not sorted best-first (ascending CER)");
      const r1 = rows(tbl)[0], mainCell = r1?.children[2];
      if (cers[0] < 0.2 && mainCell && !mainCell.className.includes("ok")) p.push(`best CER ${cers[0]} not tinted good: "${mainCell.className}"`);
      if (!/Main score · CER/.test(document.querySelector("details[data-k='mainscore:leg:text'] summary").textContent))
        p.push("summary does not follow the pick");
      const backSummary = document.querySelector("details[data-k='mainscore:leg:text'] summary");
      document.querySelector("input[data-mainm][value='score']").click(); await sleep(400);
      const heads2 = [...document.querySelectorAll(`table[data-table='${tbl}'] thead tr:last-child th`)];
      if (heads2[2]?.dataset.key !== "score") p.push("picking Coverage back did not restore the Score column");
      return p;
    """),

    ("strip chart controls", """
      const p = [];
      const strip = document.querySelector("select[data-o='strip']");
      if (!strip) return ["no strip value select"];
      strip.value = "cost"; strip.dispatchEvent(new Event("change")); await sleep(350);
      if (!document.querySelector("#strip svg")) p.push("no strip chart with $/1k on x");
      const controls = document.querySelector("#strip")?.closest(".panel")?.querySelector(".chart-controls");
      if (controls?.querySelector("select[data-o='ymin']")) p.push("score-axis-from offered while the strip shows cost");
      document.querySelector("select[data-o='strip']").value = "score";
      document.querySelector("select[data-o='strip']").dispatchEvent(new Event("change")); await sleep(350);
      if (!setSelect("ymin", "0.8")) p.push("no score-axis-from select on the score strip");
      await sleep(350);
      const ticks = [...document.querySelectorAll("#strip svg text.tick")].map(t => +t.textContent).filter(Number.isFinite);
      if (ticks.length && Math.min(...ticks) < 0.8) p.push(`strip ticks start at ${Math.min(...ticks)}, expected 0.8`);
      setSelect("ymin", "0"); await sleep(300);
      return p;
    """),

    ("filters panel narrows the selection", """
      const p = [];
      const panel0 = document.querySelector("details.filters");
      if (!panel0) return ["no Filters panel"];
      if (!panel0.open) { panel0.querySelector("summary").click(); await sleep(250); }  // a reader opens it first
      const before = +document.querySelector("details.filters summary .muted").textContent.match(/(\\d+) rows/)[1];
      const tier = document.querySelector("select[data-f='tier']");
      if (!tier) return ["no tier select in the Filters panel"];
      tier.value = "easy"; tier.dispatchEvent(new Event("change")); await sleep(400);
      const sum = document.querySelector("details.filters summary").textContent;
      const after = +sum.match(/(\\d+) rows/)[1];
      if (!(after < before)) p.push(`tier=easy: ${after} rows, not fewer than ${before}`);
      if (!/tier: easy/.test(sum)) p.push("summary does not state the active tier filter");
      if (!document.querySelector("details.filters").open) p.push("panel with an active filter not held open");
      const t2 = document.querySelector("select[data-f='tier']");
      t2.value = "all"; t2.dispatchEvent(new Event("change")); await sleep(400);
      const restored = +document.querySelector("details.filters summary .muted").textContent.match(/(\\d+) rows/)[1];
      if (restored !== before) p.push(`tier back to all: ${restored} rows, expected ${before}`);
      return p;
    """),

    ("overview small multiples draw with a score floor", """
      await toLeg("all");
      const p = [];
      if (!setSelect("ymin", "0.5")) return ["no score-axis-from select on the overview"];
      await sleep(400);
      const n = document.querySelectorAll(".multi svg.chart").length;
      if (n < 6) p.push(`${n} small charts drawn, expected one per leg`);
      p.push(...broken().map(b => "broken text: " + b));
      setSelect("ymin", "0"); await sleep(300);
      return p;
    """),

    ("a pages-table row opens the page view and back", """
      await toLeg("text");
      const p = [];
      document.querySelector("details[data-k='pages']").open = true;
      const tr = document.querySelector("table[data-table^='pages:'] tr[data-e]");
      if (!tr) return ["no rows in the per-page table"];
      const eng = tr.dataset.e;
      tr.click(); await sleep(500);
      if (!location.hash.includes(encodeURIComponent(eng)) && !location.hash.includes(eng)) p.push(`hash did not move to the page view: ${location.hash}`);
      if (!document.getElementById("content").textContent.includes(eng)) p.push("page view does not name the engine");
      p.push(...broken().map(b => "page view broken text: " + b));
      go({view: "results"}); await sleep(400);   // the sidebar's Results entry calls the same route
      if (!rows("leg:text").length) p.push("results view did not come back");
      return p;
    """),

    # 2026-12-09: Back changed the address and left the view where it was.
    ("browser Back and Forward follow the address", """
      await toLeg("text"); await toLeg("tables");
      const p = [];
      if (!rows("leg:tables").length) return ["tables leg did not open"];
      history.back(); await sleep(600);
      if (!rows("leg:text").length || rows("leg:tables").length) p.push(`Back left the view on ${location.hash}`);
      history.forward(); await sleep(600);
      if (!rows("leg:tables").length) p.push(`Forward left the view on ${location.hash}`);
      await toLeg("text");
      document.querySelector("details[data-k='pages']").open = true;
      const tr = document.querySelector("table[data-table^='pages:'] tr[data-e]");
      tr.click(); await sleep(500);
      history.back(); await sleep(600);
      if (!rows("leg:text").length) p.push("Back from the page view did not return to Results");
      history.forward(); await sleep(800);
      if (rows("leg:text").length || !document.getElementById("content").textContent.includes(tr.dataset.e)) p.push("Forward did not reopen the page view");
      go({view: "results"}); await sleep(400);
      p.push(...broken().map(b => "broken text: " + b));
      return p;
    """),
]


async def main(port):
    base = f"http://localhost:{port}/viewer/viewer.html"
    failed = 0
    async with verify.chrome_page() as page:
        await page.open(f"{base}#results")
        await page.eval("ready")
        await page.eval(f"(() => {{ {HELPERS} }})()")
        for name, body in SCENARIOS:
            try:
                problems = await page.eval(f"(async () => {{ {body} }})()", timeout=60) or []
                problems += [f"page error: {e}" for e in await page.eval("__pageErrors.splice(0)")]
            except Exception as e:  # a scenario that cannot run is a failure, not a crash of the suite
                problems = [f"scenario crashed: {e}"]
            status = "ok" if not problems else "FAIL"
            print(f"  {status}  {name}")
            for pr in problems:
                print(f"        - {pr}")
            failed += bool(problems)
    print("OK" if not failed else f"{failed} of {len(SCENARIOS)} scenarios failed")
    return failed == 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8000, help="port the repository is served on")
    sys.exit(0 if asyncio.run(main(ap.parse_args().port)) else 1)
