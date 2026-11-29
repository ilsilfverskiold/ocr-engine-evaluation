"""Check what the viewer shows against the saved files, without scoring anything.

Opens the viewer in headless Chrome with ?sweep: checks/sweep.js renders every engine × page × leg
and records the score on the leg tab and the call file shown. This script works out, independently
from the files, what each view should show and compares: the run is the newest complete scored run
in results/runs/; the call shown is the file the ledger names. It also fails on any exception or
undefined/NaN/[object Object] in the page. With --screenshots DIR, it saves a full-page PNG of each
view hash given after it.

Serve the repository first (python -m http.server 8000 in the repository directory), then from it:

    python viewer/checks/verify.py
    python viewer/checks/verify.py --screenshots /tmp/shots claude_sonnet_4_6/funsd_003/key_value

Needs the `websockets` package and Google Chrome.
"""
import argparse
import asyncio
import collections
import contextlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from base64 import b64decode
from pathlib import Path

from websockets.asyncio.client import connect

ROOT = Path(__file__).resolve().parents[2]
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


# ---------- what the files say each view should show ----------
def doc_dir(path):
    p = Path(path)
    return f"{p.parts[-3]}__{p.parts[-2]}__{p.stem}"


def lines(path):
    gz = path.with_name(path.name + ".gz")
    if not path.exists() and gz.exists():          # the published score ledger is committed gzipped
        import gzip
        with gzip.open(gz, "rt", encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]
    return [json.loads(x) for x in path.open() if x.strip()] if path.exists() else []


def published_run():
    runs = ROOT / "results/runs"
    for manifest in sorted(runs.glob("*_run.json"), reverse=True):
        ts = manifest.name[:-len("_run.json")]
        if all((runs / f"{ts}_{s}").is_file() or (runs / f"{ts}_{s}.gz").is_file() for s in ("results.jsonl", "inference.jsonl")) \
                and json.loads(manifest.read_text()).get("scored"):
            return ts, json.loads(manifest.read_text())
    sys.exit("no complete scored run in results/runs")


def fmt(v):
    if v is None:
        return "—"
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if abs(v) <= 1 and not float(v).is_integer():
            return f"{v:.3f}"
        s = repr(float(f"{v:.4f}"))
        return s[:-2] if s.endswith(".0") else s
    return str(v)


def tab_text(row):
    if row is None:
        return "not recorded"
    if row.get("error"):
        return "error"
    if row.get("scoring_status") == "unscored":
        return "unscored"
    if (row.get("metrics") or {}).get("kv_pending_key_review"):
        return "pending"
    if row.get("score") is None:
        return "n/a" if row.get("applicable") is False else "pending"
    return fmt(row["score"])


def expected_views():
    baseline, manifest = published_run()
    legs = manifest["legs"]
    runs = ROOT / "results/runs"
    ledger = {}
    for rec in lines(runs / f"{baseline}_inference.jsonl"):
        for leg in rec.get("legs") or []:
            ledger[(rec["engine_name"], doc_dir(rec["document_path"]), rec.get("pass_name"), leg)] = (
                ROOT / "results/ocr_outputs" / (rec.get("source_timestamp") or baseline) / doc_dir(rec["document_path"])
                / rec["engine_name"] / f"{rec.get('source_pass_name') or rec.get('pass_name')}.call.json")
    expected = {}  # (engine, stem, leg) -> (row, call path or None)
    for r in lines(runs / f"{baseline}_results.jsonl"):
        if r["leg"] in legs:
            path = ledger.get((r["engine_name"], doc_dir(r["document_path"]), r.get("pass_name"), r["leg"]))
            expected[(r["engine_name"], Path(r["document_path"]).stem, r["leg"])] = (r, path)
    pages = {stem for _, stem, _ in expected}
    return baseline, pages, expected


def compare(views, baseline, pages, expected):
    count, bad = collections.Counter(), []
    rendered = {v["doc"] for v in views}
    expected = {k: v for k, v in expected.items() if k[1] in rendered}
    pages = pages & rendered
    shown = {(v["engine"], v["doc"], v["leg"]) for v in views}
    bad += [(*key, "recorded leg never rendered") for key in expected if key not in shown]
    for view in views:
        key = (view["engine"], view["doc"], view["leg"])
        if view.get("exception") or view.get("broken"):
            bad.append((*key, view.get("exception") or view["broken"][:2]))
            continue
        row, path = expected.get(key, (None, None))
        if view["tab"] != tab_text(row):
            bad.append((*key, f"tab shows {view['tab']!r}, the file says {tab_text(row)!r}"))
            continue
        count["score shown = results file"] += 1
        if view.get("levels"):
            d = (row or {}).get("detail") or {}
            box = lambda b: b is not None and len(b) == 4
            want = {"word": sum(box(m.get("reference_bbox")) for m in d.get("matches", []))
                            + sum(box(b.get("bbox")) for b in d.get("scored_boxes", []) + d.get("unmatched_predictions", [])),
                    "line": len(d.get("line_matches", [])) + len(d.get("predicted_lines", [])),
                    "block": len(d.get("block_matches", [])) + len(d.get("blocks", []))}
            for level, got in view["levels"].items():
                offered = level == "word" or bool(d.get({"line": "line_matches", "block": "block_matches"}[level]))
                if got["broken"]:
                    bad.append((*key, level, got["broken"][:2]))
                elif got["shown"] != (level if offered else "word"):
                    bad.append((*key, level, f"level shown {got['shown']!r}"))
                elif offered and got["rects"] != want[level]:
                    bad.append((*key, level, f"{got['rects']} boxes drawn, the row records {want[level]}"))
                elif offered:
                    count[f"geometry {level} boxes drawn = recorded"] += 1
        if row is None:
            count["no row, shown as not recorded"] += 1
        elif path is None:
            count["no ledger entry, flagged on the page" if view.get("call_problem") else "NO LEDGER ENTRY, NOT FLAGGED"] += 1
        elif not path.exists():
            if view.get("call_problem") and row.get("error"):
                count["failed call without a file, flagged on the page"] += 1
            else:
                bad.append((*key, f"call file missing: {path}"))
        elif view.get("call") == str(path.relative_to(ROOT)):
            count["call shown = the file the run names"] += 1
        else:
            bad.append((*key, f"shows call {view.get('call')!r}, expected {path.relative_to(ROOT)}"))
    engines = {e for e, _, _ in expected}
    print(f"run {baseline}; {len(pages)} pages rendered ({', '.join(sorted(pages)[:6])}{', …' if len(pages) > 6 else ''}); {len(engines)} engines; {len(views)} views")
    for k, v in sorted(count.items()):
        print(f"  {k}: {v}")
    for b in bad[:40]:
        print("  PROBLEM", b)
    print("OK" if not bad else f"{len(bad)} problems")
    return not bad


# ---------- driving Chrome ----------
class Page:
    def __init__(self, ws):
        self.ws, self.n = ws, 0

    async def send(self, method, **params):
        self.n += 1
        await self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            msg = json.loads(await self.ws.recv())
            if msg.get("id") == self.n:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg["result"]

    async def eval(self, expression, timeout=600):
        result = await self.send("Runtime.evaluate", expression=expression, awaitPromise=True,
                                 returnByValue=True, timeout=timeout * 1000)
        if "exceptionDetails" in result:
            raise RuntimeError(result["exceptionDetails"].get("exception", {}).get("description") or result["exceptionDetails"])
        return result["result"].get("value")

    async def open(self, url):
        await self.send("Page.navigate", url="about:blank")
        await self.send("Page.navigate", url=url)
        deadline = time.time() + 120
        while not await self.eval("typeof ready !== 'undefined'"):
            if time.time() > deadline:
                raise RuntimeError(f"page did not start: {url}")
            await asyncio.sleep(0.2)


@contextlib.asynccontextmanager
async def chrome_page():
    """A headless Chrome tab, as a Page, torn down with its profile afterwards."""
    profile = Path(tempfile.mkdtemp(prefix="viewer-check-"))
    chrome = subprocess.Popen([CHROME, "--headless=new", "--disable-gpu", "--remote-debugging-port=9333",
                               f"--user-data-dir={profile}", "--window-size=1500,1100", "about:blank"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                targets = json.load(urllib.request.urlopen("http://127.0.0.1:9333/json/list"))
                break
            except OSError:
                time.sleep(0.1)
        target = next(t for t in targets if t["type"] == "page")
        async with connect(target["webSocketDebuggerUrl"], max_size=None) as ws:
            page = Page(ws)
            await page.send("Page.enable")
            yield page
    finally:
        chrome.terminate()
        chrome.wait()
        shutil.rmtree(profile, ignore_errors=True)


async def sweep_text(page, base, query="sweep"):
    """Open the page with ?<query> and return the audit text checks/sweep.js writes."""
    await page.open(f"{base}?{query}")
    deadline = time.time() + 1800
    while not await page.eval("!!document.getElementById('audit')"):
        if time.time() > deadline:
            raise RuntimeError("sweep did not finish")
        await asyncio.sleep(1)
    return await page.eval("document.getElementById('audit').textContent")


async def screenshots(page, base, shots, shot_dir):
    shot_dir.mkdir(parents=True, exist_ok=True)
    await page.send("Emulation.setDeviceMetricsOverride", width=1500, height=1100, deviceScaleFactor=1, mobile=False)
    for view in shots:
        await page.open(f"{base}#{view}")
        await page.eval("ready")
        size = (await page.send("Page.getLayoutMetrics"))["cssContentSize"]
        png = await page.send("Page.captureScreenshot", captureBeyondViewport=True,
                              clip={"x": 0, "y": 0, "width": size["width"], "height": min(size["height"], 8000), "scale": 1})
        out = shot_dir / (view.replace("/", "__").replace("=", "-") + ".png")
        out.write_bytes(b64decode(png["data"]))
        print("wrote", out)


async def run(base, shots, shot_dir, query):
    async with chrome_page() as page:
        if shots:
            await screenshots(page, base, shots, shot_dir)
            return True
        text = await sweep_text(page, base, query)
    views = [json.loads(x) for x in text.splitlines() if x.strip()]
    return compare(views, *expected_views())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--port", type=int, default=8000, help="port the repository is served on")
    p.add_argument("--all", action="store_true", help="render every page, not only the first of each family (slow)")
    p.add_argument("--screenshots", metavar="DIR", type=Path, help="save PNGs of the view hashes given after it")
    p.add_argument("views", nargs="*", help="engine/page/leg[/how] hashes for --screenshots")
    a = p.parse_args()
    url = f"http://localhost:{a.port}/viewer/viewer.html"
    sys.exit(0 if asyncio.run(run(url, a.views if a.screenshots else [], a.screenshots, "sweep=all" if a.all else "sweep")) else 1)
