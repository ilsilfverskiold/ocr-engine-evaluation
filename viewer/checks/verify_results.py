"""Check the Results view against the saved files, recomputed independently in Python.

Opens the viewer in headless Chrome with ?sweep=results: checks/sweep.js renders the Results view under a set
of filters (every leg × tier, every document type, a cost sort, a linear time axis, tier and engine colouring,
three score-axis starts) and dumps every table cell and sidebar dot. This script rebuilds the same selections
from the files and recomputes each number with the harness's own functions (evaluation.reporting.mean_metric,
metric_value, low_cases and _operations; run_benchmark.engine_operational), then compares cell by cell.

Serve the repository first (python -m http.server 8000 in the repository directory), then from it:

    python viewer/checks/verify_results.py

Needs the `websockets` package and Google Chrome.
"""
import argparse
import asyncio
import collections
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import verify  # noqa: E402  (the Chrome driver and file helpers)
from verify import lines, published_run  # noqa: E402
from engines import ENGINES  # noqa: E402
from evaluation import reporting as R  # noqa: E402
import run_benchmark as rb  # noqa: E402
from engines import ENGINES  # noqa: E402

LEG_ORDER = ["text", "markdown", "tables", "key_value", "schema", "geometry"]
TIERS = ["easy", "medium", "hard"]
METRICS = {leg: R.METRICS[leg] + R.EXTRA_METRICS.get(leg, []) for leg in LEG_ORDER}
LOWER_IS_BETTER = {"cost", "rec", "cost_all", "rec_all"} | {
    "m:" + key for leg in LEG_ORDER for _, key, up in METRICS[leg] if not up}


def stem(r):
    return Path(r["document_path"]).stem


def num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def recorded(c):
    """The report's cost and seconds of a ledger row: steady_*, else the plain field."""
    cost = c.get("steady_cost_per_page")
    if cost is None:
        cost = c.get("cost_per_page")
    sec = c.get("steady_latency_seconds")
    if sec is None:
        sec = c.get("latency_seconds")
    return (cost if num(cost) else None), (sec if num(sec) else None)


# ---------- the rows and calls the page reads ----------
def load():
    baseline, manifest = published_run()
    legs = [l for l in LEG_ORDER if l in manifest["legs"]]
    rows = lines(ROOT / f"results/runs/{baseline}_results.jsonl")
    ledger = lines(ROOT / f"results/runs/{baseline}_inference.jsonl")
    published = [r for r in rows if r["leg"] in legs]
    # reporting._operations: the last non-error ledger row for (engine, page, pass).
    index = {(c["engine_name"], c["document_path"], c.get("pass_name") or "default"): c for c in ledger if not c.get("error")}
    return {
        "baseline": baseline, "legs": legs, "rows": published, "judge": [r for r in rows if r["leg"] == "judge"],
        "ledger": ledger, "index": index,
        "cases": {(c["page"], c["leg"]) for c in R.low_cases(published)},
        "kv_table_fields": json.loads(KV_TABLE_FIELDS.read_text())["pages"] if KV_TABLE_FIELDS.exists() else {},
        "engines": sorted({r["engine_name"] for r in published}),
    }


KV_OUT = "kv_outside_tables_accuracy"
KV_TABLE_FIELDS = ROOT / "documents/structured_references/kv_table_fields.json"


def kv_outside_tables(r, pages):
    """viewer.js kvOutsideTables: the row's field verdicts without the page's gold-table cells, counted as the score counts."""
    page, d = pages.get(stem(r)), r.get("detail") or {}
    verdicts = d.get("verdicts")
    if not page or not isinstance(verdicts, list) or page["structured_reference_sha256"] != (d.get("label_review") or {}).get("gold_sha256"):
        return None
    cells = set(page["table_fields"])
    counted = [v for v in verdicts if v["path"] not in cells and v["verdict"] != "blank_not_returned"]
    return sum(v["verdict"] in ("correct", "blank_ok") for v in counted) / len(counted) if counted else None


FAIL_LEGS, FAIL_MIN_OCR, FAIL_DOABLE = ("text", "markdown", "tables"), 3, 0.8
FAIL_SHARE = {"third": 1 / 3, "half": 1 / 2, "twothirds": 2 / 3, "all": 1}


def fail_cases(rows, f):
    """results.js failCases: pages where at least the chosen share of the scored OCR models (>= 3) are below the
    chosen score while some engine scored 0.8 or more; Text, Markdown and Tables only."""
    below, share = float(f.get("fbelow", "0.5")), FAIL_SHARE.get(f.get("fshare", "half"), 1 / 2)
    groups = defaultdict(list)
    for r in rows:
        if r["leg"] in FAIL_LEGS and R.valid(r):
            groups[(stem(r), r["leg"])].append(r)
    out = set()
    for key, rs in groups.items():
        ocr = [r for r in rs if ENGINES[r["engine_name"]].engine_type == "ocr_model"]
        failed = [r for r in ocr if r["score"] < below]
        if len(ocr) >= FAIL_MIN_OCR and failed and len(failed) >= share * len(ocr) - 1e-9 and max(r["score"] for r in rs) >= FAIL_DOABLE:
            out.add(key)
    return out


def in_type(f, engine):
    return f.get("etype", "all") == "all" or ENGINES[engine].engine_type == f["etype"]


def select(data, f):
    return [r for r in data["rows"] if (f["tier"] == "all" or r["tier"] == f["tier"]) and (f["type"] == "all" or r["doc_type"] == f["type"])
            and in_type(f, r["engine_name"])]


def selected_calls(data, rows, f):
    stems = {stem(r) for r in rows}
    return [c for c in data["ledger"] if stem(c) in stems and in_type(f, c["engine_name"])]


# ---------- expected tables ----------
def leg_table(data, legrows, leg, f):
    engines = sorted({r["engine_name"] for r in legrows})
    buckets = {e: [r for r in legrows if r["engine_name"] == e] for e in engines}
    participants = [e for e in engines if any(R.valid(r) or r.get("error") for r in buckets[e])]
    tiers = [t for t in TIERS if any(R.valid(r) and r["tier"] == t for r in legrows)]
    if len(tiers) < 2:
        tiers = []
    ops = R._operations(legrows, data["ledger"])
    fails = fail_cases(data["rows"], f) if leg in FAIL_LEGS else None
    out = {}
    for e in participants:
        rs = buckets[e]
        kept = [r for r in rs if (stem(r), r["leg"]) not in data["cases"]]
        row = {"score": R.mean_metric(rs), "noout": R.mean_metric(kept), "pages": sum(R.valid(r) for r in rs),
               "errors": sum(bool(r.get("error")) for r in rs), "unscored": sum(r.get("scoring_status") == "unscored" for r in rs),
               "pending": sum(bool((r.get("metrics") or {}).get("kv_pending_key_review")) and not r.get("error") for r in rs)}
        if fails is not None:
            row["nofail"] = R.mean_metric([r for r in rs if (stem(r), r["leg"]) not in fails])
        for t in tiers:
            row["tier:" + t] = R.mean_metric([r for r in rs if r["tier"] == t])
        if leg == "key_value" and data["kv_table_fields"]:
            row["kvout"] = R.mean_metric([{**r, "metrics": {**(r.get("metrics") or {}), KV_OUT: kv_outside_tables(r, data["kv_table_fields"])}}
                                          for r in rs], KV_OUT)
        for _, key, _ in METRICS[leg]:
            row["m:" + key] = R.mean_metric(rs, key)
            row["mn:" + key] = sum(R.valid(r) and isinstance(R.metric_value(r, key), (int, float))
                                   and math.isfinite(R.metric_value(r, key)) for r in rs)
        o = ops.get(e) or {}
        row.update(cost=o.get("cost"), rec=o.get("latency"), cost_n=o.get("cost_n", 0), rec_n=o.get("latency_n", 0),
                   tin=o.get("input_tokens"), tout=o.get("output_tokens"))
        out[e] = row
    return out, buckets


def families(data, f, rows, leg=None, buckets=None, legtable=None, ops=None):
    """By document type: chosen families x chosen measures (a leg's score and metrics, or each leg's score)."""
    scope = [r for r in rows if r["leg"] == leg] if leg else rows
    kinds = sorted({r["doc_type"] for r in scope if R.valid(r)})
    if len(kinds) < 2:
        return None
    pick = lambda v, every: every if v == "all" else [x for x in v.split(",") if x]
    types = [k for k in kinds if k in pick(f.get("ftypes", "all"), kinds)]
    if leg:
        ids = ["score"] + [key for _, key, _ in METRICS[leg]]
        measures = [(m, m) for m in ids if m in pick(f.get("fm", "score"), ids)]
        engines = [e for e, rs in buckets.items() if any(R.valid(r) or r.get("error") for r in rs)]
    else:
        measures = [(l, "score") for l in data["legs"] if l in pick(f.get("flegs", "all"), data["legs"])]
        engines = sorted({r["engine_name"] for r in rows if R.valid(r) or r.get("error")})
    if not types or not measures:
        return None
    extras = [x for x in ("cost", "rec") if x in f.get("fx", "").split(",")]
    out = {}
    for e in engines:
        row = {}
        for k in types:
            for mid, key in measures:
                col = ("t:" + k if mid == "score" else f"t:{k}:{mid}") if leg else f"t:{k}:{mid}"
                src = buckets[e] if leg else [r for r in rows if r["engine_name"] == e and r["leg"] == mid]
                ks = [r for r in src if r["doc_type"] == k]
                row[col] = R.mean_metric(ks, key)
                row["tn:" + col[2:]] = sum(R.valid(r) and isinstance(R.metric_value(r, key), (int, float))
                                           and math.isfinite(R.metric_value(r, key)) for r in ks)
        if all(v is None for c, v in row.items() if c.startswith("t:")):
            continue
        for x in extras:
            row[x] = legtable[e][x] if leg else (ops.get(e) or {}).get("cost_per_page" if x == "cost" else "latency_s")
        out[e] = row
    return out or None


def families_flip(data, f, rows, leg=None, buckets=None):
    """The by-document-type table flipped: one row per chosen document type, chosen engines x measures across."""
    scope = [r for r in rows if r["leg"] == leg] if leg else rows
    kinds = sorted({r["doc_type"] for r in scope if R.valid(r)})
    if len(kinds) < 2:
        return None
    pick = lambda v, every: every if v == "all" else [x for x in v.split(",") if x]
    types = [k for k in kinds if k in pick(f.get("ftypes", "all"), kinds)]
    if leg:
        ids = ["score"] + [key for _, key, _ in METRICS[leg]]
        measures = [(m, m) for m in ids if m in pick(f.get("fm", "score"), ids)]
        engines = sorted(e for e, rs in buckets.items() if any(R.valid(r) or r.get("error") for r in rs))
    else:
        measures = [(l, "score") for l in data["legs"] if l in pick(f.get("flegs", "all"), data["legs"])]
        engines = sorted({r["engine_name"] for r in rows if R.valid(r) or r.get("error")})
    engines = [e for e in engines if e in pick(f.get("feng", "all"), engines)]
    if not types or not measures or not engines:
        return None
    tier = {r["doc_type"]: r["tier"] for r in rows}
    out = {}
    for k in types:
        row = {"pages": len({stem(r) for r in scope if R.valid(r) and r["doc_type"] == k})}
        for e in engines:
            for mid, key in measures:
                src = buckets[e] if leg else [r for r in rows if r["engine_name"] == e and r["leg"] == mid]
                row[f"e:{e}:{mid}"] = R.mean_metric([r for r in src if r["doc_type"] == k], key)
        if any(v is not None for c, v in row.items() if c.startswith("e:")):
            out[f"{k} \u00b7 {tier[k]}"] = row
    return out or None


LEG_TITLES = {"text": "Text", "markdown": "Markdown", "tables": "Tables", "key_value": "Key-value", "schema": "Schema", "geometry": "Geometry"}
TYPE_ORDER = ["general_vlm", "ocr_model", "pipeline", "document_api"]


def type_best(f, lines):
    """Engine types: per line and type, the best engine and the cheapest of the type within `near` of it (4 d.p.)."""
    near = float(f.get("near", 0.1))
    present = {ENGINES[x["engine"]].engine_type for line in lines for x in line["entries"]}
    out = {}
    for line in lines:
        row = {}
        for t in [t for t in TYPE_ORDER if t in present]:
            cand = [x for x in line["entries"] if x["score"] is not None and ENGINES[x["engine"]].engine_type == t]
            if not cand:
                row[t] = None
                continue
            best = sorted(cand, key=lambda x: (-round(x["score"], 4), x["cost"] is None, x["cost"] or 0, x["engine"]))[0]
            close = [x for x in cand if round(x["score"], 4) >= round(best["score"], 4) - near - 1e-9]
            cheap = sorted(close, key=lambda x: (x["cost"] is None, x["cost"] or 0, x["rec"] is None, x["rec"] or 0,
                                                 -round(x["score"], 4), x["engine"]))[0]
            row[t] = (best["engine"], best["score"], cheap["engine"], cheap["score"])
        out[line["label"]] = row
    return out


def judge_pages(data, f):
    out = {}
    for r in data["judge"]:
        if num(r.get("score")) and (f["tier"] == "all" or r["tier"] == f["tier"]) and (f["type"] == "all" or r["doc_type"] == f["type"]) \
                and in_type(f, r["engine_name"]):
            out.setdefault(r["engine_name"], {})["p:" + stem(r)] = r["score"]
    return out or None


def judge_table(data, f):
    rows = [r for r in data["judge"] if num(r.get("score")) and (f["tier"] == "all" or r["tier"] == f["tier"])
            and (f["type"] == "all" or r["doc_type"] == f["type"]) and in_type(f, r["engine_name"])]
    if not rows:
        return None
    kinds = sorted({r["doc_type"] for r in rows})
    out = {}
    for e in {r["engine_name"] for r in rows}:
        rs = [r for r in rows if r["engine_name"] == e]
        row = {"acc": mean([r["score"] for r in rs]), "docs": len(rs)}
        for k in kinds:
            ks = [r["score"] for r in rs if r["doc_type"] == k]
            row["j:" + k] = mean(ks) if ks else None
            row["jn:" + k] = len(ks)
        out[e] = row
    return out


def pages_table(data, buckets):
    out = {}
    for e, rs in buckets.items():
        if not any(R.valid(r) or r.get("error") for r in rs):
            continue
        for r in rs:
            c = data["index"].get((e, r["document_path"], r.get("pass_name") or "default"))
            cost, rec = recorded(c) if c else (None, None)
            out[(e, stem(r))] = {"score": r["score"] if R.valid(r) else None, "cost": cost, "rec": rec,
                                 "tier": r["tier"], "type": r["doc_type"]}
    return out


def ranks(rows, key, higher):
    vals = {e: r.get(key) for e, r in rows.items()}
    return {e: None if v is None else 1 + sum((o > v if higher else o < v) for o in vals.values() if o is not None)
            for e, v in vals.items()}


def expected(data, f):
    rows = select(data, f)
    tables = {}
    if f["leg"] == "all":
        per_leg = {leg: leg_table(data, [r for r in rows if r["leg"] == leg], leg, f)[0] for leg in data["legs"]}
        engines = sorted({r["engine_name"] for r in rows if R.valid(r) or r.get("error")})
        ops = rb.engine_operational(selected_calls(data, rows, f))
        glance, opsrows = {}, {}
        for e in engines:
            o = ops.get(e) or {}
            glance[e] = {"leg:" + leg: (per_leg[leg].get(e) or {}).get("score") for leg in data["legs"]}
            glance[e].update(pages=len({stem(r) for r in rows if r["engine_name"] == e and R.valid(r)}),
                             cost=o.get("cost_per_page"), rec=o.get("latency_s"))
            if o.get("cost_per_page") is not None or o.get("latency_s") is not None:
                opsrows[e] = {"cost": o.get("cost_per_page"), "rec": o.get("latency_s"), "cost_all": o.get("cost_all_passes"),
                              "passes": o.get("passes"), "documents": o.get("documents")}
        tables["glance"] = glance
        tables["typebest:all"] = type_best(f, [{"label": LEG_TITLES[leg], "entries": [dict(engine=e, **r) for e, r in per_leg[leg].items()]}
                                               for leg in data["legs"]])
        if f.get("fflip", "0") == "1":
            fam = families_flip(data, f, rows)
            if fam:
                tables["familiesflip:all"] = fam
        else:
            fam = families(data, f, rows, ops=ops)
            if fam:
                tables["families:all"] = fam
        tables["ops"] = opsrows
        # How cost scales with volume: the primary pass's $/page times each page volume.
        tables["costscale"] = {e: {"cost": r["cost"], **{f"v{n}": r["cost"] * n for n in (1000, 10000, 100000, 1000000)}}
                               for e, r in opsrows.items() if r["cost"] is not None}
        # Score against cost per leg at scale: engines within `near` of the leg's best score (4 d.p.), cheapest first
        # ($/page, then s/page, unrecorded last), the first `top`; their own $/page and s/page times the volume.
        vol, near, top, scale = float(f.get("vol", 1e6)), float(f.get("near", 0.1)), int(f.get("top", 10)), {}
        for leg in [l for l in data["legs"] if f.get("sleg", "all") in ("all", l)]:
            scored = [(e, r) for e, r in per_leg[leg].items() if r["score"] is not None]
            if not scored:
                continue
            best = max(round(r["score"], 4) for _, r in scored)
            ranked = sorted(((e, r) for e, r in scored if round(r["score"], 4) >= best - near - 1e-9),
                            key=lambda x: (x[1]["cost"] is None, x[1]["cost"] or 0, x[1]["rec"] is None, x[1]["rec"] or 0,
                                           -round(x[1]["score"], 4), x[0]))[:top]
            for e, r in ranked:
                par, _ = R.parallel_seconds(ENGINES[e].default_limits, vol, r["rec"], r["tin"], r["tout"])
                scale[(leg, e)] = {"score": r["score"], "cost": r["cost"], "rec": r["rec"],
                                   "costAt": None if r["cost"] is None else r["cost"] * vol,
                                   "timeAt": None if r["rec"] is None else r["rec"] * vol,
                                   "parAt": par}
        tables["scale"] = scale
    else:
        leg = f["leg"]
        legrows = [r for r in rows if r["leg"] == leg]
        table, buckets = leg_table(data, legrows, leg, f)
        if table:   # the page prints a sentence instead of an empty table
            tables["leg:" + leg] = table
            tier = {r["doc_type"]: r["tier"] for r in rows}
            lines = [{"label": "all document types", "entries": [dict(engine=e, **r) for e, r in table.items()]}]
            for k in sorted({r["doc_type"] for r in legrows if R.valid(r)}):
                if len({stem(r) for r in legrows if R.valid(r) and r["doc_type"] == k}) < 5:
                    continue   # the page gives document types with fewer than 5 scored pages no row of their own
                lines.append({"label": f"{k} \u00b7 {tier[k]}", "entries": [
                    dict(engine=e, cost=r["cost"], rec=r["rec"], score=R.mean_metric([x for x in buckets[e] if x["doc_type"] == k]))
                    for e, r in table.items()]})
            tables["typebest:" + leg] = type_best(f, lines)
        if f.get("fflip", "0") == "1":
            fam = families_flip(data, f, rows, leg=leg, buckets=buckets)
            if fam:
                tables["familiesflip:" + leg] = fam
        else:
            fam = families(data, f, rows, leg=leg, buckets=buckets, legtable=table)
            if fam:
                tables["families:" + leg] = fam
        tables["pages:" + leg] = pages_table(data, buckets)
        if leg == "text":
            j = judge_table(data, f)
            if j:
                tables["judge"] = j
                tables["judgepages"] = judge_pages(data, f)
    dots = {e: [R.mean_metric([r for r in rows if r["engine_name"] == e and r["leg"] == leg]) for leg in data["legs"]]
            for e in data["engines"]}
    return tables, dots


# ---------- comparison ----------
def close(a, b):
    a = None if a in ("", None) else a
    b = None if b in ("", None) else b
    if a is None or b is None:
        return a is None and b is None
    try:
        x, y = float(a), float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)
    return abs(x - y) <= 1e-9 * max(1.0, abs(x), abs(y))


def compare(views, data):
    count, bad = collections.Counter(), []
    for view in views:
        f = dict(view["filter"])
        label = "/".join(f"{k}={v}" for k, v in f.items() if v != "all") or "defaults"
        if view.get("exception") or view.get("broken"):
            bad.append((label, view.get("exception") or view["broken"][:2]))
            continue
        tables, dots = expected(data, f)
        shown = view["tables"]
        for name in sorted(set(tables) | set(shown)):
            if name not in shown:
                bad.append((label, name, "table expected but not rendered"))
                continue
            if name not in tables:
                bad.append((label, name, "table rendered but not expected"))
                continue
            exp, got = tables[name], shown[name]
            if name.startswith("typebest:"):
                got_rows = {r["engine"]: r for r in got}
                if set(got_rows) != set(exp):
                    bad.append((label, name, f"rows differ: shown-only {sorted(set(got_rows) - set(exp))[:5]}, expected-only {sorted(set(exp) - set(got_rows))[:5]}"))
                    continue
                for key, erow in exp.items():
                    if set(erow) != set(got_rows[key]) - {"engine"}:
                        bad.append((label, name, key, f"type columns differ: {sorted(set(got_rows[key]) - {'engine'})} vs {sorted(erow)}"))
                        continue
                    for t, ev in erow.items():
                        cell = got_rows[key][t]
                        if ev is None:
                            ok = cell in ("", None)
                        else:
                            parts = str(cell).split("|")
                            ok = len(parts) == 4 and parts[0] == ev[0] and parts[2] == ev[2] and close(parts[1], ev[1]) and close(parts[3], ev[3])
                        if ok:
                            count["cells agree"] += 1
                        else:
                            bad.append((label, name, key, t, f"shown {cell!r}, expected {ev!r}"))
                continue
            if name.startswith("pages:"):
                got_rows = {(r["engine"], r["page"]): r for r in got}
            elif name == "scale":
                got_rows = {(r["leg"], r["engine"]): r for r in got}
            else:
                got_rows = {r["engine"]: r for r in got}
            if set(got_rows) != set(exp):
                bad.append((label, name, f"rows differ: shown-only {sorted(set(got_rows) - set(exp))[:5]}, expected-only {sorted(set(exp) - set(got_rows))[:5]}"))
                continue
            if name.startswith("families"):
                exp_cols = {c for r in exp.values() for c in r if c.startswith(("t:", "e:")) or c in ("cost", "rec", "pages")}
                got_cols = {c for r in got for c in r if c != "engine"}
                if exp_cols != got_cols:
                    bad.append((label, name, f"columns differ: shown-only {sorted(got_cols - exp_cols)[:5]}, expected-only {sorted(exp_cols - got_cols)[:5]}"))
            # The page shows optional columns only when they carry something; check that too.
            if name.startswith("leg:"):
                any_noout = any(f"{r['noout']:.4f}" != f"{r['score']:.4f}" if r["noout"] is not None and r["score"] is not None else r["noout"] != r["score"] for r in exp.values())
                any_nofail = any(r.get("nofail") is not None and r["score"] is not None and f"{r['nofail']:.4f}" != f"{r['score']:.4f}" for r in exp.values())
                for col, present in (("noout", any_noout), ("nofail", any_nofail), ("unscored", any(r["unscored"] for r in exp.values())), ("pending", any(r["pending"] for r in exp.values()))):
                    if present != (col in next(iter(got), {})):
                        bad.append((label, name, f"column {col} {'missing' if present else 'shown without content'}"))
                sort_key = f.get("sort", "score") if any(f.get("sort", "score") in r for r in got) else "score"
                higher = sort_key not in LOWER_IS_BETTER if f.get("dir") is None else f["dir"] == "desc"
                rk = ranks(exp, sort_key, higher)
            for key, erow in exp.items():
                grow = got_rows[key]
                for col, ev in erow.items():
                    if col not in grow:
                        continue
                    if close(grow[col], ev):
                        count["cells agree"] += 1
                    else:
                        bad.append((label, name, key, col, f"shown {grow[col]!r}, expected {ev!r}"))
                if name.startswith("leg:") and "rank" in grow:
                    if close(grow["rank"], rk[key] if rk[key] is not None else "—"):
                        count["ranks agree"] += 1
                    else:
                        bad.append((label, name, key, "rank", f"shown {grow['rank']!r}, expected {rk[key]!r}"))
        for engine, shown_dots in view["dots"]:
            exp_dots = dots.get(engine)
            if exp_dots is None:
                bad.append((label, "dots", engine, "engine not expected in the sidebar"))
                continue
            for leg, (g, e) in zip(data["legs"], zip(shown_dots, exp_dots)):
                if close(g, e):
                    count["dots agree"] += 1
                else:
                    bad.append((label, "dots", engine, leg, f"shown {g!r}, expected {e!r}"))
        count["views checked"] += 1
    print(f"run {data['baseline']}; {len(data['engines'])} engines; {len(views)} filter views")
    for k, v in sorted(count.items()):
        print(f"  {k}: {v}")
    for b in bad[:60]:
        print("  PROBLEM", b)
    print("OK" if not bad else f"{len(bad)} problems")
    return not bad


async def run(base, dump_path):
    async with verify.chrome_page() as page:
        text = await verify.sweep_text(page, base, "sweep=results")
    if dump_path:
        dump_path.write_text(text)
    views = [json.loads(x) for x in text.splitlines() if x.strip()]
    return compare(views, load())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--port", type=int, default=8000, help="port the repository is served on")
    p.add_argument("--dump", type=Path, help="also save the page's JSON lines here")
    a = p.parse_args()
    url = f"http://localhost:{a.port}/viewer/viewer.html"
    sys.exit(0 if asyncio.run(run(url, a.dump)) else 1)
