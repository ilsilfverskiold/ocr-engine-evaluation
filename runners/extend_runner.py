"""Extend (extend.ai) hosted parsing and supplied-schema extraction.

Contract: docs.extend.ai API reference @ api version 2026-02-09, read
2026-11-29. Both engine versions are pinned - the only candidate API in the
expansion that supports pinning. One upload + one async run per call (the
sync endpoints are documented as testing-only with a 5-minute cap, and
rotation metadata is reported only on a file's first run, so every attempt
uploads fresh).

Legs: the parse run answers text/markdown (chunks), tables (HTML blocks) and
key_value (the parse 2.x `key_value` blocks' structured form tree - the
Textract-FORMS-class untargeted path; flattening rule fixed below, before any
reply was seen). Word-level OCR boxes are requested and persisted raw, but
geometry is NOT declared in the registry until probe E1 settles the
coordinate frame (page points vs dpi-scaled) - the Datalab precedent. Schema
goes through an extract run with the document's JSON Schema sent literally;
Extend documents a restricted key charset that every corpus schema violates,
so a rejection here is recorded as the engine's answer until probe E3/E4
decides whether the documented `extend:name` aliasing is adopted."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from runners.base import (OCRResult, OCRRunner, OCRTask, ProviderResponseError,
                          provider_payload, sent_record)

API_BASE = "https://api.extend.ai"
API_VERSION = "2026-02-09"          # header x-extend-api-version
PARSE_ENGINE = "parse_performance"
PARSE_ENGINE_VERSION = "2.5.0"      # pinned 2026-11-29; becomes the API default 12/03
EXTRACT_PROCESSOR = "extraction_performance"
EXTRACT_VERSION = "4.11.0"          # pinned (latest stable, 2026-10-07)

# $0.01 per credit; parse_performance 2.5.0 is listed at the new-versions
# $0.01/page price (legacy versions 2 credits) - the run's usage.breakdown is
# authoritative and recorded; these are the fallback estimates.
USD_PER_CREDIT = 0.01
PARSE_LIST_CREDITS_PER_PAGE = 1.0
EXTRACT_LIST_CREDITS_PER_PAGE = 3.0  # plus its own parse line item

POLL_DEADLINE_SECONDS = 900
POLL_INITIAL_DELAY = 2.0
POLL_MAX_DELAY = 15.0
HTTP_TIMEOUT = 120


def _mime(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return "application/pdf"
    if suffix in (".jpg", ".jpeg"):
        return "image/jpeg"
    return "image/png"


def _flatten_form(nodes) -> tuple[list[dict], list[str]]:
    """KeyValueFormNode tree -> Textract-shaped [{key, value}] pairs + table HTML.

    Rule fixed at build time, before any reply exists: a `key` node with
    direct answer children becomes one pair - text_field/signature_field
    children contribute their content, empty_field contributes a blank
    (printed symbols around a blank are form furniture, not a value), and a
    selection_group contributes the labels of its selected options. Nested
    `key` children are their own pairs (the innermost-key rule). `table`
    nodes carry their grid as HTML and are collected separately.
    """
    pairs: list[dict] = []
    tables: list[str] = []

    def selection_labels(group) -> str:
        chosen = []
        for option in group.get("children") or ():
            if option.get("type") == "key":
                mark = next((c for c in option.get("children") or ()
                             if c.get("type") == "selection"), None)
                if mark is not None and mark.get("selected"):
                    chosen.append(str(option.get("content") or "").strip())
            elif option.get("type") == "selection" and option.get("selected"):
                chosen.append("selected")
        return ", ".join(c for c in chosen if c)

    def walk(node) -> None:
        kind = node.get("type")
        children = list(node.get("children") or ())
        if kind == "table":
            if node.get("content"):
                tables.append(str(node["content"]))
            for child in children:
                walk(child)
            return
        if kind == "key":
            answers: list[str] = []
            has_answer_slot = False
            for child in children:
                ctype = child.get("type")
                if ctype in ("text_field", "signature_field"):
                    has_answer_slot = True
                    answers.append(str(child.get("content") or "").strip())
                elif ctype == "empty_field":
                    has_answer_slot = True   # a printed blank: value ""
                elif ctype == "selection_group":
                    has_answer_slot = True
                    label = selection_labels(child)
                    if label:
                        answers.append(label)
            if has_answer_slot:
                pairs.append({"key": str(node.get("content") or ""),
                              "value": " ".join(a for a in answers if a).strip()})
            for child in children:
                if child.get("type") in ("key", "table"):
                    walk(child)
            return
        for child in children:
            walk(child)

    for node in nodes or ():
        walk(node)
    return pairs, tables


def _omit_union_fields(node, dropped: list[str], prefix: str = ""):
    """Drop properties whose type is a multi-type union - Extend's documented
    schema contract rejects them server-side (probe E3, HTTP 400: "Only
    combinations of a primitive type and null are supported").

    The owner's NuExtract ruling applies identically here: fields the
    interface cannot express are omitted, never asked, and score as missing;
    every omission is recorded per call. The dropped set is the same
    multi-type-union class the NuExtract SDK omits (441 of 3,316 corpus
    fields), so both engines face the same limitation the same way.
    """
    if not isinstance(node, dict):
        return node
    out = {k: v for k, v in node.items() if k not in ("properties", "items", "required")}
    props = node.get("properties")
    if isinstance(props, dict):
        kept = {}
        for key, child in props.items():
            kind = child.get("type") if isinstance(child, dict) else None
            non_null = ([t for t in kind if t != "null"]
                        if isinstance(kind, list) else None)
            if non_null is not None and len(non_null) > 1:
                dropped.append(prefix + key)
                continue
            kept[key] = _omit_union_fields(child, dropped, f"{prefix}{key}.")
        out["properties"] = kept
        required = node.get("required")
        if isinstance(required, list):
            out["required"] = [k for k in required if k in kept]
    elif "required" in node:
        out["required"] = node["required"]
    if isinstance(node.get("items"), dict):
        out["items"] = _omit_union_fields(node["items"], dropped, prefix + "[].")
    elif "items" in node:
        out["items"] = node["items"]
    return out


import re as _re

_SAFE_KEY_RE = _re.compile(r"[^A-Za-z0-9_\- ()]")


def _alias_keys(node, prefix: str = ""):
    """Render property keys in the charset Extend's validator enforces - its
    400s name the rule verbatim: "letters, numbers, underscores, hyphens,
    spaces, and parentheses" (probes E3/E4, 2026-11-30). The rule applies to
    extend:name values too (the second 400 rejected the em dash THERE), so
    the documented name override cannot carry the printed label - instead the
    key itself becomes the closest legal rendering (each disallowed character
    becomes "-": "Item 1 — Item" -> "Item 1 - Item"), which is what the model
    sees. Returns the rewritten schema and a rename tree used to map the
    extraction back to the ORIGINAL keys, so the scored JSON carries the same
    labels as every other engine's answer; a key already in the charset is
    sent untouched."""
    if not isinstance(node, dict):
        return node, {}
    out = dict(node)
    tree: dict = {}
    props = node.get("properties")
    if isinstance(props, dict):
        new_props, used = {}, set()
        for key, child in props.items():
            safe = _SAFE_KEY_RE.sub("-", key) or "field"
            if safe != key:
                base, n = safe, 2
                while safe in used or (safe in props and safe != key):
                    safe = f"{base}-{n}"
                    n += 1
            used.add(safe)
            child_aliased, child_tree = _alias_keys(child, f"{prefix}{key}.")
            new_props[safe] = child_aliased
            tree[safe] = (key, child_tree)
        out["properties"] = new_props
        required = node.get("required")
        if isinstance(required, list):
            rename = {orig: safe for safe, (orig, _t) in tree.items()}
            out["required"] = [rename.get(k, k) for k in required]
    if isinstance(node.get("items"), dict):
        items_aliased, items_tree = _alias_keys(node["items"], prefix + "[].")
        out["items"] = items_aliased
        if items_tree:
            tree["[]"] = (None, items_tree)
    return out, tree


def _flatten_renames(tree: dict, prefix: str = "") -> list[dict]:
    """The rename tree as flat {safe, original} pairs, renamed keys only."""
    pairs = []
    for safe, (original, child) in tree.items():
        if safe == "[]":
            pairs += _flatten_renames(child, prefix + "[].")
            continue
        if original is not None and original != safe:
            pairs.append({"safe": prefix + safe, "original": prefix + original})
        pairs += _flatten_renames(child, f"{prefix}{original or safe}.")
    return pairs


def _restore_keys(value, tree: dict):
    """Extraction output with safe keys -> the original printed labels."""
    if isinstance(value, list):
        child_tree = tree.get("[]", (None, tree))[1] if "[]" in tree else tree
        return [_restore_keys(v, child_tree) for v in value]
    if not isinstance(value, dict):
        return value
    out = {}
    for key, child in value.items():
        original, child_tree = tree.get(key, (key, {}))
        out[original if original is not None else key] = _restore_keys(child, child_tree)
    return out


def _run_error(run: dict) -> str | None:
    status = run.get("status")
    if status in ("FAILED", "CANCELLED"):
        return (f"ExtendError: {status}: {run.get('failureReason')}: "
                f"{run.get('failureMessage') or ''}".strip())
    if status != "PROCESSED":
        return f"ExtendError: run ended in status {status!r}"
    return None


class ExtendRunner(OCRRunner):
    name = "extend_parse_2_5"
    supports_pdf = True
    accepts_task = True   # schema leg only, via the vendor extract run

    def __init__(self) -> None:
        import requests

        self._requests = requests
        self._api_key = os.environ["EXTEND_API_KEY"]
        self._session = requests.Session()

    @property
    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self._api_key}",
                "x-extend-api-version": API_VERSION}

    # ---------------------------------------------------------------- entry
    def run(self, document_path: Path, task: OCRTask | None = None) -> OCRResult:
        if task is None:
            return self._run_parse(document_path)
        if task.leg == "schema" and task.json_schema:
            result = self._run_extract(document_path, task.json_schema)
            result.metadata["sent"] = sent_record(
                None, "no instruction text: the extract run receives only the "
                      "schema (extractionRules unused)",
                "JSON schema as the extract config schema", schema_separately=True)
            return result
        raise ValueError(
            f"extend_parse_2_5 cannot answer task leg {task.leg!r}: parse "
            "takes no prompt; key_value comes natively from the parse run's "
            "form blocks; only the schema leg uses an extract run")

    # ----------------------------------------------------------------- HTTP
    def _json(self, resp, stage: str) -> dict:
        try:
            body = resp.json()
        except ValueError:
            raise ProviderResponseError(
                f"Extend {stage}: non-JSON response (HTTP {resp.status_code})",
                {"body": resp.text}, {"http_status": resp.status_code, "stage": stage})
        if not 200 <= resp.status_code < 300 or not isinstance(body, dict):
            raise ProviderResponseError(
                f"Extend {stage}: HTTP {resp.status_code}: "
                f"{body.get('code') if isinstance(body, dict) else ''} "
                f"{body.get('message') if isinstance(body, dict) else ''}".strip(),
                body, {"http_status": resp.status_code, "stage": stage,
                       "retryable": body.get("retryable") if isinstance(body, dict) else None})
        return body

    def _upload(self, path: Path) -> dict:
        with path.open("rb") as fh:
            resp = self._session.post(
                f"{API_BASE}/files/upload", headers=self._headers,
                files={"file": (path.name, fh, _mime(path))},
                timeout=HTTP_TIMEOUT, allow_redirects=False)
        body = self._json(resp, "upload")
        if not body.get("id"):
            raise ProviderResponseError("Extend upload reply has no file id", body)
        return body

    def _create_run(self, endpoint: str, payload: dict) -> dict:
        for attempt in range(4):
            resp = self._session.post(
                f"{API_BASE}/{endpoint}", headers=self._headers,
                json=payload, timeout=HTTP_TIMEOUT, allow_redirects=False)
            if resp.status_code == 429 and attempt < 3:
                retry_after = resp.headers.get("Retry-After")
                try:
                    delay = max(1.0, float(retry_after))
                except (TypeError, ValueError):
                    delay = 5.0 * (attempt + 1)
                time.sleep(delay)
                continue
            body = self._json(resp, endpoint)
            if not body.get("id"):
                raise ProviderResponseError(f"Extend {endpoint} reply has no run id", body)
            return body
        raise RuntimeError(f"Extend {endpoint}: rate limited after retries")

    def _poll(self, endpoint: str, run_id: str) -> dict:
        deadline = time.monotonic() + POLL_DEADLINE_SECONDS
        delay = POLL_INITIAL_DELAY
        while True:
            try:
                resp = self._session.get(
                    f"{API_BASE}/{endpoint}/{run_id}", headers=self._headers,
                    timeout=HTTP_TIMEOUT, allow_redirects=False)
                body = (None if resp.status_code == 429 or resp.status_code >= 500
                        else self._json(resp, f"{endpoint} poll"))
            except (self._requests.ConnectionError, self._requests.Timeout):
                body = None
            if body is not None and body.get("status") not in ("PENDING", "PROCESSING"):
                return body
            if time.monotonic() + delay > deadline:
                raise TimeoutError(
                    f"Extend {endpoint}/{run_id} not finished after "
                    f"{POLL_DEADLINE_SECONDS}s")
            time.sleep(delay)
            delay = min(POLL_MAX_DELAY, delay * 1.5)

    def _execute(self, path: Path, endpoint: str, payload_for) -> tuple[dict, dict]:
        """Upload then create + poll one run; keep run ids on failure."""
        upload = run = None
        try:
            upload = self._upload(path)
            run = self._create_run(endpoint, payload_for(upload["id"]))
            final = self._poll(endpoint, run["id"])
            return upload, final
        except Exception as exc:
            reply = exc.raw_response if isinstance(exc, ProviderResponseError) else {}
            metadata = exc.metadata if isinstance(exc, ProviderResponseError) else {}
            metadata = {**metadata,
                        "file_id": (upload or {}).get("id"),
                        "run_id": (run or {}).get("id"), "endpoint": endpoint}
            if run is not None or upload is not None:
                reply = {"upload": provider_payload(upload), "run": provider_payload(run),
                         "error_response": reply}
            raise ProviderResponseError(str(exc), reply, metadata) from exc

    # ---------------------------------------------------------------- usage
    @staticmethod
    def _cost(run: dict, page_count: int, list_credits: float) -> tuple[float, str]:
        usage = run.get("usage") or {}
        credits = usage.get("totalCredits", usage.get("credits"))
        if isinstance(credits, (int, float)):
            return (credits * USD_PER_CREDIT) / max(1, page_count), \
                "usage.totalCredits x $0.01/credit"
        return list_credits * USD_PER_CREDIT, \
            "estimated list credits (no usage returned)"

    # ---------------------------------------------------------------- parse
    def _run_parse(self, path: Path) -> OCRResult:
        t0 = self._timer()
        config = {
            "target": "markdown",
            "engine": PARSE_ENGINE,
            "engineVersion": PARSE_ENGINE_VERSION,
            "chunkingStrategy": {"type": "page"},
            "blockOptions": {
                "tables": {"targetFormat": "html"},
                "keyValue": {"structuredOutputEnabled": True},
            },
            "advancedOptions": {"returnOcr": {"words": True}},
            "useCache": False,
        }
        upload, run = self._execute(
            path, "parse_runs", lambda fid: {"file": {"id": fid}, "config": config})
        latency = self._elapsed(t0)

        error = _run_error(run)
        output = run.get("output") or {}
        chunks = output.get("chunks") or []
        raw_text = "\n\n".join(str(c.get("content") or "") for c in chunks)
        if not error and not chunks:
            error = "ExtendError: PROCESSED run returned no chunks"

        forms: list[dict] = []
        tables: list[dict] = []
        for chunk in chunks:
            for block in chunk.get("blocks") or ():
                btype = block.get("type")
                if btype == "table" and block.get("content"):
                    tables.append({"html": str(block["content"]),
                                   "block_id": block.get("id")})
                elif btype == "key_value":
                    form = (block.get("details") or {}).get("form")
                    if form:
                        block_pairs, block_tables = _flatten_form(form)
                        forms.extend(block_pairs)
                        tables.extend({"html": html, "block_id": block.get("id"),
                                       "from_form": True} for html in block_tables)

        structured: dict = {}
        if tables:
            structured["tables"] = tables
        if forms:
            structured["forms"] = forms
        structured["form_flattening"] = (
            "key -> joined text/signature children; empty_field -> blank; "
            "selection_group -> selected option labels; nested keys recurse")
        # Word boxes persisted RAW: the coordinate frame (page points vs
        # dpi-scaled, output.metadata.pages[].dpi) is unverified until probe
        # E1, so no normalised geometry is emitted and the registry does not
        # declare the leg yet. Nothing is lost - a rescore after E1 can read
        # these from the saved call.
        ocr_words = (output.get("ocr") or {}).get("words")
        if ocr_words:
            structured["ocr_words_raw"] = ocr_words
            structured["ocr_frame"] = {
                "pages": (output.get("metadata") or {}).get("pages"),
                "note": "frame unverified until probe E1; not scored as geometry",
            }

        metrics = run.get("metrics") or {}
        page_count = int(metrics.get("pageCount") or 1)
        cost, cost_source = self._cost(run, page_count, PARSE_LIST_CREDITS_PER_PAGE)
        return OCRResult(
            engine_name=self.name,
            document_path=str(path),
            raw_text=raw_text,
            structured_output=structured,
            latency_seconds=latency,
            cost_per_page=cost,
            page_count=page_count,
            model_version=f"extend {PARSE_ENGINE}@{PARSE_ENGINE_VERSION} "
                          f"api={API_VERSION}",
            metadata={
                "file_id": upload.get("id"),
                "run_id": run.get("id"),
                "status": run.get("status"),
                "cache_hit": run.get("cacheHit"),
                "request_config": config,
                "config_echo": run.get("config"),
                "usage": run.get("usage"),
                "cost_usd_per_page": cost,
                "cost_source": cost_source,
                "processing_time_ms": metrics.get("processingTimeMs"),
            },
            raw_response={"upload": provider_payload(upload),
                          "run": provider_payload(run)},
            error=error,
        )

    # -------------------------------------------------------------- extract
    def _run_extract(self, path: Path, schema: dict) -> OCRResult:
        t0 = self._timer()
        dropped: list[str] = []
        sent_schema = _omit_union_fields(schema, dropped)
        sent_schema, rename_tree = _alias_keys(sent_schema)
        config = {
            "baseProcessor": EXTRACT_PROCESSOR,
            "baseVersion": EXTRACT_VERSION,
            # The document's JSON Schema minus the multi-type-union fields
            # Extend's contract rejects server-side (see _omit_union_fields;
            # probe E3 2026-11-30 400'd on the unions first - whether the
            # literal keys also need the documented extend:name aliasing is
            # settled by the re-probe, since validation order is unknown).
            "schema": sent_schema,
            "parseConfig": {"engine": PARSE_ENGINE,
                            "engineVersion": PARSE_ENGINE_VERSION},
        }
        upload, run = self._execute(
            path, "extract_runs", lambda fid: {"file": {"id": fid}, "config": config})
        latency = self._elapsed(t0)

        error = _run_error(run)
        output = run.get("output") or {}
        value = output.get("value")
        if not error and value is None:
            error = "ExtendError: PROCESSED extract run returned no output.value"
        if isinstance(value, (dict, list)):
            # Safe keys -> the original printed labels, so the scored JSON
            # carries the same keys as every other engine's answer.
            value = _restore_keys(value, rename_tree)
        raw_text = (json.dumps(value, ensure_ascii=False)
                    if isinstance(value, (dict, list)) else "")

        cost, cost_source = self._cost(
            run, 1, EXTRACT_LIST_CREDITS_PER_PAGE + PARSE_LIST_CREDITS_PER_PAGE)
        meta_config = {k: v for k, v in config.items() if k != "schema"}
        return OCRResult(
            engine_name=self.name,
            document_path=str(path),
            raw_text=raw_text,
            structured_output={
                # Citations/metadata are saved with the call, never scored.
                "extract_metadata": provider_payload(output.get("metadata")),
                # Audit trail: the raw (safe-key) value before key restoration
                # and the rename pairs; the config echo in raw_response keeps
                # the full aliased schema with its extend:name labels.
                "raw_model_output": json.dumps(output.get("value"),
                                               ensure_ascii=False)
                                    if output.get("value") is not None else None,
                "key_aliases": _flatten_renames(rename_tree),
            },
            latency_seconds=latency,
            cost_per_page=cost,
            page_count=1,
            model_version=f"extend {EXTRACT_PROCESSOR}@{EXTRACT_VERSION} "
                          f"parse={PARSE_ENGINE}@{PARSE_ENGINE_VERSION} "
                          f"api={API_VERSION}",
            metadata={
                "file_id": upload.get("id"),
                "run_id": run.get("id"),
                "parse_run_id": run.get("parseRunId"),
                "status": run.get("status"),
                "request_config": meta_config,
                "omitted_union_fields": dropped,
                "usage": run.get("usage"),
                "cost_usd_per_page": cost,
                "cost_source": cost_source,
            },
            raw_response={"upload": provider_payload(upload),
                          "run": provider_payload(run)},
            error=error,
        )
