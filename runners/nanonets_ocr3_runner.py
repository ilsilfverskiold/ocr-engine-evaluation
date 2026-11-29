"""Nanonets-OCR-3 via the hosted Docstrange extraction API.

Contract read from the vendor's public OpenAPI spec
(extraction-api.nanonets.com/openapi.json, 2026-11-29), cross-checked against
three vendor-written clients. One synchronous call per page. Three
configurations, selected by the harness's sentinels, never by prompt text:
markdown (the default conversion), flat key-value JSON (the API's documented
schema-free mode - what makes key_value applicable, unlike Datalab), and
JSON-Schema extraction via json_options. No model snapshot exists below the
name "nanonets-ocr-3": the request_config echo is persisted per call and a
change is drift."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from runners.base import (OCRResult, OCRRunner, OCRTask, ProviderResponseError,
                          provider_payload, sent_record)

API_URL = "https://extraction-api.nanonets.com/api/v1/extract/sync"
MODEL_TYPE = "nanonets-ocr-3"   # spec: specify explicitly "to avoid changes when defaults are updated"
# Hinting would mix Google Vision / Paddle OCR into the measured result; the
# spec documents false as "send only the raw image to the vision model".
USE_OCR_HINTING = "false"
USD_PER_PAGE = 0.01             # $1 = 100 credits, 1 credit/page (pricing bundle, 2026-11-29)
HTTP_TIMEOUT = 300              # the vendor's own benchmark harness value

KV_SENTINEL = "__nanonets_flat_json__"
SCHEMA_SENTINEL = "__nanonets_json_schema__"

_TABLE_RE = re.compile(r"<table\b.*?</table>", re.IGNORECASE | re.DOTALL)


def _mime(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return "application/pdf"
    if suffix in (".jpg", ".jpeg"):
        return "image/jpeg"
    return "image/png"


def _format_content(body: dict, key: str):
    """result.<key>.content per the spec's ExtractionFormatResult; tolerant of
    a flat result.<key> value so a shape change surfaces as data, not a crash."""
    result = body.get("result")
    if not isinstance(result, dict):
        return None, None
    entry = result.get(key)
    if isinstance(entry, dict):
        return entry.get("content"), entry.get("metadata")
    return entry, None


class NanonetsOCR3Runner(OCRRunner):
    name = "nanonets_ocr_3"
    supports_pdf = True
    accepts_task = True   # sentinel-selected configurations only

    def __init__(self) -> None:
        import requests

        self._requests = requests
        self._api_key = os.environ["NANONETS_API_KEY"]
        self._session = requests.Session()

    # ---------------------------------------------------------------- entry
    def run(self, document_path: Path, task: OCRTask | None = None) -> OCRResult:
        if task is None:
            return self._call(document_path, "markdown", None, None, None)
        if task.prompt == KV_SENTINEL:
            result = self._call(document_path, "json", None, task, "key_value")
            result.metadata["sent"] = sent_record(
                None, "configuration selector: the API's flat key-value JSON "
                      "mode (output_format=json, no json_options)",
                "none: the mode is selected by configuration, not prompt")
            return result
        if task.prompt == SCHEMA_SENTINEL and task.json_schema:
            result = self._call(document_path, "json", task.json_schema, task,
                                "schema")
            result.metadata["sent"] = sent_record(
                None, "no instruction text: json_options carries the schema",
                "JSON schema as Docstrange json_options", schema_separately=True)
            return result
        raise ValueError(
            f"nanonets_ocr_3 cannot answer task leg "
            f"{getattr(task, 'leg', None)!r}: the API takes no free prompt "
            f"(custom_instructions is deliberately unused); only the default "
            f"markdown pass, {KV_SENTINEL} and {SCHEMA_SENTINEL} are wired")

    # ----------------------------------------------------------------- HTTP
    def _post(self, path: Path, data: dict) -> dict:
        for attempt in range(4):
            with path.open("rb") as fh:
                resp = self._session.post(
                    API_URL,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    files={"file": (path.name, fh, _mime(path))},
                    data=data, timeout=HTTP_TIMEOUT, allow_redirects=False)
            if resp.status_code == 429 and attempt < 3:
                retry_after = resp.headers.get("Retry-After")
                try:
                    delay = max(1.0, float(retry_after))
                except (TypeError, ValueError):
                    delay = 5.0 * (attempt + 1)
                time.sleep(delay)
                continue
            try:
                body = resp.json()
            except ValueError:
                raise ProviderResponseError(
                    f"Nanonets: non-JSON response (HTTP {resp.status_code})",
                    {"body": resp.text},
                    {"http_status": resp.status_code})
            if not 200 <= resp.status_code < 300 or not isinstance(body, dict):
                raise ProviderResponseError(
                    f"Nanonets: HTTP {resp.status_code}", body,
                    {"http_status": resp.status_code})
            return body
        raise RuntimeError("Nanonets: rate limited after retries")

    # ----------------------------------------------------------------- call
    def _call(self, path: Path, output_format: str, schema: dict | None,
              task: OCRTask | None, leg: str | None) -> OCRResult:
        t0 = self._timer()
        data = {
            "output_format": output_format,
            "model_type": MODEL_TYPE,
            "use_ocr_hinting": USE_OCR_HINTING,
        }
        if schema is not None:
            data["json_options"] = json.dumps(schema)
        body = self._post(path, data)
        latency = self._elapsed(t0)

        status = body.get("status")
        success = body.get("success")
        error = None
        if success is False or (status is not None and status != "completed"):
            error = f"NanonetsError: success={success} status={status}: " \
                    f"{body.get('error') or 'processing did not complete'}"

        pages = body.get("pages_processed")
        page_count = int(pages) if isinstance(pages, (int, float)) and pages else 1
        cost = USD_PER_PAGE  # per page; pages_processed recorded below

        structured: dict = {}
        if output_format == "markdown":
            content, fmt_meta = _format_content(body, "markdown")
            raw_text = content if isinstance(content, str) else ""
            if not error and not isinstance(content, str):
                error = "NanonetsError: requested markdown missing from reply"
            tables = [{"html": m.group(0)} for m in _TABLE_RE.finditer(raw_text)]
            if tables:
                structured["tables"] = tables
        else:
            content, fmt_meta = _format_content(body, "json")
            if isinstance(content, str):
                raw_text = content
                structured["raw_model_output"] = content
            elif content is not None:
                raw_text = json.dumps(content, ensure_ascii=False)
            else:
                raw_text = ""
                if not error:
                    error = "NanonetsError: requested json missing from reply"
            validation = (fmt_meta or {}).get("schema_validation") if fmt_meta else None
            if validation is not None:
                structured["schema_validation"] = validation

        request_config = body.get("request_config")
        return OCRResult(
            engine_name=self.name,
            document_path=str(path),
            raw_text=raw_text,
            structured_output=structured,
            latency_seconds=latency,
            cost_per_page=cost,
            page_count=page_count,
            # No snapshot pin exists; the echo is the only version signal.
            model_version=(f"{MODEL_TYPE} (unpinned; request_config echo: "
                           f"{json.dumps(request_config, sort_keys=True) if request_config else 'none returned'})"),
            metadata={
                "request_config": request_config,
                "record_id": body.get("record_id"),
                "created_at": body.get("created_at"),
                "processing_time": body.get("processing_time"),
                "pages_processed": pages,
                "output_format": output_format,
                "model_type": MODEL_TYPE,
                "use_ocr_hinting": USE_OCR_HINTING,
                "leg": leg or "default",
                "cost_usd_per_page": cost,
                "cost_source": "list rate $0.01/page x pages_processed "
                               "(pricing bundle 2026-11-29); no per-request "
                               "charge field is documented",
            },
            raw_response=provider_payload(body),
            error=error,
        )
