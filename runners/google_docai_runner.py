"""Google Document AI Form Parser.

One processors.process call per page. The Form Parser returns untargeted form
fields (the Textract-FORMS-class path, scored through the registry-derived
native-forms branch), plain text, simple tables as cell structure (serialised
to HTML mechanically - vendor structure, not invented content), and
word-level tokens with normalised bounding polys for geometry. No markdown
view exists and no schema-at-request-time path is offered without processor
training, so this engine mirrors textract_structured's leg profile exactly.

Pinning: Google processors carry versions. On first use the runner fetches
the processor's defaultProcessorVersion once and then calls THAT version
explicitly (processorVersions/{v}:process), so the whole run executes one
recorded version even if the default changes mid-run.

Auth is a service account (GOOGLE_APPLICATION_CREDENTIALS), not an API key -
the one engine whose credentials do not fit the env-key pattern."""

from __future__ import annotations

import base64
import os
import time
from pathlib import Path

from runners.base import (OCRResult, OCRRunner, OCRTask, ProviderResponseError,
                          provider_payload, sent_record)

USD_PER_PAGE = 0.03   # Form Parser $30/1K pages, first 1M (cloud.google.com/document-ai/pricing, 2026-11-29)
HTTP_TIMEOUT = 300
SCOPE = "https://www.googleapis.com/auth/cloud-platform"


def _mime(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return "application/pdf"
    if suffix in (".jpg", ".jpeg"):
        return "image/jpeg"
    return "image/png"


def _anchor_text(document: dict, anchor: dict | None) -> str:
    """Resolve a textAnchor's segments against document.text."""
    if not anchor:
        return ""
    text = document.get("text") or ""
    segments = anchor.get("textSegments") or []
    if not segments:
        return anchor.get("content") or ""
    parts = []
    for seg in segments:
        start = int(seg.get("startIndex", 0) or 0)
        end = int(seg.get("endIndex", 0) or 0)
        parts.append(text[start:end])
    return "".join(parts)


def _poly_bbox(layout: dict | None):
    """layout.boundingPoly.normalizedVertices -> [x0, y0, x1, y1] in 0-1."""
    vertices = ((layout or {}).get("boundingPoly") or {}).get("normalizedVertices")
    if not vertices:
        return None
    try:
        xs = [float(v.get("x", 0.0)) for v in vertices]
        ys = [float(v.get("y", 0.0)) for v in vertices]
    except (TypeError, ValueError):
        return None
    if not xs or not ys:
        return None
    return [min(xs), min(ys), max(xs), max(ys)]


def _table_html(document: dict, table: dict) -> str:
    """Serialise the Form Parser's table structure to HTML. Mechanical: cell
    text comes from the vendor's own layout anchors, spans from its row/col
    span fields; nothing is inferred."""
    def row_html(row: dict, cell_tag: str) -> str:
        cells = []
        for cell in row.get("cells") or ():
            text = _anchor_text(document, (cell.get("layout") or {}).get("textAnchor"))
            attrs = ""
            if int(cell.get("rowSpan", 1) or 1) > 1:
                attrs += f' rowspan="{int(cell["rowSpan"])}"'
            if int(cell.get("colSpan", 1) or 1) > 1:
                attrs += f' colspan="{int(cell["colSpan"])}"'
            cells.append(f"<{cell_tag}{attrs}>{text.strip()}</{cell_tag}>")
        return "<tr>" + "".join(cells) + "</tr>"

    rows = [row_html(r, "th") for r in table.get("headerRows") or ()]
    rows += [row_html(r, "td") for r in table.get("bodyRows") or ()]
    return "<table>" + "".join(rows) + "</table>"


class GoogleFormParserRunner(OCRRunner):
    name = "google_form_parser"
    supports_pdf = True
    accepts_task = False   # fixed service: no prompt, no untrained schema path
    # Which processor this engine calls, and how its price is recorded. The
    # Document OCR subclass below overrides these four; the parse is shared
    # (a processor that returns no formFields/tables simply yields none).
    PROCESSOR_ENV = "DOCAI_PROCESSOR_ID"
    MODEL_LABEL = "form-parser"
    USD = USD_PER_PAGE
    COST_SOURCE = ("list rate $30/1K pages, first 1M "
                   "(cloud.google.com/document-ai/pricing, 2026-11-29)")

    def __init__(self) -> None:
        import google.auth
        from google.auth.transport.requests import AuthorizedSession

        credentials, _ = google.auth.default(scopes=[SCOPE])
        self._session = AuthorizedSession(credentials)
        self._project = os.environ["DOCAI_PROJECT_ID"]
        self._location = os.environ["DOCAI_LOCATION"]
        self._processor = os.environ[self.PROCESSOR_ENV]
        self._base = (f"https://{self._location}-documentai.googleapis.com/v1/"
                      f"projects/{self._project}/locations/{self._location}/"
                      f"processors/{self._processor}")
        self._version_name: str | None = None   # fetched once, then pinned
        self._version_error: str | None = None

    # ---------------------------------------------------------------- entry
    def run(self, document_path: Path, task: OCRTask | None = None) -> OCRResult:
        if task is not None:
            raise ValueError(
                f"{self.name} is a fixed document service and cannot "
                f"be given a task (leg {task.leg!r}); engines.py declares "
                f"accepts_task=False")
        t0 = self._timer()
        version = self._pinned_version()
        body = self._process(document_path, version)
        latency = self._elapsed(t0)

        document = body.get("document") or {}
        error = None
        if body.get("error"):
            error = f"DocAIError: {body['error']}"
        text = document.get("text") or ""
        if not error and not text:
            error = "DocAIError: reply carries no document.text"

        pages = document.get("pages") or []
        structured: dict = {}
        forms, tables, words = [], [], []
        for page in pages:
            for field in page.get("formFields") or ():
                key = _anchor_text(document, (field.get("fieldName") or {}).get("textAnchor")).strip()
                value = _anchor_text(document, (field.get("fieldValue") or {}).get("textAnchor")).strip()
                if key:
                    entry = {"key": key, "value": value}
                    conf = (field.get("fieldName") or {}).get("confidence")
                    if conf is not None:
                        entry["confidence"] = conf
                    forms.append(entry)
            for table in page.get("tables") or ():
                tables.append({"html": _table_html(document, table)})
            for token in page.get("tokens") or ():
                layout = token.get("layout") or {}
                bbox = _poly_bbox(layout)
                word = _anchor_text(document, layout.get("textAnchor")).strip()
                if bbox and word:
                    entry = {"text": word, "bbox": bbox}
                    if layout.get("confidence") is not None:
                        entry["confidence"] = layout["confidence"]
                    words.append(entry)
        if forms:
            structured["forms"] = forms
        if tables:
            structured["tables"] = tables
        if words:
            structured["words"] = words
            structured["geometry_granularity"] = "word"
            structured["geometry_coordinates"] = "normalized_xyxy"

        page_count = max(1, len(pages))
        return OCRResult(
            engine_name=self.name,
            document_path=str(document_path),
            raw_text=text,
            structured_output=structured,
            latency_seconds=latency,
            cost_per_page=self.USD,
            page_count=page_count,
            model_version=f"{self.MODEL_LABEL} {version or 'default (version fetch failed)'}",
            metadata={
                "sent": sent_record(None, "none: fixed document service, no "
                                          "prompt interface"),
                "processor_version": version,
                "processor_version_error": getattr(self, "_version_error", None),
                "page_count": page_count,
                "cost_usd_per_page": self.USD,
                "cost_source": self.COST_SOURCE,
            },
            raw_response=provider_payload(body),
            error=error,
        )

    # ----------------------------------------------------------------- HTTP
    def _pinned_version(self) -> str | None:
        """Fetch defaultProcessorVersion once; every call then targets it
        explicitly so a default change mid-run cannot change the engine.
        A failed fetch falls back to the default alias but is RECORDED, never
        swallowed (first probe lost the reason)."""
        if self._version_name is None:
            try:
                resp = self._session.get(self._base, timeout=HTTP_TIMEOUT)
                if resp.status_code == 200:
                    self._version_name = (resp.json() or {}).get(
                        "defaultProcessorVersion") or ""
                    self._version_error = (None if self._version_name else
                                           "processor has no defaultProcessorVersion")
                else:
                    self._version_name = ""
                    self._version_error = (f"HTTP {resp.status_code}: "
                                           f"{resp.text[:300]}")
            except Exception as exc:
                self._version_name = ""
                self._version_error = f"{type(exc).__name__}: {exc}"
        return self._version_name or None

    def _process(self, path: Path, version: str | None) -> dict:
        if version:
            # defaultProcessorVersion is a full resource name.
            url = (f"https://{self._location}-documentai.googleapis.com/v1/"
                   f"{version}:process")
        else:
            url = f"{self._base}:process"
        payload = {
            "rawDocument": {
                "content": base64.standard_b64encode(path.read_bytes()).decode(),
                "mimeType": _mime(path),
            },
            "skipHumanReview": True,
        }
        for attempt in range(4):
            resp = self._session.post(url, json=payload, timeout=HTTP_TIMEOUT)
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
                    f"DocAI: non-JSON response (HTTP {resp.status_code})",
                    {"body": resp.text}, {"http_status": resp.status_code})
            if resp.status_code != 200 or not isinstance(body, dict):
                raise ProviderResponseError(
                    f"DocAI: HTTP {resp.status_code}", body,
                    {"http_status": resp.status_code})
            return body
        raise RuntimeError("DocAI: rate limited after retries")


class GoogleOcrTextRunner(GoogleFormParserRunner):
    """Google's Enterprise Document OCR processor: the same words + boxes the
    Form Parser returns, without form fields or tables, at $1.50/1K pages.
    A separate engine because it is a separate Google product - its accuracy
    is measured, never copied from the Form Parser."""
    name = "google_ocr_text"
    PROCESSOR_ENV = "DOCAI_OCR_PROCESSOR_ID"
    MODEL_LABEL = "document-ocr"
    USD = 0.0015
    COST_SOURCE = ("list rate $1.50/1K pages, first 5M "
                   "(cloud.google.com/document-ai/pricing, 2026-11-30)")
