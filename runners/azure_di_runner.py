"""Azure Document Intelligence: prebuilt-layout with the keyValuePairs add-on.

Contract: Microsoft Learn REST reference for API version 2024-11-30 (v4.0 GA),
read 2026-11-29. One analyze call per page answers five legs: markdown output
(HTML tables in v4), the FREE keyValuePairs feature (untargeted pairs - the
Textract-FORMS-class path, scored through the registry-derived native-forms
branch), and word polygons for geometry. Schema is not applicable: Document
Intelligence has no schema-at-request-time path without training, and Azure
Content Understanding would run a linked GPT model inside - it would measure
GPT, not Azure. The api-version string is the pin; analyzeResult echoes
apiVersion and modelId and both are persisted per call."""

from __future__ import annotations

import base64
import os
import re
import time
from pathlib import Path

from runners.base import (OCRResult, OCRRunner, OCRTask, ProviderResponseError,
                          provider_payload, sent_record)

API_VERSION = "2024-11-30"       # v4.0 GA; the pin
MODEL_ID = "prebuilt-layout"
FEATURES = "keyValuePairs"       # documented as a free add-on for layout
OUTPUT_CONTENT_FORMAT = "markdown"
USD_PER_PAGE = 0.01              # $10/1K pages, Azure retail price API East US, 2026-11-29

POLL_DEADLINE_SECONDS = 600
POLL_INITIAL_DELAY = 1.0
POLL_MAX_DELAY = 10.0
HTTP_TIMEOUT = 120

_TABLE_RE = re.compile(r"<table\b.*?</table>", re.IGNORECASE | re.DOTALL)


def _polygon_bbox(polygon, width: float, height: float):
    """Azure polygon [x1,y1,x2,y2,...] in page units -> normalised xyxy.
    Coordinates are in the input image's own frame (unit 'pixel' for images),
    whatever skew angle Azure detected, so no rotation refusal is needed."""
    try:
        xs = [float(v) for v in polygon[0::2]]
        ys = [float(v) for v in polygon[1::2]]
    except (TypeError, ValueError):
        return None
    if not xs or not ys or not width or not height:
        return None
    return [min(xs) / width, min(ys) / height, max(xs) / width, max(ys) / height]


class AzureDIRunner(OCRRunner):
    name = "azure_di"
    supports_pdf = True
    accepts_task = False   # fixed service: no prompt, no schema path

    def __init__(self) -> None:
        import requests

        self._requests = requests
        self._endpoint = os.environ["AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT"].rstrip("/")
        self._key = os.environ["AZURE_DOCUMENT_INTELLIGENCE_KEY"]
        self._session = requests.Session()

    # ---------------------------------------------------------------- entry
    def run(self, document_path: Path, task: OCRTask | None = None) -> OCRResult:
        if task is not None:
            raise ValueError(
                f"azure_di is a fixed document service and cannot be given a "
                f"task (leg {task.leg!r}); engines.py declares accepts_task=False")
        t0 = self._timer()
        operation = self._submit(document_path)
        body = self._poll(operation)
        latency = self._elapsed(t0)

        status = body.get("status")
        result = body.get("analyzeResult") or {}
        error = None
        if status != "succeeded":
            error = f"AzureDIError: status {status}: {body.get('error')}"

        content = result.get("content") or ""
        if not error and not content:
            error = "AzureDIError: succeeded without content"

        structured: dict = {}
        tables = [{"html": m.group(0)} for m in _TABLE_RE.finditer(content)]
        if tables:
            structured["tables"] = tables

        forms = []
        for pair in result.get("keyValuePairs") or ():
            key = ((pair.get("key") or {}).get("content") or "").strip()
            value = ((pair.get("value") or {}).get("content") or "").strip()
            if key:
                entry = {"key": key, "value": value}
                if pair.get("confidence") is not None:
                    entry["confidence"] = pair["confidence"]
                forms.append(entry)
        if forms:
            structured["forms"] = forms

        pages = result.get("pages") or []
        words = []
        if pages:
            page = pages[0]
            width, height = page.get("width"), page.get("height")
            for word in page.get("words") or ():
                bbox = _polygon_bbox(word.get("polygon"), width, height)
                if bbox and str(word.get("content", "")).strip():
                    entry = {"text": str(word["content"]), "bbox": bbox}
                    if word.get("confidence") is not None:
                        entry["confidence"] = word["confidence"]
                    words.append(entry)
            structured["page"] = {"unit": page.get("unit"),
                                  "width": width, "height": height,
                                  "angle": page.get("angle")}
        if words:
            structured["words"] = words
            structured["geometry_granularity"] = "word"
            structured["geometry_coordinates"] = "normalized_xyxy"

        page_count = max(1, len(pages))
        return OCRResult(
            engine_name=self.name,
            document_path=str(document_path),
            raw_text=content,
            structured_output=structured,
            latency_seconds=latency,
            cost_per_page=USD_PER_PAGE,
            page_count=page_count,
            model_version=(f"{result.get('modelId') or MODEL_ID} "
                           f"api-version={result.get('apiVersion') or API_VERSION} "
                           f"features={FEATURES} format={OUTPUT_CONTENT_FORMAT}"),
            metadata={
                "sent": sent_record(None, "none: fixed document service, no "
                                          "prompt interface"),
                "api_version": result.get("apiVersion") or API_VERSION,
                "model_id": result.get("modelId") or MODEL_ID,
                "features": FEATURES,
                "output_content_format": OUTPUT_CONTENT_FORMAT,
                "status": status,
                "page_count": page_count,
                "cost_usd_per_page": USD_PER_PAGE,
                "cost_source": "list rate $10/1K pages, keyValuePairs free "
                               "(Azure retail price API, East US, 2026-11-29)",
            },
            raw_response=provider_payload(body),
            error=error,
        )

    # ----------------------------------------------------------------- HTTP
    def _submit(self, path: Path) -> str:
        url = (f"{self._endpoint}/documentintelligence/documentModels/"
               f"{MODEL_ID}:analyze?api-version={API_VERSION}"
               f"&outputContentFormat={OUTPUT_CONTENT_FORMAT}&features={FEATURES}")
        payload = {"base64Source": base64.standard_b64encode(path.read_bytes()).decode()}
        for attempt in range(4):
            resp = self._session.post(
                url, headers={"Ocp-Apim-Subscription-Key": self._key},
                json=payload, timeout=HTTP_TIMEOUT, allow_redirects=False)
            if resp.status_code == 429 and attempt < 3:
                retry_after = resp.headers.get("Retry-After")
                try:
                    delay = max(1.0, float(retry_after))
                except (TypeError, ValueError):
                    delay = 5.0 * (attempt + 1)
                time.sleep(delay)
                continue
            if resp.status_code != 202:
                try:
                    body = resp.json()
                except ValueError:
                    body = {"body": resp.text}
                raise ProviderResponseError(
                    f"Azure DI analyze rejected: HTTP {resp.status_code}", body,
                    {"http_status": resp.status_code})
            operation = resp.headers.get("Operation-Location")
            if not operation:
                raise ProviderResponseError(
                    "Azure DI 202 without Operation-Location", {},
                    {"http_status": resp.status_code})
            return operation
        raise RuntimeError("Azure DI: rate limited after retries")

    def _poll(self, operation_url: str) -> dict:
        from urllib.parse import urlparse

        host = urlparse(operation_url).hostname or ""
        endpoint_host = urlparse(self._endpoint).hostname or ""
        if not (host == endpoint_host or host.endswith(".cognitiveservices.azure.com")
                or host.endswith(".azure.com")):
            # Never send the key to a host the service did not document.
            raise RuntimeError(f"unexpected Operation-Location host {host!r}")
        deadline = time.monotonic() + POLL_DEADLINE_SECONDS
        delay = POLL_INITIAL_DELAY
        while True:
            try:
                resp = self._session.get(
                    operation_url, headers={"Ocp-Apim-Subscription-Key": self._key},
                    timeout=HTTP_TIMEOUT, allow_redirects=False)
                if resp.status_code == 429 or resp.status_code >= 500:
                    body = None
                else:
                    body = resp.json()
                    if not isinstance(body, dict):
                        body = None
            except (self._requests.ConnectionError, self._requests.Timeout, ValueError):
                body = None
            if body is not None and body.get("status") not in ("notStarted", "running"):
                return body
            if time.monotonic() + delay > deadline:
                raise TimeoutError(
                    f"Azure DI result not ready after {POLL_DEADLINE_SECONDS}s")
            time.sleep(delay)
            delay = min(POLL_MAX_DELAY, delay * 1.5)
