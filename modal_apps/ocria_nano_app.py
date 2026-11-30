"""Modal app: OCRia-nano-1 (LlamaIndex's 8.1M CPU pipeline via LiteParse). CPU-only."""

import modal

GPU_TYPE = "CPU"
CPU_CORES = 4.0
MEMORY_MB = 8192
LITEPARSE_VERSION = "2.21.4"   # PyPI 2026-11-27; pins OCRIA_NANO_VERSION="1.0.0"
# liteparse 2.21.4 downloads the model files sha256-pinned per file (package.rs
# @ python-v2.21.4) from llamaindex/OCRia-nano-1 resolve/v1.0.0; that tag's
# commit, recorded for provenance (weights last changed at f4b83490, v0.1.7):
MODEL_ID = "llamaindex/OCRia-nano-1"
MODEL_REVISION = "11f092be242844361666e8bac97da168b0f4a299"  # tag v1.0.0
MODEL_DIR = "/models/liteparse"

# Parser settings (LiteParse docs "OCRia-nano-1" guide + parser.py @ 2.21.4):
# markdown output (tables as Markdown pipes, HTML when cells span),
# keep_headers_footers so page furniture stays in the markdown (house choice,
# as for indra/MinerU/dots), emit_word_boxes for the geometry leg, OCR workers
# matched to the allocated cores. Images are converted to a one-page PDF
# internally and rendered at 250 dpi; an image without DPI metadata is assumed
# 150 dpi (image_pdf.rs), so corpus pages upsample x1.67 per side — the
# library's documented default path, recorded per call below.
OCR_BACKEND = "ocria-nano"
OUTPUT_FORMAT = "markdown"
KEEP_HEADERS_FOOTERS = True
EMIT_WORD_BOXES = True
NUM_WORKERS = 4

image = (
    modal.Image.debian_slim(python_version="3.12")
    # Pillow is only for the warm-up page render: liteparse itself does not
    # depend on it (first deploy crash-looped on `from PIL import Image`).
    .pip_install(f"liteparse=={LITEPARSE_VERSION}", "Pillow==12.3.0")
    # Pull the sha256-pinned model package (plus its ONNX Runtime) at build
    # time so containers start offline.
    .env({"LITEPARSE_MODEL_DIR": MODEL_DIR})
    .run_commands(
        f"mkdir -p {MODEL_DIR} && LITEPARSE_MODEL_DIR={MODEL_DIR} "
        "python -c \"from liteparse import models; models.pull('ocria-nano')\""
    )
)

app = modal.App("ocr-bench-ocria-nano")


def _norm_rect(x, y, width, height, page_w: float, page_h: float):
    """Page-space (x, y, w, h) -> normalised [x0, y0, x1, y1], or None."""
    try:
        x, y, width, height = float(x), float(y), float(width), float(height)
    except (TypeError, ValueError):
        return None
    if not page_w or not page_h:
        return None
    return [x / page_w, y / page_h, (x + width) / page_w, (y + height) / page_h]


def _result_to_item(result, model_version: str, meta: dict | None = None) -> dict:
    """One LiteParse ParseResult (single-page image) -> the app's response dict.

    Pure adapter over the 2.21.4 types: pages[ParsedPage(width, height, text,
    markdown, text_items[TextItem(x, y, width, height, text, confidence,
    words[WordBox])])], page_errors. Coordinates are page viewport space with
    the page's own width/height, so normalisation stays frame-consistent
    whatever DPI the image was rendered at.
    """
    import re

    pages = list(getattr(result, "pages", None) or ())
    page_errors = [f"page {getattr(e, 'page_num', '?')}: {getattr(e, 'message', e)}"
                   for e in getattr(result, "page_errors", None) or ()]
    if not pages:
        return {
            "raw_text": "",
            "structured_output": {"page_errors": page_errors},
            "model_version": model_version,
            "prompt_used": None,
            "error": "liteparse returned no pages" + (
                f" ({'; '.join(page_errors)})" if page_errors else ""),
        }
    page = pages[0]
    page_w, page_h = float(page.width), float(page.height)
    markdown = page.markdown or ""

    structured: dict = {
        "markdown": markdown,
        "page_size_pts": [page_w, page_h],
    }
    if meta:
        structured.update(meta)
    if page_errors:
        structured["page_errors"] = page_errors
    if len(pages) > 1:
        structured["extra_pages_ignored"] = len(pages) - 1

    tables = [{"html": m.group(0)}
              for m in re.finditer(r"<table\b.*?</table>", markdown, flags=re.I | re.S)]
    if tables:
        structured["tables"] = tables

    lines, words, lines_with_words = [], [], 0
    for item in getattr(page, "text_items", None) or ():
        bbox = _norm_rect(item.x, item.y, item.width, item.height, page_w, page_h)
        if not (bbox and str(item.text).strip()):
            continue
        line = {"text": str(item.text), "bbox": bbox}
        conf = getattr(item, "confidence", None)
        if conf is not None:
            line["confidence"] = float(conf)
        lines.append(line)
        got = False
        for word in getattr(item, "words", None) or ():
            wbox = _norm_rect(word.x, word.y, word.width, word.height, page_w, page_h)
            if wbox and str(word.text).strip():
                entry = {"text": str(word.text), "bbox": wbox}
                if conf is not None:
                    entry["confidence"] = float(conf)
                words.append(entry)
                got = True
        lines_with_words += int(got)
    structured["lines"] = lines
    structured["lines_with_word_boxes"] = lines_with_words
    structured["word_box_method"] = ("liteparse emit_word_boxes: per-word "
                                     "sub-boxes on each text item, page space")

    if words and lines_with_words == len(lines):
        structured["words"] = words
        structured["geometry_granularity"] = "word"
        structured["geometry_coordinates"] = "normalized_xyxy"
    elif lines:
        structured["text_regions"] = [{"text": l["text"], "bbox": l["bbox"]}
                                      for l in lines]
        structured["geometry_granularity"] = "line"
        structured["geometry_coordinates"] = "normalized_xyxy"
        if words:
            structured["partial_word_boxes"] = words

    return {
        # One text item per row in reading order (ParsedPage.text), furniture
        # included; the markdown view is scored separately.
        "raw_text": page.text,
        "structured_output": structured,
        "model_version": model_version,
        "prompt_used": None,
        "error": "; ".join(page_errors) if page_errors else None,
    }


@app.cls(
    image=image,
    cpu=CPU_CORES,
    memory=MEMORY_MB,
    timeout=1800,
    startup_timeout=600,
    scaledown_window=30,
    max_containers=1,
)
class OCRiaNanoInference:
    @modal.enter()
    def load_model(self) -> None:
        import importlib.metadata as md
        import time

        t0 = time.perf_counter()
        from liteparse import LiteParse

        version = md.version("liteparse")
        if version != LITEPARSE_VERSION:
            raise RuntimeError(f"liteparse {version} != pinned {LITEPARSE_VERSION}")
        self._parser = LiteParse(
            ocr_backend=OCR_BACKEND,
            output_format=OUTPUT_FORMAT,
            keep_headers_footers=KEEP_HEADERS_FOOTERS,
            emit_word_boxes=EMIT_WORD_BOXES,
            num_workers=NUM_WORKERS,
        )

        # Representative warm-up: a rendered text page exercises detection,
        # routing, recognition, layout and the word-box path once.
        import tempfile
        from pathlib import Path

        from PIL import Image, ImageDraw

        warm = Image.new("RGB", (1200, 400), "white")
        draw = ImageDraw.Draw(warm)
        for i, line in enumerate(("INVOICE 00123", "Total due: 1,234.56",
                                  "Date 2026-11-29")):
            draw.text((40, 40 + i * 110), line, fill="black", font_size=64)
        with tempfile.TemporaryDirectory() as td:
            warm_path = Path(td) / "warmup.png"
            warm.save(warm_path)
            self._parser.parse(warm_path)

        self._startup_gpu_seconds = time.perf_counter() - t0
        self._startup_cost_applied = False

    @modal.exit()
    def shutdown(self) -> None:
        parser = getattr(self, "_parser", None)
        if parser is not None:
            parser.close()
            self._parser = None

    def _model_version(self) -> str:
        return (f"{MODEL_ID}@v1.0.0[{MODEL_REVISION[:12]}] "
                f"liteparse=={LITEPARSE_VERSION} ocria-nano CPU "
                f"workers={NUM_WORKERS} markdown furniture=on word_boxes=on")

    # ------------------------------------------------------------------ API
    @modal.method()
    def run_ocr(self, image_bytes: bytes, mime_type: str = "image/png",
                prompt: str | None = None, response_format: dict | None = None) -> dict:
        import time

        t0 = time.perf_counter()
        response = self._one({"bytes": image_bytes, "mime_type": mime_type,
                              "prompt": prompt, "response_format": response_format})
        response["gpu_seconds"] = time.perf_counter() - t0
        response["gpu_type"] = GPU_TYPE
        startup, cold = self._take_startup_metadata()
        response["startup_gpu_seconds"] = startup
        response["is_cold_start"] = cold
        return response

    @modal.method()
    def run_ocr_batch(self, files: list[dict], prompt: str | None = None,
                      response_format: dict | None = None) -> dict:
        import time

        started = time.perf_counter()
        results = []
        for item in files:
            merged = dict(item)
            merged.setdefault("prompt", prompt)
            merged.setdefault("response_format", response_format)
            response = self._one(merged)
            response["document_path"] = item.get("document_path")
            results.append(response)
        batch_seconds = time.perf_counter() - started
        startup, cold = self._take_startup_metadata()
        return {
            "results": results,
            "batch_gpu_seconds": batch_seconds,
            "gpu_type": GPU_TYPE,
            "startup_gpu_seconds": startup,
            "is_cold_start": cold,
        }

    # ------------------------------------------------------------- internals
    def _take_startup_metadata(self) -> tuple[float, bool]:
        if not getattr(self, "_startup_cost_applied", True):
            self._startup_cost_applied = True
            return getattr(self, "_startup_gpu_seconds", 0.0), True
        return 0.0, False

    def _error(self, exc: Exception) -> dict:
        return {
            "raw_text": "",
            "structured_output": {},
            "model_version": self._model_version(),
            "prompt_used": None,
            "error": f"{exc.__class__.__name__}: {str(exc) or repr(exc)}",
        }

    def _one(self, item: dict) -> dict:
        try:
            if item.get("prompt") is not None or item.get("response_format") is not None:
                raise ValueError("OCRia-nano/LiteParse is a fixed pipeline and takes "
                                 "no prompt; engines.py must declare accepts_task=False")
            return self._recognise(item["bytes"], item.get("mime_type", "image/png"))
        except Exception as exc:  # never raise out of a batch
            return self._error(exc)

    def _recognise(self, image_bytes: bytes, mime_type: str) -> dict:
        import tempfile
        from pathlib import Path

        suffix = ".jpg" if mime_type == "image/jpeg" else ".png"
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / f"page{suffix}"
            path.write_bytes(image_bytes)
            # Images must go in as a PATH: parse(bytes) assumes PDF bytes,
            # while a path is converted to a one-page PDF natively.
            result = self._parser.parse(path)
        meta = {"pipeline_config": {
            "ocr_backend": OCR_BACKEND, "output_format": OUTPUT_FORMAT,
            "keep_headers_footers": KEEP_HEADERS_FOOTERS,
            "emit_word_boxes": EMIT_WORD_BOXES, "num_workers": NUM_WORKERS,
            "image_render": "image->1-page PDF at 250 dpi; images without DPI "
                            "metadata are assumed 150 dpi (library default)",
        }}
        return _result_to_item(result, self._model_version(), meta)
