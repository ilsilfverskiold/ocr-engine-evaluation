"""Modal app: Indra OCR 1.2.0 (Datalab's open CPU ONNX pipeline). CPU-only container."""

import modal

GPU_TYPE = "CPU"
CPU_CORES = 4.0
MEMORY_MB = 8192
INDRA_OCR_VERSION = "1.2.0"     # PyPI release 2026-11-24; code Apache-2.0
# ONNX Runtime is unpinned upstream; pinned here to the release current at the
# package's own release date (also the version LiteParse pins).
ONNXRUNTIME_VERSION = "1.31.1"
MODEL_ID = "datalab-to/indra-ocr"
# Tag v1.2.0 (the package's HF_REVISION) resolved to its commit. Weights are
# modified OpenRAIL-M (MODEL_LICENSE in the repo); code is Apache-2.0.
MODEL_REVISION = "b49cce01a91d933d64b99554725185ae77b0a3ed"
MODEL_DIR = "/models/indra-ocr"

# Pipeline options (README "From python" + load() docstring @ v1.2.0):
# furniture=True keeps page headers/footers in the markdown (vendor's own
# benchmark setting; house precedent: MinerU FULL, dots without nohf);
# math=True is the 1.2.0 default; words=True fills Line.words with
# [x0, y0, x1, y1] pixel boxes for the geometry leg. threads matches the
# allocated cores (the vendor's x86 harness gives each page 4 threads).
THREADS = 4
FURNITURE = True
MATH = True
WORDS = True

image = (
    modal.Image.debian_slim(python_version="3.12")
    # opencv (an indra-ocr dependency) needs libGL/glib at import.
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        f"indra-ocr=={INDRA_OCR_VERSION}",
        f"onnxruntime=={ONNXRUNTIME_VERSION}",
        "Pillow==12.3.0",  # warm-up page rendering only
    )
    # Bake the pinned model revision into the image: every container runs the
    # same bytes and startup does not depend on the Hub.
    .run_commands(
        "python -c \"from huggingface_hub import snapshot_download; "
        f"snapshot_download('{MODEL_ID}', revision='{MODEL_REVISION}', "
        f"local_dir='{MODEL_DIR}')\""
    )
    .env({
        "INDRA_OCR_MODEL_DIR": MODEL_DIR,
        "HF_HUB_OFFLINE": "1",
    })
)

app = modal.App("ocr-bench-indra-ocr")


def _norm_box(box, width: int, height: int):
    """Pixel [x0, y0, x1, y1] -> normalised, or None for a degenerate box."""
    try:
        x0, y0, x1, y1 = (float(v) for v in box[:4])
    except (TypeError, ValueError):
        return None
    if not width or not height:
        return None
    return [x0 / width, y0 / height, x1 / width, y1 / height]


def _page_to_item(page, width: int, height: int, model_version: str,
                  meta: dict | None = None) -> dict:
    """One indra Page -> the app's per-document response dict.

    Pure adapter over the Page contract (pipeline.py @ v1.2.0): lines
    (Line.box px xyxy, .text, .conf, .words from load(words=True)), markdown
    (furniture kept), blocks [{"label","bbox","text"}], source/note/rotation/
    skew/vertical/timings. Boxes are in the frame indra read (cv2.imread),
    normalised here by that same frame's size.
    """
    import re

    if getattr(page, "source", "") == "error":
        return {
            "raw_text": "",
            "structured_output": {"page_note": getattr(page, "note", "")},
            "model_version": model_version,
            "prompt_used": None,
            "error": f"indra page error: {getattr(page, 'note', '') or 'unknown'}",
        }

    markdown = page.markdown or ""
    structured: dict = {
        "markdown": markdown,
        "image_size": [width, height],
        "page": {
            "source": page.source,
            "note": getattr(page, "note", ""),
            "rotation": getattr(page, "rotation", 0),
            "skew": getattr(page, "skew", 0.0),
            "vertical": getattr(page, "vertical", False),
            "timings": dict(getattr(page, "timings", {}) or {}),
        },
    }
    if meta:
        structured.update(meta)

    tables = [{"html": m.group(0)}
              for m in re.finditer(r"<table\b.*?</table>", markdown, flags=re.I | re.S)]
    if tables:
        structured["tables"] = tables

    blocks = []
    for block in getattr(page, "blocks", None) or ():
        bbox = _norm_box(block.get("bbox"), width, height)
        if bbox and str(block.get("text", "")).strip():
            blocks.append({"label": block.get("label"), "bbox": bbox,
                           "text": str(block["text"])})
    if blocks:
        structured["blocks"] = blocks

    lines, words, lines_with_words = [], [], 0
    for line in page.lines:
        bbox = _norm_box(line.box, width, height)
        if not (bbox and str(line.text).strip()):
            continue
        lines.append({"text": str(line.text), "bbox": bbox,
                      "confidence": float(line.conf)})
        got = False
        for word in line.words or ():
            wbox = _norm_box(word.box, width, height)
            if wbox and str(word.text).strip():
                words.append({"text": str(word.text), "bbox": wbox,
                              "confidence": float(line.conf)})
                got = True
        lines_with_words += int(got)
    structured["lines"] = lines
    structured["lines_with_word_boxes"] = lines_with_words
    structured["word_box_method"] = ("indra load(words=True): x extent from "
                                     "recognizer character positions, y extent the line's")

    rotation = getattr(page, "rotation", 0) or 0
    if rotation % 360:
        # Boxes are in the turned (upright) frame, not the stored image's frame;
        # the GT frame is the stored image. Same refusal as the Mathpix runner.
        structured["geometry_error"] = (
            f"page was read turned {rotation} degrees; boxes are in the turned "
            f"frame and cannot be mapped to the stored image without the turn")
    elif words and lines_with_words == len(lines):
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
        # One recognised line per row, in reading order (Page.text), with page
        # furniture included; the markdown view is scored separately.
        "raw_text": page.text,
        "structured_output": structured,
        "model_version": model_version,
        "prompt_used": None,
        "error": None,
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
class IndraOCRInference:
    @modal.enter()
    def load_model(self) -> None:
        import importlib.metadata as md
        import time

        t0 = time.perf_counter()
        import indra_ocr

        if indra_ocr.__version__ != INDRA_OCR_VERSION:
            raise RuntimeError(
                f"indra-ocr {indra_ocr.__version__} != pinned {INDRA_OCR_VERSION}")
        self._conv = indra_ocr.load(
            threads=THREADS, furniture=FURNITURE, math=MATH, words=WORDS)

        self._versions = {}
        for pkg in ("indra-ocr", "onnxruntime", "opencv-python",
                    "opencv-python-headless", "numpy", "pypdfium2"):
            try:
                self._versions[pkg] = md.version(pkg)
            except md.PackageNotFoundError:
                pass

        # Representative warm-up: rendered text so detection, routing,
        # recognition, layout and word boxes all run once.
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
            for _i, _page in self._conv.convert(warm_path):
                pass

        self._startup_gpu_seconds = time.perf_counter() - t0
        self._startup_cost_applied = False

    def _model_version(self) -> str:
        return (f"{MODEL_ID}@{MODEL_REVISION[:12]} indra-ocr=={INDRA_OCR_VERSION} "
                f"onnxruntime=={self._versions.get('onnxruntime')} CPU "
                f"threads={THREADS} math={'on' if MATH else 'off'} "
                f"furniture={'on' if FURNITURE else 'off'} words=on mode=auto")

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
                raise ValueError("Indra OCR is a fixed pipeline and takes no prompt; "
                                 "engines.py must declare accepts_task=False")
            return self._recognise(item["bytes"], item.get("mime_type", "image/png"))
        except Exception as exc:  # never raise out of a batch
            return self._error(exc)

    def _recognise(self, image_bytes: bytes, mime_type: str) -> dict:
        import tempfile
        from pathlib import Path

        import cv2

        suffix = ".jpg" if mime_type == "image/jpeg" else ".png"
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / f"page{suffix}"
            path.write_bytes(image_bytes)
            # The exact decode indra's read_images uses, for the box frame.
            gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise ValueError("cv2 could not decode the image")
            height, width = gray.shape[:2]
            pages = list(self._conv.convert(path))

        if not pages:
            raise ValueError("indra returned no pages for the image")
        _, page = pages[0]
        meta = {"pipeline_config": {"threads": THREADS, "mode": "auto",
                                    "furniture": FURNITURE, "math": MATH,
                                    "words": WORDS},
                "packages": self._versions}
        if len(pages) > 1:
            meta["extra_frames_ignored"] = len(pages) - 1
        return _page_to_item(page, width, height, self._model_version(), meta)
