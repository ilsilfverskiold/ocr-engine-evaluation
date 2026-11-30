"""Modal app: LightOnOCR-3-0.8B — lightonai/LightOnOCR-3-0.8B
vLLM OpenAI-server recipe. Unlike generations 1-2 (image-only), LightOnOCR-3
has a prompt route: plain transcription (image only), `grounding` (layout
blocks), and free-text asks. GPU: A10 (initial)."""

import modal

GPU_TYPE = "A10"  # 0.8B Qwen3.5 base; house probes found A10 cheapest for this class (ovisocr2, lighton_ocr_2). Unmeasured for this checkpoint.
# Vendor-tested vLLM: the GitHub README pins 0.30.0 and warns "vLLM 0.27.1
# makes every model loop". 0.30.0 registers Qwen3_5ForConditionalGeneration.
VLLM_VERSION = "0.30.0"
# vLLM v0.30.0 CI lock (requirements/test/cuda.txt): transformers==5.16.1
# (5.17 renames PixtralRotaryEmbedding, breaking the 1B sibling), pillow==10.4.0,
# mistral-common==1.11.6.
TRANSFORMERS_VERSION = "5.16.1"
PILLOW_VERSION = "10.4.0"
MISTRAL_COMMON_VERSION = "1.11.6"
MODEL_ID = "lightonai/LightOnOCR-3-0.8B"
# https://huggingface.co/api/models/lightonai/LightOnOCR-3-0.8B -> main
# (lastModified 2026-10-09), pinned for reproducible inference.
MODEL_REVISION = "36d8636925327c671bd8e479c517a004f7566bd9"
SERVED_MODEL_NAME = "lighton-ocr-3-0-8b"
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8003
SERVER_URL = f"http://{SERVER_HOST}:{SERVER_PORT}/v1"

# --- Prompt modes (card "Prompt Modes" + lightonocr/grounding.py @36755d46) ------
# Transcription: image only, no text part ("Switching from LightOnOCR-2
# requires no change"). Grounding: image + the literal text "grounding" ->
# one `![label](x1,y1,x2,y2) text` block per marker, coordinates 0-1000.
# "Other instructions are out of distribution: use the empty prompt or
# `grounding`" - the generic key_value/schema asks still run and score what
# they score (that is the measurement).
GROUNDING_PROMPT = "grounding"
# xgrammar whitespace guard for response_format requests (see server flags).
STRUCTURED_OUTPUTS_CONFIG = '{"backend": "xgrammar", "disable_any_whitespace": true}'

# --- Sampling (vendor client models.py @36755d46, version-aware) -----------------
# Profile for LightOnOCR-3 non-Pixtral checkpoints: temperature 0.2, top_p 1.0
# ("the model card's sampling, with temperature 0.2"). The card README's vLLM
# snippet shows 0.2/0.9/4096 (the v2 values) and the GitHub README suggests
# T 0.1; the client profile is the only version-aware source, so it wins.
# Decided before any run. Output cap = the vendor benchmark harness value.
TEMPERATURE = 0.2
TOP_P = 1.0
MAX_TOKENS = 12288

# --- Resize policy (vendor render.py + models.py @36755d46) ----------------------
# "The Qwen3.5-based models take the image as sent": the model processor does
# NOT apply the 2048 cap itself (its own bound is 16.78M px), so the client
# must downscale. The vendor client resizes to a 2048 longest edge with
# LANCZOS (render.py DEFAULT_LONGEST_EDGE). Aspect kept, never upscaled.
LONGEST_EDGE = 2048

# --- Context arithmetic ----------------------------------------------------------
# Vision: Qwen3.5 family, one visual token per 32x32 px after smart_resize.
#   Max at 2048x2048: 64*64 = 4,096 visual tokens.
#   Corpus page 2480x3508 -> resized 1448x2048 -> ~2,880 tokens.
# Text: chat template ~20 tokens; the largest schema prompt ~3.3k tokens.
# Budget: 4,096 + 3,300 + 12,288 = 19,684 <= MAX_MODEL_LEN 24,576 (the vendor
# benchmark harness value) <= 262,144 (max_position_embeddings).
MAX_MODEL_LEN = 24576
GPU_MEMORY_UTILIZATION = 0.90
# Prefill of a full-size page must not block decode of the queue
# (saturation recipe, probe 2026-11-30): at least one max-size image.
MAX_NUM_BATCHED_TOKENS = 16384

# --- Memory / concurrency --------------------------------------------------------
# KV per token (bf16): 6 full-attention layers (of 24; rest Gated DeltaNet)
# * 2 (K,V) * 2 KV heads * 256 head_dim * 2 B = 12 KiB/token.
# Worst-case sequence 24,576 tokens = 288 MiB; 24 active = 6.9 GiB. GDN state
# ~19 MB/sequence -> 0.5 GiB. Weights 1.7 GB. A10 21.6 GB budget: fits with
# headroom, so 24 active requests.
BATCH_CONCURRENCY = 24

app = modal.App("ocr-bench-lighton-ocr-3-0-8b")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        f"vllm=={VLLM_VERSION}",
        f"transformers=={TRANSFORMERS_VERSION}",
        f"Pillow=={PILLOW_VERSION}",
        f"mistral-common[image]=={MISTRAL_COMMON_VERSION}",
    )
    .run_commands(
        "python -c \"from huggingface_hub import snapshot_download; "
        f"snapshot_download('{MODEL_ID}', revision='{MODEL_REVISION}')\""
    )
    .env({
        "HF_HUB_OFFLINE": "1",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
    })
)

_MODEL_VERSION = (
    f"{MODEL_ID}@{MODEL_REVISION[:12]} vllm=={VLLM_VERSION} openai-server bf16 "
    f"thinking=off T={TEMPERATURE} top_p={TOP_P} max_tokens={MAX_TOKENS} "
    f"max_model_len={MAX_MODEL_LEN} mnbt={MAX_NUM_BATCHED_TOKENS} "
    f"longest_edge={LONGEST_EDGE}(app LANCZOS) json_ws=off"
)

# Verbatim port of the vendor marker regex (lightonocr/grounding.py @36755d46).
_MARKER_RE = (r"!\[([A-Za-z_][\w-]*?)(\+?)\]\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)"
              r"\s*,\s*(\d+)\s*\)[ \t]*")
# Labels whose block text is a model-written description of a visual region,
# not page text (chandra_ocr_2 precedent: kept apart from text geometry).
_VISUAL_LABELS = {"image", "chart", "header_image", "footer_image"}


def _png_b64_and_size(image_bytes: bytes) -> tuple[str, list[int], list[int]]:
    """EXIF-transpose + RGB, LANCZOS-downscale to a 2048 longest edge (the
    vendor client's policy; the model processor does not apply this cap),
    re-encode as PNG. Returns (b64, original_size, sent_size)."""
    import base64
    import io

    from PIL import Image, ImageOps

    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    original = list(img.size)
    w, h = img.size
    scale = LONGEST_EDGE / max(w, h)
    if scale < 1:
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))),
                         Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii"), original, list(img.size)


def _grounding_structured(raw: str) -> dict:
    """Grounding output -> block regions. Marker coordinates are 0-1000 on both
    axes regardless of image size, so they normalise directly; visual-region
    descriptions (image/chart blocks) are kept apart from text regions."""
    import re

    text_regions, visual_regions = [], []
    marks = list(re.finditer(_MARKER_RE, raw))
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(raw)
        label = m.group(1)
        block = {
            "label": label + ("+" if m.group(2) else ""),
            "bbox": [int(m.group(3)) / 1000.0, int(m.group(4)) / 1000.0,
                     int(m.group(5)) / 1000.0, int(m.group(6)) / 1000.0],
            "text": raw[m.end():end].strip(),
        }
        (visual_regions if label in _VISUAL_LABELS else text_regions).append(block)
    structured: dict = {"marker_count": len(marks)}
    if text_regions:
        structured["text_regions"] = text_regions
        structured["geometry_granularity"] = "block"
        structured["geometry_coordinates"] = "normalized_xyxy"
    if visual_regions:
        structured["visual_regions"] = visual_regions
    return structured


@app.cls(
    image=image,
    gpu=GPU_TYPE,
    timeout=3600,
    startup_timeout=1800,
    scaledown_window=30,
    secrets=[modal.Secret.from_name("huggingface-token")],
    max_containers=1,
)
class LightOnOCR3_0_8BInference:
    @modal.enter()
    def load_model(self) -> None:
        import os
        import subprocess
        import threading
        import time

        t0 = time.perf_counter()
        self._server_process = subprocess.Popen(
            [
                "vllm", "serve", MODEL_ID,
                "--revision", MODEL_REVISION,
                "--tokenizer-revision", MODEL_REVISION,
                "--served-model-name", SERVED_MODEL_NAME,
                "--host", SERVER_HOST,
                "--port", str(SERVER_PORT),
                "--dtype", "bfloat16",
                # --- vendor flags (GitHub README / benchmark harness) ---
                "--limit-mm-per-prompt", '{"image": 1}',
                "--mm-processor-cache-gb", "0",
                "--no-enable-prefix-caching",
                "--default-chat-template-kwargs", '{"enable_thinking": false}',
                # JSON legs burned the whole 12,288-token budget on literal
                # whitespace inside legal JSON on first probe (finish=length,
                # '{"TO: "' then thousands of newlines). The ovis apps guard
                # this at engine level; same guard here, server-side.
                "--structured-outputs-config", STRUCTURED_OUTPUTS_CONFIG,
                # --- deployment bounds (see arithmetic above) ---
                "--max-model-len", str(MAX_MODEL_LEN),
                "--max-num-batched-tokens", str(MAX_NUM_BATCHED_TOKENS),
                "--gpu-memory-utilization", f"{GPU_MEMORY_UTILIZATION:.2f}",
            ],
            env={**os.environ, "VLLM_USE_FLASHINFER_SAMPLER": "0"},
        )
        self._wait_for_server()
        self._warmup_server()
        self._startup_gpu_seconds = time.perf_counter() - t0
        self._startup_cost_applied = False
        self._startup_cost_lock = threading.Lock()

    @modal.exit()
    def shutdown(self) -> None:
        proc = getattr(self, "_server_process", None)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except Exception:
                proc.kill()

    # --- public methods -----------------------------------------------------------
    @modal.method()
    def run_ocr(self, image_bytes: bytes, mime_type: str = "image/png",
                prompt: str | None = None, response_format: dict | None = None) -> dict:
        import time

        t0 = time.perf_counter()
        response = self._run_item(
            {"bytes": image_bytes, "mime_type": mime_type, "document_path": None},
            prompt, response_format,
        )
        response["gpu_seconds"] = time.perf_counter() - t0
        response["gpu_type"] = GPU_TYPE
        startup_seconds, is_cold_start = self._take_startup_metadata()
        response["startup_gpu_seconds"] = startup_seconds
        response["is_cold_start"] = is_cold_start
        return response

    @modal.method()
    def run_ocr_batch(self, files: list[dict], prompt: str | None = None,
                      response_format: dict | None = None,
                      in_flight: int | None = None) -> dict:
        """One measured batch on one GPU; vLLM continuous batching over
        BATCH_CONCURRENCY in-flight requests. `in_flight` overrides the
        client-side depth for saturation sweeps (the knee probe)."""
        import time
        from concurrent.futures import ThreadPoolExecutor

        started = time.perf_counter()
        try:
            with ThreadPoolExecutor(max_workers=in_flight or BATCH_CONCURRENCY) as pool:
                results = list(pool.map(
                    lambda item: self._run_item(item, prompt, response_format), files))
        except Exception as exc:  # whole-batch failure: one error item per input
            results = [self._error_item(f.get("document_path"), exc) for f in files]
        batch_gpu_seconds = time.perf_counter() - started
        startup_seconds, is_cold_start = self._take_startup_metadata()
        return {
            "results": results,
            "batch_gpu_seconds": batch_gpu_seconds,
            "gpu_type": GPU_TYPE,
            "startup_gpu_seconds": startup_seconds,
            "is_cold_start": is_cold_start,
        }

    # --- internals ----------------------------------------------------------------
    def _run_item(self, item: dict, prompt: str | None,
                  response_format: dict | None) -> dict:
        doc = item.get("document_path")
        try:
            item_prompt = item.get("prompt", prompt)
            item_format = item.get("response_format", response_format)
            return self._convert(item["bytes"], doc, item_prompt, item_format)
        except Exception as exc:
            return self._error_item(doc, exc)

    def _convert(self, image_bytes: bytes, document_path, prompt: str | None,
                 response_format: dict | None, max_tokens: int = MAX_TOKENS) -> dict:
        import json
        import re
        import urllib.error
        import urllib.request

        encoded, original_size, sent_size = _png_b64_and_size(image_bytes)
        content: list[dict] = [{
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{encoded}"},
        }]
        if prompt is not None:
            # The card's prompt route: "grounding" or a free-text ask. The
            # transcription mode stays image-only (prompt None).
            content.append({"type": "text", "text": prompt})
        payload: dict = {
            "model": SERVED_MODEL_NAME,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        request = urllib.request.Request(
            f"{SERVER_URL}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=900) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"{SERVED_MODEL_NAME} request failed: HTTP {exc.code}: {body}") from exc

        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
        usage = data.get("usage") or {}
        structured: dict = {
            "generation": {
                "finish_reason": choice.get("finish_reason"),
                "stop_reason": choice.get("stop_reason"),
                "prompt_tokens": usage.get("prompt_tokens"),  # includes visual tokens
                "completion_tokens": usage.get("completion_tokens"),
                "max_tokens": max_tokens,
                "max_model_len": MAX_MODEL_LEN,
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "served_model": data.get("model"),
            },
            "preprocessing": {
                "exif_transpose": True, "color": "RGB",
                "input_size": original_size,
                "sent_size": sent_size,
                "resize": f"app-side LANCZOS to {LONGEST_EDGE} longest edge "
                          "(vendor client policy; the processor does not apply it)",
            },
        }
        if response_format is not None:
            structured["response_format"] = response_format
            structured["response_format_applied"] = True

        if prompt == GROUNDING_PROMPT:
            structured.update(_grounding_structured(text))
        elif prompt is None:
            # Native HTML tables (card: tables as HTML in both v2 and v3).
            tables = [{"html": m.group(0)}
                      for m in re.finditer(r"<table\b.*?</table>", text, flags=re.I | re.S)]
            if tables:
                structured["tables"] = tables
            placeholders = re.findall(r"!\[image\]\(image_\d+\.png\)", text)
            if placeholders:
                structured["image_placeholders"] = placeholders

        return {
            # The model's own output, unmodified.
            "raw_text": text,
            "structured_output": structured,
            "model_version": _MODEL_VERSION,
            "prompt_used": prompt,
            "document_path": document_path,
            "gpu_type": GPU_TYPE,
            "error": None,
        }

    def _error_item(self, document_path, exc: Exception) -> dict:
        return {
            "raw_text": "",
            "structured_output": {},
            "model_version": _MODEL_VERSION,
            "prompt_used": None,
            "document_path": document_path,
            "gpu_type": GPU_TYPE,
            "error": f"{type(exc).__name__}: {str(exc) or repr(exc)}",
        }

    def _take_startup_metadata(self) -> tuple[float, bool]:
        """Report startup separately once; never add it to inference GPU-seconds."""
        with self._startup_cost_lock:
            if not getattr(self, "_startup_cost_applied", True):
                self._startup_cost_applied = True
                return getattr(self, "_startup_gpu_seconds", 0.0), True
        return 0.0, False

    def _wait_for_server(self) -> None:
        import time
        import urllib.error
        import urllib.request

        deadline = time.time() + 1500
        last_error = None
        while time.time() < deadline:
            status = self._server_process.poll()
            if status is not None:
                raise RuntimeError(f"{SERVED_MODEL_NAME} vLLM server exited early with code {status}")
            try:
                with urllib.request.urlopen(f"{SERVER_URL}/models", timeout=5) as response:
                    if response.status < 500:
                        return
            except (OSError, urllib.error.URLError) as exc:
                last_error = exc
            time.sleep(5)
        raise TimeoutError(f"{SERVED_MODEL_NAME} vLLM server did not become ready: {last_error}")

    def _warmup_server(self) -> None:
        """One real request on a full-size page (exercises the 2048 resize and
        the largest visual path). Failure here fails startup, not the batch."""
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (2480, 3508), (255, 255, 255)).save(buf, "PNG")
        result = self._convert(buf.getvalue(), None, None, None, max_tokens=8)
        if result.get("error"):
            raise RuntimeError(f"{SERVED_MODEL_NAME} warm-up failed: {result['error']}")
