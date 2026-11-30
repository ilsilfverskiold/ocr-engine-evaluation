"""Modal app: NuExtract3 (4B, Qwen3.5 architecture) — numind/NuExtract3
Vendor OpenAI-server recipe (the model's own Space runs vllm-openai v0.21.0).
No free-prompt channel: the chat template wraps user text inside
document_start/document_end markers, so an instruction would be TRANSCRIBED AS
PAGE CONTENT - the app refuses free text. Modes: markdown OCR (the default
pass) and template-based structured extraction (the schema leg). GPU: L40S."""

import modal

GPU_TYPE = "L40S"  # measured 2026-11-30 (4-item probe batch, 2 conversion + 2 schema): L40S 25.6s $0.0139 vs A10 40.3s $0.0123 and A100-80GB 21.6s $0.0150 - L40S takes most of the latency win at near-A10 cost
VLLM_VERSION = "0.21.0"       # the vendor Space's own pin (Dockerfile @e3bbe068)
TRANSFORMERS_VERSION = "5.5.3"  # vLLM 0.21.0 CI lock (requirements/test/cuda.txt)
PILLOW_VERSION = "10.4.0"
MISTRAL_COMMON_VERSION = "1.11.2"
NUMIND_VERSION = "0.4.5"      # vendor SDK: JSON Schema -> NuExtract template
MODEL_ID = "numind/NuExtract3"
# https://huggingface.co/api/models/numind/NuExtract3 -> main (2026-08-20);
# the weight LFS hashes are identical back to the first commit (2026-05-12).
MODEL_REVISION = "c99dc8f5641b866aa0192b6ea78f84bf9f3535f1"
SERVED_MODEL_NAME = "nuextract3"
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8003
SERVER_URL = f"http://{SERVER_HOST}:{SERVER_PORT}/v1"

# The harness's selector for the schema leg (engines.py leg_prompts): not a
# model prompt. The app converts the task's JSON Schema into the card's
# typed-leaf template and sends it as chat_template_kwargs.template.
SCHEMA_SENTINEL = "__nuextract_template__"

# --- Card settings ----------------------------------------------------------------
# Sampling: temperature 0 (vendor GitHub README uses 0 for markdown and
# extraction; the card's own examples disagree with each other - 0 is also the
# house rule). Thinking off (card: "we recommend starting with non-reasoning
# mode"). Output cap 16384 (between the card example's 4096 and the Space's
# 15000; bounded by the context arithmetic below).
TEMPERATURE = 0.0
MAX_TOKENS = 16384

# --- Context arithmetic -----------------------------------------------------------
# Vision: Qwen2VL processor, patch 16 / merge 2 -> one token per 32x32 px,
# pixel area capped at 16,777,216 -> at most 16,384 visual tokens (two corpus
# pages at 24.5 Mpx are downscaled by the processor itself).
# Budget: 16,384 visual + ~650 template/chat + 16,384 output = 33.4k
#         <= MAX_MODEL_LEN 36,864 <= 262,144 (max_position_embeddings).
MAX_MODEL_LEN = 36864
MAX_NUM_BATCHED_TOKENS = 16384   # >= the largest single image
GPU_MEMORY_UTILIZATION = 0.90

# --- Memory / concurrency ---------------------------------------------------------
# KV per token (bf16): 8 full-attention layers (hybrid; rest Gated DeltaNet)
# * 2 (K,V) * 4 KV heads * 256 head_dim * 2 B = 32 KiB/token. Worst-case
# sequence 36,864 tokens = 1.15 GiB; typical (3.6k visual + 1.8k output) is
# ~0.22 GiB. Weights 9.08 GB + 0.24 GB MTP draft. L40S 48*0.90 = 43.2 GB
# budget: 24 worst-case sequences (27.7 GiB) + weights + activations fit.
BATCH_CONCURRENCY = 64  # saturation rev 2026-11-30 (was 24): L40S 43GB: worst seq 1.15GiB -> ~26 worst-case; typical 0.22GiB -> 64 typical

# Card serve flags (README @ MODEL_REVISION): chat-template-content-format
# openai, generation-config vllm, MTP speculative decoding. Note: chandra's
# upstream calls MTP on Qwen3.5 "unstable with vLLM" - the probe compares
# MTP on/off before any scored run.
SPECULATIVE_CONFIG = '{"method": "qwen3_next_mtp", "num_speculative_tokens": 2}'

app = modal.App("ocr-bench-nuextract3")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        f"vllm=={VLLM_VERSION}",
        f"transformers=={TRANSFORMERS_VERSION}",
        f"Pillow=={PILLOW_VERSION}",
        f"mistral-common[image]=={MISTRAL_COMMON_VERSION}",
        f"numind=={NUMIND_VERSION}",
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
    f"thinking=off T={TEMPERATURE} max_tokens={MAX_TOKENS} "
    f"max_model_len={MAX_MODEL_LEN} mtp=2 numind=={NUMIND_VERSION}"
)


def _png_b64(image_bytes: bytes) -> tuple[str, list[int]]:
    """EXIF-transpose + RGB, re-encode as PNG. No app-side resize: the model
    processor applies its own 16.78M px cap."""
    import base64
    import io

    from PIL import Image, ImageOps

    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii"), list(img.size)


def _chat_template_kwargs(prompt: str | None, response_format: dict | None) -> dict:
    """The card's two modes, selected by what the harness sent.

    - No prompt -> markdown OCR mode (the default conversion pass).
    - SCHEMA_SENTINEL + a json_schema response_format -> structured mode with
      the converted template (filled in by the caller, which has the SDK).
    - Anything else is refused: the chat template would transcribe free text
      as document content, so a silently accepted prompt would be scored as
      if it had been obeyed.
    """
    if prompt is None:
        return {"mode": "markdown", "enable_thinking": False}
    if prompt == SCHEMA_SENTINEL:
        if not response_format or response_format.get("type") != "json_schema":
            raise ValueError(
                f"{SCHEMA_SENTINEL} needs the task's json_schema response_format")
        return {"template": None, "enable_thinking": False}  # caller fills template
    raise ValueError(
        "NuExtract3 has no free-prompt channel (user text is wrapped inside "
        "the document markers and read as page content); only the default "
        f"markdown pass and {SCHEMA_SENTINEL} are supported")


@app.cls(
    image=image,
    gpu=GPU_TYPE,
    timeout=3600,
    startup_timeout=1800,
    scaledown_window=30,
    secrets=[modal.Secret.from_name("huggingface-token")],
    max_containers=1,
)
class NuExtract3Inference:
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
                # --- card flags (README @ MODEL_REVISION; image count bounded
                # to this benchmark's one page per request) ---
                "--limit-mm-per-prompt", '{"image": 1, "video": 0}',
                "--chat-template-content-format", "openai",
                "--generation-config", "vllm",
                "--speculative-config", SPECULATIVE_CONFIG,
                # --- deployment bounds (see arithmetic above) ---
                "--max-model-len", str(MAX_MODEL_LEN),
                "--max-num-batched-tokens", str(MAX_NUM_BATCHED_TOKENS),
                "--no-enable-prefix-caching",
                "--mm-processor-cache-gb", "0",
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
        BATCH_CONCURRENCY in-flight requests."""
        import time
        from concurrent.futures import ThreadPoolExecutor

        started = time.perf_counter()
        try:
            with ThreadPoolExecutor(max_workers=in_flight or BATCH_CONCURRENCY) as pool:
                results = list(pool.map(
                    lambda item: self._run_item(item, prompt, response_format), files))
        except Exception as exc:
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
            kwargs = _chat_template_kwargs(item_prompt, item_format)
            template_meta = None
            if item_prompt == SCHEMA_SENTINEL:
                kwargs["template"], template_meta = self._schema_template(item_format)
            return self._convert(item["bytes"], doc, item_prompt, item_format,
                                 kwargs, template_meta)
        except Exception as exc:
            return self._error_item(doc, exc)

    @staticmethod
    def _schema_template(response_format: dict) -> tuple[str, dict]:
        """The card's extraction contract: convert the document's JSON Schema
        into the typed-leaf template with the pinned vendor SDK and send that
        (chat_template_kwargs.template, card: json.dumps(template, indent=4)).
        The known gap, measured in the probe and documented in the registry:
        the template format drops the schema's field descriptions."""
        import json

        from numind.nuextract_utils import convert_json_schema_to_nuextract_template

        schema = (response_format.get("json_schema") or {}).get("schema")
        if not isinstance(schema, dict):
            raise ValueError("response_format json_schema has no 'schema' object")
        # omit_unsupported_branches=True is the SDK's documented degradation:
        # 37/65 corpus schemas carry multi-type nullable unions (e.g.
        # ["string","boolean","null"]) that the template language cannot
        # express; strict mode raises on all of them. With the flag, those
        # branches are omitted (441 of 3,316 corpus fields, measured
        # 2026-11-30) and never asked - they score as missing, which is this
        # interface's honest capability. schema_status records it per call.
        conversion = convert_json_schema_to_nuextract_template(
            schema, omit_unsupported_branches=True)
        status = conversion.get("schema_status")
        template = conversion.get("template")
        if status == "not_convertible" or template is None:
            raise ValueError("vendor SDK reports the JSON Schema is not "
                             "convertible to a NuExtract template")
        return (json.dumps(template, indent=4, ensure_ascii=False),
                {"schema_status": status})

    def _convert(self, image_bytes: bytes, document_path, prompt: str | None,
                 response_format: dict | None, chat_template_kwargs: dict,
                 template_meta: dict | None, max_tokens: int = MAX_TOKENS) -> dict:
        import json
        import re
        import urllib.error
        import urllib.request

        encoded, size = _png_b64(image_bytes)
        payload = {
            "model": SERVED_MODEL_NAME,
            # Image-only message in both modes (card recipe); the task is
            # selected through chat_template_kwargs, never through user text.
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{encoded}"},
                }],
            }],
            "max_tokens": max_tokens,
            "temperature": TEMPERATURE,
            "chat_template_kwargs": chat_template_kwargs,
        }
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
            raise RuntimeError(f"NuExtract3 request failed: HTTP {exc.code}: {body}") from exc

        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
        usage = data.get("usage") or {}
        is_conversion = prompt is None
        structured: dict = {
            "generation": {
                "finish_reason": choice.get("finish_reason"),
                "stop_reason": choice.get("stop_reason"),
                "prompt_tokens": usage.get("prompt_tokens"),  # includes visual tokens
                "completion_tokens": usage.get("completion_tokens"),
                "max_tokens": max_tokens,
                "max_model_len": MAX_MODEL_LEN,
                "temperature": TEMPERATURE,
                "served_model": data.get("model"),
            },
            "preprocessing": {
                "exif_transpose": True, "color": "RGB",
                "input_size": size,
                "note": "no app-side resize; the processor's 16.78M px cap "
                        "applies",
            },
            "chat_template_mode": ("markdown" if is_conversion else "structured"),
        }
        if template_meta:
            structured["template_conversion"] = template_meta
            structured["template_sent"] = chat_template_kwargs.get("template")
        if response_format is not None:
            structured["response_format"] = response_format
            # The documented recipe does not constrain decoding: adherence to
            # the template is prompted, and the typed leaves (date
            # normalisation, "string" paraphrase) are the model's contract,
            # not the JSON Schema's grammar. Recorded, never silently implied.
            structured["response_format_applied"] = False
            structured["response_format_note"] = (
                "vendor recipe sends the template only; no constrained decoding")
        if is_conversion:
            tables = [{"html": m.group(0)}
                      for m in re.finditer(r"<table\b.*?</table>", text, flags=re.I | re.S)]
            if tables:
                structured["tables"] = tables

        return {
            "raw_text": text,
            "structured_output": structured,
            "model_version": _MODEL_VERSION,
            "prompt_used": None if is_conversion else prompt,
            "prompt_label": ("card markdown mode (image-only)" if is_conversion
                            else "card structured mode (template via chat_template_kwargs)"),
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
                raise RuntimeError(f"NuExtract3 vLLM server exited early with code {status}")
            try:
                with urllib.request.urlopen(f"{SERVER_URL}/models", timeout=5) as response:
                    if response.status < 500:
                        return
            except (OSError, urllib.error.URLError) as exc:
                last_error = exc
            time.sleep(5)
        raise TimeoutError(f"NuExtract3 vLLM server did not become ready: {last_error}")

    def _warmup_server(self) -> None:
        """One real markdown-mode request on a full-size page."""
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (2480, 3508), (255, 255, 255)).save(buf, "PNG")
        result = self._run_item({"bytes": buf.getvalue(), "mime_type": "image/png",
                                 "document_path": None}, None, None)
        if result.get("error"):
            raise RuntimeError(f"NuExtract3 warm-up failed: {result['error']}")
