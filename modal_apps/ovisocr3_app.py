"""Modal app: OvisOCR3 (0.8B, Qwen3.5 architecture) — ATH-MaaS/OvisOCR3
Author's offline vLLM recipe, cloned from the deployed ovisocr2 app (same base
family, same card settings); adds the card's KIE prompt route. GPU: A10."""

import modal

GPU_TYPE = "A10"  # ovisocr2 (same 0.8B Qwen3.5 base) probed A10 cheapest 2026-10-20; carried over, unmeasured for this checkpoint
VLLM_VERSION = "0.22.1"  # pinned by the model card: pip install "vllm==0.22.1" pillow
TRANSFORMERS_VERSION = "5.5.3"   # vLLM 0.22.1 CI lock (requirements/test/cuda.txt)
PILLOW_VERSION = "10.4.0"        # same CI lock
MISTRAL_COMMON_VERSION = "1.11.2"
MODEL_ID = "ATH-MaaS/OvisOCR3"
# https://huggingface.co/api/models/ATH-MaaS/OvisOCR3 -> main (2026-11-10; the
# generation config landed 2026-10-21, later commits are README/eval only).
MODEL_REVISION = "5b252386ba615bd464a5a26597560eaba87dae5c"

# --- Exact card prompts (prompts/*.txt @ MODEL_REVISION) -------------------------
# The model repo ships its task prompts as files; these constants are byte
# copies (fetched 2026-11-29) and load_model() verifies them against the files
# in the baked snapshot, so a silent prompt change fails loudly.
OCR_PROMPT = (
    'Extract all readable content from the image in natural human reading order '
    'and output the result as a single Markdown document. For charts or images, '
    'represent them using an HTML image tag: <img src="images/bbox_{left}_{top}_'
    '{right}_{bottom}.jpg" />, where left, top, right, bottom are bounding box '
    'coordinates scaled to [0, 1000). Format formulas as LaTeX. Format tables as '
    'HTML: <table>...</table>. Transcribe all other text as standard Markdown. '
    'Preserve the original text without translation or paraphrasing.'
)
KIE_OPEN_PROMPT = (
    'Extract all key-value pairs from the image and return them as a JSON '
    'object. Keep the values exactly as shown, use empty strings for empty '
    'values, and use arrays for repeated values. Output JSON only.'
)
KIE_SCHEMA_PROMPT = (
    'Extract the information from the image using exactly this JSON schema:\n'
    '{schema_json}\n'
    'Keep the values exactly as shown and use empty strings for missing '
    'values. Output JSON only.'
)
_PROMPT_FILES = {"document_markdown": OCR_PROMPT, "kie_open": KIE_OPEN_PROMPT,
                 "kie_schema": KIE_SCHEMA_PROMPT}

# --- Card sampling / processor settings (identical to the ovisocr2 card) ---------
TEMPERATURE = 0.0          # card: SamplingParams(temperature=0.0)
MAX_TOKENS = 16384         # card: SamplingParams(max_tokens=16384)
MIN_PIXELS = 448 * 448     # card: images_kwargs.min_pixels
MAX_PIXELS = 2880 * 2880   # card: images_kwargs.max_pixels
GPU_MEMORY_UTILIZATION = 0.8   # card: LLM(gpu_memory_utilization=0.8)
GDN_PREFILL_BACKEND = "triton"  # card: LLM(gdn_prefill_backend="triton")
JSON_DECODING_CONFIG = {"backend": "xgrammar", "disable_any_whitespace": True}

# Context arithmetic carried over from the ovisocr2 app (same Qwen3.5-0.8B
# family, same pixel caps -> same visual-token bound 8,100 and KV/GDN shape);
# prompt_tokens is recorded per item so the bound stays checkable.
MAX_VISUAL_TOKENS = MAX_PIXELS // (32 * 32)   # 8,100
MAX_MODEL_LEN = 26624

app = modal.App("ocr-bench-ovisocr3")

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

_IMG_TAG_RE = r'<img src="images/bbox_(\d+)_(\d+)_(\d+)_(\d+)\.jpg" />'
_MODEL_VERSION = (
    f"{MODEL_ID}@{MODEL_REVISION[:12]} vllm=={VLLM_VERSION} offline LLM.generate "
    f"bf16 gdn_prefill={GDN_PREFILL_BACKEND} thinking=off T={TEMPERATURE} "
    f"max_tokens={MAX_TOKENS} pixels={MIN_PIXELS}-{MAX_PIXELS} max_model_len={MAX_MODEL_LEN}"
)


def _load_image(image_bytes: bytes):
    import io

    from PIL import Image, ImageOps

    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.load()
    return img


def _clean_truncated_repeats(
    text: str,
    min_text_len: int = 8000,
    max_period: int = 200,
    min_period: int = 1,
    min_repeat_chars: int = 100,
    min_repeat_times: int = 5,
) -> str:
    """Verbatim port of the card's _clean_truncated_repeats (README @ MODEL_REVISION)."""
    n = len(text)
    if n < min_text_len:
        return text

    max_period = min(max_period, n - 1)
    for unit_len in range(min_period, max_period + 1):
        if text[n - 1] != text[n - 1 - unit_len]:
            continue

        match_len = 1
        idx = n - 2
        while idx >= unit_len and text[idx] == text[idx - unit_len]:
            match_len += 1
            idx -= 1

        total_len = match_len + unit_len
        repeat_times = total_len // unit_len
        tail_len = total_len % unit_len

        if repeat_times >= min_repeat_times and total_len >= min_repeat_chars:
            return text[: n - total_len + unit_len] + text[n - tail_len:]

    return text


def _card_postprocess(text: str) -> str:
    """The card's Markdown postprocessing: strip, filter img-tag blocks
    (filter_imgtags=True default), repeated-tail cleanup on every response."""
    text = text.strip()
    text = "\n\n".join(
        block for block in text.split("\n\n")
        if not block.strip().startswith('<img src="images/bbox_')
    )
    return _clean_truncated_repeats(text)


def _image_regions(raw: str) -> list[dict]:
    """<img> tags -> 0-1 boxes. VISUAL regions only; never text geometry."""
    import re

    regions = []
    for m in re.finditer(_IMG_TAG_RE, raw):
        l, t, r, b = (int(v) / 1000.0 for v in m.groups())
        regions.append({"label": "image", "bbox": [l, t, r, b], "tag": m.group(0)})
    return regions


def _structured_outputs(response_format: dict | None):
    """Map the harness's OpenAI-style response_format onto vLLM offline params."""
    if not response_format:
        return None
    from vllm.sampling_params import StructuredOutputsParams

    kind = response_format.get("type")
    if kind == "json_object":
        return StructuredOutputsParams(json_object=True)
    if kind == "json_schema":
        schema = (response_format.get("json_schema") or {}).get("schema")
        if not isinstance(schema, dict):
            raise ValueError("response_format json_schema has no 'schema' object")
        return StructuredOutputsParams(json=schema)
    raise ValueError(f"unsupported response_format type: {kind!r}")


@app.cls(
    image=image,
    gpu=GPU_TYPE,
    timeout=3600,
    startup_timeout=1800,
    scaledown_window=30,
    secrets=[modal.Secret.from_name("huggingface-token")],
    max_containers=1,
)
class OvisOCR3Inference:
    @modal.enter()
    def load_model(self) -> None:
        import threading
        import time
        from pathlib import Path

        from huggingface_hub import snapshot_download
        from vllm import LLM

        t0 = time.perf_counter()
        # The repo ships its prompts as files; verify the embedded byte copies
        # against the baked snapshot so prompt drift cannot pass silently.
        snapshot = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION,
                                          local_files_only=True))
        for name, expected in _PROMPT_FILES.items():
            actual = (snapshot / "prompts" / f"{name}.txt").read_text(encoding="utf-8")
            if actual != expected:
                raise RuntimeError(
                    f"prompts/{name}.txt at {MODEL_REVISION[:12]} does not match "
                    f"the embedded constant; refusing to run with drifted prompts")

        self._llm = LLM(
            model=MODEL_ID,
            revision=MODEL_REVISION,
            tokenizer_revision=MODEL_REVISION,
            tensor_parallel_size=1,                         # card
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,  # card
            gdn_prefill_backend=GDN_PREFILL_BACKEND,        # card
            dtype="bfloat16",
            max_model_len=MAX_MODEL_LEN,
            # Serving-only settings, output-equivalent (ovisocr2 precedent):
            # single page per request (the card's image:2 is for cross-page
            # reconstruction, unused here); caches off so each pass pays its
            # own cost in a tagged batch.
            limit_mm_per_prompt={"image": 1, "video": 0},
            enable_prefix_caching=False,
            mm_processor_cache_gb=0,
            structured_outputs_config=JSON_DECODING_CONFIG,
        )
        self._tokenizer = self._llm.get_tokenizer()
        self._default_prompt_text = self._chat_prompt(OCR_PROMPT)
        self._warmup()
        self._startup_gpu_seconds = time.perf_counter() - t0
        self._startup_cost_applied = False
        self._startup_cost_lock = threading.Lock()

    @modal.exit()
    def shutdown(self) -> None:
        self._llm = None

    # --- prompt construction (card: apply_chat_template, thinking off) -----------
    def _chat_prompt(self, text: str) -> str:
        return self._tokenizer.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def _vllm_input(self, prompt_text: str, img) -> dict:
        return {
            "prompt": prompt_text,
            "multi_modal_data": {"image": img},
            "mm_processor_kwargs": {
                "images_kwargs": {"min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS}
            },
        }

    def _warmup(self) -> None:
        from PIL import Image
        from vllm import SamplingParams

        page = Image.new("RGB", (2480, 3508), (255, 255, 255))
        self._llm.generate(
            [self._vllm_input(self._default_prompt_text, page)],
            SamplingParams(max_tokens=8, temperature=TEMPERATURE),
            use_tqdm=False,
        )

    # --- public methods -----------------------------------------------------------
    @modal.method()
    def run_ocr(self, image_bytes: bytes, mime_type: str = "image/png",
                prompt: str | None = None, response_format: dict | None = None) -> dict:
        batch = self._run_batch_impl(
            [{"bytes": image_bytes, "mime_type": mime_type, "document_path": None}],
            prompt, response_format,
        )
        response = batch["results"][0]
        response["gpu_seconds"] = batch["batch_gpu_seconds"]
        response["gpu_type"] = GPU_TYPE
        response["startup_gpu_seconds"] = batch["startup_gpu_seconds"]
        response["is_cold_start"] = batch["is_cold_start"]
        return response

    @modal.method()
    def run_ocr_batch(self, files: list[dict], prompt: str | None = None,
                      response_format: dict | None = None) -> dict:
        """One measured LLM.generate batch on one GPU; per-file prompt/response_format
        override the call arguments, a missing prompt means the card's conversion."""
        return self._run_batch_impl(files, prompt, response_format)

    # --- internals ----------------------------------------------------------------
    def _run_batch_impl(self, files: list[dict], prompt: str | None,
                        response_format: dict | None) -> dict:
        import time

        started = time.perf_counter()
        try:
            results = self._generate_all(files, prompt, response_format)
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

    def _generate_all(self, files: list[dict], prompt: str | None,
                      response_format: dict | None) -> list[dict]:
        from vllm import SamplingParams

        results: list[dict | None] = [None] * len(files)
        pending: list[tuple[int, dict, SamplingParams, dict]] = []

        for i, item in enumerate(files):
            doc = item.get("document_path")
            try:
                item_prompt = item.get("prompt", prompt)
                item_format = item.get("response_format", response_format)
                is_conversion = item_prompt is None or item_prompt == OCR_PROMPT
                text = OCR_PROMPT if is_conversion else item_prompt
                prompt_text = (self._default_prompt_text if is_conversion
                               else self._chat_prompt(text))
                text_tokens = len(self._tokenizer.encode(prompt_text))
                if text_tokens + MAX_VISUAL_TOKENS >= MAX_MODEL_LEN:
                    raise ValueError(
                        f"prompt text ({text_tokens} tokens) + max visual tokens "
                        f"({MAX_VISUAL_TOKENS}) does not fit max_model_len {MAX_MODEL_LEN}")
                img = _load_image(item["bytes"])
                params = SamplingParams(
                    max_tokens=MAX_TOKENS,
                    temperature=TEMPERATURE,
                    structured_outputs=_structured_outputs(item_format),
                )
                meta = {
                    "document_path": doc,
                    "prompt_used": text,
                    "is_conversion": is_conversion,
                    "response_format": item_format,
                    "image_size": list(img.size),
                }
                pending.append((i, self._vllm_input(prompt_text, img), params, meta))
            except Exception as exc:
                results[i] = self._error_item(doc, exc)

        if pending:
            fallback_error = None
            try:
                outputs = self._llm.generate(
                    [p[1] for p in pending], [p[2] for p in pending], use_tqdm=False)
            except Exception as exc:
                # Isolate a bad item (e.g. a rejected schema) by re-running singly;
                # the extra time stays inside batch_gpu_seconds, flagged per item.
                fallback_error = f"{type(exc).__name__}: {exc}"
                outputs = []
                for _, vin, params, _meta in pending:
                    try:
                        outputs.append(self._llm.generate([vin], params, use_tqdm=False)[0])
                    except Exception as item_exc:
                        outputs.append(item_exc)
            for (i, _vin, params, meta), out in zip(pending, outputs):
                if isinstance(out, Exception):
                    results[i] = self._error_item(meta["document_path"], out)
                else:
                    results[i] = self._to_item(out, meta)
                if fallback_error:
                    results[i]["structured_output"]["batch_fallback"] = fallback_error
        return results  # type: ignore[return-value]

    def _to_item(self, out, meta: dict) -> dict:
        import re

        completion = out.outputs[0]
        raw = completion.text or ""
        generation = {
            "finish_reason": completion.finish_reason,
            "stop_reason": completion.stop_reason,
            "prompt_tokens": len(out.prompt_token_ids or []),  # includes visual tokens
            "completion_tokens": len(completion.token_ids),
            "max_tokens": MAX_TOKENS,
            "max_model_len": MAX_MODEL_LEN,
            "temperature": TEMPERATURE,
        }
        structured: dict = {
            "generation": generation,
            "preprocessing": {
                "exif_transpose": True, "color": "RGB",
                "input_size": meta["image_size"],
                "processor_min_pixels": MIN_PIXELS,
                "processor_max_pixels": MAX_PIXELS,
                "note": "no app-side resize; the model processor's smart_resize "
                        "applies the card's pixel bounds",
            },
        }
        if meta["response_format"]:
            structured["response_format"] = meta["response_format"]
            structured["response_format_applied"] = True
            structured["json_disable_any_whitespace"] = True

        if meta["is_conversion"]:
            # raw_text = the card's postprocessing (img-tag blocks removed,
            # repeated-tail cleanup); the untouched generation is kept.
            text = _card_postprocess(raw)
            structured["raw_model_output"] = raw
            structured["postprocess"] = ("card order: strip + filter_imgtags=True "
                                         "+ _clean_truncated_repeats")
            regions = _image_regions(raw)
            if regions:
                structured["image_regions"] = regions
            tables = [{"html": m.group(0)}
                      for m in re.finditer(r"<table\b.*?</table>", raw, flags=re.I | re.S)]
            if tables:
                structured["tables"] = tables
        else:
            # Prompted KIE legs: the card leaves these unchanged; the scorer
            # parses the model's own answer.
            text = raw.strip()
            if text != raw:
                structured["raw_model_output"] = raw

        return {
            "raw_text": text,
            "structured_output": structured,
            "model_version": _MODEL_VERSION,
            "prompt_used": meta["prompt_used"],
            "document_path": meta["document_path"],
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
