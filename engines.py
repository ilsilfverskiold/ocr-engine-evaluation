"""Single engine registry — the ONE place an engine is declared."""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field


@dataclass(frozen=True)
class EngineSpec:
    name: str
    # "local"  — runs on this machine (CPU); executed sequentially.
    # "cloud"  — an HTTP API; needs the env vars in required_env.
    # "modal"  — self-hosted model deployed via scripts/deploy_modal.py.
    kind: str
    # Import path of the runner class, "module:ClassName". Modal engines all use
    # the generic ModalRunner, constructed with the engine name.
    runner: str
    # What reads the page, for grouping results (the viewer's engine-type filter):
    # "general_vlm"  — a general-purpose vision-language model.
    # "ocr_model"    — a model trained for document OCR (some run a layout model first).
    # "pipeline"     — separate text detection and recognition models, plus layout/table
    #                  models where the pipeline has them; no language model reads the page.
    # "document_api" — a hosted document service that does not publish what it runs.
    engine_type: str = ""
    # Env vars that must be set for this engine to run (checked by --check and
    # validate_keys). Empty for local and Modal engines.
    required_env: tuple[str, ...] = ()
    # Static $/page used by --estimate. For Modal engines this is a measured
    # batch estimate; real runs compute the exact figure from GPU-seconds.
    cost_per_page: float = 0.0
    cost_notes: str = ""
    # Whether the engine is in the default --engines list.
    default: bool = True
    # --- Modal-only fields -------------------------------------------------
    modal_app: str | None = None        # deployed Modal app name
    modal_class: str | None = None      # modal.Cls name inside the app
    modal_app_file: str | None = None   # app file path relative to project root
    # GPU_TYPE in the app/response is authoritative; this registry value is a cost fallback.
    gpu_type: str | None = None
    # Declared model size (params / weight bytes), with its source beside each
    # value. Display only — never used in scoring or cost math.
    model_size: str | None = None
    # Public release "YYYY-MM" of the exact model/version/service this spec
    # pins, with its source beside each value (HF first commit, PyPI upload,
    # vendor announcement). Display only - the viewer's release-year filter
    # reads it; never used in scoring or cost math.
    released: str | None = None
    # Documents per run_ocr_batch call. Every Modal engine is measured through
    # one explicit batch on one container; see runners/modal_runner.py for why.
    batch_size: int = 0
    supports_pdf: bool = False
    # --- Leg eligibility ---------------------------------------------------
    # Whether runner.run() can be handed an OCRTask (a prompt, and for the
    # schema leg a JSON schema). False for fixed pipelines with no prompt:
    # they compete in a leg only through their default conversion output.
    accepts_task: bool = False
    # Legs this engine answers from its DEFAULT conversion — no extra call, no
    # prompt. Legs 1-3 are scored from one pass for almost every engine.
    native_legs: tuple[str, ...] = ("text",)
    # Legs this engine answers only when given that leg's task. Requires
    # accepts_task=True; each distinct task is one extra inference pass.
    prompted_legs: tuple[str, ...] = ()
    # Restrict this engine to documents that have ground truth for ONE leg
    # (e.g. "geometry" -> only the geometry-GT documents are collected and
    # scored, for every pass including the default conversion). This encodes
    # a deliberate board-scope decision in the registry so an unscoped CLI
    # invocation cannot silently expand the engine's sample (2026-11-30:
    # a fleet re-run grew ppocrv5/mineru_pipeline from their published 17
    # geometry docs to 93). None = all documents.
    doc_scope: str | None = None
    # Human-readable reason an engine sits out the legs it cannot answer.
    # Printed in the report so a blank cell is never unexplained.
    leg_notes: str = ""
    # Table format and per-leg prompt overrides; model-specific task recipes take precedence.
    leg_prompts: dict = field(default_factory=dict)
    table_format: str | None = None
    # Schema document or empty instance template, according to the engine's task recipe.
    schema_render: str = "json_schema"
    # Disable provider JSON mode for native non-JSON formats such as grounding markup.
    non_json_legs: tuple[str, ...] = ()
    # Native legs declared after the published runs were collected and served
    # by the stored default conversion (its reply already carried the data):
    # a rescore scores them from the saved reply instead of needing a new call.
    # Every other stored pass keeps exactly the legs it was saved for.
    default_pass_added_legs: tuple[str, ...] = ()
    # Default account limits that cap how many pages run at once, as each
    # provider documents them for a standard paid account with no requested
    # increase (checked 2026-11-02). Only used to project time at volume:
    # requests_per_second, requests/input_tokens/output_tokens_per_minute,
    # requests_per_day, concurrent_jobs or concurrent_gpus, with the basis and
    # its source; a basis starting "estimate:" marks a limit not published.
    default_limits: dict | None = None

    def response_format_for(self, leg: str, needs_schema: bool) -> str | None:
        """The provider response format for this engine on this leg."""
        if leg in self.non_json_legs:
            return None
        return "json" if needs_schema or leg in ("key_value", "geometry") else None

    def prompt_for(self, leg: str, generic: str | None) -> str | None:
        """This engine's prompt for a leg: its own if the model card gives one,
        otherwise the generic leg prompt."""
        return self.leg_prompts.get(leg, generic)

    def answers(self, leg: str) -> str | None:
        """How this engine answers `leg`: "native", "prompted", or None."""
        if leg in self.native_legs:
            return "native"
        if leg in self.prompted_legs:
            return "prompted"
        return None

    @property
    def legs(self) -> tuple[str, ...]:
        return tuple(self.native_legs) + tuple(self.prompted_legs)


# Shorthand for the three legs almost every layout-aware engine answers from a
# single default conversion call — see docs/scoring-design.md "Two passes".
_CONVERSION_LEGS = ("text", "markdown", "tables")

# Account-level limits shared by several engines (see EngineSpec.default_limits).
_MODAL_STARTER = {"concurrent_gpus": 10, "basis": "Modal Starter plan: 10 GPUs at once, one per container", "source": "https://modal.com/pricing"}
_LLAMACLOUD_STARTER = {"concurrent_jobs": 5, "basis": "LlamaCloud Starter plan: 5 parse and 5 extract jobs at once", "source": "https://www.llamaindex.ai/pricing"}
_LOCAL = {"basis": "local: as many pages at once as your CPU cores allow"}

ENGINES: dict[str, EngineSpec] = {
    # --- Local (free, no keys) --------------------------------------------
    "tesseract": EngineSpec(
        name="tesseract", kind="local", engine_type="pipeline",
        released="2021-11",  # Tesseract 5.0.0 release 2021-11-30
        runner="runners.tesseract_runner:TesseractRunner",
        default_limits=_LOCAL,
        cost_notes="local, free",
        native_legs=("text", "geometry"),
        leg_notes="flat text only: no markdown, no table structure, no prompt",
    ),
    "docling": EngineSpec(
        name="docling", kind="local", engine_type="pipeline",
        released="2026-08",  # pinned 2.118.1 PyPI 2026-08-07
        runner="runners.docling_runner:DoclingRunner",
        default_limits=_LOCAL,
        cost_notes="local, free",
        # geometry added 2026-10-20: every export carries prov[0].bbox per
        # text item and table (bottom-left origin, page size recorded);
        # scored as layout_block, never turned into word boxes.
        native_legs=_CONVERSION_LEGS + ("geometry",),
        default_pass_added_legs=("geometry",),
        leg_notes="fixed pipeline: cannot be given a prompt or a schema; "
                  "geometry is element boxes (layout_block)",
        table_format="markdown",
    ),
    # --- Cloud APIs --------------------------------------------------------
    "textract_text": EngineSpec(
        name="textract_text", kind="cloud", engine_type="document_api",
        released="2019-05",  # AWS service GA 2019-05-29
        runner="runners.textract_text_runner:TextractTextRunner",
        default_limits={"requests_per_second": 25, "basis": "AWS default quota for DetectDocumentText, US East (N. Virginia)", "source": "https://docs.aws.amazon.com/general/latest/gr/textract.html"},
        required_env=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        cost_per_page=0.0015,
        native_legs=("text", "geometry"),
        leg_notes="DetectDocumentText returns lines only: no structure, no prompt",
    ),
    "textract_structured": EngineSpec(
        name="textract_structured", kind="cloud", engine_type="document_api",
        released="2019-05",  # AWS service GA 2019-05-29; no per-version dates published
        runner="runners.textract_structured_runner:TextractStructuredRunner",
        default_limits={"requests_per_second": 10, "basis": "AWS default quota for AnalyzeDocument, US East (N. Virginia)", "source": "https://docs.aws.amazon.com/general/latest/gr/textract.html"},
        required_env=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        cost_per_page=0.065,
        cost_notes="AnalyzeDocument TABLES+FORMS",
        # Textract FORMS/TABLES supports KV, but accepts no supplied schema. Queries is a separate API.
        native_legs=("text", "tables", "key_value", "geometry"),
        leg_notes=(
            "no prompt; key_value judged from its FORMS pairs; schema not "
            "applicable (no schema/queries interface in this integration)"
        ),
    ),
    "mistral_ocr_4_1": EngineSpec(
        name="mistral_ocr_4_1", kind="cloud", engine_type="ocr_model",
        released="2026-07",  # vendor changelog 2026-07-16 (GA 2026-08-31)
        runner="runners.mistral_runner:MistralOCRRunner",
        default_limits={"requests_per_second": 1, "basis": "estimate: Mistral publishes no default; accounts start on the lowest limits and prepaying credits does not raise them, assumed 1 request per second (a third-party guide reports 5)", "source": "https://help.mistral.ai/en/articles/698531-why-am-i-hitting-api-rate-limits-and-how-do-i-increase-them"},
        required_env=("MISTRAL_API_KEY",),
        cost_per_page=0.004,
        native_legs=_CONVERSION_LEGS,
        # All passes pin `mistral-ocr-4-1` (runners/mistral_runner.py). schema
        # and key_value go through the vendor's Annotations feature, not a
        # prompt we invented: schema sends the page's JSON schema only;
        # key_value sends the generic leg prompt as the documented
        # `document_annotation_prompt` with an object schema that names no
        # fields (additionalProperties string|null), so the printed labels are
        # the model's own. Probed 2026-10-17 on funsd_003: 18 labels returned.
        prompted_legs=("key_value", "schema"),
        accepts_task=True,
        leg_notes="OCR endpoint takes no free-text prompt: markdown/tables from "
                  "default conversion; key_value and schema via Annotations",
        table_format="markdown",
    ),
    "llamaparse": EngineSpec(
        name="llamaparse", kind="cloud", engine_type="document_api",
        released="2024-02",  # unpinned hosted service; launch 2024-02-20
        runner="runners.llamaparse_runner:LlamaParseRunner",
        default_limits=_LLAMACLOUD_STARTER,
        required_env=("LLAMA_CLOUD_API_KEY",),
        cost_per_page=0.00375,
        cost_notes="cost_effective tier: 3 credits × $1.25/1K; free tier: 10K credits/mo",
        # geometry added 2026-10-20: every parse reply carries one bBox per
        # layout item (heading/text/table) in the source image's pixel frame;
        # scored as layout_block, never turned into word boxes. Word and line
        # boxes are the separate `llamaparse_granular` configuration.
        native_legs=_CONVERSION_LEGS + ("geometry",),
        default_pass_added_legs=("geometry",),
        # schema via the vendor's own extraction feature (Mistral Annotations /
        # LlamaExtract), not a prompt. UNVALIDATED until the 2-doc check runs.
        prompted_legs=("schema",),
        accepts_task=True,
        leg_notes="parse endpoint takes no prompt in the cost_effective tier; "
                  "geometry is item boxes (layout_block); LlamaExtract runs with "
                  "cite_sources; the citations are saved with the call, not scored",
        table_format="markdown",
    ),
    "llamaparse_granular": EngineSpec(
        name="llamaparse_granular", kind="cloud", engine_type="document_api",
        released="2024-02",  # same hosted service
        runner="runners.llamaparse_runner:LlamaParseGranularRunner",
        default_limits=_LLAMACLOUD_STARTER,
        required_env=("LLAMA_CLOUD_API_KEY",),
        cost_per_page=0.00375,
        cost_notes="cost_effective tier: 3 credits × $1.25/1K; granular_bboxes "
                   "lists no extra credits (confirm on the job's credit usage)",
        default=False,
        # A measured geometry configuration of llamaparse (the pattern of
        # textract_text / textract_structured): the parse endpoint's documented
        # output_options.granular_bboxes=[word, line], scored on word boxes.
        # Text/markdown/tables stay with `llamaparse`; this row answers
        # geometry only, so the saved conversion run is untouched.
        native_legs=("geometry",),
        leg_notes="geometry only: word and line boxes from the grounded_items "
                  "sidecar; same parse tier and price as llamaparse",
    ),
    "gemini_flash": EngineSpec(
        name="gemini_flash", kind="cloud", engine_type="general_vlm",
        released="2026-03",  # vendor preview announcement 2026-03-03 (GA 2026-05-07)
        runner="runners.gemini_runner:GeminiRunner",
        default_limits={"requests_per_minute": 4000, "input_tokens_per_minute": 4000000, "requests_per_day": 150000, "basis": "estimate: Tier 1 values for Gemini 3.1 Flash-Lite from an undated third-party table; Google shows each project's limits only in AI Studio", "source": "https://www.scriptbyai.com/gemini-api-rate-limits/"},
        required_env=("GOOGLE_API_KEY",),
        cost_per_page=0.0007,
        cost_notes="variable — token-based",
        accepts_task=True,
        # Text uses transcription; Markdown and tables use their dedicated task prompts.
        native_legs=("text",),
        prompted_legs=("markdown", "tables", "key_value", "schema", "geometry"),
        table_format="markdown",
    ),
    "claude_sonnet_4_6": EngineSpec(
        name="claude_sonnet_4_6", kind="cloud", engine_type="general_vlm",
        released="2026-02",  # vendor announcement 2026-02-17
        runner="runners.claude_runner:ClaudeRunner",
        default_limits={"requests_per_minute": 1000, "input_tokens_per_minute": 2000000, "output_tokens_per_minute": 400000, "basis": "Anthropic Start tier, Sonnet 4.x (spend capped at $500 a month)", "source": "https://platform.claude.com/docs/en/api/rate-limits"},
        required_env=("ANTHROPIC_API_KEY",),
        cost_per_page=0.012,
        cost_notes="variable — token-based",
        accepts_task=True,
        # As for gemini_flash: text from the transcription prompt, markdown
        # and tables from the leg's own ask.
        native_legs=("text",),
        prompted_legs=("markdown", "tables", "key_value", "schema", "geometry"),
        table_format="markdown",
    ),
    "gpt_6_luna_low": EngineSpec(
        name="gpt_6_luna_low", kind="cloud", engine_type="general_vlm",
        released="2026-09",  # vendor announcement 2026-09-22
        runner="runners.openai_runner:OpenAILunaLowRunner",
        default_limits={"requests_per_minute": 5000, "input_tokens_per_minute": 2000000, "basis": "OpenAI Build tier ($5 credit purchased, $500/month cap), Standard; one combined input+output TPM, each request counted as max(max_output_tokens, estimate)", "source": "https://developers.openai.com/api/docs/models/gpt-6-luna"},
        required_env=("OPENAI_API_KEY",),
        cost_per_page=0.0018,
        cost_notes="variable - token-based; gpt-6-luna $0.10/M in, $0.50/M "
                   "out incl. reasoning, Standard <=272K (developers.openai."
                   "com/api/docs/pricing, 2026-11-29). NO dated snapshot "
                   "exists; the returned model id is persisted per call",
        default=False,
        # Wired like gemini_flash/claude: native text via the transcription
        # prompt, everything else the generic leg asks at reasoning effort
        # low. key_value/schema run in json_object mode with the schema in
        # the prompt (strict json_schema cannot express either ask);
        # geometry is prompt-only JSON (json_object returns an object, the
        # leg asks for an array).
        accepts_task=True,
        native_legs=("text",),
        prompted_legs=("markdown", "tables", "key_value", "schema", "geometry"),
        non_json_legs=("geometry",),
        table_format="markdown",
        leg_notes="cheap-tier OpenAI row; no temperature control (rejected "
                  "by the API), effort=low sent explicitly",
    ),
    "gpt_6_2_sol_low": EngineSpec(
        name="gpt_6_2_sol_low", kind="cloud", engine_type="general_vlm",
        released="2026-11",  # vendor launch 2026-11-17
        runner="runners.openai_runner:OpenAISolLowRunner",
        default_limits={"requests_per_minute": 5000, "input_tokens_per_minute": 1000000, "basis": "OpenAI Build tier ($5 credit purchased, $500/month cap), Standard; one combined input+output TPM, each request counted as max(max_output_tokens, estimate)", "source": "https://developers.openai.com/api/docs/models/gpt-6.2-sol"},
        required_env=("OPENAI_API_KEY",),
        cost_per_page=0.035,
        cost_notes="variable - token-based; gpt-6.2-sol $2/M in, $10/M out "
                   "incl. reasoning, Standard <=272K (developers.openai.com/"
                   "api/docs/pricing, 2026-11-29). NO dated snapshot exists; "
                   "the returned model id is persisted per call",
        default=False,
        # Same wiring as gpt_6_luna_low; the mid-tier OpenAI anchor, held
        # back from the first expansion run by owner decision 2026-11-29
        # (runnable any time via --engines; shares the runner with luna).
        accepts_task=True,
        native_legs=("text",),
        prompted_legs=("markdown", "tables", "key_value", "schema", "geometry"),
        non_json_legs=("geometry",),
        table_format="markdown",
        leg_notes="OpenAI mid-tier anchor; no temperature control (rejected "
                  "by the API), effort=low sent explicitly",
    ),
    # --- Self-hosted VLMs on Modal -----------------------------------------
    "mineru": EngineSpec(
        name="mineru", kind="modal", engine_type="ocr_model",
        released="2025-09",  # HF first commit 2025-09-17
        runner="runners.modal_runner:ModalRunner",
        default_limits=_MODAL_STARTER,
        cost_per_page=0.000502,  # default-pass mean, corpus run 20261130T193241Z
        modal_app="ocr-bench-mineru", modal_class="MinerUInference",
        modal_app_file="modal_apps/mineru_app.py",
        gpu_type="A100-80GB", batch_size=24,
        # geometry added 2026-08-10: every ContentBlock carries a bbox already
        # normalised 0-1 plus type, angle and reading order. Same single
        # two_step_extract call — nothing extra is asked for.
        native_legs=("text", "markdown", "tables", "geometry"),
        leg_notes="fixed internal task routing; no caller-supplied prompt. "
                  "Structured extraction is not a documented MinerU2.5 task",
        # Native table content IS HTML — the model emits OTSL and the wrapper
        # converts it. Declaring "tsv" pointed the extractor at the plain-text
        # rendering this app manufactures for the text leg, not at MinerU's own
        # table output.
        table_format="html",
        leg_prompts={
            # MinerU2.5 chooses region prompts internally; this pipeline accepts no caller prompt or image-analysis task.
        },
    ),
    "glm_ocr": EngineSpec(
        name="glm_ocr", kind="modal", engine_type="ocr_model",
        released="2026-01",  # HF first commit 2026-01-30
        runner="runners.modal_runner:ModalRunner",
        default_limits=_MODAL_STARTER,
        cost_per_page=0.000493,  # default-pass mean, corpus run 20261130T193241Z
        modal_app="ocr-bench-glm-ocr", modal_class="GLMOCRInference",
        modal_app_file="modal_apps/glm_ocr_app.py",
        gpu_type="A10", batch_size=96,
        accepts_task=True,
        # GLM Markdown uses a dedicated generic prompt; its card documents no Markdown task.
        native_legs=("text",),
        # Keep direct vLLM routing until the repaired selfhosted SDK passes a controlled comparison.
        # KV remains disabled after extraction failures; schema uses the card's instance-template recipe.
        prompted_legs=("markdown", "tables", "key_value", "schema"),
        table_format="markdown",
        non_json_legs=("markdown", "tables"),
        # The card's information-extraction example is a filled JSON object,
        # not a JSON Schema document. Handed the schema document the model
        # echoes it back and scores 0.000; handed an empty instance of it, it
        # fills every field. Verified 2026-08-09 on invoice_000.
        schema_render="instance_template",
        leg_notes="card documents Text/Table/Formula Recognition and an "
                  "extraction prompt — no coordinate task exists to ask for",
        leg_prompts={
            # Model card (huggingface.co/zai-org/GLM-OCR) documents four task
            # prefixes. Using the right one per leg matters: this model is a task-
            # prefixed OCR fine-tune, not a general instruction follower.
            "text": "Text Recognition:",
            # Generic Markdown prompt; the repaired SDK pipeline remains unmeasured.
            "tables": "Table Recognition:",
            # The card's own information-extraction prompt, given in Chinese, and
            # it states the output must strictly follow the supplied JSON schema.
            "schema": "请按下列JSON格式输出图中信息:\n\n{schema}",
            # No key_value override: the card's prompt above presupposes a
            # supplied format ("output in the following JSON format:") and
            # the key_value leg supplies none, so the generic leg ask applies.
        },
    ),
    "paddleocr_vl": EngineSpec(
        name="paddleocr_vl", kind="modal", engine_type="ocr_model",
        released="2025-10",  # HF first commit 2025-10-16
        runner="runners.modal_runner:ModalRunner",
        default_limits=_MODAL_STARTER,
        cost_per_page=0.000541,  # default-pass mean, corpus run 20261130T193241Z
        modal_app="ocr-bench-paddleocr-vl", modal_class="PaddleOCRVLInference",
        modal_app_file="modal_apps/paddleocr_vl_app.py",
        gpu_type="A100-80GB", batch_size=24,
        # geometry added 2026-08-10: the pipeline natively returns
        # overall_ocr_res.rec_texts paired with rec_boxes/rec_polys, plus
        # block_bbox per layout block. It was marked ineligible only because the
        # app reduced all of that to a block count. Same single page call.
        native_legs=("text", "markdown", "tables", "geometry"),
        leg_notes="fixed pipeline, no prompt interface for extraction legs "
                  "(PP-ChatOCR is the separate Paddle product for those)",
        table_format="html",
        leg_prompts={
            # PaddleOCR-VL uses its fixed page pipeline: native Markdown, HTML tables and geometry.
            # Element-level model prompts do not apply; the pipeline has no KV/schema extraction interface.
        },
    ),
    "marker": EngineSpec(
        name="marker", kind="modal", engine_type="pipeline",
        released="2025-07",  # pinned marker-pdf 1.8.2 PyPI 2025-07-15
        runner="runners.modal_runner:ModalRunner",
        default_limits=_MODAL_STARTER,
        cost_per_page=0.001174,  # text+markdown-pass mean, corpus run 20261130T193241Z
        modal_app="ocr-bench-marker", modal_class="MarkerInference",
        modal_app_file="modal_apps/marker_app.py",
        gpu_type="A100-80GB", batch_size=24, supports_pdf=True,
        accepts_task=True,
        # Marker selects OCR, document or table conversion through task-specific sentinels.
        native_legs=(),
        prompted_legs=("text", "markdown", "tables", "geometry"),
        # Text and markdown share the document converter; geometry uses the
        # separate OCR converter. These are converter selectors, not prompts.
        non_json_legs=("text", "markdown", "tables", "geometry"),
        leg_notes="structured extraction excluded: Marker's ExtractionConverter "
                  "requires an external LLM, which would make this a hybrid engine",
        table_format="markdown",
        leg_prompts={
            # Converter sentinels are interpreted in modal_apps/marker_app.py.
            "text": "__marker_pdf_converter__",
            "markdown": "__marker_pdf_converter__",
            # Native OCR line polygons are the geometry evidence. The
            # explicit all-blocks probe is not silently selected here.
            "geometry": "__marker_ocr_converter__",
            "tables": "__marker_table_converter__",
        },
    ),
    "deepseek_ocr": EngineSpec(
        name="deepseek_ocr", kind="modal", engine_type="ocr_model",
        released="2025-10",  # HF first commit 2025-10-17
        runner="runners.modal_runner:ModalRunner",
        default_limits=_MODAL_STARTER,
        cost_per_page=0.000208,  # default-pass mean, corpus run 20261130T193241Z
        modal_app="ocr-bench-deepseek-ocr", modal_class="DeepSeekOCRInference",
        modal_app_file="modal_apps/deepseek_ocr_app.py",
        gpu_type="A100-80GB", batch_size=96,
        accepts_task=True,
        native_legs=("text",),
        # No documented extraction recipe; retain prompted participation rather than excluding poor results.
        prompted_legs=("markdown", "tables", "key_value", "schema", "geometry"),
        # The grounding conversion emits real <table> markup. Declared "tsv"
        # until 2026-08-09, which sent the HTML through the tab-splitter and
        # scored every table zero — the app's own cleaner only flattens tables
        # to text on the plain-text pass, and the markdown pass keeps them.
        table_format="html",
        # Geometry is answered by the grounding pass's own markup, not JSON —
        # which also lets it share that one call with markdown and tables.
        non_json_legs=("geometry",),
        leg_notes="OCR fine-tune; the card documents no structured-extraction "
                  "prompt, so the extraction legs use our own ask",
        leg_prompts={
            # Model card (huggingface.co/deepseek-ai/DeepSeek-OCR) documents two
            # prompts. "Free OCR." is the plain-text task; the grounding prompt is
            # for markdown conversion. The image is supplied as a separate message
            # part by the app, so the card's literal "<image>\n" prefix is omitted.
            "text": "Free OCR.",
            "markdown": "<|grounding|>Convert the document to markdown.",
            # DeepSeek tables share the grounding conversion pass and its native table-token repetition exceptions.
            "tables": "<|grounding|>Convert the document to markdown.",
            # Geometry shares the grounding pass; retain region text and boxes in its native coordinate frame.
            "geometry": "<|grounding|>Convert the document to markdown.",
            # Experimental JSON extraction prompt. Omit the grounding prefix, which requests layout conversion.
            "schema": "Extract the values from this document as JSON "
                      "conforming exactly to this schema. Output only JSON.\n\n{schema}",
        },
    ),
    "qwen3_vl": EngineSpec(
        name="qwen3_vl", kind="modal", engine_type="general_vlm",
        released="2025-10",  # HF first commit 2025-10-11
        runner="runners.modal_runner:ModalRunner",
        default_limits=_MODAL_STARTER,
        cost_per_page=0.001353,  # text-pass mean, corpus run 20261130T193241Z
        modal_app="ocr-bench-qwen3-vl", modal_class="Qwen3VLInference",
        modal_app_file="modal_apps/qwen3_vl_app.py",
        gpu_type="A100-80GB", batch_size=96,
        accepts_task=True,
        # No native pass: reading the text and formatting the document are two
        # different documented Qwen tasks, so they get separate calls. Sharing
        # one made the text leg measure how much text survived a markdown
        # conversion rather than what the model reads.
        native_legs=(),
        prompted_legs=("text", "markdown", "tables", "key_value", "schema",
                       "geometry"),
        # geometry is excluded from JSON enforcement on purpose: the documented
        # spotting answer is a JSON ARRAY, and vLLM's json_object mode
        # constrains generation to an object, which would break the very format
        # the prompt asks for. The array is parsed from the text instead.
        non_json_legs=("text", "markdown", "tables", "geometry"),
        # A general VLM like gemini and claude, and its conversion emits pipe
        # tables. Left at None it was classed a flat-text engine, so its tables
        # were never extracted and it scored 0.000 while returning a correct
        # markdown table.
        table_format="markdown",
        leg_prompts={
            # Use Qwen's OCR/KIE and grounding cookbook recipes; text has a dedicated OCR pass.
            "text": "Read all the text in the image.",
            # tables is given markdown's exact wording so the two resolve to one
            # ask and the planner folds them into a single call — the table is
            # part of the document formatting, and Qwen documents no separate
            # table task.
            "tables": (
                "Convert this document to Markdown. Preserve reading order, "
                "headings, lists and tables. Output only the Markdown."
            ),
            # Qwen Markdown/tables use generic instructions; geometry follows the text-spotting recipe.
            "geometry": (
                "Spotting all the text in the image with word-level, and output "
                "in JSON format as [{'bbox_2d': [x1, y1, x2, y2], "
                "'text_content': 'text'}, ...]."
            ),
        },
    ),
    # Additional measured geometry configurations.
    "paddleocr_ppocrv5": EngineSpec(
        name="paddleocr_ppocrv5", kind="modal", engine_type="pipeline",
        released="2025-05",  # PaddleOCR 3.0 release 2025-05-20
        runner="runners.modal_runner:ModalRunner",
        default_limits=_MODAL_STARTER,
        cost_per_page=0.000827,  # default-pass mean, corpus run 20261130T193241Z
        cost_notes="unmeasured; Modal A10 GPU-seconds, sequential pages",
        modal_app="ocr-bench-paddleocr-ppocrv5", modal_class="PaddleOCRv5Inference",
        modal_app_file="modal_apps/paddleocr_ppocrv5_app.py",
        gpu_type="A10", batch_size=24,
        default=False,
        # PP-OCRv5_server_det polygons per text line -> text_regions (line);
        # words when the pipeline's return_word_box fields are present.
        # Geometry-only by owner decision (2026-10): the engine was added for
        # the geometry leg and the published board has only its geometry rows.
        native_legs=("geometry",),
        doc_scope="geometry",
        leg_notes="PP-OCRv5 det+rec (text-line OCR, no layout): flat lines, "
                  "no markdown or table structure, no prompt; scoped to the "
                  "geometry-GT documents",
    ),
    "mineru_pipeline": EngineSpec(
        name="mineru_pipeline", kind="modal", engine_type="pipeline",
        released="2025-09",  # pinned mineru 2.5.4 PyPI 2025-09-25
        runner="runners.modal_runner:ModalRunner",
        default_limits=_MODAL_STARTER,
        cost_per_page=0.000542,  # default-pass mean, corpus run 20261130T193241Z
        cost_notes="unmeasured; Modal T4 GPU-seconds, one pipeline_doc_analyze "
                   "call per chunk",
        modal_app="ocr-bench-mineru-pipeline", modal_class="MinerUPipelineInference",
        modal_app_file="modal_apps/mineru_pipeline_app.py",
        gpu_type="T4", batch_size=24,
        default=False,
        # middle.json lines (bbox + span text) -> text_regions (line);
        # markdown and HTML tables come from the same pass.
        # Scoped to the geometry-GT documents by owner decision (2026-10):
        # the published board has its text/markdown/geometry rows on those
        # 17 docs only.
        native_legs=("text", "markdown", "tables", "geometry"),
        doc_scope="geometry",
        table_format="html",
        leg_notes="MinerU 2.5 pipeline backend (layout + text-line OCR + "
                  "formula + table models), lang=en, method=ocr; no prompt",
    ),
    # --- Later-article expansion (worktree engine-expansion) ---------------
    # Restored from future-engine-integrations@f84bd30d; all default=False and
    # not part of the published run. Each is a separate engine row.
    "mathpix": EngineSpec(
        name="mathpix", kind="cloud", engine_type="document_api",
        runner="runners.mathpix_runner:MathpixRunner",
        default_limits={"requests_per_minute": 200, "basis": "Mathpix default: 200 requests/min per API key for synchronous image requests, self-raisable in the console", "source": "https://mathpix.com/docs/ocr/limits"},
        required_env=("MATHPIX_APP_ID", "MATHPIX_APP_KEY"),
        cost_per_page=0.002,
        cost_notes="$0.002/image, >12 text rows may bill $0.005 (mathpix.com/"
                   "pricing/api, 2026-09-30); geometry is a second billed call",
        default=False,
        accepts_task=True,
        native_legs=("text", "markdown", "tables"),
        # Word boxes need their own call: include_word_data cannot be combined
        # with enable_document_layout (docs.mathpix.com/reference/post-v3-text),
        # and the default pass uses layout mode. The "prompt" below is a
        # configuration selector the runner switches on, never sent to
        # Mathpix — the same device marker uses for its converters.
        prompted_legs=("geometry",),
        non_json_legs=("geometry",),
        # Prefer the provider's HTML rendering over unsupported MMD LaTeX;
        # tables are read from the `data`
        # items the runner stores in structured_output["tables"], so no
        # text-format converter is declared (same as textract_structured).
        table_format=None,
        leg_prompts={
            "geometry": "__mathpix_word_data__",
        },
        leg_notes="no prompt/extraction interface; geometry is a separately "
                  "configured word_data call. Oversized images are losslessly "
                  "re-encoded; those still above 5 MB fail without downscaling",
    ),
    "datalab_ocr": EngineSpec(
        name="datalab_ocr", kind="cloud", engine_type="document_api",
        runner="runners.datalab_runner:DatalabRunner",
        default_limits={"requests_per_minute": 200, "basis": "Datalab default: 200 requests/min and 400 concurrent requests per account", "source": "https://documentation.datalab.to/docs/common/limits"},
        required_env=("DATALAB_API_KEY",),
        cost_per_page=0.01,
        cost_notes="list Convert balanced $4/1K pages, rounded UP per request to "
                   "the cent = $0.01 per single-image request (documentation."
                   "datalab.to/platform/billing, 2026-09-30); schema via Extract "
                   "$15/1K + parsing; runs record the returned cost_breakdown",
        default=False, supports_pdf=True,
        # schema only, through the vendor's Extract API (a documented
        # structured path, like Mistral Annotations). Any other task raises.
        accepts_task=True,
        # geometry deliberately NOT declared yet: the JSON tree's block boxes
        # are parsed into text_regions, but the shape is unverified until two
        # paid conversions are inspected. Add "geometry" after that probe.
        native_legs=("text", "markdown", "tables"),
        prompted_legs=("schema",),
        table_format="markdown",
        leg_notes="Convert takes no prompt; schema via Datalab Extract; "
                  "key_value not offered (Extract needs a schema, and inventing "
                  "one would leak or fake the ask); word boxes are a paid add-on "
                  "left off; hosted model versions cannot be pinned",
    ),
    "google_form_parser": EngineSpec(
        name="google_form_parser", kind="cloud", engine_type="document_api",
        released="2022-11",  # pretrained-form-parser-v2.0-2022-11-10
        runner="runners.google_docai_runner:GoogleFormParserRunner",
        default_limits={"requests_per_minute": 120, "basis": "estimate: Document AI's default online-processing quota is shown per project in the console; 120 requests/min is the commonly documented default", "source": "https://cloud.google.com/document-ai/quotas"},
        # A service account, not an API key: GOOGLE_APPLICATION_CREDENTIALS
        # points at the JSON key file; the other three identify the processor
        # the user creates once in the console.
        required_env=("GOOGLE_APPLICATION_CREDENTIALS", "DOCAI_PROJECT_ID",
                      "DOCAI_LOCATION", "DOCAI_PROCESSOR_ID"),
        cost_per_page=0.03,
        cost_notes="Form Parser $30/1K pages for the first 1M "
                   "(cloud.google.com/document-ai/pricing, 2026-11-29); one "
                   "process call covers all four legs. That is the price of "
                   "Google's KV product; for text/geometry alone Google sells "
                   "the Document OCR processor at $1.50/1K (built as the "
                   "google_ocr_text engine, never run - its accuracy is "
                   "unmeasured and not assumed equal)",
        default=False, supports_pdf=True,
        # Textract_structured's leg profile exactly: untargeted form fields
        # (native key_value, scored through the registry-derived native-forms
        # branch), plain text, simple tables (vendor cell structure
        # serialised to HTML mechanically), and word tokens with normalised
        # polys for geometry. No markdown view exists; no schema path without
        # processor training (the zero-shot schemaOverride route is
        # undocumented per-version and was judged out of scope). The runner
        # fetches defaultProcessorVersion once and calls that version
        # explicitly, so one run executes one recorded version.
        accepts_task=False,
        native_legs=("text", "tables", "key_value", "geometry"),
        leg_notes="no prompt and no markdown view; key_value from untargeted "
                  "form fields; schema not applicable (extraction requires a "
                  "trained/configured processor); geometry is word tokens "
                  "with normalised polys",
    ),
    "google_ocr_text": EngineSpec(
        name="google_ocr_text", kind="cloud", engine_type="document_api",
        released="2021-04",  # Document AI GA (incl. Document OCR processor) 2021-04-21; the runner pins and records the processor version per run
        runner="runners.google_docai_runner:GoogleOcrTextRunner",
        default_limits={"requests_per_minute": 120, "basis": "estimate: same Document AI online-processing quota pool as the Form Parser", "source": "https://cloud.google.com/document-ai/quotas"},
        # Same service account and project as google_form_parser; only the
        # processor differs - an Enterprise Document OCR processor the user
        # creates once in the console.
        required_env=("GOOGLE_APPLICATION_CREDENTIALS", "DOCAI_PROJECT_ID",
                      "DOCAI_LOCATION", "DOCAI_OCR_PROCESSOR_ID"),
        cost_per_page=0.0015,
        cost_notes="Enterprise Document OCR $1.50/1K pages for the first 5M "
                   "(cloud.google.com/document-ai/pricing, 2026-11-30); one "
                   "process call serves text + geometry. A separate Google "
                   "product from the Form Parser: never run, so its accuracy "
                   "is unmeasured and never copied from google_form_parser",
        default=False, supports_pdf=True,
        # Document OCR returns full text and word tokens with normalised
        # polys; no form fields, no tables, no markdown view, no schema path.
        accepts_task=False,
        native_legs=("text", "geometry"),
        leg_notes="no prompt; text + word-token geometry only - the Document "
                  "OCR processor returns no form fields or tables",
    ),
    "azure_di": EngineSpec(
        name="azure_di", kind="cloud", engine_type="document_api",
        released="2024-11",  # prebuilt-layout api 2024-11-30 = v4.0 GA
        runner="runners.azure_di_runner:AzureDIRunner",
        default_limits={"requests_per_minute": 15, "basis": "estimate: Azure S0 default transactions-per-second quotas vary by region and are shown per resource in the portal; 15 req/min assumed conservative, raisable on request", "source": "https://learn.microsoft.com/azure/ai-services/document-intelligence/service-limits"},
        required_env=("AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT",
                      "AZURE_DOCUMENT_INTELLIGENCE_KEY"),
        cost_per_page=0.01,
        cost_notes="prebuilt-layout $10/1K pages; the keyValuePairs add-on is "
                   "documented as free (Azure retail price API, East US, "
                   "2026-11-29); markdown output and word polygons come from "
                   "the same call, so one $0.01 call covers five legs",
        default=False, supports_pdf=True,
        # The Textract-class peer: one prebuilt-layout analyze per page with
        # api-version 2024-11-30 pinned (the version string IS the pin;
        # analyzeResult echoes apiVersion and modelId, persisted per call).
        # key_value is native untargeted pairs, scored through the same
        # registry-derived native-forms branch as textract_structured and
        # extend. Geometry is word polygons normalised by the page's own
        # width/height (unit "pixel" for images - the input frame). Schema
        # is not applicable: no schema-at-request-time path exists without
        # training, and Azure Content Understanding would run a linked GPT
        # model inside (it would measure GPT, not Azure).
        accepts_task=False,
        native_legs=("text", "markdown", "tables", "key_value", "geometry"),
        table_format="html",
        leg_notes="no prompt; key_value from the free keyValuePairs feature; "
                  "schema not applicable (no untrained schema path in "
                  "Document Intelligence); geometry is word polygons",
    ),
    "extend_parse_2_5": EngineSpec(
        name="extend_parse_2_5", kind="cloud", engine_type="document_api",
        released="2026-11",  # inferred: newest version at pin time 2026-11-29; changelog undated
        runner="runners.extend_runner:ExtendRunner",
        default_limits={"requests_per_minute": 80, "concurrent_jobs": 60, "basis": "Extend Pay As You Go: 80 files/minute processor throughput, 10 requests/s per category, 60 documents / 500 pages in flight", "source": "https://docs.extend.ai/general/rate-limits + extend.ai/pricing, 2026-11-29"},
        required_env=("EXTEND_API_KEY",),
        cost_per_page=0.01,
        cost_notes="parse_performance 2.5.0 at the new-versions price "
                   "$0.01/page (legacy versions 2 credits = $0.02; probe E1 "
                   "confirms which applies); schema via extract_performance "
                   "4.11.0 at 3 credits + its own parse = ~$0.04/page; runs "
                   "record usage.totalCredits and breakdown (docs.extend.ai "
                   "how-credits-work, 2026-11-29); 10K free credits on a new "
                   "account",
        default=False, supports_pdf=True,
        # Hosted document platform (first-party layout/OCR models + unnamed
        # fine-tuned/third-party VLMs; Anthropic and OpenAI are listed
        # subprocessors). The ONLY candidate API with version pinning: parse
        # engineVersion and extract baseVersion are both pinned in the
        # runner. key_value is native - parse 2.x form blocks with
        # structuredOutputEnabled return a typed tree, flattened to
        # Textract-shaped pairs by a rule fixed before any reply (see
        # runners/extend_runner.py); the registry-derived native-forms branch
        # in evaluation/kv_schema_code.py scores it exactly as
        # textract_structured.
        accepts_task=True,
        native_legs=("text", "markdown", "tables", "key_value"),
        # geometry deliberately NOT declared: word boxes are requested and
        # persisted raw on every parse, but the coordinate frame (page points
        # vs dpi-scaled via output.metadata.pages[].dpi) is unverified until
        # probe E1; a rescore can add the leg from saved calls after it.
        prompted_legs=("schema",),
        table_format="html",
        leg_notes="parse takes no prompt; key_value from the parse run's "
                  "structured form tree (untargeted, Textract-class); schema "
                  "via an extract run - multi-type-union fields are omitted "
                  "(441/3,316 corpus fields; Extend's contract rejects them "
                  "server-side, probe E3 2026-11-30, the same limitation and "
                  "treatment as nuextract3, recorded per call); word boxes "
                  "persisted raw, geometry pending the frame probe (metadata."
                  "pages is null for image inputs, confirmed E1)",
    ),
    "nanonets_ocr_3": EngineSpec(
        name="nanonets_ocr_3", kind="cloud", engine_type="document_api",
        released="2026-03",  # vendor benchmarking page 2026-03-15; hosted, unpinned
        runner="runners.nanonets_ocr3_runner:NanonetsOCR3Runner",
        default_limits={"concurrent_jobs": 4, "basis": "estimate: no published paid-tier limit; the vendor's own benchmark harness runs max_workers 4", "source": "https://github.com/NanoNets/idp-leaderboard-benchmarks benchmarks/idp/config.yaml"},
        required_env=("NANONETS_API_KEY",),
        cost_per_page=0.01,
        cost_notes="list rate: $0.01/page, read off the docstrange pricing "
                   "bundle 2026-11-29 (1 credit/page, $1 = 100 credits); the "
                   "vendor has since restructured its pricing pages and the "
                   "API returns no per-request charge field, so the rate is "
                   "priced from that citation.",
        default=False, supports_pdf=True,
        # Hosted document API (35B-MoE hybrid service behind the Docstrange
        # extraction endpoint). Three documented configurations, selected by
        # sentinels, never prompt text: markdown conversion; the API's flat
        # key-value JSON mode with NO schema supplied (output_format=json,
        # no json_options - the Textract-FORMS-class path that makes
        # key_value applicable, unlike Datalab's Extract); and JSON-Schema
        # extraction via json_options. custom_instructions exists but is
        # deliberately unused. No version pin exists below the model name;
        # the request_config echo is persisted per call.
        accepts_task=True,
        native_legs=("text", "markdown", "tables"),
        # geometry deliberately NOT declared: word boxes exist
        # (include_metadata=bounding_boxes_word) but vendor code is ambiguous
        # about the coordinate frame (normalised 0-1 vs pixels with
        # page_dimensions). Add "geometry" after probe P1 confirms the frame
        # and that box requests change neither the markdown nor the billing.
        prompted_legs=("key_value", "schema"),
        table_format="markdown",
        leg_prompts={
            "key_value": "__nanonets_flat_json__",
            "schema": "__nanonets_json_schema__",
        },
        leg_notes="hosted API, model_type=nanonets-ocr-3 (family name only, "
                  "no snapshot pin); OCR hinting, agentic mode, chart "
                  "extraction and fast_mode all off; the vendor caps "
                  "inference at 1,280 image tokens, so the service "
                  "downscales/crops our pages internally - part of what the "
                  "row measures",
    ),
    "paddleocr_vl_1_6": EngineSpec(
        name="paddleocr_vl_1_6", kind="modal", engine_type="ocr_model",
        released="2026-05",  # HF first commit 2026-05-27
        runner="runners.modal_runner:ModalRunner",
        default_limits=_MODAL_STARTER,
        cost_per_page=0.000440,  # default-pass mean, corpus run 20261130T193241Z
        cost_notes="unmeasured; Modal A10 GPU-seconds (fit probe; L40S next). "
                   "Cost/page is comparable to paddleocr_vl (billed per actual "
                   "GPU); seconds/page are not (A100 vs A10)",
        modal_app="ocr-bench-paddleocr-vl-1-6", modal_class="PaddleOCRVL16Inference",
        modal_app_file="modal_apps/paddleocr_vl_1_6_app.py",
        gpu_type="A10", batch_size=24,
        model_size="0.9B VLM (PaddleOCR-VL-1.6-0.9B) + PP-DocLayoutV3 layout",
        default=False,
        # A separate row, never a MODEL_ID swap on paddleocr_vl: the saved
        # baseline is v1 (PP-DocLayoutV2 + PaddleOCR-VL-0.9B @7fa00a8c). This
        # is the full v1.6 pipeline (PP-DocLayoutV3 + PaddleOCR-VL-1.6-0.9B),
        # both artifacts pinned by revision and hash in the app.
        accepts_task=True,
        # Document conversion owns its crop prompts. Geometry uses the
        # documented full-page Spotting mode as a separate, measured pass.
        native_legs=("text", "markdown", "tables"),
        prompted_legs=("geometry",),
        non_json_legs=("geometry",),
        table_format="html",
        leg_notes="v1.6 document pipeline; separate full-page Spotting: pass "
                  "for line geometry. No arbitrary extraction interface",
        leg_prompts={"geometry": "Spotting:"},
    ),
    "opendoc": EngineSpec(
        name="opendoc", kind="modal", engine_type="ocr_model",
        released="2026-01",  # ONNX weights HF first commit 2026-01-07
        runner="runners.modal_runner:ModalRunner",
        default_limits=_MODAL_STARTER,
        cost_per_page=0.001302,  # default-pass mean, corpus run 20261130T193241Z
        cost_notes="unmeasured; Modal CPU container (4 cores + 8 GiB) per "
                   "occupied second; an L4 probe is a one-line GPU_TYPE change",
        modal_app="ocr-bench-opendoc", modal_class="OpenDocInference",
        modal_app_file="modal_apps/opendoc_app.py",
        # openocr-python 0.1.5's task='doc' is an ONNX Runtime CPU pipeline
        # (PP-DocLayoutV2 + UniRec-0.1B); its decoder is a per-token Python
        # loop, so CPU is the honest first baseline. Pages run sequentially,
        # so the outer batch is kept small to stay inside the call timeout.
        gpu_type="CPU", batch_size=8,
        model_size="0.1B (PP-DocLayoutV2 + UniRec-0.1B, ONNX FP32)",
        default=False,
        accepts_task=False,
        native_legs=("text", "markdown", "tables", "geometry"),
        table_format="html",
        leg_notes="fixed OpenOCR doc pipeline; UniRec takes no prompt; geometry "
                  "is layout-block boxes; complete Markdown export keeps "
                  "headers, footers, footnotes and charts",
    ),
    "deepseek_ocr_2": EngineSpec(
        name="deepseek_ocr_2", kind="modal", engine_type="ocr_model",
        released="2026-01",  # HF first commit 2026-01-27
        runner="runners.modal_runner:ModalRunner",
        default_limits=_MODAL_STARTER,
        cost_per_page=0.000451,  # default-pass mean, corpus run 20261130T193241Z
        cost_notes="unmeasured; Modal L4 GPU-seconds, 4 active requests",
        modal_app="ocr-bench-deepseek-ocr-2", modal_class="DeepSeekOCR2Inference",
        modal_app_file="modal_apps/deepseek_ocr_2_app.py",
        gpu_type="A10", batch_size=96,
        model_size="3.39B params, 6.78 GB BF16 (safetensors @aaa02f38)",
        default=False,
        accepts_task=True,
        native_legs=("text",),
        # key_value POLICY (decided 2026-09-30, not inherited from v1): the
        # app forwards any caller prompt, so by the interface-based rule in
        # docs/scoring-design.md the engine competes and whatever it scores
        # is its score. v1 dropped key_value after 0/65 JSON replies; v2 is a
        # different checkpoint (retrained decoder), so that is a prior, not a
        # measurement. The paper describes no instruction/chat stage, so the
        # expectation is low — that is a result to publish, not a reason to
        # decline the ask. 65 extra passes on L4.
        prompted_legs=("markdown", "tables", "key_value", "schema", "geometry"),
        # Geometry rides the grounding pass (markup, not JSON) and so merges
        # with markdown/tables into one call, as for v1.
        non_json_legs=("geometry",),
        table_format="html",
        leg_notes="OCR model with two documented prompts; extraction legs use "
                  "the generic asks. Geometry = grounding boxes with the text "
                  "that follows each tag (block granularity). The v1 app's "
                  "'Parse the figure.' second stage is not documented for v2 "
                  "and is not run",
        leg_prompts={
            # huggingface.co/deepseek-ai/DeepSeek-OCR-2 "Main Prompts" and
            # DeepSeek-OCR2-vllm/config.py @2f3699eb. The image is a separate
            # message part; vLLM's deepseek_ocr2 template renders "<image>\n".
            "text": "Free OCR.",
            "markdown": "<|grounding|>Convert the document to markdown.",
            # Same documented ask -> one pass for markdown+tables+geometry.
            "tables": "<|grounding|>Convert the document to markdown.",
            "geometry": "<|grounding|>Convert the document to markdown.",
            # key_value / schema: no documented prompt -> generic leg prompts.
        },
    ),
    "dots_mocr": EngineSpec(
        name="dots_mocr", kind="modal", engine_type="ocr_model",
        released="2026-03",  # HF first commit 2026-03-19
        runner="runners.modal_runner:ModalRunner",
        default_limits=_MODAL_STARTER,
        cost_per_page=0.002903,  # default-pass mean, corpus run 20261130T193241Z
        cost_notes="unmeasured; Modal L4 GPU-seconds, 4 active requests",
        modal_app="ocr-bench-dots-mocr", modal_class="DotsMOCRInference",
        modal_app_file="modal_apps/dots_mocr_app.py",
        gpu_type="A10", batch_size=96,
        model_size="3.04B params, 6.08 GB BF16 (safetensors @23f3e561)",
        default=False,
        accepts_task=True,
        # Default pass = the author's prompt_layout_all_en: ordered layout
        # JSON (Markdown text, HTML tables, LaTeX, pixel boxes) that the app
        # converts to Markdown + text_regions (block granularity). Headers and
        # footers are kept; the author's "nohf" deletion is not used.
        native_legs=("text", "markdown", "tables", "geometry"),
        # The card documents general QA ("interactive dialogue", DocVQA); any
        # non-layout prompt goes through the author's prompt_general route
        # with its required system prompt. Generic leg asks; no extraction
        # prompt is documented.
        prompted_legs=("key_value", "schema"),
        table_format="html",
        leg_notes="layout-JSON conversion for the default pass; extraction via "
                  "the documented general-QA route with the generic asks",
        leg_prompts={
            # Default pass sends no prompt: the app uses prompt_layout_all_en
            # verbatim from dots_mocr/utils/prompts.py @23f3e561
            # (github.com/studio-dots-ai/dots.mocr).
        },
    ),
    "surya_ocr_2": EngineSpec(
        name="surya_ocr_2", kind="modal", engine_type="ocr_model",
        released="2026-05",  # HF first commit 2026-05-14
        runner="runners.modal_runner:ModalRunner",
        default_limits=_MODAL_STARTER,
        cost_per_page=0.001717,  # default-pass mean, corpus run 20261130T193241Z
        cost_notes="unmeasured; Modal L4 GPU-seconds; Surya's own client pool "
                   "(SURYA_INFERENCE_PARALLEL=8) feeds vLLM",
        modal_app="ocr-bench-surya-ocr-2", modal_class="SuryaOCR2Inference",
        modal_app_file="modal_apps/surya_ocr_2_app.py",
        gpu_type="A10", batch_size=96,
        model_size="~686M params BF16 (model card)",
        default=False,
        accepts_task=True,
        # Default = the official full-page RecognitionPredictor path (the
        # surya_ocr CLI): one HIGH_ACCURACY_BBOX_PROMPT per page returning
        # <div data-label data-bbox> HTML blocks -> text/markdown/tables plus
        # block geometry. Layout+block mode is a later probe.
        native_legs=("text", "markdown", "tables", "geometry"),
        # BatchInputItem.prompt + guided_json are forwarded by
        # surya/inference/backends/openai_client.py (v0.22.1).
        prompted_legs=("key_value", "schema"),
        table_format="html",
        leg_notes="geometry = layout-block boxes; markdown is markdownify over "
                  "Surya's block HTML (Surya emits HTML only); extraction "
                  "prompts are outside the model's four trained prompts",
        leg_prompts={
            # No extraction prompt documented (surya/inference/prompts.py
            # lists layout/block/table_rec/high_accuracy_bbox) -> generic asks.
        },
    ),
    "chandra_ocr_2": EngineSpec(
        name="chandra_ocr_2", kind="modal", engine_type="ocr_model",
        released="2026-03",  # HF first commit 2026-03-16
        runner="runners.modal_runner:ModalRunner",
        default_limits=_MODAL_STARTER,
        cost_per_page=0.004397,  # default-pass mean, corpus run 20261130T193241Z
        cost_notes="Modal A10 GPU-seconds at active concurrency 4; "
                   "three-document audit only; larger-corpus cost unmeasured",
        modal_app="ocr-bench-chandra-ocr-2", modal_class="ChandraOCR2Inference",
        modal_app_file="modal_apps/chandra_ocr_2_app.py",
        # Eight tagged items per call, four internal workers after the fit probe.
        gpu_type="A100-80GB", batch_size=96,
        model_size="5.30B params, 10.59 GB BF16 (HF safetensors @af93b47d, checked 2026-10-19)",
        default=False,
        accepts_task=True,
        native_legs=("text", "markdown", "tables", "geometry"),
        # Native conversion uses the official manager. Extraction uses the same
        # server/preprocessing directly because the manager drops response_format.
        prompted_legs=("key_value", "schema"),
        table_format="html",
        leg_notes="geometry = ocr_layout block boxes; image/figure descriptions "
                  "kept separately and excluded from geometry; extraction sends "
                  "response_format directly to vLLM",
        leg_prompts={
            # Chandra documents only ocr_layout/ocr (chandra/prompts.py) ->
            # generic extraction prompts from evaluation/legs.py.
        },
    ),
    "mineru_4_standard": EngineSpec(
        name="mineru_4_standard", kind="modal", engine_type="ocr_model",
        released="2026-05",  # HF first commit 2026-05-20
        runner="runners.modal_runner:ModalRunner",
        default_limits=_MODAL_STARTER,
        cost_per_page=0.000368,  # default-pass mean, corpus run 20261130T193241Z
        cost_notes="unmeasured; Modal A10 fit probe, whole Standard pipeline "
                   "(Torch small models + vLLM VLM) on one GPU; L40S next",
        modal_app="ocr-bench-mineru-4-standard", modal_class="MinerU4StandardInference",
        modal_app_file="modal_apps/mineru_4_standard_app.py",
        gpu_type="A10", batch_size=24,
        model_size="1.2B VLM (MinerU2.5-Pro-2605-1.2B) + small layout models",
        default=False,
        # A different pipeline from the `mineru` row (MinerU2.5-2509-1.2B via
        # mineru-vl-utils two_step_extract): mineru 4.0.10, tier=standard,
        # PP-DocLayoutV2 layout + MinerU2.5-Pro-2605-1.2B recognition + the
        # PP-OCRv6/formula small models, all pinned by revision in the app.
        # Licence: MinerU code is under the custom "MinerU Open Source
        # License" (Apache-2.0 plus a commercial threshold and an attribution
        # duty); weights are Apache-2.0.
        accepts_task=False,
        # raw_text is FULL-mode Markdown (keeps header/footer/page_number,
        # which the DEFAULT view drops); tables from table_body HTML;
        # geometry from MiddleJson block bbox+content (block granularity).
        native_legs=("text", "markdown", "tables", "geometry"),
        table_format="html",
        leg_notes="fixed pipeline (tier=standard), no caller prompt; geometry "
                  "is block-level; charts/images are analysed only in the "
                  "Advanced tier, not here",
        leg_prompts={
            # No caller prompts. Region prompts ("\nText Recognition:",
            # "\nTable Recognition:", "\nFormula Recognition:") are internal
            # to mineru-vl-utils 2.0.5 DEFAULT_PROMPTS.
        },
    ),
    "teleocr": EngineSpec(
        name="teleocr", kind="modal", engine_type="ocr_model",
        released="2026-08",  # HF first commit 2026-08-14
        runner="runners.modal_runner:ModalRunner",
        default_limits=_MODAL_STARTER,
        cost_per_page=0.001387,  # default-pass mean, corpus run 20261130T193241Z
        cost_notes="unmeasured; Modal A10 probe (then L4, L40S); one 1.2B VLM "
                   "does both layout and crop recognition",
        modal_app="ocr-bench-teleocr", modal_class="TeleOCRInference",
        modal_app_file="modal_apps/teleocr_app.py",
        gpu_type="A10", batch_size=24,
        model_size="1.2B (model card)",
        default=False,
        # The official pipeline: the VLM is asked "\nAnalyze the image
        # layout." on a 1036x1036 render, then each region crop gets a fixed
        # per-type prompt (text/table/equation/code/seal/chart) and OTSL
        # tables are converted to HTML. There is no whole-document
        # caller-prompt route, so no extraction legs.
        accepts_task=False,
        native_legs=("text", "markdown", "tables", "geometry"),
        table_format="html",
        leg_notes="fixed layout->crop pipeline (LAYOUT_MODE=Detection, "
                  "vllm-async-engine); no caller prompt; geometry is "
                  "block-level layout regions (model 0-1000 boxes / 1000)",
        leg_prompts={
            # No caller prompts. Layout and per-type crop prompts are internal:
            # github.com/caipeng328/TeleOCR@1e71f4fe
            # TeleOCR/vlm_utils/TeleOCR_client.py LAYOUT_PROMPTS/DEFAULT_PROMPTS.
        },
    ),
    "rapidocr": EngineSpec(
        name="rapidocr", kind="modal", engine_type="pipeline",
        released="2026-07",  # pinned rapidocr 3.9.2 PyPI 2026-07-21 (PP-OCRv6 small ONNX)
        runner="runners.modal_runner:ModalRunner",
        default_limits=_MODAL_STARTER,
        cost_per_page=0.000140,  # default-pass mean, corpus run 20261130T193241Z
        cost_notes="unmeasured; Modal CPU container (4 cores + 8 GiB) per "
                   "occupied second — not a GPU rate",
        modal_app="ocr-bench-rapidocr", modal_class="RapidOCRInference",
        modal_app_file="modal_apps/rapidocr_app.py",
        # "CPU" is a real rate in modal_apps/_shared.py, not a GPU. It runs on
        # Modal rather than this machine because no model inference runs
        # locally in this project.
        gpu_type="CPU", batch_size=24,
        default=False,
        # Native word results (CTC column positions inside each detected line)
        # -> "words" when every line has them, else line boxes -> text_regions.
        native_legs=("text", "geometry"),
        leg_notes="detection+recognition toolkit: flat lines, no markdown or "
                  "table structure, no prompt",
    ),
    "ovisocr2": EngineSpec(
        name="ovisocr2", kind="modal", engine_type="ocr_model",
        released="2026-07",  # HF first commit 2026-07-13
        runner="runners.modal_runner:ModalRunner",
        default_limits=_MODAL_STARTER,
        cost_per_page=0.000513,  # default-pass mean, corpus run 20261130T193241Z
        cost_notes="unmeasured; Modal A10 GPU-seconds from one batched "
                   "LLM.generate per call",
        modal_app="ocr-bench-ovisocr2", modal_class="OvisOCR2Inference",
        modal_app_file="modal_apps/ovisocr2_app.py",
        gpu_type="A10", batch_size=96,
        model_size="0.8B (model card)",
        default=False,
        # The app forwards a caller prompt through the general Qwen3.5 chat
        # template (chat_template.jinja @ 1fc9221b). The authors claim no
        # instruction following beyond the card's one OCR prompt, so the
        # extraction legs are measured as candidates — whatever they score.
        accepts_task=True,
        # The card's single conversion prompt (the app default) yields
        # Markdown with HTML tables: text/markdown/tables from one pass.
        native_legs=("text", "markdown", "tables"),
        # No documented extraction prompt: the generic leg asks are sent.
        # No geometry: neither the card nor the report (arxiv 2607.13639)
        # documents text grounding; its <img> bbox tags locate figures only.
        # (The leg matrix lists geometry as a prompted candidate — that would
        # be an invented ask, so it is not declared.)
        prompted_legs=("key_value", "schema"),
        table_format="html",
        # UNVERIFIED which render this model fills better; GLM needed the
        # instance template. Compare on the first schema probe.
        schema_render="json_schema",
        leg_notes="0.8B page-to-Markdown model with one documented prompt; "
                  "extraction legs use the generic asks through the Qwen3.5 "
                  "chat template; img-tag boxes locate figures, not text",
        leg_prompts={
            # None: the conversion prompt is the app's default, copied
            # verbatim from huggingface.co/ATH-MaaS/OvisOCR2 (README @
            # 1fc9221b); the card documents no other prompt.
        },
    ),
    "lighton_ocr_2": EngineSpec(
        name="lighton_ocr_2", kind="modal", engine_type="ocr_model",
        released="2026-01",  # HF first commit 2026-01-16
        runner="runners.modal_runner:ModalRunner",
        default_limits=_MODAL_STARTER,
        cost_per_page=0.000522,  # default-pass mean, corpus run 20261130T193241Z
        cost_notes="unmeasured; Modal A10 GPU-seconds, vLLM server, 16 active "
                   "requests",
        modal_app="ocr-bench-lighton-ocr-2", modal_class="LightOnOCR2Inference",
        modal_app_file="modal_apps/lighton_ocr_2_app.py",
        gpu_type="A10", batch_size=96,
        model_size="~1B params, ~2 GB BF16 (model card)",
        default=False,
        # Image-only by design ("OCR without task prompts at inference time",
        # arxiv 2601.14251); the app raises on any prompt rather than
        # ignoring it.
        accepts_task=False,
        native_legs=("text", "markdown", "tables"),
        table_format="html",  # paper: HTML targets for tables
        leg_notes="image-only OCR model: no prompt route, so no key_value/"
                  "schema; the bbox variants box embedded images only, so no "
                  "geometry",
    ),
    "indra_ocr": EngineSpec(
        name="indra_ocr", kind="modal", engine_type="pipeline",
        released="2026-11",  # pinned v1.2.0 PyPI 2026-11-24
        runner="runners.modal_runner:ModalRunner",
        default_limits=_MODAL_STARTER,
        cost_per_page=0.000037,  # default-pass mean, corpus run 20261130T193241Z
        cost_notes="unmeasured; Modal CPU container (cpu=4.0, memory=8192) at "
                   "the _shared.py CPU rate; vendor reports 3.77 pages/s on 4 "
                   "cores with math on (github.com/datalab-to/indra README, "
                   "2026-11-29)",
        modal_app="ocr-bench-indra-ocr", modal_class="IndraOCRInference",
        modal_app_file="modal_apps/indra_ocr_app.py",
        gpu_type="CPU", batch_size=24,
        model_size="~114 MB of ONNX models with math: line det, script router, "
                   "4 CTC recognizers, layout/order, table structure, math "
                   "readers (HF repo @b49cce01)",
        default=False,
        # Fixed CPU pipeline (Datalab's open engine, indra-ocr==1.2.0, weights
        # modified OpenRAIL-M): no prompt interface, so key_value/schema are
        # not applicable. Geometry is word boxes from load(words=True); the
        # markdown view keeps page furniture (furniture=True, the vendor's own
        # benchmark setting).
        accepts_task=False,
        native_legs=("text", "markdown", "tables", "geometry"),
        table_format="html",
        leg_notes="CPU ONNX pipeline: no prompt or schema interface; geometry "
                  "is word boxes (x from character positions, y the line's); "
                  "headers/footers kept",
    ),
    "ocria_nano_1": EngineSpec(
        name="ocria_nano_1", kind="modal", engine_type="pipeline",
        released="2026-11",  # HF first commit 2026-11-03, tag v1.0.0
        runner="runners.modal_runner:ModalRunner",
        default_limits=_MODAL_STARTER,
        cost_per_page=0.000048,  # default-pass mean, corpus run 20261130T193241Z
        cost_notes="unmeasured; Modal CPU container (cpu=4.0, memory=8192) at "
                   "the _shared.py CPU rate; vendor reports 426 ms/page on one "
                   "core (OCRia-nano-1 technical report, 2026-11-29)",
        modal_app="ocr-bench-ocria-nano", modal_class="OCRiaNanoInference",
        modal_app_file="modal_apps/ocria_nano_app.py",
        gpu_type="CPU", batch_size=24,
        model_size="8.1M params across det/router/4 CTC recognizers/LayoutNet "
                   "ONNX models, ~60-75 MB with runtime (vendor report)",
        default=False,
        # Fixed CPU pipeline (LlamaIndex's LiteParse + OCRia-nano-1; weights
        # under a modified OpenRAIL license that explicitly permits publishing
        # benchmark results). liteparse==2.21.4 sha256-pins every model file of
        # OCRia-nano v1.0.0. No prompt interface -> no key_value/schema.
        # LiteParse converts images to a one-page PDF internally (250 dpi,
        # 150 dpi assumed for images without DPI metadata - the documented
        # default path); word boxes from emit_word_boxes feed geometry.
        accepts_task=False,
        native_legs=("text", "markdown", "tables", "geometry"),
        table_format="markdown",
        leg_notes="CPU ONNX pipeline in LiteParse: no prompt or schema "
                  "interface; geometry is per-word sub-boxes; tables are "
                  "Markdown pipes (HTML when cells span); headers/footers kept",
    ),
    "ovisocr3": EngineSpec(
        name="ovisocr3", kind="modal", engine_type="ocr_model",
        released="2026-10",  # HF first commit 2026-10-21
        runner="runners.modal_runner:ModalRunner",
        default_limits=_MODAL_STARTER,
        cost_per_page=0.000559,  # default-pass mean, corpus run 20261130T193241Z
        cost_notes="unmeasured; analog: ovisocr2 (same 0.8B Qwen3.5 base, same "
                   "card settings, A10) measured ~$0.0008 default / ~$0.0012 "
                   "key_value / ~$0.0017 schema per page",
        modal_app="ocr-bench-ovisocr3", modal_class="OvisOCR3Inference",
        modal_app_file="modal_apps/ovisocr3_app.py",
        gpu_type="A10", batch_size=96,
        model_size="853M params, ~1.7 GB BF16 (Qwen3.5-0.8B base; HF "
                   "@5b252386)",
        default=False,
        # A NEW engine beside ovisocr2, never a swap: v3 adds documented KIE
        # routes v2 does not have. Conversion is the card's document_markdown
        # prompt (the app's default pass, with the card's postprocessing).
        accepts_task=True,
        native_legs=("text", "markdown", "tables"),
        prompted_legs=("key_value", "schema"),
        table_format="html",
        # The card's schema mode takes "an example of the desired JSON output,
        # not a formal JSON Schema"; empty strings are the placeholders -
        # exactly what instance_template renders (GLM-OCR precedent).
        schema_render="instance_template",
        leg_prompts={
            # Verbatim prompts/kie_open.txt and prompts/kie_schema.txt
            # @5b252386 (the repo ships its task prompts as files; the app
            # verifies the snapshot copies at startup and refuses on drift).
            # {schema_json} is spelled {schema}, the harness's substitution
            # token; the harness indents the example by 2 where the card's
            # snippet uses compact JSON - a formatting difference only.
            "key_value": (
                "Extract all key-value pairs from the image and return them "
                "as a JSON object. Keep the values exactly as shown, use "
                "empty strings for empty values, and use arrays for repeated "
                "values. Output JSON only."
            ),
            "schema": (
                "Extract the information from the image using exactly this "
                "JSON schema:\n{schema}\nKeep the values exactly as shown "
                "and use empty strings for missing values. Output JSON only."
            ),
        },
        leg_notes="0.8B OCR specialist with documented untargeted key-value "
                  "and schema-template routes; the card's contract returns "
                  "empty strings for blanks and arrays for repeated labels, "
                  "scored as emitted",
    ),
    "lighton_ocr_3_0_8b": EngineSpec(
        name="lighton_ocr_3_0_8b", kind="modal", engine_type="ocr_model",
        released="2026-10",  # HF first commit 2026-10-07
        runner="runners.modal_runner:ModalRunner",
        default_limits=_MODAL_STARTER,
        cost_per_page=0.000351,  # default-pass mean, corpus run 20261130T193241Z
        cost_notes="unmeasured; analogs lighton_ocr_2 ($0.000614) and "
                   "ovisocr2 ($0.000785) default-pass means on A10",
        modal_app="ocr-bench-lighton-ocr-3-0-8b",
        modal_class="LightOnOCR3_0_8BInference",
        modal_app_file="modal_apps/lighton_ocr_3_0_8b_app.py",
        gpu_type="A10", batch_size=96,
        model_size="853M params, 1.71 GB BF16 (Qwen3.5 architecture; HF "
                   "safetensors @36d86369)",
        default=False,
        # The successor line beside lighton_ocr_2, never a swap: v3 adds a
        # prompt route (v2's app raises on any prompt). Conversion stays the
        # image-only transcription; tables are HTML as in v2.
        accepts_task=True,
        native_legs=("text", "markdown", "tables"),
        prompted_legs=("geometry", "key_value", "schema"),
        table_format="html",
        # Card README @36d86369 "Prompt Modes" + lightonocr/grounding.py
        # @36755d46: the literal text "grounding" switches on layout-block
        # markers ![label](x1,y1,x2,y2), coordinates 0-1000 -> block-level
        # geometry (layout_block), markup not JSON.
        leg_prompts={"geometry": "grounding"},
        non_json_legs=("geometry",),
        leg_notes="v3 prompt route: geometry via the card's grounding mode "
                  "(block boxes); key_value/schema run the generic asks, "
                  "which the card calls out of distribution - they score "
                  "what they score",
    ),
    "lighton_ocr_3_4b": EngineSpec(
        name="lighton_ocr_3_4b", kind="modal", engine_type="ocr_model",
        released="2026-10",  # HF first commit 2026-10-06, same release as 0.8B
        runner="runners.modal_runner:ModalRunner",
        default_limits=_MODAL_STARTER,
        cost_per_page=0.000881,  # default-pass mean, corpus run 20261130T193241Z
        cost_notes="probe-batch mean (2 items, 2026-11-30 sweep): A100-80GB "
                   "$0.0049/item 7.1s beat L40S $0.0070 12.8s and A10 $0.0060 "
                   "19.6s; real runs compute exact GPU-seconds",
        modal_app="ocr-bench-lighton-ocr-3-4b",
        modal_class="LightOnOCR3_4BInference",
        modal_app_file="modal_apps/lighton_ocr_3_4b_app.py",
        gpu_type="A100-80GB", batch_size=96,
        model_size="4.54B params, 9.08 GB BF16 (Qwen3.5 architecture; HF "
                   "safetensors @b71010f0)",
        default=False,
        # Same contract and app code as lighton_ocr_3_0_8b (one family, two
        # sizes - the pair measures the size/price/latency ladder); only the
        # checkpoint, GPU and memory arithmetic differ.
        accepts_task=True,
        native_legs=("text", "markdown", "tables"),
        prompted_legs=("geometry", "key_value", "schema"),
        table_format="html",
        leg_prompts={"geometry": "grounding"},
        non_json_legs=("geometry",),
        leg_notes="v3 prompt route: geometry via the card's grounding mode "
                  "(block boxes); key_value/schema run the generic asks, "
                  "which the card calls out of distribution - they score "
                  "what they score",
    ),
    "nuextract3": EngineSpec(
        name="nuextract3", kind="modal", engine_type="ocr_model",
        released="2026-04",  # HF first commit 2026-04-29
        runner="runners.modal_runner:ModalRunner",
        default_limits=_MODAL_STARTER,
        cost_per_page=0.001621,  # default-pass mean, corpus run 20261130T193241Z
        cost_notes="probe-batch mean (4 items, 2026-11-30 sweep): L40S "
                   "$0.0035/item 6.4s vs A10 $0.0031 10.1s and A100-80GB "
                   "$0.0037 5.4s; L40S chosen for latency at near-A10 cost",
        modal_app="ocr-bench-nuextract3", modal_class="NuExtract3Inference",
        modal_app_file="modal_apps/nuextract3_app.py",
        gpu_type="L40S", batch_size=96,
        model_size="4.54B params, 9.08 GB BF16 + 0.24 GB MTP draft (Qwen3.5 "
                   "architecture; HF safetensors @c99dc8f5)",
        default=False,
        # Extraction-tuned multimodal 4B (Apache-2.0). It has NO free-prompt
        # channel: the chat template wraps user text inside document markers
        # and the model reads it as page content, so the app refuses free
        # text. Conversion = the card's markdown mode (image-only request);
        # schema = the card's structured mode, where the app converts the
        # document's JSON Schema into the typed-leaf template with the pinned
        # vendor SDK (numind==0.4.5) and sends it via chat_template_kwargs.
        # schema_render stays json_schema: the harness hands the schema over
        # and the app owns the documented conversion. Known, documented gap:
        # the template format drops the schema's field descriptions (38/65
        # corpus schemas carry them); card-verbatim template-only is the
        # scored configuration.
        accepts_task=True,
        native_legs=("text", "markdown", "tables"),
        prompted_legs=("schema",),
        table_format="html",
        leg_prompts={"schema": "__nuextract_template__"},
        leg_notes="no free-prompt channel (user text is transcribed as page "
                  "content): key_value has no recipe without supplying keys, "
                  "geometry has no coordinate output - both not applicable; "
                  "schema via the card's template contract (typed leaves: "
                  "dates normalise to ISO-8601, scored as emitted). The "
                  "template language cannot express multi-type unions: the "
                  "SDK's documented degradation omits those branches (441 of "
                  "3,316 corpus fields across 37/65 schemas, measured "
                  "2026-11-30), which are never asked and score as missing",
    ),
    "apple_vision": EngineSpec(
        name="apple_vision", kind="local", engine_type="pipeline",
        runner="runners.apple_vision_runner:AppleVisionRunner",
        default_limits=_LOCAL,
        cost_notes="on-device Apple Vision (Neural Engine), no API charge. "
                   "OPT-IN: it is local inference on this Mac",
        default=False,
        # VNRecognizeTextRequest lines plus per-word boxes from
        # boundingBox(for: wordRange) -> "words".
        native_legs=("text", "geometry"),
        leg_notes="lines + word boxes only; RecognizeDocumentsRequest (tables) "
                  "needs macOS 26, this host is 15.6",
    ),
}

# Derived views — import these instead of re-declaring engine lists anywhere.
DEFAULT_ENGINES: list[str] = [n for n, s in ENGINES.items() if s.default]
MODAL_ENGINE_NAMES: frozenset[str] = frozenset(
    n for n, s in ENGINES.items() if s.kind == "modal"
)
LOCAL_CPU_ENGINES: frozenset[str] = frozenset(
    n for n, s in ENGINES.items() if s.kind == "local"
)


def engines_for_leg(leg: str, engines: list[str] | None = None) -> list[str]:
    """Engine names eligible for `leg`, in registry order."""
    names = engines if engines is not None else list(ENGINES)
    return [n for n in names if n in ENGINES and ENGINES[n].answers(leg)]


def build_runner(engine: str):
    """Instantiate the runner for an engine name (lazy imports, so a missing
    optional dependency only breaks the engine that needs it)."""
    spec = ENGINES.get(engine)
    if spec is None:
        raise ValueError(f"Unknown engine: '{engine}'. Known: {', '.join(ENGINES)}")
    module_name, _, class_name = spec.runner.partition(":")
    cls = getattr(importlib.import_module(module_name), class_name)
    if spec.kind == "modal":
        return cls(engine)
    return cls()
