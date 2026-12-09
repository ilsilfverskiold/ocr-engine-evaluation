# Engine configuration and pricing

Configuration and cost assumptions for the benchmark results in the
[README](../README.md). [Scoring rules](scoring-design.md).

## Engine versions and provenance

| Engine ID | Recorded model/version | Configuration |
| --- | --- | --- |
| `apple_vision` | `VNRecognizeTextRequest` revision 3, accurate level, `en-US`, language correction on; macOS 15.6.0 (24G84) | On-device Apple Vision, local; text and word geometry only |
| `chandra_ocr_2` | `datalab-to/chandra-ocr-2@af93b47dba1b`; `chandra-ocr==0.2.0`; `vllm==0.17.0` | Modal A100-80GB; `ocr_layout` conversion through the package's inference manager; direct constrained requests for key_value and schema |
| `claude_sonnet_4_6` | `claude-sonnet-4-6` | Anthropic API; default text transcription; dedicated Markdown/tables/schema/KV and pixel-frame geometry |
| `deepseek_ocr` | `deepseek-ai/DeepSeek-OCR` (v1); source pin `9f30c71f441d` | vLLM, Modal A100-80GB |
| `deepseek_ocr_2` | `deepseek-ai/DeepSeek-OCR-2@aaa02f381194`; `vllm==0.21.0` | Modal A10; 1024 px base view plus up to six 768 px crops |
| `docling` | `docling==2.118.1` (recorded in every reply; local re-conversion 2026-10-17) | Standard pipeline: Heron layout + TableFormer Accurate + RapidOCR/PP-OCRv6 |
| `dots_mocr` | `dots-studio/dots.mocr@e539fbb52280`; `vllm==0.21.0` | Modal A10 |
| `extend_parse_2_5` | `parse_performance@2.5.0`; schema through `extraction_performance@4.11.0`; API version `2026-02-09` (saved with every call) | Extend hosted Parse/Extract APIs |
| `gemini_flash` | `gemini-3.1-flash-lite` | Google API; dedicated Markdown/table, schema/KV and geometry passes |
| `glm_ocr` | `zai-org/GLM-OCR`; source pin `ca5d8b3e287e` | vLLM, Modal A10 |
| `google_form_parser` | `pretrained-form-parser-v2.0-2022-11-10` (processor version saved with every call) | Google Document AI Form Parser, `us` location; one call feeds text, tables, key_value and geometry; no supplied-schema interface |
| `gpt_6_luna_low` | `gpt-6-luna`, reasoning effort low; no dated snapshot exists, the returned model id is saved with each call | OpenAI API; default text transcription; dedicated Markdown/tables/schema/KV and geometry passes |
| `indra_ocr` | `datalab-to/indra-ocr@b49cce01a91d`; `indra-ocr==1.2.0`; `onnxruntime==1.31.1` | Modal CPU container (4 cores, 8 GiB), 4 threads |
| `lighton_ocr_2` | `lightonai/LightOnOCR-2-1B@c97bd377f044`; `vllm==0.22.1` | Modal A10; image-only request |
| `lighton_ocr_3_0_8b` | `lightonai/LightOnOCR-3-0.8B@36d863692532`; `vllm==0.30.0` | Modal A10; thinking off |
| `lighton_ocr_3_4b` | `lightonai/LightOnOCR-3-4B@b71010f095dc`; `vllm==0.30.0` | Modal A100-80GB; thinking off |
| `llamaparse` | v1 Balanced / Parse with LLM, August 10 run (dated release unconfirmed); schema `openai-gpt-4-1` | Hosted Parse/Extract APIs; recovered client packages `llama-cloud-services==0.6.94`, `llama-cloud==0.1.46` |
| `llamaparse_granular` | LlamaParse `latest`, `output_options.granular_bboxes=[word, line]`, cost_effective tier, run 2026-10-20 (17 pages, 8.6 s/page) | Hosted Parse API; geometry only |
| `marker` | `marker-pdf==1.8.2` | Modal A100-80GB; 11 conversion workers; separate OCR geometry pass |
| `mineru` | `MinerU2.5-2509-1.2B`; source pin `1aa090b41282` | vLLM native batch, Modal A100-80GB |
| `mineru_4_standard` | `opendatalab/MinerU2.5-Pro-2605-1.2B@bff20d4ae2bf`; `mineru==4.0.10`, Standard tier; small models `opendatalab/MinerU-4_models_torch@2b3afb86f4d2`; `vllm==0.21.0` | Modal A10; native async batch |
| `mineru_pipeline` | `mineru[pipeline]==2.5.4`; Torch `2.6.0+cu124`; weights `ed6b654c018d` | DocLayout-YOLO + PP-OCR + UniMERNet/table models, Modal T4; geometry only |
| `mistral_ocr_4_1` | `mistral-ocr-4-1` pinned for key_value and schema (replies record it); conversion `mistral-ocr-latest`, 4.1 by dated alias resolution | Mistral OCR/Annotations API |
| `nanonets_ocr_3` | `nanonets-ocr-3`, unpinned; the API returns no version | Nanonets hosted API; conversion, key_value and schema as separate requests |
| `nuextract3` | `numind/NuExtract3@c99dc8f5641b`; `vllm==0.21.0`; `numind==0.4.5` | Modal L40S; thinking off, temperature 0 |
| `ocria_nano_1` | `llamaindex/OCRia-nano-1@v1.0.0` (`11f092be2428`); `liteparse==2.21.4` | Modal CPU container (4 cores, 8 GiB), 4 workers |
| `opendoc` | `topdu/unirec_0_1b_onnx@e8f55f72013d` + `topdu/PP_DoclayoutV2_onnx@4de0e57bf2a3`; `openocr-python==0.1.5`; `onnxruntime==1.24.1` | Modal CPU container (4 cores, 8 GiB), FP32 |
| `ovisocr2` | `ATH-MaaS/OvisOCR2@1fc9221b7823`; `vllm==0.22.1` | Modal A10; offline batched generation, thinking off, temperature 0 |
| `ovisocr3` | `ATH-MaaS/OvisOCR3@5b252386ba61`; `vllm==0.22.1` | Modal A10; offline batched generation, thinking off, temperature 0 |
| `paddleocr_ppocrv5` | PP-OCRv5 server det `ca867c89` / rec `b26c3587`; PaddleOCR `3.7.0`; Paddle GPU `3.2.1` | Modal A10; geometry only |
| `paddleocr_vl` | `PaddleOCR-VL@7fa00a8c55b7`, pipeline v1 | Layout + vLLM recognition, Modal A100-80GB |
| `paddleocr_vl_1_6` | `PaddlePaddle/PaddleOCR-VL-1.6@c5630abae1d9`, pipeline v1.6; layout `PP-DocLayoutV3@241f8bdfc77a`; `paddleocr==3.7.0`, `paddlex==3.7.2`, `vllm==0.21.0` | Layout + vLLM recognition, Modal A10 |
| `qwen3_vl` | `Qwen/Qwen3-VL-8B-Instruct`; source pin `0c351dd01ed8` | vLLM, Modal A100-80GB |
| `rapidocr` | `rapidocr==3.9.2`; PP-OCRv6 small det `090f04abcd9d` / rec `6f327246b503`, mobile cls `e47acedf6632`; `onnxruntime==1.30.0` | Modal CPU container (4 cores, 8 GiB); text and word geometry only |
| `surya_ocr_2` | `datalab-to/surya-ocr-2@3b3d4cdf88d6`; `surya-ocr==0.22.1`; `vllm==0.20.1` | Modal A10; full-page `RecognitionPredictor` for conversion, prompt override for key_value and schema |
| `teleocr` | `XingChen-AGI/TeleOCR@e92585356c0d`; pipeline code `TeleOCR@1e71f4fe792d`; `vllm==0.11.0` | Modal A10; one model for layout detection and crop recognition |
| `tesseract` | `5.5.2` | Local CPU |
| `textract_structured` | `AnalyzeDocumentModelVersion: 1.0` | AWS FORMS/TABLES; provider-reported version; no supplied-schema interface |
| `textract_text` | `DetectDocumentTextModelVersion: 1.0` | AWS text/word detection; provider-reported version |

### Version certainty

- **Mistral:** the 93 conversion replies (2026-08-10) record only the alias
  `mistral-ocr-latest`. Per the vendor's
  [changelog](https://docs.mistral.ai/getting-started/changelog), the alias
  pointed to OCR 4.0 from 2026-06-23 and to OCR 4.1 from 2026-07-16, so those
  calls ran on 4.1. The key_value and schema annotation replies (collected
  2026-10-19) explicitly identify `mistral-ocr-4-1`, which the runner pins on
  every pass. The earlier 4.0 schema replies were replaced, not mixed in.
- **Docling:** every reply records `docling==2.118.1`; the model weights are
  the ones that package version resolves. Dependencies: docling-core 2.91.0,
  docling-ibm-models 3.13.3, docling-parse 7.11.0, RapidOCR 3.9.2. The pipeline
  uses Heron layout, TableFormer Accurate and Torch RapidOCR with PP-OCRv6
  detection/recognition and a PP-OCRv2 orientation classifier.
- **LlamaParse:** the configured v1 default is Parse with LLM / Balanced. Its
  hosted parser release and underlying model are unrecorded; the saved replies
  (page items, layout and job metadata) name no parser version. Client SDK
  versions do not identify them. Schema extraction separately records GPT-4.1.
- **Open models:** every Modal app has passed its `MODEL_REVISION` to the
  model loader since the first commit (2026-08-11); the strings saved with calls
  before 2026-10-13 omit the hash, so a call does not verify it on its own.
  Hugging Face commit history, checked 2026-10-19: the pinned commit was the
  repository head on every collection date for MinerU (head since 2026-04-09),
  DeepSeek-OCR (since 2025-11-04), Qwen3-VL (since 2025-10-15) and PaddleOCR-VL
  (2026-08-08; recorded per call). GLM-OCR's pin was head from 2026-05-19 until
  2026-09-11, when `config.json`, `tokenizer_config.json` and a new
  `processor_config.json` changed with no weight change; the 100 GLM calls of
  2026-10-06/07 postdate that and rely on the deployment passing the pin.
  PaddleOCR-VL's layout model is fetched by the `paddleocr` pipeline at container
  start without a pin and is saved as `layout=unknown`. Full pins are in
  [the Modal apps](../modal_apps).
- **Marker:** `marker-pdf==1.8.2` resolves `surya-ocr` to 0.14.6 or 0.14.7 at
  image build (not recorded); both ship the same date-stamped checkpoints
  (detection 2025_05_07, recognition 2025_05_16, layout, table and OCR-error
  2025_02_18), so the weights are determined.
- **Hosted LLMs:** `gemini-3.1-flash-lite` is Google's stable model code with no
  dated variant published, and every reply's `model_version` echoes it;
  `claude-sonnet-4-6` is the complete Anthropic model ID with no dated snapshot,
  and every reply echoes it.
- **Tesseract:** 5.5.2 is the binary; the `eng` traineddata variant is not
  recorded.
- **Engines added after 2026-10-13:** every Modal call saves the pinned
  Hugging Face commit and the package versions in its model string, as listed
  above. Extend and Google Form Parser save their service versions with every
  call. `gpt-6-luna` has no dated snapshot and `nanonets-ocr-3` returns no
  version, so those two are identified by model name and collection date
  (2026-11-30) only.

Sonnet and Gemini use separate dedicated requests for Markdown (92 pages each)
and tables (42 pages each). Exact prompts and provider settings are saved with
each call. Dependency ranges in `requirements.txt` are not a frozen reproduction
environment, so installation alone does not reproduce the listed versions.

## Pricing audit

Rates checked October 13, 2026; rates for the engines added later checked
November 29–30, 2026. These are usage estimates, not reconciled invoices.
All 7,001 successful inference records of the published run
`20261201T102824Z` match the applicable token, page or GPU-time formula
(rechecked 2026-12-09); its 10 failed calls are excluded from the comparison.

| Service | Rate used | Source |
| --- | --- | --- |
| Sonnet 4.6 | $3 / million input tokens + $15 / million output tokens | [Anthropic](https://platform.claude.com/docs/en/about-claude/pricing) |
| Gemini 3.1 Flash-Lite | $0.25 / million input tokens + $1.50 / million output and thinking tokens | [Google](https://ai.google.dev/gemini-api/docs/pricing#gemini-3.1-flash-lite) |
| Mistral OCR | $4 / 1,000 conversion pages; $5 / 1,000 annotated pages | [Mistral](https://docs.mistral.ai/models/ocr-4-1) |
| LlamaParse v1 Parse with LLM | 3 credits/page × $1.25 / 1,000 credits = $0.00375/page | [LlamaIndex](https://developers.llamaindex.ai/llamaparse/general/pricing/) |
| LlamaParse granular boxes (`llamaparse_granular`) | same 3 credits/page = $0.00375/page; no extra credits listed for `granular_bboxes` |  [LlamaIndex](https://developers.llamaindex.ai/llamaparse/general/pricing/) |
| LlamaExtract v1 Multimodal | 20 credits = $0.025/page; cached extract-only can be 14 credits = $0.0175; `cite_sources` lists no extra credits | [LlamaIndex](https://developers.llamaindex.ai/llamaparse/general/pricing/) |
| Textract text | $0.0015/page for the first million monthly pages | [AWS](https://aws.amazon.com/textract/pricing/) |
| Textract TABLES + FORMS | $0.015 + $0.05 = $0.065/page for the first million; OCR included | [AWS](https://aws.amazon.com/textract/pricing/) |
| GPT-6 Luna | $0.10 / million input tokens + $0.50 / million output tokens including reasoning (Standard, up to 272K context) | [OpenAI](https://developers.openai.com/api/docs/pricing) |
| Extend Parse 2.5 | $0.01/page for `parse_performance` 2.5.0; schema extraction $0.04/page (3 credits plus its own parse) | [Extend](https://docs.extend.ai) (how credits work) |
| Google Form Parser | $30 / 1,000 pages for the first million monthly pages; one call covers text, tables, key_value and geometry | [Google](https://cloud.google.com/document-ai/pricing) |
| Nanonets OCR 3 | $0.01/page per request (1 credit/page, $1 = 100 credits) | List rate as published on the vendor's Docstrange pricing page on 2026-11-29; the API returns no per-request charge |
| Modal A100-80GB / L40S / A10 / T4 | $0.000694 / $0.000542 / $0.000306 / $0.000164 per GPU-second | [Modal](https://modal.com/pricing) |
| Modal CPU container (4 cores, 8 GiB) | $0.00007016 per second: 4 × $0.0000131 per core-second + 8 × $0.00000222 per GiB-second | [Modal](https://modal.com/pricing) |
| Local Docling / Tesseract / Apple Vision | Unpriced; machine and electricity costs not measured | Local execution |

API costs use saved tokens or the selected service's page rate. Textract rates
are verified for US East; the calls do not record region, so the estimate must
be checked for other regions. LlamaIndex credit discounts/cache charges are not
captured in the saved responses. Free credits, taxes, subscriptions, storage,
failed calls and retries are excluded.

### Scaling cost

Multiply unrounded mean cost/page by page count for the same document mix and
configuration. Count unique inference passes, not score rows: shared conversion
costs once, while separate Markdown/table/schema/KV/geometry requests cost extra.
Evaluation judges are separate from production OCR cost.

Modal uses processing-only batch seconds divided by attempted pages. The four
CPU-container engines (`indra_ocr`, `ocria_nano_1`, `opendoc`, `rapidocr`) are
priced at the requested CPU and memory rate, not a GPU rate.
**Startup/shutdown is excluded from the per-page multiplier.** For a complete
hosting estimate, add actual session overhead once per container session plus
CPU/RAM charges. Those resources were not measured, so GPU costs are not a full
hosting bill. [Modal billing](https://modal.com/pricing).

The benchmark uses standard API calls. Async batch pricing offers 50% discounts
for [Sonnet](https://platform.claude.com/docs/en/about-claude/pricing#batch-processing),
[Gemini](https://ai.google.dev/gemini-api/docs/pricing#gemini-3.1-flash-lite) and
[Mistral OCR](https://docs.mistral.ai/resources/cookbooks/mistral-ocr-batch_ocr).
Concurrency alone does not earn this discount. The README projections do not
apply it. Textract's US rates after the first million monthly pages are $0.0006
for text and $0.05 for Forms + Tables. [Volume pricing](https://aws.amazon.com/textract/pricing/).

### Scaling latency

Multiply unrounded mean seconds/page by page count. The README uses the same
82 text-scored pages per engine; geometry-only configurations use 17 pages.
API/local projections assume sequential calls. GPU projections assume one warm
container at measured batch throughput. Startup/shutdown is excluded.
Parallelism, rate limits and document mix change elapsed time; these projections
are not measured production completion times. Durations round to minutes below
one day and hours above it.

### Scaling latency in parallel

Hosted APIs and Modal accept many pages at once, up to an account limit. The
README's parallel column and the viewer's best-per-leg panel use each
provider's default limit for a standard paid account with no increase
requested, declared as `default_limits` in `engines.py` (checked 2026-11-02; engines
added later checked 2026-11-29 to 2026-12-02):

| Engine | Default limit | Basis |
| --- | --- | --- |
| `textract_text` | 25 requests per second | AWS default quota for DetectDocumentText, US East (N. Virginia). [Quotas](https://docs.aws.amazon.com/general/latest/gr/textract.html) |
| `textract_structured` | 10 requests per second | AWS default quota for AnalyzeDocument, US East (N. Virginia). [Quotas](https://docs.aws.amazon.com/general/latest/gr/textract.html) |
| `claude_sonnet_4_6` | 1,000 requests, 2M input tokens and 400k output tokens per minute | Anthropic Start tier, Sonnet 4.x. [Rate limits](https://platform.claude.com/docs/en/api/rate-limits) |
| `llamaparse`, `llamaparse_granular` | 5 parse and 5 extract jobs at once | LlamaCloud Starter plan. [Pricing](https://www.llamaindex.ai/pricing) |
| `gpt_6_luna_low` | 5,000 requests and 2M tokens (input and output combined) per minute | OpenAI Build tier, Standard. [Model page](https://developers.openai.com/api/docs/models/gpt-6-luna) |
| `extend_parse_2_5` | 80 files per minute; 60 documents in flight | Extend Pay As You Go. [Rate limits](https://docs.extend.ai/general/rate-limits) |
| Modal engines | 10 GPUs at once, one per container; the four CPU-container engines are projected at the same 10 containers | Modal Starter plan. [Pricing](https://modal.com/pricing) |
| `google_form_parser` | Estimate: 120 requests per minute | Document AI shows each project's online-processing quota only in the console; 120 per minute is the commonly documented default. [Quotas](https://cloud.google.com/document-ai/quotas) |
| `nanonets_ocr_3` | Estimate: 4 jobs at once | No paid-tier limit is published; the vendor's own [benchmark harness](https://github.com/NanoNets/idp-leaderboard-benchmarks) runs 4 workers |
| `gemini_flash` | Estimate: 4,000 requests and 4M input tokens per minute, 150,000 requests per day | Google shows each project's limits only in [AI Studio](https://ai.google.dev/gemini-api/docs/rate-limits). Tier 1 values for Gemini 3.1 Flash-Lite from an undated [third-party table](https://www.scriptbyai.com/gemini-api-rate-limits/); Tier 1 needs only a linked billing account |
| `mistral_ocr_4_1` | Estimate: 1 request per second | Mistral publishes no default; accounts start on the lowest limits and prepaying credits does not raise them ([help center](https://help.mistral.ai/en/articles/698531-why-am-i-hitting-api-rate-limits-and-how-do-i-increase-them)). A third-party guide reports 5 requests per second, which would cut its time to a fifth |
| `tesseract`, `docling`, `apple_vision` | Your CPU cores | Local; not estimated |

Pages per second is the tightest of these: the request rate; each
token-per-minute limit divided by the engine's mean tokens per page for that
pass, as recorded in the inference ledger; or the jobs or GPUs at once divided
by seconds per page. Time is pages divided by that rate; a daily request cap
binds only once the pages exceed one day's allowance, and then sets the time.
Cost does not change. Check your own limits in each provider's console; the
estimates in particular can be well off.

- Anthropic's Start tier also caps spend at $500 a month, about 33,000 Sonnet
  text pages. Larger volumes need the Build or Scale tier, whose rate limits
  are higher.
- Textract's limits are lower outside US East and US West (Oregon): 5 requests
  per second in Europe (Ireland) and 1 in most other regions. Its asynchronous
  operations allow more.
- Every limit can be raised on request; Modal's Team plan allows 50 GPUs.
- Ramp-up, retries and Modal container startup are excluded.
## New Modal engine audit — 2026-10-18

This section and the three after it record the three-page integration audits
of 2026-10-18, made before these engines ran on the full corpus. They describe
the integrations as they were then; the published results are in the
[README](../README.md). The audit run folders, audit data files and the audit
viewer named below were working material and are not part of this repository.

Three existing pages were used for each new Modal engine: `sroie_001` (receipt),
`fintab_000` (financial table), and `funsd_003` (form). Every advertised leg was
requested. Baseline engines and Mistral were excluded. Full prompts, raw replies,
parsed views, errors, and timing remain in `results/ocr_outputs/<run>/`.
The audit data (`results/engine_expansion_modal_audit.json`) identifies the selected
run and call file for every result, including unsuccessful earlier attempts.

These are small integration samples, not general throughput or quality estimates.
An item below is a **document/pass pair**, so a three-document extraction engine
has more than three items. Seconds are the sum of measured container batches;
deployment, cold startup, queueing, and shutdown are excluded. GPU compilation
and warmup took several minutes for some apps.

| Engine | Items | Batch seconds | Processing inside the app |
|---|---:|---:|---|
| PaddleOCR-VL 1.6 | 3 | 3.10 | Pipeline batching and crop recognition |
| OpenDoc | 3 | 63.44 | Sequential CPU pages; concurrent crop recognition |
| DeepSeek-OCR-2 | 12 | 77.43 | Four concurrent vLLM requests |
| Dots.mOCR | 9 | 60.57 | Four concurrent vLLM requests |
| Surya OCR 2 | 9 | 429.93 | Surya client pool, concurrency eight; repeated schema generations |
| Chandra OCR 2 | 9 | 275.09 | Four concurrent vLLM requests; batches of eight and one |
| MinerU 4 Standard | 3 | 3.35 | Concurrent parses feeding the shared VLM scheduler |
| TeleOCR | 3 | 9.87 | Concurrent page/crop work feeding vLLM |
| RapidOCR | 3 | 4.24 | Sequential CPU pages |
| OvisOCR2 | 9 | 111.23 | One native vLLM generation batch |
| LightOn OCR 2 | 3 | 9.06 | Concurrent requests, configured limit sixteen |

Chandra's original single-worker run took 399.80 seconds for the same nine items.
Four workers reduced that to 275.09 seconds (31.2%). Logs confirmed four active
requests; long schema generation still dominated elapsed time. Output lengths
can vary with batch composition, so this is one observed comparison.

### Integration corrections

- OpenDoc's Markdown writer now retains headers, footers, page numbers and other
  labels that its default writer filters. Plain text and Markdown remain separate
  complete views of the returned content.
- MinerU's slim runtime disables the FlashInfer sampler, which attempted to
  compile CUDA code without `nvcc` and prevented startup.
- DeepSeek budgets output tokens against the actual task prompt and worst-case
  visual tokens. Its OCR repetition mask is disabled for JSON-constrained
  extraction: repeated schema fields otherwise conflicted with the grammar and
  caused server errors. All three schema replies validate after these fixes.
- Surya pins compatible Transformers and xgrammar versions. Its tokenizer could
  not load under the resolver-selected Transformers 4.57.6. Its server context
  now accommodates the full-page output budget plus image tokens; extraction
  also budgets the actual prompt. HTTP validation occurs before output clamping.
- Chandra uses four internal workers. Its official client does not forward
  `response_format`; the initial runs record that limitation. The extraction
  retest uses the same server and image preprocessing with a direct constrained
  request and preserves the provider's finish reason.
- Deployment smoke checks now reject error replies, blank text, wrong result
  counts, and invalid batch timings.

### Output checks and limits

The saved outputs were inspected against the pages and passed through the actual
leg scorers with `use_judge=False`. Native HTML tables are preferred over their
Markdown exports, avoiding duplicate predictions. Returned geometry is used at
its real granularity: block boxes are not expanded into invented word boxes.
RapidOCR supplies word geometry; most layout pipelines supply blocks. Batch
timing and amortized costs are checked against the inference records.

Successful API calls do not establish correct extraction. In the initial sweep,
DeepSeek's receipt KV answer reaches its token limit, Ovis has truncated/invalid
extraction outputs, and Chandra's schema replies are malformed or do not match
the supplied schema. Retest results below distinguish these historical failures
from current behavior.
Native recognition errors also remain: OpenDoc misses content and shifts some
financial-table cells; LightOn and Surya lose some note-column relationships.
These model outputs are preserved and scored, not repaired to match references.
KV results with unresolved key reviews remain provisional without a judge.

Offline validation: 64 tests and 50 subtests passed. These cover registry/pass
routing, tagged batches, costs, output adapters, prompt budgets, failure handling,
and saved examples of truncated, malformed and wrong-schema answers. Passing
these tests establishes failure detection, not model accuracy.

### Inspecting and checking the saved attempts

The audit viewer included collected responses
as well as scored results. Choose an engine, page and leg, then use **Saved
attempt** to compare calls. Prompts, requested constraints, actual generation
metadata, raw replies and parsed scorer inputs remain inspectable. Missing or
pending scores are distinct from ineligible legs. Response checks flag errors,
empty replies, token-limit stops, suspected truncation, invalid/duplicate-key
JSON, wrong schemas and constraints the client did not apply. Format checks do
not establish that values are correct.

The three-page runs were scored with `--score RUN_ID --skip-judge`, using retained
outputs without new inference or judge requests. Unresolved KV reviews remain
pending. Repeatable acceptance checks use:

```sh
python scripts/audit_outputs.py --runs RUN_ID --engines ENGINE_ID
python scripts/audit_outputs.py --runs RUN_ID --engines ENGINE_ID --min-score 0.95
```

The first command exits nonzero for response failures. The second additionally
requires applicable saved leg scores to meet the selected threshold; missing
and pending scores fail that gate. The threshold is an audit target, not a claim
of full-page correctness. Original responses are never repaired to pass it.

Apple Vision's initial `nilError` occurred under the execution sandbox. Run
`20261018T090205Z` completed all three pages outside that sandbox; text and word
geometry were scored. The runner now preserves helper error payloads and stderr
in failed call records. Recognition mistakes still appear in the scorer verdicts.

### Extraction retests

These use the same three pages and generic, answer-free extraction prompts.
Each row covers six calls (KV and schema on three pages). The schema percentages
are the deterministic scorer's field accuracy, in receipt / financial / form
order. They do not certify unscored content.

| Engine | Latest extraction run | Response-check failures | Schema scores |
|---|---|---:|---|
| DeepSeek-OCR-2 | `20261018T091013Z` | 2 / 6: truncated receipt KV; duplicate financial KV key | 0% / 25.8% / 2.6% |
| Chandra OCR 2 | `20261018T091013Z` | 2 / 6: duplicate keys in receipt and form KV | 87.1% / 0% / 21.1% |
| Surya OCR 2 | `20261018T090548Z` | 0 / 6; content accuracy still fails | 3.2% / 25.8% / 36.8% |
| OvisOCR2 | `20261018T091401Z` | 1 / 6: receipt schema still truncates | 0% / 11.3% / 31.6% |

Chandra now applies the supplied schema and preserves the full completion and
finish reason. Surya and Ovis use the **engine-level** xgrammar whitespace setting;
their pinned vLLM backends ignore the similarly named per-request field. Surya's
three schema replies now finish and validate. Ovis improved from five response
failures to one, but returns empty or irrelevant KV objects and poor schema
values. None of these four extraction routes meets the 0.95 audit target on
all three pages. Native conversion results remain separately scored and visible.
The stricter duplicate-key check also flags Dots.mOCR's receipt KV answer
(`20261018T082035Z`), which repeats `label`; ordinary JSON parsing silently
kept only the final value. This is retained as a failure, not treated as valid
extraction because it can be parsed.

The intermediate retest `20261018T090548Z` includes a DeepSeek request-validation
mistake and a Chandra tokenizer import from the wrong environment. Both are
fixed in `20261018T091013Z`; the failed attempts remain in the viewer. Chandra
counts prompts using the tokenizer in its server environment once per batch.
The later cleanup removes ignored per-request flags without changing decoding.

## New API engine preflight — 2026-10-18

Google Document AI, Mathpix, and Datalab were audited without credentials or paid
inference. Mistral was already tested and was excluded. This is adapter and
request-planning validation, not evidence of provider accuracy or live readiness.

| Engine | Three-document plan | Verified offline / corrected |
|---|---|---|
| Google Document AI | 3 OCR calls, each feeding text and geometry | Real installed SDK request/response types; regional endpoint; OCR processor/version selection; token anchors and boxes; premium options off; embedded document errors retained; per-page cost no longer multiplied by page count twice |
| Mathpix | 3 layout calls + 3 word-geometry calls | Multipart authentication/options; mutually exclusive layout/word settings; original pixels and EXIF handling; upload limits; errors retain provider replies; missing dimensions/word data and unresolved rotation explicitly fail geometry; text/structure scoring prefers the provider's HTML rendering over unsupported MMD LaTeX, retaining both exports |
| Datalab | 3 Convert calls + 3 schema Extract calls | Endpoint/form/schema contract; whole-request cost rounding; downloaded content takes precedence over empty status defaults; poll timeouts retry without resubmission; accepted job IDs survive failures; partial results remain visible and are flagged; duplicate-key/non-JSON extraction stays invalid; explicitly requested `_score`/`_meta` fields are preserved |

The real benchmark dry run loaded `sroie_001`, `fintab_000`, and `funsd_003`
with references for all six legs and planned exactly 15 calls. Unsupported legs
remain excluded: none of these three has schema-free KV extraction, and Datalab
geometry remains unadvertised pending inspection of hosted JSON on real pages.
The plan is reproducible without keys:

```sh
python run_benchmark.py --dry-run --engines mathpix,datalab_ocr --docs sroie_001,fintab_000,funsd_003 --skip-judge
```

The request contracts were checked against [Datalab's published OpenAPI schema](https://www.datalab.to/openapi.json)
and [Mathpix's image API reference](https://docs.mathpix.com/reference/post-v3-text).
Authenticated HTTP requests do not follow redirects; signed Datalab downloads
receive no API key. Provider errors retain their bodies for audit, with unknown
billing explicitly marked. Failed requests are not claimed to be free.

The [environment example](../.env.example) now lists the new credentials.
Google Document AI uses Application Default Credentials plus project, location,
and an Enterprise Document OCR processor; the Gemini `GOOGLE_API_KEY` is not its
credential. Mathpix needs both application ID and key; Datalab needs its API key.

Remaining live checks: provider authentication/permissions, actual returned
versions and costs, HTML/MMD completeness (including equations), hosted Datalab
JSON layout, and visual alignment of Google/Mathpix boxes. Mathpix still refuses
unverified rotated geometry and images exceeding its limit after lossless
re-encoding. If Mathpix omits HTML, the saved result explicitly records its MMD
fallback; that case needs inspection before treating structure scores as final.
No mock replies were added to the results viewer as real engine outputs.

Validation after these corrections: **81 tests and 61 subtests passed**, including
17 new API preflight tests; `git diff --check` passed.

## DeepSeek-OCR 2 diagnosis — 2026-10-18

The current evidence points to different capabilities by task, rather than a
remaining image-upload or preprocessing error. Earlier context-budget and
JSON/ngram integration mistakes were real and were corrected before this probe.
The corrected model still fails full-schema/KV extraction on these pages.

Saved v1 outputs (`reconciled_outputs`) and v2 outputs (`20261018T083910Z`) were
rescored with the same current scorers and references, without paid judge calls.
These are arithmetic means over **three pages only**, not a new corpus-wide
comparison. The historical v1 captures do not identify an exact checkpoint
revision, and this was not a controlled comparison of backends/hardware.

| Metric | Saved v1 | v2 |
|---|---:|---:|
| Text token coverage | 73.8% | 87.0% |
| Character error rate (lower is better) | 36.1% | 22.1% |
| Markdown structure | 81.6% | 75.7% |
| Table cell value score | 67.2% | 58.8% |
| Located reference units | 9.9% | 12.1% |

V2 improves text coverage on all three pages: receipt 58.9% → 79.0%, financial
table 92.4% → 97.1%, form 70.1% → 84.7%. The table result is mixed: financial
table improves 55.4% → 71.4%, while receipt and form regress. The receipt's
grounding answer emits disconnected text regions instead of its main item table;
that structure is absent in the raw model output, not lost by our parser.
The financial page has one whole-table bounding box, so its zero word-location
score does not mean it failed to read the page. No synthetic word boxes are added.

Integration checks against the [author's implementation](https://github.com/deepseek-ai/DeepSeek-OCR-2)
and [supported vLLM recipe](https://docs.vllm.ai/projects/recipes/en/latest/DeepSeek/DeepSeek-OCR-2.html):
the native chat template renders the documented image/prompt sequence; the
1024 global view and 768 crop configuration agree; the author and vLLM crop
functions produce identical pixels on all three inputs (2×3 crops); and all six
saved native OCR/grounding calls finish with EOS, below their output budgets.
The author single-image ngram setting is 20/90, which our native calls use.
This checks the integration path, not numerical equivalence of every GPU kernel.

### Live extraction controls

Nine requests were sent in **one batch**, on the same three images, to the
existing deployed v2 app. No baseline inference was rerun. Batch GPU time was
7.50 seconds, excluding cold startup. The requests and full app replies are in
`results/deepseek_diagnostic/20261018T094010Z/`.

- **Six full extraction prompts without JSON enforcement:** all emitted EOS as
  their first output token, yielding empty answers. The images and prompt token
  counts match the constrained requests. Removing JSON also restores the OCR
  ngram guard, but its implementation does not alter logits before 20 output
  tokens, so it cannot explain these immediate stops.
- **Three one-field schemas with JSON enforcement:** all pass format checks;
  only one returns the correct value. Merchant is `null` instead of
  `PERNIAGAAN ZHENG HUI`; the financial value is `"type"` instead of `"6,840"`;
  the form's PRE-SELL narrative is correct. Expected values were read only
  after inference and were not included in requests.

The diagnostic audit (`diagnostic_audit.json` in that folder)
records each verdict. The native comparison (`native_comparison.json`)
contains scorer details and hashes of the original call files. These diagnostic
variants do not replace benchmark attempts or reduce the standard schema.

Interpretation: constrained JSON prevents the model from stopping immediately
but cannot supply the missing extraction ability. Reducing schema size is also
insufficient on two of three probes. The published v2 work focuses on its visual
encoder while retaining the decoder architecture and continuing its training;
it does not establish reliable arbitrary JSON extraction
([paper, sections 3.3–4.2](https://arxiv.org/html/2601.20552v1)). Keep extraction
as explicitly experimental, preserve failures, and assess native OCR separately.

## Failure causes and efficiency audit — 2026-10-18

This audit covers all 16 new engine integrations. All 11 Modal engines processed the same receipt, financial table and form individually and in a three-page batch. Final focused run `20261018T112217Z` completed 12 requests across OpenDoc, TeleOCR, Paddle conversion and Paddle spotting, producing 36 leg scores. Apple Vision received a three-page language-correction control. Google Document AI, Mathpix and Datalab remain offline-only until credentials are available. Mistral OCR 4.1 key_value and schema were collected in the main benchmark on 2026-10-19 (published run `20261019T125445Z`). Exact new-runner Mistral captures were not found in the checked worktrees; older 4.0 annotation results are not proof of the 4.1 annotation route.

The answer is mixed: earlier runtime/request defects were ours; some extraction failures are prompt-sensitive; several OCR-specialized models still fail the requested extraction despite valid requests. Native output omissions and benchmark/reference artifacts also contribute. A completed HTTP request or valid JSON is not evidence of factual correctness.

### Findings by engine

| Engine / primary source | Classification and evidence |
|---|---|
| [paddleocr_vl_1_6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6) | The old geometry route exposed only layout blocks despite a documented spotting task. This was an integration choice now corrected. Conversion still omits form header/date pieces. Per-region finish reasons remain unavailable through Paddle result objects. 3-page full-page Spotting: control completed in 11.87698 warm seconds; 78/75/78 native line regions. Geometry coverage .925/.3983/.1207; line diagnostic .95/1/1. Distinguish line location from word location. Separate paid inference pass; not free reuse of native conversion. |
| [opendoc](https://github.com/Topdu/OpenOCR/blob/main/docs/opendoc.md) | Form: missing recipient/PRE-SELL layout regions plus lower-table numeric repetition reaching 2048 tokens without EOS. Upstream table cleanup makes the incomplete table almost blank. New observer exposes original crop output, token counts, EOS and caught crop errors. 3 pages x default / no merging / threshold 0.3 / max_length 4096. No merging is unchanged. Threshold 0.3 recovers recipient only. 4096 hits the finite decoder position table on the looping form; rejected. Default 2048 retained. |
| [deepseek_ocr_2](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2) | Earlier context and ngram/JSON conflicts were ours and fixed. Native preprocessing matches author crops pixel-for-pixel on these pages. Native v2 text improved versus saved v1, but structure is mixed. Unconstrained extraction stops immediately; small schemas and template controls remain unreliable. Arbitrary extraction is outside the two documented OCR prompts. |
| [dots_mocr](https://github.com/studio-dots-ai/dots.mocr/blob/main/dots_mocr/utils/prompts.py) | Official layout prompt and general-QA system route are used. Removing JSON constraints gives layout/metadata rather than the requested extraction. Two of three single-field values are exact; Merchant includes extra address data. Empty-instance prompting improves mean schema accuracy but regresses the receipt: a useful integration finding, not a reliable extractor yet. |
| [surya_ocr_2](https://huggingface.co/datalab-to/surya-ocr-2) | Official full-page RecognitionPredictor/native client is used. The backend forwards prompt overrides, but arbitrary extraction is outside the four trained prompts. Without constraints it returns layout/HTML; all three constrained one-field values are wrong. Empty-instance prompting does not resolve this. Native table/word relations and block granularity remain limited. |
| [chandra_ocr_2](https://huggingface.co/datalab-to/chandra-ocr-2) | Empty-template financial schema improved but form loops on tabs. Compact xgrammar stalled with four requests waiting and none generating; after 650.44 warm seconds it was stopped, yielding one receipt and five failures. The setting was rejected; default decoding restored and redeployed. Native manager and direct extraction constraints use the official preprocessing/server. Extraction remains unreliable. |
| [mineru_4_standard](https://pypi.org/project/mineru/4.0.10/) | Sparrow absent at native structured-output boundary; full rendering already retains furniture. No evidence that rerunning a whole page with a generic Markdown prompt is appropriate. Stop reasons are not exposed by ParseResult; exact detector-versus-recognizer source remains unresolved.  |
| [teleocr](https://github.com/caipeng328/TeleOCR/blob/1e71f4fe792d12bbb86d2671c5ed6f3a1499b27d/TeleOCR/vlm_utils/TeleOCR_client.py) | Confirmed adapter loss: recognized Page1 of 3 Pages and 82253245 omitted by upstream Markdown renderer; fixed export. Submission-date area is labelled image in raw blocks and skipped by native recognizer, a separate model/layout failure.  |
| [rapidocr](https://github.com/RapidAI/RapidOCR) | Official CPU ONNX det/cls/rec pipeline is used. Word boxes are native recognition alignment, not synthesized from layout blocks. Remaining form OCR errors and missed rotated identifier persist with identical outputs in single and batch tests. Pages are sequential; recognition crops are internally batched. |
| [ovisocr2](https://huggingface.co/ATH-MaaS/OvisOCR2) | Native prompt, chat template, processor bounds, vLLM version and list generate match the author recipe. Without constraints extraction prompts yield ordinary OCR. Even one-field schemas loop or return wrong values; empty-instance prompting remains unreliable. Compact grammar prevents formatting-only loops, not repeated content inside strings. Native OCR remains useful. |
| [lighton_ocr_2](https://huggingface.co/lightonai/LightOnOCR-2-1B) | Image-only native request, processor 1540px bound and generation settings match the model card. Native calls stop normally below the 4096 output cap. Financial notes/column associations remain imperfect in emitted structure. This checkpoint provides no text geometry or arbitrary extraction route; those legs are not advertised. |
| [apple_vision](https://developer.apple.com/documentation/vision/vnrecognizetextrequest) | nilError is reproducible inside the sandbox; real requests succeed outside it. Accurate recognition, EXIF orientation and bottom-left to top-left word coordinates are handled. Disabling language correction did not improve these pages (slightly worse on receipt/form). Remaining recognition errors are not explained by that setting. $0 means no API fee, not zero hardware cost. |
| [mathpix](https://docs.mathpix.com/reference/post-v3-text) | Prior fixes separate layout and word requests, use native HTML for structure, retain MMD/provider replies and reject unresolved rotated geometry. Real SDK-independent request contracts are checked offline. No live calls; row-tier charge is an estimate and the separate geometry request incurs another charge. |
| [datalab_ocr](https://www.datalab.to/openapi.json) | Prior fixes correct polling/download merges, preserve partial errors and actual charge, avoid job resubmission, validate strict JSON and round total request cost before per-page allocation. Convert and Extract are separate jobs, with caching disabled for timing. No live calls; prefer returned final_cost_cents to list-price estimates. |

### Controlled extraction experiments

For Chandra, Surya, Ovis and Dots, the first control reused each page's complete KV/schema prompt without constrained decoding (six requests per engine), plus three one-field schemas. All 24 unconstrained replies failed the requested extraction format. Exact one-field answers were Chandra 1/3, Surya 0/3, Ovis 0/3 and Dots 2/3; Dots' merchant value also included its address block. These are diagnostic fields, not an accuracy estimate for the full task. The earlier DeepSeek control was 1/3 exact single-field answers and six immediate empty EOS replies without constraints.

A second control kept the full output constraint and fields, replacing only the JSON Schema representation in the instruction with an empty example object. No answer values were supplied. Scores below use the same current full-schema references; no best result was selected per page.

| Engine | Previous full-schema mean | Empty-template mean | Empty-template receipt / financial / form |
|---|---|---|
| deepseek_ocr_2 | 9.5% | 16.1% | 14.5% / 25.8% / 7.9% |
| dots_mocr | 58.3% | 74.1% | 77.4% / 100.0% / 44.7% |
| chandra_ocr_2 | 36.0% | 58.6% | 87.1% / 88.7% / 0.0% |
| surya_ocr_2 | 22.0% | 21.4% | 1.6% / 25.8% / 36.8% |
| ovisocr2 | 14.3% | 11.2% | 0.0% / 25.8% / 7.9% |

The template helps Dots overall but regresses the receipt. It helps Chandra's financial page substantially, while its form runs out of tokens emitting tabs. Neither prompt is established as a reliable general solution, so production prompt defaults were not changed from this small test. Surya and Ovis remain poor extractors; DeepSeek improves slightly but remains poor.

The compact-xgrammar experiment did not solve Chandra reliably: one receipt completed, then the server stalled with four requests waiting and none generating. It was stopped after 650.44 seconds of measured warm batch time; five requests failed. The setting was rejected and default decoding was restored and redeployed. Original replies and failed-call cost estimates are retained. This does not establish a reliable schema extractor.

| Chandra after compact JSON | Original prompt | Empty template |
|---|---|---|
| sroie_001 | 87.1%; checks_passed | 0.0%; failed |
| fintab_000 | 0.0%; failed | 0.0%; failed |
| funsd_003 | 0.0%; failed | 0.0%; failed |

### Native batching and measurement boundaries

Each row compares six page executions in four invocations: three individual one-page invocations versus one invocation containing those same three pages. Apps are limited to one container each; engines ran concurrently with each other. Timers start inside ready containers and include their active preprocessing/pipeline/postprocessing. This is one small paired trial, not a p95, saturation study, GPU-optimality result, or proof of exact single/batch output equivalence.

| Engine | Singles total occupied s | Three-page batch s | Occupied-time ratio | Identical raw-text pages | Estimated active cost/page |
|---|---:|---:|---:|---:|---:|
| paddleocr_vl_1_6 | 5.55 | 2.78 | 2.00× | 2/3 | $0.000283 |
| opendoc | 38.22 | 37.88 | 1.01× | 3/3 | $0.000886 |
| deepseek_ocr_2 | 11.87 | 7.36 | 1.61× | 2/3 | $0.000545 |
| dots_mocr | 61.34 | 27.07 | 2.27× | 2/3 | $0.002003 |
| surya_ocr_2 | 41.64 | 22.17 | 1.88× | 2/3 | $0.001641 |
| chandra_ocr_2 | 102.24 | 43.37 | 2.36× | 3/3 | $0.004424 |
| mineru_4_standard | 6.51 | 2.90 | 2.25× | 3/3 | $0.000296 |
| teleocr | 17.98 | 7.86 | 2.29× | 2/3 | $0.000801 |
| rapidocr | 4.10 | 3.99 | 1.03× | 3/3 | $0.000093 |
| ovisocr2 | 12.50 | 5.16 | 2.42× | 2/3 | $0.000526 |
| lighton_ocr_2 | 17.83 | 9.05 | 1.97× | 1/3 | $0.000923 |

The CPU apps process pages sequentially (OpenDoc parallelizes crops; RapidOCR batches recognition crops), so larger page batches mainly amortize transport. The GPU apps use native list/queued pipeline batching or concurrent requests into one vLLM scheduler. Some receipt outputs differ between individual and batched execution, including small regressions for DeepSeek and Surya and improvements for Paddle/TeleOCR. Full text/structure/geometry scores for both sides are saved; the speed ratios are not claims of quality equivalence.

Rates were rechecked against [Modal pricing](https://modal.com/pricing) on 2026-10-18 and match our constants. GPU rows above are **GPU-only active inference estimates**. CPU rows are **requested CPU/RAM allocation floors**; Modal charges the greater of requested and actual CPU/memory usage. Startup, residual idle capacity and usage not returned after failures are not included. These figures are not total bill amounts or directly comparable whole-container costs.

Measurement corrections now in the runner and reporter:

- Client batch completion latency and warm batch wall time now differ from G/N amortized compute.
- Original per-item app replies are preserved; previously gpu_seconds was overwritten with G/N.
- Failed physical batches are included in measured cost per runtime-successful item. Unknown costs stay unknown; format/accuracy success is separate.
- Actual resource type is used; nonfinite timers/costs are rejected; startup is counted once per batch.
- Physical pass items, unique pages, prompt count and equal cost allocation are distinct; mixed-pass cost is not measured native-only cost.
- Historical G/N no longer enters request-latency rankings. Throughput is not calculated as reciprocal overlapping request latency.
- GPU-only inference estimates and CPU/RAM allocation floors are labeled. Actual CPU/RAM use, startup, idle, retries without replies and invoice adjustments are not fully metered.

The actual benchmark harness was exercised after the corrections on RapidOCR (`20261018T100802Z`), then scored without a paid judge. Three saved inference records pass the batch-cost audit. Per-item amortized time was 1.69 seconds, the warm batch took 5.08 seconds, and observed client completion time is retained separately. New client latency includes queue/startup/network; warm batch time is the app method interval. Older latency aliases are retained in files for reproducibility but are no longer ranked as request latency.

Native-only batches above provide a clearer native cost estimate than the earlier all-leg batches: equally allocating a long schema request across other OCR passes is not measurement of each leg's independent cost. No inference is billed again merely because several scoring legs consume its saved response.

For example, Chandra reported 172.2 seconds of startup in the native trial, in addition to its measured calls. MinerU declares 8 CPU cores and 32 GiB RAM, adding at least $0.00017584/second to its $0.000306/second A10 rate; TeleOCR declares 8 cores and 16 GiB, adding at least $0.00014032/second. These mandatory resource floors alone show why GPU-only prices cannot be published as full serving cost.

### Scoring and reference limitations

- On funsd_003 the human dataset text concatenates annotations in scrambled order; CER/WER therefore penalize correct reading order.
- Token coverage is whitespace-sensitive: reference 104/ 22 versus printed/output 104/22; $ 7.00 versus $7.00; split PRE-SELL and STYLE.XLS. These are benchmark token-boundary discrepancies, not missing printed text.
- Layout-block geometry is evaluated against much smaller reference units. Low word-location coverage does not by itself prove coordinate conversion is broken. The separate block diagnostics and overlays are the evidence.
- KV semantic mapping can remain pending without paid judging. Missing/pending decisions are not accuracy passes. A universal 95% gate is not a diagnosis of every discrepancy.
- No references or historical scores were silently rewritten during this audit.

Apple's correction-off text coverage was receipt 80.6% versus 81.5% with correction, financial 98.1% unchanged, and form 79.6% versus 80.3%. The experiment does not justify changing the current setting.

### Evidence, regression checks and remaining uncertainty

- Complete experiment plans, raw replies, scores and reproduction scripts: `results/expansion_diagnostic/20261018T095432Z/`; machine-readable audit: `results/engine_expansion_modal_audit.json`.
- Audit viewer: select an engine and page, then expand **Failure and efficiency audit · controlled experiments**. Original benchmark attempts remain separately selectable.
- Offline regression tests cover failed-call accounting, actual resource overrides, nonfinite measurements, raw-response preservation, historical latency exclusion and provider per-page cost units, in addition to prior engine/JSON/schema contract tests.
- The saved-output acceptance gate still fails incorrect, truncated, malformed, or unscored/pending outputs. It does not turn OCR-specialized checkpoints into dependable extractors. Exact accuracy and cost per accepted result require representative references and a declared acceptance policy.
- No model weights, image resolution, or native task were silently changed to improve benchmark scores. No judge calls or new unkeyed API calls were made.
- The first diagnostic launcher mistakenly selected JSON references instead of images and included two older non-default engines. It was stopped; `20261018T094944Z/INVALID_PROBE.json` excludes those results from quality/speed conclusions. Its incurred startup/compute is diagnostic overhead, with canceled calls not fully metered.

Remaining uncertainty: three pages cannot establish production reliability or optimal concurrency/GPU choice; CPU/RAM/idle accounting still needs Modal usage data; pipeline-internal stop reasons remain unavailable in Paddle/MinerU; OpenDoc now exposes crop stops/errors; unkeyed providers need live runs; Mistral annotation billing needs invoice reconciliation. Native pipeline omissions are confirmed at their raw-output boundary, but this audit does not claim to distinguish every upstream detector, recognizer and kernel failure.
