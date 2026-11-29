from __future__ import annotations

import base64
import os
from pathlib import Path

from runners.base import OCRResult, OCRRunner, OCRTask, provider_payload, sent_record

# Standard tier, prompts <= 272K tokens, USD per token
# (developers.openai.com/api/docs/pricing, read 2026-11-29). Output includes
# reasoning tokens. Cached input is billed at the cached rate; any cache-write
# surcharge is not modelled here - the saved usage object is the audit trail.
PRICING = {
    "gpt-6.2-sol": {"input": 2.00 / 1e6, "cached": 0.10 / 1e6, "output": 10.00 / 1e6},
    "gpt-6-luna": {"input": 0.10 / 1e6, "cached": 0.01 / 1e6, "output": 0.50 / 1e6},
}
# max_output_tokens includes reasoning tokens; OpenAI recommends reserving
# >= 25,000 for reasoning models and ParseBench used 32,768.
MAX_OUTPUT_TOKENS = 32768


class OpenAIResponsesRunner(OCRRunner):
    """GPT-6.x via the Responses API, wired like the Gemini/Claude baselines:
    native text from the built-in transcription prompt, every other leg
    prompted with the generic ask.

    Decided at build time, before any reply was seen:
    - No dated snapshot exists for GPT-6.x ids, and OpenAI has changed GPT-6
      vision behaviour in place (changelog 2026-09-25). The id the API
      reports is persisted per call; a change mid-run is drift.
    - No temperature/top_p: GPT-6.2 rejects them; omitted for both models.
    - Reasoning effort "low" is sent explicitly (luna defaults to medium).
    - key_value/schema use json_object mode with the schema in the prompt:
      strict json_schema requires additionalProperties:false everywhere and
      cannot express a flat label->value object with model-chosen labels,
      and none of the corpus schemas pass strict mode unchanged - rewriting
      them would change what this engine is asked versus the others.
    - geometry sends the generic prompt with no JSON mode (non_json_legs):
      json_object returns an object while the leg asks for a top-level
      array; a wrapper key the parser does not accept scores zero.
    - detail "auto": for this family the vision guide documents auto as full
      resolution (no sizing-table entry exists for these ids; "original" is
      unverified for them). Every corpus page is under the 30,000-patch cap.
    """

    supports_pdf = False
    accepts_task = True

    # Same transcription ask as the Claude baseline's built-in prompt.
    _PROMPT = (
        "Transcribe ALL text visible in this document image exactly as it appears. "
        "Preserve structure, tables (as markdown), reading order, and special characters. "
        "Do not add commentary, summaries, or corrections. Output only the transcribed text."
    )

    def __init__(self, model: str, effort: str = "low") -> None:
        import openai
        # max_retries=0: the harness owns retries (one per failed call,
        # better attempt kept), as for the Claude runner.
        self._client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"],
                                     max_retries=0)
        self._model = model
        self._effort = effort

    def run(self, document_path: Path, task: OCRTask | None = None) -> OCRResult:
        t0 = self._timer()
        raw = document_path.read_bytes()
        mime = ("image/jpeg" if document_path.suffix.lower() in (".jpg", ".jpeg")
                else "image/png")
        b64 = base64.standard_b64encode(raw).decode()
        prompt = task.prompt if task else self._PROMPT
        wants_json = bool(task and task.wants_json)

        kwargs: dict = {}
        if wants_json:
            kwargs["text"] = {"format": {"type": "json_object"}}
        response = self._client.responses.create(
            model=self._model,
            input=[{
                "role": "user",
                "content": [
                    {"type": "input_image",
                     "image_url": f"data:{mime};base64,{b64}",
                     "detail": "auto"},
                    {"type": "input_text", "text": prompt},
                ],
            }],
            reasoning={"effort": self._effort},
            max_output_tokens=MAX_OUTPUT_TOKENS,
            **kwargs,
        )
        elapsed = self._elapsed(t0)

        text = getattr(response, "output_text", "") or ""
        usage = getattr(response, "usage", None)
        input_tokens = getattr(usage, "input_tokens", 0) or 0
        output_tokens = getattr(usage, "output_tokens", 0) or 0
        details = getattr(usage, "input_tokens_details", None)
        cached_tokens = getattr(details, "cached_tokens", 0) or 0
        out_details = getattr(usage, "output_tokens_details", None)
        reasoning_tokens = getattr(out_details, "reasoning_tokens", 0) or 0
        rates = PRICING[self._model]
        cost = ((input_tokens - cached_tokens) * rates["input"]
                + cached_tokens * rates["cached"]
                + output_tokens * rates["output"])

        status = getattr(response, "status", None)
        incomplete = getattr(response, "incomplete_details", None)
        return OCRResult(
            engine_name=self.name,
            document_path=str(document_path),
            raw_text=text,
            structured_output={},
            latency_seconds=elapsed,
            cost_per_page=cost,
            page_count=1,
            model_version=f"{self._model} effort={self._effort} (no dated "
                          f"snapshot exists; returned id recorded per call)",
            metadata={
                "prompt_used": prompt,
                "sent": sent_record(
                    prompt,
                    "task prompt" if task else "runner built-in prompt (_PROMPT)",
                    "JSON mode (json_object; schema stays in the prompt - strict "
                    "json_schema cannot express the ask)" if wants_json
                    else "free text"),
                # The id the API actually served: the only version signal
                # OpenAI provides for GPT-6.x. A change mid-run is drift.
                "returned_model": getattr(response, "model", None),
                "reasoning_effort": self._effort,
                "input_tokens": input_tokens,
                "cached_input_tokens": cached_tokens,
                "output_tokens": output_tokens,
                "reasoning_tokens": reasoning_tokens,
                "leg": task.leg if task else "default",
                "max_output_tokens": MAX_OUTPUT_TOKENS,
                "temperature": "not_supported_omitted",
                "image_detail": "auto",
                # A capped reply is billed and comes back incomplete; this is
                # the difference between model failure and truncation.
                "status": status,
                "incomplete_details": provider_payload(incomplete) if incomplete else None,
                "sdk_max_retries": 0,
            },
            raw_response=provider_payload(response),
            error=(f"response status {status}: generation did not complete"
                   if status not in (None, "completed") else None),
        )


class OpenAISolLowRunner(OpenAIResponsesRunner):
    name = "gpt_6_2_sol_low"

    def __init__(self) -> None:
        super().__init__("gpt-6.2-sol", "low")


class OpenAILunaLowRunner(OpenAIResponsesRunner):
    name = "gpt_6_luna_low"

    def __init__(self) -> None:
        super().__init__("gpt-6-luna", "low")
