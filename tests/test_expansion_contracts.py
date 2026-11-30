"""Offline contract checks: no deployment, provider requests or model loading."""

import ast
import importlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from engines import ENGINES
from evaluation.legs import ALL_LEGS, LEGS, plan_passes
from modal_apps._shared import calculate_modal_cost
from runners.datalab_runner import DatalabRunner
from runners.modal_runner import ModalRunner
from scripts.deploy_modal import smoke_test


# Expected advertised contracts for the sixteen new modules. A registry change
# must deliberately update its corresponding expectation here.
CONTRACTS = {
    "mathpix": ("text markdown tables", "geometry"),
    "datalab_ocr": ("text markdown tables", "schema"),
    "paddleocr_vl_1_6": ("text markdown tables", "geometry"),
    "opendoc": ("text markdown tables geometry", ""),
    "google_ocr_text": ("text geometry", ""),
    "deepseek_ocr_2": ("text", "markdown tables key_value schema geometry"),
    "dots_mocr": ("text markdown tables geometry", "key_value schema"),
    "surya_ocr_2": ("text markdown tables geometry", "key_value schema"),
    "chandra_ocr_2": ("text markdown tables geometry", "key_value schema"),
    "mineru_4_standard": ("text markdown tables geometry", ""),
    "teleocr": ("text markdown tables geometry", ""),
    "rapidocr": ("text geometry", ""),
    "ovisocr2": ("text markdown tables", "key_value schema"),
    "lighton_ocr_2": ("text markdown tables", ""),
    "apple_vision": ("text geometry", ""),
    "indra_ocr": ("text markdown tables geometry", ""),
    "ocria_nano_1": ("text markdown tables geometry", ""),
    "ovisocr3": ("text markdown tables", "key_value schema"),
    "lighton_ocr_3_0_8b": ("text markdown tables", "key_value schema geometry"),
    "lighton_ocr_3_4b": ("text markdown tables", "key_value schema geometry"),
    "nuextract3": ("text markdown tables", "schema"),
    "gpt_6_luna_low": ("text", "markdown tables key_value schema geometry"),
    "gpt_6_2_sol_low": ("text", "markdown tables key_value schema geometry"),
    "nanonets_ocr_3": ("text markdown tables", "key_value schema"),
    "extend_parse_2_5": ("text markdown tables key_value", "schema"),
    "azure_di": ("text markdown tables key_value geometry", ""),
    "google_form_parser": ("text tables key_value geometry", ""),
}
SCHEMA = {"type": "object", "properties": {"Invoice number": {"type": "string"}}}


class ExpansionContractsTest(unittest.TestCase):
    def test_teleocr_complete_text_is_independent_of_filtered_markdown(self):
        from modal_apps.teleocr_app import _complete_views
        blocks = [[{"type": "text", "content": "Report"},
                   {"type": "table", "content": "<table><tr><td>Revenue</td><td>42</td></tr></table>"},
                   {"type": "page_number", "content": "Page1 of 3 Pages"},
                   {"type": "aside_text", "content": "82253245"},
                   {"type": "image", "content": "unrecognized picture"}]]
        provider = "# Report\n\n<table><tr><td>Revenue</td><td>42</td></tr></table>"
        text, markdown, additions = _complete_views(blocks, provider)
        self.assertIn("Revenue\t42", text)
        self.assertNotIn("<table", text)
        self.assertNotIn("unrecognized picture", text)
        for value in ("Page1 of 3 Pages", "82253245"):
            self.assertIn(value, text)
            self.assertIn(value, markdown)
        self.assertEqual(len(additions), 2)
        self.assertEqual(_complete_views(blocks, markdown)[1:], (markdown, []))

    def test_apple_failure_keeps_raw_diagnostics_for_the_viewer(self):
        from runners.apple_vision_runner import AppleVisionRunner
        runner = AppleVisionRunner.__new__(AppleVisionRunner)
        runner._binary = Path("/tmp/fake-recognize")
        process = SimpleNamespace(returncode=1, stdout='{"error":"nilError"}', stderr="Vision diagnostic")
        with patch("runners.apple_vision_runner.subprocess.run", return_value=process):
            result = runner.run_safe(Path("page.png"))
        self.assertIn("nilError", result.error)
        self.assertEqual(result.raw_response["stderr"], "Vision diagnostic")
        self.assertEqual(result.raw_response["helper_reply"]["error"], "nilError")
        self.assertEqual(result.page_count, 0)

    def test_chandra_direct_extraction_sends_constraint_and_reserves_context(self):
        from modal_apps.chandra_ocr_2_app import _extraction_payload, VLLM_MAX_MODEL_LEN
        fmt = {"type": "json_schema", "json_schema": {"schema": SCHEMA}}
        payload = _extraction_payload("image", "extract", fmt, 2000)
        self.assertEqual(payload["response_format"], fmt)
        self.assertLessEqual(payload["max_tokens"] + 2000 + 6144 + 512, VLLM_MAX_MODEL_LEN)
        self.assertEqual(payload["messages"][0]["content"][1]["text"], "extract")

    def test_openai_pair_pricing_json_routing_and_no_geometry_json_mode(self):
        from runners.openai_runner import (
            PRICING, OpenAILunaLowRunner, OpenAISolLowRunner)

        self.assertEqual(set(PRICING), {"gpt-6.2-sol", "gpt-6-luna"})
        self.assertEqual(OpenAISolLowRunner.name, "gpt_6_2_sol_low")
        self.assertEqual(OpenAILunaLowRunner.name, "gpt_6_luna_low")
        for engine in ("gpt_6_luna_low", "gpt_6_2_sol_low"):
            with self.subTest(engine=engine):
                self.assertEqual(len(plan_passes(engine, list(ALL_LEGS))), 6)
                # key_value/schema ask for JSON; geometry is prompt-only JSON
                # (json_object yields an object, the leg wants an array).
                self.assertTrue(LEGS["key_value"].task_for(engine=engine).wants_json)
                self.assertTrue(LEGS["schema"].task_for(SCHEMA, engine=engine).wants_json)
                self.assertFalse(LEGS["geometry"].task_for(engine=engine).wants_json)
                # The generic prompts, verbatim - no model-card overrides.
                self.assertEqual(LEGS["markdown"].task_for(engine=engine).prompt,
                                 LEGS["markdown"].prompt)

    def test_nuextract_refuses_free_text_and_routes_the_two_card_modes(self):
        from modal_apps.nuextract3_app import SCHEMA_SENTINEL, _chat_template_kwargs

        self.assertEqual(_chat_template_kwargs(None, None),
                         {"mode": "markdown", "enable_thinking": False})
        fmt = {"type": "json_schema", "json_schema": {"schema": SCHEMA}}
        kwargs = _chat_template_kwargs(SCHEMA_SENTINEL, fmt)
        self.assertIn("template", kwargs)
        self.assertFalse(kwargs["enable_thinking"])
        # The sentinel without the schema, and any free text, are refused:
        # the chat template would transcribe user text as page content.
        with self.assertRaises(ValueError):
            _chat_template_kwargs(SCHEMA_SENTINEL, {"type": "json_object"})
        with self.assertRaises(ValueError):
            _chat_template_kwargs("Extract every printed label", None)
        # Registry routing: one conversion pass + one schema pass, sentinel
        # prompt, schema carried separately (the mathpix sentinel pattern).
        plans = plan_passes("nuextract3", list(ALL_LEGS))
        self.assertEqual(len(plans), 2)
        task = LEGS["schema"].task_for(SCHEMA, engine="nuextract3")
        self.assertEqual(task.prompt, SCHEMA_SENTINEL)
        self.assertEqual(task.json_schema, SCHEMA)
        runner = ModalRunner("nuextract3")
        sent = runner._sent(SCHEMA_SENTINEL, {"type": "json_schema"}, {})
        self.assertIn("selector", json.dumps(sent))

    def test_lighton3_grounding_blocks_and_prompt_routing(self):
        from modal_apps.lighton_ocr_3_0_8b_app import (
            GROUNDING_PROMPT, _grounding_structured)
        from modal_apps import lighton_ocr_3_4b_app as l4b

        raw = ("![title](10,20,500,60) Invoice 123\n"
               "![text+](10,80,990,200)\nContinued paragraph\n"
               "![image](0,500,999,999) a photo of a stamp\n"
               "![table](10,210,990,400) <table><tr><td>9</td></tr></table>")
        so = _grounding_structured(raw)
        self.assertEqual(so["marker_count"], 4)
        self.assertEqual(so["geometry_granularity"], "block")
        self.assertEqual(len(so["text_regions"]), 3)
        self.assertEqual(so["text_regions"][0]["bbox"], [.01, .02, .5, .06])
        self.assertEqual(so["text_regions"][1]["label"], "text+")
        self.assertEqual(so["text_regions"][1]["text"], "Continued paragraph")
        # Visual-region descriptions are model-written, never text geometry.
        self.assertEqual(so["visual_regions"][0]["text"], "a photo of a stamp")
        self.assertEqual(l4b.GROUNDING_PROMPT, GROUNDING_PROMPT)
        # JSON requests must carry the engine-level whitespace guard: the
        # first probe burned the full output budget on whitespace without it.
        root = Path(__file__).resolve().parents[1]
        from modal_apps import lighton_ocr_3_0_8b_app as l08b_mod
        for module, engine in ((l08b_mod, "lighton_ocr_3_0_8b"),
                               (l4b, "lighton_ocr_3_4b")):
            self.assertEqual(json.loads(module.STRUCTURED_OUTPUTS_CONFIG),
                             {"backend": "xgrammar", "disable_any_whitespace": True})
            source = (root / ENGINES[engine].modal_app_file).read_text()
            self.assertIn('"--structured-outputs-config", STRUCTURED_OUTPUTS_CONFIG',
                          source)
        for engine in ("lighton_ocr_3_0_8b", "lighton_ocr_3_4b"):
            task = LEGS["geometry"].task_for(engine=engine)
            self.assertEqual(task.prompt, GROUNDING_PROMPT)
            self.assertFalse(task.wants_json)   # markup output, no JSON mode
            self.assertEqual(len(plan_passes(engine, list(ALL_LEGS))), 4)
        # The two sizes are distinct pinned checkpoints of one family.
        from modal_apps import lighton_ocr_3_0_8b_app as l08b
        self.assertNotEqual(l08b.MODEL_REVISION, l4b.MODEL_REVISION)
        self.assertEqual((l08b.TEMPERATURE, l08b.TOP_P, l08b.MAX_TOKENS),
                         (l4b.TEMPERATURE, l4b.TOP_P, l4b.MAX_TOKENS))

    def test_ovisocr3_registry_prompts_match_the_shipped_files(self):
        from modal_apps.ovisocr2_app import OCR_PROMPT as V2_PROMPT
        from modal_apps.ovisocr3_app import (
            KIE_OPEN_PROMPT, KIE_SCHEMA_PROMPT, OCR_PROMPT as V3_PROMPT)

        spec = ENGINES["ovisocr3"]
        self.assertEqual(spec.leg_prompts["key_value"], KIE_OPEN_PROMPT)
        self.assertEqual(spec.leg_prompts["schema"],
                         KIE_SCHEMA_PROMPT.replace("{schema_json}", "{schema}"))
        # The card wants an empty example object, not the JSON Schema document.
        task = LEGS["schema"].task_for(SCHEMA, engine="ovisocr3")
        self.assertIn('"Invoice number": ""', task.prompt)
        self.assertNotIn('"type"', task.prompt)
        self.assertTrue(task.wants_json)
        self.assertEqual(LEGS["key_value"].task_for(engine="ovisocr3").prompt,
                         KIE_OPEN_PROMPT)
        # v3's conversion prompt is v2's without the leading newline.
        self.assertEqual(V2_PROMPT.strip(), V3_PROMPT)

    def test_ovis_json_cannot_spend_budget_on_unbounded_formatting_whitespace(self):
        from modal_apps.ovisocr2_app import _structured_outputs, JSON_DECODING_CONFIG
        self.assertEqual(JSON_DECODING_CONFIG, {"backend": "xgrammar", "disable_any_whitespace": True})
        params = Mock(side_effect=lambda **kwargs: kwargs)
        with patch.dict(sys.modules, {"vllm.sampling_params": SimpleNamespace(StructuredOutputsParams=params)}):
            for fmt in ({"type": "json_object"}, {"type": "json_schema", "json_schema": {"schema": SCHEMA}}):
                self.assertTrue(_structured_outputs(fmt).get("json_object") or _structured_outputs(fmt).get("json"))
        self.assertIsNone(_structured_outputs(None))

    def test_surya_budget_fits_native_pages_and_long_extraction_prompts(self):
        from modal_apps.surya_ocr_2_app import (
            _extraction_token_budget, VLLM_MAX_MODEL_LEN, EXTRACTION_MAX_TOKENS)
        self.assertGreater(VLLM_MAX_MODEL_LEN, 6144 + EXTRACTION_MAX_TOKENS + 512)
        tokenizer = Mock()
        tokenizer.encode.return_value = list(range(20000))
        budget = _extraction_token_budget(tokenizer, "large schema")
        self.assertEqual(budget + 20000 + 6144 + 512, VLLM_MAX_MODEL_LEN)
        tokenizer.encode.return_value = list(range(VLLM_MAX_MODEL_LEN))
        with self.assertRaises(ValueError):
            _extraction_token_budget(tokenizer, "oversized schema")

    def test_deepseek_json_grammar_is_not_combined_with_ocr_ngram_mask(self):
        from modal_apps.deepseek_ocr_2_app import _chat_payload
        self.assertIn("vllm_xargs", _chat_payload(b"image", "Free OCR.", 100, None))
        fmt = {"type": "json_schema", "json_schema": {"schema": SCHEMA}}
        payload = _chat_payload(b"image", "extract", 100, fmt)
        self.assertEqual(payload["response_format"], fmt)
        self.assertNotIn("vllm_xargs", payload)

    def test_chandra_sent_record_reports_unapplied_json_constraint(self):
        runner = ModalRunner("chandra_ocr_2")
        sent = runner._sent("extract", {"type": "json_object"}, {
            "structured_output": {"response_format_applied": False}})
        self.assertIn("not applied", json.dumps(sent))

    def test_deepseek_budget_reserves_context_for_long_schema_prompts(self):
        from modal_apps.deepseek_ocr_2_app import (
            _output_token_budget, MAX_MODEL_LEN, MAX_VISUAL_TOKENS,
            MAX_NEW_TOKENS, SAFETY_HEADROOM,
        )
        tokenizer = Mock()
        tokenizer.encode.return_value = list(range(1500))
        budget = _output_token_budget(tokenizer, "long schema")
        self.assertLess(budget, MAX_NEW_TOKENS)
        self.assertEqual(budget + 1500 + MAX_VISUAL_TOKENS + SAFETY_HEADROOM,
                         MAX_MODEL_LEN)
        tokenizer.encode.return_value = list(range(MAX_MODEL_LEN))
        with self.assertRaises(ValueError):
            _output_token_budget(tokenizer, "oversized schema")

    def test_registry_passes_and_imports_for_all_new_engines(self):
        for name, (native, prompted) in CONTRACTS.items():
            with self.subTest(engine=name):
                spec = ENGINES[name]
                self.assertFalse(spec.default)
                self.assertEqual(set(spec.native_legs), set(native.split()))
                self.assertEqual(set(spec.prompted_legs), set(prompted.split()))
                self.assertEqual(spec.accepts_task, bool(prompted))
                module, cls = spec.runner.split(":")
                self.assertTrue(hasattr(importlib.import_module(module), cls))
                plans = plan_passes(name, list(ALL_LEGS))
                routed = [leg for plan in plans for leg in plan.legs]
                self.assertCountEqual(routed, native.split() + prompted.split())
                self.assertEqual(len(routed), len(set(routed)))
                if name == "deepseek_ocr_2":
                    self.assertEqual(len(plans), 4)
                    grounding = next(p for p in plans if "geometry" in p.legs)
                    self.assertEqual(set(grounding.legs), {"markdown", "tables", "geometry"})
                    task = LEGS[grounding.leg_for_task].task_for(engine=name)
                    self.assertFalse(task.wants_json)
                if name == "mathpix":
                    self.assertEqual(len(plans), 2)
                if name == "paddleocr_vl_1_6":
                    self.assertEqual(len(plans), 2)
                    task = LEGS["geometry"].task_for(engine=name)
                    self.assertEqual(task.prompt, "Spotting:")
                    self.assertFalse(task.wants_json)

    def test_modal_names_signatures_and_cpu_allocations(self):
        root = Path(__file__).resolve().parents[1]
        for name in CONTRACTS:
            spec = ENGINES[name]
            if spec.kind != "modal":
                continue
            with self.subTest(engine=name):
                module = importlib.import_module(spec.modal_app_file[:-3].replace("/", "."))
                self.assertEqual(module.app.name, spec.modal_app)
                self.assertEqual(module.GPU_TYPE, spec.gpu_type)
                self.assertTrue(hasattr(module, spec.modal_class))
                self.assertGreater(spec.batch_size, 0)
                tree = ast.parse((root / spec.modal_app_file).read_text())
                cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                           and n.name == spec.modal_class)
                for method in ("run_ocr", "run_ocr_batch"):
                    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                              and n.name == method)
                    args = [a.arg for a in fn.args.args]
                    self.assertIn("prompt", args)
                    self.assertIn("response_format", args)
                if name == "opendoc":
                    self.assertEqual(module._resources, {"cpu": 4.0, "memory": 8192})
                if name in ("rapidocr", "indra_ocr", "ocria_nano_1"):
                    self.assertEqual((module.CPU_CORES, module.MEMORY_MB), (4.0, 8192))

    def test_settle_pending_settles_only_pending_rows_and_guards_scorer_drift(self):
        import run_benchmark as rb

        with tempfile.TemporaryDirectory() as td:
            runs = Path(td)
            src, target = "20300101T000000Z", "20300101T010000Z"
            doc = "documents/easy/receipt/sroie_001.jpg"
            inference = {"engine_name": "nanonets_ocr_3", "document_path": doc,
                         "pass_name": "key_value", "model_version": "m",
                         "steady_latency_seconds": 1.0,
                         "steady_cost_per_page": 0.01, "timestamp": src}
            rows = [
                {"engine_name": "nanonets_ocr_3", "document_path": doc,
                 "leg": "key_value", "pass_name": "key_value",
                 "applicable": False, "score": None,
                 "reason": "KV value-group judgment pending; provisional "
                           "calculation is not a benchmark score",
                 "tier": "easy", "doc_type": "receipt", "timestamp": src},
                {"engine_name": "gemini_flash", "document_path": doc,
                 "leg": "key_value", "pass_name": "key_value",
                 "applicable": True, "score": 0.5,
                 "tier": "easy", "doc_type": "receipt", "timestamp": src},
            ]
            (runs / f"{src}_results.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n")
            (runs / f"{src}_inference.jsonl").write_text(json.dumps(inference) + "\n")
            (runs / f"{src}_run.json").write_text(json.dumps(
                {"timestamp": src, "scorers": rb._current_scorer_versions()}))

            settled = []

            def fake_score(engine, doc_path, gt, base, pass_name, legs, text,
                           so, lat, cost, mv, use_judge, results_jsonl,
                           supplied_schema=None):
                rb.log_record({**base, "leg": "key_value", "pass_name": pass_name,
                               "applicable": True, "score": 0.9,
                               "metrics": {}, "detail": {}}, results_jsonl)
                settled.append((engine, doc_path.name, legs, use_judge))
                return ["key_value=0.900"]

            base_row = {"engine_name": "nanonets_ocr_3", "document_path": doc,
                        "tier": "easy", "doc_type": "receipt", "timestamp": target}
            with patch.object(rb, "RUNS_DIR", runs), \
                    patch.object(rb, "_read_stored_call",
                                 return_value={"raw_text": "{}",
                                               "structured_output": {}}), \
                    patch.object(rb, "_score_pass_legs", side_effect=fake_score), \
                    patch.object(rb, "_base_record", return_value=base_row), \
                    patch("evaluation.ground_truth.GroundTruthLoader") as loader:
                loader.return_value.load.return_value = SimpleNamespace()
                rb.settle_pending_run(src, target, Mock())

            out = [json.loads(l) for l in
                   (runs / f"{target}_results.jsonl").read_text().splitlines()]
            # The pending row is REPLACED by the settled score, with new KV
            # rulings allowed (use_judge None); nothing else is re-scored.
            self.assertEqual(settled,
                             [("nanonets_ocr_3", "sroie_001.jpg", ["key_value"], None)])
            kv = [r for r in out if r["engine_name"] == "nanonets_ocr_3"]
            self.assertEqual([r["score"] for r in kv], [0.9])
            copied = next(r for r in out if r["engine_name"] == "gemini_flash")
            self.assertEqual((copied["score"], copied["timestamp"],
                              copied["source_timestamp"]), (0.5, target, src))
            manifest = json.loads((runs / f"{target}_run.json").read_text())
            self.assertEqual((manifest["settle_of"], manifest["settled_rows"]),
                             (src, 1))
            # A scorer change refuses: settling must not mix scorer versions.
            (runs / f"{src}_run.json").write_text(json.dumps(
                {"timestamp": src, "scorers": {"key_value": "older-version"}}))
            with patch.object(rb, "RUNS_DIR", runs), self.assertRaises(SystemExit):
                rb.settle_pending_run(src, "20300101T020000Z", Mock())

    def test_doc_scope_restricts_planning_to_scoped_documents(self):
        import run_benchmark as rb
        from engines import ENGINES
        from evaluation.legs import plan_passes

        # Registry encodes the owner's scoping decision for the two engines.
        self.assertEqual(ENGINES["paddleocr_ppocrv5"].native_legs, ("geometry",))
        self.assertEqual(ENGINES["paddleocr_ppocrv5"].doc_scope, "geometry")
        self.assertEqual(ENGINES["mineru_pipeline"].doc_scope, "geometry")
        self.assertIn("markdown", ENGINES["mineru_pipeline"].native_legs)

        geom_doc = SimpleNamespace(has_gt_for=lambda leg: True)
        text_only_doc = SimpleNamespace(has_gt_for=lambda leg: leg == "text")
        for engine in ("paddleocr_ppocrv5", "mineru_pipeline"):
            for plan in plan_passes(engine, list(ENGINES[engine].native_legs)):
                self.assertTrue(rb.pass_is_eligible(plan, geom_doc))
                self.assertFalse(rb.pass_is_eligible(plan, text_only_doc))
                self.assertFalse(
                    rb.pass_is_eligible(plan, text_only_doc, collect_only=True))
        # An unscoped engine keeps the old rule: default pass runs everywhere.
        default_plan = plan_passes("rapidocr", ["text", "geometry"])[0]
        self.assertTrue(rb.pass_is_eligible(default_plan, text_only_doc))

    def test_score_pass_legs_applies_registry_scope_to_stored_calls(self):
        import run_benchmark as rb

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "results.jsonl"
            base = {"engine_name": "paddleocr_ppocrv5", "document_path": "x"}
            good = SimpleNamespace(
                applicable=True, score=1.0, reason="",
                as_metrics=lambda: {"reply_condition": "ok"},
                as_detail=lambda: {})
            with patch.object(rb, "score_leg", return_value=good) as scorer:
                # Out-of-scope document: nothing scored, nothing written.
                no_geom = SimpleNamespace(
                    has_gt_for=lambda leg: leg != "geometry", plain_text="")
                parts = rb._score_pass_legs(
                    "paddleocr_ppocrv5", Path("d.png"), no_geom, base, "default",
                    ["text", "geometry"], "words", None, 1.0, 0.001, "m",
                    False, out)
                self.assertEqual(parts, [])
                self.assertFalse(out.exists())
                # In-scope document: the registry no longer lists text for this
                # engine, so a stored text+geometry pass scores only geometry.
                geom = SimpleNamespace(has_gt_for=lambda leg: True, plain_text="")
                parts = rb._score_pass_legs(
                    "paddleocr_ppocrv5", Path("d.png"), geom, base, "default",
                    ["text", "geometry"], "words", None, 1.0, 0.001, "m",
                    False, out)
                self.assertEqual(parts, ["geometry=1.000"])
                self.assertEqual(scorer.call_count, 1)

    def test_parallel_rescore_produces_the_serial_row_set(self):
        import os
        import random
        import time
        import run_benchmark as rb

        engines = ("eng_a", "eng_b")
        docs = [f"documents/easy/receipt/doc_{i}.png" for i in range(3)]
        inference = [{"engine_name": e, "document_path": d, "pass_name": "default",
                      "model_version": "m", "steady_latency_seconds": 1.0,
                      "steady_cost_per_page": 0.001}
                     for e in engines for d in docs]

        def fake_score(engine, doc_path, gt, base, pass_name, legs, text,
                       so, lat, cost, mv, use_judge, results_jsonl,
                       supplied_schema=None):
            time.sleep(random.uniform(0, 0.01))  # force interleaving
            for leg in legs:
                rb.log_record({**base, "engine_name": engine,
                               "document_path": str(doc_path), "leg": leg,
                               "pass_name": pass_name, "applicable": True,
                               "score": 0.5, "metrics": {}, "detail": {}},
                              results_jsonl)
            return [f"{leg}=0.500" for leg in legs]

        def run(workers, target, runs):
            src = "20300101T000000Z"
            (runs / f"{src}_inference.jsonl").write_text(
                "\n".join(json.dumps(r) for r in inference) + "\n")
            (runs / f"{src}_results.jsonl").write_text("")
            selection = {(0, i): ["text", "markdown"] for i in range(len(inference))}
            with patch.object(rb, "RUNS_DIR", runs), \
                    patch.object(rb, "_rescore_selection", return_value=selection), \
                    patch.object(rb, "_read_stored_call",
                                 return_value={"raw_text": "x", "structured_output": {}}), \
                    patch.object(rb, "_score_pass_legs", side_effect=fake_score), \
                    patch.object(rb, "_base_record",
                                 side_effect=lambda e, d, g, t: {"engine_name": e,
                                                                 "document_path": str(d),
                                                                 "timestamp": t}), \
                    patch("evaluation.ground_truth.GroundTruthLoader") as loader, \
                    patch.dict(os.environ, {"OCR_RESCORE_WORKERS": str(workers)}):
                loader.return_value.load.return_value = SimpleNamespace()
                rb.rescore_runs([src], target, Mock(), skip_judge=True)
            rows = [json.loads(l) for l in
                    (runs / f"{target}_results.jsonl").read_text().splitlines()]
            inf = [json.loads(l) for l in
                   (runs / f"{target}_inference.jsonl").read_text().splitlines()]
            return rows, inf

        with tempfile.TemporaryDirectory() as td1, \
                tempfile.TemporaryDirectory() as td2:
            serial_rows, serial_inf = run(1, "20300101T010000Z", Path(td1))
            par_rows, par_inf = run(6, "20300101T010000Z", Path(td2))

        key = lambda r: (r["engine_name"], r["document_path"], r["leg"])
        self.assertEqual(len(serial_rows), len(inference) * 2)
        self.assertEqual(sorted(map(key, par_rows)), sorted(map(key, serial_rows)))
        # Inference records stay in source order under both modes.
        order = [(r["engine_name"], r["document_path"]) for r in inference]
        for inf in (serial_inf, par_inf):
            self.assertEqual([(r["engine_name"], r["document_path"]) for r in inf], order)

    def test_modal_audit_counts_failed_work_and_actual_gpu_without_hiding_nan(self):
        import run_benchmark as rb
        from evaluation.modal_metrics import audit_modal_records
        rate = 0.000222
        rows = []
        for i in range(2):
            rows.append(dict(engine_name="ovisocr2", document_path=f"{i}.png",
                measurement_scope="modal_batch", batch_id="one", batch_size=2,
                batch_gpu_seconds=12.0, effective_gpu_seconds_per_document=6.0,
                latency_kind="client_batch_completion", client_wall_seconds=20.0,
                latency_seconds=20.0, steady_latency_seconds=6.0,
                cost_per_page=6*rate, steady_cost_per_page=6*rate,
                startup_excluded=True, startup_seconds=3.0,
                gpu_type="L4", gpu_rate_usd_per_second=rate,
                error="model failed" if i else None))
        summary, errors, used = audit_modal_records(rows)
        self.assertTrue(used)
        self.assertEqual(errors, [])
        self.assertEqual(summary[0]["successful_items"], 1)
        self.assertEqual(summary[0]["failed_items"], 1)
        self.assertAlmostEqual(summary[0]["cost_per_successful_item"], 12*rate)
        self.assertAlmostEqual(summary[0]["recorded_startup_cost_usd"], 3*rate)
        self.assertEqual(rb._modal_timing_fields(rows[1])["batch_id"], "one")
        rows[0]["cost_per_page"] = float("nan")
        self.assertTrue(audit_modal_records(rows)[1])
        rows[0]["cost_per_page"] = 6*rate
        rows[0]["batch_gpu_seconds"] = float("inf")
        self.assertTrue(audit_modal_records(rows)[1])

    def test_failure_billing_and_latency_do_not_disappear_or_become_free(self):
        import run_benchmark as rb
        from evaluation.modal_metrics import observed_latency
        from runners.base import OCRResult
        failed = OCRResult("datalab_ocr", "page.png", "partial", {}, 8.0, .02, 1,
                           "test", metadata={"cost_source": "provider charge"}, error="one page failed")
        self.assertEqual(rb._failed_call_cost(failed), .02)
        failed.page_count = 0
        failed.cost_per_page = 0.0
        self.assertIsNone(rb._failed_call_cost(failed))
        self.assertIsNone(observed_latency({"measurement_scope": "modal_batch", "latency_seconds": 2.0}))
        self.assertEqual(observed_latency({"measurement_scope": "modal_batch", "client_wall_seconds": 14.0}), 14.0)

    def test_single_modal_latency_is_client_wait_while_cost_uses_compute(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "page.png"
            path.write_bytes(b"offline placeholder")
            runner = ModalRunner("rapidocr")
            reply = {"raw_text": "text", "gpu_seconds": 2.0, "gpu_type": "CPU"}
            runner._cls = lambda: SimpleNamespace(run_ocr=SimpleNamespace(remote=Mock(return_value=reply)))
            with patch("runners.modal_runner.time.perf_counter", side_effect=[10.0, 17.0]):
                result = runner.run(path)
            self.assertEqual(result.latency_seconds, 7.0)
            self.assertEqual(result.metadata["warm_execution_seconds"], 2.0)
            self.assertEqual(result.raw_response, reply)
            self.assertAlmostEqual(result.cost_per_page, calculate_modal_cost(2.0, "CPU"))

    def test_modal_batch_rejects_nonfinite_timer_before_billing(self):
        runner = ModalRunner("ovisocr2")
        for seconds in (float("nan"), float("inf"), -1, 0):
            runner._cls = lambda: SimpleNamespace(run_ocr_batch=SimpleNamespace(
                remote=Mock(return_value={"results": [{}], "batch_gpu_seconds": seconds})))
            with self.assertRaises(ValueError):
                runner.run_tagged_batch([{"document_path": "page.png"}])

    def test_modal_remote_retries_connection_blips_but_not_app_errors(self):
        from runners.modal_runner import remote_with_retry

        # DNS drop, then a dead grpclib channel, then success: one answer, no error.
        call = Mock(side_effect=[OSError(8, "nodename nor servname provided"),
                                 AttributeError("'Connection' object has no attribute '_transport'"),
                                 {"results": []}])
        with patch("runners.modal_runner.time.sleep") as sleep:
            self.assertEqual(remote_with_retry("x", call, delays=(1, 2, 3)), {"results": []})
        self.assertEqual(call.call_count, 3)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [1, 2])

        # A transient failure that never clears is raised after the last delay.
        call = Mock(side_effect=ConnectionError("Deadline exceeded"))
        with patch("runners.modal_runner.time.sleep"), self.assertRaises(ConnectionError):
            remote_with_retry("x", call, delays=(1, 2))
        self.assertEqual(call.call_count, 3)

        # An app-side error is not a connectivity problem and is raised at once.
        call = Mock(side_effect=ValueError("bad batch envelope"))
        with patch("runners.modal_runner.time.sleep") as sleep, self.assertRaises(ValueError):
            remote_with_retry("x", call)
        self.assertEqual(call.call_count, 1)
        sleep.assert_not_called()

    def test_tagged_runner_preserves_every_pass_and_bills_one_batch(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "invoice.png"
            path.write_bytes(b"mock image; never sent to a provider")
            for name in CONTRACTS:
                if ENGINES[name].kind != "modal":
                    continue
                with self.subTest(engine=name):
                    runner = ModalRunner(name)
                    items = []
                    for plan in plan_passes(name, list(ALL_LEGS)):
                        task = (LEGS[plan.leg_for_task].task_for(SCHEMA, engine=name)
                                if plan.leg_for_task else None)
                        item = runner.prepare_item(path, task)
                        if task:
                            self.assertEqual(item["prompt"], task.prompt)
                            if task.json_schema:
                                self.assertEqual(item["response_format"]["json_schema"]["schema"],
                                                 task.json_schema)
                        else:
                            self.assertNotIn("prompt", item)
                        items.append(item)
                    replies = [{"raw_text": f"pass {i}", "document_path": str(path),
                                "model_version": "pinned-test-revision", "gpu_seconds": 7.0,
                                "structured_output": {"raw_model_output": f"raw {i}"},
                                "error": "provider failed" if i == len(items) - 1 else None}
                               for i in range(len(items))]
                    envelope = {"results": replies, "batch_gpu_seconds": 12.0,
                                "gpu_type": ENGINES[name].gpu_type,
                                "startup_gpu_seconds": 30.0, "is_cold_start": True}
                    remote = Mock(return_value=envelope)
                    runner._cls = lambda: SimpleNamespace(
                        run_ocr_batch=SimpleNamespace(remote=remote))
                    results = runner.run_tagged_batch(items)
                    remote.assert_called_once_with(items)
                    self.assertEqual([r.raw_text for r in results],
                                     [r["raw_text"] for r in replies])
                    self.assertEqual(results[-1].error, "provider failed")
                    self.assertEqual(len({r.metadata["batch_id"] for r in results}), 1)
                    self.assertAlmostEqual(sum(r.metadata["effective_compute_seconds_per_item"] for r in results), 12.0)
                    self.assertTrue(all(r.latency_seconds == results[0].latency_seconds for r in results))
                    self.assertEqual(results[0].metadata["warm_batch_wall_seconds"], 12.0)
                    self.assertEqual(results[0].raw_response["gpu_seconds"], 7.0)
                    self.assertAlmostEqual(sum(r.cost_per_page for r in results),
                                           calculate_modal_cost(12.0, ENGINES[name].gpu_type))
                    for result, reply in zip(results, replies):
                        self.assertEqual(result.raw_response["structured_output"],
                                         reply["structured_output"])
                        self.assertEqual(result.metadata["startup_gpu_seconds"], 30.0)


class ExpansionRegressionTest(unittest.TestCase):
    def test_opendoc_observes_caps_and_swallowed_crop_errors(self):
        from modal_apps.opendoc_app import _observe_crop_generation
        from evaluation.output_validation import validate_call
        infer = Mock(return_value=("(39) " * 20, [0, 39, 39]))
        recognizer = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=2),
                                     _infer_single_image=infer)
        def recognize(image, label, index, max_length):
            try:
                return recognizer._infer_single_image(image=image, max_length=max_length)
            except RuntimeError:
                return "", []  # the upstream crop handler swallows errors
        doc = SimpleNamespace(vlm_recognizer=recognizer, _recognize_single_block=recognize)
        observations = _observe_crop_generation(doc)
        doc._recognize_single_block(None, "table_11", 10, 3)
        self.assertEqual(observations[0]["finish_reason"], "length")
        self.assertEqual(observations[0]["index"], 10)
        self.assertIn("raw_recognition", observations[0])
        result = validate_call({"raw_text": "other complete page text", "legs_fed": ["text"],
                                "structured_output": {"generation": {"regions": observations}}})
        self.assertIn("truncated", {i["code"] for i in result["issues"]})
        infer.side_effect = RuntimeError("decoder failed")
        doc._recognize_single_block(None, "table_12", 11, 2048)
        self.assertEqual(observations[1]["finish_reason"], "error")
        self.assertIn("decoder failed", observations[1]["error"])

    def test_opendoc_keeps_furniture_and_separate_plain_and_markdown_views(self):
        from modal_apps import opendoc_app as app

        session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
        model = SimpleNamespace(
            markdown_ignore_labels=["header", "footer", "footnote", "chart"],
            _recognize_single_block=Mock(),
        )
        # A dedicated class: load_model patches the LIVE detector's class
        # (openocr imports its module as top-level `tools.*`, so patching by
        # module path hits a copy the pipeline never uses).
        detector_cls = type("LayoutDetectorONNX", (), {})
        model.layout_detector = detector_cls()
        model.layout_detector.session = session
        model.vlm_recognizer = SimpleNamespace(encoder_session=session, decoder_session=session,
                                               _infer_single_image=Mock())
        ocr = Mock(return_value={"recognition_results": []})
        ocr.model = model
        adapter = SimpleNamespace()
        # Pre-import what the resize patch imports: a first import inside
        # patch.dict(sys.modules) would be rolled back and numpy's C extension
        # refuses to initialise twice.
        import cv2  # noqa: F401
        import numpy as np
        with patch.dict(sys.modules, {"openocr": SimpleNamespace(OpenOCR=lambda **_: ocr)}), \
                patch.object(app, "_warmup_page"):
            app.OpenDocInference._get_user_cls().load_model._get_raw_f()(adapter)
        self.assertEqual(model.markdown_ignore_labels, [])
        # The patched resize hits the exact 800x800 target for a size the
        # upstream int(h*(800/h)) truncated to 799 (report_000 is 772x1000).
        page = np.zeros((1000, 772, 3), dtype=np.uint8)
        inputs, (scale_h, scale_w), orig_h, orig_w = \
            detector_cls.preprocess(model.layout_detector, page)
        self.assertEqual(inputs["image"].shape, (1, 3, 800, 800))
        self.assertEqual((orig_h, orig_w), (1000, 772))
        self.assertEqual((scale_h, scale_w), (800 / 1000, 800 / 772))

        recs = [{"label": "header_01", "bbox": [0, 0, 100, 10],
                 "text": "Invoice no: 123"},
                {"label": "table_02", "bbox": [0, 10, 100, 80],
                 "text": "<table><tr><td>Amount</td><td>9</td></tr></table>"},
                {"label": "footer_03", "bbox": [0, 90, 100, 100],
                 "text": "Retain this receipt"}]
        result = {"input_path": "page.png", "recognition_results": recs}

        def write_json(value, folder):
            dest = Path(folder) / "page"
            dest.mkdir(exist_ok=True)
            (dest / "page.json").write_text(json.dumps(value))

        def write_markdown(value, folder):
            text = "\n\n".join(r["text"] for r in value["recognition_results"]
                                if app._base_label(r["label"]) not in model.markdown_ignore_labels)
            (Path(folder) / "page/page.md").write_text(text)

        ocr.save_to_json.side_effect = write_json
        ocr.save_to_markdown.side_effect = write_markdown
        adapter._model_version = lambda: "pinned-test"
        with tempfile.TemporaryDirectory() as td:
            out = app.OpenDocInference._result_to_response(adapter, result, (100, 100), td)
        self.assertNotIn("<table", out["raw_text"])
        self.assertIn("Amount\t9", out["raw_text"])
        self.assertIn("<table", out["structured_output"]["markdown"])
        for text in ("Invoice no: 123", "Retain this receipt"):
            self.assertIn(text, out["raw_text"])
            self.assertIn(text, out["structured_output"]["markdown"])
        self.assertEqual(out["structured_output"]["geometry_granularity"], "block")


    def test_datalab_request_rounding_and_actual_charge(self):
        for pages, rate, expected in ((1, .004, .01), (1, .019, .02),
                                      (3, .004, .02 / 3), (5, .004, .004),
                                      (7, .01, .01)):
            with self.subTest(pages=pages, rate=rate):
                cost, basis = DatalabRunner._cost({}, pages, rate)
                self.assertAlmostEqual(cost, expected)
                self.assertIn("estimated", basis)
        self.assertEqual(DatalabRunner._cost(
            {"cost_breakdown": {"final_cost_cents": 7}}, 2, .004),
            (.035, "cost_breakdown.final_cost_cents"))

    def test_cloud_conversion_tables_and_schema_responses(self):
        from runners.mathpix_runner import GEOMETRY_SENTINEL, MathpixRunner
        from runners.base import OCRTask

        table = "<table><tr><td>Amount</td><td>9</td></tr></table>"
        mathpix = MathpixRunner.__new__(MathpixRunner)
        mathpix._prepare_upload = Mock(return_value=(b"fake", "page.png", "image/png", {}))
        body = {"text": "Invoice", "image_width": 100, "image_height": 200,
                "data": [{"type": "html", "value": table}],
                "word_data": [{"type": "text", "text": "Invoice",
                               "cnt": [[10, 20], [80, 20], [80, 40], [10, 40]]}]}
        mathpix._post = Mock(return_value=body)
        result = mathpix.run(Path("page.png"))
        self.assertEqual(result.structured_output["tables"][0]["html"], table)
        result = mathpix.run(Path("page.png"), OCRTask("geometry", GEOMETRY_SENTINEL))
        self.assertEqual(result.structured_output["words"][0]["bbox"], [.1, .1, .8, .2])
        body["auto_rotate_degrees"] = 90
        result = mathpix.run(Path("page.png"), OCRTask("geometry", GEOMETRY_SENTINEL))
        self.assertIn("geometry_error", result.structured_output)
        self.assertNotIn("words", result.structured_output)


class CloudPreflightTest(unittest.TestCase):
    """Synthetic provider replies only: never authentication or paid inference."""

    @staticmethod
    def response(body, status=200):
        return Mock(status_code=status, json=Mock(return_value=body))

    def datalab(self):
        import requests
        runner = DatalabRunner.__new__(DatalabRunner)
        runner._requests = requests
        runner._api_key = "test-only-key"
        runner._session = Mock()
        return runner

    def test_datalab_download_content_wins_over_empty_status_defaults(self):
        runner = self.datalab()
        status = {"status": "complete", "success": True,
                  "result_url": "https://storage.example/signed", "markdown": "",
                  "json": {}, "page_count": 0, "extraction_schema_json": ""}
        payload = {"markdown": "# Invoice", "page_count": 2, "json": {"children": []},
                   "extraction_schema_json": '{"Invoice number":"123"}'}
        runner._session.get.return_value = self.response(status)
        with patch("requests.get", return_value=self.response(payload)) as download:
            result, downloaded = runner._poll("https://www.datalab.to/api/v1/convert/job")
        self.assertTrue(downloaded)
        for key, value in payload.items():
            self.assertEqual(result[key], value)
        self.assertEqual(result["_status_response"], status)
        self.assertNotIn("headers", download.call_args.kwargs)
        self.assertFalse(runner._session.get.call_args.kwargs["allow_redirects"])

    def test_datalab_poll_retries_transient_timeouts_without_resubmitting(self):
        runner = self.datalab()
        runner._session.get.side_effect = [runner._requests.Timeout("read"),
            self.response({"status": "complete", "markdown": "Invoice"})]
        with patch("runners.datalab_runner.time.sleep"):
            result, _ = runner._poll("https://www.datalab.to/api/v1/convert/job")
        self.assertEqual(result["markdown"], "Invoice")
        runner._session.post.assert_not_called()

    def test_datalab_download_cannot_erase_failure_or_returned_charge(self):
        from runners.datalab_runner import _result_error
        runner = self.datalab()
        runner._session.get.return_value = self.response({"status": "complete", "success": False,
            "error": "some pages failed", "result_url": "https://storage.example/signed",
            "cost_breakdown": {"final_cost_cents": 7}})
        with patch("requests.get", return_value=self.response({"markdown": "partial", "success": True,
                                                               "cost_breakdown": None})):
            result, _ = runner._poll("https://www.datalab.to/check")
        self.assertIn("some pages failed", _result_error(result))
        self.assertEqual(result["markdown"], "partial")
        self.assertEqual(runner._cost(result, 1, .004)[0], .07)

    def test_datalab_poll_refuses_insecure_or_foreign_urls_and_redirects(self):
        runner = self.datalab()
        for url in ("http://www.datalab.to/check", "https://datalab.to.evil.test/check"):
            with self.subTest(url=url), self.assertRaises(RuntimeError):
                runner._poll(url)
        runner._session.get.assert_not_called()
        runner._session.get.return_value = self.response({"redirect": "elsewhere"}, 302)
        with self.assertRaisesRegex(RuntimeError, "HTTP 302"):
            runner._poll("https://www.datalab.to/check")

    def test_datalab_request_routing_and_schema_are_exact(self):
        from runners.base import OCRTask
        runner = self.datalab()
        runner._session.post.return_value = self.response({
            "success": True, "request_check_url": "https://www.datalab.to/check"})
        runner._poll = Mock(return_value=({"status": "complete", "success": True,
            "page_count": 1, "markdown": "Invoice", "extraction_schema_json":
            '{"Invoice number":"123","Invoice number_score":0.9}'}, False))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "page.png"
            path.write_bytes(b"test only")
            native = runner.run(path)
            sent = runner._session.post.call_args
            self.assertTrue(sent.args[0].endswith("/convert"))
            self.assertEqual(sent.kwargs["data"]["output_format"], "markdown,json")
            self.assertEqual(sent.kwargs["data"]["word_bboxes"], "false")
            self.assertEqual(json.loads(sent.kwargs["data"]["additional_config"]),
                             {"keep_pageheader_in_output": True, "keep_pagefooter_in_output": True})
            self.assertEqual(sent.kwargs["files"]["file"][2], "image/png")
            result = runner.run(path, OCRTask("schema", "not an API instruction", SCHEMA))
            sent = runner._session.post.call_args
            self.assertTrue(sent.args[0].endswith("/extract"))
            self.assertEqual(json.loads(sent.kwargs["data"]["page_schema"]), SCHEMA)
            self.assertEqual(sent.kwargs["data"]["extraction_mode"], "balanced")
            self.assertEqual(sent.kwargs["data"]["mode"], "balanced")
            self.assertNotIn("prompt", sent.kwargs["data"])
            self.assertFalse(sent.kwargs["allow_redirects"])
            self.assertTrue(result.metadata["sent"]["schema_separately"])
            self.assertEqual(json.loads(result.raw_text), {"Invoice number": "123"})
            self.assertIn("Invoice number_score", result.raw_response["result"]["extraction_schema_json"])
            with self.assertRaises(ValueError):
                runner.run(path, OCRTask("key_value", "extract"))
        self.assertEqual(native.cost_per_page, .01)
        self.assertEqual(result.cost_per_page, .02)

    def test_datalab_keeps_requested_metadata_named_fields_in_nested_schemas(self):
        from runners.datalab_runner import _strip_extraction_meta
        schema = {"$defs": {"row": {"properties": {"credit_score": {}, "source_meta": {}}}}}
        value = {"rows": [{"credit": "A", "credit_score": 7,
                           "source": "B", "source_meta": "requested", "credit_citations": [1]}]}
        self.assertEqual(_strip_extraction_meta(value, schema), {"rows": [
            {"credit": "A", "credit_score": 7, "source": "B", "source_meta": "requested"}]})

    def test_datalab_never_repairs_duplicate_or_non_json_extractions(self):
        runner = self.datalab()
        runner._submit = Mock(return_value={"request_check_url": "unused"})
        for raw in ('{"Invoice number":"A","Invoice number":"B"}',
                    '{"Invoice number":NaN}', '{"Invoice number":'):
            with self.subTest(raw=raw):
                runner._poll = Mock(return_value=({"status": "complete", "success": True,
                    "extraction_schema_json": raw}, False))
                result = runner._run_extract(Path("unused"), SCHEMA)
                self.assertIn("invalid extraction JSON", result.error)
                self.assertEqual(result.raw_text, raw)
                self.assertEqual(result.structured_output["raw_model_output"], raw)

    def test_datalab_partial_failure_keeps_content_and_fails_both_passes(self):
        runner = self.datalab()
        runner._submit = Mock(return_value={"request_check_url": "unused"})
        reply = {"status": "complete", "success": True, "metadata": {"failed_pages": [1]},
                 "markdown": "partial page", "extraction_schema_json": '{"Invoice number":"A"}'}
        runner._poll = Mock(return_value=(reply, False))
        for result in (runner._run_convert(Path("unused")), runner._run_extract(Path("unused"), SCHEMA)):
            self.assertIn("partial result", result.error)
            self.assertTrue(result.raw_text)
            self.assertEqual(result.raw_response["result"], reply)

    def test_datalab_missing_requested_outputs_fail_and_boxes_are_not_clipped(self):
        from runners.datalab_runner import _json_blocks
        runner = self.datalab()
        runner._submit = Mock(return_value={"request_check_url": "unused"})
        runner._poll = Mock(return_value=({"status": "complete", "success": True}, False))
        self.assertIn("missing", runner._run_convert(Path("unused")).error)
        self.assertIn("missing", runner._run_extract(Path("unused"), SCHEMA).error)
        _, regions, _ = _json_blocks({"children": [{"bbox": [0, 0, 100, 200], "children": [
            {"block_type": "Text", "html": "Outside", "bbox": [-10, 0, 110, 40]}]}]})
        self.assertEqual(regions[0]["bbox"], [-.1, 0, 1.1, .2])

    def test_datalab_rejected_upload_keeps_body_and_does_not_retry_5xx(self):
        runner = self.datalab()
        body = {"success": False, "error": "provider failure", "request_id": "job"}
        runner._session.post.return_value = self.response(body, 503)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "page.png"
            path.write_bytes(b"test only")
            result = runner.run_safe(path)
        self.assertIn("HTTP 503", result.error)
        self.assertEqual(result.raw_response, body)
        self.assertEqual(result.metadata["http_status"], 503)
        runner._session.post.assert_called_once()

    def nanonets(self):
        import requests
        from runners.nanonets_ocr3_runner import NanonetsOCR3Runner
        runner = NanonetsOCR3Runner.__new__(NanonetsOCR3Runner)
        runner._requests = requests
        runner._api_key = "test-only-key"
        runner._session = Mock()
        return runner

    def test_nanonets_three_configurations_and_request_fields(self):
        from runners.base import OCRTask
        from runners.nanonets_ocr3_runner import KV_SENTINEL, SCHEMA_SENTINEL

        runner = self.nanonets()
        body = {"success": True, "status": "completed", "pages_processed": 1,
                "record_id": "r1", "request_config": {"model_type": "nanonets-ocr-3"},
                "result": {"markdown": {"content": "# Invoice\n\n<table><tr><td>9</td></tr></table>"},
                           "json": {"content": {"Invoice number": "123"},
                                    "metadata": {"schema_validation": {"error_count": 0}}}}}
        runner._session.post.return_value = self.response(body)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "page.png"
            path.write_bytes(b"test only")
            native = runner.run(path)
            sent = runner._session.post.call_args
            self.assertEqual(sent.args[0],
                             "https://extraction-api.nanonets.com/api/v1/extract/sync")
            self.assertEqual(sent.kwargs["data"]["output_format"], "markdown")
            self.assertEqual(sent.kwargs["data"]["model_type"], "nanonets-ocr-3")
            self.assertEqual(sent.kwargs["data"]["use_ocr_hinting"], "false")
            self.assertNotIn("json_options", sent.kwargs["data"])
            self.assertNotIn("custom_instructions", sent.kwargs["data"])
            self.assertEqual(sent.kwargs["headers"]["Authorization"], "Bearer test-only-key")
            self.assertFalse(sent.kwargs["allow_redirects"])
            self.assertEqual(native.structured_output["tables"][0]["html"],
                             "<table><tr><td>9</td></tr></table>")
            self.assertTrue(native.raw_text.startswith("# Invoice"))

            kv = runner.run(path, OCRTask("key_value", KV_SENTINEL))
            sent = runner._session.post.call_args
            self.assertEqual(sent.kwargs["data"]["output_format"], "json")
            self.assertNotIn("json_options", sent.kwargs["data"])
            self.assertEqual(json.loads(kv.raw_text), {"Invoice number": "123"})
            self.assertIn("selector", json.dumps(kv.metadata["sent"]))

            extraction = runner.run(path, OCRTask("schema", SCHEMA_SENTINEL, SCHEMA))
            sent = runner._session.post.call_args
            self.assertEqual(json.loads(sent.kwargs["data"]["json_options"]), SCHEMA)
            self.assertTrue(extraction.metadata["sent"]["schema_separately"])
            self.assertEqual(extraction.structured_output["schema_validation"],
                             {"error_count": 0})
            # Free text is refused, never silently answered by conversion.
            with self.assertRaises(ValueError):
                runner.run(path, OCRTask("key_value", "extract the labels"))
        self.assertEqual(native.cost_per_page, .01)
        self.assertIn("nanonets-ocr-3", native.model_version)

    def test_nanonets_failures_keep_evidence_and_missing_views_are_errors(self):
        from runners.nanonets_ocr3_runner import KV_SENTINEL
        from runners.base import OCRTask

        runner = self.nanonets()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "page.png"
            path.write_bytes(b"test only")
            # Incomplete status keeps partial content with the error.
            runner._session.post.return_value = self.response(
                {"success": False, "status": "failed", "error": "page too noisy",
                 "result": {"markdown": {"content": "partial"}}})
            result = runner.run_safe(path)
            self.assertIn("page too noisy", result.error)
            self.assertEqual(result.raw_text, "partial")
            # A completed reply without the requested view is an error.
            runner._session.post.return_value = self.response(
                {"success": True, "status": "completed", "result": {}})
            self.assertIn("missing", runner.run_safe(path).error)
            self.assertIn("missing",
                          runner.run_safe(path, OCRTask("key_value", KV_SENTINEL)).error)
            # HTTP errors keep the body and status.
            runner._session.post.return_value = self.response({"detail": "bad key"}, 401)
            result = runner.run_safe(path)
            self.assertIn("HTTP 401", result.error)
            self.assertEqual(result.metadata["http_status"], 401)

    def test_extend_form_flattening_rule(self):
        from runners.extend_runner import _flatten_form

        node = lambda type_, content="", children=(), **kw: {
            "type": type_, "content": content, "children": list(children), **kw}
        form = [node("key", "Invoice number", [node("text_field", "INV-001")]),
                node("key", "PO number", [node("empty_field", "$ <blank />")]),
                node("key", "Shipping method", [node("selection_group", "", [
                    node("key", "Air", [node("selection", selected=True)]),
                    node("key", "Sea", [node("selection", selected=False)]),
                ])]),
                node("key", "Seller", [
                    node("key", "Name", [node("text_field", "ACME Corp")]),
                    node("key", "Signature", [node("signature_field", "J. Doe")]),
                ]),
                node("table", "<table><tr><td>Qty</td><td>2</td></tr></table>")]
        pairs, tables = _flatten_form(form)
        self.assertEqual(pairs, [
            {"key": "Invoice number", "value": "INV-001"},
            {"key": "PO number", "value": ""},           # printed blank stays blank
            {"key": "Shipping method", "value": "Air"},  # selected option label
            {"key": "Name", "value": "ACME Corp"},       # innermost-key rule
            {"key": "Signature", "value": "J. Doe"},
        ])
        self.assertEqual(tables, ["<table><tr><td>Qty</td><td>2</td></tr></table>"])

    def test_native_forms_scorer_branch_is_registry_derived(self):
        from evaluation.kv_schema_code import engine_pairs

        so = {"forms": [{"key": "Invoice number", "value": "123"},
                        {"key": "Total", "value": ""}],
              "tables": [{"html": "<table><tr><td>Date</td><td>2026-11-29</td></tr></table>"}]}
        for engine in ("textract_structured", "extend_parse_2_5"):
            with self.subTest(engine=engine):
                pairs, how = engine_pairs(engine, "ignored free text", so)
                self.assertIn(["Invoice number", "123"], pairs)
                self.assertIn(["Total", ""], pairs)
                self.assertIn(["Date", "2026-11-29"], pairs)  # 2-col table cells
                self.assertIn("native form pairs", how)
        # A prompted-KV engine still parses its JSON answer, never forms.
        pairs, _ = engine_pairs("nanonets_ocr_3", '{"Invoice number": "123"}', so)
        self.assertEqual(pairs, [["Invoice number", "123"]])
        # A native-KV engine's PROMPTED schema reply carries no forms - it is
        # ordinary JSON and must parse as such (run 20261130T095852Z scored
        # every extend schema field "missing" before this guard existed).
        schema_so = {"extract_metadata": {}, "key_aliases": []}
        pairs, how = engine_pairs("extend_parse_2_5",
                                  '{"Invoice no": "97159829"}', schema_so)
        self.assertEqual(pairs, [["Invoice no", "97159829"]])
        self.assertNotIn("native form pairs", how)

    def test_extend_parse_and_extract_requests_and_outputs(self):
        from runners.base import OCRTask
        from runners.extend_runner import ExtendRunner

        runner = ExtendRunner.__new__(ExtendRunner)
        runner._upload = Mock(return_value={"id": "file_1"})
        captured = {}

        def create_run(endpoint, payload):
            captured[endpoint] = payload
            return {"id": "run_1"}

        runner._create_run = Mock(side_effect=create_run)
        form = [{"type": "key", "content": "Invoice number",
                 "children": [{"type": "text_field", "content": "123", "children": []}]}]
        parse_run = {
            "id": "run_1", "status": "PROCESSED", "cacheHit": False,
            "metrics": {"pageCount": 1, "processingTimeMs": 900},
            "usage": {"credits": 1, "totalCredits": 1},
            "output": {
                "chunks": [{"content": "# Invoice", "blocks": [
                    {"type": "table", "id": "b1",
                     "content": "<table><tr><td>9</td></tr></table>"},
                    {"type": "key_value", "id": "b2",
                     "details": {"form": form}},
                ]}],
                "ocr": {"words": [{"content": "Invoice",
                                   "boundingBox": {"left": 1, "top": 2,
                                                   "right": 3, "bottom": 4}}]},
                "metadata": {"pages": [{"number": 1, "rotationApplied": 0,
                                        "originalPageWidth": 612,
                                        "originalPageHeight": 792, "dpi": 200}]},
            },
        }
        runner._poll = Mock(return_value=parse_run)
        result = runner.run(Path("page.png"))
        config = captured["parse_runs"]["config"]
        self.assertEqual(config["engineVersion"], "2.5.0")
        self.assertTrue(config["blockOptions"]["keyValue"]["structuredOutputEnabled"])
        self.assertEqual(config["blockOptions"]["tables"]["targetFormat"], "html")
        self.assertTrue(config["advancedOptions"]["returnOcr"]["words"])
        self.assertFalse(config["useCache"])
        self.assertEqual(result.raw_text, "# Invoice")
        self.assertEqual(result.structured_output["forms"],
                         [{"key": "Invoice number", "value": "123"}])
        self.assertEqual(result.structured_output["tables"][0]["html"],
                         "<table><tr><td>9</td></tr></table>")
        # Raw word boxes persisted, no normalised geometry until probe E1.
        self.assertIn("ocr_words_raw", result.structured_output)
        self.assertNotIn("words", result.structured_output)
        self.assertEqual(result.cost_per_page, .01)
        self.assertIsNone(result.error)

        extract_run = {"id": "run_1", "status": "PROCESSED",
                       "usage": {"totalCredits": 4},
                       "output": {"value": {"Invoice number": "123"},
                                  "metadata": {"citations": []}}}
        runner._poll = Mock(return_value=extract_run)
        # Multi-type unions are omitted (the nuextract3 ruling; Extend 400s
        # on them server-side); nullable single types pass through untouched.
        union_schema = {"type": "object",
                        "required": ["Invoice number", "Signed"],
                        "properties": {
                            "Invoice number": {"type": ["string", "null"]},
                            "Signed": {"type": ["string", "boolean", "null"]},
                            "Lines": {"type": "array", "items": {
                                "type": "object", "properties": {
                                    "Amount": {"type": ["number", "null"]},
                                    "Paid": {"type": ["boolean", "string"]}}}}}}
        result = runner.run(Path("page.png"), OCRTask("schema", "ignored", union_schema))
        sent_schema = captured["extract_runs"]["config"]["schema"]
        self.assertEqual(set(sent_schema["properties"]), {"Invoice number", "Lines"})
        self.assertEqual(sent_schema["required"], ["Invoice number"])
        self.assertEqual(set(sent_schema["properties"]["Lines"]["items"]["properties"]),
                         {"Amount"})
        self.assertEqual(result.metadata["omitted_union_fields"],
                         ["Signed", "Lines.[].Paid"])
        result = runner.run(Path("page.png"), OCRTask("schema", "ignored", SCHEMA))
        self.assertEqual(captured["extract_runs"]["config"]["schema"], SCHEMA)
        self.assertEqual(result.metadata["omitted_union_fields"], [])
        self.assertEqual(captured["extract_runs"]["config"]["baseVersion"], "4.11.0")
        self.assertEqual(json.loads(result.raw_text), {"Invoice number": "123"})
        self.assertTrue(result.metadata["sent"]["schema_separately"])
        self.assertEqual(result.cost_per_page, .04)
        # A failed run keeps its reason; free-text tasks are refused.
        runner._poll = Mock(return_value={"id": "run_1", "status": "FAILED",
                                          "failureReason": "OCR_ERROR",
                                          "failureMessage": "could not read"})
        self.assertIn("OCR_ERROR", runner.run(Path("page.png")).error)
        with self.assertRaises(ValueError):
            runner.run(Path("page.png"), OCRTask("key_value", "extract"))

    def test_extend_key_aliasing_round_trips_printed_labels(self):
        from runners.base import OCRTask
        from runners.extend_runner import ExtendRunner

        runner = ExtendRunner.__new__(ExtendRunner)
        runner._upload = Mock(return_value={"id": "file_1"})
        captured = {}
        runner._create_run = Mock(side_effect=lambda ep, payload:
                                  captured.update({ep: payload}) or {"id": "run_1"})
        # The server's own output uses the LEGAL keys; the runner must map
        # them back to the printed labels before the reply is scored.
        runner._poll = Mock(return_value={
            "id": "run_1", "status": "PROCESSED", "usage": {"totalCredits": 4},
            "output": {"value": {"Item 1 - Item": "NASI", "Total (RM)": "9.00",
                                 "Lines": [{"Qty-": "2"}]},
                       "metadata": {}}})
        schema = {"type": "object", "properties": {
            "Item 1 — Item": {"type": ["string", "null"]},
            "Total (RM)": {"type": ["string", "null"]},     # parens are charset-legal
            "Lines": {"type": "array", "items": {"type": "object", "properties": {
                "Qty#": {"type": ["string", "null"]}}}},
        }, "required": ["Item 1 — Item"]}
        result = runner.run(Path("page.png"), OCRTask("schema", "ignored", schema))
        sent = captured["extract_runs"]["config"]["schema"]
        # Disallowed characters become "-" in the key itself (the charset rule
        # applies to extend:name values too, so no name override is sent);
        # keys already in the charset go untouched.
        self.assertIn("Item 1 - Item", sent["properties"])
        self.assertNotIn("extend:name", sent["properties"]["Item 1 - Item"])
        self.assertEqual(sent["required"], ["Item 1 - Item"])
        self.assertIn("Total (RM)", sent["properties"])
        self.assertIn("Qty-", sent["properties"]["Lines"]["items"]["properties"])
        answer = json.loads(result.raw_text)
        self.assertEqual(answer["Item 1 — Item"], "NASI")
        self.assertEqual(answer["Total (RM)"], "9.00")
        self.assertEqual(answer["Lines"], [{"Qty#": "2"}])
        aliases = result.structured_output["key_aliases"]
        self.assertIn({"safe": "Item 1 - Item", "original": "Item 1 — Item"}, aliases)
        self.assertIn({"safe": "Lines.[].Qty-", "original": "Lines.[].Qty#"}, aliases)

    def test_azure_layout_reply_feeds_five_legs_from_one_call(self):
        from runners.base import OCRTask
        from runners.azure_di_runner import AzureDIRunner

        runner = AzureDIRunner.__new__(AzureDIRunner)
        runner._submit = Mock(return_value="https://r.cognitiveservices.azure.com/op/1")
        table = "<table><tr><td>Amount</td><td>9</td></tr></table>"
        runner._poll = Mock(return_value={
            "status": "succeeded",
            "analyzeResult": {
                "apiVersion": "2024-11-30", "modelId": "prebuilt-layout",
                "content": "# Invoice\n\n" + table,
                "keyValuePairs": [
                    {"key": {"content": "Invoice number"},
                     "value": {"content": "123"}, "confidence": .98},
                    {"key": {"content": "PO number"}},   # no value block = blank
                ],
                "pages": [{"pageNumber": 1, "unit": "pixel", "angle": 0.1,
                           "width": 100, "height": 200,
                           "words": [{"content": "Invoice",
                                      "polygon": [10, 20, 80, 20, 80, 40, 10, 40],
                                      "confidence": .99}]}],
            },
        })
        result = runner.run(Path("page.png"))
        self.assertTrue(result.raw_text.startswith("# Invoice"))
        self.assertEqual(result.structured_output["tables"][0]["html"], table)
        self.assertEqual(result.structured_output["forms"][0],
                         {"key": "Invoice number", "value": "123", "confidence": .98})
        self.assertEqual(result.structured_output["forms"][1]["value"], "")
        self.assertEqual(result.structured_output["words"][0]["bbox"], [.1, .1, .8, .2])
        self.assertEqual(result.structured_output["geometry_granularity"], "word")
        self.assertIsNone(result.error)
        self.assertEqual(result.cost_per_page, .01)
        # The native-forms scorer branch picks these up via the registry.
        from evaluation.kv_schema_code import engine_pairs
        pairs, how = engine_pairs("azure_di", "", result.structured_output)
        self.assertIn(["Invoice number", "123"], pairs)
        self.assertIn(["Amount", "9"], pairs)
        self.assertIn("native form pairs", how)
        # Failure states and task refusal.
        runner._poll = Mock(return_value={"status": "failed",
                                          "error": {"code": "InvalidImage"}})
        self.assertIn("failed", runner.run_safe(Path("page.png")).error)
        with self.assertRaises(ValueError):
            runner.run(Path("page.png"), OCRTask("schema", "x", SCHEMA))

    def test_google_form_parser_anchors_tables_and_tokens(self):
        from runners.base import OCRTask
        from runners.google_docai_runner import GoogleFormParserRunner

        runner = GoogleFormParserRunner.__new__(GoogleFormParserRunner)
        runner._pinned_version = Mock(
            return_value="projects/p/locations/eu/processors/x/processorVersions/pretrained-form-parser-v2.1")
        text = "Invoice number 123 Amount 9"
        anchor = lambda a, b: {"textSegments": [{"startIndex": a, "endIndex": b}]}
        runner._process = Mock(return_value={"document": {
            "text": text,
            "pages": [{
                "pageNumber": 1,
                "formFields": [{"fieldName": {"textAnchor": anchor(0, 14),
                                              "confidence": .97},
                                "fieldValue": {"textAnchor": anchor(15, 18)}}],
                "tables": [{"headerRows": [{"cells": [
                                {"layout": {"textAnchor": anchor(19, 25)}}]}],
                            "bodyRows": [{"cells": [
                                {"layout": {"textAnchor": anchor(26, 27)},
                                 "colSpan": 2}]}]}],
                "tokens": [{"layout": {"textAnchor": anchor(0, 7), "confidence": .99,
                                       "boundingPoly": {"normalizedVertices": [
                                           {"x": .1, "y": .1}, {"x": .4, "y": .1},
                                           {"x": .4, "y": .2}, {"x": .1, "y": .2}]}}}],
            }],
        }})
        result = runner.run(Path("page.png"))
        self.assertEqual(result.raw_text, text)
        self.assertEqual(result.structured_output["forms"][0],
                         {"key": "Invoice number", "value": "123", "confidence": .97})
        self.assertEqual(result.structured_output["tables"][0]["html"],
                         '<table><tr><th>Amount</th></tr><tr><td colspan="2">9</td></tr></table>')
        self.assertEqual(result.structured_output["words"][0],
                         {"text": "Invoice", "bbox": [.1, .1, .4, .2], "confidence": .99})
        self.assertIn("pretrained-form-parser", result.model_version)
        self.assertIsNone(result.error)
        self.assertEqual(result.cost_per_page, .03)
        # Scored through the shared native-forms branch; tasks are refused.
        from evaluation.kv_schema_code import engine_pairs
        pairs, how = engine_pairs("google_form_parser", "", result.structured_output)
        self.assertIn(["Invoice number", "123"], pairs)
        self.assertIn("native form pairs", how)
        with self.assertRaises(ValueError):
            runner.run(Path("page.png"), OCRTask("key_value", "extract"))

    def test_mathpix_multipart_options_separate_layout_from_words(self):
        from runners.base import OCRTask
        from runners.mathpix_runner import MathpixRunner, GEOMETRY_SENTINEL
        runner = MathpixRunner.__new__(MathpixRunner)
        runner._app_id, runner._app_key = "test-id", "test-key"
        runner._prepare_upload = Mock(return_value=(b"image", "page.png", "image/png", {}))
        reply = {"text": "Invoice", "image_width": 100, "image_height": 200, "word_data": []}
        with patch("requests.post", return_value=self.response(reply)) as post:
            runner.run(Path("page.png"))
            layout = json.loads(post.call_args.kwargs["data"]["options_json"])
            self.assertTrue(layout["enable_document_layout"])
            self.assertNotIn("include_word_data", layout)
            runner.run(Path("page.png"), OCRTask("geometry", GEOMETRY_SENTINEL))
            words = json.loads(post.call_args.kwargs["data"]["options_json"])
            self.assertFalse(words["enable_document_layout"])
            self.assertTrue(words["include_word_data"])
            self.assertEqual(post.call_args.kwargs["files"]["file"], ("page.png", b"image", "image/png"))
            self.assertEqual(post.call_args.kwargs["headers"], {"app_id": "test-id", "app_key": "test-key"})
            self.assertFalse(post.call_args.kwargs["allow_redirects"])
            self.assertNotIn("prompt", words)

    def test_datalab_poll_failure_keeps_accepted_job_for_recovery(self):
        runner = self.datalab()
        submit = {"request_id": "accepted-job", "request_check_url": "https://www.datalab.to/check"}
        runner._submit = Mock(return_value=submit)
        runner._poll = Mock(side_effect=TimeoutError("result not ready"))
        result = runner.run_safe(Path("unused"))
        self.assertIn("result not ready", result.error)
        self.assertEqual(result.raw_response["submit"], submit)
        self.assertEqual(result.metadata["request_id"], "accepted-job")
        self.assertIn("unknown", result.metadata["billing_basis"])
        runner._submit.assert_called_once()

    def test_mathpix_provider_errors_are_visible_in_saved_result(self):
        from runners.mathpix_runner import MathpixRunner
        runner = MathpixRunner.__new__(MathpixRunner)
        runner._app_id, runner._app_key = "test-id", "test-key"
        runner._prepare_upload = Mock(return_value=(b"image", "page.png", "image/png", {}))
        for status, body in ((200, {"error": "low confidence", "request_id": "trace"}),
                             (401, {"error": "bad key"}), (200, ["unexpected array"])):
            with self.subTest(status=status, body=body), patch("requests.post", return_value=self.response(body, status)):
                result = runner.run_safe(Path("page.png"))
                self.assertIsNotNone(result.error)
                self.assertEqual(result.raw_response, body if isinstance(body, dict) else {"response": body})
                self.assertEqual(result.metadata["http_status"], status)

    def test_mathpix_missing_word_frame_and_rotation_are_errors(self):
        from runners.base import OCRTask
        from runners.mathpix_runner import MathpixRunner, GEOMETRY_SENTINEL
        runner = MathpixRunner.__new__(MathpixRunner)
        runner._prepare_upload = Mock(return_value=(b"image", "page.png", "image/png", {}))
        for reply in ({"word_data": []}, {"image_width": 100, "image_height": 200},
                      {"image_width": 100, "image_height": 200, "word_data": [], "auto_rotate_degrees": 90}):
            with self.subTest(reply=reply):
                runner._post = Mock(return_value=reply)
                result = runner.run_safe(Path("page.png"), OCRTask("geometry", GEOMETRY_SENTINEL))
                self.assertTrue(result.error)
                self.assertNotIn("words", result.structured_output)

    def test_mathpix_scoring_uses_native_html_instead_of_mmd_latex(self):
        from runners.mathpix_runner import MathpixRunner
        from evaluation.markdown_leg import markdown_for_scoring, parse_blocks
        from evaluation.metrics import normalize_text
        runner = MathpixRunner.__new__(MathpixRunner)
        runner._prepare_upload = Mock(return_value=(b"image", "page.png", "image/png", {}))
        html = '<h1>Invoice</h1><ul><li>Keep receipt</li></ul><table><tr><td>Amount</td><td>9</td></tr></table>'
        raw = r'\section*{Invoice}\begin{itemize}\item Keep receipt\end{itemize}'
        runner._post = Mock(return_value={"text": raw, "html": html, "data": [
            {"type": "html", "value": "<table><tr><td>Amount</td><td>9</td></tr></table>"}]})
        result = runner.run(Path("page.png"))
        rendered = markdown_for_scoring(result.raw_text, "mathpix", result.structured_output)
        self.assertEqual([b.kind for b in parse_blocks(rendered)], ["heading", "list_item", "table_row"])
        self.assertEqual(normalize_text(result.raw_text), "invoice keep receipt amount 9")
        self.assertEqual(result.structured_output["raw_model_output"], raw)
        self.assertEqual(result.raw_response["text"], raw)
        self.assertEqual(len(result.structured_output["tables"]), 1)

    def test_mathpix_upload_keeps_pixels_and_applies_exif_without_resize(self):
        from PIL import Image, ImageOps
        from runners.mathpix_runner import MathpixRunner
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "page.jpg"
            exif = Image.Exif()
            exif[0x0112] = 6
            Image.new("RGB", (12, 24), "red").save(path, exif=exif)
            data, name, mime, prep = MathpixRunner._prepare_upload(path)
            with Image.open(path) as original, Image.open(io.BytesIO(data)) as uploaded:
                expected = ImageOps.exif_transpose(original)
                self.assertEqual(uploaded.size, (24, 12))
                self.assertEqual(uploaded.tobytes(), expected.tobytes())
            self.assertFalse(prep["resampled"])
            self.assertEqual(mime, "image/png")
            with patch("runners.mathpix_runner.MAX_UPLOAD_BYTES", 1), self.assertRaisesRegex(ValueError, "not downscaled"):
                MathpixRunner._prepare_upload(path)


class ModalOutputAdaptersTest(unittest.TestCase):
    def test_deepseek_and_dots_keep_text_tables_and_normalized_blocks(self):
        from modal_apps import deepseek_ocr_2_app as ds, dots_mocr_app as dots

        raw = ("<|ref|>text<|/ref|><|det|>[[0, 0, 999, 499.5]]<|/det|>\nInvoice 123\n"
               "<|ref|>image<|/ref|><|det|>[[0, 500, 999, 999]]<|/det|>\n")
        text, so = ds._parse_grounding(raw)
        self.assertIn("Invoice 123", text)
        self.assertEqual(len(so["text_regions"]), 1)
        self.assertEqual(so["text_regions"][0]["bbox"], [0, 0, 1, .5])
        h, w = dots._smart_resize(1400, 1000)
        table = "<table><tr><td>9</td></tr></table>"
        raw = json.dumps([{"category": "Page-header", "text": "Invoice 123", "bbox": [0, 0, w, h / 2]},
                          {"category": "Table", "text": table, "bbox": [0, h / 2, w, h]}])
        text, so = dots._convert_layout(raw, 1000, 1400)
        self.assertIn("Invoice 123", text)
        self.assertEqual(so["tables"][0]["html"], table)
        self.assertEqual(so["text_regions"][0]["bbox"], [0, 0, 1, .5])

    def test_mineru_and_teleocr_keep_furniture_and_table_blocks(self):
        from modal_apps import mineru_4_standard_app as mineru, teleocr_app as tele

        table = "<table><tr><td>Total</td><td>9</td></tr></table>"
        block = lambda kind, content: SimpleNamespace(type=kind, content=content, bbox=[0, 0, 1, .5])
        page = SimpleNamespace(page_idx=0, blocks=[block("header", "Invoice 123"),
                               block("table", [block("table_body", table)])])
        result = SimpleNamespace(pages=[page], to_dict=lambda: {"native": True})
        so = mineru._middle_to_structured(result, "default view", (100, 200))
        self.assertEqual(so["tables"][0]["html"], table)
        self.assertEqual([r["text"] for r in so["text_regions"]], ["Invoice 123", "Total\t9"])
        so = tele._blocks_to_structured([[{"type": "footer", "content": "Retain receipt",
                                           "bbox": [0, .9, 1, 1]},
                                          {"type": "table", "content": table, "bbox": [0, 0, 1, .5]}]])
        self.assertEqual(so["tables"][0]["html"], table)
        self.assertEqual(so["text_regions"][0]["text"], "Retain receipt")

    def test_chandra_and_surya_keep_extraction_and_block_contracts(self):
        from modal_apps import chandra_ocr_2_app as chandra, surya_ocr_2_app as surya

        raw = '{"Invoice number":"123"}'
        item = {"prompt": "schema ask", "response_format": {"type": "json_object"}}
        completion = {"choices": [{"message": {"content": raw}, "finish_reason": "length"}],
                      "usage": {"completion_tokens": 9}}
        fake = SimpleNamespace(_tokenizer=SimpleNamespace(encode=lambda p: [1]))
        with patch.dict(sys.modules, {
            "chandra.model.util": SimpleNamespace(scale_to_fit=lambda image: image),
            "chandra.model.vllm": SimpleNamespace(image_to_base64=lambda image: "encoded"),
        }), patch("urllib.request.urlopen") as request:
            request.return_value.__enter__.return_value = io.BytesIO(json.dumps(completion).encode())
            result = chandra.ChandraOCR2Inference._extract_direct(fake, item, None, 1)
        self.assertEqual(result["raw_text"], raw)
        self.assertTrue(result["structured_output"]["response_format_applied"])
        self.assertEqual(result["structured_output"]["generation"]["finish_reason"], "length")
        sent = json.loads(request.call_args.args[0].data)
        self.assertEqual(sent["response_format"], item["response_format"])
        self.assertEqual(surya._json_guided({"type": "json_schema", "json_schema": {"schema": SCHEMA}}), SCHEMA)
        self.assertEqual(surya._json_guided({"type": "json_object"}), {"type": "object"})
        self.assertEqual(chandra._norm_bbox([10, 20, 80, 40], 100, 200), [.1, .1, .8, .2])
        self.assertEqual(surya._norm_poly([[10, 20], [80, 40]], 100, 200)[0], [.1, .1, .8, .2])

    def test_ovis_keeps_unmodified_extraction_and_raw_conversion(self):
        from modal_apps import ovisocr2_app as ovis

        table = "<table><tr><td>9</td></tr></table>"
        raw = 'Invoice 123\n\n<img src="images/bbox_0_0_10_10.jpg" />\n\n' + table
        completion = SimpleNamespace(text=raw, finish_reason="stop", stop_reason=None, token_ids=[1])
        out = SimpleNamespace(outputs=[completion], prompt_token_ids=[2])
        meta = {"image_size": [100, 200], "is_conversion": True, "response_format": None,
                "prompt_used": ovis.OCR_PROMPT, "document_path": "page.png"}
        result = ovis.OvisOCR2Inference._to_item(None, out, meta)
        self.assertEqual(result["structured_output"]["raw_model_output"], raw)
        self.assertEqual(result["structured_output"]["tables"][0]["html"], table)
        self.assertNotIn("text_regions", result["structured_output"])
        meta["is_conversion"] = False
        completion.text = '{"Invoice number":"123"}'
        result = ovis.OvisOCR2Inference._to_item(None, out, meta)
        self.assertEqual(result["raw_text"], completion.text)

    def test_lighton_request_is_image_only_and_keeps_tables(self):
        from modal_apps import lighton_ocr_2_app as lighton

        table = "<table><tr><td>9</td></tr></table>"
        body = {"choices": [{"message": {"content": table}, "finish_reason": "stop"}]}
        reply = Mock()
        reply.__enter__ = Mock(return_value=SimpleNamespace(read=lambda: json.dumps(body).encode()))
        reply.__exit__ = Mock(return_value=False)
        with patch.object(lighton, "_png_b64_and_size", return_value=("ZmFrZQ==", [100, 200])), \
                patch("urllib.request.urlopen", return_value=reply) as send:
            result = lighton.LightOnOCR2Inference._convert(None, b"fake", "page.png")
        request = json.loads(send.call_args.args[0].data)
        self.assertEqual([p["type"] for p in request["messages"][0]["content"]], ["image_url"])
        self.assertEqual(result["structured_output"]["tables"][0]["html"], table)

    def test_indra_word_boxes_views_and_rotation_refusal(self):
        from modal_apps.indra_ocr_app import _page_to_item

        table = "<table><tr><td>Amount</td><td>9</td></tr></table>"
        word = SimpleNamespace(box=[10, 20, 40, 40], text="Invoice")
        line = SimpleNamespace(box=[10, 20, 80, 40], text="Invoice 123",
                               conf=.9, words=[word, SimpleNamespace(box=[50, 20, 80, 40], text="123")])
        page = SimpleNamespace(
            source="ocr", note="", rotation=0, skew=0.0, vertical=False,
            timings={"total_ms": 212.0}, markdown="## Invoice\n\n" + table,
            blocks=[{"label": "Page-Header", "bbox": [0, 0, 100, 10], "text": "ACME Corp"}],
            lines=[line], text="Invoice 123")
        out = _page_to_item(page, 100, 200, "pinned-test")
        self.assertEqual(out["raw_text"], "Invoice 123")       # plain view
        self.assertEqual(out["structured_output"]["markdown"], page.markdown)
        self.assertEqual(out["structured_output"]["tables"][0]["html"], table)
        self.assertEqual(out["structured_output"]["words"][0]["bbox"], [.1, .1, .4, .2])
        self.assertEqual(out["structured_output"]["geometry_granularity"], "word")
        self.assertEqual(out["structured_output"]["blocks"][0]["text"], "ACME Corp")
        self.assertIsNone(out["error"])
        # A line without words demotes geometry to the line fallback.
        page.lines = [line, SimpleNamespace(box=[10, 60, 80, 80], text="No words",
                                            conf=.8, words=None)]
        out = _page_to_item(page, 100, 200, "pinned-test")
        self.assertEqual(out["structured_output"]["geometry_granularity"], "line")
        self.assertEqual(len(out["structured_output"]["partial_word_boxes"]), 2)
        # A turned page's boxes are in the wrong frame: geometry refused.
        page.rotation = 90
        out = _page_to_item(page, 100, 200, "pinned-test")
        self.assertIn("geometry_error", out["structured_output"])
        self.assertNotIn("words", out["structured_output"])
        self.assertNotIn("text_regions", out["structured_output"])
        # A failed page keeps its note as the error.
        failed = SimpleNamespace(source="error", note="PdfiumError: broken")
        out = _page_to_item(failed, 100, 200, "pinned-test")
        self.assertIn("broken", out["error"])
        self.assertEqual(out["raw_text"], "")

    def test_ocria_page_frame_words_and_error_paths(self):
        from modal_apps.ocria_nano_app import _result_to_item

        word = SimpleNamespace(text="Invoice", x=10, y=20, width=30, height=20)
        item = SimpleNamespace(text="Invoice 123", x=10, y=20, width=70, height=20,
                               confidence=.9,
                               words=[word, SimpleNamespace(text="123", x=50, y=20,
                                                            width=30, height=20)])
        page = SimpleNamespace(width=100.0, height=200.0, text="Invoice 123",
                               markdown="## Invoice\n\n| a | b |\n|---|---|\n| 1 | 2 |",
                               text_items=[item])
        result = SimpleNamespace(pages=[page], text="Invoice 123", page_errors=[])
        out = _result_to_item(result, "pinned-test")
        self.assertEqual(out["raw_text"], "Invoice 123")
        self.assertEqual(out["structured_output"]["markdown"], page.markdown)
        self.assertEqual(out["structured_output"]["words"][0]["bbox"], [.1, .1, .4, .2])
        self.assertEqual(out["structured_output"]["geometry_granularity"], "word")
        self.assertNotIn("tables", out["structured_output"])  # pipe tables stay in markdown
        self.assertIsNone(out["error"])
        # A spanning-cells table comes out as embedded HTML and is collected.
        table = "<table><tr><td>Amount</td><td>9</td></tr></table>"
        page.markdown = "## Invoice\n\n" + table
        out = _result_to_item(result, "pinned-test")
        self.assertEqual(out["structured_output"]["tables"][0]["html"], table)
        # An item without words demotes geometry to the line fallback.
        page.text_items = [item, SimpleNamespace(text="No words", x=10, y=60,
                                                 width=70, height=20,
                                                 confidence=None, words=[])]
        out = _result_to_item(result, "pinned-test")
        self.assertEqual(out["structured_output"]["geometry_granularity"], "line")
        # Page errors surface; no pages is an error item.
        result.page_errors = [SimpleNamespace(page_num=1, message="render failed")]
        out = _result_to_item(result, "pinned-test")
        self.assertIn("render failed", out["error"])
        self.assertTrue(out["raw_text"])  # partial content is kept with the error
        out = _result_to_item(SimpleNamespace(pages=[], text="", page_errors=[]),
                              "pinned-test")
        self.assertIn("no pages", out["error"])

    def test_rapid_word_boxes_and_line_fallback(self):
        from PIL import Image
        from modal_apps import rapidocr_app as rapid

        png = io.BytesIO()
        Image.new("RGB", (100, 200), "white").save(png, "PNG")
        quad = [[10, 20], [80, 20], [80, 40], [10, 40]]
        out = SimpleNamespace(txts=("Invoice",), boxes=[SimpleNamespace(tolist=lambda: quad)],
                              scores=(.9,), word_results=[[("Invoice", .9, quad)]], elapse_list=[])
        adapter = SimpleNamespace(_engine=lambda *a, **kw: out, _config={}, _models={},
                                  _runtime={}, _versions={}, _model_version=lambda: "pinned-test")
        result = rapid.RapidOCRInference._recognise(adapter, png.getvalue())
        self.assertEqual(result["structured_output"]["words"][0]["bbox"], [.1, .1, .8, .2])
        out.word_results = []
        result = rapid.RapidOCRInference._recognise(adapter, png.getvalue())
        self.assertEqual(result["structured_output"]["geometry_granularity"], "line")
        self.assertEqual(result["raw_text"], "Invoice")

    def test_smoke_rejects_error_empty_and_nonfinite_results(self):
        for reply, seconds, expected in (
            ({"raw_text": "", "error": "CUDA out of memory"}, 1.0, False),
            ({"raw_text": "", "error": None}, 1.0, False),
            ({"raw_text": "TEST 123", "error": None}, float("inf"), False),
            ({"raw_text": "TEST 123", "error": None}, 1.0, True),
        ):
            with self.subTest(reply=reply, seconds=seconds):
                remote = Mock(return_value={"results": [reply], "batch_gpu_seconds": seconds})
                cls = Mock(return_value=SimpleNamespace(
                    run_ocr_batch=SimpleNamespace(remote=remote)))
                with patch("modal.Cls.from_name", return_value=cls), redirect_stdout(io.StringIO()):
                    self.assertEqual(smoke_test("rapidocr", "mock-app", "MockClass"), expected)


if __name__ == "__main__":
    unittest.main()
