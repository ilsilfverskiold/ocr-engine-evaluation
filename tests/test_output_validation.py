"""Acceptance checks against both synthetic edge cases and saved live failures."""

import json
from pathlib import Path

import pytest

from evaluation.output_validation import validate_call

ROOT = Path(__file__).resolve().parents[1]


def call(text='{"name":"Alice"}', **extra):
    return {"raw_text": text, "legs_fed": ["schema"],
            "json_schema": {"type": "object", "required": ["name"],
                            "properties": {"name": {"type": "string"}},
                            "additionalProperties": False}, **extra}


@pytest.mark.parametrize("text,code", [
    ('{"name":', "invalid_json"), ('```json\n{"name":"Alice"}\n```', "invalid_json"),
    ('{"name":NaN}', "invalid_json"), ('{"name":"Alice","name":"Bob"}', "invalid_json"),
    ('[]', "schema_mismatch"), ('{}', "schema_mismatch"),
    ('{"name":null}', "schema_mismatch"),
    ('{"name":"Alice","invented":1}', "schema_mismatch"),
])
def test_invalid_answers_are_not_repaired(text, code):
    assert code in {i["code"] for i in validate_call(call(text))["issues"]}


def test_valid_schema_does_not_claim_correct_values():
    result = validate_call(call())
    assert result["status"] == "checks_passed"
    assert result["content_accuracy"] == "not established by these checks"


def test_valid_json_with_length_stop_still_fails():
    result = validate_call(call(raw_response={"choices": [{"finish_reason": "length"}]}))
    assert result["valid_json"] is True
    assert result["status"] == "failed"


def test_library_failure_with_nonempty_text_is_not_success():
    result = validate_call(call(structured_output={"generation": {"error": True}}))
    assert result["issues"][0]["code"] == "generation_error"


def test_tokens_estimate_is_not_reported_as_confirmed_truncation():
    result = validate_call(call(structured_output={"generation": {"possible_truncation": True}}))
    assert {i["code"] for i in result["issues"]} == {"possible_truncation"}


def test_generated_text_cannot_spoof_metadata():
    result = validate_call({"raw_text": '{"finish_reason":"length"}', "legs_fed": ["text"],
                            "raw_response": {"text": '{"finish_reason":"length"}'}})
    assert result["status"] == "checks_passed"


@pytest.mark.parametrize("run,engine,doc,pass_name,code", [
    # Live pins follow the evidence: moved off the deleted 20261018 preflight
    # trees (2026-11-29), then off the removed 20261030T094932Z collection
    # (2026-11-30) to the published saturation run's saved calls showing the
    # same failure classes.
    ("20261130T145600Z", "ovisocr3", "invoice_000", "key_value", "truncated"),
    ("20261130T145600Z", "opendoc", "newspaper_002", "default", "truncated"),
    ("20261130T145600Z", "deepseek_ocr", "lease_000", "key_value", "truncated"),
    ("reconciled_outputs", "mistral_ocr_4_1", "payslip_002", "schema", "schema_mismatch"),
    ("20261130T145600Z", "surya_ocr_2", "sroie_004", "key_value", "possible_truncation"),
])
def test_saved_live_failures_remain_visible(run, engine, doc, pass_name, code):
    path, = (ROOT / "results/ocr_outputs" / run).glob(f"*{doc}/{engine}/{pass_name}.call.json")
    result = validate_call(json.loads(path.read_text()))
    assert code in {i["code"] for i in result["issues"]}


@pytest.mark.parametrize("score,exit_code,applicable,pending", [(0.2, 1, True, 0), (None, 1, True, 0),
                                                             (0.99, 0, True, 0), (None, 1, False, 2), (None, 0, False, 0)])
def test_acceptance_gate_does_not_confuse_valid_json_with_field_accuracy(tmp_path, monkeypatch, capsys, score, exit_code, applicable, pending):
    from scripts import audit_outputs
    monkeypatch.setattr(audit_outputs, "ROOT", tmp_path)
    monkeypatch.setattr("sys.argv", ["audit_outputs", "--runs", "test", "--min-score", "0.95"])
    folder = tmp_path / "results/ocr_outputs/test/easy__receipt__page/engine"
    folder.mkdir(parents=True)
    (folder / "schema.call.json").write_text(json.dumps(call(engine="engine", document="page.png")))
    runs = tmp_path / "results/runs"
    runs.mkdir(parents=True)
    (runs / "test_results.jsonl").write_text(json.dumps({"engine_name": "engine", "document_path": "page.png",
                                                       "leg": "schema", "applicable": applicable, "score": score,
                                                       "metrics": {"kv_pending_key_review": pending}}) + "\n")
    assert audit_outputs.main() == exit_code
    output = json.loads(capsys.readouterr().out)
    assert output["valid_json"] is True
    assert (output["status"] == "failed") == bool(exit_code)
