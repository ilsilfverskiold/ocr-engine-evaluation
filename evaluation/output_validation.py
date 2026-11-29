"""Validate saved responses without repairing them or claiming factual accuracy."""

from __future__ import annotations

import json

from jsonschema.validators import validator_for


def _objects(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _objects(child)
    elif isinstance(value, list):
        for child in value:
            yield from _objects(child)


def validate_call(call: dict) -> dict:
    """Transport and format checks; a clean result still needs content scoring.

    Inspect provider metadata, never strings inside the generated answer. A
    token-count estimate is reported separately from a confirmed length stop.
    JSON must parse exactly as returned: no fence removal or partial repair.
    """
    issues = []

    def add(code, message):
        if not any(i["code"] == code for i in issues):
            issues.append({"code": code, "message": message})

    if call.get("error"):
        add("request_error", str(call["error"]))
    text = call.get("raw_text") or ""
    if not text.strip():
        add("empty_output", "The response contains no text.")
    so = call.get("structured_output") or {}
    # raw_response retains the server reply; generation retains library signals.
    signals = list(_objects(call.get("raw_response"))) + list(_objects(so.get("generation")))
    for signal in signals:
        if (signal.get("finish_reason") in ("length", "max_tokens")
                or signal.get("stop_reason") == "max_tokens"
                or signal.get("finishReason") == "MAX_TOKENS"
                or signal.get("truncated") is True):
            add("truncated", "The provider reports an output/token limit stop.")
        if signal.get("possible_truncation") is True:
            add("possible_truncation", "The library did not expose a stop reason; its token count is near the output cap.")
    if (so.get("generation") or {}).get("error"):
        add("generation_error", "The model library flagged an error, even though it returned text.")

    legs = call.get("legs_fed") or []
    # Check as JSON only when the call asked for JSON: a native pipeline feeding
    # key_value (Textract FORMS) returns no JSON. Records without the field
    # fall back to their legs.
    if "response_format" in call:
        wants_json = call["response_format"] == "json"
    else:
        wants_json = any(l in legs for l in ("key_value", "schema"))
    valid_json = schema_valid = None
    if wants_json:
        try:
            # Python otherwise accepts NaN/Infinity, which JSON does not allow.
            def reject_constant(value):
                raise ValueError(f"Invalid JSON constant: {value}")

            def unique_keys(pairs):
                result = {}
                for key, value in pairs:
                    if key in result:
                        raise ValueError(f"Duplicate JSON key: {key}")
                    result[key] = value
                return result

            parsed = json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_keys)
            valid_json = True
        except (ValueError, TypeError) as exc:
            valid_json = False
            add("invalid_json", f"Not valid, unambiguous JSON as returned: {exc}")
        if valid_json and "key_value" in legs and not isinstance(parsed, dict):
            add("wrong_json_type", "Key/value extraction must return a JSON object.")
        schema = call.get("json_schema")
        if valid_json and "schema" in legs:
            if not isinstance(schema, dict):
                add("missing_schema", "The saved call has no schema to validate against.")
            else:
                validator = validator_for(schema)
                validator.check_schema(schema)
                errors = list(validator(schema).iter_errors(parsed))
                schema_valid = not errors
                for error in errors[:1]:
                    add("schema_mismatch", f"{list(error.path)}: {error.message}"[:1000])

    applied = so.get("response_format_applied")
    if applied is False and wants_json:
        add("constraint_not_applied", "The app records that the requested JSON constraint was not applied.")
    return {"status": "failed" if issues else "checks_passed", "issues": issues,
            "valid_json": valid_json, "schema_valid": schema_valid,
            "content_accuracy": "not established by these checks"}
