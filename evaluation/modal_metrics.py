"""Validate batch-amortized Modal latency and cost against recorded GPU time."""

from __future__ import annotations

from collections import defaultdict
import math

from modal_apps._shared import GPU_SECOND_RATES_USD
from runners.modal_runner import MODAL_ENGINES


def observed_latency(row: dict) -> float | None:
    """Historical amortized GPU time must not compete as request latency."""
    if row.get("client_wall_seconds") is not None or row.get("measurement_scope") == "modal_batch":
        return _positive_float(row.get("client_wall_seconds"))
    return _float(row.get("latency_seconds"))


def audit_modal_records(records: list[dict]) -> tuple[list[dict], list[str], bool]:
    """Return ``(engine summaries, errors, used_batch_measurements)``.

    Historical runs used per-request timing and have no ``measurement_scope``.
    They are left reportable, but are not treated as audited batch measurements.
    If a run contains any new batch records, every successful physical Modal
    call in that run must use the same auditable schema. Saved-call view replays
    carry their own scope and are not additional physical calls.
    """

    # A corrected view of a saved call is not a second GPU invocation. Its
    # physical batch remains in the original inference record.
    modal_rows = [
        row
        for row in records
        if row.get("engine_name") in MODAL_ENGINES
        and row.get("measurement_scope") != "replayed_saved_call"
    ]
    if not modal_rows:
        return [], [], False

    batch_rows = [
        row for row in modal_rows if row.get("measurement_scope") == "modal_batch"
    ]
    if not batch_rows:
        return [], [], False

    errors: list[str] = []
    legacy_rows = [r for r in modal_rows if r.get("measurement_scope") != "modal_batch" and not r.get("error")]
    if legacy_rows:
        errors.append(
            f"mixed Modal timing schemas: {len(batch_rows)} batch rows and "
            f"{len(legacy_rows)} legacy rows"
        )

    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in batch_rows:
        engine = row["engine_name"]
        batch_seconds = _positive_float(row.get("batch_gpu_seconds"))
        batch_size = _positive_int(row.get("batch_size"))
        batch_id = row.get("batch_id")
        if not batch_id:
            batch_id = f"legacy:{batch_seconds!r}:{batch_size!r}"
        grouped[(engine, batch_id)].append(row)

    engine_batches: dict[str, list[dict]] = defaultdict(list)
    for (engine, batch_id), rows in grouped.items():
        first = rows[0]
        batch_seconds = _positive_float(first.get("batch_gpu_seconds"))
        batch_size = _positive_int(first.get("batch_size"))
        if batch_seconds is None or batch_size is None:
            errors.append(f"{engine}/{batch_id}: invalid batch timer or batch size")
            continue

        if len(rows) > batch_size:
            errors.append(
                f"{engine}/{batch_id}: {len(rows)} records for "
                f"batch_size={batch_size} (more results than inputs)"
            )

        expected_gpu_type = str(first.get("gpu_type") or MODAL_ENGINES[engine][2]).upper()
        expected_rate = GPU_SECOND_RATES_USD.get(expected_gpu_type)
        if expected_rate is None:
            errors.append(f"{engine}/{batch_id}: unknown resource {expected_gpu_type}")
            continue
        expected_seconds = batch_seconds / batch_size
        expected_cost = expected_seconds * expected_rate

        for row in rows:
            prefix = f"{engine}/{batch_id}/{row.get('document_path', '?')}"
            if row.get("startup_excluded") is not True:
                errors.append(f"{prefix}: startup_excluded is not true")

            gpu_type = str(row.get("gpu_type") or expected_gpu_type).upper()
            if gpu_type != expected_gpu_type:
                errors.append(
                    f"{prefix}: gpu_type={gpu_type}, expected {expected_gpu_type}"
                )

            stored_rate = _float(row.get("gpu_rate_usd_per_second"))
            if stored_rate is not None and abs(stored_rate - expected_rate) > 1e-12:
                errors.append(
                    f"{prefix}: GPU rate {stored_rate}, expected {expected_rate}"
                )

            _check_close(
                errors,
                prefix,
                "effective_gpu_seconds_per_document",
                row.get("effective_gpu_seconds_per_document"),
                expected_seconds,
                5.1e-7,
            )
            request_latency = row.get("latency_kind") == "client_batch_completion"
            _check_close(
                errors,
                prefix,
                "batch_gpu_seconds",
                row.get("batch_gpu_seconds"),
                batch_seconds, 5.1e-7,
            )
            if _positive_int(row.get("batch_size")) != batch_size:
                errors.append(f"{prefix}: inconsistent batch size")
            _check_close(
                errors,
                prefix,
                "latency_seconds",
                row.get("latency_seconds"),
                ((_positive_float(row.get("client_wall_seconds")) or float("nan"))
                 if request_latency else expected_seconds),
                5.1e-4,
            )
            _check_close(
                errors,
                prefix,
                "steady_latency_seconds",
                row.get("steady_latency_seconds"),
                expected_seconds,
                5.1e-4,
            )
            _check_close(
                errors,
                prefix,
                "cost_per_page",
                row.get("cost_per_page"),
                expected_cost,
                5.1e-7,
            )
            _check_close(
                errors,
                prefix,
                "steady_cost_per_page",
                row.get("steady_cost_per_page"),
                expected_cost,
                5.1e-7,
            )

        engine_batches[engine].append(dict(seconds=batch_seconds, attempted=batch_size,
            succeeded=sum(not bool(r.get("error")) for r in rows),
            failed=sum(bool(r.get("error")) for r in rows), missing=max(0, batch_size-len(rows)),
            gpu=expected_gpu_type, rate=expected_rate,
            startup=_float(first.get("startup_seconds")) or 0.0))

    summaries = []
    for engine, batches in sorted(engine_batches.items()):
        total_seconds = sum(b["seconds"] for b in batches)
        attempted = sum(b["attempted"] for b in batches)
        succeeded = sum(b["succeeded"] for b in batches)
        total_cost = sum(b["seconds"] * b["rate"] for b in batches)
        resources = sorted({b["gpu"] for b in batches})
        unknown_calls = sum(r.get("engine_name") == engine and bool(r.get("error"))
                            and r.get("measurement_scope") != "modal_batch" for r in modal_rows)
        summaries.append({
            "engine": engine, "gpu_type": "+".join(resources),
            # Compatibility aliases: these count physical document/pass items.
            "documents": attempted, "batches": len(batches),
            "batch_gpu_seconds": total_seconds,
            "gpu_seconds_per_document": total_seconds / attempted,
            "documents_per_second": attempted / total_seconds,
            "cost_per_document": total_cost / attempted,
            "attempted_items": attempted, "successful_items": succeeded,
            "failed_items": sum(b["failed"] for b in batches),
            "unrecorded_items": sum(b["missing"] for b in batches),
            "unmetered_failed_calls": unknown_calls,
            "compute_seconds_per_successful_item": total_seconds / succeeded if succeeded else None,
            "cost_per_successful_item": total_cost / succeeded if succeeded else None,
            "measured_inference_cost_usd": total_cost,
            "recorded_startup_cost_usd": sum(b["startup"] * b["rate"] for b in batches),
            "cost_scope": "requested_cpu_memory_floor" if resources == ["CPU"] else "gpu_only",
            "billing_complete": False,
            "success_definition": "transport/runtime completed; does not establish output accuracy",
        })

    return summaries, errors, True


def _float(value) -> float | None:
    try:
        parsed = float(value) if value is not None else None
        return parsed if parsed is not None and math.isfinite(parsed) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _positive_float(value) -> float | None:
    parsed = _float(value)
    return parsed if parsed is not None and parsed > 0 else None


def _positive_int(value) -> int | None:
    try:
        parsed = int(value)
        if isinstance(value, bool) or float(value) != parsed:
            return None
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if parsed > 0 else None


def _check_close(
    errors: list[str],
    prefix: str,
    field: str,
    actual_value,
    expected: float,
    tolerance: float,
) -> None:
    actual = _float(actual_value)
    if actual is None or not math.isfinite(expected) or abs(actual - expected) > tolerance:
        errors.append(
            f"{prefix}: {field}={actual_value!r}, expected {expected:.12f}"
        )
