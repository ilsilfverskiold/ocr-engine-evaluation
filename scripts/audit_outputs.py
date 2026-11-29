"""Offline acceptance gate for saved responses. Exit 1 while any check fails.

Example: python scripts/audit_outputs.py --runs 20261018T083910Z --engines deepseek_ocr_2
This performs no inference or judge calls. A pass establishes format/completion
only; factual accuracy still requires comparison with the document/reference.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.output_validation import validate_call


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, help="Comma-separated saved run IDs")
    parser.add_argument("--engines", help="Optional comma-separated engine IDs")
    parser.add_argument("--min-score", type=float,
                        help="Also require each applicable saved leg score to meet this floor (0..1); missing/pending scores fail")
    args = parser.parse_args()
    if args.min_score is not None and not 0 <= args.min_score <= 1:
        parser.error("--min-score must be between 0 and 1")
    selected = set(args.engines.split(",")) if args.engines else None
    failed = checked = 0
    for run in args.runs.split(","):
        paths = sorted((ROOT / "results/ocr_outputs" / run).glob("*/*/*.call.json"))
        score_path = ROOT / "results/runs" / f"{run}_results.jsonl"
        scores = {}
        if args.min_score is not None and score_path.exists():
            for line in score_path.read_text().splitlines():
                row = json.loads(line)
                scores[(row["engine_name"], Path(row["document_path"]).name, row["leg"])] = row
        matched = 0
        for path in paths:
            call = json.loads(path.read_text())
            if selected and call["engine"] not in selected:
                continue
            matched += 1
            checked += 1
            report = validate_call(call)
            if args.min_score is not None:
                report["scores"] = {}
                for leg in call.get("legs_fed", []):
                    row = scores.get((call["engine"], Path(call["document"]).name, leg))
                    pending = bool(row and (row.get("metrics") or {}).get("kv_pending_key_review"))
                    if row and row.get("applicable") is False and not pending:
                        report["scores"][leg] = {"applicable": False, "reason": row.get("reason")}
                        continue
                    score = row.get("score") if row else None
                    report["scores"][leg] = score
                    if score is None or score < args.min_score:
                        report["issues"].append({"code": "score_below_target" if score is not None else "score_pending",
                                                 "message": f"{leg}: {score!r}; target >= {args.min_score}"})
                if report["issues"]:
                    report["status"] = "failed"
            failed += report["status"] == "failed"
            print(json.dumps({"file": str(path.relative_to(ROOT)), **report}))
        if not matched:
            parser.error(f"No matching saved calls in run {run}")
    print(f"{checked} calls checked; {failed} failed. Content accuracy is not established by format checks.", file=sys.stderr)
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
