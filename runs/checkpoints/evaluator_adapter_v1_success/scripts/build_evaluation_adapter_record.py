#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


OUTCOMES = {
    "resolved",
    "unresolved",
    "patch_parse_failed",
    "patch_apply_failed",
    "test_failed",
    "test_timeout",
    "environment_error",
    "ready_for_remote_evaluation",
}


def read_json(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None

    if not path.is_file():
        raise FileNotFoundError(path)

    data = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object: {path}")

    return data


def read_single_jsonl(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)

    rows = [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    if len(rows) != 1:
        raise RuntimeError(
            f"Expected exactly one prediction, got {len(rows)}"
        )

    row = rows[0]

    if not isinstance(row, dict):
        raise TypeError("Prediction row must be an object.")

    return row


def first_present(
    row: dict[str, Any],
    keys: tuple[str, ...],
) -> tuple[str | None, Any]:
    for key in keys:
        if key in row:
            return key, row[key]

    return None, None


def sha256_text(text: str) -> str:
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def classify(
    patch: str,
    parse_record: dict[str, Any] | None,
    validation_record: dict[str, Any] | None,
) -> tuple[str, str, str]:
    if not patch.strip():
        return (
            "patch_parse_failed",
            "patch_parse",
            "Prediction patch is empty.",
        )

    if parse_record is not None:
        parseable = parse_record.get(
            "unified_diff_parseable"
        )
        parse_status = parse_record.get("status")

        if parseable is False:
            detail = (
                parse_record.get("metadata", {})
                .get("unidiff_error")
                or "; ".join(
                    parse_record.get("warnings", [])
                )
                or str(parse_status)
            )

            return (
                "patch_parse_failed",
                "patch_parse",
                detail,
            )

        if parse_status in {
            "failed",
            "parse_failed",
            "extracted_unparseable",
            "no_patch_found",
        }:
            return (
                "patch_parse_failed",
                "patch_parse",
                str(parse_status),
            )

    if validation_record is not None:
        check_passed = validation_record.get(
            "check_passed"
        )
        validation_status = validation_record.get(
            "status"
        )

        if check_passed is False:
            return (
                "patch_apply_failed",
                "patch_validation",
                (
                    validation_record.get("check_stderr")
                    or validation_record.get("error")
                    or str(validation_status)
                ),
            )

        if (
            check_passed is True
            or validation_status
            in {"applicable", "valid", "success"}
        ):
            return (
                "ready_for_remote_evaluation",
                "remote_evaluation",
                "Patch passed local applicability validation.",
            )

    if patch.lstrip().startswith(
        ("diff --git ", "--- ")
    ):
        return (
            "ready_for_remote_evaluation",
            "remote_evaluation",
            (
                "Patch resembles a unified diff, but no "
                "successful validation artifact was supplied."
            ),
        )

    return (
        "patch_parse_failed",
        "patch_parse",
        "Prediction does not begin with a unified diff header.",
    )


def main() -> int:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prediction",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--patch-parse",
        type=Path,
    )
    parser.add_argument(
        "--patch-validation",
        type=Path,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--run-id",
        required=True,
    )
    parser.add_argument(
        "--dataset-name",
        default="SWE-bench/SWE-bench_Verified",
    )
    parser.add_argument(
        "--split",
        default="test",
    )

    args = parser.parse_args()

    prediction = read_single_jsonl(
        args.prediction
    )
    parse_record = read_json(args.patch_parse)
    validation_record = read_json(
        args.patch_validation
    )

    instance_key, instance_id = first_present(
        prediction,
        ("instance_id", "id"),
    )
    model_key, model_name = first_present(
        prediction,
        (
            "model_name_or_path",
            "model",
            "model_name",
        ),
    )
    patch_key, patch = first_present(
        prediction,
        (
            "model_patch",
            "patch",
            "prediction",
            "generated_patch",
            "output",
            "text",
        ),
    )

    if not isinstance(instance_id, str):
        raise RuntimeError(
            "No valid instance identifier found."
        )

    if not isinstance(model_name, str):
        model_name = "unknown"

    if not isinstance(patch, str):
        patch = ""

    outcome, failure_stage, message = classify(
        patch,
        parse_record,
        validation_record,
    )

    if outcome not in OUTCOMES:
        raise RuntimeError(
            f"Unsupported outcome: {outcome}"
        )

    remote_eligible = (
        outcome == "ready_for_remote_evaluation"
    )

    parse_metadata = (
        parse_record.get("metadata", {})
        if parse_record
        else {}
    )

    record = {
        "schema": "evaluation_run.v1",
        "run_id": args.run_id,
        "backend": "snapshot_modal_adapter",
        "dataset_name": args.dataset_name,
        "split": args.split,
        "instance_id": instance_id,
        "model_name_or_path": model_name,
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "input": {
            "prediction_path": str(
                args.prediction
            ),
            "patch_parse_path": (
                str(args.patch_parse)
                if args.patch_parse
                else None
            ),
            "patch_validation_path": (
                str(args.patch_validation)
                if args.patch_validation
                else None
            ),
            "instance_field": instance_key,
            "model_field": model_key,
            "patch_field": patch_key,
            "patch_length": len(patch),
            "patch_sha256": sha256_text(patch),
        },
        "preflight": {
            "parse_status": (
                parse_record.get("status")
                if parse_record
                else None
            ),
            "unified_diff_parseable": (
                parse_record.get(
                    "unified_diff_parseable"
                )
                if parse_record
                else None
            ),
            "validation_status": (
                validation_record.get("status")
                if validation_record
                else None
            ),
            "git_apply_check_passed": (
                validation_record.get(
                    "check_passed"
                )
                if validation_record
                else None
            ),
        },
        "outcome": outcome,
        "failure_stage": failure_stage,
        "message": message,
        "remote_evaluation_eligible": (
            remote_eligible
        ),
        "remote_evaluation_attempted": False,
        "completed": False,
        "resolved": False,
        "metadata": {
            "run_stage": parse_metadata.get(
                "run_stage"
            ),
            "model_role": parse_metadata.get(
                "model_role"
            ),
            "eligible_for_final_experiment": (
                parse_metadata.get(
                    "eligible_for_final_experiment"
                )
            ),
            "formal_cot_baseline_selected": (
                parse_metadata.get(
                    "formal_cot_baseline_selected"
                )
            ),
        },
    }

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = (
        args.output_dir
        / "evaluation_summary.json"
    )
    instance_path = (
        args.output_dir
        / "instance_results.jsonl"
    )
    patch_path = (
        args.output_dir
        / "normalized_prediction.jsonl"
    )

    summary_path.write_text(
        json.dumps(
            record,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    instance_path.write_text(
        json.dumps(
            record,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    normalized_prediction = {
        "instance_id": instance_id,
        "model_name_or_path": model_name,
        "model_patch": patch,
    }

    patch_path.write_text(
        json.dumps(
            normalized_prediction,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        json.dumps(
            record,
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"EVALUATION_OUTCOME={outcome}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
