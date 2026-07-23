from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a SWE-bench-compatible prediction JSONL "
            "from one parsed model patch."
        )
    )

    parser.add_argument(
        "--patch-parse-file",
        type=Path,
        default=Path(
            "runs/smoke_qwen15b/patch_parse.json"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "runs/smoke_qwen15b"
        ),
    )

    return parser.parse_args()


def sha256_text(text: str) -> str:
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def main() -> None:
    args = parse_args()

    parsed = json.loads(
        args.patch_parse_file.read_text(
            encoding="utf-8"
        )
    )

    if parsed.get("schema_version") != (
        "patch_parse.v1"
    ):
        raise RuntimeError(
            "Unsupported patch parse schema."
        )

    if parsed.get("status") not in {
        "parsed",
        "extracted_unparseable",
    }:
        raise RuntimeError(
            "No patch candidate is available for "
            "prediction generation. Parser status: "
            f"{parsed.get('status')!r}"
        )

    model_patch = str(
        parsed.get("model_patch", "")
    )

    if not model_patch:
        raise RuntimeError(
            "Parsed model patch is empty."
        )

    if sha256_text(model_patch) != parsed.get(
        "model_patch_sha256"
    ):
        raise RuntimeError(
            "model_patch SHA256 mismatch."
        )

    prediction = {
        "instance_id": parsed["instance_id"],
        "model_name_or_path": (
            parsed["source_model_name_or_path"]
        ),
        "model_patch": model_patch,
    }

    metadata = {
        "schema_version": "prediction_metadata.v1",
        "instance_id": parsed["instance_id"],
        "prediction_format": (
            "swebench_prediction_jsonl"
        ),
        "source_patch_parse_schema": (
            parsed["schema_version"]
        ),
        "source_patch_parse_file": str(
            args.patch_parse_file.resolve()
        ),
        "source_model_name_or_path": (
            parsed["source_model_name_or_path"]
        ),
        "source_model_revision": (
            parsed["source_model_revision"]
        ),
        "model_patch_sha256": (
            parsed["model_patch_sha256"]
        ),
        "patch_parser_status": (
            parsed["status"]
        ),
        "unified_diff_parseable": (
            parsed["unified_diff_parseable"]
        ),
        "detected_files": (
            parsed["detected_files"]
        ),
        "warnings": parsed["warnings"],
        "run_stage": "pipeline_smoke_test",
        "artifact_status": "non_final",
        "model_role": "pipeline_sample_model",
        "eligible_for_final_experiment": False,
        "formal_cot_baseline_selected": False,
    }

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    prediction_path = (
        args.output_dir / "prediction.jsonl"
    )
    metadata_path = (
        args.output_dir
        / "prediction_metadata.json"
    )

    prediction_path.write_text(
        json.dumps(
            prediction,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    metadata_path.write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "===== SWE-bench prediction completed ====="
    )
    print(
        "instance_id:",
        prediction["instance_id"],
    )
    print(
        "model:",
        prediction["model_name_or_path"],
    )
    print(
        "patch parser status:",
        parsed["status"],
    )
    print(
        "unified diff parseable:",
        parsed["unified_diff_parseable"],
    )
    print(
        "prediction:",
        prediction_path.resolve(),
    )
    print(
        "metadata:",
        metadata_path.resolve(),
    )


if __name__ == "__main__":
    main()
