from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from hrm_rag.patch_parsers import (
    UnifiedDiffPatchParser,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Parse one raw model output into one patch artifact."
        )
    )

    parser.add_argument(
        "--model-run-file",
        type=Path,
        default=Path(
            "runs/smoke_qwen15b/model_run.json"
        ),
    )
    parser.add_argument(
        "--raw-output-file",
        type=Path,
        default=Path(
            "runs/smoke_qwen15b/raw_output.txt"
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


def normalize_lf(text: str) -> str:
    return text.replace(
        "\r\n",
        "\n",
    ).replace(
        "\r",
        "\n",
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def main() -> None:
    args = parse_args()

    model_run = json.loads(
        args.model_run_file.read_text(
            encoding="utf-8"
        )
    )

    if model_run.get("schema_version") != (
        "model_run.v1"
    ):
        raise RuntimeError(
            "Unsupported model run schema: "
            f"{model_run.get('schema_version')!r}"
        )

    raw_output = normalize_lf(
        args.raw_output_file.read_text(
            encoding="utf-8"
        )
    )

    raw_sha256 = sha256_text(raw_output)

    if raw_sha256 != model_run.get(
        "raw_output_sha256"
    ):
        raise RuntimeError(
            "raw_output.txt SHA256 does not match "
            "model_run.json."
        )

    if normalize_lf(
        str(model_run.get("raw_output", ""))
    ) != raw_output:
        raise RuntimeError(
            "raw_output.txt content differs from "
            "model_run.json raw_output."
        )

    parser = UnifiedDiffPatchParser()

    result = parser.parse(
        raw_output,
        instance_id=model_run["instance_id"],
        source_model_run=model_run,
    )

    result.metadata.update({
        "source_model_run_file": str(
            args.model_run_file.resolve()
        ),
        "source_raw_output_file": str(
            args.raw_output_file.resolve()
        ),
        "model_role": model_run[
            "metadata"
        ].get("model_role"),
        "eligible_for_final_experiment": (
            model_run["metadata"].get(
                "eligible_for_final_experiment"
            )
        ),
        "formal_cot_baseline_selected": (
            model_run["metadata"].get(
                "formal_cot_baseline_selected"
            )
        ),
        "artifact_status": "non_final",
        "run_stage": "pipeline_smoke_test",
    })

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    parse_path = (
        args.output_dir / "patch_parse.json"
    )
    patch_path = (
        args.output_dir / "model_patch.diff"
    )

    parse_path.write_text(
        json.dumps(
            result.to_dict(),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    patch_path.write_text(
        result.model_patch,
        encoding="utf-8",
    )

    print("===== Patch parsing completed =====")
    print("schema:", result.schema_version)
    print("status:", result.status)
    print(
        "candidate count:",
        result.candidate_count,
    )
    print(
        "extraction method:",
        result.extraction_method,
    )
    print(
        "unified diff parseable:",
        result.unified_diff_parseable,
    )
    print(
        "detected files:",
        result.detected_files,
    )
    print(
        "warnings:",
        result.warnings,
    )
    print(
        "patch SHA256:",
        result.model_patch_sha256,
    )
    print(
        "patch bytes:",
        len(
            result.model_patch.encode("utf-8")
        ),
    )
    print(
        "parse metadata:",
        parse_path.resolve(),
    )
    print(
        "model patch:",
        patch_path.resolve(),
    )

    if result.error is not None:
        print()
        print(
            json.dumps(
                result.error,
                ensure_ascii=False,
                indent=2,
            )
        )

    if result.status not in {
        "parsed",
        "extracted_unparseable",
    }:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
