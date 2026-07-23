from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets import load_dataset


DATASET_ID = "SWE-bench/SWE-bench_Verified"
DATASET_SPLIT = "test"

EXCLUDED_INSTANCE_IDS = {
    "sympy__sympy-20590",
}

SENSITIVE_FIELDS = {
    "patch",
    "test_patch",
    "FAIL_TO_PASS",
    "PASS_TO_PASS",
}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def write_json_atomic(
    path: Path,
    value: dict[str, Any],
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")

    temporary.write_bytes(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ).encode("utf-8")
        + b"\n"
    )

    temporary.replace(path)


def write_jsonl_atomic(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")

    with temporary.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
            handle.write("\n")

    temporary.replace(path)


def extract_modified_paths(patch: str) -> list[str]:
    paths: list[str] = []

    for line in patch.splitlines():
        match = re.match(
            r"^\+\+\+\s+(?:b/)?(.+)$",
            line,
        )

        if not match:
            continue

        path = match.group(1).strip()

        if path == "/dev/null":
            continue

        if path not in paths:
            paths.append(path)

    return paths


def normalize_list_field(value: Any) -> list[str]:
    if value is None:
        return []

    if isinstance(value, list):
        return [
            str(item)
            for item in value
        ]

    if isinstance(value, str):
        stripped = value.strip()

        if not stripped:
            return []

        try:
            parsed = json.loads(stripped)

            if isinstance(parsed, list):
                return [
                    str(item)
                    for item in parsed
                ]
        except json.JSONDecodeError:
            pass

        return [stripped]

    return [str(value)]


def build_safe_instance(
    row: dict[str, Any],
) -> dict[str, Any]:
    safe = {
        key: value
        for key, value in row.items()
        if key not in SENSITIVE_FIELDS
    }

    safe["artifact_role"] = "retrieval_pipeline_input"
    safe["contains_gold_patch"] = False
    safe["contains_test_answers"] = False

    return safe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a deterministic, repository-diverse "
            "five-instance SWE-bench Verified retrieval pilot."
        )
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "data/swebench_verified_retrieval_pilot"
        ),
    )
    parser.add_argument(
        "--pilot-size",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--max-per-repo",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--dataset-revision",
        default=None,
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.pilot_size < 1:
        raise ValueError(
            "--pilot-size must be positive"
        )

    if args.max_per_repo < 1:
        raise ValueError(
            "--max-per-repo must be positive"
        )

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    safe_path = (
        output_dir / "pilot_instances.safe.jsonl"
    )

    gold_path = (
        output_dir / "pilot_gold_files.eval_only.jsonl"
    )

    selection_path = (
        output_dir / "pilot_selection.json"
    )

    load_kwargs: dict[str, Any] = {
        "split": DATASET_SPLIT,
    }

    if args.dataset_revision is not None:
        load_kwargs["revision"] = args.dataset_revision

    dataset = load_dataset(
        DATASET_ID,
        **load_kwargs,
    )

    source_rows: list[dict[str, Any]] = [
        dict(row)
        for row in dataset
    ]

    candidates: list[dict[str, Any]] = []

    for source_index, row in enumerate(source_rows):
        instance_id = row.get("instance_id")
        repo = row.get("repo")
        base_commit = row.get("base_commit")
        problem_statement = row.get("problem_statement")
        patch = row.get("patch")

        if not isinstance(instance_id, str):
            raise TypeError(
                f"Missing instance_id at source index "
                f"{source_index}"
            )

        if instance_id in EXCLUDED_INSTANCE_IDS:
            continue

        if not isinstance(repo, str):
            raise TypeError(
                f"Missing repo for {instance_id}"
            )

        if not isinstance(base_commit, str):
            raise TypeError(
                f"Missing base_commit for {instance_id}"
            )

        if not isinstance(problem_statement, str):
            raise TypeError(
                f"Missing problem_statement for {instance_id}"
            )

        if not isinstance(patch, str):
            raise TypeError(
                f"Missing patch for {instance_id}"
            )

        selection_hash = sha256_text(
            "hrm-rag-retrieval-pilot-v1\n"
            + instance_id
        )

        candidates.append(
            {
                "source_index": source_index,
                "selection_hash": selection_hash,
                "instance_id": instance_id,
                "repo": repo,
                "base_commit": base_commit,
                "problem_statement": problem_statement,
                "gold_paths": extract_modified_paths(
                    patch
                ),
                "fail_to_pass_count": len(
                    normalize_list_field(
                        row.get("FAIL_TO_PASS")
                    )
                ),
                "pass_to_pass_count": len(
                    normalize_list_field(
                        row.get("PASS_TO_PASS")
                    )
                ),
                "source_row": row,
            }
        )

    candidates.sort(
        key=lambda row: (
            row["selection_hash"],
            row["instance_id"],
        )
    )

    selected: list[dict[str, Any]] = []
    repo_counts: Counter[str] = Counter()

    for candidate in candidates:
        repo = candidate["repo"]

        if repo_counts[repo] >= args.max_per_repo:
            continue

        selected.append(candidate)
        repo_counts[repo] += 1

        if len(selected) == args.pilot_size:
            break

    if len(selected) != args.pilot_size:
        raise RuntimeError(
            "Could not select enough repository-diverse "
            f"instances: selected={len(selected)}"
        )

    safe_rows: list[dict[str, Any]] = []
    gold_rows: list[dict[str, Any]] = []

    for pilot_index, candidate in enumerate(selected):
        source_row = candidate["source_row"]
        safe_instance = build_safe_instance(
            source_row
        )

        safe_instance["pilot_index"] = pilot_index
        safe_instance["selection_hash"] = (
            candidate["selection_hash"]
        )

        forbidden_present = (
            SENSITIVE_FIELDS
            .intersection(safe_instance.keys())
        )

        if forbidden_present:
            raise RuntimeError(
                "Safe instance contains forbidden fields: "
                f"{sorted(forbidden_present)}"
            )

        safe_rows.append(safe_instance)

        gold_rows.append(
            {
                "schema_version":
                    "retrieval_gold_files.v1",
                "artifact_role":
                    "evaluation_only",
                "pilot_index":
                    pilot_index,
                "instance_id":
                    candidate["instance_id"],
                "repo":
                    candidate["repo"],
                "base_commit":
                    candidate["base_commit"],
                "gold_paths":
                    candidate["gold_paths"],
                "gold_path_count":
                    len(candidate["gold_paths"]),
                "fail_to_pass_count":
                    candidate["fail_to_pass_count"],
                "pass_to_pass_count":
                    candidate["pass_to_pass_count"],
            }
        )

    write_jsonl_atomic(
        safe_path,
        safe_rows,
    )

    write_jsonl_atomic(
        gold_path,
        gold_rows,
    )

    safe_sha256 = sha256_bytes(
        safe_path.read_bytes()
    )

    gold_sha256 = sha256_bytes(
        gold_path.read_bytes()
    )

    selection_payload: dict[str, Any] = {
        "schema_version":
            "retrieval_pilot_selection.v1",
        "status": "frozen",
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "dataset": {
            "dataset_id": DATASET_ID,
            "split": DATASET_SPLIT,
            "requested_revision":
                args.dataset_revision,
            "source_instance_count":
                len(source_rows),
        },
        "selection": {
            "method": (
                "ascending SHA256 of "
                "'hrm-rag-retrieval-pilot-v1\\n'"
                " + instance_id"
            ),
            "pilot_size":
                args.pilot_size,
            "max_instances_per_repo":
                args.max_per_repo,
            "excluded_instance_ids":
                sorted(EXCLUDED_INSTANCE_IDS),
            "performance_independent":
                True,
            "gold_length_independent":
                True,
        },
        "instances": [
            {
                "pilot_index":
                    pilot_index,
                "instance_id":
                    candidate["instance_id"],
                "repo":
                    candidate["repo"],
                "base_commit":
                    candidate["base_commit"],
                "selection_hash":
                    candidate["selection_hash"],
                "gold_path_count":
                    len(candidate["gold_paths"]),
            }
            for pilot_index, candidate in enumerate(
                selected
            )
        ],
        "artifacts": {
            "safe_instances_path":
                safe_path.as_posix(),
            "safe_instances_sha256":
                safe_sha256,
            "gold_files_path":
                gold_path.as_posix(),
            "gold_files_sha256":
                gold_sha256,
        },
        "usage_policy": {
            "purpose":
                "engineering retrieval pilot",
            "eligible_for_final_unbiased_score":
                False,
            "may_be_used_for_pipeline_debugging":
                True,
            "may_be_used_for_formal_hyperparameter_tuning":
                False,
        },
    }

    write_json_atomic(
        selection_path,
        selection_payload,
    )

    print("RETRIEVAL_PILOT_MANIFEST_SUCCESS")
    print("pilot_size:", len(selected))
    print(
        "repository_count:",
        len(repo_counts),
    )
    print(
        "safe_instances_sha256:",
        safe_sha256,
    )
    print(
        "gold_files_sha256:",
        gold_sha256,
    )

    print()
    print("===== SELECTED INSTANCES =====")

    for pilot_index, candidate in enumerate(selected):
        print(
            pilot_index,
            candidate["instance_id"],
            candidate["repo"],
            candidate["base_commit"],
            "gold_paths=",
            len(candidate["gold_paths"]),
        )

    print()
    print("safe_path:", safe_path)
    print("gold_path:", gold_path)
    print(
        "selection_path:",
        selection_path,
    )

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(
            "RETRIEVAL_PILOT_MANIFEST_FAILED:",
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        raise
