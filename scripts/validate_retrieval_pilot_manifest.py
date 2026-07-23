from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(
    "data/swebench_verified_retrieval_pilot"
)
SAFE_PATH = (
    ROOT / "pilot_instances.safe.jsonl"
)
GOLD_PATH = (
    ROOT / "pilot_gold_files.eval_only.jsonl"
)
SELECTION_PATH = (
    ROOT / "pilot_selection.json"
)

EXPECTED_INSTANCE_IDS = {
    "matplotlib__matplotlib-26466",
    "sympy__sympy-13852",
    "django__django-15863",
    "pytest-dev__pytest-10051",
    "sphinx-doc__sphinx-9658",
}

EXCLUDED_INSTANCE_ID = (
    "sympy__sympy-20590"
)

REQUIRED_SAFE_FIELDS = {
    "instance_id",
    "repo",
    "base_commit",
    "problem_statement",
}

FORBIDDEN_SAFE_FIELDS = {
    "patch",
    "test_patch",
    "FAIL_TO_PASS",
    "PASS_TO_PASS",
    "gold_path",
    "gold_paths",
    "gold_files",
    "modified_files",
}


def load_jsonl(
    path: Path,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    for line_number, line in enumerate(
        path.read_text(
            encoding="utf-8"
        ).splitlines(),
        start=1,
    ):
        if not line.strip():
            continue

        record = json.loads(line)

        if not isinstance(record, dict):
            raise TypeError(
                f"{path}:{line_number} is not a JSON object"
            )

        records.append(record)

    return records


def main() -> None:
    safe_records = load_jsonl(
        SAFE_PATH
    )
    gold_records = load_jsonl(
        GOLD_PATH
    )

    selection = json.loads(
        SELECTION_PATH.read_text(
            encoding="utf-8"
        )
    )

    failures: list[str] = []

    safe_by_id = {
        str(record["instance_id"]): record
        for record in safe_records
    }
    gold_by_id = {
        str(record["instance_id"]): record
        for record in gold_records
    }

    safe_ids = set(safe_by_id)
    gold_ids = set(gold_by_id)

    print("safe_count:", len(safe_records))
    print("gold_count:", len(gold_records))
    print("safe_ids:", sorted(safe_ids))
    print("gold_ids:", sorted(gold_ids))
    print(
        "selection_type:",
        type(selection).__name__,
    )
    print()

    if len(safe_records) != 5:
        failures.append(
            f"safe_count={len(safe_records)}, expected 5"
        )

    if len(gold_records) != 5:
        failures.append(
            f"gold_count={len(gold_records)}, expected 5"
        )

    if safe_ids != EXPECTED_INSTANCE_IDS:
        failures.append(
            "safe instance IDs differ from frozen selection"
        )

    if gold_ids != EXPECTED_INSTANCE_IDS:
        failures.append(
            "gold instance IDs differ from frozen selection"
        )

    if safe_ids != gold_ids:
        failures.append(
            "safe and gold instance ID sets differ"
        )

    if EXCLUDED_INSTANCE_ID in safe_ids:
        failures.append(
            "engineering smoke instance leaked into pilot"
        )

    repositories = {
        str(record["repo"])
        for record in safe_records
    }

    print(
        "unique_repositories:",
        len(repositories),
    )
    print(
        "repositories:",
        sorted(repositories),
    )
    print()

    if len(repositories) != 5:
        failures.append(
            "repository diversity constraint failed"
        )

    print("===== SAFE RECORD AUDIT =====")

    for instance_id in sorted(safe_ids):
        record = safe_by_id[instance_id]
        keys = set(record)

        missing = (
            REQUIRED_SAFE_FIELDS - keys
        )
        leaked = (
            FORBIDDEN_SAFE_FIELDS & keys
        )

        print(
            instance_id,
            "keys=",
            sorted(keys),
        )

        if missing:
            failures.append(
                f"{instance_id}: missing fields "
                f"{sorted(missing)}"
            )

        if leaked:
            failures.append(
                f"{instance_id}: leaked evaluation fields "
                f"{sorted(leaked)}"
            )

        if not str(
            record.get(
                "problem_statement",
                "",
            )
        ).strip():
            failures.append(
                f"{instance_id}: empty problem_statement"
            )

        if not str(
            record.get(
                "base_commit",
                "",
            )
        ).strip():
            failures.append(
                f"{instance_id}: empty base_commit"
            )

    print()
    print("===== GOLD RECORD AUDIT =====")

    for instance_id in sorted(gold_ids):
        record = gold_by_id[instance_id]

        print(
            instance_id,
            "keys=",
            sorted(record),
        )

        gold_paths = record.get(
            "gold_paths"
        )

        if not isinstance(
            gold_paths,
            list,
        ):
            failures.append(
                f"{instance_id}: gold_paths is not a list"
            )
            continue

        if not gold_paths:
            failures.append(
                f"{instance_id}: gold_paths is empty"
            )
            continue

        if not all(
            isinstance(path, str)
            and path.strip()
            for path in gold_paths
        ):
            failures.append(
                f"{instance_id}: invalid gold_paths value"
            )

        if len(gold_paths) != len(
            set(gold_paths)
        ):
            failures.append(
                f"{instance_id}: duplicate gold paths"
            )

        artifact_role = record.get(
            "artifact_role"
        )

        if artifact_role != "evaluation_only":
            failures.append(
                f"{instance_id}: artifact_role is "
                f"{artifact_role!r}, expected "
                "'evaluation_only'"
            )

    print()
    print("===== VALIDATION SUMMARY =====")

    if failures:
        print(
            "RETRIEVAL_PILOT_MANIFEST_VALIDATION_FAILED"
        )

        for failure in failures:
            print("-", failure)

        sys.exit(1)

    print(
        "RETRIEVAL_PILOT_MANIFEST_VALIDATION_SUCCESS"
    )


if __name__ == "__main__":
    main()
