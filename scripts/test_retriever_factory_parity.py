from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any


COMPARISONS = [
    {
        "label": "coderankembed",
        "expected_canonical_name": "swebench_coderankembed",
        "reference": Path(
            "runs/smoke_coderankembed/retrieval.jsonl"
        ),
        "factory": Path(
            "runs/factory_smoke_coderankembed/retrieval.jsonl"
        ),
    },
    {
        "label": "bm25",
        "expected_canonical_name": "swebench_bm25",
        "reference": Path(
            "runs/smoke_bm25/retrieval.jsonl"
        ),
        "factory": Path(
            "runs/factory_smoke_bm25/retrieval.jsonl"
        ),
    },
]


# Only historical naming aliases are normalized.
# This does not alter either retrieval artifact.
RETRIEVER_NAME_ALIASES = {
    "coderankembed": "swebench_coderankembed",
    "swebench_coderankembed": "swebench_coderankembed",
    "bm25": "swebench_bm25",
    "swebench_bm25": "swebench_bm25",
}


def load_first_jsonl(
    path: Path,
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)

    for line in path.read_text(
        encoding="utf-8"
    ).splitlines():
        if line.strip():
            return json.loads(line)

    raise RuntimeError(
        f"No JSONL record found: {path}"
    )


def canonicalize_retriever_name(
    name: str,
) -> str:
    normalized = name.strip().lower()

    return RETRIEVER_NAME_ALIASES.get(
        normalized,
        normalized,
    )


def compare_one(
    *,
    label: str,
    expected_canonical_name: str,
    reference_path: Path,
    factory_path: Path,
) -> bool:
    reference = load_first_jsonl(
        reference_path
    )
    factory = load_first_jsonl(
        factory_path
    )

    reference_name_raw = str(
        reference["retriever_name"]
    )
    factory_name_raw = str(
        factory["retriever_name"]
    )

    reference_name_canonical = (
        canonicalize_retriever_name(
            reference_name_raw
        )
    )
    factory_name_canonical = (
        canonicalize_retriever_name(
            factory_name_raw
        )
    )

    reference_hits = reference.get(
        "hits",
        [],
    )[:20]
    factory_hits = factory.get(
        "hits",
        [],
    )[:20]

    reference_paths = [
        str(hit["path"])
        for hit in reference_hits
    ]
    factory_paths = [
        str(hit["path"])
        for hit in factory_hits
    ]

    if (
        len(reference_hits)
        == len(factory_hits)
        == 20
    ):
        score_differences = [
            abs(
                float(reference_hit["score"])
                - float(factory_hit["score"])
            )
            for reference_hit, factory_hit in zip(
                reference_hits,
                factory_hits,
            )
        ]

        max_score_difference = max(
            score_differences,
            default=math.inf,
        )
    else:
        max_score_difference = math.inf

    checks = {
        "schema_equal": (
            reference["schema_version"]
            == factory["schema_version"]
            == "retrieval.v1"
        ),
        "instance_equal": (
            reference["instance_id"]
            == factory["instance_id"]
        ),
        "repo_equal": (
            reference["repo"]
            == factory["repo"]
        ),
        "base_commit_equal": (
            reference["base_commit"]
            == factory["base_commit"]
        ),
        "query_sha256_equal": (
            reference["query_sha256"]
            == factory["query_sha256"]
        ),
        "canonical_retriever_name_equal": (
            reference_name_canonical
            == factory_name_canonical
            == expected_canonical_name
        ),
        "factory_name_is_canonical": (
            factory_name_raw
            == expected_canonical_name
        ),
        "top20_count_equal": (
            len(reference_hits)
            == len(factory_hits)
            == 20
        ),
        "top20_paths_equal": (
            reference_paths
            == factory_paths
        ),
        "scores_equal": (
            max_score_difference
            <= 1e-5
        ),
    }

    print(f"===== {label} =====")
    print(
        "reference_retriever_name_raw:",
        reference_name_raw,
    )
    print(
        "factory_retriever_name_raw:",
        factory_name_raw,
    )
    print(
        "reference_retriever_name_canonical:",
        reference_name_canonical,
    )
    print(
        "factory_retriever_name_canonical:",
        factory_name_canonical,
    )
    print()

    for check_name, passed in checks.items():
        print(f"{check_name}: {passed}")

    print(
        "max_score_difference:",
        f"{max_score_difference:.12g}",
    )

    passed = all(checks.values())

    print("comparison_passed:", passed)
    print()

    return passed


def main() -> None:
    results = []

    for comparison in COMPARISONS:
        results.append(
            compare_one(
                label=comparison["label"],
                expected_canonical_name=(
                    comparison[
                        "expected_canonical_name"
                    ]
                ),
                reference_path=(
                    comparison["reference"]
                ),
                factory_path=(
                    comparison["factory"]
                ),
            )
        )

    if not all(results):
        print(
            "RETRIEVER_FACTORY_PARITY_FAILED"
        )
        sys.exit(1)

    print(
        "RETRIEVER_FACTORY_PARITY_SUCCESS"
    )


if __name__ == "__main__":
    main()
