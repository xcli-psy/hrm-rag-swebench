from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from hrm_rag.retrievers.swebench_coderankembed import (
    SwebenchCodeRankEmbedRetriever,
)
from hrm_rag.swebench_data import load_safe_instance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify modular CodeRankEmbed Retriever parity "
            "against the frozen standalone retrieval artifact."
        )
    )

    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=Path(
            "data/swebench_verified_smoke"
        ),
    )
    parser.add_argument(
        "--instance-id",
        default="sympy__sympy-20590",
    )
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=Path(
            "repos/sympy__sympy"
        ),
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path(
            "artifacts/coderankembed_smoke"
        ),
    )
    parser.add_argument(
        "--reference-retrieval",
        type=Path,
        default=Path(
            "runs/smoke_coderankembed/"
            "retrieval.jsonl"
        ),
    )
    parser.add_argument(
        "--expected-gold-rank",
        type=int,
        default=101,
    )
    parser.add_argument(
        "--score-tolerance",
        type=float,
        default=1e-5,
    )
    parser.add_argument(
        "--device",
        default=None,
    )

    return parser.parse_args()


def load_json(
    path: Path,
) -> dict[str, Any]:
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def load_first_jsonl(
    path: Path,
) -> dict[str, Any]:
    for line in path.read_text(
        encoding="utf-8"
    ).splitlines():
        if line.strip():
            return json.loads(line)

    raise RuntimeError(
        f"No JSONL record found: {path}"
    )


def main() -> None:
    args = parse_args()

    manifest_meta = load_json(
        args.artifact_dir
        / "candidate_manifest.meta.json"
    )
    reference = load_first_jsonl(
        args.reference_retrieval
    )

    candidate_count = int(
        manifest_meta["candidate_count"]
    )
    gold_path = str(
        manifest_meta["gold"]["path"]
    )

    instance = load_safe_instance(
        dataset_path=args.dataset_path,
        instance_id=args.instance_id,
    )

    retriever = SwebenchCodeRankEmbedRetriever(
        artifact_dir=args.artifact_dir,
        top_k=candidate_count,
        device=args.device,
    )

    result = retriever.retrieve(
        instance=instance,
        repo_dir=args.repo_dir,
    )

    gold_rank = next(
        (
            hit.rank
            for hit in result.hits
            if hit.path == gold_path
        ),
        None,
    )

    module_top20 = result.hits[:20]
    reference_top20 = reference["hits"][:20]

    module_paths = [
        hit.path
        for hit in module_top20
    ]
    reference_paths = [
        str(hit["path"])
        for hit in reference_top20
    ]

    score_differences = [
        abs(
            module_hit.score
            - float(reference_hit["score"])
        )
        for module_hit, reference_hit in zip(
            module_top20,
            reference_top20,
        )
    ]

    max_score_difference = (
        max(score_differences)
        if score_differences
        else math.inf
    )

    checks = {
        "schema_equal": (
            result.schema_version
            == "retrieval.v1"
        ),
        "instance_equal": (
            result.instance_id
            == args.instance_id
        ),
        "candidate_count_equal": (
            len(result.hits)
            == candidate_count
        ),
        "gold_rank_equal": (
            gold_rank
            == args.expected_gold_rank
        ),
        "top20_paths_equal": (
            module_paths
            == reference_paths
        ),
        "query_sha256_equal": (
            result.query_sha256
            == reference["query_sha256"]
        ),
        "scores_equal": (
            max_score_difference
            <= args.score_tolerance
        ),
    }

    print("===== PARITY RESULTS =====")
    print("schema:", result.schema_version)
    print(
        "number_of_ranked_files:",
        len(result.hits),
    )
    print("module_gold_rank:", gold_rank)
    print(
        "expected_gold_rank:",
        args.expected_gold_rank,
    )
    print(
        "top20_paths_equal:",
        checks["top20_paths_equal"],
    )
    print(
        "query_sha256_equal:",
        checks["query_sha256_equal"],
    )
    print(
        "max_top20_score_difference:",
        f"{max_score_difference:.12g}",
    )
    print()

    for name, passed in checks.items():
        print(f"{name}: {passed}")

    print()

    if not all(checks.values()):
        print(
            "CODERANKEMBED_RETRIEVER_PARITY_FAILED"
        )
        sys.exit(1)

    print(
        "CODERANKEMBED_RETRIEVER_PARITY_SUCCESS"
    )


if __name__ == "__main__":
    main()
