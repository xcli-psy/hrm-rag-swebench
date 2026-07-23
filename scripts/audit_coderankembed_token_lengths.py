from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer


DEFAULT_MODEL_ID = "nomic-ai/CodeRankEmbed"
DEFAULT_REVISION = (
    "3c4b60807d71f79b43f3c4363786d9493691f8b1"
)
DEFAULT_MODEL_MAX_LENGTH = 8192


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(payload, dict):
        raise TypeError(f"{path} must contain a JSON object")

    return payload


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            row = json.loads(line)

            if not isinstance(row, dict):
                raise TypeError(
                    f"{path}:{line_number} is not a JSON object"
                )

            rows.append(row)

    return rows


def write_json_atomic(
    path: Path,
    payload: dict[str, Any],
) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")

    temporary_path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    temporary_path.replace(path)


def write_jsonl_atomic(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open(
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

    temporary_path.replace(path)


def percentile_nearest_rank(
    sorted_values: list[int],
    percentile: float,
) -> int:
    if not sorted_values:
        raise ValueError("Cannot calculate percentile of empty data")

    rank = math.ceil(
        percentile / 100.0 * len(sorted_values)
    )

    index = max(0, min(len(sorted_values) - 1, rank - 1))

    return sorted_values[index]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit untruncated CodeRankEmbed tokenizer lengths "
            "for the frozen BM25 candidate corpus."
        )
    )

    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
    )
    parser.add_argument(
        "--revision",
        default=DEFAULT_REVISION,
    )
    parser.add_argument(
        "--model-max-length",
        type=int,
        default=DEFAULT_MODEL_MAX_LENGTH,
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        default=823,
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()

    source_documents_path = (
        project_root
        / "artifacts/bm25_smoke"
        / "sympy__sympy-20590"
        / "documents.jsonl"
    )

    manifest_path = (
        project_root
        / "artifacts/coderankembed_smoke"
        / "candidate_manifest.jsonl"
    )

    manifest_meta_path = (
        project_root
        / "artifacts/coderankembed_smoke"
        / "candidate_manifest.meta.json"
    )

    preflight_path = (
        project_root
        / "artifacts/coderankembed_smoke"
        / "model_preflight.json"
    )

    output_dir = (
        project_root
        / "artifacts/coderankembed_smoke"
    )

    audit_jsonl_path = (
        output_dir
        / "document_token_lengths.jsonl"
    )

    audit_summary_path = (
        output_dir
        / "document_token_lengths.summary.json"
    )

    for path in (
        source_documents_path,
        manifest_path,
        manifest_meta_path,
        preflight_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    output_dir.mkdir(parents=True, exist_ok=True)

    source_rows = read_jsonl(source_documents_path)
    manifest_rows = read_jsonl(manifest_path)
    manifest_meta = read_json(manifest_meta_path)
    preflight = read_json(preflight_path)

    if len(source_rows) != args.expected_count:
        raise RuntimeError(
            f"Expected {args.expected_count} source rows, "
            f"got {len(source_rows)}"
        )

    if len(manifest_rows) != args.expected_count:
        raise RuntimeError(
            f"Expected {args.expected_count} manifest rows, "
            f"got {len(manifest_rows)}"
        )

    if preflight["status"] != "success":
        raise RuntimeError(
            "CodeRankEmbed preflight is not successful"
        )

    if preflight["model"]["model_id"] != args.model_id:
        raise RuntimeError(
            "Model ID differs from preflight artifact"
        )

    if (
        preflight["model"]["resolved_revision"]
        != args.revision
    ):
        raise RuntimeError(
            "Model revision differs from preflight artifact"
        )

    if (
        preflight["model"]["model_max_seq_length"]
        != args.model_max_length
    ):
        raise RuntimeError(
            "Model max sequence length differs from preflight"
        )

    source_sha256 = sha256_bytes(
        source_documents_path.read_bytes()
    )

    manifest_sha256 = sha256_bytes(
        manifest_path.read_bytes()
    )

    if (
        source_sha256
        != manifest_meta["source_documents_sha256"]
    ):
        raise RuntimeError(
            "Source documents SHA256 mismatch"
        )

    if (
        manifest_sha256
        != manifest_meta["candidate_manifest_sha256"]
    ):
        raise RuntimeError(
            "Candidate manifest SHA256 mismatch"
        )

    endpoint = os.environ.get(
        "HF_ENDPOINT",
        "https://huggingface.co",
    )

    print("model_id:", args.model_id)
    print("revision:", args.revision)
    print("hf_endpoint:", endpoint)
    print("candidate_count:", len(source_rows))
    print("model_max_length:", args.model_max_length)

    tokenizer_load_start = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        revision=args.revision,
        trust_remote_code=True,
        cache_dir=os.environ.get("HF_HOME"),
    )

    tokenizer_load_seconds = (
        time.perf_counter() - tokenizer_load_start
    )

    print(
        "tokenizer_class:",
        type(tokenizer).__name__,
    )
    print(
        "tokenizer_load_seconds:",
        round(tokenizer_load_seconds, 3),
    )

    audit_start = time.perf_counter()

    audit_rows: list[dict[str, Any]] = []
    token_lengths: list[int] = []
    content_token_lengths: list[int] = []

    for index, (source, manifest) in enumerate(
        zip(source_rows, manifest_rows)
    ):
        document_id = source.get("id")
        document_text = source.get("contents")

        if not isinstance(document_id, str):
            raise TypeError(
                f"Invalid source id at index {index}"
            )

        if not isinstance(document_text, str):
            raise TypeError(
                f"Invalid source contents at index {index}"
            )

        if manifest["document_index"] != index:
            raise RuntimeError(
                f"Manifest index mismatch at {index}"
            )

        if manifest["document_id"] != document_id:
            raise RuntimeError(
                f"Manifest document ID mismatch at {index}"
            )

        if (
            manifest["document_text_sha256"]
            != sha256_text(document_text)
        ):
            raise RuntimeError(
                f"Document text hash mismatch at {index}"
            )

        expected_prefix = document_id + "\n"

        if not document_text.startswith(expected_prefix):
            raise RuntimeError(
                f"Encoding prefix mismatch at index {index}"
            )

        file_content = document_text[len(expected_prefix):]

        encoded_document = tokenizer(
            document_text,
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )

        encoded_content = tokenizer(
            file_content,
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )

        token_count = len(encoded_document["input_ids"])
        content_token_count = len(
            encoded_content["input_ids"]
        )

        token_lengths.append(token_count)
        content_token_lengths.append(
            content_token_count
        )

        exceeds_limit = (
            token_count > args.model_max_length
        )

        tokens_over_limit = max(
            0,
            token_count - args.model_max_length,
        )

        retained_fraction_if_head_truncated = min(
            1.0,
            args.model_max_length / token_count,
        )

        audit_rows.append(
            {
                "schema_version":
                    "coderankembed_token_length.v1",
                "document_index": index,
                "document_id": document_id,
                "path": document_id,
                "document_text_sha256":
                    manifest["document_text_sha256"],
                "document_text_chars":
                    len(document_text),
                "document_text_bytes":
                    len(document_text.encode("utf-8")),
                "tokens_with_special_tokens":
                    token_count,
                "file_content_tokens_with_special_tokens":
                    content_token_count,
                "path_prefix_token_overhead":
                    token_count - content_token_count,
                "model_max_length":
                    args.model_max_length,
                "exceeds_model_max_length":
                    exceeds_limit,
                "tokens_over_limit":
                    tokens_over_limit,
                "retained_fraction_if_head_truncated":
                    retained_fraction_if_head_truncated,
            }
        )

        if (index + 1) % 100 == 0:
            print(
                f"audited={index + 1}/"
                f"{len(source_rows)}"
            )

    audit_seconds = time.perf_counter() - audit_start

    write_jsonl_atomic(
        audit_jsonl_path,
        audit_rows,
    )

    sorted_lengths = sorted(token_lengths)

    over_limit_rows = [
        row
        for row in audit_rows
        if row["exceeds_model_max_length"]
    ]

    longest_rows = sorted(
        audit_rows,
        key=lambda row: (
            -row["tokens_with_special_tokens"],
            row["path"],
        ),
    )[:30]

    threshold_counts = {
        str(threshold): sum(
            length > threshold
            for length in token_lengths
        )
        for threshold in (
            512,
            1024,
            2048,
            4096,
            6144,
            8192,
            12288,
            16384,
            32768,
        )
    }

    gold_index = manifest_meta["gold"][
        "document_index_zero_based"
    ]

    summary: dict[str, Any] = {
        "schema_version":
            "coderankembed_token_length_audit.v1",
        "status": "success",
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "model": {
            "model_id": args.model_id,
            "resolved_revision": args.revision,
            "tokenizer_class":
                type(tokenizer).__name__,
            "add_special_tokens": True,
            "truncation": False,
            "model_max_length":
                args.model_max_length,
        },
        "candidate_corpus": {
            "candidate_count": len(source_rows),
            "source_documents_sha256":
                source_sha256,
            "candidate_manifest_sha256":
                manifest_sha256,
            "document_encoding":
                "file_name_and_contents",
            "candidate_order_preserved": True,
        },
        "statistics": {
            "minimum_tokens": min(token_lengths),
            "maximum_tokens": max(token_lengths),
            "mean_tokens":
                statistics.fmean(token_lengths),
            "median_tokens":
                statistics.median(token_lengths),
            "p75_tokens":
                percentile_nearest_rank(
                    sorted_lengths,
                    75,
                ),
            "p90_tokens":
                percentile_nearest_rank(
                    sorted_lengths,
                    90,
                ),
            "p95_tokens":
                percentile_nearest_rank(
                    sorted_lengths,
                    95,
                ),
            "p99_tokens":
                percentile_nearest_rank(
                    sorted_lengths,
                    99,
                ),
            "total_tokens":
                sum(token_lengths),
            "count_exceeding_model_max":
                len(over_limit_rows),
            "fraction_exceeding_model_max": (
                len(over_limit_rows)
                / len(token_lengths)
            ),
            "threshold_counts_strictly_greater":
                threshold_counts,
        },
        "gold": {
            "document_index": gold_index,
            "path": audit_rows[gold_index]["path"],
            "tokens_with_special_tokens":
                audit_rows[gold_index][
                    "tokens_with_special_tokens"
                ],
            "exceeds_model_max_length":
                audit_rows[gold_index][
                    "exceeds_model_max_length"
                ],
        },
        "longest_documents": [
            {
                "document_index":
                    row["document_index"],
                "path": row["path"],
                "tokens":
                    row["tokens_with_special_tokens"],
                "tokens_over_limit":
                    row["tokens_over_limit"],
                "retained_fraction_if_head_truncated":
                    row[
                        "retained_fraction_if_head_truncated"
                    ],
            }
            for row in longest_rows
        ],
        "runtime": {
            "tokenizer_load_seconds":
                tokenizer_load_seconds,
            "audit_seconds": audit_seconds,
            "documents_per_second": (
                len(source_rows) / audit_seconds
            ),
        },
        "artifacts": {
            "token_lengths_jsonl":
                audit_jsonl_path.relative_to(
                    project_root
                ).as_posix(),
            "token_lengths_jsonl_sha256":
                sha256_bytes(
                    audit_jsonl_path.read_bytes()
                ),
        },
    }

    write_json_atomic(
        audit_summary_path,
        summary,
    )

    print()
    print("CODERANKEMBED_TOKEN_AUDIT_SUCCESS")
    print(
        "candidate_count:",
        len(token_lengths),
    )
    print(
        "minimum_tokens:",
        min(token_lengths),
    )
    print(
        "maximum_tokens:",
        max(token_lengths),
    )
    print(
        "mean_tokens:",
        round(
            statistics.fmean(token_lengths),
            3,
        ),
    )
    print(
        "median_tokens:",
        statistics.median(token_lengths),
    )
    print(
        "p90_tokens:",
        summary["statistics"]["p90_tokens"],
    )
    print(
        "p95_tokens:",
        summary["statistics"]["p95_tokens"],
    )
    print(
        "p99_tokens:",
        summary["statistics"]["p99_tokens"],
    )
    print(
        "count_exceeding_8192:",
        len(over_limit_rows),
    )
    print(
        "fraction_exceeding_8192:",
        round(
            len(over_limit_rows)
            / len(token_lengths),
            6,
        ),
    )
    print(
        "gold_tokens:",
        audit_rows[gold_index][
            "tokens_with_special_tokens"
        ],
    )
    print(
        "audit_seconds:",
        round(audit_seconds, 3),
    )
    print(
        "audit_jsonl:",
        audit_jsonl_path.relative_to(
            project_root
        ),
    )
    print(
        "summary_json:",
        audit_summary_path.relative_to(
            project_root
        ),
    )

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(
            "CODERANKEMBED_TOKEN_AUDIT_FAILED:",
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        raise
