from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


DEFAULT_TOP_K = 20
DEFAULT_DIAGNOSTIC_K = 100
EXPECTED_CANDIDATE_COUNT = 823
GOLD_PATH = "sympy/core/_print_helpers.py"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain a JSON object")

    return value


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
    value: dict[str, Any],
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")

    temporary.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    temporary.replace(path)


def write_single_jsonl_atomic(
    path: Path,
    value: dict[str, Any],
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")

    temporary.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )

    temporary.replace(path)


def get_embedding_dimension(
    model: SentenceTransformer,
) -> int:
    if hasattr(model, "get_embedding_dimension"):
        dimension = model.get_embedding_dimension()
    else:
        dimension = model.get_sentence_embedding_dimension()

    if dimension is None:
        raise RuntimeError(
            "Could not determine embedding dimension"
        )

    return int(dimension)


def find_value_recursively(
    value: Any,
    keys: set[str],
) -> Any:
    if isinstance(value, dict):
        for key, child in value.items():
            if key in keys:
                return child

        for child in value.values():
            found = find_value_recursively(child, keys)

            if found is not None:
                return found

    elif isinstance(value, list):
        for child in value:
            found = find_value_recursively(child, keys)

            if found is not None:
                return found

    return None


def get_path_from_dict(
    value: dict[str, Any],
) -> str | None:
    for key in (
        "path",
        "document_id",
        "docid",
        "id",
        "file",
        "filename",
    ):
        candidate = value.get(key)

        if isinstance(candidate, str):
            return candidate

    metadata = value.get("metadata")

    if isinstance(metadata, dict):
        return get_path_from_dict(metadata)

    return None


def collect_ranked_list_candidates(
    value: Any,
) -> list[list[dict[str, Any]]]:
    candidates: list[list[dict[str, Any]]] = []

    if isinstance(value, list):
        parsed: list[dict[str, Any]] = []

        for list_index, child in enumerate(value):
            if not isinstance(child, dict):
                continue

            path = get_path_from_dict(child)

            if path is None:
                continue

            rank_value = child.get("rank")

            if isinstance(rank_value, int):
                rank = rank_value
            else:
                rank = list_index + 1

            score = child.get("score")

            parsed.append(
                {
                    "rank": rank,
                    "path": path,
                    "score": (
                        float(score)
                        if isinstance(score, (int, float))
                        else None
                    ),
                }
            )

        if parsed:
            candidates.append(parsed)

        for child in value:
            candidates.extend(
                collect_ranked_list_candidates(child)
            )

    elif isinstance(value, dict):
        for child in value.values():
            candidates.extend(
                collect_ranked_list_candidates(child)
            )

    return candidates


def extract_bm25_top100(
    diagnostic: Any,
    bm25_top20_paths: list[str],
) -> list[dict[str, Any]]:
    candidates = collect_ranked_list_candidates(
        diagnostic
    )

    if not candidates:
        return []

    top20_set = set(bm25_top20_paths)

    def candidate_score(
        rows: list[dict[str, Any]],
    ) -> tuple[int, int]:
        overlap = len(
            top20_set.intersection(
                row["path"]
                for row in rows
            )
        )

        return overlap, len(rows)

    return max(
        candidates,
        key=candidate_score,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run CodeRankEmbed retrieval over the frozen "
            "823-file SWE-bench corpus."
        )
    )

    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
    )
    parser.add_argument(
        "--diagnostic-k",
        type=int,
        default=DEFAULT_DIAGNOSTIC_K,
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()

    artifact_dir = (
        project_root
        / "artifacts/coderankembed_smoke"
    )

    run_dir = (
        project_root
        / "runs/smoke_coderankembed"
    )

    candidate_manifest_path = (
        artifact_dir / "candidate_manifest.jsonl"
    )

    candidate_meta_path = (
        artifact_dir / "candidate_manifest.meta.json"
    )

    embeddings_path = (
        artifact_dir / "document_embeddings.npy"
    )

    embeddings_meta_path = (
        artifact_dir / "document_embeddings.meta.json"
    )

    index_manifest_path = (
        artifact_dir / "index_manifest.json"
    )

    preflight_path = (
        artifact_dir / "model_preflight.json"
    )

    bm25_retrieval_path = (
        project_root
        / "runs/smoke_bm25/retrieval.jsonl"
    )

    bm25_metrics_path = (
        project_root
        / "artifacts/bm25_smoke/retrieval_metrics.json"
    )

    bm25_top100_path = (
        project_root
        / "artifacts/bm25_smoke/top100_diagnostic.json"
    )

    required_paths = (
        candidate_manifest_path,
        candidate_meta_path,
        embeddings_path,
        embeddings_meta_path,
        index_manifest_path,
        preflight_path,
        bm25_retrieval_path,
    )

    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    retrieval_path = (
        run_dir / "retrieval.jsonl"
    )

    top100_path = (
        run_dir / "ranking_top100.json"
    )

    top100_text_path = (
        run_dir / "top100.txt"
    )

    metrics_path = (
        run_dir / "retrieval_metrics.json"
    )

    comparison_path = (
        run_dir
        / "retrieval_comparison_bm25.json"
    )

    candidate_rows = read_jsonl(
        candidate_manifest_path
    )

    candidate_meta = read_json(
        candidate_meta_path
    )

    embeddings_meta = read_json(
        embeddings_meta_path
    )

    index_manifest = read_json(
        index_manifest_path
    )

    preflight = read_json(
        preflight_path
    )

    bm25_rows = read_jsonl(
        bm25_retrieval_path
    )

    if len(candidate_rows) != EXPECTED_CANDIDATE_COUNT:
        raise RuntimeError(
            "Unexpected candidate count: "
            f"{len(candidate_rows)}"
        )

    if len(bm25_rows) != 1:
        raise RuntimeError(
            "Expected exactly one BM25 retrieval record"
        )

    candidate_manifest_sha256 = sha256_bytes(
        candidate_manifest_path.read_bytes()
    )

    embeddings_sha256 = sha256_bytes(
        embeddings_path.read_bytes()
    )

    if (
        candidate_manifest_sha256
        != index_manifest["candidate_manifest_sha256"]
    ):
        raise RuntimeError(
            "Candidate manifest SHA256 mismatch"
        )

    if (
        embeddings_sha256
        != index_manifest["document_embeddings_sha256"]
    ):
        raise RuntimeError(
            "Embedding SHA256 mismatch"
        )

    embeddings = np.load(
        embeddings_path,
        mmap_mode="r",
        allow_pickle=False,
    )

    expected_shape = (
        EXPECTED_CANDIDATE_COUNT,
        index_manifest["embedding_dimension"],
    )

    if embeddings.shape != expected_shape:
        raise RuntimeError(
            "Embedding shape mismatch: "
            f"expected={expected_shape}, "
            f"actual={embeddings.shape}"
        )

    if embeddings.dtype != np.float32:
        raise RuntimeError(
            "Document embeddings must be float32"
        )

    candidate_paths = [
        row["path"]
        for row in candidate_rows
    ]

    if len(set(candidate_paths)) != len(
        candidate_paths
    ):
        raise RuntimeError(
            "Candidate paths are not unique"
        )

    if candidate_paths[106] != GOLD_PATH:
        raise RuntimeError(
            "Gold candidate index changed"
        )

    bm25_record = bm25_rows[0]
    query_text = bm25_record["query_text"]
    query_sha256 = bm25_record["query_sha256"]

    if sha256_text(query_text) != query_sha256:
        raise RuntimeError(
            "BM25 query SHA256 mismatch"
        )

    model_id = index_manifest["model_id"]
    model_revision = index_manifest[
        "model_revision"
    ]

    query_prefix = preflight["query"][
        "instruction_prefix"
    ]

    query_input = query_prefix + query_text

    max_seq_length = embeddings_meta[
        "model"
    ]["model_max_seq_length"]

    print("model_id:", model_id)
    print("model_revision:", model_revision)
    print("candidate_count:", len(candidate_rows))
    print("query_sha256:", query_sha256)
    print("query_prefix:", repr(query_prefix))
    print("device:", torch.cuda.get_device_name(0))

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    load_start = time.perf_counter()

    model = SentenceTransformer(
        model_id,
        revision=model_revision,
        trust_remote_code=True,
        device="cuda",
        cache_folder=os.environ.get("HF_HOME"),
    )

    model.eval()
    model.max_seq_length = max_seq_length

    load_seconds = time.perf_counter() - load_start

    embedding_dimension = get_embedding_dimension(
        model
    )

    if (
        embedding_dimension
        != embeddings.shape[1]
    ):
        raise RuntimeError(
            "Query and document embedding dimensions differ"
        )

    query_token_count = len(
        model.tokenizer(
            query_input,
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )["input_ids"]
    )

    query_encode_start = time.perf_counter()

    with torch.inference_mode():
        query_embedding = model.encode(
            [query_input],
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0]

    query_encode_seconds = (
        time.perf_counter() - query_encode_start
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32,
    )

    if query_embedding.shape != (
        embedding_dimension,
    ):
        raise RuntimeError(
            "Unexpected query embedding shape"
        )

    if not np.isfinite(query_embedding).all():
        raise RuntimeError(
            "Query embedding contains NaN or Inf"
        )

    query_norm = float(
        np.linalg.norm(query_embedding)
    )

    if not np.isclose(
        query_norm,
        1.0,
        atol=1e-4,
    ):
        raise RuntimeError(
            f"Query embedding norm is {query_norm}"
        )

    search_start = time.perf_counter()

    scores = np.asarray(
        embeddings @ query_embedding,
        dtype=np.float32,
    )

    ranked_indices = sorted(
        range(len(candidate_rows)),
        key=lambda index: (
            -float(scores[index]),
            candidate_paths[index],
        ),
    )

    search_seconds = (
        time.perf_counter() - search_start
    )

    gold_rank = (
        ranked_indices.index(106)
        + 1
    )

    ranked_hits: list[dict[str, Any]] = []

    for rank, document_index in enumerate(
        ranked_indices,
        start=1,
    ):
        ranked_hits.append(
            {
                "rank": rank,
                "document_index": document_index,
                "path": candidate_paths[
                    document_index
                ],
                "score": float(
                    scores[document_index]
                ),
                "kind": "file",
                "metadata": {},
            }
        )

    top20_hits = ranked_hits[: args.top_k]
    diagnostic_hits = ranked_hits[
        : args.diagnostic_k
    ]

    retrieval_record: dict[str, Any] = {
        "schema_version": "retrieval.v1",
        "instance_id":
            bm25_record["instance_id"],
        "repo": bm25_record["repo"],
        "base_commit":
            bm25_record["base_commit"],
        "query_field":
            bm25_record["query_field"],
        "query_text": query_text,
        "query_sha256": query_sha256,
        "retriever_name": "coderankembed",
        "retriever_type": "dense",
        "implementation": (
            "nomic-ai/CodeRankEmbed via "
            "SentenceTransformer"
        ),
        "config": {
            "top_k": args.top_k,
            "diagnostic_k":
                args.diagnostic_k,
            "candidate_count":
                len(candidate_rows),
            "document_encoding":
                "file_name_and_contents",
            "include_tests": False,
            "model_id": model_id,
            "model_revision":
                model_revision,
            "embedding_dimension":
                embedding_dimension,
            "model_max_seq_length":
                max_seq_length,
            "document_truncation":
                "right-side head truncation",
            "query_prefix":
                query_prefix,
            "normalize_embeddings":
                True,
            "score_function":
                "normalized dot product",
            "tie_breaker":
                "path ascending",
        },
        "hits": [
            {
                "rank": hit["rank"],
                "path": hit["path"],
                "score": hit["score"],
                "kind": "file",
                "metadata": {},
            }
            for hit in top20_hits
        ],
        "metadata": {
            "candidate_manifest_path":
                candidate_manifest_path.relative_to(
                    project_root
                ).as_posix(),
            "candidate_manifest_sha256":
                candidate_manifest_sha256,
            "document_embeddings_path":
                embeddings_path.relative_to(
                    project_root
                ).as_posix(),
            "document_embeddings_sha256":
                embeddings_sha256,
            "index_manifest_path":
                index_manifest_path.relative_to(
                    project_root
                ).as_posix(),
        },
    }

    write_single_jsonl_atomic(
        retrieval_path,
        retrieval_record,
    )

    top100_record: dict[str, Any] = {
        "schema_version":
            "coderankembed_ranking.v1",
        "instance_id":
            bm25_record["instance_id"],
        "retriever_name":
            "coderankembed",
        "candidate_count":
            len(candidate_rows),
        "diagnostic_k":
            args.diagnostic_k,
        "gold_path": GOLD_PATH,
        "gold_rank": gold_rank,
        "hits": diagnostic_hits,
    }

    write_json_atomic(
        top100_path,
        top100_record,
    )

    top100_text_path.write_text(
        "".join(
            f"{hit['rank']:3d}\t"
            f"{hit['score']:.8f}\t"
            f"{hit['document_index']:3d}\t"
            f"{hit['path']}\n"
            for hit in diagnostic_hits
        ),
        encoding="utf-8",
    )

    recall_cutoffs = (
        1,
        5,
        10,
        20,
        50,
        100,
    )

    recall_at = {
        str(cutoff): int(
            gold_rank <= cutoff
        )
        for cutoff in recall_cutoffs
    }

    metrics: dict[str, Any] = {
        "schema_version":
            "retrieval_metrics.v1",
        "status": "success",
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "instance_id":
            bm25_record["instance_id"],
        "retriever_name":
            "coderankembed",
        "candidate_count":
            len(candidate_rows),
        "gold_paths": [GOLD_PATH],
        "best_relevant_rank":
            gold_rank,
        "recall_at": recall_at,
        "mrr": 1.0 / gold_rank,
        "gold_score": float(
            scores[106]
        ),
        "query": {
            "raw_query_sha256":
                query_sha256,
            "encoded_query_sha256":
                sha256_text(query_input),
            "tokens_untruncated":
                query_token_count,
            "query_prefix":
                query_prefix,
        },
        "runtime": {
            "model_load_seconds":
                load_seconds,
            "query_encode_seconds":
                query_encode_seconds,
            "search_seconds":
                search_seconds,
            "peak_vram_gib": (
                torch.cuda.max_memory_allocated()
                / (2**30)
            ),
        },
        "artifacts": {
            "retrieval_jsonl":
                retrieval_path.relative_to(
                    project_root
                ).as_posix(),
            "top100_json":
                top100_path.relative_to(
                    project_root
                ).as_posix(),
            "top100_txt":
                top100_text_path.relative_to(
                    project_root
                ).as_posix(),
        },
    }

    write_json_atomic(
        metrics_path,
        metrics,
    )

    bm25_top20 = bm25_record["hits"]
    bm25_top20_paths = [
        hit["path"]
        for hit in bm25_top20
    ]

    dense_top20_paths = [
        hit["path"]
        for hit in top20_hits
    ]

    overlap_paths = [
        path
        for path in dense_top20_paths
        if path in set(bm25_top20_paths)
    ]

    only_dense = [
        path
        for path in dense_top20_paths
        if path not in set(bm25_top20_paths)
    ]

    only_bm25 = [
        path
        for path in bm25_top20_paths
        if path not in set(dense_top20_paths)
    ]

    bm25_metrics_raw: dict[str, Any] | None = None

    if bm25_metrics_path.is_file():
        bm25_metrics_raw = read_json(
            bm25_metrics_path
        )

    bm25_gold_rank = None

    if bm25_metrics_raw is not None:
        raw_rank = find_value_recursively(
            bm25_metrics_raw,
            {
                "best_relevant_rank",
                "gold_rank",
                "relevant_rank",
            },
        )

        if isinstance(raw_rank, int):
            bm25_gold_rank = raw_rank

    bm25_top100: list[dict[str, Any]] = []

    if bm25_top100_path.is_file():
        diagnostic = json.loads(
            bm25_top100_path.read_text(
                encoding="utf-8"
            )
        )

        bm25_top100 = extract_bm25_top100(
            diagnostic,
            bm25_top20_paths,
        )

        if bm25_gold_rank is None:
            for row in bm25_top100:
                if row["path"] == GOLD_PATH:
                    bm25_gold_rank = int(
                        row["rank"]
                    )
                    break

    comparison: dict[str, Any] = {
        "schema_version":
            "retrieval_comparison.v1",
        "status": "success",
        "instance_id":
            bm25_record["instance_id"],
        "candidate_contract": {
            "candidate_count":
                len(candidate_rows),
            "same_repository":
                True,
            "same_base_commit":
                True,
            "same_query_text":
                True,
            "same_include_tests":
                True,
            "dense_document_encoding":
                "file_name_and_contents",
            "bm25_document_encoding":
                bm25_record["config"][
                    "document_encoding"
                ],
        },
        "bm25": {
            "retriever_name":
                bm25_record[
                    "retriever_name"
                ],
            "top20_paths":
                bm25_top20_paths,
            "gold_rank":
                bm25_gold_rank,
            "gold_in_top20":
                GOLD_PATH
                in bm25_top20_paths,
            "gold_in_top100": (
                bm25_gold_rank is not None
                and bm25_gold_rank <= 100
            ),
        },
        "coderankembed": {
            "retriever_name":
                "coderankembed",
            "top20_paths":
                dense_top20_paths,
            "gold_rank":
                gold_rank,
            "gold_in_top20":
                gold_rank <= 20,
            "gold_in_top100":
                gold_rank <= 100,
            "mrr":
                1.0 / gold_rank,
        },
        "top20_overlap": {
            "count":
                len(overlap_paths),
            "jaccard": (
                len(overlap_paths)
                / len(
                    set(
                        dense_top20_paths
                    ).union(
                        bm25_top20_paths
                    )
                )
            ),
            "paths":
                overlap_paths,
            "only_coderankembed":
                only_dense,
            "only_bm25":
                only_bm25,
        },
        "score_comparability": {
            "direct_score_comparison_valid":
                False,
            "reason": (
                "BM25 scores and cosine similarity "
                "have different scales."
            ),
        },
    }

    write_json_atomic(
        comparison_path,
        comparison,
    )

    print()
    print(
        "CODERANKEMBED_RETRIEVAL_SUCCESS"
    )
    print("candidate_count:", len(candidate_rows))
    print("query_tokens:", query_token_count)
    print("gold_path:", GOLD_PATH)
    print("gold_rank:", gold_rank)
    print("gold_score:", float(scores[106]))
    print("recall_at:", recall_at)
    print("mrr:", 1.0 / gold_rank)
    print(
        "bm25_gold_rank:",
        bm25_gold_rank,
    )
    print(
        "top20_overlap_count:",
        len(overlap_paths),
    )
    print(
        "top20_jaccard:",
        comparison[
            "top20_overlap"
        ]["jaccard"],
    )
    print(
        "query_encode_seconds:",
        round(query_encode_seconds, 6),
    )
    print(
        "search_seconds:",
        round(search_seconds, 6),
    )

    print()
    print("===== CODERANKEMBED TOP 20 =====")

    for hit in top20_hits:
        marker = (
            " <== GOLD"
            if hit["path"] == GOLD_PATH
            else ""
        )

        print(
            f"{hit['rank']:2d} "
            f"{hit['score']:.8f} "
            f"{hit['path']}"
            f"{marker}"
        )

    print()
    print(
        "retrieval_path:",
        retrieval_path.relative_to(
            project_root
        ),
    )
    print(
        "metrics_path:",
        metrics_path.relative_to(
            project_root
        ),
    )
    print(
        "comparison_path:",
        comparison_path.relative_to(
            project_root
        ),
    )

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(
            "CODERANKEMBED_RETRIEVAL_FAILED:",
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        raise
