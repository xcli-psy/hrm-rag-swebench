from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


DEFAULT_MODEL_ID = "nomic-ai/CodeRankEmbed"
DEFAULT_REVISION = (
    "3c4b60807d71f79b43f3c4363786d9493691f8b1"
)
DEFAULT_MAX_LENGTH = 8192
DEFAULT_EXPECTED_COUNT = 823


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


def relative_path(path: Path, project_root: Path) -> str:
    try:
        return path.resolve().relative_to(
            project_root.resolve()
        ).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def get_embedding_dimension(
    model: SentenceTransformer,
) -> int:
    if hasattr(model, "get_embedding_dimension"):
        value = model.get_embedding_dimension()
    else:
        value = model.get_sentence_embedding_dimension()

    if value is None:
        raise RuntimeError(
            "SentenceTransformer returned no embedding dimension"
        )

    return int(value)



def _resolve_project_path(
    project_root: Path,
    value: Path,
) -> Path:
    value = Path(value)

    if value.is_absolute():
        return value

    return (
        Path(project_root).resolve()
        / value
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate normalized CodeRankEmbed embeddings for "
            "the frozen 823-file BM25 candidate corpus."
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
        "--max-seq-length",
        type=int,
        default=DEFAULT_MAX_LENGTH,
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        default=DEFAULT_EXPECTED_COUNT,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--force",
        action="store_true",
    )

    parser.add_argument(
        "--source-documents-path",
        type=Path,
        default=Path(
            "artifacts/bm25_smoke/"
            "sympy__sympy-20590/"
            "documents.jsonl"
        ),
        help=(
            "Exact BM25 documents.jsonl used "
            "as the document-text source."
        ),
    )
    parser.add_argument(
        "--candidate-manifest-path",
        type=Path,
        default=Path(
            "artifacts/coderankembed_smoke/"
            "candidate_manifest.jsonl"
        ),
        help=(
            "Frozen candidate manifest whose row "
            "order defines embedding row order."
        ),
    )
    parser.add_argument(
        "--candidate-meta-path",
        type=Path,
        default=Path(
            "artifacts/coderankembed_smoke/"
            "candidate_manifest.meta.json"
        ),
        help=(
            "Metadata for the frozen candidate "
            "manifest."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "artifacts/coderankembed_smoke"
        ),
        help=(
            "Directory receiving document embedding "
            "artifacts and logs."
        ),
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")

    project_root = args.project_root.resolve()

    source_documents_path = _resolve_project_path(
        args.project_root,
        args.source_documents_path,
    )

    manifest_path = _resolve_project_path(
        args.project_root,
        args.candidate_manifest_path,
    )

    manifest_meta_path = _resolve_project_path(
        args.project_root,
        args.candidate_meta_path,
    )

    preflight_path = (
        project_root
        / "artifacts/coderankembed_smoke"
        / "model_preflight.json"
    )

    token_audit_path = (
        project_root
        / "artifacts/coderankembed_smoke"
        / "document_token_lengths.jsonl"
    )

    token_audit_summary_path = (
        project_root
        / "artifacts/coderankembed_smoke"
        / "document_token_lengths.summary.json"
    )

    output_dir = _resolve_project_path(
        args.project_root,
        args.output_dir,
    )

    embeddings_path = (
        output_dir / "document_embeddings.npy"
    )

    partial_embeddings_path = (
        output_dir / "document_embeddings.partial.npy"
    )

    progress_path = (
        output_dir / "document_embeddings.progress.json"
    )

    metadata_path = (
        output_dir / "document_embeddings.meta.json"
    )

    index_manifest_path = (
        output_dir / "index_manifest.json"
    )

    required_paths = (
        source_documents_path,
        manifest_path,
        manifest_meta_path,
        preflight_path,
        token_audit_path,
        token_audit_summary_path,
    )

    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    output_dir.mkdir(parents=True, exist_ok=True)

    if args.force:
        for path in (
            embeddings_path,
            partial_embeddings_path,
            progress_path,
            metadata_path,
            index_manifest_path,
        ):
            path.unlink(missing_ok=True)

    if embeddings_path.exists() and not args.force:
        raise FileExistsError(
            f"{embeddings_path} already exists. "
            "Use --force only if rebuilding intentionally."
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Run on the GPU instance."
        )

    source_rows = read_jsonl(source_documents_path)
    manifest_rows = read_jsonl(manifest_path)
    manifest_meta = read_json(manifest_meta_path)
    preflight = read_json(preflight_path)
    token_audit_rows = read_jsonl(token_audit_path)
    token_audit_summary = read_json(
        token_audit_summary_path
    )

    candidate_count = len(source_rows)

    if candidate_count != args.expected_count:
        raise RuntimeError(
            f"Expected {args.expected_count} source documents, "
            f"got {candidate_count}"
        )

    if len(manifest_rows) != candidate_count:
        raise RuntimeError(
            "Manifest and source document counts differ"
        )

    if len(token_audit_rows) != candidate_count:
        raise RuntimeError(
            "Token audit and source document counts differ"
        )

    source_documents_sha256 = sha256_bytes(
        source_documents_path.read_bytes()
    )

    candidate_manifest_sha256 = sha256_bytes(
        manifest_path.read_bytes()
    )

    token_audit_sha256 = sha256_bytes(
        token_audit_path.read_bytes()
    )

    if (
        source_documents_sha256
        != manifest_meta["source_documents_sha256"]
    ):
        raise RuntimeError(
            "Source documents SHA256 mismatch"
        )

    if (
        candidate_manifest_sha256
        != manifest_meta["candidate_manifest_sha256"]
    ):
        raise RuntimeError(
            "Candidate manifest SHA256 mismatch"
        )

    if preflight["status"] != "success":
        raise RuntimeError(
            "CodeRankEmbed preflight did not succeed"
        )

    if preflight["model"]["model_id"] != args.model_id:
        raise RuntimeError(
            "Model ID differs from the preflight artifact"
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
        != args.max_seq_length
    ):
        raise RuntimeError(
            "Max sequence length differs from preflight"
        )

    if (
        token_audit_summary["model"]["model_max_length"]
        != args.max_seq_length
    ):
        raise RuntimeError(
            "Max sequence length differs from token audit"
        )

    document_texts: list[str] = []
    document_paths: list[str] = []

    for index, (
        source,
        manifest,
        audit,
    ) in enumerate(
        zip(
            source_rows,
            manifest_rows,
            token_audit_rows,
        )
    ):
        document_id = source.get("id")
        document_text = source.get("contents")

        if not isinstance(document_id, str):
            raise TypeError(
                f"Invalid document ID at index {index}"
            )

        if not isinstance(document_text, str):
            raise TypeError(
                f"Invalid document text at index {index}"
            )

        if manifest["document_index"] != index:
            raise RuntimeError(
                f"Manifest index mismatch at {index}"
            )

        if manifest["document_id"] != document_id:
            raise RuntimeError(
                f"Manifest document ID mismatch at {index}"
            )

        if audit["document_index"] != index:
            raise RuntimeError(
                f"Token audit index mismatch at {index}"
            )

        if audit["document_id"] != document_id:
            raise RuntimeError(
                f"Token audit document ID mismatch at {index}"
            )

        actual_text_hash = sha256_text(document_text)

        if (
            actual_text_hash
            != manifest["document_text_sha256"]
        ):
            raise RuntimeError(
                f"Document text SHA mismatch at {index}"
            )

        expected_prefix = document_id + "\n"

        if not document_text.startswith(expected_prefix):
            raise RuntimeError(
                f"Document path prefix missing at index {index}"
            )

        document_paths.append(document_id)
        document_texts.append(document_text)

    print("model_id:", args.model_id)
    print("revision:", args.revision)
    print("candidate_count:", candidate_count)
    print("device:", torch.cuda.get_device_name(0))
    print("requested_batch_size:", args.batch_size)
    print("max_seq_length:", args.max_seq_length)
    print(
        "documents_exceeding_max:",
        token_audit_summary["statistics"][
            "count_exceeding_model_max"
        ],
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    load_start = time.perf_counter()

    model = SentenceTransformer(
        args.model_id,
        revision=args.revision,
        trust_remote_code=True,
        device="cuda",
        cache_folder=os.environ.get("HF_HOME"),
    )

    model.eval()
    model.max_seq_length = args.max_seq_length

    load_seconds = time.perf_counter() - load_start

    tokenizer = model.tokenizer

    if tokenizer.truncation_side != "right":
        raise RuntimeError(
            "Expected right-side tokenizer truncation, got "
            f"{tokenizer.truncation_side!r}"
        )

    embedding_dimension = get_embedding_dimension(model)

    if (
        embedding_dimension
        != preflight["model"]["embedding_dimension"]
    ):
        raise RuntimeError(
            "Embedding dimension differs from preflight"
        )

    for index, path in enumerate(document_paths):
        prefix_tokens = tokenizer(
            path + "\n",
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )["input_ids"]

        if len(prefix_tokens) >= args.max_seq_length:
            raise RuntimeError(
                "A document path alone exceeds the model limit: "
                f"{path}"
            )

    progress_contract = {
        "schema_version":
            "coderankembed_embedding_progress.v1",
        "model_id": args.model_id,
        "resolved_revision": args.revision,
        "candidate_count": candidate_count,
        "embedding_dimension": embedding_dimension,
        "candidate_manifest_sha256":
            candidate_manifest_sha256,
        "source_documents_sha256":
            source_documents_sha256,
        "max_seq_length": args.max_seq_length,
        "truncation_side": "right",
        "normalize_embeddings": True,
    }

    if partial_embeddings_path.exists():
        if not progress_path.is_file():
            raise RuntimeError(
                "Partial embeddings exist without progress metadata"
            )

        progress = read_json(progress_path)

        for key, expected_value in (
            progress_contract.items()
        ):
            if progress.get(key) != expected_value:
                raise RuntimeError(
                    "Existing progress metadata does not match "
                    f"the current run for key {key!r}"
                )

        next_index = int(progress["next_index"])

        embedding_memmap = np.lib.format.open_memmap(
            partial_embeddings_path,
            mode="r+",
        )

        if embedding_memmap.shape != (
            candidate_count,
            embedding_dimension,
        ):
            raise RuntimeError(
                "Partial embedding array has the wrong shape"
            )

        print("resume_from_index:", next_index)

    else:
        next_index = 0

        embedding_memmap = np.lib.format.open_memmap(
            partial_embeddings_path,
            mode="w+",
            dtype=np.float32,
            shape=(
                candidate_count,
                embedding_dimension,
            ),
        )

        initial_progress = {
            **progress_contract,
            "next_index": 0,
            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "updated_at": datetime.now(
                timezone.utc
            ).isoformat(),
        }

        write_json_atomic(
            progress_path,
            initial_progress,
        )

    encode_start = time.perf_counter()
    oom_fallback_batches = 0

    for start in range(
        next_index,
        candidate_count,
        args.batch_size,
    ):
        end = min(
            candidate_count,
            start + args.batch_size,
        )

        texts = document_texts[start:end]

        try:
            with torch.inference_mode():
                batch_embeddings = model.encode(
                    texts,
                    batch_size=len(texts),
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                )

        except torch.cuda.OutOfMemoryError:
            if len(texts) == 1:
                raise

            oom_fallback_batches += 1

            torch.cuda.empty_cache()

            individual_embeddings: list[np.ndarray] = []

            for text in texts:
                with torch.inference_mode():
                    one_embedding = model.encode(
                        [text],
                        batch_size=1,
                        show_progress_bar=False,
                        convert_to_numpy=True,
                        normalize_embeddings=True,
                    )

                individual_embeddings.append(
                    np.asarray(
                        one_embedding[0],
                        dtype=np.float32,
                    )
                )

            batch_embeddings = np.stack(
                individual_embeddings,
                axis=0,
            )

        batch_embeddings = np.asarray(
            batch_embeddings,
            dtype=np.float32,
        )

        expected_shape = (
            end - start,
            embedding_dimension,
        )

        if batch_embeddings.shape != expected_shape:
            raise RuntimeError(
                "Unexpected batch embedding shape: "
                f"expected={expected_shape}, "
                f"actual={batch_embeddings.shape}"
            )

        if not np.isfinite(batch_embeddings).all():
            raise RuntimeError(
                f"Non-finite embedding in batch {start}:{end}"
            )

        batch_norms = np.linalg.norm(
            batch_embeddings,
            axis=1,
        )

        if not np.allclose(
            batch_norms,
            np.ones_like(batch_norms),
            atol=1e-4,
        ):
            raise RuntimeError(
                f"Non-unit embedding norm in batch {start}:{end}"
            )

        embedding_memmap[start:end] = batch_embeddings
        embedding_memmap.flush()

        write_json_atomic(
            progress_path,
            {
                **progress_contract,
                "next_index": end,
                "updated_at": datetime.now(
                    timezone.utc
                ).isoformat(),
            },
        )

        if (
            end == candidate_count
            or end % 20 == 0
            or start == 0
        ):
            elapsed = time.perf_counter() - encode_start
            print(
                f"encoded={end}/{candidate_count} "
                f"elapsed_seconds={elapsed:.3f}"
            )

    encode_seconds = time.perf_counter() - encode_start

    embedding_memmap.flush()
    del embedding_memmap

    completed_embeddings = np.load(
        partial_embeddings_path,
        mmap_mode="r",
        allow_pickle=False,
    )

    if completed_embeddings.shape != (
        candidate_count,
        embedding_dimension,
    ):
        raise RuntimeError(
            "Completed embedding array has wrong shape"
        )

    if completed_embeddings.dtype != np.float32:
        raise RuntimeError(
            "Completed embedding array is not float32"
        )

    if not np.isfinite(completed_embeddings).all():
        raise RuntimeError(
            "Completed embedding array contains NaN or Inf"
        )

    final_norms = np.linalg.norm(
        completed_embeddings,
        axis=1,
    )

    minimum_norm = float(final_norms.min())
    maximum_norm = float(final_norms.max())
    mean_norm = float(final_norms.mean())

    if not np.allclose(
        final_norms,
        np.ones_like(final_norms),
        atol=1e-4,
    ):
        raise RuntimeError(
            "Completed embeddings are not unit normalized"
        )

    del completed_embeddings

    os.replace(
        partial_embeddings_path,
        embeddings_path,
    )

    progress_path.unlink(missing_ok=True)

    embeddings_sha256 = sha256_bytes(
        embeddings_path.read_bytes()
    )

    peak_vram_bytes = (
        torch.cuda.max_memory_allocated()
    )

    over_limit_count = token_audit_summary[
        "statistics"
    ]["count_exceeding_model_max"]

    metadata: dict[str, Any] = {
        "schema_version":
            "coderankembed_document_embeddings.v1",
        "status": "success",
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "model": {
            "model_id": args.model_id,
            "resolved_revision":
                args.revision,
            "trust_remote_code": True,
            "embedding_dimension":
                embedding_dimension,
            "parameter_dtype":
                str(next(model.parameters()).dtype),
            "model_max_seq_length":
                args.max_seq_length,
            "tokenizer_class":
                type(tokenizer).__name__,
            "tokenizer_truncation_side":
                tokenizer.truncation_side,
            "normalize_embeddings": True,
            "similarity":
                "cosine via normalized dot product",
        },
        "document_input": {
            "source":
                relative_path(
                    source_documents_path,
                    project_root,
                ),
            "document_encoding":
                "file_name_and_contents",
            "exact_text_definition":
                "relative_path + '\\n' + file_contents",
            "candidate_order":
                "source documents.jsonl order",
            "truncation_policy":
                "right-side head truncation",
            "path_preserved":
                True,
            "max_seq_length":
                args.max_seq_length,
            "documents_exceeding_max_length":
                over_limit_count,
            "fraction_exceeding_max_length":
                token_audit_summary[
                    "statistics"
                ][
                    "fraction_exceeding_model_max"
                ],
        },
        "candidate_corpus": {
            "candidate_count":
                candidate_count,
            "source_documents_sha256":
                source_documents_sha256,
            "candidate_manifest_sha256":
                candidate_manifest_sha256,
            "token_audit_sha256":
                token_audit_sha256,
            "path_order_sha256":
                manifest_meta[
                    "path_order_sha256"
                ],
            "base_commit":
                manifest_meta["base_commit"],
            "base_tree":
                manifest_meta["base_tree"],
        },
        "embeddings": {
            "path":
                relative_path(
                    embeddings_path,
                    project_root,
                ),
            "sha256":
                embeddings_sha256,
            "shape": [
                candidate_count,
                embedding_dimension,
            ],
            "dtype": "float32",
            "all_finite": True,
            "minimum_norm":
                minimum_norm,
            "maximum_norm":
                maximum_norm,
            "mean_norm":
                mean_norm,
        },
        "runtime": {
            "python": sys.version,
            "platform":
                platform.platform(),
            "torch":
                torch.__version__,
            "cuda_runtime":
                torch.version.cuda,
            "device_name":
                torch.cuda.get_device_name(0),
            "requested_batch_size":
                args.batch_size,
            "oom_fallback_batches":
                oom_fallback_batches,
            "model_load_seconds":
                load_seconds,
            "encoding_seconds":
                encode_seconds,
            "documents_per_second": (
                candidate_count / encode_seconds
            ),
            "peak_vram_bytes":
                peak_vram_bytes,
            "peak_vram_gib":
                peak_vram_bytes / (2**30),
        },
    }

    index_manifest: dict[str, Any] = {
        "schema_version":
            "coderankembed_index_manifest.v1",
        "status": "ready",
        "retriever_name":
            "coderankembed",
        "retriever_type":
            "dense",
        "candidate_count":
            candidate_count,
        "candidate_manifest_path":
            relative_path(
                manifest_path,
                project_root,
            ),
        "candidate_manifest_sha256":
            candidate_manifest_sha256,
        "document_embeddings_path":
            relative_path(
                embeddings_path,
                project_root,
            ),
        "document_embeddings_sha256":
            embeddings_sha256,
        "embedding_dimension":
            embedding_dimension,
        "embedding_dtype":
            "float32",
        "normalized":
            True,
        "score_function":
            "dot product",
        "model_id":
            args.model_id,
        "model_revision":
            args.revision,
        "document_encoding":
            "file_name_and_contents",
        "truncation_policy":
            "right-side head truncation at 8192 tokens",
        "candidate_order_contract":
            "embedding row i corresponds to candidate_manifest row i",
    }

    write_json_atomic(
        metadata_path,
        metadata,
    )

    write_json_atomic(
        index_manifest_path,
        index_manifest,
    )

    print()
    print("CODERANKEMBED_EMBEDDINGS_SUCCESS")
    print("candidate_count:", candidate_count)
    print(
        "embedding_shape:",
        [candidate_count, embedding_dimension],
    )
    print("embedding_dtype: float32")
    print(
        "documents_exceeding_8192:",
        over_limit_count,
    )
    print(
        "embedding_sha256:",
        embeddings_sha256,
    )
    print(
        "minimum_norm:",
        minimum_norm,
    )
    print(
        "maximum_norm:",
        maximum_norm,
    )
    print(
        "encoding_seconds:",
        round(encode_seconds, 3),
    )
    print(
        "documents_per_second:",
        round(
            candidate_count / encode_seconds,
            3,
        ),
    )
    print(
        "peak_vram_gib:",
        round(
            peak_vram_bytes / (2**30),
            3,
        ),
    )
    print(
        "oom_fallback_batches:",
        oom_fallback_batches,
    )
    print(
        "embeddings_path:",
        relative_path(
            embeddings_path,
            project_root,
        ),
    )
    print(
        "metadata_path:",
        relative_path(
            metadata_path,
            project_root,
        ),
    )
    print(
        "index_manifest_path:",
        relative_path(
            index_manifest_path,
            project_root,
        ),
    )

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(
            "CODERANKEMBED_EMBEDDINGS_FAILED:",
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        raise
