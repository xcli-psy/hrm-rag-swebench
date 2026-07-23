from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import HfApi
from sentence_transformers import SentenceTransformer


MODEL_ID = "nomic-ai/CodeRankEmbed"
QUERY_PREFIX = (
    "Represent this query for searching relevant code: "
)

PROJECT_ROOT = Path.cwd()

SOURCE_DOCUMENTS = (
    PROJECT_ROOT
    / "artifacts/bm25_smoke"
    / "sympy__sympy-20590"
    / "documents.jsonl"
)

MANIFEST_PATH = (
    PROJECT_ROOT
    / "artifacts/coderankembed_smoke"
    / "candidate_manifest.jsonl"
)

MANIFEST_META_PATH = (
    PROJECT_ROOT
    / "artifacts/coderankembed_smoke"
    / "candidate_manifest.meta.json"
)

BM25_RETRIEVAL_PATH = (
    PROJECT_ROOT
    / "runs/smoke_bm25"
    / "retrieval.jsonl"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "artifacts/coderankembed_smoke"
)

PREFLIGHT_JSON = OUTPUT_DIR / "model_preflight.json"
PREFLIGHT_EMBEDDINGS = (
    OUTPUT_DIR / "model_preflight_embeddings.npy"
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


def write_json_atomic(
    path: Path,
    payload: dict[str, Any],
) -> None:
    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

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


def count_untruncated_tokens(
    tokenizer: Any,
    text: str,
) -> int:
    encoded = tokenizer(
        text,
        add_special_tokens=True,
        truncation=False,
        return_attention_mask=False,
        return_token_type_ids=False,
    )

    return len(encoded["input_ids"])


def main() -> int:
    required_paths = [
        SOURCE_DOCUMENTS,
        MANIFEST_PATH,
        MANIFEST_META_PATH,
        BM25_RETRIEVAL_PATH,
    ]

    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Run this on the GPU instance."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ---------------------------------------------------------
    # 1. Validate the frozen candidate corpus
    # ---------------------------------------------------------

    manifest_meta = read_json(MANIFEST_META_PATH)
    source_rows = read_jsonl(SOURCE_DOCUMENTS)
    manifest_rows = read_jsonl(MANIFEST_PATH)
    retrieval_rows = read_jsonl(BM25_RETRIEVAL_PATH)

    if len(source_rows) != 823:
        raise RuntimeError(
            f"Expected 823 source rows, got {len(source_rows)}"
        )

    if len(manifest_rows) != 823:
        raise RuntimeError(
            f"Expected 823 manifest rows, "
            f"got {len(manifest_rows)}"
        )

    if len(retrieval_rows) != 1:
        raise RuntimeError(
            "Expected one BM25 retrieval record"
        )

    actual_source_sha256 = sha256_bytes(
        SOURCE_DOCUMENTS.read_bytes()
    )

    if (
        actual_source_sha256
        != manifest_meta["source_documents_sha256"]
    ):
        raise RuntimeError(
            "Source documents SHA256 mismatch"
        )

    actual_manifest_sha256 = sha256_bytes(
        MANIFEST_PATH.read_bytes()
    )

    if (
        actual_manifest_sha256
        != manifest_meta["candidate_manifest_sha256"]
    ):
        raise RuntimeError(
            "Candidate manifest SHA256 mismatch"
        )

    for index, (source, candidate) in enumerate(
        zip(source_rows, manifest_rows)
    ):
        if candidate["document_index"] != index:
            raise RuntimeError(
                f"Manifest index mismatch at {index}"
            )

        if source["id"] != candidate["document_id"]:
            raise RuntimeError(
                f"Document ID mismatch at {index}"
            )

        if (
            sha256_text(source["contents"])
            != candidate["document_text_sha256"]
        ):
            raise RuntimeError(
                f"Document text SHA mismatch at {index}"
            )

    gold_index = manifest_meta["gold"][
        "document_index_zero_based"
    ]

    if gold_index != 106:
        raise RuntimeError(
            f"Expected gold index 106, got {gold_index}"
        )

    query_record = retrieval_rows[0]
    query_text = query_record["query_text"]

    if (
        sha256_text(query_text)
        != query_record["query_sha256"]
    ):
        raise RuntimeError(
            "BM25 query SHA256 mismatch"
        )

    query_input = QUERY_PREFIX + query_text

    selected_indices = [0, gold_index]

    selected_documents = [
        source_rows[index]["contents"]
        for index in selected_indices
    ]

    selected_paths = [
        source_rows[index]["id"]
        for index in selected_indices
    ]

    # ---------------------------------------------------------
    # 2. Resolve and freeze the model repository revision
    # ---------------------------------------------------------

    endpoint = os.environ.get(
        "HF_ENDPOINT",
        "https://huggingface.co",
    ).rstrip("/")

    api = HfApi(endpoint=endpoint)

    model_info = api.model_info(MODEL_ID)
    resolved_revision = model_info.sha

    if not resolved_revision:
        raise RuntimeError(
            "Could not resolve model repository revision"
        )

    print("model_id:", MODEL_ID)
    print("resolved_revision:", resolved_revision)
    print("hf_endpoint:", endpoint)
    print("device:", torch.cuda.get_device_name(0))

    # ---------------------------------------------------------
    # 3. Load the exact pinned model revision
    # ---------------------------------------------------------

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    load_start = time.perf_counter()

    model = SentenceTransformer(
        MODEL_ID,
        revision=resolved_revision,
        trust_remote_code=True,
        device="cuda",
        cache_folder=os.environ.get("HF_HOME"),
    )

    model.eval()

    load_seconds = time.perf_counter() - load_start

    tokenizer = model.tokenizer
    embedding_dimension = (
        model.get_sentence_embedding_dimension()
    )
    model_max_seq_length = model.max_seq_length

    first_parameter = next(model.parameters())

    print("model_loaded: True")
    print(
        "model_parameter_dtype:",
        str(first_parameter.dtype),
    )
    print(
        "embedding_dimension:",
        embedding_dimension,
    )
    print(
        "model_max_seq_length:",
        model_max_seq_length,
    )
    print(
        "tokenizer_class:",
        type(tokenizer).__name__,
    )

    # ---------------------------------------------------------
    # 4. Audit token lengths without truncation
    # ---------------------------------------------------------

    query_token_count = count_untruncated_tokens(
        tokenizer,
        query_input,
    )

    document_token_counts = [
        count_untruncated_tokens(
            tokenizer,
            document,
        )
        for document in selected_documents
    ]

    print(
        "query_tokens_untruncated:",
        query_token_count,
    )

    for path, token_count in zip(
        selected_paths,
        document_token_counts,
    ):
        print(
            f"document_tokens_untruncated[{path}]:",
            token_count,
        )

    # Preflight documents should remain below the model limit.
    preflight_token_counts = [
        query_token_count,
        *document_token_counts,
    ]

    if any(
        count > model_max_seq_length
        for count in preflight_token_counts
    ):
        raise RuntimeError(
            "A preflight input exceeds model_max_seq_length"
        )

    # ---------------------------------------------------------
    # 5. Encode query and two exact BM25 documents
    # ---------------------------------------------------------

    # Duplicate the query to check repeated inference stability.
    encoding_inputs = [
        query_input,
        selected_documents[0],
        selected_documents[1],
        query_input,
    ]

    encode_start = time.perf_counter()

    with torch.inference_mode():
        embeddings = model.encode(
            encoding_inputs,
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

    encode_seconds = time.perf_counter() - encode_start

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    expected_shape = (
        4,
        embedding_dimension,
    )

    if embeddings.shape != expected_shape:
        raise RuntimeError(
            "Unexpected embedding shape: "
            f"expected={expected_shape}, "
            f"actual={embeddings.shape}"
        )

    if not np.isfinite(embeddings).all():
        raise RuntimeError(
            "Embeddings contain NaN or Inf"
        )

    norms = np.linalg.norm(
        embeddings,
        axis=1,
    )

    if not np.allclose(
        norms,
        np.ones_like(norms),
        atol=1e-5,
    ):
        raise RuntimeError(
            f"Embeddings are not normalized: {norms}"
        )

    duplicate_query_max_abs_diff = float(
        np.max(
            np.abs(
                embeddings[0]
                - embeddings[3]
            )
        )
    )

    if not math.isfinite(
        duplicate_query_max_abs_diff
    ):
        raise RuntimeError(
            "Duplicate-query difference is non-finite"
        )

    if duplicate_query_max_abs_diff > 1e-5:
        raise RuntimeError(
            "Repeated query encoding is unstable: "
            f"{duplicate_query_max_abs_diff}"
        )

    query_embedding = embeddings[0]
    document_embeddings = embeddings[1:3]

    cosine_scores = (
        document_embeddings
        @ query_embedding
    )

    np.save(
        PREFLIGHT_EMBEDDINGS,
        embeddings[:3],
        allow_pickle=False,
    )

    peak_vram_bytes = (
        torch.cuda.max_memory_allocated()
    )

    # ---------------------------------------------------------
    # 6. Save frozen preflight metadata
    # ---------------------------------------------------------

    payload: dict[str, Any] = {
        "schema_version":
            "coderankembed_model_preflight.v1",
        "status": "success",
        "model": {
            "model_id": MODEL_ID,
            "resolved_revision":
                resolved_revision,
            "trust_remote_code": True,
            "device": "cuda:0",
            "device_name":
                torch.cuda.get_device_name(0),
            "parameter_dtype":
                str(first_parameter.dtype),
            "embedding_dimension":
                embedding_dimension,
            "model_max_seq_length":
                model_max_seq_length,
            "tokenizer_class":
                type(tokenizer).__name__,
            "normalize_embeddings": True,
            "similarity": (
                "cosine via normalized dot product"
            ),
        },
        "query": {
            "source_field":
                query_record["query_field"],
            "raw_query_sha256":
                query_record["query_sha256"],
            "instruction_prefix":
                QUERY_PREFIX,
            "encoded_query_sha256":
                sha256_text(query_input),
            "tokens_untruncated":
                query_token_count,
        },
        "documents": [
            {
                "document_index": index,
                "path": path,
                "document_text_sha256":
                    manifest_rows[index][
                        "document_text_sha256"
                    ],
                "tokens_untruncated":
                    token_count,
                "cosine_score":
                    float(score),
            }
            for index, path, token_count, score in zip(
                selected_indices,
                selected_paths,
                document_token_counts,
                cosine_scores,
            )
        ],
        "embeddings": {
            "saved_path":
                PREFLIGHT_EMBEDDINGS.relative_to(
                    PROJECT_ROOT
                ).as_posix(),
            "saved_shape": [
                3,
                embedding_dimension,
            ],
            "saved_dtype": "float32",
            "all_finite": True,
            "norms": [
                float(value)
                for value in norms[:3]
            ],
            "duplicate_query_max_abs_diff":
                duplicate_query_max_abs_diff,
        },
        "candidate_corpus": {
            "candidate_count": 823,
            "candidate_manifest_sha256":
                actual_manifest_sha256,
            "source_documents_sha256":
                actual_source_sha256,
            "document_encoding":
                "file_name_and_contents",
        },
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "numpy": np.__version__,
            "load_seconds": load_seconds,
            "encode_seconds": encode_seconds,
            "peak_vram_bytes":
                peak_vram_bytes,
            "peak_vram_gib":
                peak_vram_bytes / (2**30),
        },
    }

    write_json_atomic(
        PREFLIGHT_JSON,
        payload,
    )

    print()
    print("CODERANKEMBED_PREFLIGHT_SUCCESS")
    print(
        "embedding_shape:",
        embeddings.shape,
    )
    print(
        "embedding_norms:",
        norms.tolist(),
    )
    print(
        "duplicate_query_max_abs_diff:",
        duplicate_query_max_abs_diff,
    )
    print(
        "score_candidate_0:",
        float(cosine_scores[0]),
    )
    print(
        "score_gold_candidate_106:",
        float(cosine_scores[1]),
    )
    print(
        "load_seconds:",
        round(load_seconds, 3),
    )
    print(
        "encode_seconds:",
        round(encode_seconds, 3),
    )
    print(
        "peak_vram_gib:",
        round(
            peak_vram_bytes / (2**30),
            3,
        ),
    )
    print(
        "preflight_json:",
        PREFLIGHT_JSON.relative_to(
            PROJECT_ROOT
        ),
    )
    print(
        "preflight_embeddings:",
        PREFLIGHT_EMBEDDINGS.relative_to(
            PROJECT_ROOT
        ),
    )

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(
            "CODERANKEMBED_PREFLIGHT_FAILED:",
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        raise
