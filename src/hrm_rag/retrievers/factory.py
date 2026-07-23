from __future__ import annotations

from pathlib import Path

from hrm_rag.retrievers.base import Retriever
from hrm_rag.retrievers.swebench_bm25 import (
    SwebenchBM25Retriever,
)
from hrm_rag.retrievers.swebench_coderankembed import (
    SwebenchCodeRankEmbedRetriever,
)


RETRIEVER_CHOICES = (
    "bm25",
    "coderankembed",
)


def get_retriever(
    name: str,
    *,
    top_k: int = 20,
    bm25_work_root: Path | None = None,
    bm25_encoding_style: str = (
        "file_name_and_contents"
    ),
    coderankembed_artifact_dir: Path | None = None,
    coderankembed_model_name: str = (
        "nomic-ai/CodeRankEmbed"
    ),
    coderankembed_model_revision: str | None = None,
    device: str | None = None,
) -> Retriever:
    """
    Construct one file-level Retriever.

    The factory only selects implementation and passes
    configuration through. It must not alter the candidate
    corpus, query text, ranking logic, or result schema.
    """

    normalized_name = (
        name.strip().lower()
    )

    if normalized_name == "bm25":
        if bm25_work_root is None:
            raise ValueError(
                "bm25_work_root is required "
                "for the BM25 retriever"
            )

        return SwebenchBM25Retriever(
            work_root=Path(
                bm25_work_root
            ),
            encoding_style=(
                bm25_encoding_style
            ),
            top_k=top_k,
        )

    if normalized_name == "coderankembed":
        if (
            coderankembed_artifact_dir
            is None
        ):
            raise ValueError(
                "coderankembed_artifact_dir "
                "is required for CodeRankEmbed"
            )

        return SwebenchCodeRankEmbedRetriever(
            artifact_dir=Path(
                coderankembed_artifact_dir
            ),
            top_k=top_k,
            model_name=(
                coderankembed_model_name
            ),
            model_revision=(
                coderankembed_model_revision
            ),
            device=device,
        )

    raise ValueError(
        f"Unsupported retriever: {name!r}. "
        f"Valid choices: {RETRIEVER_CHOICES}"
    )
