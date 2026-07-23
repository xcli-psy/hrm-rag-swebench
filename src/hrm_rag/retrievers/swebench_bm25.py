from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any, Mapping

from swebench.inference.make_datasets.bm25_retrieval import (
    DOCUMENT_ENCODING_FUNCTIONS,
    make_index,
    search,
)

from hrm_rag.retrievers.base import Retriever
from hrm_rag.schemas import RetrievedFile, RetrievalResult


class SwebenchBM25Retriever(Retriever):
    """
    SWE-bench官方风格的文件级BM25 Retriever。

    流程：
        problem_statement
        -> base_commit仓库文件
        -> Pyserini/Lucene索引
        -> Top-20文件

    注意：
        官方search()当前固定返回Top-20，因此这里保持完全一致。
    """

    def __init__(
        self,
        work_root: Path,
        encoding_style: str = "file_name_and_contents",
        top_k: int = 20,
    ) -> None:
        if encoding_style not in DOCUMENT_ENCODING_FUNCTIONS:
            valid = sorted(DOCUMENT_ENCODING_FUNCTIONS)
            raise ValueError(
                f"Unsupported encoding style: {encoding_style}. "
                f"Valid values: {valid}"
            )

        if top_k != 20:
            raise ValueError(
                "The official SWE-bench search() baseline currently "
                "returns Top-20. Use top_k=20 to preserve baseline parity."
            )

        self.work_root = Path(work_root)
        self.encoding_style = encoding_style
        self.top_k = top_k

    def retrieve(
        self,
        instance: Mapping[str, Any],
        repo_dir: Path,
    ) -> RetrievalResult:
        instance_id = str(instance["instance_id"])
        repo = str(instance["repo"])
        base_commit = str(instance["base_commit"])
        query = str(instance["problem_statement"])

        repo_dir = Path(repo_dir)

        if not repo_dir.is_dir():
            raise FileNotFoundError(
                f"Repository directory does not exist: {repo_dir}"
            )

        self.work_root.mkdir(parents=True, exist_ok=True)

        encoding_function = DOCUMENT_ENCODING_FUNCTIONS[
            self.encoding_style
        ]

        index_path = make_index(
            repo_dir=repo_dir,
            root_dir=self.work_root,
            query=query,
            commit=base_commit,
            document_encoding_func=encoding_function,
            python=sys.executable,
            instance_id=instance_id,
        )

        # search()需要普通dict形式的instance。
        search_result = search(dict(instance), index_path)

        if search_result is None:
            raise RuntimeError(
                f"BM25 search returned None for {instance_id}"
            )

        raw_hits = search_result.get("hits", [])

        hits = [
            RetrievedFile(
                rank=rank,
                path=str(hit["docid"]),
                score=float(hit["score"]),
                metadata={},
            )
            for rank, hit in enumerate(raw_hits, start=1)
        ]

        query_sha256 = hashlib.sha256(
            query.encode("utf-8")
        ).hexdigest()

        return RetrievalResult(
            schema_version="retrieval.v1",
            instance_id=instance_id,
            repo=repo,
            base_commit=base_commit,
            query_field="problem_statement",
            query_text=query,
            query_sha256=query_sha256,
            retriever_name="swebench_bm25",
            retriever_type="lexical",
            implementation="SWE-bench Pyserini/Lucene",
            config={
                "top_k": self.top_k,
                "document_encoding": self.encoding_style,
                "include_tests": False,
            },
            hits=hits,
            metadata={
                "index_path": str(index_path),
                "repo_path": str(repo_dir.resolve()),
            },
        )
