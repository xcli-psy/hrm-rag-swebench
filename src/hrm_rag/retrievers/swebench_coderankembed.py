from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from hrm_rag.retrievers.base import Retriever
from hrm_rag.schemas import RetrievedFile, RetrievalResult


EXPECTED_QUERY_PROMPT = (
    "Represent this query for searching relevant code: "
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def _git_object(
    repo_dir: Path,
    revision: str,
) -> str:
    completed = subprocess.run(
        [
            "git",
            "-C",
            str(repo_dir),
            "rev-parse",
            revision,
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    return completed.stdout.strip()


class SwebenchCodeRankEmbedRetriever(Retriever):
    """
    SWE-bench file-level dense retriever using CodeRankEmbed.

    The candidate corpus and document embeddings are precomputed
    and frozen. Query encoding must use the CodeRankEmbed query
    instruction and the exact model revision used for document
    embedding generation.
    """

    def __init__(
        self,
        artifact_dir: Path,
        top_k: int = 20,
        model_name: str = "nomic-ai/CodeRankEmbed",
        model_revision: str | None = None,
        device: str | None = None,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        self.artifact_dir = Path(artifact_dir)
        self.top_k = top_k
        self.model_name = model_name

        self.device = (
            device
            or (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )
        )

        self.manifest_path = (
            self.artifact_dir
            / "candidate_manifest.jsonl"
        )
        self.manifest_meta_path = (
            self.artifact_dir
            / "candidate_manifest.meta.json"
        )
        self.embedding_path = (
            self.artifact_dir
            / "document_embeddings.npy"
        )
        self.embedding_meta_path = (
            self.artifact_dir
            / "document_embeddings.meta.json"
        )

        required_paths = [
            self.manifest_path,
            self.manifest_meta_path,
            self.embedding_path,
            self.embedding_meta_path,
        ]

        for path in required_paths:
            if not path.is_file():
                raise FileNotFoundError(path)

        self.manifest_meta = _load_json(
            self.manifest_meta_path
        )
        self.embedding_meta = _load_json(
            self.embedding_meta_path
        )

        self._validate_artifact_hashes()

        self.documents = [
            json.loads(line)
            for line in self.manifest_path.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]

        self.embeddings = np.load(
            self.embedding_path,
            allow_pickle=False,
        ).astype(
            np.float32,
            copy=False,
        )

        self._validate_embedding_artifact()

        artifact_model = self.embedding_meta[
            "model"
        ]

        artifact_model_name = str(
            artifact_model["model_id"]
        )
        artifact_revision = str(
            artifact_model["resolved_revision"]
        )

        if self.model_name != artifact_model_name:
            raise ValueError(
                "Query model does not match the document "
                "embedding model: "
                f"{self.model_name!r} != "
                f"{artifact_model_name!r}"
            )

        if (
            model_revision is not None
            and model_revision != artifact_revision
        ):
            raise ValueError(
                "Requested query model revision does not "
                "match document embedding revision: "
                f"{model_revision!r} != "
                f"{artifact_revision!r}"
            )

        self.model_revision = artifact_revision

        self.model = SentenceTransformer(
            self.model_name,
            revision=self.model_revision,
            trust_remote_code=True,
            device=self.device,
        )

        self.model.eval()

        model_prompts = (
            getattr(self.model, "prompts", {})
            or {}
        )

        actual_query_prompt = model_prompts.get(
            "query"
        )

        if actual_query_prompt != EXPECTED_QUERY_PROMPT:
            raise RuntimeError(
                "Unexpected CodeRankEmbed query prompt: "
                f"{actual_query_prompt!r}"
            )

        self.query_prompt_name = "query"
        self.query_prompt_text = (
            actual_query_prompt
        )

    def _validate_artifact_hashes(
        self,
    ) -> None:
        expected_manifest_sha256 = str(
            self.manifest_meta[
                "candidate_manifest_sha256"
            ]
        )
        actual_manifest_sha256 = _sha256_file(
            self.manifest_path
        )

        if (
            actual_manifest_sha256
            != expected_manifest_sha256
        ):
            raise RuntimeError(
                "Candidate manifest SHA256 mismatch: "
                f"{actual_manifest_sha256} != "
                f"{expected_manifest_sha256}"
            )

        expected_embedding_sha256 = str(
            self.embedding_meta[
                "embeddings"
            ]["sha256"]
        )
        actual_embedding_sha256 = _sha256_file(
            self.embedding_path
        )

        if (
            actual_embedding_sha256
            != expected_embedding_sha256
        ):
            raise RuntimeError(
                "Document embedding SHA256 mismatch: "
                f"{actual_embedding_sha256} != "
                f"{expected_embedding_sha256}"
            )

    def _validate_embedding_artifact(
        self,
    ) -> None:
        expected_count = int(
            self.manifest_meta[
                "candidate_count"
            ]
        )

        if len(self.documents) != expected_count:
            raise RuntimeError(
                "Manifest row count does not match metadata: "
                f"{len(self.documents)} != "
                f"{expected_count}"
            )

        if self.embeddings.ndim != 2:
            raise RuntimeError(
                "Document embeddings must be a 2D array, "
                f"got shape {self.embeddings.shape}"
            )

        if (
            self.embeddings.shape[0]
            != len(self.documents)
        ):
            raise RuntimeError(
                "Manifest and embedding row counts differ: "
                f"{len(self.documents)} != "
                f"{self.embeddings.shape[0]}"
            )

        expected_shape = tuple(
            int(value)
            for value in self.embedding_meta[
                "embeddings"
            ]["shape"]
        )

        if self.embeddings.shape != expected_shape:
            raise RuntimeError(
                "Embedding shape does not match metadata: "
                f"{self.embeddings.shape} != "
                f"{expected_shape}"
            )

        if not np.isfinite(
            self.embeddings
        ).all():
            raise RuntimeError(
                "Document embeddings contain non-finite values"
            )

        norms = np.linalg.norm(
            self.embeddings,
            axis=1,
        )

        if not np.allclose(
            norms,
            1.0,
            atol=1e-4,
            rtol=1e-4,
        ):
            raise RuntimeError(
                "Document embeddings are not normalized"
            )

        if self.top_k > len(self.documents):
            raise ValueError(
                "top_k exceeds candidate count: "
                f"{self.top_k} > "
                f"{len(self.documents)}"
            )

    def _validate_instance(
        self,
        instance: Mapping[str, Any],
        repo_dir: Path,
    ) -> None:
        expected_fields = {
            "instance_id": str(
                self.manifest_meta["instance_id"]
            ),
            "repo": str(
                self.manifest_meta["repo"]
            ),
            "base_commit": str(
                self.manifest_meta["base_commit"]
            ),
        }

        for field, expected in expected_fields.items():
            actual = str(instance[field])

            if actual != expected:
                raise ValueError(
                    f"Artifact {field} mismatch: "
                    f"{actual!r} != {expected!r}"
                )

        repo_dir = Path(repo_dir)

        if not repo_dir.is_dir():
            raise FileNotFoundError(
                f"Repository directory does not exist: "
                f"{repo_dir}"
            )

        actual_head = _git_object(
            repo_dir,
            "HEAD",
        )
        expected_commit = expected_fields[
            "base_commit"
        ]

        if actual_head != expected_commit:
            raise RuntimeError(
                "Repository HEAD does not match artifact "
                "base commit: "
                f"{actual_head} != {expected_commit}"
            )

        actual_tree = _git_object(
            repo_dir,
            "HEAD^{tree}",
        )
        expected_tree = str(
            self.manifest_meta["base_tree"]
        )

        if actual_tree != expected_tree:
            raise RuntimeError(
                "Repository tree does not match artifact "
                "base tree: "
                f"{actual_tree} != {expected_tree}"
            )

    def _encode_query(
        self,
        query: str,
    ) -> np.ndarray:
        embedding = self.model.encode(
            query,
            prompt_name=self.query_prompt_name,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        vector = np.asarray(
            embedding,
            dtype=np.float32,
        ).reshape(-1)

        expected_dimension = int(
            self.embeddings.shape[1]
        )

        if vector.shape != (
            expected_dimension,
        ):
            raise RuntimeError(
                "Query embedding dimension mismatch: "
                f"{vector.shape} != "
                f"({expected_dimension},)"
            )

        if not np.isfinite(vector).all():
            raise RuntimeError(
                "Query embedding contains non-finite values"
            )

        query_norm = float(
            np.linalg.norm(vector)
        )

        if not np.isclose(
            query_norm,
            1.0,
            atol=1e-4,
            rtol=1e-4,
        ):
            raise RuntimeError(
                "Query embedding is not normalized: "
                f"norm={query_norm}"
            )

        return vector

    def retrieve(
        self,
        instance: Mapping[str, Any],
        repo_dir: Path,
    ) -> RetrievalResult:
        self._validate_instance(
            instance=instance,
            repo_dir=repo_dir,
        )

        instance_id = str(
            instance["instance_id"]
        )
        repo = str(instance["repo"])
        base_commit = str(
            instance["base_commit"]
        )
        query = str(
            instance["problem_statement"]
        )

        query_embedding = self._encode_query(
            query
        )

        scores = (
            self.embeddings
            @ query_embedding
        )

        top_indices = np.argsort(
            -scores,
            kind="stable",
        )[: self.top_k]

        hits = []

        for rank, index in enumerate(
            top_indices,
            start=1,
        ):
            document_index = int(index)
            document = self.documents[
                document_index
            ]

            hits.append(
                RetrievedFile(
                    rank=rank,
                    path=str(
                        document["path"]
                    ),
                    score=float(
                        scores[document_index]
                    ),
                    metadata={
                        "document_index":
                            document_index,
                    },
                )
            )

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
            retriever_name=(
                "swebench_coderankembed"
            ),
            retriever_type="dense",
            implementation=(
                "CodeRankEmbed normalized dot product"
            ),
            config={
                "top_k": self.top_k,
                "model": self.model_name,
                "model_revision":
                    self.model_revision,
                "query_prompt_name":
                    self.query_prompt_name,
                "query_prompt_text":
                    self.query_prompt_text,
                "embedding_dimension":
                    int(
                        self.embeddings.shape[1]
                    ),
                "normalize_embeddings": True,
                "similarity":
                    "cosine via normalized dot product",
                "candidate_count":
                    len(self.documents),
                "document_encoding":
                    self.manifest_meta[
                        "document_encoding"
                    ],
                "include_tests":
                    self.manifest_meta[
                        "include_tests"
                    ],
                "candidate_manifest_sha256":
                    self.manifest_meta[
                        "candidate_manifest_sha256"
                    ],
                "document_embeddings_sha256":
                    self.embedding_meta[
                        "embeddings"
                    ]["sha256"],
            },
            hits=hits,
            metadata={
                "artifact_dir":
                    str(
                        self.artifact_dir.resolve()
                    ),
                "manifest_path":
                    str(
                        self.manifest_path.resolve()
                    ),
                "embedding_path":
                    str(
                        self.embedding_path.resolve()
                    ),
                "repo_path":
                    str(
                        Path(repo_dir).resolve()
                    ),
                "base_tree":
                    self.manifest_meta[
                        "base_tree"
                    ],
            },
        )
