from __future__ import annotations

import argparse
import json
from pathlib import Path

from hrm_rag.retrievers.factory import (
    RETRIEVER_CHOICES,
    get_retriever,
)
from hrm_rag.swebench_data import (
    load_safe_instance,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run one file-level Retriever on one "
            "SWE-bench instance."
        )
    )

    parser.add_argument(
        "--retriever",
        choices=RETRIEVER_CHOICES,
        default="bm25",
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
        "--repos-root",
        type=Path,
        default=Path("repos"),
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    # BM25-specific configuration.
    parser.add_argument(
        "--bm25-work-root",
        type=Path,
        default=Path(
            "artifacts/bm25_smoke"
        ),
    )
    parser.add_argument(
        "--bm25-encoding-style",
        default="file_name_and_contents",
    )

    # CodeRankEmbed-specific configuration.
    parser.add_argument(
        "--coderankembed-artifact-dir",
        type=Path,
        default=Path(
            "artifacts/coderankembed_smoke"
        ),
    )
    parser.add_argument(
        "--coderankembed-model-name",
        default="nomic-ai/CodeRankEmbed",
    )
    parser.add_argument(
        "--coderankembed-model-revision",
        default=None,
    )
    parser.add_argument(
        "--device",
        default=None,
    )

    return parser.parse_args()


def resolve_output_path(
    args: argparse.Namespace,
) -> Path:
    if args.output is not None:
        return args.output

    return Path(
        "runs"
    ) / (
        f"factory_smoke_{args.retriever}"
    ) / "retrieval.jsonl"


def main() -> None:
    args = parse_args()

    instance = load_safe_instance(
        dataset_path=args.dataset_path,
        instance_id=args.instance_id,
    )

    repo_dir = (
        args.repos_root
        / str(instance["repo"]).replace(
            "/",
            "__",
        )
    )

    retriever = get_retriever(
        args.retriever,
        top_k=args.top_k,
        bm25_work_root=(
            args.bm25_work_root
        ),
        bm25_encoding_style=(
            args.bm25_encoding_style
        ),
        coderankembed_artifact_dir=(
            args.coderankembed_artifact_dir
        ),
        coderankembed_model_name=(
            args.coderankembed_model_name
        ),
        coderankembed_model_revision=(
            args.coderankembed_model_revision
        ),
        device=args.device,
    )

    result = retriever.retrieve(
        instance=instance,
        repo_dir=repo_dir,
    )

    output_path = resolve_output_path(
        args
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            result.to_dict(),
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "===== Retrieval pipeline completed ====="
    )
    print("schema:", result.schema_version)
    print("instance_id:", result.instance_id)
    print("retriever:", result.retriever_name)
    print(
        "retriever type:",
        result.retriever_type,
    )
    print(
        "number of hits:",
        len(result.hits),
    )
    print(
        "output:",
        output_path.resolve(),
    )
    print()

    for hit in result.hits:
        print(
            f"{hit.rank:02d}. "
            f"score={hit.score:.8f}  "
            f"path={hit.path}"
        )


if __name__ == "__main__":
    main()
