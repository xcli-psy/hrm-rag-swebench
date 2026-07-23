from __future__ import annotations

import argparse
import json
from pathlib import Path

from hrm_rag.context_builder import (
    WholeFileContextBuilder,
)
from hrm_rag.swebench_data import load_safe_instance
from hrm_rag.tokenization import TikTokenCounter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build one token-budgeted RAG prompt "
            "from one retrieval result."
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
        "--retrieval-file",
        type=Path,
        default=Path(
            "runs/smoke_bm25/retrieval.jsonl"
        ),
    )
    parser.add_argument(
        "--repos-root",
        type=Path,
        default=Path("repos"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/smoke_bm25"),
    )
    parser.add_argument(
        "--model-max-length",
        type=int,
        default=4096,
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=1024,
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    instance = load_safe_instance(
        dataset_path=args.dataset_path,
        instance_id=args.instance_id,
    )

    retrieval = json.loads(
        args.retrieval_file.read_text(
            encoding="utf-8"
        ).strip()
    )

    repo_dir = (
        args.repos_root
        / instance["repo"].replace("/", "__")
    )

    token_counter = TikTokenCounter(
        encoding_name="cl100k_base"
    )

    builder = WholeFileContextBuilder(
        token_counter=token_counter,
        model_max_length=args.model_max_length,
        max_new_tokens=args.max_new_tokens,
    )

    result, prompt = builder.build(
        instance=instance,
        retrieval=retrieval,
        repo_dir=repo_dir,
    )

    # 本次产物只用于验证Pipeline，不属于正式实验结果。
    # 运行阶段标记应由运行脚本写入，而不是写死在通用ContextBuilder中。
    result.metadata.update({
        "run_stage": "pipeline_smoke_test",
        "artifact_status": "non_final",
        "final_experiment": False,
        "tokenizer_role": "temporary_budget_estimator",
        "requires_rebuild_with_model_tokenizer": True,
        "newline_normalization": "LF",
        "notes": (
            "cl100k_base is used only to validate the "
            "RAG pipeline and context-budget logic."
        ),
    })

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    context_path = (
        args.output_dir / "context.json"
    )
    prompt_path = (
        args.output_dir / "prompt.txt"
    )

    context_path.write_text(
        json.dumps(
            result.to_dict(),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    prompt_path.write_text(
        prompt,
        encoding="utf-8",
    )

    print("===== RAG context completed =====")
    print("schema:", result.schema_version)
    print("instance_id:", result.instance_id)
    print("retriever:", result.retriever_name)
    print("prompt style:", result.prompt_style)
    print("tokenizer:", result.tokenizer_name)
    print(
        "input budget:",
        result.max_input_tokens,
    )
    print(
        "prompt tokens:",
        result.prompt_token_count,
    )
    print(
        "selected files:",
        len(result.selected_files),
    )
    print(
        "skipped files:",
        len(result.skipped_files),
    )
    print()

    for item in result.selected_files:
        print(
            f"IN  rank={item.retrieval_rank:02d} "
            f"tokens={item.standalone_token_count:5d} "
            f"path={item.path}"
        )

    for item in result.skipped_files:
        print(
            f"OUT rank={item['rank']:02d} "
            f"reason={item['reason']} "
            f"path={item['path']}"
        )

    print()
    print("context metadata:", context_path.resolve())
    print("model prompt:", prompt_path.resolve())


if __name__ == "__main__":
    main()
