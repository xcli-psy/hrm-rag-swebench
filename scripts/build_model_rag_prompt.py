from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from hrm_rag.context_builder import (
    WholeFileContextBuilder,
)
from hrm_rag.swebench_data import load_safe_instance
from hrm_rag.tokenization import (
    HuggingFaceChatTokenCounter,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a model-tokenizer-aware RAG prompt "
            "for one SWE-bench instance."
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
        default=Path(
            "runs/smoke_qwen15b"
        ),
    )
    parser.add_argument(
        "--tokenizer-name-or-path",
        default=(
            "Qwen/"
            "Qwen2.5-Coder-1.5B-Instruct"
        ),
    )
    parser.add_argument(
        "--revision",
        default=None,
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


def sha256_text(text: str) -> str:
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def sha256_token_ids(
    token_ids: list[int],
) -> str:
    serialized = json.dumps(
        token_ids,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return sha256_text(serialized)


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

    token_counter = (
        HuggingFaceChatTokenCounter(
            tokenizer_name_or_path=(
                args.tokenizer_name_or_path
            ),
            revision=args.revision,
            system_prompt=None,
            trust_remote_code=False,
        )
    )

    builder = WholeFileContextBuilder(
        token_counter=token_counter,
        model_max_length=(
            args.model_max_length
        ),
        max_new_tokens=(
            args.max_new_tokens
        ),
    )

    result, prompt = builder.build(
        instance=instance,
        retrieval=retrieval,
        repo_dir=repo_dir,
    )

    rendered_chat_input = (
        token_counter.render(prompt)
    )
    input_token_ids = (
        token_counter.encode(prompt)
    )

    if (
        len(input_token_ids)
        != result.prompt_token_count
    ):
        raise RuntimeError(
            "ContextBuilder token count differs "
            "from final serialized input count: "
            f"{result.prompt_token_count} != "
            f"{len(input_token_ids)}"
        )

    if (
        result.prompt_token_count
        > result.max_input_tokens
    ):
        raise RuntimeError(
            "Serialized chat input exceeds "
            "the input budget."
        )

    result.metadata.update({
        "run_stage": "pipeline_smoke_test",
        "artifact_status": "non_final",
        "final_experiment": False,

        "model_role": (
            "pipeline_sample_model"
        ),
        "sample_model_only": True,
        "eligible_for_final_experiment": False,
        "formal_cot_baseline_selected": False,

        "tokenizer_role": (
            "sample_model_budget_counter"
        ),
        "tokenizer_name_or_path": (
            args.tokenizer_name_or_path
        ),
        "requested_tokenizer_revision": (
            args.revision
        ),
        "resolved_tokenizer_revision": (
            token_counter.resolved_revision
        ),

        "token_count_scope": (
            "serialized_chat_input"
        ),
        "chat_template_applied": True,
        "add_generation_prompt": True,
        "system_prompt": None,

        "newline_normalization": "LF",
        "raw_prompt_sha256": (
            result.prompt_sha256
        ),
        "rendered_chat_input_sha256": (
            sha256_text(
                rendered_chat_input
            )
        ),
        "input_token_ids_sha256": (
            sha256_token_ids(
                input_token_ids
            )
        ),

        "notes": (
            "Qwen2.5-Coder-1.5B-Instruct "
            "is used only as a sample model "
            "for pipeline construction. It is "
            "not the selected formal CoT "
            "baseline."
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
    chat_input_path = (
        args.output_dir / "chat_input.txt"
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

    chat_input_path.write_text(
        rendered_chat_input,
        encoding="utf-8",
    )

    print(
        "===== Model-aware RAG context completed ====="
    )
    print(
        "schema:",
        result.schema_version,
    )
    print(
        "instance_id:",
        result.instance_id,
    )
    print(
        "retriever:",
        result.retriever_name,
    )
    print(
        "tokenizer:",
        result.tokenizer_name,
    )
    print(
        "requested tokenizer revision:",
        args.revision,
    )
    print(
        "resolved tokenizer revision:",
        token_counter.resolved_revision,
    )
    print(
        "input budget:",
        result.max_input_tokens,
    )
    print(
        "serialized input tokens:",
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
    print(
        "context metadata:",
        context_path.resolve(),
    )
    print(
        "raw project prompt:",
        prompt_path.resolve(),
    )
    print(
        "rendered chat input:",
        chat_input_path.resolve(),
    )


if __name__ == "__main__":
    main()
