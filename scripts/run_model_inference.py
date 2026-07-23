from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from hrm_rag.model_runners import (
    TransformersCausalLMRunner,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run one sample causal language model "
            "on one previously built RAG prompt."
        )
    )

    parser.add_argument(
        "--context-file",
        type=Path,
        default=Path(
            "runs/smoke_qwen15b/context.json"
        ),
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=Path(
            "runs/smoke_qwen15b/prompt.txt"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "runs/smoke_qwen15b"
        ),
    )
    parser.add_argument(
        "--model-name-or-path",
        default=(
            "Qwen/"
            "Qwen2.5-Coder-1.5B-Instruct"
        ),
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
    )

    return parser.parse_args()


def sha256_text(text: str) -> str:
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def main() -> None:
    args = parse_args()

    context = json.loads(
        args.context_file.read_text(
            encoding="utf-8"
        )
    )

    prompt = args.prompt_file.read_text(
        encoding="utf-8"
    ).replace(
        "\r\n",
        "\n",
    ).replace(
        "\r",
        "\n",
    )

    if sha256_text(prompt) != context["prompt_sha256"]:
        raise RuntimeError(
            "prompt.txt SHA256 does not match "
            "context.json."
        )

    metadata = context["metadata"]

    if metadata.get("model_role") != (
        "pipeline_sample_model"
    ):
        raise RuntimeError(
            "This script expects a pipeline sample model "
            "artifact."
        )

    if metadata.get(
        "eligible_for_final_experiment"
    ) is not False:
        raise RuntimeError(
            "Sample model must not be marked eligible "
            "for the final experiment."
        )

    revision = metadata.get(
        "resolved_tokenizer_revision"
    )

    if not revision:
        raise RuntimeError(
            "No resolved tokenizer/model revision was "
            "recorded in context.json."
        )

    expected_model = metadata.get(
        "tokenizer_name_or_path"
    )

    if expected_model != args.model_name_or_path:
        raise RuntimeError(
            "Model differs from the tokenizer used to "
            "construct the context: "
            f"{args.model_name_or_path!r} != "
            f"{expected_model!r}"
        )

    max_new_tokens = (
        args.max_new_tokens
        if args.max_new_tokens is not None
        else int(context["max_new_tokens"])
    )

    runner = TransformersCausalLMRunner(
        model_name_or_path=(
            args.model_name_or_path
        ),
        revision=revision,
        tokenizer_name_or_path=(
            args.model_name_or_path
        ),
        device=args.device,
        dtype=args.dtype,
        max_input_tokens=int(
            context["max_input_tokens"]
        ),
        max_new_tokens=max_new_tokens,
        system_prompt=None,
        trust_remote_code=False,
        run_stage="pipeline_smoke_test",
        artifact_status="non_final",
        model_role="pipeline_sample_model",
        eligible_for_final_experiment=False,
        formal_cot_baseline_selected=False,
    )

    result = runner.generate(
        prompt,
        instance_id=context["instance_id"],
    )

    result.metadata.update({
        "source_context_file": str(
            args.context_file.resolve()
        ),
        "source_prompt_file": str(
            args.prompt_file.resolve()
        ),
        "source_context_schema": (
            context["schema_version"]
        ),
        "source_retrieval_schema": (
            context["source_retrieval_schema"]
        ),
        "context_prompt_token_count": (
            context["prompt_token_count"]
        ),
        "context_prompt_sha256": (
            context["prompt_sha256"]
        ),
        "model_selection_status": (
            "sample_only_not_formal_baseline"
        ),
    })

    if (
        result.status == "success"
        and result.prompt_token_count
        != context["prompt_token_count"]
    ):
        result.status = "error"
        result.error = {
            "type": "TokenCountMismatch",
            "message": (
                "ModelRunner serialized input token count "
                "does not match ContextBuilder: "
                f"{result.prompt_token_count} != "
                f"{context['prompt_token_count']}"
            ),
        }

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_run_path = (
        args.output_dir / "model_run.json"
    )
    raw_output_path = (
        args.output_dir / "raw_output.txt"
    )

    model_run_path.write_text(
        json.dumps(
            result.to_dict(),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    raw_output_path.write_text(
        result.raw_output,
        encoding="utf-8",
    )

    print(
        "===== Model inference completed ====="
    )
    print("status:", result.status)
    print(
        "instance_id:",
        result.instance_id,
    )
    print(
        "model:",
        result.model_name_or_path,
    )
    print(
        "model role:",
        result.metadata["model_role"],
    )
    print(
        "resolved revision:",
        result.resolved_revision,
    )
    print(
        "prompt tokens:",
        result.prompt_token_count,
    )
    print(
        "generated tokens:",
        result.generated_token_count,
    )
    print(
        "latency seconds:",
        result.latency_seconds,
    )
    print(
        "raw output SHA256:",
        result.raw_output_sha256,
    )
    print(
        "model run:",
        model_run_path.resolve(),
    )
    print(
        "raw output:",
        raw_output_path.resolve(),
    )

    if result.status != "success":
        print()
        print(
            json.dumps(
                result.error,
                ensure_ascii=False,
                indent=2,
            )
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
