from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

from hrm_rag.schemas import ContextBuildResult, ContextFile
from hrm_rag.tokenization import TokenCounter


PATCH_FORMAT_EXAMPLE = """--- a/example.py
+++ b/example.py
@@ -1 +1 @@
-return old_value
+return new_value"""


class WholeFileContextBuilder:
    """
    文件级baseline ContextBuilder。

    规则：
    1. 按Retriever排名依次处理文件；
    2. 文件必须完整进入context，不进行chunk切分；
    3. 某文件放不下则跳过，继续尝试后续文件；
    4. 最终prompt不得超过max_input_tokens。
    """

    def __init__(
        self,
        token_counter: TokenCounter,
        model_max_length: int = 4096,
        max_new_tokens: int = 1024,
    ) -> None:
        if model_max_length <= 0:
            raise ValueError("model_max_length must be positive.")

        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive.")

        if max_new_tokens >= model_max_length:
            raise ValueError(
                "max_new_tokens must be smaller than "
                "model_max_length."
            )

        self.token_counter = token_counter
        self.model_max_length = model_max_length
        self.max_new_tokens = max_new_tokens
        self.max_input_tokens = (
            model_max_length - max_new_tokens
        )

    @staticmethod
    def _sha256(text: str) -> str:
        return hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _resolve_repo_file(
        repo_dir: Path,
        relative_path: str,
    ) -> Path:
        repo_root = repo_dir.resolve()
        candidate = (repo_root / relative_path).resolve()

        try:
            candidate.relative_to(repo_root)
        except ValueError as error:
            raise ValueError(
                f"Retrieved path escapes repository: "
                f"{relative_path}"
            ) from error

        return candidate

    @staticmethod
    def _format_file(
        relative_path: str,
        content: str,
    ) -> str:
        numbered_lines = []

        for line_number, line in enumerate(
            content.splitlines(),
            start=1,
        ):
            numbered_lines.append(
                f"{line_number} {line}"
            )

        numbered_content = "\n".join(numbered_lines)

        return (
            f"[start of {relative_path}]\n"
            f"{numbered_content}\n"
            f"[end of {relative_path}]"
        )

    def _build_prompt(
        self,
        instance: Mapping[str, Any],
        selected_blocks: list[str],
    ) -> str:
        code_text = "\n\n".join(selected_blocks)

        prompt = "\n".join([
            (
                "You are given part of a software repository "
                "and an issue that must be resolved."
            ),
            f"Repository: {instance['repo']}",
            "",
            "<issue>",
            str(instance["problem_statement"]),
            "</issue>",
            "",
            "<code>",
            code_text,
            "</code>",
            "",
            (
                "Produce one unified diff patch that can be "
                "applied to the repository with git apply."
            ),
            (
                "The patch may modify one or more files. "
                "Return only the patch and no explanation."
            ),
            "",
            "<patch_format_example>",
            PATCH_FORMAT_EXAMPLE,
            "</patch_format_example>",
            "",
            "Respond with the patch:",
        ])

        # SWE-bench issue文本中可能包含CRLF或单独的CR。
        # 在token计数、哈希计算和文件保存之前统一规范为LF，
        # 保证内存文本与磁盘artifact完全一致。
        return prompt.replace("\r\n", "\n").replace("\r", "\n")

    def build(
        self,
        instance: Mapping[str, Any],
        retrieval: Mapping[str, Any],
        repo_dir: Path,
    ) -> tuple[ContextBuildResult, str]:
        instance_id = str(instance["instance_id"])

        if retrieval["instance_id"] != instance_id:
            raise ValueError(
                "Instance mismatch between safe dataset "
                "and retrieval result."
            )

        if retrieval["repo"] != instance["repo"]:
            raise ValueError(
                "Repository mismatch between instance "
                "and retrieval result."
            )

        if (
            retrieval["base_commit"]
            != instance["base_commit"]
        ):
            raise ValueError(
                "base_commit mismatch between instance "
                "and retrieval result."
            )

        repo_dir = Path(repo_dir)

        if not repo_dir.is_dir():
            raise FileNotFoundError(
                f"Repository not found: {repo_dir}"
            )

        selected_blocks: list[str] = []
        selected_files: list[ContextFile] = []
        skipped_files: list[dict[str, Any]] = []

        base_prompt = self._build_prompt(
            instance=instance,
            selected_blocks=[],
        )
        base_prompt_tokens = self.token_counter.count(
            base_prompt
        )

        if base_prompt_tokens > self.max_input_tokens:
            raise RuntimeError(
                "Base prompt already exceeds input budget: "
                f"{base_prompt_tokens} > "
                f"{self.max_input_tokens}"
            )

        for hit in retrieval["hits"]:
            rank = int(hit["rank"])
            relative_path = str(hit["path"])
            score = float(hit["score"])

            try:
                file_path = self._resolve_repo_file(
                    repo_dir=repo_dir,
                    relative_path=relative_path,
                )
            except ValueError as error:
                skipped_files.append({
                    "rank": rank,
                    "path": relative_path,
                    "score": score,
                    "reason": "unsafe_path",
                    "detail": str(error),
                })
                continue

            if not file_path.is_file():
                skipped_files.append({
                    "rank": rank,
                    "path": relative_path,
                    "score": score,
                    "reason": "file_not_found",
                })
                continue

            try:
                content = file_path.read_text(
                    encoding="utf-8",
                    errors="replace",
                )
            except OSError as error:
                skipped_files.append({
                    "rank": rank,
                    "path": relative_path,
                    "score": score,
                    "reason": "read_error",
                    "detail": str(error),
                })
                continue

            block = self._format_file(
                relative_path=relative_path,
                content=content,
            )

            standalone_tokens = (
                self.token_counter.count(block)
            )

            candidate_blocks = selected_blocks + [block]
            candidate_prompt = self._build_prompt(
                instance=instance,
                selected_blocks=candidate_blocks,
            )
            candidate_tokens = self.token_counter.count(
                candidate_prompt
            )

            if candidate_tokens <= self.max_input_tokens:
                selected_blocks.append(block)
                selected_files.append(
                    ContextFile(
                        retrieval_rank=rank,
                        path=relative_path,
                        retrieval_score=score,
                        standalone_token_count=(
                            standalone_tokens
                        ),
                        content_sha256=self._sha256(
                            content
                        ),
                    )
                )
            else:
                skipped_files.append({
                    "rank": rank,
                    "path": relative_path,
                    "score": score,
                    "reason": (
                        "would_exceed_input_budget"
                    ),
                    "standalone_token_count": (
                        standalone_tokens
                    ),
                    "candidate_prompt_tokens": (
                        candidate_tokens
                    ),
                })

        final_prompt = self._build_prompt(
            instance=instance,
            selected_blocks=selected_blocks,
        )
        final_prompt_tokens = self.token_counter.count(
            final_prompt
        )

        if final_prompt_tokens > self.max_input_tokens:
            raise RuntimeError(
                "Final prompt exceeds configured budget."
            )

        result = ContextBuildResult(
            schema_version="context.v1",
            instance_id=instance_id,
            repo=str(instance["repo"]),
            base_commit=str(instance["base_commit"]),
            source_retrieval_schema=str(
                retrieval["schema_version"]
            ),
            retriever_name=str(
                retrieval["retriever_name"]
            ),
            prompt_style=(
                "swebench_style3_compatible_whole_file"
            ),
            tokenizer_name=self.token_counter.name,
            model_max_length=self.model_max_length,
            max_input_tokens=self.max_input_tokens,
            max_new_tokens=self.max_new_tokens,
            base_prompt_tokens=base_prompt_tokens,
            prompt_token_count=final_prompt_tokens,
            prompt_sha256=self._sha256(final_prompt),
            selected_files=selected_files,
            skipped_files=skipped_files,
            metadata={
                "packing_strategy": (
                    "greedy_whole_file_by_retrieval_rank"
                ),
                "line_numbers": True,
                "file_markers": True,
                "include_readme": False,
                "retrieval_hit_count": len(
                    retrieval["hits"]
                ),
            },
        )

        return result, final_prompt
