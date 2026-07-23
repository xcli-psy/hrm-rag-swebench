from __future__ import annotations

import hashlib
import re
import shlex
import traceback
from collections.abc import Mapping
from io import StringIO
from typing import Any

from unidiff import PatchSet

from hrm_rag.patch_parsers.base import PatchParser
from hrm_rag.schemas import PatchParseResult


class UnifiedDiffPatchParser(PatchParser):
    """
    从模型输出中提取一个 unified diff。

    支持：
    - ```diff ... ```；
    - ```patch ... ```；
    - 未标语言的 Markdown fence；
    - <patch> ... </patch>；
    - 直接输出的 diff；
    - 未闭合 fence 或未闭合 <patch> 标签；
    - 多个不同候选的歧义检测。
    """

    PARSER_NAME = "unified_diff_patch_parser"
    PARSER_VERSION = "1.0"

    @staticmethod
    def _sha256(text: str) -> str:
        return hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _normalize_newlines(text: str) -> str:
        return text.replace(
            "\r\n",
            "\n",
        ).replace(
            "\r",
            "\n",
        )

    @staticmethod
    def _looks_like_patch(text: str) -> bool:
        has_git_header = bool(
            re.search(
                r"(?m)^diff --git\s+",
                text,
            )
        )

        has_old_header = bool(
            re.search(
                r"(?m)^---\s+",
                text,
            )
        )

        has_new_header = bool(
            re.search(
                r"(?m)^\+\+\+\s+",
                text,
            )
        )

        return (
            has_git_header
            or (
                has_old_header
                and has_new_header
            )
        )

    @classmethod
    def _normalize_candidate(
        cls,
        candidate: str,
    ) -> str:
        candidate = cls._normalize_newlines(
            candidate
        )

        # 去除 candidate 两端的空行、残留 fence 和 patch tag。
        lines = candidate.splitlines()

        while lines and not lines[0].strip():
            lines.pop(0)

        while lines and lines[-1].strip() in {
            "",
            "```",
            "</patch>",
        }:
            lines.pop()

        candidate = "\n".join(lines)

        # fence 中可能先有解释，再给出 diff。
        starts: list[int] = []

        git_match = re.search(
            r"(?m)^diff --git\s+",
            candidate,
        )

        plain_match = re.search(
            r"(?m)^---\s+(?:a/|/dev/null)",
            candidate,
        )

        if git_match is not None:
            starts.append(git_match.start())

        if plain_match is not None:
            starts.append(plain_match.start())

        if starts:
            candidate = candidate[min(starts):]

        candidate = candidate.rstrip()

        if candidate:
            candidate += "\n"

        return candidate

    @classmethod
    def _extract_fenced_candidates(
        cls,
        text: str,
    ) -> list[dict[str, Any]]:
        lines = text.splitlines(keepends=True)
        candidates: list[dict[str, Any]] = []

        index = 0

        while index < len(lines):
            stripped = lines[index].strip()

            if not stripped.startswith("```"):
                index += 1
                continue

            language = stripped[3:].strip().lower()
            start = index + 1
            end = start
            closed = False

            while end < len(lines):
                if lines[end].strip() == "```":
                    closed = True
                    break
                end += 1

            body = "".join(
                lines[start:end]
            )

            if cls._looks_like_patch(body):
                warnings: list[str] = []

                if not closed:
                    warnings.append(
                        "markdown_code_fence_not_closed"
                    )

                candidates.append({
                    "method": (
                        "markdown_fence"
                        + (
                            f":{language}"
                            if language
                            else ""
                        )
                    ),
                    "text": body,
                    "warnings": warnings,
                })

            if closed:
                index = end + 1
            else:
                break

        return candidates

    @classmethod
    def _extract_patch_tag_candidates(
        cls,
        text: str,
    ) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []

        opening_pattern = re.compile(
            r"(?is)<patch(?:\s[^>]*)?>"
        )

        closing_pattern = re.compile(
            r"(?is)</patch>"
        )

        for opening in opening_pattern.finditer(text):
            closing = closing_pattern.search(
                text,
                opening.end(),
            )

            warnings: list[str] = []

            if closing is None:
                body = text[opening.end():]
                warnings.append(
                    "patch_tag_not_closed"
                )
            else:
                body = text[
                    opening.end():
                    closing.start()
                ]

            if cls._looks_like_patch(body):
                candidates.append({
                    "method": "patch_tag",
                    "text": body,
                    "warnings": warnings,
                })

        return candidates

    @classmethod
    def _extract_raw_candidate(
        cls,
        text: str,
    ) -> list[dict[str, Any]]:
        starts: list[int] = []

        git_match = re.search(
            r"(?m)^diff --git\s+",
            text,
        )

        plain_match = re.search(
            r"(?m)^---\s+(?:a/|/dev/null)",
            text,
        )

        if git_match is not None:
            starts.append(git_match.start())

        if plain_match is not None:
            starts.append(plain_match.start())

        if not starts:
            return []

        return [{
            "method": "raw_output",
            "text": text[min(starts):],
            "warnings": [],
        }]

    @classmethod
    def _extract_candidates(
        cls,
        text: str,
    ) -> list[dict[str, Any]]:
        candidates = (
            cls._extract_fenced_candidates(text)
            + cls._extract_patch_tag_candidates(text)
        )

        # 有明确 fence/tag 时不再额外加入重叠的 raw candidate。
        if not candidates:
            candidates = cls._extract_raw_candidate(
                text
            )

        unique: dict[str, dict[str, Any]] = {}

        for candidate in candidates:
            normalized = cls._normalize_candidate(
                candidate["text"]
            )

            if not normalized:
                continue

            digest = cls._sha256(normalized)

            if digest not in unique:
                unique[digest] = {
                    "method": candidate["method"],
                    "text": normalized,
                    "warnings": list(
                        candidate["warnings"]
                    ),
                }
            else:
                existing = unique[digest]

                for warning in candidate["warnings"]:
                    if warning not in existing["warnings"]:
                        existing["warnings"].append(
                            warning
                        )

        return list(unique.values())

    @staticmethod
    def _strip_diff_path(path: str) -> str:
        path = path.strip()

        if path in {
            "/dev/null",
            "dev/null",
        }:
            return ""

        if path.startswith(("a/", "b/")):
            path = path[2:]

        return path

    @classmethod
    def _detect_files(
        cls,
        patch: str,
    ) -> list[str]:
        detected: list[str] = []

        for line in patch.splitlines():
            if line.startswith("diff --git "):
                try:
                    parts = shlex.split(line)
                except ValueError:
                    parts = line.split()

                if len(parts) >= 4:
                    for path in parts[2:4]:
                        normalized = (
                            cls._strip_diff_path(path)
                        )

                        if (
                            normalized
                            and normalized not in detected
                        ):
                            detected.append(normalized)

            elif line.startswith("+++ "):
                path = line[4:].split(
                    "\t",
                    maxsplit=1,
                )[0]

                normalized = cls._strip_diff_path(
                    path
                )

                if (
                    normalized
                    and normalized not in detected
                ):
                    detected.append(normalized)

        return detected

    @staticmethod
    def _check_unidiff(
        patch: str,
    ) -> tuple[bool, str | None, int, int]:
        try:
            parsed = PatchSet(
                StringIO(patch)
            )

            file_count = len(parsed)
            hunk_count = sum(
                len(patched_file)
                for patched_file in parsed
            )

            if file_count == 0:
                return (
                    False,
                    "unidiff parsed zero files",
                    0,
                    0,
                )

            if hunk_count == 0:
                return (
                    False,
                    "unidiff parsed zero hunks",
                    file_count,
                    0,
                )

            return (
                True,
                None,
                file_count,
                hunk_count,
            )

        except Exception as error:
            return (
                False,
                f"{type(error).__name__}: {error}",
                0,
                0,
            )

    def parse(
        self,
        raw_output: str,
        *,
        instance_id: str,
        source_model_run: Mapping[str, Any],
    ) -> PatchParseResult:
        normalized_output = self._normalize_newlines(
            raw_output
        )

        source_sha = self._sha256(
            normalized_output
        )

        base_kwargs: dict[str, Any] = {
            "schema_version": "patch_parse.v1",
            "instance_id": instance_id,
            "source_model_run_schema": str(
                source_model_run.get(
                    "schema_version",
                    ""
                )
            ),
            "source_model_name_or_path": str(
                source_model_run.get(
                    "model_name_or_path",
                    ""
                )
            ),
            "source_model_revision": (
                source_model_run.get(
                    "resolved_revision"
                )
            ),
            "source_raw_output_sha256": source_sha,
            "parser_name": self.PARSER_NAME,
            "parser_version": self.PARSER_VERSION,
        }

        try:
            warnings: list[str] = []

            generated_tokens = source_model_run.get(
                "generated_token_count"
            )

            max_new_tokens = source_model_run.get(
                "max_new_tokens"
            )

            hit_generation_limit = (
                isinstance(generated_tokens, int)
                and isinstance(max_new_tokens, int)
                and generated_tokens
                >= max_new_tokens
            )

            if hit_generation_limit:
                warnings.append(
                    "generation_reached_max_new_tokens"
                )

            if not normalized_output.strip():
                return PatchParseResult(
                    **base_kwargs,
                    status="no_patch_found",
                    candidate_count=0,
                    extraction_method=None,
                    model_patch="",
                    model_patch_sha256=None,
                    unified_diff_parseable=False,
                    detected_files=[],
                    warnings=warnings + [
                        "raw_model_output_is_empty"
                    ],
                    metadata={
                        "generation_hit_limit": (
                            hit_generation_limit
                        ),
                    },
                    error=None,
                )

            candidates = self._extract_candidates(
                normalized_output
            )

            if not candidates:
                return PatchParseResult(
                    **base_kwargs,
                    status="no_patch_found",
                    candidate_count=0,
                    extraction_method=None,
                    model_patch="",
                    model_patch_sha256=None,
                    unified_diff_parseable=False,
                    detected_files=[],
                    warnings=warnings,
                    metadata={
                        "generation_hit_limit": (
                            hit_generation_limit
                        ),
                    },
                    error=None,
                )

            if len(candidates) > 1:
                return PatchParseResult(
                    **base_kwargs,
                    status=(
                        "ambiguous_multiple_candidates"
                    ),
                    candidate_count=len(candidates),
                    extraction_method=None,
                    model_patch="",
                    model_patch_sha256=None,
                    unified_diff_parseable=False,
                    detected_files=[],
                    warnings=warnings + [
                        "multiple_distinct_patch_candidates"
                    ],
                    metadata={
                        "generation_hit_limit": (
                            hit_generation_limit
                        ),
                        "candidate_methods": [
                            item["method"]
                            for item in candidates
                        ],
                        "candidate_sha256": [
                            self._sha256(item["text"])
                            for item in candidates
                        ],
                    },
                    error=None,
                )

            candidate = candidates[0]
            patch = candidate["text"]

            for warning in candidate["warnings"]:
                if warning not in warnings:
                    warnings.append(warning)

            (
                parseable,
                parse_error,
                parsed_file_count,
                parsed_hunk_count,
            ) = self._check_unidiff(patch)

            if parse_error is not None:
                warnings.append(
                    "unified_diff_parse_error"
                )

            status = (
                "parsed"
                if parseable
                else "extracted_unparseable"
            )

            return PatchParseResult(
                **base_kwargs,
                status=status,
                candidate_count=1,
                extraction_method=(
                    candidate["method"]
                ),
                model_patch=patch,
                model_patch_sha256=(
                    self._sha256(patch)
                ),
                unified_diff_parseable=(
                    parseable
                ),
                detected_files=self._detect_files(
                    patch
                ),
                warnings=warnings,
                metadata={
                    "generation_hit_limit": (
                        hit_generation_limit
                    ),
                    "generated_token_count": (
                        generated_tokens
                    ),
                    "max_new_tokens": (
                        max_new_tokens
                    ),
                    "unidiff_error": parse_error,
                    "parsed_file_count": (
                        parsed_file_count
                    ),
                    "parsed_hunk_count": (
                        parsed_hunk_count
                    ),
                    "newline_normalization": "LF",
                },
                error=None,
            )

        except Exception as error:
            return PatchParseResult(
                **base_kwargs,
                status="error",
                candidate_count=0,
                extraction_method=None,
                model_patch="",
                model_patch_sha256=None,
                unified_diff_parseable=False,
                detected_files=[],
                warnings=[],
                metadata={},
                error={
                    "type": type(error).__name__,
                    "message": str(error),
                    "traceback": traceback.format_exc(),
                },
            )
