from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class RetrievedFile:
    """Retriever返回的一个文件级候选。"""

    rank: int
    path: str
    score: float
    kind: str = "file"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalResult:
    """所有Retriever必须返回的统一结果格式。"""

    schema_version: str
    instance_id: str
    repo: str
    base_commit: str

    query_field: str
    query_text: str
    query_sha256: str

    retriever_name: str
    retriever_type: str
    implementation: str
    config: dict[str, Any]

    hits: list[RetrievedFile]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ContextFile:
    """最终进入模型上下文的一个文件。"""

    retrieval_rank: int
    path: str
    retrieval_score: float
    standalone_token_count: int
    content_sha256: str


@dataclass
class ContextBuildResult:
    """ContextBuilder的统一输出格式。"""

    schema_version: str
    instance_id: str
    repo: str
    base_commit: str

    source_retrieval_schema: str
    retriever_name: str
    prompt_style: str
    tokenizer_name: str

    model_max_length: int
    max_input_tokens: int
    max_new_tokens: int

    base_prompt_tokens: int
    prompt_token_count: int
    prompt_sha256: str

    selected_files: list[ContextFile]
    skipped_files: list[dict[str, Any]]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ModelRunResult:
    """
    ModelRunner 的统一输出格式。

    raw_output 保留模型最原始的生成文本。
    PatchParser 必须读取 raw_output，而不能重新调用模型。
    """

    schema_version: str
    instance_id: str
    status: str

    runner_name: str
    model_name_or_path: str
    requested_revision: str | None
    resolved_revision: str | None

    tokenizer_name_or_path: str
    tokenizer_revision: str | None

    prompt_sha256: str
    prompt_token_count: int | None

    max_input_tokens: int
    max_new_tokens: int
    generated_token_count: int | None

    generation_config: dict[str, Any]

    raw_output: str
    raw_output_sha256: str | None

    latency_seconds: float | None

    metadata: dict[str, Any] = field(default_factory=dict)
    error: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PatchParseResult:
    """
    PatchParser 的统一输出格式。

    status:
    - parsed: 成功提取且可由 unidiff 解析；
    - extracted_unparseable: 提取到候选 patch，
      但不能由 unidiff 完整解析；
    - no_patch_found: 未发现 patch；
    - ambiguous_multiple_candidates: 发现多个不同候选；
    - error: Parser 内部错误。
    """

    schema_version: str
    instance_id: str
    status: str

    source_model_run_schema: str
    source_model_name_or_path: str
    source_model_revision: str | None
    source_raw_output_sha256: str

    parser_name: str
    parser_version: str

    candidate_count: int
    extraction_method: str | None

    model_patch: str
    model_patch_sha256: str | None

    unified_diff_parseable: bool
    detected_files: list[str]

    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    error: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PatchValidationResult:
    """git apply 补丁验证的统一输出格式。"""

    schema_version: str
    instance_id: str
    status: str

    repo: str
    expected_base_commit: str
    validated_commit: str | None

    source_patch_parse_schema: str
    source_model_patch_sha256: str

    validator_name: str
    validator_version: str

    check_passed: bool
    check_returncode: int | None
    check_stdout: str
    check_stderr: str

    apply_attempted: bool
    apply_passed: bool
    apply_returncode: int | None
    apply_stdout: str
    apply_stderr: str

    changed_files: list[str]
    git_status_after_apply: list[str]
    diff_stat: str

    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    error: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

