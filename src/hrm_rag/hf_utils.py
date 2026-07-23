from __future__ import annotations

from pathlib import Path

from huggingface_hub import snapshot_download


def resolve_hf_revision(
    repo_id: str,
    *,
    requested_revision: str | None = None,
    allow_patterns: list[str] | None = None,
) -> str | None:
    """
    将 Hugging Face revision（例如 main）解析成不可变 commit SHA。

    对本地模型目录返回 None；对 Hub 仓库下载最小必要文件并
    从缓存 snapshot 路径中提取 commit SHA。
    """
    local_path = Path(repo_id)

    if local_path.exists():
        return None

    snapshot_path = Path(
        snapshot_download(
            repo_id=repo_id,
            revision=requested_revision or "main",
            allow_patterns=allow_patterns,
        )
    ).resolve()

    if snapshot_path.parent.name != "snapshots":
        raise RuntimeError(
            "Could not infer Hugging Face commit SHA from "
            f"snapshot path: {snapshot_path}"
        )

    commit_sha = snapshot_path.name

    if len(commit_sha) < 7:
        raise RuntimeError(
            f"Invalid Hugging Face commit SHA: {commit_sha!r}"
        )

    return commit_sha
