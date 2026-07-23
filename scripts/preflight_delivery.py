#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


LARGE_FILE_BYTES = 50 * 1024 * 1024
MAX_LARGE_FILES = 200
SKIP_LARGE_SCAN_DIRS = {".git", "rag-env", "venv", ".venv", "hf-cache", "__pycache__"}
SIZE_DIRS = ("src", "scripts", "configs", "data", "runs", "artifacts", "repos", "third_party", "models", "checkpoints", "hf-cache", "rag-env")

SECRET_PATTERNS = {
    "huggingface_token": re.compile(r"hf_[A-Za-z0-9]{20,}"),
    "github_pat": re.compile(r"(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"),
    "openai_style_key": re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    "aws_access_key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "private_key": re.compile(r"BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY"),
    "modal_token": re.compile(r"MODAL_TOKEN", re.IGNORECASE),
}
TEXT_SUFFIXES = {".py", ".sh", ".bash", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".md", ".txt", ".env"}


def run(command: list[str], cwd: Path) -> dict[str, Any]:
    try:
        result = subprocess.run(command, cwd=cwd, text=True, capture_output=True, check=False)
    except FileNotFoundError:
        return {"available": False, "returncode": None, "stdout": "", "stderr": "command not found"}
    return {
        "available": True,
        "returncode": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
    }


def directory_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return total
    for current_root, dir_names, file_names in os.walk(path, followlinks=False):
        current = Path(current_root)
        dir_names[:] = [name for name in dir_names if not (current / name).is_symlink()]
        for name in file_names:
            file_path = current / name
            try:
                if not file_path.is_symlink():
                    total += file_path.stat().st_size
            except OSError:
                continue
    return total


def iter_project_files(project_root: Path) -> Iterable[Path]:
    for current_root, dir_names, file_names in os.walk(project_root, followlinks=False):
        current = Path(current_root)
        dir_names[:] = sorted(
            name
            for name in dir_names
            if name not in SKIP_LARGE_SCAN_DIRS and not (current / name).is_symlink()
        )
        for name in sorted(file_names):
            path = current / name
            if not path.is_symlink() and path.is_file():
                yield path


def nested_git_repositories(project_root: Path) -> list[str]:
    results: list[str] = []
    for current_root, dir_names, _ in os.walk(project_root, followlinks=False):
        current = Path(current_root)
        if current != project_root and ".git" in dir_names:
            results.append(current.relative_to(project_root).as_posix())
            dir_names.remove(".git")
        dir_names[:] = [name for name in dir_names if name not in {"rag-env", "venv", ".venv", "hf-cache"}]
    return sorted(results)


def tracked_files(project_root: Path) -> list[Path]:
    result = run(["git", "ls-files", "-z"], project_root)
    if result["returncode"] != 0:
        return []
    raw = result["stdout"]
    return [project_root / name for name in raw.split("\0") if name]


def scan_secret_markers(project_root: Path) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for path in tracked_files(project_root):
        try:
            if not path.is_file() or path.stat().st_size > 5 * 1024 * 1024:
                continue
            if path.suffix.lower() not in TEXT_SUFFIXES and not path.name.startswith(".env"):
                continue
            for line_number, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                for pattern_name, pattern in SECRET_PATTERNS.items():
                    if pattern.search(line):
                        findings.append(
                            {
                                "path": path.relative_to(project_root).as_posix(),
                                "line": line_number,
                                "pattern": pattern_name,
                            }
                        )
        except OSError:
            continue
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only HRM-RAG delivery preflight")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--output", default="runs/delivery_preflight/preflight.json")
    args = parser.parse_args()

    project_root = Path(args.project_root).expanduser().resolve()
    if not project_root.is_dir() or project_root == Path(project_root.anchor):
        raise ValueError(f"Unsafe or missing project root: {project_root}")
    output = (project_root / args.output).resolve()
    try:
        output.relative_to(project_root)
    except ValueError as exc:
        raise ValueError("Output must stay inside the project root") from exc

    git_root = run(["git", "rev-parse", "--show-toplevel"], project_root)
    git_remotes = run(["git", "remote", "-v"], project_root)
    git_status = run(["git", "status", "--short"], project_root)
    staged_names = run(["git", "diff", "--cached", "--name-only", "-z"], project_root)

    large_files: list[dict[str, Any]] = []
    for path in iter_project_files(project_root):
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size > LARGE_FILE_BYTES:
            large_files.append({"path": path.relative_to(project_root).as_posix(), "size_bytes": size})
    large_files.sort(key=lambda item: item["size_bytes"], reverse=True)
    large_files = large_files[:MAX_LARGE_FILES]

    staged_large_files: list[dict[str, Any]] = []
    if staged_names["returncode"] == 0:
        for name in staged_names["stdout"].split("\0"):
            path = project_root / name
            if name and path.is_file() and path.stat().st_size > LARGE_FILE_BYTES:
                staged_large_files.append({"path": Path(name).as_posix(), "size_bytes": path.stat().st_size})

    directory_sizes = {
        name: directory_size(project_root / name)
        for name in SIZE_DIRS
        if (project_root / name).exists()
    }
    report = {
        "schema_version": "hrm_rag_delivery_preflight.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project_root),
        "git": {
            "is_repository": git_root["returncode"] == 0,
            "root": git_root["stdout"] or None,
            "remotes": git_remotes["stdout"].splitlines() if git_remotes["returncode"] == 0 else [],
            "status_short": git_status["stdout"].splitlines() if git_status["returncode"] == 0 else [],
        },
        "nested_git_repositories": nested_git_repositories(project_root),
        "large_file_threshold_bytes": LARGE_FILE_BYTES,
        "large_files": large_files,
        "staged_large_files": staged_large_files,
        "directory_sizes_bytes": directory_sizes,
        "tracked_secret_marker_findings": scan_secret_markers(project_root),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary = {
        "is_git_repository": report["git"]["is_repository"],
        "git_change_count": len(report["git"]["status_short"]),
        "remote_count": len(report["git"]["remotes"]),
        "nested_git_repository_count": len(report["nested_git_repositories"]),
        "large_file_count_shown": len(report["large_files"]),
        "staged_large_file_count": len(report["staged_large_files"]),
        "tracked_secret_marker_count": len(report["tracked_secret_marker_findings"]),
        "output": output.relative_to(project_root).as_posix(),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("DELIVERY_PREFLIGHT_SUCCESS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
