#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


CHUNK_SIZE = 4 * 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_paths(path_list: Path) -> list[str]:
    values: list[str] = []
    seen: set[str] = set()
    for raw_line in path_list.read_text(encoding="utf-8").splitlines():
        value = raw_line.strip().replace("\\", "/")
        if not value or value.startswith("#"):
            continue
        if value in seen:
            continue
        seen.add(value)
        values.append(value)
    return values


def resolve_relative(project_root: Path, relative: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute():
        raise ValueError(f"Artifact path must be relative: {relative}")
    resolved = (project_root / candidate).resolve()
    try:
        resolved.relative_to(project_root)
    except ValueError as exc:
        raise ValueError(f"Artifact path escapes project root: {relative}") from exc
    return resolved


def iter_directory_files(path: Path) -> Iterable[Path]:
    for current_root, dir_names, file_names in os.walk(path, followlinks=False):
        current = Path(current_root)
        dir_names[:] = sorted(
            name for name in dir_names if not (current / name).is_symlink()
        )
        for name in sorted(file_names):
            file_path = current / name
            if file_path.is_symlink():
                continue
            if file_path.is_file():
                yield file_path


def inspect_path(project_root: Path, relative: str) -> dict[str, Any]:
    path = resolve_relative(project_root, relative)
    record: dict[str, Any] = {
        "relative_path": Path(relative).as_posix(),
        "exists": path.exists(),
    }

    if not path.exists():
        record["status"] = "missing"
        return record

    if path.is_symlink():
        record.update({"status": "unsupported", "kind": "symlink"})
        return record

    if path.is_file():
        record.update(
            {
                "status": "present",
                "kind": "file",
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
        return record

    files: list[dict[str, Any]] = []
    total_size = 0
    directory_files = sorted(
        iter_directory_files(path),
        key=lambda item: item.relative_to(project_root).as_posix(),
    )
    for file_path in directory_files:
        relative_file = file_path.relative_to(project_root).as_posix()
        size = file_path.stat().st_size
        total_size += size
        files.append(
            {
                "path": relative_file,
                "size_bytes": size,
                "sha256": sha256_file(file_path),
            }
        )

    canonical = "".join(
        json.dumps(item, sort_keys=True, separators=(",", ":")) + "\n"
        for item in files
    )
    record.update(
        {
            "status": "present",
            "kind": "directory",
            "file_count": len(files),
            "size_bytes": total_size,
            "directory_manifest_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
            "files": files,
        }
    )
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a SHA256 manifest for large HRM-RAG artifacts")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--path-list", default="delivery/large_artifacts.paths")
    parser.add_argument("--output", default="delivery/artifact_manifest.json")
    args = parser.parse_args()

    project_root = Path(args.project_root).expanduser().resolve()
    if not project_root.is_dir() or project_root == Path(project_root.anchor):
        raise ValueError(f"Unsafe or missing project root: {project_root}")

    path_list = resolve_relative(project_root, args.path_list)
    output = resolve_relative(project_root, args.output)
    if not path_list.is_file():
        raise FileNotFoundError(path_list)
    output.parent.mkdir(parents=True, exist_ok=True)

    artifacts = [inspect_path(project_root, relative) for relative in read_paths(path_list)]
    summary: dict[str, Any] = {
        "schema_version": "hrm_rag_artifact_manifest.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "artifact_count": len(artifacts),
        "present_count": sum(item["status"] == "present" for item in artifacts),
        "missing_count": sum(item["status"] == "missing" for item in artifacts),
        "unsupported_count": sum(item["status"] == "unsupported" for item in artifacts),
        "total_size_bytes": sum(item.get("size_bytes", 0) for item in artifacts),
        "artifacts": artifacts,
    }
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    manifest_sha = sha256_file(output)
    sha_path = output.with_suffix(".sha256")
    sha_path.write_text(f"{manifest_sha}  {output.name}\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "artifact_count": summary["artifact_count"],
                "present_count": summary["present_count"],
                "missing_count": summary["missing_count"],
                "unsupported_count": summary["unsupported_count"],
                "total_size_gib": round(summary["total_size_bytes"] / 1024**3, 3),
                "output": output.relative_to(project_root).as_posix(),
                "manifest_sha256": manifest_sha,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print("DELIVERY_ARTIFACT_MANIFEST_SUCCESS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
