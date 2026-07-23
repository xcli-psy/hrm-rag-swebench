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


def safe_path(project_root: Path, relative: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute():
        raise ValueError(f"Manifest contains absolute path: {relative}")
    resolved = (project_root / candidate).resolve()
    try:
        resolved.relative_to(project_root)
    except ValueError as exc:
        raise ValueError(f"Manifest path escapes project root: {relative}") from exc
    return resolved


def iter_files(path: Path) -> Iterable[Path]:
    for current_root, dir_names, file_names in os.walk(path, followlinks=False):
        current = Path(current_root)
        dir_names[:] = sorted(name for name in dir_names if not (current / name).is_symlink())
        for name in sorted(file_names):
            file_path = current / name
            if file_path.is_file() and not file_path.is_symlink():
                yield file_path


def verify_artifact(project_root: Path, artifact: dict[str, Any]) -> dict[str, Any]:
    relative = artifact["relative_path"]
    path = safe_path(project_root, relative)
    expected_status = artifact.get("status")
    result: dict[str, Any] = {"relative_path": relative, "expected_status": expected_status}

    if expected_status == "missing":
        result.update({"status": "expected_missing", "ok": False, "exists_now": path.exists()})
        return result
    if expected_status != "present":
        result.update({"status": "unsupported_manifest_entry", "ok": False})
        return result
    if not path.exists():
        result.update({"status": "missing", "ok": False})
        return result

    if artifact.get("kind") == "file":
        actual_size = path.stat().st_size
        actual_sha = sha256_file(path)
        ok = actual_size == artifact.get("size_bytes") and actual_sha == artifact.get("sha256")
        result.update({"status": "match" if ok else "mismatch", "ok": ok, "size_bytes": actual_size, "sha256": actual_sha})
        return result

    if artifact.get("kind") != "directory" or not path.is_dir():
        result.update({"status": "kind_mismatch", "ok": False})
        return result

    expected_files = {item["path"]: item for item in artifact.get("files", [])}
    actual_paths = [file_path.relative_to(project_root).as_posix() for file_path in iter_files(path)]
    actual_set = set(actual_paths)
    expected_set = set(expected_files)
    missing_files = sorted(expected_set - actual_set)
    extra_files = sorted(actual_set - expected_set)
    changed_files: list[dict[str, Any]] = []
    total_size = 0
    canonical_items: list[dict[str, Any]] = []
    for relative_file in sorted(actual_set & expected_set):
        file_path = project_root / relative_file
        size = file_path.stat().st_size
        digest = sha256_file(file_path)
        total_size += size
        item = {"path": relative_file, "size_bytes": size, "sha256": digest}
        canonical_items.append(item)
        expected = expected_files[relative_file]
        if size != expected.get("size_bytes") or digest != expected.get("sha256"):
            changed_files.append(item)
    for relative_file in extra_files:
        file_path = project_root / relative_file
        size = file_path.stat().st_size
        digest = sha256_file(file_path)
        total_size += size
        canonical_items.append({"path": relative_file, "size_bytes": size, "sha256": digest})

    canonical_items.sort(key=lambda item: item["path"])
    canonical = "".join(json.dumps(item, sort_keys=True, separators=(",", ":")) + "\n" for item in canonical_items)
    directory_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    ok = not missing_files and not extra_files and not changed_files and directory_sha == artifact.get("directory_manifest_sha256")
    result.update(
        {
            "status": "match" if ok else "mismatch",
            "ok": ok,
            "file_count": len(actual_paths),
            "size_bytes": total_size,
            "directory_manifest_sha256": directory_sha,
            "missing_files": missing_files,
            "extra_files": extra_files,
            "changed_files": changed_files,
        }
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify restored HRM-RAG artifacts against the delivery manifest")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--manifest", default="delivery/artifact_manifest.json")
    parser.add_argument("--output", default="runs/delivery_verification/verification.json")
    args = parser.parse_args()

    project_root = Path(args.project_root).expanduser().resolve()
    if not project_root.is_dir() or project_root == Path(project_root.anchor):
        raise ValueError(f"Unsafe or missing project root: {project_root}")
    manifest_path = safe_path(project_root, args.manifest)
    output = safe_path(project_root, args.output)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "hrm_rag_artifact_manifest.v1":
        raise ValueError("Unsupported manifest schema")

    results = [verify_artifact(project_root, artifact) for artifact in manifest.get("artifacts", [])]
    report = {
        "schema_version": "hrm_rag_delivery_verification.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "manifest": Path(args.manifest).as_posix(),
        "artifact_count": len(results),
        "matched_count": sum(item["status"] == "match" for item in results),
        "failed_count": sum(not item["ok"] for item in results),
        "results": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("artifact_count", "matched_count", "failed_count")}, ensure_ascii=False, indent=2))
    print(f"OUTPUT {output.relative_to(project_root).as_posix()}")
    if report["failed_count"]:
        print("DELIVERY_VERIFICATION_FAILED")
        return 2
    print("DELIVERY_VERIFICATION_SUCCESS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
