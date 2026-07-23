#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


WEIGHT_SUFFIXES = {".bin", ".ckpt", ".pt", ".pth", ".safetensors"}


def count_jsonl(path: Path) -> tuple[int, list[str]]:
    if not path.is_file():
        return 0, ["missing"]
    count = 0
    errors: list[str] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"line {line_number}: {exc.msg}")
                continue
            if not isinstance(value, dict):
                errors.append(f"line {line_number}: record is not an object")
                continue
            count += 1
    return count, errors


def count_files(path: Path) -> int:
    if not path.is_dir():
        return 0
    return sum(1 for item in path.rglob("*") if item.is_file() and not item.is_symlink())


def count_snapshot_directories(path: Path) -> int:
    if not path.is_dir():
        return 0
    return sum(
        1
        for child in path.iterdir()
        if child.is_dir() and ((child / "snapshot.json").is_file() or (child / "source.git").is_dir())
    )


def count_weights(path: Path) -> int:
    if not path.is_dir():
        return 0
    return sum(
        1
        for item in path.rglob("*")
        if item.is_file() and item.suffix.lower() in WEIGHT_SUFFIXES
    )


def cuda_status() -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001 - diagnostic boundary
        return {"available": False, "torch_available": False, "detail": str(exc)}
    try:
        available = bool(torch.cuda.is_available())
        return {
            "available": available,
            "torch_available": True,
            "torch_version": str(torch.__version__),
            "device_count": int(torch.cuda.device_count()),
            "device_name": torch.cuda.get_device_name(0) if available else None,
        }
    except Exception as exc:  # noqa: BLE001 - diagnostic boundary
        return {"available": False, "torch_available": True, "detail": str(exc)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit HRM-RAG pilot and formal-run readiness")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--expected-instances", type=int, default=5)
    parser.add_argument(
        "--output",
        default="runs/delivery_preflight/pilot_readiness.json",
    )
    parser.add_argument(
        "--strict-formal",
        action="store_true",
        help="Exit with status 2 unless all currently measurable formal gates pass.",
    )
    args = parser.parse_args()

    root = Path(args.project_root).expanduser().resolve()
    if not root.is_dir() or root == Path(root.anchor):
        raise ValueError(f"Unsafe or missing project root: {root}")
    expected = args.expected_instances

    safe_manifest = root / "data/swebench_verified_retrieval_pilot/pilot_instances.safe.jsonl"
    snapshot_registry = root / "runs/snapshot_registry/snapshot_registry.jsonl"
    snapshot_root = root / "artifacts/repository_snapshots"
    retrieval_root = root / "runs/bm25_pilot_freeze/retrieval"
    dataset_root = root / "data/external/swebench_verified_hf_snapshot"
    hrm_root = root / "models/hrm-code"

    safe_count, safe_errors = count_jsonl(safe_manifest)
    registry_count, registry_errors = count_jsonl(snapshot_registry)
    snapshot_count = count_snapshot_directories(snapshot_root)
    retrieval_file_count = count_files(retrieval_root)
    dataset_file_count = count_files(dataset_root)
    hrm_weight_count = count_weights(hrm_root)
    shared_context_count = len(list((root / "runs/shared_context_freeze").rglob("shared_context.json")))
    cuda = cuda_status()

    checks = {
        "safe_manifest": {
            "ok": safe_count == expected and not safe_errors,
            "actual": safe_count,
            "expected": expected,
            "errors": safe_errors,
        },
        "snapshot_registry": {
            "ok": registry_count == expected and not registry_errors,
            "actual": registry_count,
            "expected": expected,
            "errors": registry_errors,
        },
        "repository_snapshots": {
            "ok": snapshot_count == expected,
            "actual": snapshot_count,
            "expected": expected,
        },
        "frozen_retrieval_files": {
            "ok": retrieval_file_count >= expected,
            "actual": retrieval_file_count,
            "expected_minimum": expected,
        },
        "dataset_snapshot": {
            "ok": dataset_file_count > 0,
            "actual_files": dataset_file_count,
            "required": "non-empty fixed-revision SWE-bench Verified snapshot",
        },
        "hrm_checkpoint": {
            "ok": hrm_weight_count > 0,
            "actual_weight_files": hrm_weight_count,
            "required_path": "models/hrm-code",
        },
        "shared_context": {
            "ok": shared_context_count >= expected,
            "actual": shared_context_count,
            "expected_minimum": expected,
        },
        "cuda": cuda,
    }

    transfer_names = (
        "safe_manifest",
        "snapshot_registry",
        "repository_snapshots",
        "frozen_retrieval_files",
    )
    formal_names = transfer_names + (
        "dataset_snapshot",
        "hrm_checkpoint",
        "shared_context",
        "cuda",
    )
    transfer_ready = all(bool(checks[name]["ok"]) for name in transfer_names)
    formal_ready = all(bool(checks[name].get("ok", checks[name].get("available"))) for name in formal_names)

    report = {
        "schema_version": "hrm_rag_pilot_readiness.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(root),
        "expected_instances": expected,
        "transfer_ready": transfer_ready,
        "formal_ready": formal_ready,
        "checks": checks,
        "notes": [
            "formal_ready covers measurable local prerequisites only",
            "gold apply, Modal gold canary, model revisions, diff protocol and resume gates still require explicit review",
        ],
    }

    output = (root / args.output).resolve()
    try:
        output.relative_to(root)
    except ValueError as exc:
        raise ValueError("Output path must stay inside project root") from exc
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for name, result in checks.items():
        ok = bool(result.get("ok", result.get("available")))
        print(f"{'PASS' if ok else 'BLOCK'} {name}: {json.dumps(result, ensure_ascii=False)}")
    print(f"TRANSFER_READY {str(transfer_ready).lower()}")
    print(f"FORMAL_READY {str(formal_ready).lower()}")
    print(f"OUTPUT {output.relative_to(root).as_posix()}")

    if args.strict_formal and not formal_ready:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
