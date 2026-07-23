#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def run(command: list[str], cwd: Path) -> dict[str, Any]:
    try:
        result = subprocess.run(command, cwd=cwd, text=True, capture_output=True, check=False)
    except OSError as exc:
        return {
            "available": False,
            "returncode": None,
            "stdout": "",
            "stderr": str(exc),
            "error_type": type(exc).__name__,
        }
    return {
        "available": True,
        "returncode": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
    }


def safe_output(project_root: Path, relative: str) -> Path:
    output = (project_root / relative).resolve()
    try:
        output.relative_to(project_root)
    except ValueError as exc:
        raise ValueError("Output must stay inside project root") from exc
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture a reproducible HRM-RAG environment snapshot")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--output-dir", default="runs/environment_snapshot")
    args = parser.parse_args()

    project_root = Path(args.project_root).expanduser().resolve()
    if not project_root.is_dir() or project_root == Path(project_root.anchor):
        raise ValueError(f"Unsafe or missing project root: {project_root}")
    output_dir = safe_output(project_root, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    commands = {
        "git": ["git", "--version"],
        "java": ["java", "-version"],
        "nvidia_smi": ["nvidia-smi"],
        "modal": ["modal", "--version"],
        "project_git_commit": ["git", "rev-parse", "HEAD"],
        "swebench_git_commit": ["git", "-C", "third_party/SWE-bench", "rev-parse", "HEAD"],
    }
    command_results = {name: run(command, project_root) for name, command in commands.items()}
    pip_freeze = run([sys.executable, "-m", "pip", "freeze"], project_root)
    (output_dir / "pip_freeze.txt").write_text(pip_freeze["stdout"] + "\n", encoding="utf-8")

    torch_info: dict[str, Any]
    try:
        import torch

        torch_info = {
            "available": True,
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "torch_cuda_version": torch.version.cuda,
            "device_count": torch.cuda.device_count(),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "bf16_supported": torch.cuda.is_bf16_supported() if torch.cuda.is_available() else None,
        }
    except Exception as exc:
        torch_info = {"available": False, "error_type": type(exc).__name__, "error": str(exc)}

    snapshot = {
        "schema_version": "hrm_rag_environment_snapshot.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "python": {
            "version": sys.version,
            "executable": sys.executable,
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
        },
        "torch": torch_info,
        "commands": command_results,
        "pip_freeze_returncode": pip_freeze["returncode"],
    }
    output = output_dir / "environment_snapshot.json"
    output.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": output.relative_to(project_root).as_posix(), "pip_package_lines": len(pip_freeze["stdout"].splitlines()), "torch_available": torch_info["available"]}, ensure_ascii=False, indent=2))
    print("ENVIRONMENT_SNAPSHOT_SUCCESS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
