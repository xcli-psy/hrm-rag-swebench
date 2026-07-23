from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from hrm_rag.patch_validators import (
    GitApplyPatchValidator,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate one model patch against "
            "the SWE-bench base commit."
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
        "--patch-parse-file",
        type=Path,
        default=Path(
            "runs/smoke_qwen15b/patch_parse.json"
        ),
    )
    parser.add_argument(
        "--patch-file",
        type=Path,
        default=Path(
            "runs/smoke_qwen15b/model_patch.diff"
        ),
    )
    parser.add_argument(
        "--repos-root",
        type=Path,
        default=Path("repos"),
    )
    parser.add_argument(
        "--worktree-root",
        type=Path,
        default=Path(
            "runs/_validation_worktrees"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "runs/smoke_qwen15b"
        ),
    )

    return parser.parse_args()


def normalize_lf(text: str) -> str:
    return text.replace(
        "\r\n",
        "\n",
    ).replace(
        "\r",
        "\n",
    )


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

    patch_parse = json.loads(
        args.patch_parse_file.read_text(
            encoding="utf-8"
        )
    )

    patch_text = normalize_lf(
        args.patch_file.read_text(
            encoding="utf-8"
        )
    )

    if context.get("schema_version") != "context.v1":
        raise RuntimeError(
            "Unsupported context schema."
        )

    if patch_parse.get("schema_version") != (
        "patch_parse.v1"
    ):
        raise RuntimeError(
            "Unsupported patch parse schema."
        )

    if patch_text != normalize_lf(
        str(patch_parse.get("model_patch", ""))
    ):
        raise RuntimeError(
            "model_patch.diff differs from "
            "patch_parse.json."
        )

    if sha256_text(patch_text) != patch_parse.get(
        "model_patch_sha256"
    ):
        raise RuntimeError(
            "model_patch.diff SHA256 mismatch."
        )

    repo_dir = (
        args.repos_root
        / str(context["repo"]).replace(
            "/",
            "__",
        )
    )

    validator = GitApplyPatchValidator(
        repo_dir=repo_dir,
        worktree_root=args.worktree_root,
    )

    result = validator.validate(
        context=context,
        patch_parse=patch_parse,
        patch_file=args.patch_file,
    )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        args.output_dir
        / "patch_validation.json"
    )

    output_path.write_text(
        json.dumps(
            result.to_dict(),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "===== Patch validation completed ====="
    )
    print("schema:", result.schema_version)
    print("status:", result.status)
    print(
        "expected base commit:",
        result.expected_base_commit,
    )
    print(
        "validated commit:",
        result.validated_commit,
    )
    print(
        "git apply --check passed:",
        result.check_passed,
    )
    print(
        "check return code:",
        result.check_returncode,
    )
    print(
        "apply attempted:",
        result.apply_attempted,
    )
    print(
        "apply passed:",
        result.apply_passed,
    )
    print(
        "changed files:",
        result.changed_files,
    )
    print(
        "warnings:",
        result.warnings,
    )
    print(
        "temporary worktree removed:",
        result.metadata[
            "temporary_worktree_removed"
        ],
    )
    print("output:", output_path.resolve())

    if result.check_stderr.strip():
        print()
        print("===== git apply --check stderr =====")
        print(result.check_stderr.rstrip())

    if result.error is not None:
        print()
        print("===== Validator error =====")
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
