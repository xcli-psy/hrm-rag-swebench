from __future__ import annotations

import difflib
import json
import subprocess
from pathlib import Path

from hrm_rag.patch_parsers import UnifiedDiffPatchParser
from hrm_rag.patch_validators import GitApplyPatchValidator


CONTEXT_FILE = Path(
    "runs/smoke_qwen15b/context.json"
)
OUTPUT_DIR = Path(
    "runs/validator_success_smoke"
)
REPOS_ROOT = Path("repos")
WORKTREE_ROOT = Path(
    "runs/_validation_worktrees"
)

TARGET_FILE = "sympy/utilities/decorator.py"
OLD_TEXT = '"""Useful utility decorators. """'
NEW_TEXT = '"""Useful utility decorators."""'


def run_git(
    repo_dir: Path,
    *arguments: str,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "git",
            "-C",
            str(repo_dir),
            *arguments,
        ],
        text=True,
        capture_output=True,
        check=False,
    )


def main() -> None:
    context = json.loads(
        CONTEXT_FILE.read_text(
            encoding="utf-8"
        )
    )

    repo_dir = (
        REPOS_ROOT
        / str(context["repo"]).replace("/", "__")
    )

    base_commit = str(
        context["base_commit"]
    )

    show_result = run_git(
        repo_dir,
        "show",
        f"{base_commit}:{TARGET_FILE}",
    )

    if show_result.returncode != 0:
        raise RuntimeError(
            "Could not read target file from base commit:\n"
            f"{show_result.stderr}"
        )

    original = show_result.stdout

    occurrence_count = original.count(OLD_TEXT)

    if occurrence_count != 1:
        raise RuntimeError(
            "Expected exactly one target string, found "
            f"{occurrence_count}."
        )

    modified = original.replace(
        OLD_TEXT,
        NEW_TEXT,
        1,
    )

    diff_body = "".join(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            modified.splitlines(keepends=True),
            fromfile=f"a/{TARGET_FILE}",
            tofile=f"b/{TARGET_FILE}",
            n=3,
        )
    )

    if not diff_body:
        raise RuntimeError(
            "Synthetic patch generation produced "
            "an empty diff."
        )

    patch_text = (
        f"diff --git a/{TARGET_FILE} "
        f"b/{TARGET_FILE}\n"
        f"{diff_body}"
    )

    if not patch_text.endswith("\n"):
        patch_text += "\n"

    raw_output = (
        "```diff\n"
        f"{patch_text}"
        "```\n"
    )

    synthetic_model_run = {
        "schema_version": "model_run.v1",
        "instance_id": context["instance_id"],
        "model_name_or_path": (
            "synthetic/validator-success-fixture"
        ),
        "resolved_revision": None,
        "generated_token_count": 64,
        "max_new_tokens": 1024,
    }

    parser = UnifiedDiffPatchParser()

    parse_result = parser.parse(
        raw_output,
        instance_id=context["instance_id"],
        source_model_run=synthetic_model_run,
    )

    parse_result.metadata.update({
        "run_stage": (
            "validator_success_smoke_test"
        ),
        "artifact_status": "synthetic_fixture",
        "synthetic_patch": True,
        "not_a_model_prediction": True,
        "eligible_for_final_experiment": False,
    })

    if parse_result.status != "parsed":
        raise RuntimeError(
            "Synthetic patch was not parsed successfully: "
            f"{parse_result.status}\n"
            f"{parse_result.metadata}"
        )

    if not parse_result.unified_diff_parseable:
        raise RuntimeError(
            "Synthetic patch is not unidiff parseable."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    raw_output_path = (
        OUTPUT_DIR / "raw_output.txt"
    )
    patch_path = (
        OUTPUT_DIR / "model_patch.diff"
    )
    parse_path = (
        OUTPUT_DIR / "patch_parse.json"
    )

    raw_output_path.write_text(
        raw_output,
        encoding="utf-8",
    )

    patch_path.write_text(
        parse_result.model_patch,
        encoding="utf-8",
    )

    parse_path.write_text(
        json.dumps(
            parse_result.to_dict(),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    validator = GitApplyPatchValidator(
        repo_dir=repo_dir,
        worktree_root=WORKTREE_ROOT,
    )

    validation_result = validator.validate(
        context=context,
        patch_parse=parse_result.to_dict(),
        patch_file=patch_path,
    )

    validation_result.metadata.update({
        "run_stage": (
            "validator_success_smoke_test"
        ),
        "artifact_status": "synthetic_fixture",
        "synthetic_patch": True,
        "not_a_model_prediction": True,
        "eligible_for_final_experiment": False,
    })

    validation_path = (
        OUTPUT_DIR / "patch_validation.json"
    )

    validation_path.write_text(
        json.dumps(
            validation_result.to_dict(),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    expected_conditions = {
        "status_applicable": (
            validation_result.status
            == "applicable"
        ),
        "check_passed": (
            validation_result.check_passed
        ),
        "apply_attempted": (
            validation_result.apply_attempted
        ),
        "apply_passed": (
            validation_result.apply_passed
        ),
        "target_file_changed": (
            TARGET_FILE
            in validation_result.changed_files
        ),
        "worktree_removed": (
            validation_result.metadata.get(
                "temporary_worktree_removed"
            )
            is True
        ),
    }

    failed_conditions = [
        name
        for name, passed
        in expected_conditions.items()
        if not passed
    ]

    print(
        "===== Validator success smoke completed ====="
    )
    print(
        "parser status:",
        parse_result.status,
    )
    print(
        "parser parseable:",
        parse_result.unified_diff_parseable,
    )
    print(
        "validator status:",
        validation_result.status,
    )
    print(
        "git apply --check passed:",
        validation_result.check_passed,
    )
    print(
        "apply attempted:",
        validation_result.apply_attempted,
    )
    print(
        "apply passed:",
        validation_result.apply_passed,
    )
    print(
        "changed files:",
        validation_result.changed_files,
    )
    print(
        "temporary worktree removed:",
        validation_result.metadata.get(
            "temporary_worktree_removed"
        ),
    )
    print(
        "diff stat:",
    )
    print(
        validation_result.diff_stat.rstrip()
    )
    print(
        "patch:",
        patch_path.resolve(),
    )
    print(
        "parse metadata:",
        parse_path.resolve(),
    )
    print(
        "validation metadata:",
        validation_path.resolve(),
    )

    if failed_conditions:
        raise RuntimeError(
            "Validator success-path assertions failed: "
            f"{failed_conditions}"
        )

    main_head = run_git(
        repo_dir,
        "rev-parse",
        "HEAD",
    )

    main_status = run_git(
        repo_dir,
        "status",
        "--porcelain=v1",
    )

    print()
    print(
        "main repository HEAD:",
        main_head.stdout.strip(),
    )
    print(
        "main repository clean:",
        not bool(main_status.stdout.strip()),
    )

    if main_head.stdout.strip() != base_commit:
        raise RuntimeError(
            "Main repository HEAD changed."
        )

    if main_status.stdout.strip():
        raise RuntimeError(
            "Main repository was modified."
        )


if __name__ == "__main__":
    main()
