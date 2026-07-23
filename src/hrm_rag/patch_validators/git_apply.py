from __future__ import annotations

import shutil
import subprocess
import traceback
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from hrm_rag.patch_validators.base import PatchValidator
from hrm_rag.schemas import PatchValidationResult


class GitApplyPatchValidator(PatchValidator):
    """
    在临时 detached Git worktree 中验证 patch。

    验证步骤：
    1. 从 expected base_commit 创建临时 worktree；
    2. 执行 git apply --check；
    3. 若检查通过，则真正执行 git apply；
    4. 记录修改文件；
    5. 删除临时 worktree。

    原始 repository 工作树不会被修改。
    """

    VALIDATOR_NAME = "git_apply_worktree_validator"
    VALIDATOR_VERSION = "1.0"

    def __init__(
        self,
        *,
        repo_dir: Path,
        worktree_root: Path,
    ) -> None:
        self.repo_dir = Path(repo_dir).resolve()
        self.worktree_root = Path(worktree_root).resolve()

    @staticmethod
    def _run(
        command: list[str],
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            command,
            text=True,
            capture_output=True,
            check=False,
        )

    @classmethod
    def _git(
        cls,
        repo_dir: Path,
        *arguments: str,
    ) -> subprocess.CompletedProcess[str]:
        return cls._run([
            "git",
            "-C",
            str(repo_dir),
            *arguments,
        ])

    @staticmethod
    def _parse_changed_files(
        status_lines: list[str],
    ) -> list[str]:
        changed: list[str] = []

        for line in status_lines:
            if len(line) < 4:
                continue

            path = line[3:].strip()

            if " -> " in path:
                path = path.split(
                    " -> ",
                    maxsplit=1,
                )[1]

            if path and path not in changed:
                changed.append(path)

        return changed

    def validate(
        self,
        *,
        context: Mapping[str, Any],
        patch_parse: Mapping[str, Any],
        patch_file: Path,
    ) -> PatchValidationResult:
        instance_id = str(context["instance_id"])
        repo = str(context["repo"])
        expected_commit = str(
            context["base_commit"]
        )

        patch_file = Path(patch_file).resolve()

        status = "error"
        validated_commit: str | None = None

        check_passed = False
        check_returncode: int | None = None
        check_stdout = ""
        check_stderr = ""

        apply_attempted = False
        apply_passed = False
        apply_returncode: int | None = None
        apply_stdout = ""
        apply_stderr = ""

        git_status_after_apply: list[str] = []
        changed_files: list[str] = []
        diff_stat = ""

        warnings: list[str] = []
        error: dict[str, Any] | None = None

        worktree_path: Path | None = None
        worktree_added = False
        cleanup_success: bool | None = None
        cleanup_stderr = ""

        main_repo_head: str | None = None
        main_repo_clean: bool | None = None

        try:
            if not self.repo_dir.is_dir():
                raise FileNotFoundError(
                    f"Repository not found: {self.repo_dir}"
                )

            if not patch_file.is_file():
                raise FileNotFoundError(
                    f"Patch file not found: {patch_file}"
                )

            if context["instance_id"] != (
                patch_parse["instance_id"]
            ):
                raise ValueError(
                    "Instance mismatch between context "
                    "and patch parse artifact."
                )

            if not str(
                patch_parse.get("model_patch", "")
            ):
                raise ValueError(
                    "Patch parse artifact contains "
                    "an empty model_patch."
                )

            repo_check = self._git(
                self.repo_dir,
                "rev-parse",
                "--is-inside-work-tree",
            )

            if (
                repo_check.returncode != 0
                or repo_check.stdout.strip() != "true"
            ):
                raise RuntimeError(
                    "repo_dir is not a valid Git worktree: "
                    f"{self.repo_dir}"
                )

            main_head_result = self._git(
                self.repo_dir,
                "rev-parse",
                "HEAD",
            )

            if main_head_result.returncode == 0:
                main_repo_head = (
                    main_head_result.stdout.strip()
                )

            main_status_result = self._git(
                self.repo_dir,
                "status",
                "--porcelain=v1",
            )

            if main_status_result.returncode == 0:
                main_repo_clean = not bool(
                    main_status_result.stdout.strip()
                )

            commit_check = self._git(
                self.repo_dir,
                "cat-file",
                "-e",
                f"{expected_commit}^{{commit}}",
            )

            if commit_check.returncode != 0:
                raise RuntimeError(
                    "Expected base_commit is unavailable "
                    f"in repository: {expected_commit}\n"
                    f"{commit_check.stderr}"
                )

            self.worktree_root.mkdir(
                parents=True,
                exist_ok=True,
            )

            worktree_path = (
                self.worktree_root
                / (
                    f"{instance_id}-"
                    f"{uuid.uuid4().hex[:12]}"
                )
            )

            add_result = self._git(
                self.repo_dir,
                "worktree",
                "add",
                "--detach",
                str(worktree_path),
                expected_commit,
            )

            if add_result.returncode != 0:
                raise RuntimeError(
                    "Failed to create validation worktree.\n"
                    f"stdout:\n{add_result.stdout}\n"
                    f"stderr:\n{add_result.stderr}"
                )

            worktree_added = True

            head_result = self._git(
                worktree_path,
                "rev-parse",
                "HEAD",
            )

            if head_result.returncode != 0:
                raise RuntimeError(
                    "Could not read validation worktree HEAD."
                )

            validated_commit = (
                head_result.stdout.strip()
            )

            if validated_commit != expected_commit:
                raise RuntimeError(
                    "Validation worktree commit mismatch: "
                    f"{validated_commit} != "
                    f"{expected_commit}"
                )

            initial_status = self._git(
                worktree_path,
                "status",
                "--porcelain=v1",
            )

            if initial_status.returncode != 0:
                raise RuntimeError(
                    "Could not inspect validation worktree."
                )

            if initial_status.stdout.strip():
                raise RuntimeError(
                    "Fresh validation worktree is not clean."
                )

            check_result = self._git(
                worktree_path,
                "apply",
                "--check",
                "--whitespace=nowarn",
                str(patch_file),
            )

            check_returncode = (
                check_result.returncode
            )
            check_stdout = check_result.stdout
            check_stderr = check_result.stderr
            check_passed = (
                check_result.returncode == 0
            )

            if not check_passed:
                status = "invalid_patch"
                warnings.append(
                    "git_apply_check_failed"
                )

            else:
                apply_attempted = True

                apply_result = self._git(
                    worktree_path,
                    "apply",
                    "--whitespace=nowarn",
                    str(patch_file),
                )

                apply_returncode = (
                    apply_result.returncode
                )
                apply_stdout = apply_result.stdout
                apply_stderr = apply_result.stderr
                apply_passed = (
                    apply_result.returncode == 0
                )

                if not apply_passed:
                    status = (
                        "apply_failed_after_check"
                    )
                    warnings.append(
                        "git_apply_failed_after_"
                        "successful_check"
                    )

                else:
                    status = "applicable"

                    status_result = self._git(
                        worktree_path,
                        "status",
                        "--porcelain=v1",
                    )

                    if status_result.returncode != 0:
                        raise RuntimeError(
                            "Could not inspect repository "
                            "after applying patch."
                        )

                    git_status_after_apply = [
                        line
                        for line in (
                            status_result.stdout
                            .splitlines()
                        )
                        if line.strip()
                    ]

                    changed_files = (
                        self._parse_changed_files(
                            git_status_after_apply
                        )
                    )

                    stat_result = self._git(
                        worktree_path,
                        "diff",
                        "--stat",
                    )

                    if stat_result.returncode == 0:
                        diff_stat = (
                            stat_result.stdout
                        )

                    if not changed_files:
                        warnings.append(
                            "apply_succeeded_but_no_"
                            "changes_detected"
                        )

        except Exception as caught:
            status = "error"
            error = {
                "type": type(caught).__name__,
                "message": str(caught),
                "traceback": traceback.format_exc(),
            }

        finally:
            if worktree_added and worktree_path is not None:
                remove_result = self._git(
                    self.repo_dir,
                    "worktree",
                    "remove",
                    "--force",
                    str(worktree_path),
                )

                cleanup_success = (
                    remove_result.returncode == 0
                )
                cleanup_stderr = (
                    remove_result.stderr
                )

                if (
                    not cleanup_success
                    and worktree_path.exists()
                ):
                    shutil.rmtree(
                        worktree_path,
                        ignore_errors=True,
                    )

                self._git(
                    self.repo_dir,
                    "worktree",
                    "prune",
                )

            elif worktree_path is not None:
                cleanup_success = (
                    not worktree_path.exists()
                )

        return PatchValidationResult(
            schema_version="patch_validation.v1",
            instance_id=instance_id,
            status=status,
            repo=repo,
            expected_base_commit=expected_commit,
            validated_commit=validated_commit,
            source_patch_parse_schema=str(
                patch_parse["schema_version"]
            ),
            source_model_patch_sha256=str(
                patch_parse["model_patch_sha256"]
            ),
            validator_name=self.VALIDATOR_NAME,
            validator_version=self.VALIDATOR_VERSION,
            check_passed=check_passed,
            check_returncode=check_returncode,
            check_stdout=check_stdout,
            check_stderr=check_stderr,
            apply_attempted=apply_attempted,
            apply_passed=apply_passed,
            apply_returncode=apply_returncode,
            apply_stdout=apply_stdout,
            apply_stderr=apply_stderr,
            changed_files=changed_files,
            git_status_after_apply=(
                git_status_after_apply
            ),
            diff_stat=diff_stat,
            warnings=warnings,
            metadata={
                "validation_isolation": (
                    "temporary_detached_git_worktree"
                ),
                "source_patch_file": str(
                    patch_file
                ),
                "worktree_root": str(
                    self.worktree_root
                ),
                "temporary_worktree_removed": (
                    cleanup_success
                ),
                "cleanup_stderr": (
                    cleanup_stderr
                ),
                "main_repository_head": (
                    main_repo_head
                ),
                "main_repository_clean": (
                    main_repo_clean
                ),
                "run_stage": (
                    "pipeline_smoke_test"
                ),
                "artifact_status": "non_final",
                "model_role": (
                    "pipeline_sample_model"
                ),
                "eligible_for_final_experiment": (
                    False
                ),
                "formal_cot_baseline_selected": (
                    False
                ),
            },
            error=error,
        )
