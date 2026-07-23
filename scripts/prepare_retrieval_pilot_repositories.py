from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare isolated repositories for the frozen "
            "SWE-bench retrieval pilot."
        )
    )

    parser.add_argument(
        "--safe-manifest",
        type=Path,
        default=Path(
            "data/swebench_verified_retrieval_pilot/"
            "pilot_instances.safe.jsonl"
        ),
    )
    parser.add_argument(
        "--existing-repos-root",
        type=Path,
        default=Path("repos"),
    )
    parser.add_argument(
        "--target-root",
        type=Path,
        default=Path(
            "repos/retrieval_pilot"
        ),
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path(
            "runs/retrieval_pilot_repository_preparation"
        ),
    )

    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_jsonl(
    path: Path,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    for line in path.read_text(
        encoding="utf-8"
    ).splitlines():
        if line.strip():
            records.append(
                json.loads(line)
            )

    return records


def run(
    command: list[str],
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
    )


def git(
    repo_dir: Path,
    *arguments: str,
) -> subprocess.CompletedProcess[str]:
    return run(
        [
            "git",
            "-C",
            str(repo_dir),
            *arguments,
        ]
    )


def git_value(
    repo_dir: Path,
    *arguments: str,
) -> str | None:
    completed = git(
        repo_dir,
        *arguments,
    )

    if completed.returncode != 0:
        return None

    return completed.stdout.strip()


def commit_available(
    repo_dir: Path,
    commit: str,
) -> bool:
    if not repo_dir.is_dir():
        return False

    completed = git(
        repo_dir,
        "cat-file",
        "-e",
        f"{commit}^{{commit}}",
    )

    return completed.returncode == 0


def verify_target(
    target_dir: Path,
    expected_commit: str,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "repository_exists":
            target_dir.is_dir(),
        "git_repository": False,
        "base_commit_available": False,
        "head": None,
        "head_matches_base_commit": False,
        "tree": None,
        "working_tree_clean": False,
        "tracked_file_count": None,
        "ready": False,
    }

    if not target_dir.is_dir():
        return result

    inside = git_value(
        target_dir,
        "rev-parse",
        "--is-inside-work-tree",
    )

    if inside != "true":
        return result

    result["git_repository"] = True
    result["base_commit_available"] = (
        commit_available(
            target_dir,
            expected_commit,
        )
    )

    head = git_value(
        target_dir,
        "rev-parse",
        "HEAD",
    )
    tree = git_value(
        target_dir,
        "rev-parse",
        "HEAD^{tree}",
    )

    status = git(
        target_dir,
        "status",
        "--porcelain",
    )

    tracked = git(
        target_dir,
        "ls-files",
    )

    result["head"] = head
    result["head_matches_base_commit"] = (
        head == expected_commit
    )
    result["tree"] = tree
    result["working_tree_clean"] = (
        status.returncode == 0
        and status.stdout.strip() == ""
    )

    if tracked.returncode == 0:
        result["tracked_file_count"] = len(
            [
                line
                for line in tracked.stdout.splitlines()
                if line.strip()
            ]
        )

    result["ready"] = all(
        [
            result["git_repository"],
            result["base_commit_available"],
            result["head_matches_base_commit"],
            result["working_tree_clean"],
            bool(result["tree"]),
            (
                isinstance(
                    result["tracked_file_count"],
                    int,
                )
                and result["tracked_file_count"] > 0
            ),
        ]
    )

    return result


def prepare_from_local_worktree(
    *,
    source_dir: Path,
    target_dir: Path,
    base_commit: str,
) -> tuple[bool, str]:
    target_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    completed = git(
        source_dir,
        "worktree",
        "add",
        "--detach",
        str(target_dir.resolve()),
        base_commit,
    )

    detail = "\n".join(
        part
        for part in [
            completed.stdout.strip(),
            completed.stderr.strip(),
        ]
        if part
    )

    return (
        completed.returncode == 0,
        detail,
    )


def prepare_by_exact_fetch(
    *,
    repo: str,
    target_dir: Path,
    base_commit: str,
) -> tuple[bool, str]:
    remote_url = (
        f"https://github.com/{repo}.git"
    )

    target_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    target_dir.mkdir(
        parents=False,
        exist_ok=False,
    )

    commands = [
        [
            "git",
            "-C",
            str(target_dir),
            "init",
        ],
        [
            "git",
            "-C",
            str(target_dir),
            "remote",
            "add",
            "origin",
            remote_url,
        ],
        [
            "git",
            "-C",
            str(target_dir),
            "fetch",
            "--depth=1",
            "--no-tags",
            "origin",
            base_commit,
        ],
        [
            "git",
            "-C",
            str(target_dir),
            "checkout",
            "--detach",
            base_commit,
        ],
    ]

    log_parts: list[str] = []

    for command in commands:
        completed = run(command)

        log_parts.append(
            "$ " + " ".join(command)
        )

        if completed.stdout.strip():
            log_parts.append(
                completed.stdout.strip()
            )

        if completed.stderr.strip():
            log_parts.append(
                completed.stderr.strip()
            )

        if completed.returncode != 0:
            shutil.rmtree(
                target_dir,
                ignore_errors=True,
            )

            return (
                False,
                "\n".join(log_parts),
            )

    return (
        True,
        "\n".join(log_parts),
    )


def main() -> None:
    args = parse_args()

    args.target_root.mkdir(
        parents=True,
        exist_ok=True,
    )
    args.run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = load_jsonl(
        args.safe_manifest
    )

    safe_manifest_sha256 = sha256_file(
        args.safe_manifest
    )

    results: list[dict[str, Any]] = []
    ready_count = 0

    for record in records:
        instance_id = str(
            record["instance_id"]
        )
        repo = str(
            record["repo"]
        )
        base_commit = str(
            record["base_commit"]
        )

        source_dir = (
            args.existing_repos_root
            / repo.replace("/", "__")
        )
        target_dir = (
            args.target_root
            / instance_id
        )

        item: dict[str, Any] = {
            "schema_version":
                "retrieval_pilot_repository.v1",
            "prepared_at": utc_now(),
            "instance_id": instance_id,
            "repo": repo,
            "base_commit": base_commit,
            "target_dir":
                str(target_dir),
            "source_dir":
                str(source_dir),
            "preparation_method": None,
            "status": None,
            "error": None,
        }

        print()
        print("========================================")
        print("instance_id:", instance_id)
        print("repo:", repo)
        print("base_commit:", base_commit)
        print("source_dir:", source_dir)
        print("target_dir:", target_dir)

        existing_verification = verify_target(
            target_dir,
            base_commit,
        )

        if existing_verification["ready"]:
            item["preparation_method"] = (
                "reuse_existing_target"
            )
            item["status"] = "ready"
            item["verification"] = (
                existing_verification
            )

            print("method: reuse_existing_target")
            print("status: ready")

            ready_count += 1
            results.append(item)
            continue

        if target_dir.exists():
            item["preparation_method"] = (
                "none"
            )
            item["status"] = "blocked"
            item["error"] = {
                "type":
                    "invalid_existing_target",
                "message": (
                    "Target directory exists but is not a "
                    "valid clean checkout at base_commit. "
                    "It was not modified or deleted."
                ),
            }
            item["verification"] = (
                existing_verification
            )

            print("status: blocked")
            print(
                "reason: invalid existing target"
            )

            results.append(item)
            continue

        method = None
        prepared = False
        detail = ""

        if commit_available(
            source_dir,
            base_commit,
        ):
            method = "local_detached_worktree"

            prepared, detail = (
                prepare_from_local_worktree(
                    source_dir=source_dir,
                    target_dir=target_dir,
                    base_commit=base_commit,
                )
            )

        if not prepared:
            if target_dir.exists():
                shutil.rmtree(
                    target_dir,
                    ignore_errors=True,
                )

            method = "github_exact_commit_fetch"

            prepared, detail = (
                prepare_by_exact_fetch(
                    repo=repo,
                    target_dir=target_dir,
                    base_commit=base_commit,
                )
            )

        verification = verify_target(
            target_dir,
            base_commit,
        )

        item["preparation_method"] = method
        item["verification"] = verification

        log_path = (
            args.run_dir
            / f"{instance_id}.log"
        )
        log_path.write_text(
            detail + "\n",
            encoding="utf-8",
        )

        item["log_path"] = str(log_path)

        if prepared and verification["ready"]:
            item["status"] = "ready"
            ready_count += 1

            print("method:", method)
            print("status: ready")
            print(
                "head:",
                verification["head"],
            )
            print(
                "tree:",
                verification["tree"],
            )
            print(
                "tracked_file_count:",
                verification[
                    "tracked_file_count"
                ],
            )
        else:
            item["status"] = "failed"
            item["error"] = {
                "type":
                    "repository_preparation_failed",
                "message": (
                    detail[-4000:]
                    if detail
                    else "Unknown preparation failure"
                ),
            }

            print("method:", method)
            print("status: failed")
            print("log:", log_path)

        results.append(item)

    manifest_path = (
        args.run_dir
        / "repository_preparation.jsonl"
    )

    manifest_path.write_text(
        "".join(
            json.dumps(
                item,
                ensure_ascii=False,
            )
            + "\n"
            for item in results
        ),
        encoding="utf-8",
    )

    summary = {
        "schema_version":
            "retrieval_pilot_repository_summary.v1",
        "created_at": utc_now(),
        "safe_manifest":
            str(args.safe_manifest),
        "safe_manifest_sha256":
            safe_manifest_sha256,
        "target_root":
            str(args.target_root),
        "instance_count":
            len(results),
        "ready_count":
            ready_count,
        "failed_or_blocked_count":
            len(results) - ready_count,
        "all_ready":
            ready_count == len(results),
        "repository_manifest":
            str(manifest_path),
        "instances": [
            {
                "instance_id":
                    item["instance_id"],
                "status":
                    item["status"],
                "preparation_method":
                    item["preparation_method"],
                "target_dir":
                    item["target_dir"],
            }
            for item in results
        ],
    }

    summary_path = (
        args.run_dir
        / "repository_preparation.summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print("========================================")
    print("===== REPOSITORY PREPARATION SUMMARY =====")
    print("instance_count:", len(results))
    print("ready_count:", ready_count)
    print(
        "failed_or_blocked_count:",
        len(results) - ready_count,
    )
    print(
        "all_ready:",
        summary["all_ready"],
    )
    print("manifest:", manifest_path)
    print("summary:", summary_path)

    if not summary["all_ready"]:
        print(
            "RETRIEVAL_PILOT_REPOSITORY_PREPARATION_INCOMPLETE"
        )
        sys.exit(1)

    print(
        "RETRIEVAL_PILOT_REPOSITORY_PREPARATION_SUCCESS"
    )


if __name__ == "__main__":
    main()
