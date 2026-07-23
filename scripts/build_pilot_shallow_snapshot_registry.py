from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_MANIFEST = Path(
    "data/swebench_verified_retrieval_pilot/"
    "pilot_instances.safe.jsonl"
)

DEFAULT_REPO_ROOT = Path(
    "repos/retrieval_pilot"
)

DEFAULT_SNAPSHOT_ROOT = Path(
    "artifacts/repository_snapshots"
)

DEFAULT_RUN_DIR = Path(
    "runs/snapshot_registry"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--instance-manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
    )
    parser.add_argument(
        "--repository-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
    )
    parser.add_argument(
        "--snapshot-root",
        type=Path,
        default=DEFAULT_SNAPSHOT_ROOT,
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_RUN_DIR,
    )
    parser.add_argument(
        "--force",
        action="store_true",
    )

    return parser.parse_args()


def run(
    command: list[str],
    *,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        text=True,
        capture_output=True,
    )

    if check and result.returncode != 0:
        raise RuntimeError(
            "Command failed:\n"
            + " ".join(command)
            + "\nstdout:\n"
            + result.stdout
            + "\nstderr:\n"
            + result.stderr
        )

    return result


def git(
    repo: Path,
    *args: str,
) -> str:
    return run(
        [
            "git",
            "-C",
            str(repo),
            *args,
        ]
    ).stdout.strip()


def load_jsonl(
    path: Path,
) -> list[dict[str, Any]]:
    records = []

    for line_number, line in enumerate(
        path.read_text(
            encoding="utf-8"
        ).splitlines(),
        start=1,
    ):
        if not line.strip():
            continue

        value = json.loads(line)

        if not isinstance(value, dict):
            raise TypeError(
                f"{path}:{line_number} is not an object"
            )

        records.append(value)

    return records


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def directory_manifest(
    root: Path,
) -> tuple[list[dict[str, Any]], str]:
    records = []

    for path in sorted(
        item
        for item in root.rglob("*")
        if item.is_file()
    ):
        relative = path.relative_to(root)

        records.append(
            {
                "path": relative.as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )

    canonical = "".join(
        json.dumps(
            record,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
        for record in records
    )

    digest = hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()

    return records, digest


def validate_snapshot(
    snapshot_git: Path,
    expected_commit: str,
) -> bool:
    if not snapshot_git.is_dir():
        return False

    try:
        actual_commit = git(
            snapshot_git,
            "rev-parse",
            "HEAD",
        )

        if actual_commit != expected_commit:
            return False

        run(
            [
                "git",
                "-C",
                str(snapshot_git),
                "cat-file",
                "-e",
                f"{expected_commit}^{{commit}}",
            ]
        )

        fsck = run(
            [
                "git",
                "-C",
                str(snapshot_git),
                "fsck",
                "--full",
            ],
            check=False,
        )

        return fsck.returncode == 0

    except Exception:
        return False


def build_snapshot(
    *,
    repo_dir: Path,
    snapshot_git: Path,
    instance_id: str,
    base_commit: str,
) -> None:
    safe_name = (
        instance_id
        .replace("/", "-")
        .replace(" ", "-")
    )

    branch_name = (
        "hrm-rag-snapshot-"
        + safe_name
    )

    temporary_ref = (
        "refs/heads/"
        + branch_name
    )

    temp_snapshot = snapshot_git.with_name(
        "source.git.tmp"
    )

    if temp_snapshot.exists():
        shutil.rmtree(temp_snapshot)

    snapshot_git.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:
        run(
            [
                "git",
                "-C",
                str(repo_dir),
                "update-ref",
                temporary_ref,
                base_commit,
            ]
        )

        source_url = (
            "file://"
            + str(repo_dir.resolve())
        )

        run(
            [
                "git",
                "clone",
                "--bare",
                "--depth",
                "1",
                "--single-branch",
                "--no-tags",
                "--branch",
                branch_name,
                source_url,
                str(temp_snapshot),
            ]
        )

        actual_commit = git(
            temp_snapshot,
            "rev-parse",
            "HEAD",
        )

        if actual_commit != base_commit:
            raise RuntimeError(
                "Snapshot commit mismatch: "
                f"{actual_commit} != {base_commit}"
            )

        run(
            [
                "git",
                "-C",
                str(temp_snapshot),
                "cat-file",
                "-e",
                f"{base_commit}^{{commit}}",
            ]
        )

        fsck = run(
            [
                "git",
                "-C",
                str(temp_snapshot),
                "fsck",
                "--full",
            ],
            check=False,
        )

        if fsck.returncode != 0:
            raise RuntimeError(
                "Snapshot git fsck failed:\n"
                + fsck.stdout
                + "\n"
                + fsck.stderr
            )

        if snapshot_git.exists():
            shutil.rmtree(snapshot_git)

        os.replace(
            temp_snapshot,
            snapshot_git,
        )

    finally:
        run(
            [
                "git",
                "-C",
                str(repo_dir),
                "update-ref",
                "-d",
                temporary_ref,
            ],
            check=False,
        )

        if temp_snapshot.exists():
            shutil.rmtree(temp_snapshot)


def main() -> None:
    args = parse_args()

    manifest = args.instance_manifest.resolve()
    repo_root = args.repository_root.resolve()
    snapshot_root = args.snapshot_root.resolve()
    run_dir = args.run_dir.resolve()

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    snapshot_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    instances = load_jsonl(manifest)

    results = []
    failures = []

    for index, instance in enumerate(
        instances,
        start=1,
    ):
        instance_id = str(
            instance["instance_id"]
        )
        repo_name = str(
            instance["repo"]
        )
        base_commit = str(
            instance["base_commit"]
        )

        repo_dir = repo_root / instance_id

        instance_snapshot_dir = (
            snapshot_root / instance_id
        )

        snapshot_git = (
            instance_snapshot_dir
            / "source.git"
        )

        metadata_path = (
            instance_snapshot_dir
            / "snapshot.json"
        )

        print()
        print("=" * 72, flush=True)
        print(
            f"[{index}/{len(instances)}] {instance_id}",
            flush=True,
        )
        print("=" * 72, flush=True)

        record: dict[str, Any] = {
            "schema_version":
                "repository_snapshot.v2",
            "snapshot_kind":
                "shallow_bare_git_repository",
            "instance_id":
                instance_id,
            "repository":
                repo_name,
            "base_commit":
                base_commit,
            "repository_path":
                str(repo_dir),
            "snapshot_path":
                str(snapshot_git),
            "status":
                "running",
        }

        try:
            if not repo_dir.is_dir():
                raise FileNotFoundError(repo_dir)

            actual_head = git(
                repo_dir,
                "rev-parse",
                "HEAD",
            )
            base_tree = git(
                repo_dir,
                "rev-parse",
                "HEAD^{tree}",
            )
            working_tree = git(
                repo_dir,
                "status",
                "--porcelain",
            )

            if actual_head != base_commit:
                raise RuntimeError(
                    "Source repository HEAD mismatch: "
                    f"{actual_head} != {base_commit}"
                )

            if working_tree:
                raise RuntimeError(
                    "Source repository is not clean"
                )

            reused = False

            if (
                not args.force
                and validate_snapshot(
                    snapshot_git,
                    base_commit,
                )
            ):
                reused = True
                print(
                    "Reusing existing valid snapshot",
                    flush=True,
                )
            else:
                print(
                    "Creating depth-1 bare snapshot",
                    flush=True,
                )

                build_snapshot(
                    repo_dir=repo_dir,
                    snapshot_git=snapshot_git,
                    instance_id=instance_id,
                    base_commit=base_commit,
                )

            snapshot_commit = git(
                snapshot_git,
                "rev-parse",
                "HEAD",
            )
            snapshot_tree = git(
                snapshot_git,
                "rev-parse",
                "HEAD^{tree}",
            )
            commit_count = int(
                git(
                    snapshot_git,
                    "rev-list",
                    "--count",
                    "HEAD",
                )
            )

            file_records, snapshot_sha256 = (
                directory_manifest(
                    snapshot_git
                )
            )

            record.update(
                {
                    "status":
                        "success",
                    "created_at":
                        datetime.now(
                            timezone.utc
                        ).isoformat(),
                    "actual_source_head":
                        actual_head,
                    "source_base_tree":
                        base_tree,
                    "snapshot_head":
                        snapshot_commit,
                    "snapshot_tree":
                        snapshot_tree,
                    "snapshot_commit_count":
                        commit_count,
                    "is_shallow":
                        (
                            snapshot_git
                            / "shallow"
                        ).is_file(),
                    "working_tree_clean":
                        True,
                    "network_required":
                        False,
                    "reused_existing_snapshot":
                        reused,
                    "snapshot_file_count":
                        len(file_records),
                    "snapshot_size_bytes":
                        sum(
                            item["size_bytes"]
                            for item in file_records
                        ),
                    "snapshot_manifest_sha256":
                        snapshot_sha256,
                }
            )

            metadata_path.write_text(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

            record["metadata_path"] = str(
                metadata_path
            )
            record["metadata_sha256"] = (
                sha256_file(metadata_path)
            )

            print(
                "commit:",
                snapshot_commit,
                flush=True,
            )
            print(
                "tree:",
                snapshot_tree,
                flush=True,
            )
            print(
                "commit_count:",
                commit_count,
                flush=True,
            )
            print(
                "size_MB:",
                round(
                    record[
                        "snapshot_size_bytes"
                    ]
                    / 1024
                    / 1024,
                    2,
                ),
                flush=True,
            )
            print(
                "status: success",
                flush=True,
            )

        except Exception as exc:
            record.update(
                {
                    "status":
                        "failed",
                    "error": {
                        "type":
                            type(exc).__name__,
                        "message":
                            str(exc),
                    },
                }
            )

            failures.append(instance_id)

            print(
                f"status: failed: {exc}",
                file=sys.stderr,
                flush=True,
            )

        results.append(record)

    registry_path = (
        run_dir
        / "snapshot_registry.jsonl"
    )

    registry_path.write_text(
        "".join(
            json.dumps(
                result,
                ensure_ascii=False,
            )
            + "\n"
            for result in results
        ),
        encoding="utf-8",
    )

    summary = {
        "schema_version":
            "snapshot_registry_summary.v2",
        "created_at":
            datetime.now(
                timezone.utc
            ).isoformat(),
        "snapshot_kind":
            "shallow_bare_git_repository",
        "instance_manifest":
            str(manifest),
        "instance_manifest_sha256":
            sha256_file(manifest),
        "instance_count":
            len(results),
        "success_count":
            sum(
                result["status"] == "success"
                for result in results
            ),
        "failed_count":
            len(failures),
        "failed_instances":
            failures,
        "all_success":
            not failures,
        "registry_path":
            str(registry_path),
        "registry_sha256":
            sha256_file(registry_path),
        "next_stage":
            "batch_gold_canary",
    }

    summary_path = (
        run_dir
        / "snapshot_registry.summary.json"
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
    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )

    if failures:
        print(
            "PILOT_SHALLOW_SNAPSHOT_REGISTRY_FAILED",
            flush=True,
        )
        sys.exit(1)

    print(
        "PILOT_SHALLOW_SNAPSHOT_REGISTRY_SUCCESS",
        flush=True,
    )


if __name__ == "__main__":
    main()
