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


DEFAULT_INSTANCE_MANIFEST = Path(
    "data/swebench_verified_retrieval_pilot/"
    "pilot_instances.safe.jsonl"
)

DEFAULT_REPOSITORY_ROOT = Path(
    "repos/retrieval_pilot"
)

DEFAULT_SNAPSHOT_ROOT = Path(
    "artifacts/repository_snapshots"
)

DEFAULT_RUN_DIR = Path(
    "runs/snapshot_registry"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build resumable standalone Git bundles and "
            "a repository snapshot registry."
        )
    )

    parser.add_argument(
        "--instance-manifest",
        type=Path,
        default=DEFAULT_INSTANCE_MANIFEST,
    )
    parser.add_argument(
        "--repository-root",
        type=Path,
        default=DEFAULT_REPOSITORY_ROOT,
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
    repo_dir: Path,
    *arguments: str,
) -> str:
    result = run(
        [
            "git",
            "-C",
            str(repo_dir),
            *arguments,
        ]
    )

    return result.stdout.strip()


def load_jsonl(
    path: Path,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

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


def bundle_heads(
    bundle_path: Path,
) -> list[tuple[str, str]]:
    result = run(
        [
            "git",
            "bundle",
            "list-heads",
            str(bundle_path),
        ]
    )

    heads = []

    for line in result.stdout.splitlines():
        line = line.strip()

        if not line:
            continue

        commit, ref = line.split(
            None,
            1,
        )

        heads.append((commit, ref))

    return heads


def validate_existing_bundle(
    *,
    repo_dir: Path,
    bundle_path: Path,
    expected_commit: str,
) -> bool:
    if not bundle_path.is_file():
        return False

    try:
        heads = bundle_heads(bundle_path)

        if not any(
            commit == expected_commit
            for commit, _ in heads
        ):
            return False

        verify = run(
            [
                "git",
                "-C",
                str(repo_dir),
                "bundle",
                "verify",
                str(bundle_path),
            ],
            check=False,
        )

        return verify.returncode == 0

    except Exception:
        return False


def create_bundle(
    *,
    repo_dir: Path,
    bundle_path: Path,
    instance_id: str,
    base_commit: str,
) -> None:
    bundle_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_path = bundle_path.with_suffix(
        ".bundle.tmp"
    )

    if temp_path.exists():
        temp_path.unlink()

    safe_instance_id = (
        instance_id
        .replace("/", "-")
        .replace(" ", "-")
    )

    temporary_ref = (
        "refs/hrm-rag-snapshots/"
        + safe_instance_id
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

        run(
            [
                "git",
                "-C",
                str(repo_dir),
                "bundle",
                "create",
                str(temp_path.resolve()),
                temporary_ref,
            ]
        )

        heads = bundle_heads(
            temp_path.resolve()
        )

        if not any(
            commit == base_commit
            for commit, _ in heads
        ):
            raise RuntimeError(
                "Created bundle does not expose "
                f"expected commit {base_commit}"
            )

        verify = run(
            [
                "git",
                "-C",
                str(repo_dir),
                "bundle",
                "verify",
                str(temp_path.resolve()),
            ],
            check=False,
        )

        if verify.returncode != 0:
            raise RuntimeError(
                "git bundle verify failed:\n"
                + verify.stdout
                + "\n"
                + verify.stderr
            )

        os.replace(
            temp_path,
            bundle_path,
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

        if temp_path.exists():
            temp_path.unlink()


def main() -> None:
    args = parse_args()

    manifest_path = (
        args.instance_manifest.resolve()
    )
    repository_root = (
        args.repository_root.resolve()
    )
    snapshot_root = (
        args.snapshot_root.resolve()
    )
    run_dir = args.run_dir.resolve()

    if not manifest_path.is_file():
        raise FileNotFoundError(
            manifest_path
        )

    instances = load_jsonl(
        manifest_path
    )

    if not instances:
        raise RuntimeError(
            "Instance manifest is empty"
        )

    snapshot_root.mkdir(
        parents=True,
        exist_ok=True,
    )
    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    registry_records = []
    failed_instances = []

    for instance in instances:
        instance_id = str(
            instance["instance_id"]
        )
        repository = str(
            instance["repo"]
        )
        base_commit = str(
            instance["base_commit"]
        )

        repo_dir = (
            repository_root
            / instance_id
        )

        snapshot_dir = (
            snapshot_root
            / instance_id
        )

        bundle_path = (
            snapshot_dir
            / "source.bundle"
        )

        metadata_path = (
            snapshot_dir
            / "snapshot.json"
        )

        record: dict[str, Any] = {
            "schema_version":
                "repository_snapshot.v1",
            "instance_id":
                instance_id,
            "repository":
                repository,
            "expected_base_commit":
                base_commit,
            "repository_path":
                str(repo_dir),
            "bundle_path":
                str(bundle_path),
            "status":
                "running",
        }

        print()
        print("=" * 72)
        print(instance_id)
        print("=" * 72)

        try:
            if not repo_dir.is_dir():
                raise FileNotFoundError(
                    repo_dir
                )

            actual_head = git(
                repo_dir,
                "rev-parse",
                "HEAD",
            )

            actual_tree = git(
                repo_dir,
                "rev-parse",
                "HEAD^{tree}",
            )

            working_tree_status = git(
                repo_dir,
                "status",
                "--porcelain",
            )

            if actual_head != base_commit:
                raise RuntimeError(
                    "Repository HEAD mismatch: "
                    f"{actual_head} != {base_commit}"
                )

            if working_tree_status:
                raise RuntimeError(
                    "Repository working tree is not clean"
                )

            reused = False

            if (
                not args.force
                and validate_existing_bundle(
                    repo_dir=repo_dir,
                    bundle_path=bundle_path,
                    expected_commit=base_commit,
                )
            ):
                reused = True
                print("Reusing valid bundle")
            else:
                print("Creating bundle")

                create_bundle(
                    repo_dir=repo_dir,
                    bundle_path=bundle_path,
                    instance_id=instance_id,
                    base_commit=base_commit,
                )

            final_heads = bundle_heads(
                bundle_path
            )

            if not any(
                commit == base_commit
                for commit, _ in final_heads
            ):
                raise RuntimeError(
                    "Final bundle head mismatch"
                )

            record.update(
                {
                    "status":
                        "success",
                    "created_at":
                        utc_now(),
                    "actual_head":
                        actual_head,
                    "base_tree":
                        actual_tree,
                    "working_tree_clean":
                        True,
                    "snapshot_kind":
                        "git_bundle",
                    "standalone_network_required":
                        False,
                    "bundle_size_bytes":
                        bundle_path.stat().st_size,
                    "bundle_sha256":
                        sha256_file(
                            bundle_path
                        ),
                    "bundle_heads": [
                        {
                            "commit": commit,
                            "ref": ref,
                        }
                        for commit, ref
                        in final_heads
                    ],
                    "reused_existing_bundle":
                        reused,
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
                sha256_file(
                    metadata_path
                )
            )

            print(
                "bundle_size_bytes:",
                record["bundle_size_bytes"],
            )
            print(
                "bundle_sha256:",
                record["bundle_sha256"],
            )
            print("status: success")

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

            failed_instances.append(
                instance_id
            )

            print(
                "status: failed",
                file=sys.stderr,
            )
            print(
                str(exc),
                file=sys.stderr,
            )

        registry_records.append(
            record
        )

    registry_path = (
        run_dir
        / "snapshot_registry.jsonl"
    )

    registry_path.write_text(
        "".join(
            json.dumps(
                record,
                ensure_ascii=False,
            )
            + "\n"
            for record in registry_records
        ),
        encoding="utf-8",
    )

    summary = {
        "schema_version":
            "snapshot_registry_summary.v1",
        "created_at":
            utc_now(),
        "instance_manifest":
            str(manifest_path),
        "instance_manifest_sha256":
            sha256_file(
                manifest_path
            ),
        "snapshot_root":
            str(snapshot_root),
        "registry_path":
            str(registry_path),
        "registry_sha256":
            sha256_file(
                registry_path
            ),
        "instance_count":
            len(registry_records),
        "success_count":
            sum(
                record["status"]
                == "success"
                for record in registry_records
            ),
        "failed_count":
            len(failed_instances),
        "all_success":
            not failed_instances,
        "failed_instances":
            failed_instances,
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
    print(json.dumps(
        summary,
        ensure_ascii=False,
        indent=2,
    ))

    if failed_instances:
        print(
            "PILOT_SNAPSHOT_REGISTRY_FAILED"
        )
        sys.exit(1)

    print(
        "PILOT_SNAPSHOT_REGISTRY_SUCCESS"
    )


if __name__ == "__main__":
    main()
