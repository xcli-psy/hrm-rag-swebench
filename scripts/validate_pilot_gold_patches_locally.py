from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


GOLD_INSTANCES_PATH = Path(
    "runs/evaluator_gold_canary/"
    "gold_instances.eval_only.jsonl"
)

GOLD_MANIFEST_PATH = Path(
    "runs/evaluator_gold_canary/"
    "gold_canary_manifest.jsonl"
)

OUTPUT_DIR = Path(
    "runs/evaluator_gold_canary"
)

RESULTS_PATH = (
    OUTPUT_DIR
    / "local_apply.results.jsonl"
)

SUMMARY_PATH = (
    OUTPUT_DIR
    / "local_apply.summary.json"
)


def load_jsonl(
    path: Path,
) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


def run(
    command: list[str],
    *,
    cwd: Path | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        cwd=(
            str(cwd)
            if cwd is not None
            else None
        ),
        capture_output=True,
        text=True,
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


def sha256_text(value: str) -> str:
    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def main() -> None:
    gold_instances = {
        str(record["instance_id"]):
            record
        for record in load_jsonl(
            GOLD_INSTANCES_PATH
        )
    }

    manifest = load_jsonl(
        GOLD_MANIFEST_PATH
    )

    results = []
    failures = []

    for index, item in enumerate(
        manifest,
        start=1,
    ):
        instance_id = str(
            item["instance_id"]
        )

        print()
        print(
            f"[{index}/{len(manifest)}] "
            f"{instance_id}",
            flush=True,
        )

        result: dict[str, Any] = {
            "schema_version":
                "gold_local_apply_result.v1",
            "instance_id":
                instance_id,
            "status":
                "running",
        }

        try:
            canonical = gold_instances[
                instance_id
            ]

            base_commit = str(
                canonical["base_commit"]
            )

            patch = str(
                canonical["patch"]
            )

            snapshot_path = Path(
                str(item["snapshot_path"])
            )

            if not snapshot_path.is_dir():
                raise FileNotFoundError(
                    snapshot_path
                )

            with tempfile.TemporaryDirectory(
                prefix=(
                    "hrm-rag-gold-"
                    + instance_id
                    .replace("/", "-")
                    + "-"
                )
            ) as temp_name:
                temp_root = Path(temp_name)
                repo_dir = (
                    temp_root / "repo"
                )
                patch_path = (
                    temp_root
                    / "gold.patch"
                )

                run(
                    [
                        "git",
                        "clone",
                        "--quiet",
                        "--no-hardlinks",
                        str(
                            snapshot_path.resolve()
                        ),
                        str(repo_dir),
                    ]
                )

                run(
                    [
                        "git",
                        "-C",
                        str(repo_dir),
                        "checkout",
                        "--quiet",
                        "--detach",
                        base_commit,
                    ]
                )

                actual_head = run(
                    [
                        "git",
                        "-C",
                        str(repo_dir),
                        "rev-parse",
                        "HEAD",
                    ]
                ).stdout.strip()

                actual_tree = run(
                    [
                        "git",
                        "-C",
                        str(repo_dir),
                        "rev-parse",
                        "HEAD^{tree}",
                    ]
                ).stdout.strip()

                if actual_head != base_commit:
                    raise RuntimeError(
                        "Snapshot checkout mismatch: "
                        f"{actual_head} != "
                        f"{base_commit}"
                    )

                patch_path.write_text(
                    patch,
                    encoding="utf-8",
                )

                apply_check = run(
                    [
                        "git",
                        "-C",
                        str(repo_dir),
                        "apply",
                        "--check",
                        "--whitespace=nowarn",
                        str(patch_path),
                    ],
                    check=False,
                )

                if apply_check.returncode != 0:
                    raise RuntimeError(
                        "git apply --check failed:\n"
                        + apply_check.stdout
                        + "\n"
                        + apply_check.stderr
                    )

                run(
                    [
                        "git",
                        "-C",
                        str(repo_dir),
                        "apply",
                        "--whitespace=nowarn",
                        str(patch_path),
                    ]
                )

                changed_files = [
                    line.strip()
                    for line in run(
                        [
                            "git",
                            "-C",
                            str(repo_dir),
                            "diff",
                            "--name-only",
                        ]
                    ).stdout.splitlines()
                    if line.strip()
                ]

                if not changed_files:
                    raise RuntimeError(
                        "Gold patch applied but "
                        "changed no files"
                    )

                result.update(
                    {
                        "status":
                            "success",
                        "base_commit":
                            base_commit,
                        "base_tree":
                            actual_tree,
                        "patch_sha256":
                            sha256_text(patch),
                        "git_apply_check":
                            True,
                        "git_apply":
                            True,
                        "changed_file_count":
                            len(changed_files),
                        "changed_files":
                            changed_files,
                    }
                )

                print(
                    "changed_files:",
                    changed_files,
                    flush=True,
                )
                print(
                    "status: success",
                    flush=True,
                )

        except Exception as exc:
            result.update(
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

            failures.append(
                instance_id
            )

            print(
                f"status: failed: {exc}",
                file=sys.stderr,
                flush=True,
            )

        results.append(result)

    RESULTS_PATH.write_text(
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
            "gold_local_apply_summary.v1",
        "created_at":
            datetime.now(
                timezone.utc
            ).isoformat(),
        "instance_count":
            len(results),
        "success_count":
            sum(
                result["status"]
                == "success"
                for result in results
            ),
        "failed_count":
            len(failures),
        "failed_instances":
            failures,
        "all_success":
            not failures,
        "results_path":
            str(RESULTS_PATH),
        "next_stage":
            "modal_gold_canary",
    }

    SUMMARY_PATH.write_text(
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
            "PILOT_GOLD_LOCAL_APPLY_FAILED",
            flush=True,
        )
        sys.exit(1)

    print(
        "PILOT_GOLD_LOCAL_APPLY_SUCCESS",
        flush=True,
    )


if __name__ == "__main__":
    main()
