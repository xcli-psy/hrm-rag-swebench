from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SAFE_MANIFEST = Path(
    "data/swebench_verified_retrieval_pilot/"
    "pilot_instances.safe.jsonl"
)

CONFIG_PATH = Path(
    "configs/retrieval/"
    "swebench_bm25_file_level.v1.json"
)

BM25_ROOT = Path(
    "artifacts/bm25_pilot"
)

SOURCE_RUN_ROOT = Path(
    "runs/retrieval_pilot_candidate_build"
)

REPOSITORY_ROOT = Path(
    "repos/retrieval_pilot"
)

OUTPUT_ROOT = Path(
    "runs/bm25_pilot_freeze"
)

SWE_BENCH_SNAPSHOT = Path(
    "runs/environment_snapshot/"
    "swebench_version.txt"
)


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


def sha256_text(text: str) -> str:
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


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
                f"{path}:{line_number} "
                "is not a JSON object"
            )

        records.append(value)

    return records


def load_first_jsonl(
    path: Path,
) -> dict[str, Any]:
    records = load_jsonl(path)

    if len(records) != 1:
        raise RuntimeError(
            f"Expected exactly one record in {path}, "
            f"found {len(records)}"
        )

    return records[0]


def count_jsonl(path: Path) -> int:
    return sum(
        1
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    )


def git_value(
    repo_dir: Path,
    revision: str,
) -> str:
    completed = subprocess.run(
        [
            "git",
            "-C",
            str(repo_dir),
            "rev-parse",
            revision,
        ],
        capture_output=True,
        text=True,
    )

    if completed.returncode != 0:
        raise RuntimeError(
            completed.stderr.strip()
            or completed.stdout.strip()
        )

    return completed.stdout.strip()


def parse_swebench_commit() -> str | None:
    if not SWE_BENCH_SNAPSHOT.is_file():
        return None

    text = SWE_BENCH_SNAPSHOT.read_text(
        encoding="utf-8"
    )

    match = re.search(
        r"(?m)^commit:\s*([0-9a-f]{40})\s*$",
        text,
    )

    if match:
        return match.group(1)

    return None


def main() -> None:
    required_files = [
        SAFE_MANIFEST,
        CONFIG_PATH,
    ]

    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(path)

    config = json.loads(
        CONFIG_PATH.read_text(
            encoding="utf-8"
        )
    )

    expected_config = {
        "retriever_name": "swebench_bm25",
        "query_field": "problem_statement",
        "document_encoding":
            "file_name_and_contents",
        "include_tests": False,
        "top_k": 20,
    }

    for field, expected in expected_config.items():
        actual = config.get(field)

        if actual != expected:
            raise RuntimeError(
                f"BM25 config mismatch for {field}: "
                f"{actual!r} != {expected!r}"
            )

    safe_records = load_jsonl(
        SAFE_MANIFEST
    )

    if len(safe_records) != 5:
        raise RuntimeError(
            "Expected 5 frozen pilot instances, "
            f"found {len(safe_records)}"
        )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    frozen_retrieval_root = (
        OUTPUT_ROOT / "retrieval"
    )

    frozen_retrieval_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []
    failures = []

    for safe_record in safe_records:
        instance_id = str(
            safe_record["instance_id"]
        )
        repo = str(
            safe_record["repo"]
        )
        base_commit = str(
            safe_record["base_commit"]
        )
        problem_statement = str(
            safe_record["problem_statement"]
        )

        documents_path = (
            BM25_ROOT
            / instance_id
            / "documents.jsonl"
        )

        retrieval_path = (
            SOURCE_RUN_ROOT
            / instance_id
            / "bm25_retrieval.jsonl"
        )

        repo_dir = (
            REPOSITORY_ROOT
            / instance_id
        )

        frozen_retrieval_path = (
            frozen_retrieval_root
            / f"{instance_id}.jsonl"
        )

        item: dict[str, Any] = {
            "schema_version":
                "bm25_artifact_freeze.v1",
            "instance_id":
                instance_id,
            "repo":
                repo,
            "base_commit":
                base_commit,
            "status":
                "running",
        }

        try:
            for path in [
                documents_path,
                retrieval_path,
            ]:
                if not path.is_file():
                    raise FileNotFoundError(path)

            if not repo_dir.is_dir():
                raise FileNotFoundError(repo_dir)

            retrieval = load_first_jsonl(
                retrieval_path
            )

            query_sha256 = sha256_text(
                problem_statement
            )

            checks = {
                "schema": (
                    retrieval.get(
                        "schema_version"
                    )
                    == "retrieval.v1"
                ),
                "instance_id": (
                    retrieval.get(
                        "instance_id"
                    )
                    == instance_id
                ),
                "repo": (
                    retrieval.get("repo")
                    == repo
                ),
                "base_commit": (
                    retrieval.get(
                        "base_commit"
                    )
                    == base_commit
                ),
                "query_field": (
                    retrieval.get(
                        "query_field"
                    )
                    == "problem_statement"
                ),
                "query_sha256": (
                    retrieval.get(
                        "query_sha256"
                    )
                    == query_sha256
                ),
                "retriever_name": (
                    retrieval.get(
                        "retriever_name"
                    )
                    == "swebench_bm25"
                ),
                "retriever_type": (
                    retrieval.get(
                        "retriever_type"
                    )
                    == "lexical"
                ),
                "top20_count": (
                    len(
                        retrieval.get(
                            "hits",
                            [],
                        )
                    )
                    == 20
                ),
                "head_matches": (
                    git_value(
                        repo_dir,
                        "HEAD",
                    )
                    == base_commit
                ),
            }

            failed_checks = [
                name
                for name, passed in checks.items()
                if not passed
            ]

            if failed_checks:
                raise RuntimeError(
                    "BM25 freeze validation failed: "
                    + ", ".join(failed_checks)
                )

            shutil.copyfile(
                retrieval_path,
                frozen_retrieval_path,
            )

            source_retrieval_sha256 = (
                sha256_file(
                    retrieval_path
                )
            )
            frozen_retrieval_sha256 = (
                sha256_file(
                    frozen_retrieval_path
                )
            )

            if (
                source_retrieval_sha256
                != frozen_retrieval_sha256
            ):
                raise RuntimeError(
                    "Frozen retrieval copy hash mismatch"
                )

            item.update(
                {
                    "status":
                        "success",
                    "base_tree":
                        git_value(
                            repo_dir,
                            "HEAD^{tree}",
                        ),
                    "repository_path":
                        str(repo_dir),
                    "documents_path":
                        str(documents_path),
                    "documents_count":
                        count_jsonl(
                            documents_path
                        ),
                    "documents_sha256":
                        sha256_file(
                            documents_path
                        ),
                    "source_retrieval_path":
                        str(retrieval_path),
                    "source_retrieval_sha256":
                        source_retrieval_sha256,
                    "frozen_retrieval_path":
                        str(
                            frozen_retrieval_path
                        ),
                    "frozen_retrieval_sha256":
                        frozen_retrieval_sha256,
                    "query_sha256":
                        query_sha256,
                    "top_k":
                        len(
                            retrieval["hits"]
                        ),
                    "selected_top20_paths": [
                        str(hit["path"])
                        for hit in retrieval[
                            "hits"
                        ]
                    ],
                    "validation":
                        checks,
                }
            )

        except Exception as exc:
            item["status"] = "failed"
            item["error"] = {
                "type":
                    type(exc).__name__,
                "message":
                    str(exc),
            }
            failures.append(instance_id)

        results.append(item)

    result_path = (
        OUTPUT_ROOT
        / "bm25_artifacts.jsonl"
    )

    result_path.write_text(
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
            "bm25_freeze_summary.v1",
        "created_at":
            utc_now(),
        "artifact_status":
            "frozen",
        "experiment_role":
            "formal_default_retriever",
        "config_path":
            str(CONFIG_PATH),
        "config_sha256":
            sha256_file(CONFIG_PATH),
        "safe_manifest_path":
            str(SAFE_MANIFEST),
        "safe_manifest_sha256":
            sha256_file(SAFE_MANIFEST),
        "swebench_snapshot_path": (
            str(SWE_BENCH_SNAPSHOT)
            if SWE_BENCH_SNAPSHOT.is_file()
            else None
        ),
        "swebench_snapshot_sha256": (
            sha256_file(
                SWE_BENCH_SNAPSHOT
            )
            if SWE_BENCH_SNAPSHOT.is_file()
            else None
        ),
        "swebench_commit":
            parse_swebench_commit(),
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
        "all_success":
            not failures,
        "result_manifest":
            str(result_path),
        "result_manifest_sha256":
            sha256_file(result_path),
        "next_stage":
            "freeze_shared_context",
    }

    summary_path = (
        OUTPUT_ROOT
        / "bm25_freeze.summary.json"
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

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        )
    )

    if failures:
        print(
            "BM25_PILOT_FREEZE_FAILED"
        )

        for instance_id in failures:
            print("-", instance_id)

        sys.exit(1)

    print(
        "BM25_PILOT_FREEZE_SUCCESS"
    )


if __name__ == "__main__":
    main()
