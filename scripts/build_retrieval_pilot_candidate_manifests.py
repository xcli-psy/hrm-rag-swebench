from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hrm_rag.retrievers.swebench_bm25 import (
    SwebenchBM25Retriever,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build frozen BM25 document corpora and "
            "CodeRankEmbed candidate manifests for the "
            "retrieval pilot."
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
        "--gold-manifest",
        type=Path,
        default=Path(
            "data/swebench_verified_retrieval_pilot/"
            "pilot_gold_files.eval_only.jsonl"
        ),
    )
    parser.add_argument(
        "--repository-manifest",
        type=Path,
        default=Path(
            "runs/retrieval_pilot_repository_preparation/"
            "repository_preparation.jsonl"
        ),
    )
    parser.add_argument(
        "--candidate-builder",
        type=Path,
        default=Path(
            "scripts/"
            "build_coderankembed_candidate_manifest.py"
        ),
    )
    parser.add_argument(
        "--bm25-root",
        type=Path,
        default=Path(
            "artifacts/bm25_pilot"
        ),
    )
    parser.add_argument(
        "--coderankembed-root",
        type=Path,
        default=Path(
            "artifacts/coderankembed_pilot"
        ),
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path(
            "runs/retrieval_pilot_candidate_build"
        ),
    )
    parser.add_argument(
        "--only-instance",
        action="append",
        default=[],
        help=(
            "Optional instance ID. Repeat to process "
            "multiple selected instances."
        ),
    )

    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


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

        record = json.loads(line)

        if not isinstance(record, dict):
            raise TypeError(
                f"{path}:{line_number} "
                "is not a JSON object"
            )

        records.append(record)

    return records


def sha256_file(
    path: Path,
) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def count_jsonl_rows(
    path: Path,
) -> int:
    return sum(
        1
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    )


def first_jsonl_record(
    path: Path,
) -> dict[str, Any]:
    for line in path.read_text(
        encoding="utf-8"
    ).splitlines():
        if line.strip():
            return json.loads(line)

    raise RuntimeError(
        f"No JSONL records found: {path}"
    )


def discover_builder_flags(
    builder_path: Path,
) -> dict[str, str]:
    completed = subprocess.run(
        [
            sys.executable,
            str(builder_path),
            "--help",
        ],
        capture_output=True,
        text=True,
    )

    if completed.returncode != 0:
        raise RuntimeError(
            "Could not inspect candidate builder help:\n"
            + completed.stderr
        )

    help_text = (
        completed.stdout
        + "\n"
        + completed.stderr
    )

    available_flags = set(
        re.findall(
            r"--[a-zA-Z0-9][a-zA-Z0-9-]*",
            help_text,
        )
    )

    def choose(
        field: str,
        candidates: list[str],
    ) -> str:
        for candidate in candidates:
            if candidate in available_flags:
                return candidate

        raise RuntimeError(
            f"Could not identify builder flag for "
            f"{field}. Tried {candidates}. "
            f"Available flags: "
            f"{sorted(available_flags)}"
        )

    return {
        "source_documents": choose(
            "source documents",
            [
                "--source-documents",
                "--documents-path",
                "--documents-jsonl",
                "--source-documents-path",
                "--input-documents",
                "--input",
            ],
        ),
        "repo_dir": choose(
            "repository directory",
            [
                "--repo-dir",
                "--repo-path",
                "--repository-dir",
            ],
        ),
        "output_dir": choose(
            "output directory",
            [
                "--output-dir",
                "--artifact-dir",
                "--output",
            ],
        ),
        "instance_id": choose(
            "instance ID",
            [
                "--instance-id",
            ],
        ),
        "repo_name": choose(
            "repository name",
            [
                "--repo-name",
                "--repo",
            ],
        ),
        "expected_base_commit": choose(
            "expected base commit",
            [
                "--expected-base-commit",
                "--base-commit",
            ],
        ),
        "expected_base_tree": choose(
            "expected base tree",
            [
                "--expected-base-tree",
                "--base-tree",
            ],
        ),
        "expected_count": choose(
            "expected candidate count",
            [
                "--expected-count",
                "--candidate-count",
            ],
        ),
        "gold_path": choose(
            "gold path",
            [
                "--gold-path",
            ],
        ),
    }


def validate_candidate_output(
    *,
    output_dir: Path,
    expected_instance_id: str,
    expected_repo: str,
    expected_base_commit: str,
    expected_count: int,
    expected_gold_path: str,
    source_documents_path: Path,
) -> dict[str, Any]:
    manifest_path = (
        output_dir
        / "candidate_manifest.jsonl"
    )
    meta_path = (
        output_dir
        / "candidate_manifest.meta.json"
    )

    if not manifest_path.is_file():
        raise FileNotFoundError(
            manifest_path
        )

    if not meta_path.is_file():
        raise FileNotFoundError(
            meta_path
        )

    actual_count = count_jsonl_rows(
        manifest_path
    )

    if actual_count != expected_count:
        raise RuntimeError(
            "Candidate manifest row count mismatch: "
            f"{actual_count} != {expected_count}"
        )

    meta = json.loads(
        meta_path.read_text(
            encoding="utf-8"
        )
    )

    checks = {
        "instance_id": (
            str(meta["instance_id"])
            == expected_instance_id
        ),
        "repo": (
            str(meta["repo"])
            == expected_repo
        ),
        "base_commit": (
            str(meta["base_commit"])
            == expected_base_commit
        ),
        "candidate_count": (
            int(meta["candidate_count"])
            == expected_count
        ),
        "source_documents_sha256": (
            str(
                meta[
                    "source_documents_sha256"
                ]
            )
            == sha256_file(
                source_documents_path
            )
        ),
        "candidate_manifest_sha256": (
            str(
                meta[
                    "candidate_manifest_sha256"
                ]
            )
            == sha256_file(
                manifest_path
            )
        ),
    }

    gold_meta = meta.get("gold", {})

    checks["gold_path"] = (
        str(gold_meta.get("path"))
        == expected_gold_path
    )
    checks["gold_match_count"] = (
        int(
            gold_meta.get(
                "match_count",
                0,
            )
        )
        == 1
    )

    failed_checks = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    if failed_checks:
        raise RuntimeError(
            "Candidate output validation failed: "
            + ", ".join(failed_checks)
        )

    first_row = first_jsonl_record(
        manifest_path
    )

    return {
        "manifest_path":
            str(manifest_path),
        "manifest_meta_path":
            str(meta_path),
        "candidate_count":
            actual_count,
        "candidate_manifest_sha256":
            sha256_file(manifest_path),
        "source_documents_sha256":
            sha256_file(
                source_documents_path
            ),
        "first_candidate_path":
            first_row.get("path"),
        "document_encoding":
            meta.get(
                "document_encoding"
            ),
        "path_order_sha256":
            meta.get(
                "path_order_sha256"
            ),
        "document_text_hash_sequence_sha256":
            meta.get(
                "document_text_hash_sequence_sha256"
            ),
        "gold_path":
            expected_gold_path,
        "gold_match_count":
            gold_meta.get(
                "match_count"
            ),
        "validation":
            meta.get("validation"),
    }


def main() -> None:
    args = parse_args()

    args.bm25_root.mkdir(
        parents=True,
        exist_ok=True,
    )
    args.coderankembed_root.mkdir(
        parents=True,
        exist_ok=True,
    )
    args.run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    safe_records = load_jsonl(
        args.safe_manifest
    )
    gold_records = load_jsonl(
        args.gold_manifest
    )
    repository_records = load_jsonl(
        args.repository_manifest
    )

    safe_by_id = {
        str(record["instance_id"]): record
        for record in safe_records
    }
    gold_by_id = {
        str(record["instance_id"]): record
        for record in gold_records
    }
    repository_by_id = {
        str(record["instance_id"]): record
        for record in repository_records
    }

    safe_ids = set(safe_by_id)

    if safe_ids != set(gold_by_id):
        raise RuntimeError(
            "Safe and gold instance sets differ"
        )

    if safe_ids != set(repository_by_id):
        raise RuntimeError(
            "Safe and repository instance sets differ"
        )

    selected_ids = (
        set(args.only_instance)
        if args.only_instance
        else safe_ids
    )

    unknown_ids = (
        selected_ids - safe_ids
    )

    if unknown_ids:
        raise ValueError(
            "Unknown instance IDs: "
            f"{sorted(unknown_ids)}"
        )

    builder_flags = (
        discover_builder_flags(
            args.candidate_builder
        )
    )

    print("===== BUILDER FLAGS =====")

    for name, flag in builder_flags.items():
        print(f"{name}: {flag}")

    print()

    results: list[dict[str, Any]] = []
    success_count = 0

    for instance_id in sorted(selected_ids):
        safe_record = safe_by_id[
            instance_id
        ]
        gold_record = gold_by_id[
            instance_id
        ]
        repository_record = (
            repository_by_id[
                instance_id
            ]
        )

        repo = str(
            safe_record["repo"]
        )
        base_commit = str(
            safe_record["base_commit"]
        )
        problem_statement = str(
            safe_record[
                "problem_statement"
            ]
        )

        gold_paths = gold_record.get(
            "gold_paths"
        )

        if not isinstance(
            gold_paths,
            list,
        ):
            raise TypeError(
                f"{instance_id}: "
                "gold_paths is not a list"
            )

        if len(gold_paths) != 1:
            raise RuntimeError(
                f"{instance_id}: current builder "
                "supports exactly one gold path, "
                f"found {len(gold_paths)}"
            )

        gold_path = str(
            gold_paths[0]
        )

        if (
            repository_record.get(
                "status"
            )
            != "ready"
        ):
            raise RuntimeError(
                f"{instance_id}: repository "
                "is not ready"
            )

        repo_dir = Path(
            repository_record[
                "target_dir"
            ]
        )

        base_tree_completed = subprocess.run(
            [
                "git",
                "-C",
                str(repo_dir),
                "rev-parse",
                "HEAD^{tree}",
            ],
            capture_output=True,
            text=True,
        )

        if base_tree_completed.returncode != 0:
            raise RuntimeError(
                f"{instance_id}: failed to resolve "
                "repository base tree: "
                f"{base_tree_completed.stderr.strip()}"
            )

        base_tree = (
            base_tree_completed.stdout.strip()
        )

        if not re.fullmatch(
            r"[0-9a-f]{40}",
            base_tree,
        ):
            raise RuntimeError(
                f"{instance_id}: invalid Git tree SHA: "
                f"{base_tree!r}"
            )

        bm25_output_path = (
            args.run_dir
            / instance_id
            / "bm25_retrieval.jsonl"
        )

        bm25_output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        item: dict[str, Any] = {
            "schema_version":
                "retrieval_pilot_candidate_build.v1",
            "created_at": utc_now(),
            "instance_id":
                instance_id,
            "repo":
                repo,
            "base_commit":
                base_commit,
            "base_tree":
                base_tree,
            "repo_dir":
                str(repo_dir),
            "gold_audit_role":
                "evaluation_only_presence_check",
            "gold_path":
                gold_path,
            "status":
                "running",
            "error":
                None,
        }

        print(
            "=" * 80
        )
        print(
            "instance_id:",
            instance_id,
        )
        print("repo:", repo)
        print(
            "base_commit:",
            base_commit,
        )
        print(
            "base_tree:",
            base_tree,
        )
        print("repo_dir:", repo_dir)
        print(
            "gold_path:",
            gold_path,
        )

        try:
            retriever = (
                SwebenchBM25Retriever(
                    work_root=(
                        args.bm25_root
                    ),
                    encoding_style=(
                        "file_name_and_contents"
                    ),
                    top_k=20,
                )
            )

            retrieval_result = (
                retriever.retrieve(
                    instance={
                        "instance_id":
                            instance_id,
                        "repo":
                            repo,
                        "base_commit":
                            base_commit,
                        "problem_statement":
                            problem_statement,
                    },
                    repo_dir=repo_dir,
                )
            )

            bm25_output_path.write_text(
                json.dumps(
                    retrieval_result.to_dict(),
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            documents_path = (
                args.bm25_root
                / instance_id
                / "documents.jsonl"
            )

            if not documents_path.is_file():
                raise FileNotFoundError(
                    "BM25 documents.jsonl "
                    "was not created at "
                    f"{documents_path}"
                )

            candidate_count = (
                count_jsonl_rows(
                    documents_path
                )
            )

            if candidate_count <= 0:
                raise RuntimeError(
                    "Candidate count must be "
                    "positive"
                )

            coderank_output_dir = (
                args.coderankembed_root
                / instance_id
            )

            coderank_output_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            builder_log_path = (
                args.run_dir
                / instance_id
                / "candidate_builder.log"
            )

            command = [
                sys.executable,
                str(
                    args.candidate_builder
                ),
                builder_flags[
                    "source_documents"
                ],
                str(documents_path),
                builder_flags[
                    "repo_dir"
                ],
                str(repo_dir),
                builder_flags[
                    "output_dir"
                ],
                str(
                    coderank_output_dir
                ),
                builder_flags[
                    "instance_id"
                ],
                instance_id,
                builder_flags[
                    "repo_name"
                ],
                repo,
                builder_flags[
                    "expected_base_commit"
                ],
                base_commit,
                builder_flags[
                    "expected_base_tree"
                ],
                base_tree,
                builder_flags[
                    "expected_count"
                ],
                str(candidate_count),
                builder_flags[
                    "gold_path"
                ],
                gold_path,
            ]

            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
            )

            builder_log_path.write_text(
                "$ "
                + " ".join(command)
                + "\n\n===== STDOUT =====\n"
                + completed.stdout
                + "\n===== STDERR =====\n"
                + completed.stderr,
                encoding="utf-8",
            )

            if completed.returncode != 0:
                raise RuntimeError(
                    "Candidate builder failed "
                    f"with exit code "
                    f"{completed.returncode}. "
                    f"See {builder_log_path}"
                )

            validation = (
                validate_candidate_output(
                    output_dir=(
                        coderank_output_dir
                    ),
                    expected_instance_id=(
                        instance_id
                    ),
                    expected_repo=repo,
                    expected_base_commit=(
                        base_commit
                    ),
                    expected_count=(
                        candidate_count
                    ),
                    expected_gold_path=(
                        gold_path
                    ),
                    source_documents_path=(
                        documents_path
                    ),
                )
            )

            item.update(
                {
                    "status":
                        "success",
                    "candidate_count":
                        candidate_count,
                    "bm25_documents_path":
                        str(
                            documents_path
                        ),
                    "bm25_documents_sha256":
                        sha256_file(
                            documents_path
                        ),
                    "bm25_retrieval_path":
                        str(
                            bm25_output_path
                        ),
                    "bm25_top20_count":
                        len(
                            retrieval_result.hits
                        ),
                    "coderankembed_output_dir":
                        str(
                            coderank_output_dir
                        ),
                    "candidate_builder_log":
                        str(
                            builder_log_path
                        ),
                    "candidate_validation":
                        validation,
                }
            )

            success_count += 1

            print(
                "candidate_count:",
                candidate_count,
            )
            print(
                "documents_sha256:",
                item[
                    "bm25_documents_sha256"
                ],
            )
            print(
                "candidate_manifest_sha256:",
                validation[
                    "candidate_manifest_sha256"
                ],
            )
            print(
                "gold_match_count:",
                validation[
                    "gold_match_count"
                ],
            )
            print("status: success")

        except Exception as exc:
            item["status"] = "failed"
            item["error"] = {
                "type":
                    type(exc).__name__,
                "message":
                    str(exc),
            }

            print("status: failed")
            print(
                "error:",
                type(exc).__name__,
                str(exc),
            )

        results.append(item)
        print()

    manifest_path = (
        args.run_dir
        / "candidate_build.jsonl"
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
            "retrieval_pilot_candidate_build_summary.v1",
        "created_at":
            utc_now(),
        "safe_manifest":
            str(args.safe_manifest),
        "safe_manifest_sha256":
            sha256_file(
                args.safe_manifest
            ),
        "gold_manifest":
            str(args.gold_manifest),
        "gold_manifest_sha256":
            sha256_file(
                args.gold_manifest
            ),
        "repository_manifest":
            str(
                args.repository_manifest
            ),
        "repository_manifest_sha256":
            sha256_file(
                args.repository_manifest
            ),
        "candidate_builder":
            str(
                args.candidate_builder
            ),
        "candidate_builder_sha256":
            sha256_file(
                args.candidate_builder
            ),
        "instance_count":
            len(results),
        "success_count":
            success_count,
        "failed_count":
            len(results)
            - success_count,
        "all_success":
            success_count
            == len(results),
        "bm25_root":
            str(args.bm25_root),
        "coderankembed_root":
            str(
                args.coderankembed_root
            ),
        "result_manifest":
            str(manifest_path),
        "instances": [
            {
                "instance_id":
                    item["instance_id"],
                "status":
                    item["status"],
                "candidate_count":
                    item.get(
                        "candidate_count"
                    ),
                "bm25_documents_path":
                    item.get(
                        "bm25_documents_path"
                    ),
                "coderankembed_output_dir":
                    item.get(
                        "coderankembed_output_dir"
                    ),
            }
            for item in results
        ],
    }

    summary_path = (
        args.run_dir
        / "candidate_build.summary.json"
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
        "=" * 80
    )
    print(
        "===== PILOT CANDIDATE BUILD SUMMARY ====="
    )
    print(
        "instance_count:",
        len(results),
    )
    print(
        "success_count:",
        success_count,
    )
    print(
        "failed_count:",
        len(results)
        - success_count,
    )
    print(
        "all_success:",
        summary["all_success"],
    )
    print(
        "manifest:",
        manifest_path,
    )
    print(
        "summary:",
        summary_path,
    )

    if not summary["all_success"]:
        print(
            "RETRIEVAL_PILOT_CANDIDATE_BUILD_INCOMPLETE"
        )
        sys.exit(1)

    print(
        "RETRIEVAL_PILOT_CANDIDATE_BUILD_SUCCESS"
    )


if __name__ == "__main__":
    main()
