from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "coderankembed_candidate_manifest.v1"
CANDIDATE_SCHEMA_VERSION = "coderankembed_candidate.v1"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def run_git(repo_dir: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def relative_or_absolute(path: Path, root: Path) -> str:
    path = path.resolve()
    root = root.resolve()

    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def looks_like_test(path: str) -> bool:
    lower = path.lower()
    parts = lower.split("/")
    filename = parts[-1]

    return (
        "test" in parts
        or "tests" in parts
        or filename.startswith("test_")
        or filename.endswith("_test.py")
        or filename.endswith("_tests.py")
    )


def write_jsonl_atomic(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    temp_path = path.with_suffix(path.suffix + ".tmp")

    with temp_path.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as handle:
        for row in rows:
            line = json.dumps(
                row,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            handle.write(line)
            handle.write("\n")

    temp_path.replace(path)


def write_json_atomic(
    path: Path,
    payload: dict[str, Any],
) -> None:
    temp_path = path.with_suffix(path.suffix + ".tmp")

    temp_path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    temp_path.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze the exact BM25 document corpus as the "
            "CodeRankEmbed candidate manifest."
        )
    )

    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
    )
    parser.add_argument(
        "--documents-jsonl",
        type=Path,
        default=Path(
            "artifacts/bm25_smoke/"
            "sympy__sympy-20590/"
            "documents.jsonl"
        ),
    )
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=Path("repos/sympy__sympy"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "artifacts/coderankembed_smoke"
        ),
    )
    parser.add_argument(
        "--instance-id",
        default="sympy__sympy-20590",
    )
    parser.add_argument(
        "--repo-name",
        default="sympy/sympy",
    )
    parser.add_argument(
        "--expected-base-commit",
        default=(
            "cffd4e0f86fefd4802349a9f9b19ed70934ea354"
        ),
    )
    parser.add_argument(
        "--expected-base-tree",
        default=(
            "7d23c0279ecd62722b2c0d71d6596bbd9eabdd32"
        ),
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        default=823,
    )
    parser.add_argument(
        "--gold-path",
        default="sympy/core/_print_helpers.py",
    )
    parser.add_argument(
        "--document-encoding",
        default="file_name_and_contents",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    project_root = args.project_root.resolve()

    documents_path = (
        args.documents_jsonl
        if args.documents_jsonl.is_absolute()
        else project_root / args.documents_jsonl
    ).resolve()

    repo_dir = (
        args.repo_dir
        if args.repo_dir.is_absolute()
        else project_root / args.repo_dir
    ).resolve()

    output_dir = (
        args.output_dir
        if args.output_dir.is_absolute()
        else project_root / args.output_dir
    ).resolve()

    manifest_path = (
        output_dir / "candidate_manifest.jsonl"
    )
    metadata_path = (
        output_dir / "candidate_manifest.meta.json"
    )

    if not documents_path.is_file():
        raise FileNotFoundError(
            f"Missing BM25 documents file: {documents_path}"
        )

    if not repo_dir.is_dir():
        raise FileNotFoundError(
            f"Missing repository: {repo_dir}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    base_commit = run_git(
        repo_dir,
        "rev-parse",
        "HEAD",
    )

    base_tree = run_git(
        repo_dir,
        "rev-parse",
        "HEAD^{tree}",
    )

    status_output = run_git(
        repo_dir,
        "status",
        "--porcelain",
    )

    if base_commit != args.expected_base_commit:
        raise RuntimeError(
            "Repository HEAD mismatch:\n"
            f"expected={args.expected_base_commit}\n"
            f"actual={base_commit}"
        )

    if base_tree != args.expected_base_tree:
        raise RuntimeError(
            "Repository tree mismatch:\n"
            f"expected={args.expected_base_tree}\n"
            f"actual={base_tree}"
        )

    if status_output:
        raise RuntimeError(
            "Repository working tree is not clean:\n"
            f"{status_output}"
        )

    tracked_raw = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo_dir),
            "ls-files",
            "-z",
        ]
    )

    tracked_paths = {
        item.decode("utf-8")
        for item in tracked_raw.split(b"\0")
        if item
    }

    source_bytes = documents_path.read_bytes()
    source_documents_sha256 = sha256_bytes(
        source_bytes
    )

    source_rows: list[dict[str, Any]] = []

    with documents_path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        for line_number, line in enumerate(
            handle,
            start=1,
        ):
            if not line.strip():
                continue

            row = json.loads(line)

            if not isinstance(row, dict):
                raise TypeError(
                    f"Line {line_number} is not a JSON object"
                )

            if set(row.keys()) != {"id", "contents"}:
                raise ValueError(
                    f"Unexpected keys at line {line_number}: "
                    f"{sorted(row.keys())}"
                )

            if not isinstance(row["id"], str):
                raise TypeError(
                    f"'id' is not a string at line "
                    f"{line_number}"
                )

            if not isinstance(row["contents"], str):
                raise TypeError(
                    f"'contents' is not a string at line "
                    f"{line_number}"
                )

            source_rows.append(row)

    if len(source_rows) != args.expected_count:
        raise RuntimeError(
            "Candidate count mismatch:\n"
            f"expected={args.expected_count}\n"
            f"actual={len(source_rows)}"
        )

    candidate_paths = [
        row["id"]
        for row in source_rows
    ]

    if len(set(candidate_paths)) != len(
        candidate_paths
    ):
        duplicates = sorted(
            {
                path
                for path in candidate_paths
                if candidate_paths.count(path) > 1
            }
        )

        raise RuntimeError(
            f"Duplicate candidate paths: {duplicates[:20]}"
        )

    untracked_paths = [
        path
        for path in candidate_paths
        if path not in tracked_paths
    ]

    if untracked_paths:
        raise RuntimeError(
            "Candidate paths not tracked by Git:\n"
            + "\n".join(untracked_paths[:20])
        )

    test_like_paths = [
        path
        for path in candidate_paths
        if looks_like_test(path)
    ]

    if test_like_paths:
        raise RuntimeError(
            "Test-like files unexpectedly present:\n"
            + "\n".join(test_like_paths[:20])
        )

    gold_indices = [
        index
        for index, path in enumerate(
            candidate_paths
        )
        if path == args.gold_path
    ]

    if len(gold_indices) != 1:
        raise RuntimeError(
            "Gold path must occur exactly once:\n"
            f"path={args.gold_path}\n"
            f"matches={gold_indices}"
        )

    candidate_rows: list[dict[str, Any]] = []
    document_text_hashes: list[str] = []
    file_content_hashes: list[str] = []

    for index, row in enumerate(source_rows):
        document_id = row["id"]
        document_text = row["contents"]

        source_file = repo_dir / document_id

        if not source_file.is_file():
            raise FileNotFoundError(
                f"Candidate file is missing: {source_file}"
            )

        try:
            with source_file.open(
                "r",
                encoding="utf-8",
            ) as handle:
                file_content = handle.read()
        except UnicodeDecodeError as exc:
            raise UnicodeDecodeError(
                exc.encoding,
                exc.object,
                exc.start,
                exc.end,
                (
                    f"Candidate is not valid UTF-8: "
                    f"{document_id}"
                ),
            ) from exc

        expected_document_text = (
            document_id
            + "\n"
            + file_content
        )

        if document_text != expected_document_text:
            raise RuntimeError(
                "Document encoding mismatch:\n"
                f"document_index={index}\n"
                f"path={document_id}\n"
                "Expected exact encoding:\n"
                "relative_path + '\\n' + file_contents"
            )

        document_text_sha256 = sha256_text(
            document_text
        )
        file_content_sha256 = sha256_text(
            file_content
        )

        document_text_hashes.append(
            document_text_sha256
        )
        file_content_hashes.append(
            file_content_sha256
        )

        candidate_rows.append(
            {
                "schema_version":
                    CANDIDATE_SCHEMA_VERSION,
                "document_index": index,
                "source_jsonl_line_number": index + 1,
                "document_id": document_id,
                "path": document_id,
                "kind": "file",
                "document_encoding":
                    args.document_encoding,
                "document_text_sha256":
                    document_text_sha256,
                "document_text_chars":
                    len(document_text),
                "document_text_bytes":
                    len(document_text.encode("utf-8")),
                "file_content_sha256":
                    file_content_sha256,
                "file_content_chars":
                    len(file_content),
                "file_content_bytes":
                    len(file_content.encode("utf-8")),
            }
        )

    write_jsonl_atomic(
        manifest_path,
        candidate_rows,
    )

    manifest_bytes = manifest_path.read_bytes()
    manifest_sha256 = sha256_bytes(
        manifest_bytes
    )

    path_order_payload = (
        "\n".join(candidate_paths)
        + "\n"
    )

    document_hash_sequence_payload = (
        "\n".join(document_text_hashes)
        + "\n"
    )

    file_hash_sequence_payload = (
        "\n".join(file_content_hashes)
        + "\n"
    )

    metadata: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "artifact_status": "frozen_candidate_corpus",
        "instance_id": args.instance_id,
        "repo": args.repo_name,
        "repo_path": relative_or_absolute(
            repo_dir,
            project_root,
        ),
        "base_commit": base_commit,
        "base_tree": base_tree,
        "repository_working_tree_clean": True,
        "source_documents_path": relative_or_absolute(
            documents_path,
            project_root,
        ),
        "source_documents_sha256":
            source_documents_sha256,
        "candidate_manifest_path":
            relative_or_absolute(
                manifest_path,
                project_root,
            ),
        "candidate_manifest_sha256":
            manifest_sha256,
        "candidate_schema_version":
            CANDIDATE_SCHEMA_VERSION,
        "document_encoding":
            args.document_encoding,
        "document_encoding_definition": (
            "relative_path + '\\n' + file_contents"
        ),
        "include_tests": False,
        "candidate_count": len(candidate_rows),
        "expected_candidate_count":
            args.expected_count,
        "unique_path_count":
            len(set(candidate_paths)),
        "duplicate_path_count": (
            len(candidate_paths)
            - len(set(candidate_paths))
        ),
        "untracked_candidate_count":
            len(untracked_paths),
        "test_like_candidate_count":
            len(test_like_paths),
        "paths_are_lexicographically_sorted": (
            candidate_paths
            == sorted(candidate_paths)
        ),
        "path_order_sha256": sha256_text(
            path_order_payload
        ),
        "document_text_hash_sequence_sha256":
            sha256_text(
                document_hash_sequence_payload
            ),
        "file_content_hash_sequence_sha256":
            sha256_text(
                file_hash_sequence_payload
            ),
        "gold": {
            "path": args.gold_path,
            "match_count": len(gold_indices),
            "document_index_zero_based":
                gold_indices[0],
            "source_jsonl_line_number":
                gold_indices[0] + 1,
            "document_text_sha256":
                document_text_hashes[
                    gold_indices[0]
                ],
            "file_content_sha256":
                file_content_hashes[
                    gold_indices[0]
                ],
        },
        "validation": {
            "source_rows_have_exact_keys": True,
            "candidate_count_matches_expected": True,
            "all_paths_unique": True,
            "all_paths_git_tracked": True,
            "test_files_excluded": True,
            "gold_present_exactly_once": True,
            "all_document_text_matches_repository":
                True,
            "candidate_order_preserved_from_source":
                True,
        },
        "fair_comparison_contract": {
            "bm25_source_corpus":
                relative_or_absolute(
                    documents_path,
                    project_root,
                ),
            "coderankembed_uses_same_candidate_order":
                True,
            "coderankembed_uses_same_document_text":
                True,
            "only_scoring_function_may_differ":
                True,
        },
    }

    write_json_atomic(
        metadata_path,
        metadata,
    )

    print("MANIFEST_BUILD_SUCCESS")
    print(
        "candidate_count:",
        len(candidate_rows),
    )
    print(
        "gold_document_index_zero_based:",
        gold_indices[0],
    )
    print(
        "gold_source_jsonl_line_number:",
        gold_indices[0] + 1,
    )
    print(
        "source_documents_sha256:",
        source_documents_sha256,
    )
    print(
        "candidate_manifest_sha256:",
        manifest_sha256,
    )
    print(
        "path_order_sha256:",
        metadata["path_order_sha256"],
    )
    print(
        "document_text_hash_sequence_sha256:",
        metadata[
            "document_text_hash_sequence_sha256"
        ],
    )
    print(
        "manifest_path:",
        relative_or_absolute(
            manifest_path,
            project_root,
        ),
    )
    print(
        "metadata_path:",
        relative_or_absolute(
            metadata_path,
            project_root,
        ),
    )

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(
            f"MANIFEST_BUILD_FAILED: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        raise
