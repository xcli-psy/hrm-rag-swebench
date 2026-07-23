from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets import load_dataset


DATASET_ID = "princeton-nlp/SWE-bench_Verified"
DATASET_SPLIT = "test"

SAFE_MANIFEST = Path(
    "data/swebench_verified_retrieval_pilot/"
    "pilot_instances.safe.jsonl"
)

SNAPSHOT_REGISTRY = Path(
    "runs/snapshot_registry/"
    "snapshot_registry.jsonl"
)

OUTPUT_DIR = Path(
    "runs/evaluator_gold_canary"
)

GOLD_INSTANCES_PATH = (
    OUTPUT_DIR
    / "gold_instances.eval_only.jsonl"
)

GOLD_PREDICTIONS_PATH = (
    OUTPUT_DIR
    / "gold_predictions.jsonl"
)

GOLD_MANIFEST_PATH = (
    OUTPUT_DIR
    / "gold_canary_manifest.jsonl"
)

SUMMARY_PATH = (
    OUTPUT_DIR
    / "gold_materialization.summary.json"
)


def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_text(value: str) -> str:
    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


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


def write_jsonl(
    path: Path,
    records: list[dict[str, Any]],
) -> None:
    path.write_text(
        "".join(
            json.dumps(
                record,
                ensure_ascii=False,
            )
            + "\n"
            for record in records
        ),
        encoding="utf-8",
    )


def main() -> None:
    os.environ.setdefault(
        "HF_DATASETS_OFFLINE",
        "1",
    )

    for path in [
        SAFE_MANIFEST,
        SNAPSHOT_REGISTRY,
    ]:
        if not path.is_file():
            raise FileNotFoundError(path)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    safe_records = load_jsonl(
        SAFE_MANIFEST
    )

    snapshot_records = load_jsonl(
        SNAPSHOT_REGISTRY
    )

    if len(safe_records) != 5:
        raise RuntimeError(
            "Expected 5 safe pilot records, "
            f"found {len(safe_records)}"
        )

    snapshot_by_id = {
        str(record["instance_id"]):
            record
        for record in snapshot_records
    }

    print(
        "Loading cached canonical dataset:",
        DATASET_ID,
        DATASET_SPLIT,
        flush=True,
    )

    dataset = load_dataset(
        DATASET_ID,
        split=DATASET_SPLIT,
    )

    pilot_ids = {
        str(record["instance_id"])
        for record in safe_records
    }

    canonical_by_id: dict[
        str,
        dict[str, Any],
    ] = {}

    for row in dataset:
        instance_id = str(
            row["instance_id"]
        )

        if instance_id in pilot_ids:
            canonical_by_id[
                instance_id
            ] = dict(row)

    missing_ids = sorted(
        pilot_ids
        - set(canonical_by_id)
    )

    if missing_ids:
        raise RuntimeError(
            "Canonical dataset is missing pilot IDs: "
            + ", ".join(missing_ids)
        )

    gold_instances = []
    gold_predictions = []
    gold_manifest = []
    failures = []

    for safe_record in safe_records:
        instance_id = str(
            safe_record["instance_id"]
        )

        canonical = canonical_by_id[
            instance_id
        ]

        snapshot = snapshot_by_id.get(
            instance_id
        )

        item: dict[str, Any] = {
            "schema_version":
                "gold_canary_input.v1",
            "instance_id":
                instance_id,
            "status":
                "running",
        }

        try:
            if snapshot is None:
                raise RuntimeError(
                    "Snapshot registry record missing"
                )

            if (
                snapshot.get("status")
                != "success"
            ):
                raise RuntimeError(
                    "Snapshot registry status "
                    "is not success"
                )

            expected_repo = str(
                safe_record["repo"]
            )
            expected_commit = str(
                safe_record["base_commit"]
            )

            actual_repo = str(
                canonical["repo"]
            )
            actual_commit = str(
                canonical["base_commit"]
            )

            if actual_repo != expected_repo:
                raise RuntimeError(
                    "Canonical repo mismatch: "
                    f"{actual_repo} != "
                    f"{expected_repo}"
                )

            if (
                actual_commit
                != expected_commit
            ):
                raise RuntimeError(
                    "Canonical base_commit mismatch: "
                    f"{actual_commit} != "
                    f"{expected_commit}"
                )

            patch = canonical.get(
                "patch"
            )

            test_patch = canonical.get(
                "test_patch",
                "",
            )

            if not isinstance(
                patch,
                str,
            ) or not patch.strip():
                raise RuntimeError(
                    "Canonical gold patch is empty"
                )

            if not isinstance(
                test_patch,
                str,
            ):
                raise TypeError(
                    "Canonical test_patch "
                    "is not a string"
                )

            # Keep the canonical SWE-bench row unchanged
            # in an evaluation-only artifact.
            gold_instances.append(
                canonical
            )

            gold_predictions.append(
                {
                    "instance_id":
                        instance_id,
                    "model_name_or_path":
                        "official_gold_canary",
                    "model_patch":
                        patch,
                }
            )

            item.update(
                {
                    "status":
                        "success",
                    "repo":
                        actual_repo,
                    "base_commit":
                        actual_commit,
                    "base_tree":
                        snapshot.get(
                            "snapshot_tree"
                        ),
                    "snapshot_path":
                        snapshot.get(
                            "snapshot_path"
                        ),
                    "patch_length_chars":
                        len(patch),
                    "patch_sha256":
                        sha256_text(patch),
                    "test_patch_length_chars":
                        len(test_patch),
                    "test_patch_sha256":
                        sha256_text(
                            test_patch
                        ),
                    "fail_to_pass_count":
                        len(
                            canonical.get(
                                "FAIL_TO_PASS",
                                [],
                            )
                            or []
                        ),
                    "pass_to_pass_count":
                        len(
                            canonical.get(
                                "PASS_TO_PASS",
                                [],
                            )
                            or []
                        ),
                    "prediction_model_name":
                        "official_gold_canary",
                }
            )

        except Exception as exc:
            item.update(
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

        gold_manifest.append(item)

    write_jsonl(
        GOLD_INSTANCES_PATH,
        gold_instances,
    )

    write_jsonl(
        GOLD_PREDICTIONS_PATH,
        gold_predictions,
    )

    write_jsonl(
        GOLD_MANIFEST_PATH,
        gold_manifest,
    )

    summary = {
        "schema_version":
            "gold_materialization_summary.v1",
        "created_at":
            utc_now(),
        "dataset_id":
            DATASET_ID,
        "dataset_split":
            DATASET_SPLIT,
        "dataset_fingerprint":
            getattr(
                dataset,
                "_fingerprint",
                None,
            ),
        "offline_mode":
            os.environ.get(
                "HF_DATASETS_OFFLINE"
            ),
        "safe_manifest_path":
            str(SAFE_MANIFEST),
        "safe_manifest_sha256":
            sha256_file(
                SAFE_MANIFEST
            ),
        "snapshot_registry_path":
            str(SNAPSHOT_REGISTRY),
        "snapshot_registry_sha256":
            sha256_file(
                SNAPSHOT_REGISTRY
            ),
        "gold_instances_path":
            str(GOLD_INSTANCES_PATH),
        "gold_instances_sha256":
            sha256_file(
                GOLD_INSTANCES_PATH
            ),
        "gold_predictions_path":
            str(
                GOLD_PREDICTIONS_PATH
            ),
        "gold_predictions_sha256":
            sha256_file(
                GOLD_PREDICTIONS_PATH
            ),
        "gold_manifest_path":
            str(GOLD_MANIFEST_PATH),
        "gold_manifest_sha256":
            sha256_file(
                GOLD_MANIFEST_PATH
            ),
        "instance_count":
            len(gold_manifest),
        "success_count":
            sum(
                item["status"]
                == "success"
                for item in gold_manifest
            ),
        "failed_count":
            len(failures),
        "failed_instances":
            failures,
        "all_success":
            not failures
            and len(gold_instances) == 5
            and len(gold_predictions) == 5,
        "next_stage":
            "local_gold_patch_apply_check",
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

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )

    if not summary["all_success"]:
        print(
            "PILOT_GOLD_MATERIALIZATION_FAILED",
            flush=True,
        )
        sys.exit(1)

    print(
        "PILOT_GOLD_MATERIALIZATION_SUCCESS",
        flush=True,
    )


if __name__ == "__main__":
    main()
