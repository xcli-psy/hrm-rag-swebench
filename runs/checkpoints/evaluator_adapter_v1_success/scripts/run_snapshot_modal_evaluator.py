from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path
from typing import Any

import modal


IS_LOCAL = modal.is_local()

if IS_LOCAL:
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    SWEBENCH_ROOT = PROJECT_ROOT / "third_party" / "SWE-bench"

    if str(SWEBENCH_ROOT) not in sys.path:
        sys.path.insert(0, str(SWEBENCH_ROOT))

    from swebench.harness.constants import (
        KEY_INSTANCE_ID,
        KEY_MODEL,
        KEY_PREDICTION,
    )
    from swebench.harness.grading import get_eval_report
    from swebench.harness.test_spec.test_spec import make_test_spec
    from swebench.harness.utils import (
        get_predictions_from_file,
        load_swebench_dataset,
    )
else:
    # These paths are not accessed by the remote function.
    PROJECT_ROOT = Path('/root')
    SWEBENCH_ROOT = Path('/root/SWE-bench')

DATASET_NAME = "SWE-bench/SWE-bench_Verified"
SPLIT = "test"
INSTANCE_ID = "sympy__sympy-20590"

BASE_COMMIT = (
    "cffd4e0f86fefd4802349a9f9b19ed70934ea354"
)
EXPECTED_TREE = (
    "7d23c0279ecd62722b2c0d71d6596bbd9eabdd32"
)

VOLUME_NAME = "hrm-rag-swebench-assets"
REMOTE_PREFIX = (
    "sympy__sympy-20590/"
    "cffd4e0f86fefd4802349a9f9b19ed70934ea354"
)

INPUT_DIR = (
    PROJECT_ROOT / "runs" / "snapshot_modal_integration_inputs"
)
SNAPSHOT_DIR = (
    PROJECT_ROOT
    / "runs"
    / "offline_snapshot_probe_sympy_20590"
)

ENV_SCRIPT = INPUT_DIR / "setup_env_modal_snapshot.sh"

RUN_ID = "gold-modal-snapshot-evaluator"
RUN_DIR = PROJECT_ROOT / "runs" / RUN_ID

app = modal.App("hrm-rag-snapshot-evaluator")
volume = modal.Volume.from_name(VOLUME_NAME)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


if IS_LOCAL:
    if not ENV_SCRIPT.is_file():
        raise FileNotFoundError(ENV_SCRIPT)


    image = (
        modal.Image.from_registry(
            "ubuntu:22.04",
            add_python="3.11",
        )
        .run_commands("apt update")
        .env(
            {
                "DEBIAN_FRONTEND": "noninteractive",
                "TZ": "Etc/UTC",
            }
        )
        .apt_install(
            "wget",
            "git",
            "patch",
            "build-essential",
            "libffi-dev",
            "libtiff-dev",
            "jq",
            "curl",
            "locales",
            "locales-all",
            "tzdata",
        )
        .run_commands(
            (
                "wget "
                "'https://repo.anaconda.com/miniconda/"
                "Miniconda3-py311_23.11.0-2-Linux-x86_64.sh' "
                "-O /root/miniconda.sh"
            ),
            (
                "bash /root/miniconda.sh "
                "-b -p /opt/miniconda3"
            ),
            (
                "echo "
                "'export PATH=/opt/miniconda3/bin:$PATH' "
                ">> /root/.bashrc"
            ),
            "/opt/miniconda3/bin/conda init --all",
            (
                "/opt/miniconda3/bin/conda config "
                "--append channels conda-forge"
            ),
        )
        .add_local_file(
            str(ENV_SCRIPT),
            "/root/setup_env.sh",
            copy=True,
        )
        .run_commands(
            "chmod +x /root/setup_env.sh",
            (
                "/bin/bash -c "
                "'source /root/.bashrc && "
                "/root/setup_env.sh'"
            ),
            (
                "echo "
                "'source /opt/miniconda3/etc/profile.d/conda.sh "
                "&& conda activate testbed' "
                ">> /root/.bashrc"
            ),
        )
    )
else:
    # The deployed function already has the image built by
    # the local Modal client. Avoid reading AutoDL paths while
    # the module is imported inside the remote worker.
    image = modal.Image.debian_slim()

def run_command(
    command: list[str],
    *,
    cwd: Path | None = None,
    timeout: int | None = None,
    check: bool = False,
) -> dict[str, Any]:
    started = time.perf_counter()

    try:
        process = subprocess.run(
            command,
            cwd=str(cwd) if cwd else None,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )

        result = {
            "command": command,
            "cwd": str(cwd) if cwd else None,
            "returncode": process.returncode,
            "output": process.stdout,
            "duration_seconds": (
                time.perf_counter() - started
            ),
            "timed_out": False,
        }

    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""

        if isinstance(output, bytes):
            output = output.decode(
                "utf-8",
                errors="replace",
            )

        result = {
            "command": command,
            "cwd": str(cwd) if cwd else None,
            "returncode": None,
            "output": output,
            "duration_seconds": (
                time.perf_counter() - started
            ),
            "timed_out": True,
        }

    if check and (
        result["timed_out"]
        or result["returncode"] != 0
    ):
        raise RuntimeError(
            json.dumps(
                result,
                indent=2,
                ensure_ascii=False,
            )
        )

    return result


def run_git(
    repo: Path,
    *args: str,
    check: bool = True,
) -> dict[str, Any]:
    return run_command(
        ["git", "-C", str(repo), *args],
        check=check,
    )


@app.function(
    image=image,
    volumes={"/assets": volume},
    cpu=4.0,
    memory=8192,
    timeout=7200,
)
def run_remote_gold(
    prediction_patch: str,
    repo_tail_script: str,
    eval_script: str,
    expected_assets: dict[str, dict[str, Any]],
    test_timeout: int,
) -> dict[str, Any]:
    log_entries: list[dict[str, Any]] = []

    try:
        asset_dir = Path("/assets") / REMOTE_PREFIX

        assets = {
            "sympy-base.tar.gz": (
                asset_dir / "sympy-base.tar.gz"
            ),
            "base_commit.raw": (
                asset_dir / "base_commit.raw"
            ),
            "snapshot_manifest.json": (
                asset_dir / "snapshot_manifest.json"
            ),
        }

        verified_assets = {}

        for name, path in assets.items():
            exists = path.is_file()
            actual_size = (
                path.stat().st_size if exists else None
            )
            actual_sha = (
                sha256_file(path) if exists else None
            )
            expected = expected_assets[name]

            ok = (
                exists
                and actual_size
                == expected["size_bytes"]
                and actual_sha
                == expected["sha256"]
            )

            verified_assets[name] = {
                "path": str(path),
                "exists": exists,
                "actual_size": actual_size,
                "actual_sha256": actual_sha,
                "ok": ok,
            }

            if not ok:
                raise RuntimeError(
                    f"Asset verification failed: {name}"
                )

        testbed = Path("/testbed")

        if testbed.exists():
            shutil.rmtree(testbed)

        testbed.mkdir(parents=True)

        with tarfile.open(
            assets["sympy-base.tar.gz"],
            "r:gz",
        ) as archive:
            archive.extractall(testbed)

        for command in [
            ["git", "init", "-q"],
            [
                "git",
                "config",
                "user.email",
                "snapshot@swebench.invalid",
            ],
            [
                "git",
                "config",
                "user.name",
                "SWE-bench Snapshot",
            ],
            ["git", "add", "-A"],
        ]:
            result = run_command(
                command,
                cwd=testbed,
                check=True,
            )
            log_entries.append(result)

        tree_result = run_git(
            testbed,
            "write-tree",
        )
        log_entries.append(tree_result)

        restored_tree = tree_result["output"].strip()

        if restored_tree != EXPECTED_TREE:
            raise RuntimeError(
                "Restored tree mismatch: "
                f"{restored_tree}"
            )

        commit_result = subprocess.run(
            [
                "git",
                "-C",
                str(testbed),
                "hash-object",
                "-t",
                "commit",
                "-w",
                "--stdin",
            ],
            input=assets[
                "base_commit.raw"
            ].read_bytes(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=True,
        )

        written_commit = (
            commit_result.stdout
            .decode("utf-8")
            .strip()
        )

        if written_commit != BASE_COMMIT:
            raise RuntimeError(
                "Written commit mismatch: "
                f"{written_commit}"
            )

        for args in [
            (
                "update-ref",
                "refs/heads/swebench-base",
                BASE_COMMIT,
            ),
            (
                "symbolic-ref",
                "HEAD",
                "refs/heads/swebench-base",
            ),
            (
                "reset",
                "--hard",
                BASE_COMMIT,
            ),
        ]:
            result = run_git(
                testbed,
                *args,
            )
            log_entries.append(result)

        os.chmod(testbed, 0o777)

        repo_tail_path = Path("/root/repo_tail.sh")
        repo_tail_path.write_text(
            repo_tail_script,
            encoding="utf-8",
        )
        repo_tail_path.chmod(0o755)

        repo_setup_result = run_command(
            ["/bin/bash", str(repo_tail_path)],
            cwd=testbed,
            timeout=1800,
            check=True,
        )
        log_entries.append(repo_setup_result)

        setup_parent = run_git(
            testbed,
            "rev-parse",
            "HEAD^",
        )
        log_entries.append(setup_parent)

        if setup_parent["output"].strip() != BASE_COMMIT:
            raise RuntimeError(
                "Setup commit parent mismatch."
            )

        patch_path = Path("/tmp/patch.diff")
        patch_path.write_text(
            prediction_patch,
            encoding="utf-8",
        )

        apply_result = run_command(
            [
                "git",
                "apply",
                "-v",
                str(patch_path),
            ],
            cwd=testbed,
        )
        log_entries.append(apply_result)

        if apply_result["returncode"] != 0:
            fallback_result = run_command(
                [
                    "patch",
                    "--batch",
                    "--fuzz=5",
                    "-p1",
                    "-i",
                    str(patch_path),
                ],
                cwd=testbed,
            )
            log_entries.append(fallback_result)

            if fallback_result["returncode"] != 0:
                return {
                    "status": "error",
                    "stage": "patch_apply_failed",
                    "verified_assets": verified_assets,
                    "restored_tree": restored_tree,
                    "written_commit": written_commit,
                    "setup_parent": (
                        setup_parent["output"].strip()
                    ),
                    "logs": log_entries,
                    "test_output": "",
                    "patch_diff": prediction_patch,
                }

        diff_before = run_git(
            testbed,
            "-c",
            "core.fileMode=false",
            "diff",
        )
        log_entries.append(diff_before)

        eval_path = Path("/root/eval.sh")
        eval_path.write_text(
            eval_script,
            encoding="utf-8",
        )
        eval_path.chmod(0o755)

        eval_result = run_command(
            ["/bin/bash", str(eval_path)],
            cwd=testbed,
            timeout=test_timeout,
        )
        log_entries.append(eval_result)

        diff_after = run_git(
            testbed,
            "-c",
            "core.fileMode=false",
            "diff",
            check=False,
        )
        log_entries.append(diff_after)

        return {
            "status": (
                "error"
                if eval_result["timed_out"]
                else "completed"
            ),
            "stage": (
                "test_timeout"
                if eval_result["timed_out"]
                else "tests_executed"
            ),
            "verified_assets": verified_assets,
            "restored_tree": restored_tree,
            "written_commit": written_commit,
            "setup_parent": (
                setup_parent["output"].strip()
            ),
            "patch_diff": prediction_patch,
            "git_diff_before": diff_before["output"],
            "git_diff_after": diff_after["output"],
            "test_output": eval_result["output"],
            "test_returncode": (
                eval_result["returncode"]
            ),
            "test_timed_out": (
                eval_result["timed_out"]
            ),
            "test_duration_seconds": (
                eval_result["duration_seconds"]
            ),
            "logs": log_entries,
        }

    except Exception:
        return {
            "status": "error",
            "stage": "remote_internal_error",
            "traceback": traceback.format_exc(),
            "logs": log_entries,
            "test_output": "",
            "patch_diff": prediction_patch,
        }


def build_repo_tail_script(
    repo_script_list: list[str],
) -> str:
    start_index = None

    for index, command in enumerate(
        repo_script_list
    ):
        if command.strip() == (
            "source /opt/miniconda3/bin/activate"
        ):
            start_index = index
            break

    if start_index is None:
        raise RuntimeError(
            "Could not find conda activation boundary "
            "in repo_script_list."
        )

    tail = repo_script_list[start_index:]

    return (
        "#!/bin/bash\n"
        "set -euxo pipefail\n"
        + "\n".join(tail)
        + "\n"
    )


@app.local_entrypoint()
def main(
    prediction_path: str,
    output_dir: str,
    run_id: str,
    timeout: int = 1800,
) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    prediction_file = Path(prediction_path)

    if not prediction_file.is_file():
        raise FileNotFoundError(prediction_file)

    rows = [
        json.loads(line)
        for line in prediction_file.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    if len(rows) != 1:
        raise RuntimeError(
            "Expected exactly one prediction row, "
            f"got {len(rows)}."
        )

    source_row = rows[0]

    if not isinstance(source_row, dict):
        raise TypeError(
            "Prediction row must be a JSON object."
        )

    instance_id = source_row.get(
        "instance_id",
        source_row.get("id"),
    )

    model_name = source_row.get(
        "model_name_or_path",
        source_row.get(
            "model",
            source_row.get("model_name", "unknown"),
        ),
    )

    prediction_patch = source_row.get(
        "model_patch",
        source_row.get(
            "patch",
            source_row.get("prediction"),
        ),
    )

    if not isinstance(instance_id, str):
        raise RuntimeError(
            "Prediction has no valid instance_id."
        )

    if instance_id != INSTANCE_ID:
        raise RuntimeError(
            "This snapshot backend currently supports only "
            f"{INSTANCE_ID}, got {instance_id}."
        )

    if not isinstance(model_name, str):
        model_name = "unknown"

    if not isinstance(prediction_patch, str):
        raise RuntimeError(
            "Prediction has no valid model_patch."
        )

    dataset = load_swebench_dataset(
        DATASET_NAME,
        SPLIT,
        [instance_id],
    )

    if len(dataset) != 1:
        raise RuntimeError(
            f"Expected one instance, got {len(dataset)}."
        )

    instance = dataset[0]
    test_spec = make_test_spec(instance)

    prediction = {
        KEY_INSTANCE_ID: instance_id,
        KEY_MODEL: model_name,
        KEY_PREDICTION: prediction_patch,
    }

    normalized_path = (
        output_path / "normalized_prediction.jsonl"
    )
    normalized_path.write_text(
        json.dumps(
            prediction,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    repo_tail_script = build_repo_tail_script(
        test_spec.repo_script_list
    )

    (output_path / "repo_tail.sh").write_text(
        repo_tail_script,
        encoding="utf-8",
    )

    (output_path / "eval.sh").write_text(
        test_spec.eval_script,
        encoding="utf-8",
    )

    (output_path / "patch.diff").write_text(
        prediction_patch,
        encoding="utf-8",
    )

    expected_assets = {}

    for name in (
        "sympy-base.tar.gz",
        "base_commit.raw",
        "snapshot_manifest.json",
    ):
        path = SNAPSHOT_DIR / name

        if not path.is_file():
            raise FileNotFoundError(path)

        expected_assets[name] = {
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }

    started = time.perf_counter()

    remote_result = run_remote_gold.remote(
        prediction_patch,
        repo_tail_script,
        test_spec.eval_script,
        expected_assets,
        timeout,
    )

    total_duration = (
        time.perf_counter() - started
    )

    (output_path / "remote_result.json").write_text(
        json.dumps(
            remote_result,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    log_sections = []

    for entry in remote_result.get("logs", []):
        command = " ".join(
            str(item)
            for item in entry.get("command", [])
        )

        log_sections.append(
            "\n".join(
                [
                    f"$ {command}",
                    f"cwd={entry.get('cwd')}",
                    (
                        "returncode="
                        f"{entry.get('returncode')}"
                    ),
                    (
                        "timed_out="
                        f"{entry.get('timed_out')}"
                    ),
                    entry.get("output", ""),
                ]
            )
        )

    if remote_result.get("traceback"):
        log_sections.append(
            "REMOTE TRACEBACK\n"
            + remote_result["traceback"]
        )

    (output_path / "run_instance.log").write_text(
        "\n\n".join(log_sections),
        encoding="utf-8",
    )

    test_output_path = (
        output_path / "test_output.txt"
    )

    test_output_path.write_text(
        remote_result.get("test_output", ""),
        encoding="utf-8",
    )

    remote_stage = remote_result.get("stage")
    remote_status = remote_result.get("status")

    report = None
    grading_error = None
    completed = False
    resolved = False

    if remote_stage == "tests_executed":
        try:
            report = get_eval_report(
                test_spec=test_spec,
                prediction=prediction,
                test_log_path=test_output_path,
                include_tests_status=True,
            )

            instance_report = report.get(
                instance_id,
                {},
            )

            resolved = bool(
                instance_report.get("resolved")
            )
            completed = True

            (output_path / "report.json").write_text(
                json.dumps(
                    report,
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

        except Exception:
            grading_error = traceback.format_exc()

            (
                output_path / "grading_error.txt"
            ).write_text(
                grading_error,
                encoding="utf-8",
            )

    if completed:
        if resolved:
            outcome = "resolved"
            failure_stage = None
            message = (
                "Patch applied and all required "
                "SWE-bench tests passed."
            )
        else:
            outcome = "unresolved"
            failure_stage = "grading"
            message = (
                "Tests executed and grading completed, "
                "but the instance was not resolved."
            )

    elif remote_stage == "patch_apply_failed":
        outcome = "patch_apply_failed"
        failure_stage = "patch_apply"
        message = (
            "The patch could not be applied to the "
            "reconstructed base repository."
        )

    elif remote_stage == "test_timeout":
        outcome = "test_timeout"
        failure_stage = "test_execution"
        message = "The SWE-bench test command timed out."

    elif (
        remote_stage == "tests_executed"
        and grading_error is not None
    ):
        outcome = "test_failed"
        failure_stage = "grading"
        message = (
            "Tests executed, but the SWE-bench report "
            "could not be parsed."
        )

    else:
        outcome = "environment_error"
        failure_stage = (
            remote_stage or "remote_environment"
        )
        message = (
            "The remote evaluator failed before a valid "
            "SWE-bench result was produced."
        )

    swebench_commit = subprocess.check_output(
        [
            "git",
            "-C",
            str(SWEBENCH_ROOT),
            "rev-parse",
            "HEAD",
        ],
        text=True,
    ).strip()

    summary = {
        "schema": "evaluation_run.v1",
        "run_id": run_id,
        "backend": (
            "modal_function_snapshot_compat"
        ),
        "dataset_name": DATASET_NAME,
        "split": SPLIT,
        "instance_id": instance_id,
        "model_name_or_path": model_name,
        "swebench_commit": swebench_commit,
        "repository_setup_modified": True,
        "prediction_patch_modified": False,
        "test_patch_modified": False,
        "eval_script_modified": False,
        "grading_logic_modified": False,
        "remote_evaluation_eligible": True,
        "remote_evaluation_attempted": True,
        "remote_status": remote_status,
        "remote_stage": remote_stage,
        "outcome": outcome,
        "failure_stage": failure_stage,
        "message": message,
        "completed": completed,
        "resolved": resolved,
        "total_duration_seconds": (
            total_duration
        ),
        "remote_test_duration_seconds": (
            remote_result.get(
                "test_duration_seconds"
            )
        ),
        "prediction_path": str(
            prediction_file
        ),
        "output_dir": str(output_path),
    }

    (output_path / "evaluation_summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    (output_path / "instance_results.jsonl").write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )

    print(f"EVALUATION_OUTCOME={outcome}")
