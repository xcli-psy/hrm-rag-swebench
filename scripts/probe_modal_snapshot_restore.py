from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

import modal


PROJECT_ROOT = Path(__file__).resolve().parents[1]

LOCAL_SNAPSHOT_DIR = (
    PROJECT_ROOT
    / "runs"
    / "offline_snapshot_probe_sympy_20590"
)

VOLUME_NAME = "hrm-rag-swebench-assets"

REMOTE_PREFIX = (
    "sympy__sympy-20590/"
    "cffd4e0f86fefd4802349a9f9b19ed70934ea354"
)

BASE_COMMIT = (
    "cffd4e0f86fefd4802349a9f9b19ed70934ea354"
)

EXPECTED_TREE = (
    "7d23c0279ecd62722b2c0d71d6596bbd9eabdd32"
)

app = modal.App("hrm-rag-snapshot-restore-probe")

volume = modal.Volume.from_name(VOLUME_NAME)

image = modal.Image.debian_slim().apt_install("git")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def run_git(
    repo: Path,
    *args: str,
) -> str:
    process = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    return process.stdout.strip()


@app.function(
    image=image,
    volumes={"/assets": volume},
    timeout=600,
    cpu=1.0,
    memory=2048,
)
def probe_remote_snapshot(
    expected_assets: dict,
) -> dict:
    asset_dir = Path("/assets") / REMOTE_PREFIX

    tar_path = asset_dir / "sympy-base.tar.gz"
    commit_path = asset_dir / "base_commit.raw"
    manifest_path = asset_dir / "snapshot_manifest.json"

    remote_assets = {}

    for name, path in {
        "sympy-base.tar.gz": tar_path,
        "base_commit.raw": commit_path,
        "snapshot_manifest.json": manifest_path,
    }.items():
        exists = path.is_file()

        actual_size = path.stat().st_size if exists else None
        actual_sha = sha256_file(path) if exists else None

        expected = expected_assets[name]

        ok = (
            exists
            and actual_size == expected["size_bytes"]
            and actual_sha == expected["sha256"]
        )

        remote_assets[name] = {
            "path": str(path),
            "exists": exists,
            "expected_size": expected["size_bytes"],
            "actual_size": actual_size,
            "expected_sha256": expected["sha256"],
            "actual_sha256": actual_sha,
            "ok": ok,
        }

        if not ok:
            raise RuntimeError(
                f"Remote asset verification failed: {name}"
            )

    restored = Path("/tmp/testbed")

    if restored.exists():
        shutil.rmtree(restored)

    restored.mkdir(parents=True)

    with tarfile.open(tar_path, "r:gz") as archive:
        archive.extractall(restored)

    run_git(restored, "init", "-q")
    run_git(
        restored,
        "config",
        "user.email",
        "modal-probe@example.invalid",
    )
    run_git(
        restored,
        "config",
        "user.name",
        "Modal Snapshot Probe",
    )

    run_git(restored, "add", "-A")

    restored_tree = run_git(restored, "write-tree")

    if restored_tree != EXPECTED_TREE:
        raise RuntimeError(
            "Tree mismatch: "
            f"expected={EXPECTED_TREE}, "
            f"actual={restored_tree}"
        )

    commit_process = subprocess.run(
        [
            "git",
            "-C",
            str(restored),
            "hash-object",
            "-t",
            "commit",
            "-w",
            "--stdin",
        ],
        input=commit_path.read_bytes(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=True,
    )

    written_commit = (
        commit_process.stdout.decode("utf-8").strip()
    )

    if written_commit != BASE_COMMIT:
        raise RuntimeError(
            "Commit mismatch: "
            f"expected={BASE_COMMIT}, "
            f"actual={written_commit}"
        )

    run_git(
        restored,
        "update-ref",
        "refs/heads/swebench-base",
        BASE_COMMIT,
    )
    run_git(
        restored,
        "symbolic-ref",
        "HEAD",
        "refs/heads/swebench-base",
    )
    run_git(
        restored,
        "reset",
        "--hard",
        BASE_COMMIT,
    )

    actual_head = run_git(restored, "rev-parse", "HEAD")
    actual_tree = run_git(
        restored,
        "rev-parse",
        "HEAD^{tree}",
    )

    if actual_head != BASE_COMMIT:
        raise RuntimeError(
            f"HEAD mismatch: {actual_head}"
        )

    if actual_tree != EXPECTED_TREE:
        raise RuntimeError(
            f"HEAD tree mismatch: {actual_tree}"
        )

    tracked_paths = run_git(
        restored,
        "ls-tree",
        "-r",
        "--name-only",
        BASE_COMMIT,
    ).splitlines()

    text_paths = [
        path
        for path in tracked_paths
        if path.endswith(
            (".py", ".pyi", ".txt", ".md", ".rst")
        )
    ]

    if not text_paths:
        raise RuntimeError(
            "No suitable tracked text file found."
        )

    probe_path = text_paths[0]
    absolute_probe_path = restored / probe_path

    with absolute_probe_path.open(
        "a",
        encoding="utf-8",
    ) as handle:
        handle.write("\n# modal snapshot probe\n")

    patch_text = subprocess.run(
        [
            "git",
            "-C",
            str(restored),
            "diff",
            "--",
            probe_path,
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    ).stdout

    if not patch_text.strip():
        raise RuntimeError(
            "Generated probe patch is empty."
        )

    probe_patch = Path("/tmp/modal-probe.patch")
    probe_patch.write_text(
        patch_text,
        encoding="utf-8",
    )

    run_git(
        restored,
        "checkout",
        BASE_COMMIT,
        "--",
        probe_path,
    )

    run_git(
        restored,
        "apply",
        "--check",
        str(probe_patch),
    )
    run_git(
        restored,
        "apply",
        str(probe_patch),
    )

    changed_files = run_git(
        restored,
        "diff",
        "--name-only",
        BASE_COMMIT,
    ).splitlines()

    if probe_path not in changed_files:
        raise RuntimeError(
            "Probe patch was not visible in git diff."
        )

    run_git(
        restored,
        "reset",
        "--hard",
        BASE_COMMIT,
    )
    run_git(restored, "clean", "-fd")

    run_git(
        restored,
        "commit",
        "--allow-empty",
        "-am",
        "SWE-bench",
    )

    setup_commit = run_git(
        restored,
        "rev-parse",
        "HEAD",
    )
    setup_parent = run_git(
        restored,
        "rev-parse",
        "HEAD^",
    )

    if setup_parent != BASE_COMMIT:
        raise RuntimeError(
            f"Setup parent mismatch: {setup_parent}"
        )

    return {
        "schema": "modal_snapshot_restore_probe.v1",
        "status": "success",
        "volume_name": VOLUME_NAME,
        "remote_prefix": REMOTE_PREFIX,
        "remote_assets": remote_assets,
        "expected_tree": EXPECTED_TREE,
        "restored_tree": restored_tree,
        "base_commit": BASE_COMMIT,
        "written_commit": written_commit,
        "actual_head": actual_head,
        "actual_tree": actual_tree,
        "probe_path": probe_path,
        "changed_files": changed_files,
        "setup_commit": setup_commit,
        "setup_parent": setup_parent,
        "verified_operations": [
            "volume mount",
            "remote SHA256",
            "tar extract",
            "git init",
            "git write-tree",
            "git hash-object commit",
            "git reset --hard",
            "git apply --check",
            "git apply",
            "git diff",
            "git commit --allow-empty",
        ],
    }


@app.local_entrypoint()
def main() -> None:
    local_assets = {}

    for name in (
        "sympy-base.tar.gz",
        "base_commit.raw",
        "snapshot_manifest.json",
    ):
        path = LOCAL_SNAPSHOT_DIR / name

        if not path.is_file():
            raise FileNotFoundError(path)

        local_assets[name] = {
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }

    result = probe_remote_snapshot.remote(
        local_assets
    )

    output_path = (
        LOCAL_SNAPSHOT_DIR
        / "modal_remote_restore_probe.json"
    )

    output_path.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("MODAL_REMOTE_RESTORE_PROBE_SUCCESS")
