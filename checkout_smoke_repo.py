import subprocess
from pathlib import Path

from datasets import load_from_disk


DATASET_PATH = Path("data/swebench_verified_smoke")
REPOS_ROOT = Path("repos")


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    instance = load_from_disk(DATASET_PATH.as_posix())["test"][0]

    repo_name = instance["repo"]
    base_commit = instance["base_commit"]
    instance_id = instance["instance_id"]

    repo_dir = REPOS_ROOT / repo_name.replace("/", "__")
    repo_url = f"https://github.com/{repo_name}.git"

    REPOS_ROOT.mkdir(parents=True, exist_ok=True)

    print("instance_id:", instance_id)
    print("repository:", repo_name)
    print("target commit:", base_commit)
    print("local path:", repo_dir)

    if not repo_dir.exists():
        run([
            "git",
            "clone",
            "--filter=blob:none",
            "--no-tags",
            repo_url,
            repo_dir.as_posix(),
        ])
    else:
        print("Repository already exists; reusing it.")

    # 清除之前可能残留的修改。
    run(["git", "-C", repo_dir.as_posix(), "reset", "--hard"])
    run(["git", "-C", repo_dir.as_posix(), "clean", "-fdx"])

    # 确保远程引用可用。
    run([
        "git",
        "-C",
        repo_dir.as_posix(),
        "fetch",
        "origin",
        "--prune",
        "--no-tags",
    ])

    # 切换到 SWE-bench 指定的修复前版本。
    run([
        "git",
        "-C",
        repo_dir.as_posix(),
        "checkout",
        "--detach",
        base_commit,
    ])

    current_commit = subprocess.check_output(
        [
            "git",
            "-C",
            repo_dir.as_posix(),
            "rev-parse",
            "HEAD",
        ],
        text=True,
    ).strip()

    status = subprocess.check_output(
        [
            "git",
            "-C",
            repo_dir.as_posix(),
            "status",
            "--porcelain",
        ],
        text=True,
    ).strip()

    if current_commit != base_commit:
        raise RuntimeError(
            f"Commit mismatch: expected {base_commit}, got {current_commit}"
        )

    if status:
        raise RuntimeError(f"Repository is not clean:\n{status}")

    print()
    print("===== Repository ready =====")
    print("instance_id:", instance_id)
    print("path:", repo_dir.resolve())
    print("commit:", current_commit)
    print("working tree: clean")


if __name__ == "__main__":
    main()
