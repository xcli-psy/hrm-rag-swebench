from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset


DATASET_NAME = "SWE-bench/SWE-bench_Verified"
TARGET_INSTANCE = "sympy__sympy-20590"
OUTPUT_DIR = Path("data/swebench_verified_smoke")

# 仅保存推理和检索真正需要的字段，避免标准答案泄漏。
SAFE_FIELDS = [
    "instance_id",
    "repo",
    "base_commit",
    "problem_statement",
    "version",
    "environment_setup_commit",
]


def main() -> None:
    print(f"Loading dataset: {DATASET_NAME}")
    dataset = load_dataset(DATASET_NAME, split="test")
    print(f"Total instances: {len(dataset)}")

    matches = dataset.filter(
        lambda row: row["instance_id"] == TARGET_INSTANCE
    )

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one instance, found {len(matches)}"
        )

    source = matches[0]

    missing = [field for field in SAFE_FIELDS if field not in source]
    if missing:
        raise KeyError(f"Missing required fields: {missing}")

    safe_record = {
        field: source[field]
        for field in SAFE_FIELDS
    }

    safe_dataset = Dataset.from_list([safe_record])
    OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"{OUTPUT_DIR} already exists. Delete it before rerunning."
        )

    DatasetDict({"test": safe_dataset}).save_to_disk(
        OUTPUT_DIR.as_posix()
    )

    print()
    print("===== Smoke instance saved =====")
    print("output:", OUTPUT_DIR)
    print("instance_id:", safe_record["instance_id"])
    print("repo:", safe_record["repo"])
    print("base_commit:", safe_record["base_commit"])
    print("fields:", list(safe_record.keys()))
    print(
        "problem preview:",
        safe_record["problem_statement"][:300].replace("\n", " "),
    )


if __name__ == "__main__":
    main()
