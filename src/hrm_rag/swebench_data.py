from __future__ import annotations

from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, load_from_disk


REQUIRED_SAFE_FIELDS = {
    "instance_id",
    "repo",
    "base_commit",
    "problem_statement",
}


def load_safe_instance(
    dataset_path: Path,
    instance_id: str,
) -> dict[str, Any]:
    """
    从本地安全数据集中读取一个instance。

    此函数不会读取gold patch、test patch或测试答案。
    """
    loaded = load_from_disk(str(dataset_path))

    if isinstance(loaded, DatasetDict):
        if "test" not in loaded:
            raise KeyError(
                f"No 'test' split in dataset: {dataset_path}"
            )
        dataset = loaded["test"]
    elif isinstance(loaded, Dataset):
        dataset = loaded
    else:
        raise TypeError(
            f"Unsupported dataset object: {type(loaded)!r}"
        )

    matches = dataset.filter(
        lambda row: row["instance_id"] == instance_id
    )

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one instance with id={instance_id}, "
            f"found {len(matches)}"
        )

    instance = dict(matches[0])

    missing = REQUIRED_SAFE_FIELDS - set(instance)
    if missing:
        raise KeyError(
            f"Instance is missing required fields: {sorted(missing)}"
        )

    forbidden = {
        "patch",
        "test_patch",
        "FAIL_TO_PASS",
        "PASS_TO_PASS",
    }

    leaked = forbidden & set(instance)
    if leaked:
        raise RuntimeError(
            f"Unsafe evaluation fields found: {sorted(leaked)}"
        )

    return instance
