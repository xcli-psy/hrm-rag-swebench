from __future__ import annotations

import json
import runpy
from datetime import datetime, timezone
from pathlib import Path

from swebench.harness.constants import REPO_BASE_COMMIT_BRANCH


TARGET_REPO = "sympy/sympy"
TARGET_COMMIT = (
    "cffd4e0f86fefd4802349a9f9b19ed70934ea354"
)
EXPECTED_BAD_HINT = "1.7"


def main() -> None:
    repo_mapping = REPO_BASE_COMMIT_BRANCH.get(
        TARGET_REPO,
        {},
    )

    original_hint = repo_mapping.get(
        TARGET_COMMIT
    )

    if original_hint != EXPECTED_BAD_HINT:
        raise RuntimeError(
            "Unexpected branch hint: "
            f"{original_hint!r}; expected "
            f"{EXPECTED_BAD_HINT!r}"
        )

    # Remove only the invalid clone hint.
    # SWE-bench will clone SymPy's default branch,
    # then reset to the exact official base commit.
    del repo_mapping[TARGET_COMMIT]

    effective_hint = repo_mapping.get(
        TARGET_COMMIT
    )

    record = {
        "schema_version": (
            "swebench_compat_override.v1"
        ),
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "target_repo": TARGET_REPO,
        "target_base_commit": TARGET_COMMIT,
        "original_branch_hint": original_hint,
        "effective_branch_hint": effective_hint,
        "action": (
            "remove_invalid_branch_hint_in_memory"
        ),
        "third_party_source_modified": False,
        "benchmark_semantics_changed": False,
    }

    record_path = Path(
        "swebench_compatibility_override.json"
    )
    record_path.write_text(
        json.dumps(
            record,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "===== SWE-bench compatibility override ====="
    )
    print("repo:", TARGET_REPO)
    print("base commit:", TARGET_COMMIT)
    print("original hint:", original_hint)
    print("effective hint:", effective_hint)
    print("third-party source modified: False")
    print("record:", record_path.resolve())

    # Execute the frozen official CLI with the same argv.
    runpy.run_module(
        "swebench.harness.run_evaluation",
        run_name="__main__",
    )


if __name__ == "__main__":
    main()
