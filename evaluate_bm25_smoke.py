import json
from io import StringIO
from pathlib import Path

from datasets import load_dataset
from unidiff import PatchSet


DATASET_NAME = "SWE-bench/SWE-bench_Verified"
TARGET_INSTANCE = "sympy__sympy-20590"

RETRIEVAL_FILE = Path("artifacts/bm25_smoke/retrieval.jsonl")
OUTPUT_FILE = Path("artifacts/bm25_smoke/retrieval_metrics.json")

# 默认不输出答案文件名，避免后续误把gold信息用于模型输入。
SHOW_GOLD_FILES = False


def extract_modified_files(patch_text: str) -> set[str]:
    """从gold patch中提取被修改的仓库相对路径。"""
    patch_set = PatchSet(StringIO(patch_text))
    modified_files: set[str] = set()

    for patched_file in patch_set:
        path = patched_file.path

        if path and path != "/dev/null":
            modified_files.add(path)

    return modified_files


def recall_at_k(
    ranked_files: list[str],
    relevant_files: set[str],
    k: int,
) -> float:
    if not relevant_files:
        return 0.0

    retrieved = set(ranked_files[:k])
    return len(retrieved & relevant_files) / len(relevant_files)


def main() -> None:
    if not RETRIEVAL_FILE.exists():
        raise FileNotFoundError(
            f"Missing retrieval file: {RETRIEVAL_FILE}"
        )

    # 只在离线评测阶段读取包含gold patch的完整数据集。
    dataset = load_dataset(DATASET_NAME, split="test")

    matches = dataset.filter(
        lambda row: row["instance_id"] == TARGET_INSTANCE
    )

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one instance, found {len(matches)}"
        )

    instance = matches[0]
    relevant_files = extract_modified_files(instance["patch"])

    if not relevant_files:
        raise RuntimeError("No modified files found in gold patch.")

    retrieval_record = json.loads(
        RETRIEVAL_FILE.read_text(encoding="utf-8").strip()
    )

    if retrieval_record["instance_id"] != TARGET_INSTANCE:
        raise RuntimeError(
            "Retrieval result belongs to a different instance."
        )

    ranked_files = [
        hit["docid"]
        for hit in retrieval_record["hits"]
    ]

    relevant_ranks = [
        ranked_files.index(path) + 1
        for path in relevant_files
        if path in ranked_files
    ]

    best_rank = min(relevant_ranks) if relevant_ranks else None
    reciprocal_rank = (
        1.0 / best_rank
        if best_rank is not None
        else 0.0
    )

    metrics = {
        "instance_id": TARGET_INSTANCE,
        "retriever": retrieval_record["retriever"],
        "candidate_k": retrieval_record["candidate_k"],
        "gold_file_count": len(relevant_files),
        "retrieved_gold_file_count": len(relevant_ranks),
        "best_relevant_rank": best_rank,
        "mrr": reciprocal_rank,
        "recall_at_1": recall_at_k(
            ranked_files, relevant_files, 1
        ),
        "recall_at_5": recall_at_k(
            ranked_files, relevant_files, 5
        ),
        "recall_at_10": recall_at_k(
            ranked_files, relevant_files, 10
        ),
        "recall_at_20": recall_at_k(
            ranked_files, relevant_files, 20
        ),
    }

    if SHOW_GOLD_FILES:
        metrics["gold_modified_files"] = sorted(relevant_files)

    OUTPUT_FILE.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("===== BM25 retrieval evaluation =====")
    print("instance_id:", TARGET_INSTANCE)
    print("gold file count:", metrics["gold_file_count"])
    print(
        "retrieved gold files:",
        metrics["retrieved_gold_file_count"],
    )
    print("best relevant rank:", metrics["best_relevant_rank"])
    print(f"MRR: {metrics['mrr']:.4f}")
    print(f"Recall@1:  {metrics['recall_at_1']:.4f}")
    print(f"Recall@5:  {metrics['recall_at_5']:.4f}")
    print(f"Recall@10: {metrics['recall_at_10']:.4f}")
    print(f"Recall@20: {metrics['recall_at_20']:.4f}")
    print("saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
