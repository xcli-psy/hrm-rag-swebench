import json
import sys
from pathlib import Path

from datasets import load_from_disk
from swebench.inference.make_datasets.bm25_retrieval import (
    DOCUMENT_ENCODING_FUNCTIONS,
    make_index,
    search,
)


DATASET_PATH = Path("data/swebench_verified_smoke")
REPOS_ROOT = Path("repos")

OUTPUT_ROOT = Path("artifacts/bm25_smoke")
OUTPUT_JSONL = OUTPUT_ROOT / "retrieval.jsonl"
OUTPUT_TXT = OUTPUT_ROOT / "top20.txt"

# 与 SWE-bench 官方 BM25 默认方式一致：
# 每个检索文档 = 文件路径 + 文件完整内容。
ENCODING_STYLE = "file_name_and_contents"

# SWE-bench 官方 search() 当前固定返回 Top-20。
CANDIDATE_K = 20


def main() -> None:
    dataset = load_from_disk(DATASET_PATH.as_posix())
    instance = dataset["test"][0]

    instance_id = instance["instance_id"]
    repo_name = instance["repo"]
    base_commit = instance["base_commit"]
    query = instance["problem_statement"]

    repo_dir = REPOS_ROOT / repo_name.replace("/", "__")

    if not repo_dir.exists():
        raise FileNotFoundError(
            f"Repository does not exist: {repo_dir}\n"
            "Run checkout_smoke_repo.py first."
        )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    document_encoder = DOCUMENT_ENCODING_FUNCTIONS[ENCODING_STYLE]

    print("===== BM25 retrieval configuration =====")
    print("instance_id:", instance_id)
    print("repository:", repo_name)
    print("base_commit:", base_commit)
    print("repository path:", repo_dir.resolve())
    print("document encoding:", ENCODING_STYLE)
    print("candidate k:", CANDIDATE_K)
    print("query preview:", repr(query[:300]))
    print()

    # 第一步：为当前题目对应的仓库版本构建 Lucene 索引。
    #
    # 索引内容来自：
    #   repos/sympy__sympy
    #
    # 仓库会被临时 reset 到：
    #   base_commit
    index_path = make_index(
        repo_dir=repo_dir,
        root_dir=OUTPUT_ROOT,
        query=query,
        commit=base_commit,
        document_encoding_func=document_encoder,
        python=sys.executable,
        instance_id=instance_id,
    )

    print()
    print("Lucene index:", index_path)
    print("Running BM25 search...")
    print()

    # 第二步：使用 problem_statement 作为 query 检索 Top-20 文件。
    result = search(instance, index_path)

    if result is None:
        raise RuntimeError("BM25 search failed and returned None.")

    hits = result["hits"]

    if not hits:
        raise RuntimeError("BM25 search returned zero hits.")

    record = {
        "instance_id": instance_id,
        "repo": repo_name,
        "base_commit": base_commit,
        "retriever": "BM25",
        "implementation": "SWE-bench Pyserini/Lucene",
        "document_encoding": ENCODING_STYLE,
        "query_field": "problem_statement",
        "candidate_k": CANDIDATE_K,
        "hits": hits,
    }

    with OUTPUT_JSONL.open("w", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")

    lines = [
        f"instance_id: {instance_id}",
        f"repo: {repo_name}",
        f"base_commit: {base_commit}",
        f"retriever: BM25",
        f"candidate_k: {CANDIDATE_K}",
        "",
        "Top-20 results:",
    ]

    print("===== Top-20 BM25 results =====")

    for rank, hit in enumerate(hits, start=1):
        score = float(hit["score"])
        path = hit["docid"]

        line = f"{rank:02d}. score={score:.4f}  path={path}"
        print(line)
        lines.append(line)

    OUTPUT_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print()
    print("===== Retrieval completed =====")
    print("number of hits:", len(hits))
    print("JSONL:", OUTPUT_JSONL.resolve())
    print("readable report:", OUTPUT_TXT.resolve())


if __name__ == "__main__":
    main()
