import json
from io import StringIO
from pathlib import Path

from datasets import load_dataset, load_from_disk
from pyserini.search.lucene import LuceneSearcher
from unidiff import PatchSet


INSTANCE_ID = "sympy__sympy-20590"

FULL_DATASET_NAME = "SWE-bench/SWE-bench_Verified"
SAFE_DATASET_PATH = Path("data/swebench_verified_smoke")
RETRIEVAL_FILE = Path("artifacts/bm25_smoke/retrieval.jsonl")
DOCUMENTS_FILE = Path(
    "artifacts/bm25_smoke/"
    "sympy__sympy-20590/documents.jsonl"
)
INDEX_PATH = Path(
    "artifacts/bm25_smoke/"
    "index__sympy__sympy-20590/index"
)
REPO_PATH = Path("repos/sympy__sympy")
OUTPUT_FILE = Path(
    "artifacts/bm25_smoke/top100_diagnostic.json"
)


def normalize_path(path: str) -> str:
    path = path.replace("\\", "/")

    if path.startswith(("a/", "b/")):
        path = path[2:]

    while path.startswith("./"):
        path = path[2:]

    return path


def load_gold_files() -> set[str]:
    # 只用于离线评测；不得传入Retriever或模型。
    dataset = load_dataset(FULL_DATASET_NAME, split="test")
    matches = dataset.filter(
        lambda row: row["instance_id"] == INSTANCE_ID
    )

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one instance, found {len(matches)}"
        )

    patch_set = PatchSet(StringIO(matches[0]["patch"]))
    gold_files: set[str] = set()

    for patched_file in patch_set:
        path = normalize_path(patched_file.path)

        if path and path != "/dev/null":
            gold_files.add(path)

    return gold_files


def load_indexed_files() -> set[str]:
    indexed_files: set[str] = set()

    with DOCUMENTS_FILE.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            indexed_files.add(normalize_path(record["id"]))

    return indexed_files


def search_top_100(query: str):
    searcher = LuceneSearcher(INDEX_PATH.as_posix())
    cutoff = len(query)

    while True:
        try:
            return searcher.search(
                query[:cutoff],
                k=100,
                remove_dups=True,
            )
        except Exception as error:
            if "maxClauseCount" not in str(error):
                raise

            cutoff = round(cutoff * 0.8)


def main() -> None:
    safe_instance = load_from_disk(
        SAFE_DATASET_PATH.as_posix()
    )["test"][0]

    query = safe_instance["problem_statement"]
    gold_files = load_gold_files()
    indexed_files = load_indexed_files()

    top20_record = json.loads(
        RETRIEVAL_FILE.read_text(encoding="utf-8").strip()
    )
    top20_files = [
        normalize_path(hit["docid"])
        for hit in top20_record["hits"]
    ]

    top100_hits = search_top_100(query)
    top100_files = [
        normalize_path(hit.docid)
        for hit in top100_hits
    ]

    gold_ranks = {}
    for gold_file in sorted(gold_files):
        gold_ranks[gold_file] = (
            top100_files.index(gold_file) + 1
            if gold_file in top100_files
            else None
        )

    report = {
        "instance_id": INSTANCE_ID,
        "gold_files": sorted(gold_files),
        "gold_files_present_in_repo": {
            path: (REPO_PATH / path).is_file()
            for path in sorted(gold_files)
        },
        "gold_files_present_in_index": {
            path: path in indexed_files
            for path in sorted(gold_files)
        },
        "gold_files_in_top20": {
            path: path in top20_files
            for path in sorted(gold_files)
        },
        "gold_ranks_in_top100": gold_ranks,
        "top100": [
            {
                "rank": rank,
                "path": normalize_path(hit.docid),
                "score": float(hit.score),
            }
            for rank, hit in enumerate(top100_hits, start=1)
        ],
    }

    OUTPUT_FILE.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("===== BM25 miss diagnosis =====")
    print("gold files:", sorted(gold_files))

    for path in sorted(gold_files):
        print()
        print("gold file:", path)
        print("exists in repository:", (REPO_PATH / path).is_file())
        print("present in BM25 index:", path in indexed_files)
        print("present in Top-20:", path in top20_files)
        print("rank in Top-100:", gold_ranks[path])

    print()
    print("indexed document count:", len(indexed_files))
    print("diagnostic saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
