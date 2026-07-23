#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/root/autodl-tmp/hrm-rag-work}"
SOURCE_REPO="${SOURCE_REPO:-$PROJECT_ROOT/repos/sympy__sympy}"
BASE_COMMIT="${BASE_COMMIT:-cffd4e0f86fefd4802349a9f9b19ed70934ea354}"
OUT_DIR="${OUT_DIR:-$PROJECT_ROOT/runs/offline_snapshot_probe_sympy_20590}"

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

LOG="$OUT_DIR/probe.log"
SUCCESS="$OUT_DIR/probe.success"
FAILED="$OUT_DIR/probe.failed"

exec > >(tee "$LOG") 2>&1

STAGING_DIR=""
TMP_INDEX=""

cleanup() {
    [[ -z "${STAGING_DIR:-}" ]] || rm -rf "$STAGING_DIR"
    [[ -z "${TMP_INDEX:-}" ]] || rm -f "$TMP_INDEX"
}

on_error() {
    local rc=$?
    echo "SNAPSHOT_PROBE_FAILED rc=$rc"
    date -Is > "$FAILED"
    exit "$rc"
}

trap cleanup EXIT
trap on_error ERR

echo "===== CONFIGURATION ====="
echo "PROJECT_ROOT=$PROJECT_ROOT"
echo "SOURCE_REPO=$SOURCE_REPO"
echo "BASE_COMMIT=$BASE_COMMIT"
echo "OUT_DIR=$OUT_DIR"

git -C "$SOURCE_REPO" rev-parse --is-inside-work-tree >/dev/null
git -C "$SOURCE_REPO" cat-file -e "$BASE_COMMIT^{commit}"

EXPECTED_TREE="$(
    git -C "$SOURCE_REPO" show -s --format=%T "$BASE_COMMIT"
)"

echo "EXPECTED_TREE=$EXPECTED_TREE"

echo
echo "===== MATERIALIZE EXACT TREE ====="

STAGING_DIR="$(mktemp -d)"
TMP_INDEX="$(mktemp)"
rm -f "$TMP_INDEX"

GIT_INDEX_FILE="$TMP_INDEX" \
    git -C "$SOURCE_REPO" read-tree "$BASE_COMMIT"

GIT_INDEX_FILE="$TMP_INDEX" \
    git -C "$SOURCE_REPO" checkout-index \
    --all \
    --force \
    --prefix="$STAGING_DIR/"

tar -C "$STAGING_DIR" \
    -czf "$OUT_DIR/sympy-base.tar.gz" .

git -C "$SOURCE_REPO" \
    cat-file commit "$BASE_COMMIT" \
    > "$OUT_DIR/base_commit.raw"

sha256sum \
    "$OUT_DIR/sympy-base.tar.gz" \
    "$OUT_DIR/base_commit.raw" \
    | tee "$OUT_DIR/SHA256SUMS"

echo
echo "===== RECONSTRUCT MINIMAL REPOSITORY ====="

RESTORED="$OUT_DIR/restored_repo"

mkdir -p "$RESTORED"
tar -xzf "$OUT_DIR/sympy-base.tar.gz" -C "$RESTORED"

git -C "$RESTORED" init -q
git -C "$RESTORED" config user.email \
    "snapshot-probe@example.invalid"
git -C "$RESTORED" config user.name \
    "Snapshot Probe"

git -C "$RESTORED" add -A

RESTORED_TREE="$(git -C "$RESTORED" write-tree)"
echo "RESTORED_TREE=$RESTORED_TREE"

if [[ "$RESTORED_TREE" != "$EXPECTED_TREE" ]]; then
    echo "ERROR: tree mismatch"
    echo "expected=$EXPECTED_TREE"
    echo "actual=$RESTORED_TREE"
    exit 3
fi

WRITTEN_COMMIT="$(
    git -C "$RESTORED" \
        hash-object -t commit -w --stdin \
        < "$OUT_DIR/base_commit.raw"
)"

echo "WRITTEN_COMMIT=$WRITTEN_COMMIT"

if [[ "$WRITTEN_COMMIT" != "$BASE_COMMIT" ]]; then
    echo "ERROR: commit mismatch"
    echo "expected=$BASE_COMMIT"
    echo "actual=$WRITTEN_COMMIT"
    exit 4
fi

git -C "$RESTORED" update-ref \
    refs/heads/swebench-base \
    "$BASE_COMMIT"

git -C "$RESTORED" symbolic-ref \
    HEAD refs/heads/swebench-base

git -C "$RESTORED" reset --hard "$BASE_COMMIT"

test "$(git -C "$RESTORED" rev-parse HEAD)" \
    = "$BASE_COMMIT"

test "$(git -C "$RESTORED" rev-parse 'HEAD^{tree}')" \
    = "$EXPECTED_TREE"

echo
echo "===== VERIFY GIT APPLY / DIFF ====="

# Avoid pipefail + head/SIGPIPE. Materialize the full path list first.
git -C "$RESTORED" \
    ls-tree -r --name-only "$BASE_COMMIT" \
    > "$OUT_DIR/tracked_paths.txt"

# Select an existing text-like tracked file. Modifying a tracked file ensures
# `git diff` observes the change; a newly created untracked file would not.
FIRST_PATH="$(
    grep -E '\.(py|pyi|txt|md|rst)$' \
        "$OUT_DIR/tracked_paths.txt" \
        | sed -n '1p'
)"

test -n "$FIRST_PATH"
test -f "$RESTORED/$FIRST_PATH"

printf '\n# snapshot probe\n' >> "$RESTORED/$FIRST_PATH"

git -C "$RESTORED" diff -- "$FIRST_PATH" \
    > "$OUT_DIR/probe.patch"

test -s "$OUT_DIR/probe.patch"

git -C "$RESTORED" checkout \
    "$BASE_COMMIT" -- "$FIRST_PATH"

git -C "$RESTORED" \
    apply --check "$OUT_DIR/probe.patch"

git -C "$RESTORED" \
    apply "$OUT_DIR/probe.patch"

git -C "$RESTORED" \
    diff --name-status "$BASE_COMMIT" \
    | tee "$OUT_DIR/probe_diff_name_status.txt"

grep -Fq "$FIRST_PATH" \
    "$OUT_DIR/probe_diff_name_status.txt"

git -C "$RESTORED" reset --hard "$BASE_COMMIT"
git -C "$RESTORED" clean -fd

echo
echo "===== VERIFY EVALUATOR-REQUIRED OPERATIONS ====="

git -C "$RESTORED" checkout \
    "$BASE_COMMIT" -- "$FIRST_PATH"

git -C "$RESTORED" \
    commit --allow-empty -am "SWE-bench"

SETUP_COMMIT="$(git -C "$RESTORED" rev-parse HEAD)"
SETUP_PARENT="$(git -C "$RESTORED" rev-parse HEAD^)"

echo "FIRST_PATH=$FIRST_PATH"
echo "SETUP_COMMIT=$SETUP_COMMIT"
echo "SETUP_PARENT=$SETUP_PARENT"

test "$SETUP_PARENT" = "$BASE_COMMIT"

cat > "$OUT_DIR/snapshot_manifest.json" <<JSON
{
  "schema": "offline_source_snapshot.v1",
  "status": "success",
  "base_commit": "$BASE_COMMIT",
  "expected_tree": "$EXPECTED_TREE",
  "restored_tree": "$RESTORED_TREE",
  "written_commit": "$WRITTEN_COMMIT",
  "first_probe_path": "$FIRST_PATH",
  "verified_operations": [
    "git reset --hard base_commit",
    "git apply --check",
    "git apply",
    "git diff base_commit",
    "git checkout base_commit -- path",
    "git commit --allow-empty -am SWE-bench"
  ]
}
JSON

date -Is > "$SUCCESS"
rm -f "$FAILED"

echo
echo "SNAPSHOT_PROBE_SUCCESS"
