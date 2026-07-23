#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="/root/autodl-tmp/hrm-rag-work"
BASE_COMMIT="cffd4e0f86fefd4802349a9f9b19ed70934ea354"

SOURCE_REPO="$PROJECT_ROOT/repos/sympy__sympy"
PROBE_ROOT="$PROJECT_ROOT/runs/offline_bundle_probe_sympy_20590"
MIRROR_REPO="$PROBE_ROOT/source.git"
BUNDLE_PATH="$PROBE_ROOT/sympy-base.bundle"
TEMP_BUNDLE="$PROBE_ROOT/sympy-base.bundle.tmp"
RESTORED_REPO="$PROBE_ROOT/restored_repo"
SUCCESS_MARKER="$PROBE_ROOT/probe.success"
FAILED_MARKER="$PROBE_ROOT/probe.failed"

mkdir -p "$PROBE_ROOT"
rm -f "$SUCCESS_MARKER" "$FAILED_MARKER"

on_error() {
  EXIT_CODE=$?
  {
    echo "status=failed"
    echo "exit_code=$EXIT_CODE"
    echo "time=$(date -Iseconds)"
  } > "$FAILED_MARKER"
  exit "$EXIT_CODE"
}
trap on_error ERR

echo "===== Probe started ====="
echo "time: $(date -Iseconds)"
echo "PID: $$"

echo
echo "===== Existing mirror checks ====="
test -d "$MIRROR_REPO"

echo -n "bare repository: "
git -C "$MIRROR_REPO" \
  rev-parse --is-bare-repository

echo -n "shallow repository: "
git -C "$MIRROR_REPO" \
  rev-parse --is-shallow-repository

echo -n "base object type: "
git -C "$MIRROR_REPO" \
  cat-file -t "$BASE_COMMIT"

echo -n "base tree type: "
git -C "$MIRROR_REPO" \
  cat-file -t "${BASE_COMMIT}^{tree}"

echo
echo "===== Create explicit bundle ref ====="
git -C "$MIRROR_REPO" update-ref \
  refs/heads/swebench-base \
  "$BASE_COMMIT"

git -C "$MIRROR_REPO" show-ref \
  refs/heads/swebench-base

echo
echo "===== Create or verify bundle ====="

BUNDLE_VALID=0

if [ -s "$BUNDLE_PATH" ]; then
  if git -C "$MIRROR_REPO" bundle verify \
    "$BUNDLE_PATH"
  then
    BUNDLE_VALID=1
    echo "Existing valid bundle will be reused."
  else
    echo "Existing bundle is invalid; rebuilding."
    rm -f "$BUNDLE_PATH"
  fi
fi

if [ "$BUNDLE_VALID" -eq 0 ]; then
  rm -f "$TEMP_BUNDLE"

  echo "Creating bundle..."
  git -C "$MIRROR_REPO" bundle create \
    "$TEMP_BUNDLE" \
    refs/heads/swebench-base

  echo "Verifying temporary bundle..."
  git -C "$MIRROR_REPO" bundle verify \
    "$TEMP_BUNDLE"

  mv "$TEMP_BUNDLE" "$BUNDLE_PATH"
fi

echo
echo "===== Bundle information ====="
git bundle list-heads "$BUNDLE_PATH"
ls -lh "$BUNDLE_PATH"
du -h "$BUNDLE_PATH"

echo
echo "===== Restore only from bundle ====="
rm -rf "$RESTORED_REPO"

git clone \
  --branch swebench-base \
  "$BUNDLE_PATH" \
  "$RESTORED_REPO"

git -C "$RESTORED_REPO" checkout \
  --detach \
  "$BASE_COMMIT"

echo
echo "===== Verify restored commit and tree ====="

EXPECTED_COMMIT="$(
  git -C "$SOURCE_REPO" rev-parse "$BASE_COMMIT"
)"

RESTORED_COMMIT="$(
  git -C "$RESTORED_REPO" rev-parse HEAD
)"

EXPECTED_TREE="$(
  git -C "$SOURCE_REPO" \
    rev-parse "${BASE_COMMIT}^{tree}"
)"

RESTORED_TREE="$(
  git -C "$RESTORED_REPO" \
    rev-parse "HEAD^{tree}"
)"

echo "expected commit: $EXPECTED_COMMIT"
echo "restored commit: $RESTORED_COMMIT"
echo "expected tree:   $EXPECTED_TREE"
echo "restored tree:   $RESTORED_TREE"

test "$EXPECTED_COMMIT" = "$RESTORED_COMMIT"
test "$EXPECTED_TREE" = "$RESTORED_TREE"

echo
echo "===== Restored working tree ====="
git -C "$RESTORED_REPO" status --short

echo
echo "===== Restored commit ====="
git -C "$RESTORED_REPO" show \
  --no-patch \
  --date=iso \
  --format='commit=%H%nparents=%P%ndate=%ad%nsubject=%s'

echo
echo "===== Offline bundle probe passed ====="
echo "bundle: $BUNDLE_PATH"
echo "finished: $(date -Iseconds)"

{
  echo "status=success"
  echo "base_commit=$RESTORED_COMMIT"
  echo "tree=$RESTORED_TREE"
  echo "bundle=$BUNDLE_PATH"
  echo "time=$(date -Iseconds)"
} > "$SUCCESS_MARKER"
