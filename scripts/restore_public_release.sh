#!/usr/bin/env bash
set -euo pipefail

REPOSITORY="${HRM_RAG_REPOSITORY:-xcli-psy/hrm-rag-swebench}"
RELEASE_TAG="${HRM_RAG_RELEASE_TAG:-artifacts-49bf983-partial-20260723}"
ARCHIVE="hrm-rag-artifacts-49bf983-partial-20260723.tar.gz"
CHECKSUM="${ARCHIVE}.sha256"
CONTENTS="${ARCHIVE}.contents.txt"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PACKAGE_DIR="${PROJECT_ROOT}/delivery/packages"
BASE_URL="https://github.com/${REPOSITORY}/releases/download/${RELEASE_TAG}"

require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "ERROR: required command not found: $1" >&2
    exit 2
  fi
}

download_file() {
  local name="$1"
  local target="${PACKAGE_DIR}/${name}"
  local temporary="${target}.part"
  echo "DOWNLOAD ${name}"
  curl \
    --fail \
    --location \
    --retry 5 \
    --retry-delay 2 \
    --output "${temporary}" \
    "${BASE_URL}/${name}"
  mv "${temporary}" "${target}"
}

require_command curl
require_command sha256sum
require_command tar
require_command python

mkdir -p "${PACKAGE_DIR}"
download_file "${CHECKSUM}"
download_file "${CONTENTS}"

EXPECTED_SHA="$(awk 'NR == 1 {print $1}' "${PACKAGE_DIR}/${CHECKSUM}")"
if [[ ! "${EXPECTED_SHA}" =~ ^[0-9a-fA-F]{64}$ ]]; then
  echo "ERROR: invalid SHA256 file" >&2
  exit 2
fi

if [ -f "${PACKAGE_DIR}/${ARCHIVE}" ] && \
  printf '%s  %s\n' "${EXPECTED_SHA}" "${PACKAGE_DIR}/${ARCHIVE}" | sha256sum -c - >/dev/null 2>&1; then
  echo "REUSE verified ${ARCHIVE}"
else
  download_file "${ARCHIVE}"
fi

printf '%s  %s\n' "${EXPECTED_SHA}" "${PACKAGE_DIR}/${ARCHIVE}" | sha256sum -c -
tar -xzf "${PACKAGE_DIR}/${ARCHIVE}" -C "${PROJECT_ROOT}"

python "${PROJECT_ROOT}/scripts/audit_pilot_readiness.py" \
  --project-root "${PROJECT_ROOT}"

echo "RESTORE_PARTIAL_RELEASE_SUCCESS"
echo "NOTE: models/hrm-code is intentionally missing and the dataset snapshot is currently empty."
