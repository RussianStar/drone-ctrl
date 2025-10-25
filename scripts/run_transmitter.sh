#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"
PYTHON_BIN="${VENV_DIR}/bin/python"
REQUIREMENTS_FILE="${ROOT_DIR}/transmitter/requirements.txt"

if ! command -v uv >/dev/null 2>&1; then
  echo "[run_transmitter] Missing 'uv' executable. Install it from https://github.com/astral-sh/uv or via 'pipx install uv'." >&2
  exit 1
fi

if [ ! -d "${VENV_DIR}" ]; then
  echo "[run_transmitter] Creating virtual environment at ${VENV_DIR}"
  uv venv "${VENV_DIR}"
fi

echo "[run_transmitter] Installing/updating transmitter dependencies"

INDEX_URL="${PIP_INDEX_URL:-https://www.piwheels.org/simple}"
EXTRA_INDEX_URL="${PIP_EXTRA_INDEX_URL:-https://pypi.org/simple}"

UV_ARGS=(
  --python "${PYTHON_BIN}"
  -r "${REQUIREMENTS_FILE}"
  --no-build
  --index-url "${INDEX_URL}"
  --only-binary=:all:
  --index-strategy
  unsafe-best-match
)
if [ -n "${EXTRA_INDEX_URL}" ]; then
  UV_ARGS+=("--extra-index-url" "${EXTRA_INDEX_URL}")
fi

uv pip install "${UV_ARGS[@]}"

mkdir -p /home/serveradmin/captures

exec "${PYTHON_BIN}" "${ROOT_DIR}/transmitter/transmit.py" "$@"
