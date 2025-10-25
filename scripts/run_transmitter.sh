#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"
PYTHON_BIN="${VENV_DIR}/bin/python"

mkdir -p /home/serveradmin/captures

exec "${PYTHON_BIN}" "${ROOT_DIR}/transmitter/transmit.py" "$@"
