#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_FILE="${ROOT_DIR}/logs/transmitter.log"

if [[ ! -f "${LOG_FILE}" ]]; then
  echo "[show_transmitter_logs] No log file found at ${LOG_FILE}" >&2
  echo "Launch the transmitter at least once before streaming logs." >&2
  exit 1
fi

exec tail -f "${LOG_FILE}"
