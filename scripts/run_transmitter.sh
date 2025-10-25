#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"
PYTHON_BIN="${VENV_DIR}/bin/python"
REQUIREMENTS_FILE="${ROOT_DIR}/transmitter/requirements.txt"
LOG_DIR="${ROOT_DIR}/logs"
LOG_FILE="${LOG_DIR}/transmitter.log"

DEFAULT_TARGET_HOST="${TRANSMITTER_TARGET_HOST:-192.168.178.141}"
DEFAULT_PIPELINE="${TRANSMITTER_CAMERA_PIPELINE:-libcamerasrc ! video/x-raw,width=640,height=480,framerate=30/1,format=RGB ! videoconvert ! video/x-raw,format=BGR ! appsink}"
DEFAULT_BACKEND="${TRANSMITTER_CAMERA_BACKEND:-gstreamer}"

has_arg() {
  local key="$1"
  shift
  for arg in "$@"; do
    if [[ "$arg" == "$key" || "$arg" == "${key}="* ]]; then
      return 0
    fi
  done
  return 1
}

if [[ ! -x "${PYTHON_BIN}" ]]; then
  if ! command -v uv >/dev/null 2>&1; then
    echo "[run_transmitter] Missing virtual environment at ${VENV_DIR} and 'uv' is not installed." >&2
    exit 1
  fi
  uv venv "${VENV_DIR}"
fi

if command -v uv >/dev/null 2>&1; then
  uv pip install \
    --python "${PYTHON_BIN}" \
    --index-url "https://www.piwheels.org/simple" \
    --only-binary=:all: \
    --no-build \
    --requirement "${REQUIREMENTS_FILE}"
fi

mkdir -p /home/serveradmin/captures
mkdir -p "${LOG_DIR}"
touch "${LOG_FILE}"
chmod 0644 "${LOG_FILE}"

cmd=("${PYTHON_BIN}" "${ROOT_DIR}/transmitter/transmit.py")

if ! has_arg "--target-host" "$@"; then
  cmd+=("--target-host" "${DEFAULT_TARGET_HOST}")
fi

if ! has_arg "--camera-pipeline" "$@"; then
  cmd+=("--camera-pipeline" "${DEFAULT_PIPELINE}")
fi

if ! has_arg "--camera-backend" "$@"; then
  cmd+=("--camera-backend" "${DEFAULT_BACKEND}")
fi

cmd+=("$@")

echo "[run_transmitter] Launching: ${cmd[*]}"
echo "[run_transmitter] Logging to ${LOG_FILE}"

set +e
stdbuf -oL -eL "${cmd[@]}" 2>&1 | tee -a "${LOG_FILE}"
exit_code="${PIPESTATUS[0]}"
set -e

exit "${exit_code}"
