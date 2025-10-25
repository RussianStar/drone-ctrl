#!/usr/bin/env bash
set -euo pipefail

RPI_BIN="${RPI_BIN:-/usr/bin/rpicam-vid}"
FFMPEG_BIN="${FFMPEG_BIN:-/usr/bin/ffmpeg}"

if [[ ! -x "${RPI_BIN}" ]]; then
  echo "[run_rpicam_stream] Missing rpicam-vid binary at ${RPI_BIN}" >&2
  exit 1
fi

if [[ ! -x "${FFMPEG_BIN}" ]]; then
  echo "[run_rpicam_stream] Missing ffmpeg binary at ${FFMPEG_BIN}" >&2
  exit 1
fi

TARGET_IP="${TARGET_IP:-192.168.178.141}"
TARGET_PORT="${TARGET_PORT:-5000}"
WIDTH="${WIDTH:-1280}"
HEIGHT="${HEIGHT:-720}"
FPS="${FPS:-30}"
INTRA="${INTRA:-5}"
PROFILE="${PROFILE:-baseline}"
ROTATION="${ROTATION:-0}"

if [[ $# -ge 1 ]]; then
  TARGET_IP="$1"
fi

if [[ $# -ge 2 ]]; then
  TARGET_PORT="$2"
fi

LOG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/logs"
LOG_FILE="${LOG_DIR}/rpicam_stream.log"

mkdir -p "${LOG_DIR}"
touch "${LOG_FILE}"
chmod 0644 "${LOG_FILE}"

echo "[run_rpicam_stream] Streaming ${WIDTH}x${HEIGHT}@${FPS} to udp://${TARGET_IP}:${TARGET_PORT}" | tee -a "${LOG_FILE}"

set +e
set -o pipefail
{
  stdbuf -oL -eL \
    "${RPI_BIN}" -n -t 0 \
      --width "${WIDTH}" \
      --height "${HEIGHT}" \
      --framerate "${FPS}" \
      --codec h264 \
      --inline \
      --intra "${INTRA}" \
      --profile "${PROFILE}" \
      --rotation "${ROTATION}" \
      --denoise cdn_off \
      -o - \
  | stdbuf -oL -eL \
      "${FFMPEG_BIN}" -re -fflags nobuffer -flags low_delay -thread_queue_size 512 \
        -f h264 -i - -c copy -f mpegts \
        "udp://${TARGET_IP}:${TARGET_PORT}?pkt_size=1316&reuse=1"
} 2>&1 | tee -a "${LOG_FILE}"
exit_code="${PIPESTATUS[0]}"
set -e
set +o pipefail

exit "${exit_code}"
