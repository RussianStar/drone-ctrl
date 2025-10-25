#!/usr/bin/env bash
# Universal entrypoint for onboard-cpu services. If no arguments are provided,
# the transmitter pipeline is launched via scripts/run_transmitter.sh.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_TARGET="${REPO_ROOT}/scripts/run_transmitter.sh"
TARGET="${ENTRYPOINT_TARGET:-${DEFAULT_TARGET}}"

if [[ $# -gt 0 ]]; then
  exec "$TARGET" "$@"
else
  exec "$TARGET"
fi
