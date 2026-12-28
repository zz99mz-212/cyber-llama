#!/usr/bin/env bash
# cyber-llama quiet-hours development toggle (on/off switch).
#
# Purpose: allow working on the model through RX 6600 quiet hours (21:00-09:00
# local) with an explicit, auditable switch. Default behavior stays fail-closed:
# when this toggle is OFF (or absent) the native sleep-window gate refuses with
# NODATA:local-model-forbidden-quiet-hours.
#
# State file: ${CYBER_LLAMA_DEV_MODE_FILE:-$HOME/.config/cyber-llama/dev_mode}
#   first line: "ON <utc-timestamp> <reason>" or "OFF <utc-timestamp> <reason>"
# Both cyber-llama (cyber_llama_check_sleep_window / Vulkan scheduler) and
# cyber-harness (hybrid router / bench launchers) read this file. A per-process
# CYBER_LLAMA_DEV_MODE=1|0 overrides the file (0 forces OFF).
#
# Usage:
#   cyber_llama_dev_mode.sh on [reason]
#   cyber_llama_dev_mode.sh off [reason]
#   cyber_llama_dev_mode.sh status
#   cyber_llama_dev_mode.sh toggle
set -euo pipefail

STATE_FILE="${CYBER_LLAMA_DEV_MODE_FILE:-${HOME}/.config/cyber-llama/dev_mode}"

usage() {
    cat <<'EOF'
Usage: cyber_llama_dev_mode.sh <on|off|status|toggle> [reason]

  on [reason]   Enable quiet-hours dev mode (writes ON to the state file)
  off [reason]  Disable quiet-hours dev mode (fail-closed default)
  status        Print ON/OFF and exit 0 if ON, 1 if OFF
  toggle        Flip the current state

State file: ${CYBER_LLAMA_DEV_MODE_FILE:-$HOME/.config/cyber-llama/dev_mode}
Env override: CYBER_LLAMA_DEV_MODE=1 (on) or =0 (force off for one process)
EOF
}

cmd="${1:-status}"
shift || true

write_state() {
    local state="$1"
    local reason="${2:-model-dev}"
    local dir
    dir="$(dirname "${STATE_FILE}")"
    mkdir -p "${dir}"
    chmod 700 "${dir}" 2>/dev/null || true
    local ts
    ts="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    printf '%s %s %s\n' "${state}" "${ts}" "${reason}" > "${STATE_FILE}"
    chmod 600 "${STATE_FILE}"
}

read_state_token() {
    if [[ -f "${STATE_FILE}" ]]; then
        head -n 1 "${STATE_FILE}" 2>/dev/null | awk '{print $1}' | tr '[:upper:]' '[:lower:]'
    fi
}

is_on_token() {
    case "$1" in
        1|on|true|yes) return 0 ;;
        *) return 1 ;;
    esac
}

case "${cmd}" in
    on)
        write_state ON "${1:-model-dev}"
        printf 'cyber-llama dev mode: ON  (%s)\n' "${STATE_FILE}"
        printf '  quiet-hours gate will return OK:dev-mode until switched off.\n'
        printf '  disable with: %s off\n' "$0"
        ;;
    off)
        write_state OFF "${1:-operator-off}"
        printf 'cyber-llama dev mode: OFF (%s)\n' "${STATE_FILE}"
        printf '  quiet-hours gate is fail-closed again.\n'
        ;;
    status)
        tok="$(read_state_token || true)"
        effective="${tok:-}"
        env_note=""
        if [[ -n "${CYBER_LLAMA_DEV_MODE:-}" ]]; then
            effective="${CYBER_LLAMA_DEV_MODE}"
            env_note=" (env CYBER_LLAMA_DEV_MODE=${CYBER_LLAMA_DEV_MODE} overrides file)"
        fi
        if is_on_token "${effective:-}"; then
            printf 'cyber-llama dev mode: ON  (%s)%s\n' "${STATE_FILE}" "${env_note}"
            exit 0
        else
            printf 'cyber-llama dev mode: OFF (%s)%s\n' "${STATE_FILE}" "${env_note}"
            exit 1
        fi
        ;;
    toggle)
        tok="$(read_state_token || true)"
        if is_on_token "${tok:-}"; then
            write_state OFF "toggle"
            printf 'cyber-llama dev mode: OFF (%s)\n' "${STATE_FILE}"
        else
            write_state ON "toggle"
            printf 'cyber-llama dev mode: ON  (%s)\n' "${STATE_FILE}"
        fi
        ;;
    -h|--help|help)
        usage
        ;;
    *)
        printf 'ERROR: unknown command: %s (try --help)\n' "${cmd}" >&2
        exit 2
        ;;
esac
