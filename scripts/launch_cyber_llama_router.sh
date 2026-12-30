#!/usr/bin/env bash
# cyber-llama multi-model router launcher.
# Discovers local GGUF models, auto-dials per-model presets, and starts
# llama-server in router mode so requests route by "model" and models load on
# demand (models-max=1 keeps within an 8 GB RX 6600).
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"
SERVER_BIN="${CYBER_LLAMA_SERVER_BIN:-${REPO_ROOT}/build/bin/llama-server}"
HOST="127.0.0.1"
PORT="8080"
MODELS_ROOT="${CYBER_LLAMA_MODELS_ROOT:-${HOME}/.lmstudio/models}"
MODELS_DIR="${CYBER_LLAMA_ROUTER_MODELS_DIR:-${XDG_CONFIG_HOME:-${HOME}/.config}/cyber-llama/router/models}"
PRESET_OUT="${CYBER_LLAMA_ROUTER_PRESET:-${XDG_CONFIG_HOME:-${HOME}/.config}/cyber-llama/router/models.ini}"
OVERRIDES_INI="${CYBER_LLAMA_ROUTER_OVERRIDES:-}"
JSON_OUT="${CYBER_LLAMA_ROUTER_MANIFEST:-${XDG_CONFIG_HOME:-${HOME}/.config}/cyber-llama/router/models.json}"
MODELS_MAX="${CYBER_LLAMA_ROUTER_MODELS_MAX:-1}"
RESERVE_MIB="${CYBER_LLAMA_ROUTER_RESERVE_MIB:-1024}"
MAX_CTX="${CYBER_LLAMA_ROUTER_MAX_CTX:-0}"
MIN_SLOT_CTX="${CYBER_LLAMA_ROUTER_MIN_SLOT_CTX:-${CYBER_LLAMA_AUTODIAL_MIN_SLOT_CTX:-32768}}"
# Opt-in continuous-batching scheduler gates for router child models.
# Users can override any of these (e.g. set to 0 to disable). Thermal sensor
# enforcement is intentionally not forced here.
export CYBER_LLAMA_SERVER_SCHEDULER="${CYBER_LLAMA_SERVER_SCHEDULER:-1}"
export CYBER_LLAMA_NEXTGEN_SCHED="${CYBER_LLAMA_NEXTGEN_SCHED:-0}"
export CYBER_LLAMA_SERVER_SCHEDULER_MAX_SLOTS="${CYBER_LLAMA_SERVER_SCHEDULER_MAX_SLOTS:-4}"
DEV_MODE=0
FORCE_HOUR=0
NO_REFRESH=0
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: launch_cyber_llama_router.sh [options]
  --host <addr>          Bind address (default 127.0.0.1)
  --port <N>             Listen port (default 8080)
  --models-root <dir>    Root to scan for GGUF models (default ~/.lmstudio/models)
  --models-dir <dir>     Managed symlink dir for router models
  --preset-out <ini>     Generated preset INI
  --overrides <ini>      Optional per-model override INI merged over auto-dial
                         (default: <preset stem>.overrides.ini next to preset)
  --models-max <N>       Max simultaneously loaded models (default 1)
  --reserve-mib <N>      Per-model VRAM reserve for auto-dial (default 1024)
  --max-ctx <N>          Optional auto-dial context cap (0 = uncapped)
  --min-slot-ctx <N>     Minimum context tokens per parallel slot (default 32768)
  --dev-mode             Allow quiet hours (sets CYBER_LLAMA_DEV_MODE=1)
  --force-hour           Allow quiet hours (CYBER_LLAMA_ALLOW_SLEEP_WINDOW=1)
  --no-refresh           Do not regenerate per-model presets
  --dry-run              Print effective command only (no refresh/write)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --host) HOST="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --models-root) MODELS_ROOT="$2"; shift 2 ;;
        --models-dir) MODELS_DIR="$2"; shift 2 ;;
        --preset-out) PRESET_OUT="$2"; shift 2 ;;
        --overrides) OVERRIDES_INI="$2"; shift 2 ;;
        --models-max) MODELS_MAX="$2"; shift 2 ;;
        --reserve-mib) RESERVE_MIB="$2"; shift 2 ;;
        --max-ctx) MAX_CTX="$2"; shift 2 ;;
        --min-slot-ctx) MIN_SLOT_CTX="$2"; shift 2 ;;
        --dev-mode) DEV_MODE=1; shift ;;
        --force-hour) FORCE_HOUR=1; shift ;;
        --no-refresh) NO_REFRESH=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ ! "${MIN_SLOT_CTX}" =~ ^[1-9][0-9]*$ ]]; then
    echo "invalid --min-slot-ctx: ${MIN_SLOT_CTX} (expected positive integer)" >&2
    exit 2
fi

NOW_HOUR=$((10#$(date +%H)))
if (( NOW_HOUR >= 21 || NOW_HOUR < 9 )); then
    DEV_MODE_ACTIVE=0
    case "${CYBER_LLAMA_DEV_MODE:-}" in 1|on|true|yes|ON|TRUE) DEV_MODE_ACTIVE=1 ;; esac
    if [[ -f "${HOME}/.config/cyber-llama/dev_mode" ]] && head -n 1 "${HOME}/.config/cyber-llama/dev_mode" | grep -qiE '^(1|on|true|yes)'; then
        DEV_MODE_ACTIVE=1
    fi
    (( DEV_MODE == 1 )) && DEV_MODE_ACTIVE=1
    if (( FORCE_HOUR == 0 && DEV_MODE_ACTIVE == 0 )); then
        echo "REFUSED: RX 6600 quiet hours active (21:00-09:00 local). Pass --dev-mode/--force-hour or set CYBER_LLAMA_DEV_MODE=1." >&2
        exit 2
    fi
fi

export GGML_VK_VISIBLE_DEVICES=0
(( DEV_MODE == 1 )) && export CYBER_LLAMA_DEV_MODE=1
(( FORCE_HOUR == 1 )) && export CYBER_LLAMA_ALLOW_SLEEP_WINDOW=1

if (( NO_REFRESH == 0 )); then
    if (( DRY_RUN == 1 )); then
        echo "dry-run: skipping model/preset refresh"
    else
        REFRESH_ARGS=(
            --models-root "${MODELS_ROOT}"
            --models-dir "${MODELS_DIR}"
            --preset-out "${PRESET_OUT}"
            --json-out "${JSON_OUT}"
            --reserve-mib "${RESERVE_MIB}"
            --max-ctx "${MAX_CTX}"
            --min-slot-ctx "${MIN_SLOT_CTX}"
        )
        if [[ -n "${OVERRIDES_INI}" ]]; then
            REFRESH_ARGS+=( --overrides "${OVERRIDES_INI}" )
        fi
        python3 "${SCRIPT_DIR}/cyber_llama_model_router.py" "${REFRESH_ARGS[@]}"
    fi
fi

if (( DRY_RUN == 0 )) && [[ ! -x "${SERVER_BIN}" ]]; then
    echo "ERROR: llama-server binary not executable: ${SERVER_BIN}" >&2
    exit 1
fi

CMD=( "${SERVER_BIN}" --models-dir "${MODELS_DIR}" --models-preset "${PRESET_OUT}" \
      --models-max "${MODELS_MAX}" --host "${HOST}" --port "${PORT}" )
printf '=== cyber-llama router mode ===\n'
printf 'models_dir: %s\npreset: %s\nmodels_max: %s\nmin_slot_ctx: %s\n' "${MODELS_DIR}" "${PRESET_OUT}" "${MODELS_MAX}" "${MIN_SLOT_CTX}"
if [[ -n "${OVERRIDES_INI}" ]]; then printf 'overrides: %s\n' "${OVERRIDES_INI}"; fi
printf 'scheduler: CYBER_LLAMA_SERVER_SCHEDULER=%s CYBER_LLAMA_NEXTGEN_SCHED=%s CYBER_LLAMA_SERVER_SCHEDULER_MAX_SLOTS=%s\n' \
    "${CYBER_LLAMA_SERVER_SCHEDULER}" "${CYBER_LLAMA_NEXTGEN_SCHED}" "${CYBER_LLAMA_SERVER_SCHEDULER_MAX_SLOTS}"
printf 'command: '; printf '%q ' "${CMD[@]}"; printf '\n'
if (( DRY_RUN == 1 )); then echo 'DRY-RUN'; exit 0; fi
exec "${CMD[@]}"
