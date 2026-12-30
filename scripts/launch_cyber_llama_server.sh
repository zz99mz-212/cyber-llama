#!/usr/bin/env bash
# Turnkey RX 6600 (Vulkan 1.4, RADV NAVI23) + Ryzen 7 2700X (Zen+, dual-CCX)
# llama-server launcher for cyber-llama.
#
# Defaults are grounded in docs/VULKAN_HPC_ARCHITECTURE.md and
# docs/CYBER_LLAMA_ARCHITECTURE.md:
#   - GGML_VK_VISIBLE_DEVICES=0 isolates GPU0 (RX 6600) from GPU1 (llvmpipe).
#   - -t 4 stays inside one 8 MiB L3 CCX for memory-bound decode.
#   - -tb 8 uses all 8 physical cores (no 2-way SMT) for compute-bound prefill.
#   - -fa on --kv-unified -cb enables unified zero-copy Zone-A prefix forks
#     and continuous batched parallel decode.
#   - --cache-type-k/v q8_0 cuts KV bytes by -46.2% vs f16 (OBSERVED Sweep C);
#     q4_k_m KV cache is blocked fail-closed per Plan 36 guard.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"
SERVER_BIN="${CYBER_LLAMA_SERVER_BIN:-${REPO_ROOT}/build/bin/llama-server}"

MODEL=""
HOST="127.0.0.1"
PORT="8080"
#   - Context size defaults to the model's trained maximum (llama-server -c 0
#     loads the full model context; e.g. 128000 for LFM2.5, not a 16k cap).
CTX="0"
PARALLEL="4"
BATCH="512"
UBATCH="512"
KV_TYPE="q8_0"
NGL="99"
THREADS="4"
THREADS_BATCH="8"
CTX_EXPLICIT=0
PARALLEL_EXPLICIT=0
BATCH_EXPLICIT=0
UBATCH_EXPLICIT=0
KV_TYPE_EXPLICIT=0
NGL_EXPLICIT=0
THREADS_EXPLICIT=0
THREADS_BATCH_EXPLICIT=0
AUTO_DIAL=1
AUTODIAL_WORKLOAD="balanced"
AUTODIAL_MIN_CTX="4096"
AUTODIAL_MIN_SLOT_CTX="${CYBER_LLAMA_AUTODIAL_MIN_SLOT_CTX:-32768}"
AUTODIAL_RESERVE_MIB="1024"
AUTODIAL_MAX_PARALLEL="8"
PROFILE_OUT="${CYBER_LLAMA_PROFILE_OUT:-${XDG_CONFIG_HOME:-${HOME}/.config}/cyber-llama/runtime_profile.json}"
FIT_BIN="${CYBER_LLAMA_FIT_BIN:-${REPO_ROOT}/build/bin/llama-fit-params}"
VK_TUNING=0
FORCE_HOUR=0
DEV_MODE=0
DRY_RUN=0
LOOP_MODE=""
LOOP_PASSES=""
LOOP_ALPHA=""
LOOP_GAMMA=""
LOOP_CORE_START=""
LOOP_CORE_END=""

usage() {
    cat <<'EOF'
Usage: launch_cyber_llama_server.sh --model <gguf> [options]

Required:
  --model <gguf>         Path to GGUF model file (required unless --help)

Options:
  --host <addr>          Bind address (default: 127.0.0.1)
  --port <N>             Listen port, 1..65535 (default: 8080)
  --ctx <N>              Context size (default: 0 = loaded from model, full trained context)
  --parallel <P>         Parallel server slots (default: 4)
  --batch <N>            Logical batch size (default: 512)
  --ubatch <N>           Physical microbatch size, <= --batch (default: 512)
  --kv-type <q8_0|f16>   K/V cache type (default: q8_0; q4_k_m blocked per Plan 36)
  --ngl <N>              GPU offload layers (default: 99)
  --threads <N>          Decode threads (default: 4; auto-dial may adjust)
  --threads-batch <N>    Prefill threads (default: 8; auto-dial may adjust)
  --auto-dial            Enable hardware/model runtime auto-dial (DEFAULT ON)
  --no-auto-dial         Disable auto-dial and use the static defaults above
  --autodial-workload <balanced|chat|long_context|batch>  Auto-dial policy
  --reserve-mib <N>      VRAM headroom reserve for auto-dial (default: 1024)
  --autodial-min-ctx <N> Minimum context before partial/CPU fallback (default: 4096)
  --autodial-min-slot-ctx <N> Minimum context tokens per parallel slot (default: 32768)
  --profile-out <path>   Persisted auto-dial profile path
  --vk-tuning            Export GGML_VK_ENABLE_MEMORY_PRIORITY=1 and
                         GGML_VK_ASYNC_USE_TRANSFER_QUEUE=1
  --loop-mode <M>        Looped transformer mode: off, banach, or rk2
  --loop-passes <1..8>   Number of looped core passes (1..8)
  --loop-alpha <float>   Residual anchor blend alpha_0 in (0.0, 1.0]
  --loop-gamma <float>   Per-pass decay gamma in (0.0, 1.0]
  --loop-core-start <N>  Core loop start layer index (>= 0)
  --loop-core-end <N>    Core loop end layer index (> core-start)
  --force-hour           Allow launch during RX 6600 quiet hours (21:00-09:00 local)
  --dev-mode             Development toggle for this invocation only: allow quiet
                         hours and export CYBER_LLAMA_DEV_MODE=1 (distinct from
                         --force-hour; receipts/gate report OK:dev-mode). The
                         persistent on/off switch is scripts/cyber_llama_dev_mode.sh
  --dry-run              Print effective environment, memory readout, and command
                         without executing llama-server
  -h, --help             Show this help and exit

Environment overrides:
  CYBER_LLAMA_SERVER_BIN Path to llama-server binary (default: <repo>/build/bin/llama-server)
EOF
}

die() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 1
}

require_value() {
    local flag="$1"
    if [[ $# -lt 2 || -z "${2:-}" ]]; then
        die "missing value for ${flag}"
    fi
}

is_pos_int() {
    [[ "$1" =~ ^[1-9][0-9]*$ ]]
}

is_nonneg_int() {
    [[ "$1" =~ ^(0|[1-9][0-9]*)$ ]]
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)
            require_value "$1" "${2:-}"
            MODEL="$2"
            shift 2
            ;;
        --model=*)
            MODEL="${1#*=}"
            shift
            ;;
        --host)
            require_value "$1" "${2:-}"
            HOST="$2"
            shift 2
            ;;
        --host=*)
            HOST="${1#*=}"
            shift
            ;;
        --port)
            require_value "$1" "${2:-}"
            PORT="$2"
            shift 2
            ;;
        --port=*)
            PORT="${1#*=}"
            shift
            ;;
        --ctx)
            require_value "$1" "${2:-}"
            CTX="$2"
            CTX_EXPLICIT=1
            shift 2
            ;;
        --ctx=*)
            CTX="${1#*=}"
            CTX_EXPLICIT=1
            shift
            ;;
        --parallel)
            require_value "$1" "${2:-}"
            PARALLEL="$2"
            PARALLEL_EXPLICIT=1
            shift 2
            ;;
        --parallel=*)
            PARALLEL="${1#*=}"
            PARALLEL_EXPLICIT=1
            shift
            ;;
        --batch)
            require_value "$1" "${2:-}"
            BATCH="$2"
            BATCH_EXPLICIT=1
            shift 2
            ;;
        --batch=*)
            BATCH="${1#*=}"
            BATCH_EXPLICIT=1
            shift
            ;;
        --ubatch)
            require_value "$1" "${2:-}"
            UBATCH="$2"
            UBATCH_EXPLICIT=1
            shift 2
            ;;
        --ubatch=*)
            UBATCH="${1#*=}"
            UBATCH_EXPLICIT=1
            shift
            ;;
        --kv-type)
            require_value "$1" "${2:-}"
            KV_TYPE="$2"
            KV_TYPE_EXPLICIT=1
            shift 2
            ;;
        --kv-type=*)
            KV_TYPE="${1#*=}"
            KV_TYPE_EXPLICIT=1
            shift
            ;;
        --ngl)
            require_value "$1" "${2:-}"
            NGL="$2"
            NGL_EXPLICIT=1
            shift 2
            ;;
        --ngl=*)
            NGL="${1#*=}"
            NGL_EXPLICIT=1
            shift
            ;;
        --threads)
            require_value "$1" "${2:-}"
            THREADS="$2"
            THREADS_EXPLICIT=1
            shift 2
            ;;
        --threads=*)
            THREADS="${1#*=}"
            THREADS_EXPLICIT=1
            shift
            ;;
        --threads-batch)
            require_value "$1" "${2:-}"
            THREADS_BATCH="$2"
            THREADS_BATCH_EXPLICIT=1
            shift 2
            ;;
        --threads-batch=*)
            THREADS_BATCH="${1#*=}"
            THREADS_BATCH_EXPLICIT=1
            shift
            ;;
        --auto-dial)
            AUTO_DIAL=1
            shift
            ;;
        --no-auto-dial)
            AUTO_DIAL=0
            shift
            ;;
        --autodial-workload)
            require_value "$1" "${2:-}"
            AUTODIAL_WORKLOAD="$2"
            shift 2
            ;;
        --autodial-workload=*)
            AUTODIAL_WORKLOAD="${1#*=}"
            shift
            ;;
        --reserve-mib)
            require_value "$1" "${2:-}"
            AUTODIAL_RESERVE_MIB="$2"
            shift 2
            ;;
        --reserve-mib=*)
            AUTODIAL_RESERVE_MIB="${1#*=}"
            shift
            ;;
        --autodial-min-ctx)
            require_value "$1" "${2:-}"
            AUTODIAL_MIN_CTX="$2"
            shift 2
            ;;
        --autodial-min-ctx=*)
            AUTODIAL_MIN_CTX="${1#*=}"
            shift
            ;;
        --autodial-min-slot-ctx)
            require_value "$1" "${2:-}"
            AUTODIAL_MIN_SLOT_CTX="$2"
            shift 2
            ;;
        --autodial-min-slot-ctx=*)
            AUTODIAL_MIN_SLOT_CTX="${1#*=}"
            shift
            ;;
        --profile-out)
            require_value "$1" "${2:-}"
            PROFILE_OUT="$2"
            shift 2
            ;;
        --profile-out=*)
            PROFILE_OUT="${1#*=}"
            shift
            ;;
        --vk-tuning)
            VK_TUNING=1
            shift
            ;;
        --loop-mode)
            require_value "$1" "${2:-}"
            LOOP_MODE="$2"
            shift 2
            ;;
        --loop-mode=*)
            LOOP_MODE="${1#*=}"
            shift
            ;;
        --loop-passes)
            require_value "$1" "${2:-}"
            LOOP_PASSES="$2"
            shift 2
            ;;
        --loop-passes=*)
            LOOP_PASSES="${1#*=}"
            shift
            ;;
        --loop-alpha)
            require_value "$1" "${2:-}"
            LOOP_ALPHA="$2"
            shift 2
            ;;
        --loop-alpha=*)
            LOOP_ALPHA="${1#*=}"
            shift
            ;;
        --loop-gamma)
            require_value "$1" "${2:-}"
            LOOP_GAMMA="$2"
            shift 2
            ;;
        --loop-gamma=*)
            LOOP_GAMMA="${1#*=}"
            shift
            ;;
        --loop-core-start)
            require_value "$1" "${2:-}"
            LOOP_CORE_START="$2"
            shift 2
            ;;
        --loop-core-start=*)
            LOOP_CORE_START="${1#*=}"
            shift
            ;;
        --loop-core-end)
            require_value "$1" "${2:-}"
            LOOP_CORE_END="$2"
            shift 2
            ;;
        --loop-core-end=*)
            LOOP_CORE_END="${1#*=}"
            shift
            ;;
        --force-hour)
            FORCE_HOUR=1
            shift
            ;;
        --dev-mode)
            DEV_MODE=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "unknown argument: $1 (try --help)"
            ;;
    esac
done

# Validate required arguments and bounds (fail closed).
[[ -n "${MODEL}" ]] || die "--model <gguf> is required (try --help)"
is_pos_int "${PORT}" && (( PORT >= 1 && PORT <= 65535 )) || die "invalid --port: ${PORT} (expected 1..65535)"
is_nonneg_int "${CTX}" || die "invalid --ctx: ${CTX} (expected non-negative integer; 0 = loaded from model)"
is_pos_int "${PARALLEL}" || die "invalid --parallel: ${PARALLEL} (expected positive integer)"
is_pos_int "${BATCH}" || die "invalid --batch: ${BATCH} (expected positive integer)"
is_pos_int "${UBATCH}" || die "invalid --ubatch: ${UBATCH} (expected positive integer)"
is_nonneg_int "${NGL}" || die "invalid --ngl: ${NGL} (expected non-negative integer)"
is_pos_int "${THREADS}" || die "invalid --threads: ${THREADS} (expected positive integer)"
is_pos_int "${THREADS_BATCH}" || die "invalid --threads-batch: ${THREADS_BATCH} (expected positive integer)"
is_nonneg_int "${AUTODIAL_RESERVE_MIB}" || die "invalid --reserve-mib: ${AUTODIAL_RESERVE_MIB}"
is_nonneg_int "${AUTODIAL_MIN_CTX}" || die "invalid --autodial-min-ctx: ${AUTODIAL_MIN_CTX}"
is_pos_int "${AUTODIAL_MIN_SLOT_CTX}" || die "invalid --autodial-min-slot-ctx: ${AUTODIAL_MIN_SLOT_CTX} (expected positive integer)"
case "${AUTODIAL_WORKLOAD}" in
    balanced|chat|long_context|batch) ;;
    *) die "invalid --autodial-workload: '${AUTODIAL_WORKLOAD}' (allowed: balanced, chat, long_context, batch)" ;;
esac
(( UBATCH <= BATCH )) || die "--ubatch (${UBATCH}) must be <= --batch (${BATCH})"

case "${KV_TYPE}" in
    q8_0|f16)
        ;;
    q4_k_m|Q4_K_M)
        die "KV cache type '${KV_TYPE}' is blocked fail-closed per Plan 36 guard; use q8_0 or f16"
        ;;
    *)
        die "invalid --kv-type: '${KV_TYPE}' (allowed: q8_0, f16; q4_k_m blocked per Plan 36 guard)"
        ;;
esac

is_unit_open_closed_float() {
    local val="$1"
    [[ "${val}" =~ ^([0-9]+(\.[0-9]+)?|\.[0-9]+)([eE][+-]?[0-9]+)?$ ]] || return 1
    awk -v v="${val}" 'BEGIN { exit (v + 0 > 0.0 && v + 0 <= 1.0) ? 0 : 1 }'
}

if [[ -n "${LOOP_MODE}" ]]; then
    case "${LOOP_MODE}" in
        off|banach|rk2)
            ;;
        *)
            die "invalid --loop-mode: '${LOOP_MODE}' (allowed: off, banach, rk2)"
            ;;
    esac
fi
if [[ -n "${LOOP_PASSES}" ]]; then
    is_pos_int "${LOOP_PASSES}" && (( LOOP_PASSES >= 1 && LOOP_PASSES <= 8 )) \
        || die "invalid --loop-passes: '${LOOP_PASSES}' (expected 1..8)"
fi
if [[ -n "${LOOP_ALPHA}" ]]; then
    is_unit_open_closed_float "${LOOP_ALPHA}" \
        || die "invalid --loop-alpha: '${LOOP_ALPHA}' (expected finite float in (0.0, 1.0])"
fi
if [[ -n "${LOOP_GAMMA}" ]]; then
    is_unit_open_closed_float "${LOOP_GAMMA}" \
        || die "invalid --loop-gamma: '${LOOP_GAMMA}' (expected finite float in (0.0, 1.0])"
fi
if [[ -n "${LOOP_CORE_START}" ]]; then
    is_nonneg_int "${LOOP_CORE_START}" \
        || die "invalid --loop-core-start: '${LOOP_CORE_START}' (expected non-negative integer)"
fi
if [[ -n "${LOOP_CORE_END}" ]]; then
    is_nonneg_int "${LOOP_CORE_END}" \
        || die "invalid --loop-core-end: '${LOOP_CORE_END}' (expected non-negative integer)"
fi
if [[ -n "${LOOP_CORE_START}" && -n "${LOOP_CORE_END}" ]]; then
    (( LOOP_CORE_START < LOOP_CORE_END )) \
        || die "--loop-core-start (${LOOP_CORE_START}) must be < --loop-core-end (${LOOP_CORE_END})"
fi

# Enforce RX 6600 quiet hours (21:00-09:00 local) unless --force-hour, --dev-mode,
# CYBER_LLAMA_DEV_MODE=1, or the persistent dev-mode toggle file is ON.
NOW_HOUR_RAW="$(date +%H)"
NOW_HOUR=$((10#${NOW_HOUR_RAW}))
NOW_STAMP="$(date '+%Y-%m-%d %H:%M:%S %Z')"
QUIET_HOURS=0
if (( NOW_HOUR >= 21 || NOW_HOUR < 9 )); then
    QUIET_HOURS=1
fi

dev_mode_token_truthy() {
    case "$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')" in
        1|on|true|yes) return 0 ;;
        *) return 1 ;;
    esac
}

dev_mode_state_on() {
    local f="${CYBER_LLAMA_DEV_MODE_FILE:-${HOME}/.config/cyber-llama/dev_mode}"
    [[ -f "${f}" ]] || return 1
    local tok
    tok="$(head -n 1 "${f}" 2>/dev/null | awk '{print $1}')"
    dev_mode_token_truthy "${tok}"
}

DEV_MODE_ACTIVE=0
if (( DEV_MODE == 1 )); then
    DEV_MODE_ACTIVE=1
elif [[ -n "${CYBER_LLAMA_DEV_MODE:-}" ]]; then
    if dev_mode_token_truthy "${CYBER_LLAMA_DEV_MODE}"; then
        DEV_MODE_ACTIVE=1
    fi
elif dev_mode_state_on; then
    DEV_MODE_ACTIVE=1
fi

if (( QUIET_HOURS == 1 && FORCE_HOUR == 0 && DEV_MODE_ACTIVE == 0 )); then
    printf 'REFUSED: RX 6600 quiet hours active (21:00-09:00 local; current=%s). Pass --dev-mode, run scripts/cyber_llama_dev_mode.sh on, or pass --force-hour to override.\n' "${NOW_STAMP}" >&2
    exit 2
fi

# Always isolate RX 6600 (GPU0) from llvmpipe (GPU1).
export GGML_VK_VISIBLE_DEVICES=0
# Opt-in continuous-batching scheduler gates (user env overrides, including
# =0 to disable, are preserved). Thermal sensor enforcement is not forced.
export CYBER_LLAMA_SERVER_SCHEDULER="${CYBER_LLAMA_SERVER_SCHEDULER:-1}"
export CYBER_LLAMA_NEXTGEN_SCHED="${CYBER_LLAMA_NEXTGEN_SCHED:-0}"
export CYBER_LLAMA_SERVER_SCHEDULER_MAX_SLOTS="${CYBER_LLAMA_SERVER_SCHEDULER_MAX_SLOTS:-4}"
if (( VK_TUNING == 1 )); then
    export GGML_VK_ENABLE_MEMORY_PRIORITY=1
    export GGML_VK_ASYNC_USE_TRANSFER_QUEUE=1
fi
if (( FORCE_HOUR == 1 )); then
    export CYBER_LLAMA_ALLOW_SLEEP_WINDOW=1
fi
if (( DEV_MODE_ACTIVE == 1 )); then
    export CYBER_LLAMA_DEV_MODE=1
fi
if [[ -n "${LOOP_MODE}" ]]; then
    export CYBER_LLAMA_LOOP_MODE="${LOOP_MODE}"
fi
if [[ -n "${LOOP_PASSES}" ]]; then
    export CYBER_LLAMA_LOOP_PASSES="${LOOP_PASSES}"
fi
if [[ -n "${LOOP_ALPHA}" ]]; then
    export CYBER_LLAMA_LOOP_ALPHA="${LOOP_ALPHA}"
fi
if [[ -n "${LOOP_GAMMA}" ]]; then
    export CYBER_LLAMA_LOOP_GAMMA="${LOOP_GAMMA}"
fi
if [[ -n "${LOOP_CORE_START}" ]]; then
    export CYBER_LLAMA_LOOP_CORE_START="${LOOP_CORE_START}"
fi
if [[ -n "${LOOP_CORE_END}" ]]; then
    export CYBER_LLAMA_LOOP_CORE_END="${LOOP_CORE_END}"
fi

# Hardware/model runtime auto-dial (default on). Explicit CLI shape flags win.
AUTODIAL_OK=0
AUTODIAL_STATE="NODATA:not-run"
if (( AUTO_DIAL == 1 )); then
    AUTODIAL_PY="${SCRIPT_DIR}/cyber_llama_autodial.py"
    if [[ -f "${AUTODIAL_PY}" ]] && command -v python3 >/dev/null 2>&1; then
        DIAL_ARGS=(
            "${AUTODIAL_PY}"
            --model "${MODEL}"
            --fit-bin "${FIT_BIN}"
            --workload "${AUTODIAL_WORKLOAD}"
            --min-ctx "${AUTODIAL_MIN_CTX}"
            --min-slot-ctx "${AUTODIAL_MIN_SLOT_CTX}"
            --reserve-mib "${AUTODIAL_RESERVE_MIB}"
            --prefer-parallel "${PARALLEL}"
            --max-parallel "${AUTODIAL_MAX_PARALLEL}"
            --shell
        )
        if (( KV_TYPE_EXPLICIT == 0 )); then
            DIAL_ARGS+=(--kv-type auto)
        else
            DIAL_ARGS+=(--kv-type "${KV_TYPE}")
        fi
        if (( BATCH_EXPLICIT == 1 )); then DIAL_ARGS+=(--batch "${BATCH}"); fi
        if (( UBATCH_EXPLICIT == 1 )); then DIAL_ARGS+=(--ubatch "${UBATCH}"); fi
        if (( THREADS_EXPLICIT == 1 )); then DIAL_ARGS+=(--threads "${THREADS}"); fi
        if (( THREADS_BATCH_EXPLICIT == 1 )); then DIAL_ARGS+=(--threads-batch "${THREADS_BATCH}"); fi
        if [[ -n "${PROFILE_OUT}" ]] && (( DRY_RUN == 0 )); then
            DIAL_ARGS+=(--profile-out "${PROFILE_OUT}")
        fi
        DIAL_ERR="$(mktemp "${TMPDIR:-/tmp}/cyber_llama_autodial.XXXXXX" 2>/dev/null || true)"
        if DIAL_SHELL="$(python3 "${DIAL_ARGS[@]}" 2>"${DIAL_ERR:-/dev/null}")"; then
            AUTODIAL_NGL="" AUTODIAL_CTX="" AUTODIAL_PARALLEL="" AUTODIAL_BATCH=""
            AUTODIAL_UBATCH="" AUTODIAL_KV_TYPE="" AUTODIAL_THREADS=""
            AUTODIAL_THREADS_BATCH="" AUTODIAL_VULKAN_DEVICE=""
            eval "${DIAL_SHELL}"
        else
            AUTODIAL_OK=0
            AUTODIAL_STATE="NODATA:autodial-exec-failed"
        fi
        if [[ -n "${DIAL_ERR:-}" && -s "${DIAL_ERR:-/dev/null}" ]]; then
            printf 'autodial: stderr: %s\n' "$(head -n 1 "${DIAL_ERR}")"
        fi
        [[ -n "${DIAL_ERR:-}" ]] && rm -f "${DIAL_ERR}"
        if (( AUTODIAL_OK == 1 )); then
            (( CTX_EXPLICIT == 0 )) && CTX="${AUTODIAL_CTX}"
            (( PARALLEL_EXPLICIT == 0 )) && PARALLEL="${AUTODIAL_PARALLEL}"
            (( BATCH_EXPLICIT == 0 )) && BATCH="${AUTODIAL_BATCH}"
            (( UBATCH_EXPLICIT == 0 )) && UBATCH="${AUTODIAL_UBATCH}"
            (( KV_TYPE_EXPLICIT == 0 )) && KV_TYPE="${AUTODIAL_KV_TYPE}"
            (( NGL_EXPLICIT == 0 )) && NGL="${AUTODIAL_NGL}"
            (( THREADS_EXPLICIT == 0 )) && THREADS="${AUTODIAL_THREADS}"
            (( THREADS_BATCH_EXPLICIT == 0 )) && THREADS_BATCH="${AUTODIAL_THREADS_BATCH}"
            printf 'autodial: state=%s ngl=%s ctx=%s parallel=%s batch=%s ubatch=%s kv=%s threads=%s/%s\n' \
                "${AUTODIAL_STATE}" "${NGL}" "${CTX}" "${PARALLEL}" "${BATCH}" "${UBATCH}" \
                "${KV_TYPE}" "${THREADS}" "${THREADS_BATCH}"
        else
            printf 'autodial: %s; keeping static defaults\n' "${AUTODIAL_STATE}"
        fi
    else
        printf 'autodial: NODATA:autodial-script-or-python-missing; keeping static defaults\n'
    fi
fi
is_nonneg_int "${CTX}" || die "invalid dialed --ctx: ${CTX}"
is_nonneg_int "${NGL}" || die "invalid dialed --ngl: ${NGL}"
is_pos_int "${PARALLEL}" || die "invalid dialed --parallel: ${PARALLEL}"
is_pos_int "${BATCH}" || die "invalid dialed --batch: ${BATCH}"
is_pos_int "${UBATCH}" || die "invalid dialed --ubatch: ${UBATCH}"
is_pos_int "${THREADS}" || die "invalid dialed --threads: ${THREADS}"
is_pos_int "${THREADS_BATCH}" || die "invalid dialed --threads-batch: ${THREADS_BATCH}"
(( UBATCH <= BATCH )) || die "dialed --ubatch (${UBATCH}) must be <= --batch (${BATCH})"
case "${KV_TYPE}" in
    q8_0|f16) ;;
    *) die "dialed KV cache type '${KV_TYPE}' is not allowed (q8_0|f16)" ;;
esac

# Verify binary and model paths (non-dry-run fails closed).
if (( DRY_RUN == 0 )); then
    [[ -x "${SERVER_BIN}" ]] || die "llama-server binary not found or not executable: ${SERVER_BIN}"
    [[ -f "${MODEL}" ]] || die "model file not found: ${MODEL}"
fi

print_memory_readout() {
    printf -- '--- Host RAM (free -h) ---\n'
    if command -v free >/dev/null 2>&1; then
        free -h
    else
        printf 'NODATA:free-command-unavailable\n'
    fi

    printf -- '--- GPU VRAM (sysfs) ---\n'
    local found=0
    local total_file card_dir used_file vendor_file total_b used_b vendor
    for total_file in /sys/class/drm/card*/device/mem_info_vram_total; do
        [[ -r "${total_file}" ]] || continue
        found=1
        card_dir="$(dirname -- "${total_file}")"
        used_file="${card_dir}/mem_info_vram_used"
        vendor_file="${card_dir}/mem_info_vram_vendor"
        total_b="$(cat "${total_file}")"
        if [[ -r "${used_file}" ]]; then
            used_b="$(cat "${used_file}")"
        else
            used_b=""
        fi
        if [[ -r "${vendor_file}" ]]; then
            vendor="$(cat "${vendor_file}")"
        else
            vendor="unknown"
        fi
        if [[ -n "${used_b}" ]]; then
            awk -v dir="${card_dir}" -v v="${vendor}" -v t="${total_b}" -v u="${used_b}" \
                'BEGIN { printf "%s (vendor=%s): used=%.2f GiB / total=%.2f GiB (free=%.2f GiB)\n", dir, v, u/1073741824, t/1073741824, (t-u)/1073741824 }'
        else
            awk -v dir="${card_dir}" -v v="${vendor}" -v t="${total_b}" \
                'BEGIN { printf "%s (vendor=%s): total=%.2f GiB (used=NODATA:sysfs-unreadable)\n", dir, v, t/1073741824 }'
        fi
    done
    if (( found == 0 )); then
        printf 'NODATA:sysfs-vram-unavailable\n'
    fi
}

CMD=(
    "${SERVER_BIN}"
    -m "${MODEL}"
    -fa on
    --kv-unified
    -cb
    --cache-type-k "${KV_TYPE}"
    --cache-type-v "${KV_TYPE}"
    -ngl "${NGL}"
    -t "${THREADS}"
    -tb "${THREADS_BATCH}"
    -b "${BATCH}"
    -ub "${UBATCH}"
    --parallel "${PARALLEL}"
    -c "${CTX}"
    --host "${HOST}"
    --port "${PORT}"
)

printf '=== cyber-llama llama-server preset ===\n'
printf 'timestamp:        %s (quiet_hours=%d, force_hour=%d, dev_mode=%d)\n' "${NOW_STAMP}" "${QUIET_HOURS}" "${FORCE_HOUR}" "${DEV_MODE_ACTIVE}"
printf 'repo_root:        %s\n' "${REPO_ROOT}"
printf 'server_bin:       %s\n' "${SERVER_BIN}"
printf 'model:            %s\n' "${MODEL}"
if (( DRY_RUN == 1 )); then
    printf 'server_bin_state: %s\n' "$([[ -x "${SERVER_BIN}" ]] && echo executable || echo missing)"
    printf 'model_state:      %s\n' "$([[ -f "${MODEL}" ]] && echo exists || echo missing-dry-run)"
fi
printf 'endpoint:         http://%s:%s\n' "${HOST}" "${PORT}"
printf 'kv_cache:         type=%s fa=on kv_unified=on cont_batching=on\n' "${KV_TYPE}"
printf 'compute:          ngl=%s threads_decode=%s threads_prefill=%s batch=%s ubatch=%s parallel=%s ctx=%s\n' \
    "${NGL}" "${THREADS}" "${THREADS_BATCH}" "${BATCH}" "${UBATCH}" "${PARALLEL}" "${CTX}"
if (( AUTO_DIAL == 1 )); then
    printf 'autodial:         state=%s profile=%s\n' "${AUTODIAL_STATE}" "${PROFILE_OUT}"
fi
printf 'env:              GGML_VK_VISIBLE_DEVICES=%s CYBER_LLAMA_SERVER_SCHEDULER=%s CYBER_LLAMA_NEXTGEN_SCHED=%s CYBER_LLAMA_SERVER_SCHEDULER_MAX_SLOTS=%s' \
    "${GGML_VK_VISIBLE_DEVICES}" "${CYBER_LLAMA_SERVER_SCHEDULER}" "${CYBER_LLAMA_NEXTGEN_SCHED}" "${CYBER_LLAMA_SERVER_SCHEDULER_MAX_SLOTS}"
if (( VK_TUNING == 1 )); then
    printf ' GGML_VK_ENABLE_MEMORY_PRIORITY=%s GGML_VK_ASYNC_USE_TRANSFER_QUEUE=%s' \
        "${GGML_VK_ENABLE_MEMORY_PRIORITY}" "${GGML_VK_ASYNC_USE_TRANSFER_QUEUE}"
fi
if (( FORCE_HOUR == 1 )); then
    printf ' CYBER_LLAMA_ALLOW_SLEEP_WINDOW=%s' "${CYBER_LLAMA_ALLOW_SLEEP_WINDOW}"
fi
if (( DEV_MODE_ACTIVE == 1 )); then
    printf ' CYBER_LLAMA_DEV_MODE=%s' "${CYBER_LLAMA_DEV_MODE}"
fi
if [[ -n "${LOOP_MODE}" ]]; then
    printf ' CYBER_LLAMA_LOOP_MODE=%s' "${CYBER_LLAMA_LOOP_MODE}"
fi
if [[ -n "${LOOP_PASSES}" ]]; then
    printf ' CYBER_LLAMA_LOOP_PASSES=%s' "${CYBER_LLAMA_LOOP_PASSES}"
fi
if [[ -n "${LOOP_ALPHA}" ]]; then
    printf ' CYBER_LLAMA_LOOP_ALPHA=%s' "${CYBER_LLAMA_LOOP_ALPHA}"
fi
if [[ -n "${LOOP_GAMMA}" ]]; then
    printf ' CYBER_LLAMA_LOOP_GAMMA=%s' "${CYBER_LLAMA_LOOP_GAMMA}"
fi
if [[ -n "${LOOP_CORE_START}" ]]; then
    printf ' CYBER_LLAMA_LOOP_CORE_START=%s' "${CYBER_LLAMA_LOOP_CORE_START}"
fi
if [[ -n "${LOOP_CORE_END}" ]]; then
    printf ' CYBER_LLAMA_LOOP_CORE_END=%s' "${CYBER_LLAMA_LOOP_CORE_END}"
fi
printf '\n'

print_memory_readout

printf -- '--- Effective Command ---\n'
printf '%q ' "${CMD[@]}"
printf '\n'

if (( DRY_RUN == 1 )); then
    printf 'DRY-RUN: exiting 0 without starting llama-server.\n'
    exit 0
fi

exec "${CMD[@]}"
