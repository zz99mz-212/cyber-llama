#!/usr/bin/env bash
# Sleep-window (quiet-hours) gate test for cyber-llama.
#
# Part A - static route matrix (no build, no model, no GPU):
#   * every inference/load route registration is wrapped by sleep_window_guard
#   * administrative/vocab routes stay unwrapped (observable during quiet hours)
#   * the guard is CPU-complete: no n_gpu_layers condition anywhere in
#     tools/server/server.cpp (CPU-only `-ngl 0` must block too)
#   * the startup preflight is unconditional
#   * the guard answers 503 with the typed NODATA reason
#   * /metrics exports the quiet-hours counters/gauges
#
# Part B - optional deterministic policy matrix (no GPU/model):
#   with --lib <libllama.so>, compiles and runs tests/cyber/test_sleep_gate.cpp
#   (boundary hours 08:59/09:00/20:59/21:00/23:30, invalid env, dev-mode and
#   env/file precedence) and checks the C ABI still exports 32 cyber_llama_*
#   symbols.
#
# Exit status: 0 all checks pass, 1 a check failed, 2 setup problem.
#
# Usage: scripts/test_sleep_window_routes.sh [--lib <libllama.so>] [server.cpp]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

LIB=""
SERVER="${REPO_ROOT}/tools/server/server.cpp"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --lib)
            [[ $# -ge 2 ]] || { echo "FAIL: --lib needs a path" >&2; exit 2; }
            LIB="$2"; shift 2 ;;
        --lib=*)
            LIB="${1#*=}"; shift ;;
        -h|--help)
            sed -n '2,30p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0 ;;
        -*)
            echo "FAIL: unknown option $1" >&2; exit 2 ;;
        *)
            SERVER="$1"; shift ;;
    esac
done

if [[ ! -f "${SERVER}" ]]; then
    echo "FAIL: server source not found: ${SERVER}" >&2
    exit 2
fi

fail=0
note_fail() { echo "FAIL: $*"; fail=1; }

# ---------------------------------------------------------------------------
# Route classification matrix
# ---------------------------------------------------------------------------
is_inference_route() {
    case "$1" in
        /completion|/completions|/v1/completions|/chat/completions|/v1/chat/completions|\
        /responses|/v1/responses|/infill|/v1/messages|/v1/messages/count_tokens|\
        /audio/transcriptions|/v1/audio/transcriptions|\
        /embedding|/embeddings|/v1/embeddings|\
        /rerank|/reranking|/v1/rerank|/v1/reranking|/models/load)
            return 0 ;;
    esac
    return 1
}

# Deliberately reachable during quiet hours: observability, draining,
# vocab-only helpers and admin state endpoints.
is_admin_route() {
    case "$1" in
        /health|/v1/health|/metrics|/props|/models|/v1/models|/models/unload|\
        /tokenize|/detokenize|/apply-template|\
        /lora-adapters|/slots|/slots/:id_slot|/cors-proxy|/tools)
            return 0 ;;
    esac
    return 1
}

expected_inference_routes=(
    /completion /completions /v1/completions /chat/completions /v1/chat/completions
    /responses /v1/responses /v1/audio/transcriptions /audio/transcriptions
    /v1/messages /v1/messages/count_tokens /infill
    /embedding /embeddings /v1/embeddings
    /rerank /reranking /v1/rerank /v1/reranking /models/load
)

declare -A seen_inference=()
declare -A seen_admin=()
n_registrations=0
n_guarded=0

while IFS= read -r line; do
    lineno="${line%%:*}"
    rest="${line#*:}"
    if [[ "${rest}" =~ ctx_http\.(get|post|put|del|patch)\ *\(\ *\"([^\"]+)\" ]]; then
        method="${BASH_REMATCH[1]}"
        path="${BASH_REMATCH[2]}"
    else
        note_fail "parser drift: unparsed ctx_http registration at line ${lineno}: ${rest}"
        continue
    fi
    n_registrations=$((n_registrations + 1))

    if is_inference_route "${path}"; then
        seen_inference["${path}"]=$(( ${seen_inference["${path}"]:-0} + 1 ))
        if grep -q 'sleep_window_guard' <<<"${rest}"; then
            n_guarded=$((n_guarded + 1))
        else
            note_fail "inference/load route ${method^^} ${path} is NOT wrapped by sleep_window_guard (line ${lineno})"
        fi
    elif is_admin_route "${path}"; then
        seen_admin["${path}"]=$(( ${seen_admin["${path}"]:-0} + 1 ))
        if grep -q 'sleep_window_guard' <<<"${rest}"; then
            note_fail "admin/vocab route ${method^^} ${path} must stay observable but is sleep-window guarded (line ${lineno})"
        fi
    else
        note_fail "unclassified ${method^^} route ${path} (line ${lineno}); classify it as inference or admin"
    fi
done < <(grep -nE 'ctx_http\.(get|post|put|del|patch) *\(' "${SERVER}")

# Every expected inference route must be registered exactly once.
for route in "${expected_inference_routes[@]}"; do
    count="${seen_inference[${route}]:-0}"
    if [[ "${count}" -ne 1 ]]; then
        note_fail "expected inference route ${route} registered once, found ${count}"
    fi
done
if [[ ${n_guarded} -ne ${#expected_inference_routes[@]} ]]; then
    note_fail "guarded inference routes ${n_guarded} != expected ${#expected_inference_routes[@]}"
fi
for route in /health /v1/health /metrics /props /models /v1/models /models/unload \
             /tokenize /detokenize /apply-template /lora-adapters /slots /slots/:id_slot; do
    if [[ "${seen_admin[${route}]:-0}" -eq 0 ]]; then
        note_fail "expected admin/vocab route ${route} to stay registered (observable)"
    fi
done

# ---------------------------------------------------------------------------
# Guard invariants
# ---------------------------------------------------------------------------
# CPU-only `-ngl 0` must not bypass the gate: no n_gpu_layers condition may
# survive anywhere in the server entry point.
if grep -q 'n_gpu_layers' "${SERVER}"; then
    note_fail "tools/server/server.cpp still conditions on n_gpu_layers; CPU-only (-ngl 0) would bypass the sleep gate"
fi

if ! grep -q 'cyber_llama_check_sleep_window' "${SERVER}"; then
    note_fail "sleep_window_guard does not call cyber_llama_check_sleep_window"
fi
n_policy_calls="$(grep -c 'cyber_llama_check_sleep_window' "${SERVER}" || true)"
if [[ "${n_policy_calls}" -lt 3 ]]; then
    note_fail "expected >=3 cyber_llama_check_sleep_window calls (request guard, /metrics, startup preflight), found ${n_policy_calls}"
fi
if ! grep -q 'res->status = 503' "${SERVER}"; then
    note_fail "sleep_window_guard does not answer 503 on refusal"
fi
if ! grep -q 'NODATA:local-model-forbidden-quiet-hours' "${SERVER}"; then
    note_fail "sleep_window_guard does not emit NODATA:local-model-forbidden-quiet-hours"
fi
if ! grep -q 'res->data = std::string("{\\"error\\":\\"") + reason_str' "${SERVER}"; then
    note_fail "sleep_window_guard does not return the typed reason in the 503 body"
fi

# The startup preflight must run before any model/router setup and return 1.
if ! awk '/^int main\(/,/server_http_context ctx_http;/' "${SERVER}" \
        | grep -q 'cyber_llama_check_sleep_window'; then
    note_fail "startup preflight does not call cyber_llama_check_sleep_window before serving"
fi
if ! awk '/^int main\(/,/server_http_context ctx_http;/' "${SERVER}" \
        | grep -q 'return 1;'; then
    note_fail "startup preflight does not fail closed (return 1)"
fi

# Quiet-hours observability on /metrics.
for metric in cyber_llama_sleep_blocked_total cyber_llama_sleep_window_active \
              cyber_llama_sleep_guard_blocking cyber_llama_sleep_dev_mode_active; do
    if ! grep -q "${metric}" "${SERVER}"; then
        note_fail "/metrics extension does not export ${metric}"
    fi
done

# Admin/vocab handlers that would otherwise wake a sleeping model (reloading
# weights) must refuse without waking during quiet hours.
SERVER_CONTEXT="$(dirname "${SERVER}")/server-context.cpp"
if [[ -f "${SERVER_CONTEXT}" ]]; then
    if ! grep -q 'queue_tasks.is_sleeping()' "${SERVER_CONTEXT}"; then
        note_fail "server-context.cpp wake-path refusal does not check queue_tasks.is_sleeping()"
    fi
    if ! grep -q 'create_response(true)' "${SERVER_CONTEXT}"; then
        note_fail "server-context.cpp wake-path refusal does not build its 503 without waking (create_response(true))"
    fi
    n_wake_checks="$(grep -c 'if (auto refusal = sleep_wake_refusal())' "${SERVER_CONTEXT}" || true)"
    if [[ "${n_wake_checks}" -lt 9 ]]; then
        note_fail "expected >=9 no-wake refusals in admin/vocab handlers, found ${n_wake_checks}"
    fi
else
    note_fail "server-context.cpp not found next to ${SERVER}"
fi

echo "static route matrix: registrations=${n_registrations} inference_guarded=${n_guarded} admin=${#seen_admin[@]}"

# ---------------------------------------------------------------------------
# Optional deterministic policy matrix (C++ unit test over libllama)
# ---------------------------------------------------------------------------
if [[ -n "${LIB}" ]]; then
    if [[ ! -f "${LIB}" ]]; then
        echo "FAIL: libllama not found: ${LIB}" >&2
        exit 2
    fi
    if ! command -v nm >/dev/null 2>&1; then
        echo "FAIL: nm is required for the ABI symbol check" >&2
        exit 2
    fi

    abi_count="$(nm -D --defined-only "${LIB}" | awk '{print $3}' | grep -c '^cyber_llama_' || true)"
    if [[ "${abi_count}" -ne 32 ]]; then
        note_fail "C ABI exports ${abi_count} cyber_llama_* symbols, expected 32"
    else
        echo "ABI: ${abi_count}/32 cyber_llama_* symbols exported"
    fi

    tmp_dir="$(mktemp -d /tmp/opencode/sleep_gate.XXXXXX)"
    trap 'rm -rf "${tmp_dir}"' EXIT
    cxx="${CXX:-c++}"
    if ! "${cxx}" -std=c++17 -O2 -Wall -Wextra \
            -o "${tmp_dir}/test_sleep_gate" \
            "${REPO_ROOT}/tests/cyber/test_sleep_gate.cpp" -ldl; then
        echo "FAIL: could not compile tests/cyber/test_sleep_gate.cpp" >&2
        exit 1
    fi
    if ! "${tmp_dir}/test_sleep_gate" --lib "${LIB}"; then
        note_fail "test_sleep_gate reported failures"
    fi
else
    echo "policy matrix: SKIPPED (pass --lib <libllama.so> to run tests/cyber/test_sleep_gate.cpp)"
fi

if [[ ${fail} -ne 0 ]]; then
    echo "RESULT: FAIL"
    exit 1
fi
echo "RESULT: PASS"
