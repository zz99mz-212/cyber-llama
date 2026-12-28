// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module vulkan_scheduler; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#include "cyber_llama/vulkan_scheduler.hpp"

#include "cyber_llama/floquet_scheduler.hpp"
#include "cyber_llama/plasma_scheduler.hpp"
#include "cyber_llama/resource_planner.hpp"
#include "cyber_llama/thermal_power_governor.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cyber_llama::sched {

// Opt-in next-generation policy state. Only allocated on the first tick with
// CYBER_LLAMA_NEXTGEN_SCHED=1, so the default path pays nothing for it.
struct NextgenState {
    NextgenState(plan::PlannerConfig pc,
                 thermal_governor::GovernorConfig gc,
                 floquet::FloquetConfig fc)
        : planner(pc), governor(gc), floquet(fc) {}

    plan::ResourcePlanner                 planner;
    thermal_governor::ThermalPowerGovernor governor;
    floquet::FloquetScheduler             floquet;

    std::unordered_set<uint64_t>           planner_ids;
    std::unordered_map<uint64_t, uint32_t> planner_ctx; // req_id -> mirrored context
    std::unordered_set<uint64_t>           floquet_ids; // prefill-needing mirror
};

namespace {

constexpr const char* kRefusalQuietHours = "NODATA:local-model-forbidden-quiet-hours";
constexpr const char* kRefusalVram       = "NODATA:vram-exhausted";
constexpr const char* kRefusalInvalidSleepStart = "NODATA:invalid-sleep-start-hour";
constexpr const char* kRefusalInvalidSleepEnd   = "NODATA:invalid-sleep-end-hour";
constexpr uint32_t    kDefaultQuietStartHour    = 21u;
constexpr uint32_t    kDefaultQuietEndHour      = 9u;

struct QuietWindow {
    uint32_t    start = kDefaultQuietStartHour;
    uint32_t    end   = kDefaultQuietEndHour;
    const char* invalid_reason = nullptr;
};

enum class HourEnvState {
    Unset,
    Valid,
    Invalid,
};

// Strict 0..23 hour env parser, matching cyber_llama_check_sleep_window():
// empty/unset -> Unset, non-digits or >23 -> Invalid (never a silent default).
HourEnvState read_hour_env_strict(const char * env_name, uint32_t & out_hour) {
    const char * raw = env_name ? std::getenv(env_name) : nullptr;
    if (raw == nullptr || raw[0] == '\0') {
        return HourEnvState::Unset;
    }
    uint32_t val = 0u;
    for (const char * p = raw; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return HourEnvState::Invalid;
        }
        val = val * 10u + static_cast<uint32_t>(*p - '0');
        if (val > 23u) {
            return HourEnvState::Invalid;
        }
    }
    out_hour = val;
    return HourEnvState::Valid;
}

// Resolve the quiet-hours window with the same precedence as
// cyber_llama_check_sleep_window(): explicit (non-default) SchedulerConfig
// window > CYBER_LLAMA_SLEEP_START/END > defaults (21:00, 09:00).
// Invalid env values are reported via invalid_reason and never defaulted.
QuietWindow resolve_quiet_window(const SchedulerConfig & cfg) {
    QuietWindow w;
    if (cfg.quiet_start_hour != kDefaultQuietStartHour ||
            cfg.quiet_end_hour != kDefaultQuietEndHour) {
        w.start = cfg.quiet_start_hour;
        w.end   = cfg.quiet_end_hour;
        return w;
    }
    uint32_t env_hour = 0u;
    const HourEnvState start_state = read_hour_env_strict("CYBER_LLAMA_SLEEP_START", env_hour);
    if (start_state == HourEnvState::Invalid) {
        w.invalid_reason = kRefusalInvalidSleepStart;
        return w;
    }
    if (start_state == HourEnvState::Valid) {
        w.start = env_hour;
    }
    const HourEnvState end_state = read_hour_env_strict("CYBER_LLAMA_SLEEP_END", env_hour);
    if (end_state == HourEnvState::Invalid) {
        w.invalid_reason = kRefusalInvalidSleepEnd;
        return w;
    }
    if (end_state == HourEnvState::Valid) {
        w.end = env_hour;
    }
    return w;
}

bool in_quiet_window(uint32_t start_hour, uint32_t end_hour, uint32_t local_hour) noexcept {
    const uint32_t h = local_hour % 24u;
    const uint32_t s = start_hour % 24u;
    const uint32_t e = end_hour % 24u;
    if (s == e) {
        return false;
    }
    if (s < e) {
        return h >= s && h < e;
    }
    return h >= s || h < e;
}

// Strict one-shot override: only the exact value "1" counts (mirrors ext).
bool allow_sleep_window_env() {
    const char * raw = std::getenv("CYBER_LLAMA_ALLOW_SLEEP_WINDOW");
    return raw != nullptr && std::string(raw) == "1";
}

// Mirrors cyber_llama_check_sleep_window's development toggle: an explicit
// on/off switch for working on the model through quiet hours. Fail-closed by
// default (env unset + no state file => false).
bool dev_mode_token_truthy(std::string s) {
    size_t a = 0;
    size_t b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) {
        ++a;
    }
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) {
        --b;
    }
    std::string t;
    t.reserve(b - a);
    for (size_t i = a; i < b; ++i) {
        t.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(s[i]))));
    }
    return t == "1" || t == "on" || t == "true" || t == "yes";
}

bool dev_mode_active() {
    if (const char * raw = std::getenv("CYBER_LLAMA_DEV_MODE")) {
        if (raw[0] != '\0') {
            return dev_mode_token_truthy(raw);
        }
    }
    std::string path;
    if (const char * path_env = std::getenv("CYBER_LLAMA_DEV_MODE_FILE")) {
        if (path_env[0] != '\0') {
            path = path_env;
        }
    }
    if (path.empty()) {
        const char * home = std::getenv("HOME");
        if (!home || home[0] == '\0') {
            return false;
        }
        path = std::string(home) + "/.config/cyber-llama/dev_mode";
    }
    std::ifstream f(path);
    if (!f.good()) {
        return false;
    }
    std::string line;
    if (!std::getline(f, line)) {
        return false;
    }
    const size_t sp = line.find_first_of(" \t\r\n");
    if (sp != std::string::npos) {
        line.resize(sp);
    }
    return dev_mode_token_truthy(line);
}

uint64_t saturating_mul_u64(uint64_t a, uint64_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a * b;
}

uint32_t round_down_pow2_cap(uint64_t slots, uint32_t max_cap) noexcept {
    const uint64_t bounded = std::min<uint64_t>(slots, static_cast<uint64_t>(max_cap));
    if (bounded >= 8u) {
        return 8u;
    }
    if (bounded >= 4u) {
        return 4u;
    }
    if (bounded >= 2u) {
        return 2u;
    }
    if (bounded >= 1u) {
        return 1u;
    }
    return 0u;
}

bool needs_prefill(const SessionRequest& s) noexcept {
    return !s.done && s.prefilled_tokens < s.prompt_tokens;
}

bool ready_for_decode(const SessionRequest& s) noexcept {
    return !s.done && s.prefilled_tokens >= s.prompt_tokens && s.decoded_tokens < s.decode_budget;
}

struct PrefixGroupSummary {
    std::string prefix_hash;
    size_t      count           = 0;
    bool        has_interactive = false;
    uint64_t    min_req_id      = std::numeric_limits<uint64_t>::max();
};

bool better_group(const PrefixGroupSummary& a, const PrefixGroupSummary& b) noexcept {
    if (a.count != b.count) {
        return a.count > b.count;
    }
    if (a.has_interactive != b.has_interactive) {
        return a.has_interactive;
    }
    return a.min_req_id < b.min_req_id;
}

void set_error(std::string* err, const char* msg) {
    if (err != nullptr) {
        *err = msg;
    }
}

// ---- next-generation opt-in helpers ---------------------------------------

constexpr uint32_t kNextgenMaxPlasmaQueue = 64u;

// Exact one-shot gate, mirroring CYBER_LLAMA_ALLOW_SLEEP_WINDOW: only "1".
bool nextgen_sched_enabled() {
    const char * raw = std::getenv("CYBER_LLAMA_NEXTGEN_SCHED");
    return raw != nullptr && std::string(raw) == "1";
}

uint64_t saturating_add_u64(uint64_t a, uint64_t b) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a + b;
}

plan::PlannerConfig make_planner_config(const SchedulerConfig & cfg, const QuietWindow & w) {
    plan::PlannerConfig p;
    p.max_parallel_slots = std::max(1u, std::min(cfg.max_parallel_sessions, 8u));
    p.vram_usable_fraction = (std::isfinite(cfg.vram_usable_fraction) &&
                              cfg.vram_usable_fraction > 0.0)
        ? std::min(cfg.vram_usable_fraction, 1.0)
        : plan::kDefaultUsableVramFraction;
    p.vram_headroom_bytes = cfg.vram_headroom_bytes;
    p.compute_scratch_bytes_per_slot = plan::kDefaultScratchBytesPerSlot;
    // Per-request context is charged during admission; the reference slot cost
    // only bounds the tick cap, so one token keeps it from pre-empting the
    // scheduler's own kv*ctx cap ladder.
    p.reference_context_tokens = 1u;
    p.reference_loops = 1u;
    p.quiet_start_hour = w.start % 24u;
    p.quiet_end_hour = w.end % 24u;
    // The scheduler's quiet-hours gate runs first and already applied the
    // override/dev-mode precedence for this tick; the planner must not
    // re-litigate an authorized tick.
    p.force_allow_quiet_hours = true;
    p.dev_mode = false;
    p.max_loop_kv_ratio = plan::kDefaultMaxLoopKvRatio;
    p.adaptive_ema_alpha = 0.2;
    return p;
}

thermal_governor::GovernorConfig make_governor_config(
        const SchedulerConfig & cfg, const QuietWindow & w) {
    thermal_governor::GovernorConfig g;
    const uint32_t max_slots = std::max(1u, std::min(cfg.max_parallel_sessions, 8u));
    g.max_parallel_slots = max_slots;
    g.warn_parallel_slots = std::max(1u, max_slots / 2u);
    g.throttle_parallel_slots = std::max(1u, max_slots / 4u);
    // Quiet-hours throttling is owned by the scheduler gate; when an override
    // admits a quiet tick the thermal layer keeps the full policy.
    g.quiet_hours_parallel_slots = max_slots;
    g.quiet_start_hour = w.start % 24u;
    g.quiet_end_hour = w.end % 24u;
    // The scheduler's sleep gate runs first and is authoritative; when it
    // admits a quiet tick (override/dev mode) the thermal layer must not deny
    // it again. The tag is the explicit operator-visible override identity.
    g.allow_quiet_hours = true;
    g.quiet_override_tag = "scheduler-sleep-gate";
    return g;
}

floquet::FloquetConfig make_floquet_config() {
    floquet::FloquetConfig f;
    f.max_slots = 64u;    // prefill mirror only; batch width is not the constraint
    f.max_queue = 256u;   // bounded mirror of prefill-needing sessions
    f.period_ticks = 2u;  // drive period for the subharmonic prefill cadence
    f.fairness_cap = 64u; // no per-prefix starvation inside the mirror
    return f;
}

plasma::PlasmaConfig make_plasma_config(
        const SchedulerConfig & cfg,
        const QuietWindow & w,
        uint64_t kv_capacity_bytes,
        uint32_t max_slots) {
    plasma::PlasmaConfig p;
    p.max_slots = std::max(1u, max_slots);
    p.max_queue = kNextgenMaxPlasmaQueue;
    p.vram_capacity_bytes = kv_capacity_bytes > 0u ? kv_capacity_bytes : 1u;
    p.ram_capacity_bytes = p.vram_capacity_bytes;
    p.kv_bytes_per_token = cfg.kv_bytes_per_token;
    p.quiet_start_hour = w.start % 24u;
    p.quiet_end_hour = w.end % 24u;
    p.allow_quiet_hours = true; // scheduler gate owns quiet precedence
    return p;
}

// Adaptive hint policy over the planner's real runtime samples: only ever
// lowers the slot ceiling, and releases it again when pressure falls.
void nextgen_adaptive_hook(const plan::RuntimeSample & sample,
                           plan::AdaptiveTuningState & state,
                           plan::PlannerConfig &) {
    if (!sample.known) {
        state.suggested_parallel_slots = 1u; // unknown memory: most conservative
        return;
    }
    const double pressure = state.ema_pressure;
    uint32_t suggested = 0u; // 0 => keep the configured maximum
    if (pressure >= 0.85) {
        suggested = 1u;
    } else if (pressure >= 0.60) {
        suggested = 2u;
    } else if (pressure >= 0.35) {
        suggested = 4u;
    }
    state.suggested_parallel_slots = suggested;
}

uint32_t prefill_tier(bool same_prefix, bool interactive) noexcept {
    if (same_prefix && interactive) {
        return 0u;
    }
    if (same_prefix) {
        return 1u;
    }
    if (interactive) {
        return 2u;
    }
    return 3u;
}

uint32_t rank_in(const std::vector<uint64_t> & ids, uint64_t id) noexcept {
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] == id) {
            return static_cast<uint32_t>(i);
        }
    }
    return std::numeric_limits<uint32_t>::max();
}

// ---- canonical next-generation receipt ------------------------------------

std::string nextgen_canonical_bytes(const NextgenTickTelemetry & t) {
    std::string b;
    b += "cyber_llama.sched.nextgen.v1;";
    auto u32 = [&b](uint32_t v) { b += std::to_string(v); b.push_back(';'); };
    auto u64 = [&b](uint64_t v) { b += std::to_string(v); b.push_back(';'); };
    auto i32 = [&b](int32_t v) { b += std::to_string(v); b.push_back(';'); };
    auto str = [&b](const std::string & s) {
        b += std::to_string(s.size());
        b.push_back(':');
        b += s;
        b.push_back(';');
    };
    auto dbl = [&b](double v) {
        uint64_t bits = 0u;
        static_assert(sizeof bits == sizeof v, "requires 64-bit IEEE-754 double");
        std::memcpy(&bits, &v, sizeof bits);
        b += std::to_string(bits);
        b.push_back(';');
    };
    u32(t.enabled ? 1u : 0u);
    u32(t.vram_cap);
    i32(t.planner_status);
    str(t.planner_reason);
    u32(t.planner_cap);
    u32(t.planner_suggested_slots);
    u64(t.adaptive_samples);
    dbl(t.adaptive_pressure);
    u64(t.planner_available_kv_bytes);
    u64(t.planner_reserved_kv_bytes);
    u64(t.planner_reserved_scratch_bytes);
    u64(t.planner_reserved_total_bytes);
    u32(t.planner_admitted);
    u32(t.planner_queued);
    i32(t.thermal_state);
    i32(t.thermal_action);
    u32(t.thermal_slots);
    str(t.thermal_reason);
    str(t.thermal_receipt_sha256);
    u32(t.plasma_slots);
    u32(t.plasma_prefix_groups);
    u32(t.plasma_prefix_reuse_pairs);
    dbl(t.floquet_order_parameter);
    u32(t.floquet_locked_slots);
    u32(t.floquet_degraded ? 1u : 0u);
    u32(t.prefill_cadence_gated ? 1u : 0u);
    return b;
}

std::string compute_nextgen_receipt(const NextgenTickTelemetry & t) {
    return thermal_governor::sha256_hex(nextgen_canonical_bytes(t));
}

struct NextgenOutcome {
    bool                       ok = false;
    std::string                refusal_reason;
    uint32_t                   cap = 0;
    NextgenTickTelemetry       telemetry;
    std::unordered_set<uint64_t> admitted;
    bool                       restrict_admission = false;
    std::unordered_set<uint64_t> floquet_open;
    bool                       floquet_gate = false;
    std::vector<uint64_t>      plasma_rank_ids;
};

// Runs the opt-in policy chain for one tick. Order is deliberately
// thermal -> planner -> hints so thermal deny/NODATA and the KV budget can
// only ever remove capacity, never add it.
NextgenOutcome evaluate_nextgen(
        NextgenState & st,
        const SchedulerConfig & cfg,
        const QuietWindow & window,
        const std::vector<SessionRequest> & sessions,
        uint32_t pending_count,
        uint64_t model_weights_bytes,
        uint64_t vram_free_bytes,
        uint32_t active_ctx_len,
        uint32_t local_hour,
        uint32_t vram_cap,
        const NextgenTickInput & in) {
    NextgenOutcome out;
    NextgenTickTelemetry & t = out.telemetry;
    t.enabled = true;
    t.vram_cap = vram_cap;

    // 1. Thermal/power governor: authoritative deny/throttle, fail closed on
    //    unreadable or invalid sensors (typed NODATA, zero admissions).
    thermal_governor::TelemetryReading reading;
    reading.origin = thermal_governor::TelemetryOrigin::Injected;
    reading.timestamp_ms = in.thermal_timestamp_ms;
    if (in.has_thermal_reading) {
        reading.cpu_temp.readable = in.cpu_temp_readable;
        reading.cpu_temp.celsius = in.cpu_temp_celsius;
        reading.gpu_temp.readable = in.gpu_temp_readable;
        reading.gpu_temp.celsius = in.gpu_temp_celsius;
        reading.power.readable = in.power_readable;
        reading.power.watts = in.power_watts;
        reading.power.source = thermal_governor::PowerSource::Unknown;
        reading.throttle_flags = in.throttle_flags;
    }
    const thermal_governor::GovernorDecision td =
        st.governor.evaluate(reading, in.thermal_route, local_hour % 24u);
    t.thermal_state = static_cast<int32_t>(td.state);
    t.thermal_action = static_cast<int32_t>(td.action);
    t.thermal_slots = td.effective_parallel_slots;
    t.thermal_reason = td.reason;
    t.thermal_receipt_sha256 = td.receipt_sha256;
    if (thermal_governor::governor_status_is_nodata(td.status)) {
        out.refusal_reason = td.reason.empty()
            ? thermal_governor::governor_status_reason(td.status)
            : td.reason;
        return out;
    }
    if (td.action == thermal_governor::AdmissionAction::Deny ||
        td.effective_parallel_slots == 0u) {
        out.refusal_reason = "NODATA:thermal-deny";
        return out;
    }

    // 2. Resource planner: per-request KV + scratch admission and cap.
    std::unordered_set<uint64_t> live_ids;
    for (const auto & s : sessions) {
        if (!s.done) {
            live_ids.insert(s.req_id);
        }
    }
    for (const auto & s : sessions) {
        if (s.done) {
            continue;
        }
        auto it = st.planner_ctx.find(s.req_id);
        if (it != st.planner_ctx.end() && it->second != active_ctx_len) {
            st.planner.cancel(s.req_id);
            st.planner_ids.erase(s.req_id);
            st.planner_ctx.erase(it);
        }
        if (st.planner_ids.count(s.req_id) == 0u) {
            plan::SlotRequest req;
            req.req_id = s.req_id;
            req.prefix_hash = s.prefix_hash;
            req.context_tokens = active_ctx_len;
            req.priority = s.is_interactive ? 1u : 0u;
            req.interactive = s.is_interactive;
            req.n_loops = 1u;
            if (st.planner.submit(req) == plan::PlannerStatus::Ok) {
                st.planner_ids.insert(s.req_id);
                st.planner_ctx[s.req_id] = active_ctx_len;
            }
        }
    }
    for (auto it = st.planner_ids.begin(); it != st.planner_ids.end();) {
        if (live_ids.count(*it) == 0u) {
            st.planner.complete(*it);
            st.planner_ctx.erase(*it);
            it = st.planner_ids.erase(it);
        } else {
            ++it;
        }
    }

    // Map the scheduler's single kv_bytes_per_token into a validated KvShape:
    // K+V, 32-bit elements, one kv head; layers/head_dim are chosen so the
    // planner's per-token estimate is >= the scheduler's own accounting.
    plan::KvShape shape;
    {
        const uint64_t kv = cfg.kv_bytes_per_token;
        const uint64_t bytes_per_layer_max = 8ull * 4096ull; // 32-bit K+V, head_dim cap
        uint64_t layers64 = (kv + bytes_per_layer_max - 1u) / bytes_per_layer_max;
        layers64 = std::max<uint64_t>(1u, std::min<uint64_t>(1024u, layers64));
        shape.n_layers = static_cast<uint32_t>(layers64);
        shape.n_kv_heads = 1u;
        uint64_t dim64 = (kv + 8ull * layers64 - 1u) / (8ull * layers64);
        dim64 = std::max<uint64_t>(1u, std::min<uint64_t>(4096u, dim64));
        shape.head_dim = static_cast<uint32_t>(dim64);
        shape.kv_element_bits = 32u;
        shape.max_context_tokens = std::max(1u, active_ctx_len);
        shape.loopable_layers = 0u;
        shape.kv_shared_policy = dynarch::KvSharedPolicy::Shared;
        shape.hop_supported = false;
    }

    plan::MemorySnapshot mem;
    mem.known = true;
    mem.vram_free_bytes = vram_free_bytes;
    mem.vram_total_bytes = 0u;
    mem.model_weights_bytes = model_weights_bytes;

    const plan::PlannerDecision d = st.planner.plan_tick(mem, shape, local_hour);
    t.planner_status = static_cast<int32_t>(d.status);
    t.planner_reason = d.reason;
    t.planner_cap = d.effective_parallel_cap;
    t.planner_available_kv_bytes = d.available_for_kv_bytes;
    t.planner_reserved_kv_bytes = d.reserved_kv_bytes;
    t.planner_reserved_scratch_bytes = d.reserved_scratch_bytes;
    t.planner_reserved_total_bytes = d.reserved_total_bytes;
    t.planner_admitted = static_cast<uint32_t>(d.admitted_ids.size());
    t.planner_queued = static_cast<uint32_t>(d.queued_ids.size());
    if (d.status != plan::PlannerStatus::Ok) {
        out.refusal_reason = d.reason.empty()
            ? plan::planner_status_reason(d.status)
            : d.reason;
        return out;
    }
    if (pending_count > 0u && d.admitted_ids.empty()) {
        out.refusal_reason = plan::planner_status_reason(plan::PlannerStatus::InsufficientMemory);
        return out;
    }
    out.restrict_admission = pending_count > 0u;
    for (uint64_t id : d.admitted_ids) {
        out.admitted.insert(id);
    }

    // 3. Adaptive hint from the planner's real runtime sample (KV+scratch use
    //    against the KV budget, not model weights).
    plan::RuntimeSample sample;
    sample.known = true;
    sample.vram_free_bytes = vram_free_bytes;
    sample.usable_vram_bytes = d.available_for_kv_bytes;
    sample.reserved_bytes = saturating_add_u64(d.reserved_kv_bytes, d.reserved_scratch_bytes);
    st.planner.record_runtime_sample(sample);
    const plan::AdaptiveTuningState as = st.planner.adaptive_state();
    t.planner_suggested_slots = as.suggested_parallel_slots;
    t.adaptive_samples = as.samples;
    t.adaptive_pressure = as.ema_pressure;

    // 4. Cap: min(vram ladder, planner cap, thermal slots), kept on the
    //    {8,4,2,1,0} ladder.
    uint32_t cap = std::min(vram_cap, d.effective_parallel_cap);
    cap = std::min(cap, td.effective_parallel_slots);
    cap = round_down_pow2_cap(cap, 8u);
    if (cap == 0u) {
        out.refusal_reason = plan::planner_status_reason(plan::PlannerStatus::InsufficientMemory);
        return out;
    }

    // 5. Plasma hint: advisory ordering only (never widens or narrows the
    //    authoritative cap). Bounded mirror, deterministic enqueue order.
    {
        const uint64_t kv_capacity = d.available_for_kv_bytes > 0u
            ? d.available_for_kv_bytes
            : vram_free_bytes;
        plasma::PlasmaScheduler ps(make_plasma_config(cfg, window, kv_capacity, cap));
        uint32_t mirrored = 0u;
        for (const auto & s : sessions) {
            if (s.done || mirrored >= kNextgenMaxPlasmaQueue) {
                continue;
            }
            plasma::PlasmaRequest pr;
            pr.req_id = s.req_id;
            pr.prefix_hash = s.prefix_hash;
            pr.prompt_tokens = active_ctx_len;
            pr.decode_budget = 1u;
            pr.decoded_tokens = 0u;
            pr.priority = s.is_interactive ? 1.0 : 0.0;
            pr.affinity = 0.0;
            pr.interactive = s.is_interactive;
            if (ps.enqueue(pr) == plasma::PlasmaStatus::Ok) {
                ++mirrored;
            }
        }
        if (mirrored > 0u) {
            const plasma::PlasmaPlan pp = ps.plan_tick(local_hour);
            if (pp.status == plasma::PlasmaStatus::Ok) {
                t.plasma_slots = pp.effective_slots;
                t.plasma_prefix_groups = pp.prefix_groups;
                t.plasma_prefix_reuse_pairs = pp.prefix_reuse_pairs;
                out.plasma_rank_ids = pp.admitted_ids;
            }
        }
    }

    // 6. Floquet hint: subharmonic prefill cadence over a bounded persistent
    //    mirror (interactive prefill k=1, background k=2, overdue fallback is
    //    the engine's own anti-starvation). Never gates decode admission.
    {
        std::unordered_set<uint64_t> prefill_live;
        for (const auto & s : sessions) {
            if (s.done || s.prefilled_tokens >= s.prompt_tokens) {
                continue;
            }
            prefill_live.insert(s.req_id);
            if (st.floquet_ids.count(s.req_id) != 0u) {
                continue;
            }
            floquet::FloquetRequest fr;
            fr.req_id = s.req_id;
            fr.prefix_hash = s.prefix_hash;
            fr.prompt_tokens = s.prompt_tokens;
            fr.decode_budget = 1u;
            fr.decoded_tokens = 0u;
            fr.priority = s.is_interactive ? 1.0 : 0.0;
            fr.interactive = s.is_interactive;
            fr.subharmonic = s.is_interactive ? 1u : 2u;
            if (st.floquet.enqueue(fr) == floquet::FloquetStatus::Ok) {
                st.floquet_ids.insert(s.req_id);
            }
        }
        for (auto it = st.floquet_ids.begin(); it != st.floquet_ids.end();) {
            if (prefill_live.count(*it) == 0u) {
                st.floquet.mark_completed(*it);
                it = st.floquet_ids.erase(it);
            } else {
                ++it;
            }
        }
        if (!st.floquet_ids.empty()) {
            const floquet::FloquetPlan fp = st.floquet.plan_tick();
            t.floquet_order_parameter = fp.order_parameter;
            t.floquet_locked_slots = fp.locked_slots;
            t.floquet_degraded = fp.degraded;
            if (fp.status == floquet::FloquetStatus::Ok) {
                out.floquet_gate = true;
                out.floquet_open.insert(fp.admitted_ids.begin(), fp.admitted_ids.end());
            }
        }
    }

    out.ok = true;
    out.cap = cap;
    return out;
}

} // namespace

bool verify_nextgen_receipt(const ScheduleTickPlan & plan) {
    if (!plan.nextgen.enabled || plan.nextgen.receipt_sha256.empty()) {
        return false;
    }
    return compute_nextgen_receipt(plan.nextgen) == plan.nextgen.receipt_sha256;
}

VulkanContinuousScheduler::VulkanContinuousScheduler(SchedulerConfig cfg)
    : cfg_(cfg) {
    cfg_.max_parallel_sessions = std::clamp(cfg_.max_parallel_sessions, 1u, 8u);
    cfg_.quiet_start_hour      = cfg_.quiet_start_hour % 24u;
    cfg_.quiet_end_hour        = cfg_.quiet_end_hour % 24u;
}

uint32_t VulkanContinuousScheduler::compute_parallel_cap(
    uint64_t model_weights_bytes,
    uint64_t vram_free_bytes,
    uint32_t active_ctx_len) const noexcept {
    if (vram_free_bytes == 0u || active_ctx_len == 0u || cfg_.kv_bytes_per_token == 0u) {
        return 0u;
    }

    if (!std::isfinite(cfg_.vram_usable_fraction) || cfg_.vram_usable_fraction <= 0.0) {
        return 0u;
    }

    const double clamped_fraction = std::min(cfg_.vram_usable_fraction, 1.0);
    const long double scaled      = static_cast<long double>(vram_free_bytes)
                                  * static_cast<long double>(clamped_fraction);
    const uint64_t usable_by_frac = (scaled >= static_cast<long double>(vram_free_bytes))
        ? vram_free_bytes
        : static_cast<uint64_t>(scaled);

    const uint64_t usable_by_headroom = (vram_free_bytes > cfg_.vram_headroom_bytes)
        ? (vram_free_bytes - cfg_.vram_headroom_bytes)
        : 0u;

    const uint64_t usable_vram = std::min(usable_by_frac, usable_by_headroom);
    if (usable_vram <= model_weights_bytes) {
        return 0u;
    }

    const uint64_t kv_budget_bytes = usable_vram - model_weights_bytes;
    const uint64_t kv_per_slot     = saturating_mul_u64(
        cfg_.kv_bytes_per_token, static_cast<uint64_t>(active_ctx_len));
    if (kv_per_slot == 0u) {
        return 0u;
    }

    const uint64_t fit_slots = kv_budget_bytes / kv_per_slot;
    return round_down_pow2_cap(fit_slots, cfg_.max_parallel_sessions);
}

bool VulkanContinuousScheduler::is_quiet_hours(uint32_t local_hour) const noexcept {
    const QuietWindow window = resolve_quiet_window(cfg_);
    if (window.invalid_reason != nullptr) {
        // Fail closed: invalid sleep env is never treated as outside the window.
        return true;
    }
    return in_quiet_window(window.start, window.end, local_hour);
}

bool VulkanContinuousScheduler::enqueue(SessionRequest req, std::string* err) {
    if (req.req_id == 0u) {
        set_error(err, "invalid req_id: must be non-zero");
        return false;
    }
    if (req.done) {
        set_error(err, "invalid request: already marked done");
        return false;
    }
    if (req.prefilled_tokens > req.prompt_tokens) {
        set_error(err, "invalid request: prefilled_tokens exceeds prompt_tokens");
        return false;
    }
    if (req.decoded_tokens > req.decode_budget) {
        set_error(err, "invalid request: decoded_tokens exceeds decode_budget");
        return false;
    }
    if (req.prefilled_tokens == req.prompt_tokens && req.decoded_tokens == req.decode_budget) {
        set_error(err, "invalid request: no remaining prefill or decode work");
        return false;
    }

    for (const auto& existing : sessions_) {
        if (existing.req_id == req.req_id) {
            set_error(err, "duplicate req_id");
            return false;
        }
    }

    req.active = false;
    sessions_.push_back(std::move(req));
    ++stats_.total_enqueued;
    return true;
}

ScheduleTickPlan VulkanContinuousScheduler::plan_tick(
    uint64_t model_weights_bytes,
    uint64_t vram_free_bytes,
    uint32_t active_ctx_len,
    uint32_t local_hour) {
    return plan_tick(model_weights_bytes, vram_free_bytes, active_ctx_len,
                     local_hour, NextgenTickInput{});
}

ScheduleTickPlan VulkanContinuousScheduler::plan_tick(
    uint64_t model_weights_bytes,
    uint64_t vram_free_bytes,
    uint32_t active_ctx_len,
    uint32_t local_hour,
    const NextgenTickInput& nextgen_input) {
    ScheduleTickPlan plan{};
    ++stats_.ticks_planned;

    uint32_t pending_count   = 0u;
    uint32_t completed_count = 0u;
    for (const auto& s : sessions_) {
        if (s.done) {
            ++completed_count;
        } else {
            ++pending_count;
        }
    }
    plan.completed_count = completed_count;

    // Quiet-hours admission guard: same strict window env, one-shot override
    // (force_allow_quiet_hours / CYBER_LLAMA_ALLOW_SLEEP_WINDOW=1), and
    // dev-mode precedence (env > state file) as cyber_llama_check_sleep_window.
    // Invalid sleep env fails closed with its typed reason even when an
    // override or dev mode is active. Refusal returns before any cap/VRAM
    // computation or session activation, so quiet ticks perform zero allocation.
    // This gate keeps precedence over the opt-in next-generation path below.
    const QuietWindow window = resolve_quiet_window(cfg_);
    if (window.invalid_reason != nullptr) {
        plan.admitted               = false;
        plan.refusal_reason         = window.invalid_reason;
        plan.effective_parallel_cap = 0u;
        plan.queued_count           = pending_count;
        ++stats_.ticks_refused_quiet_hours;
        return plan;
    }
    if (in_quiet_window(window.start, window.end, local_hour) &&
            !cfg_.force_allow_quiet_hours &&
            !allow_sleep_window_env() &&
            !dev_mode_active()) {
        plan.admitted               = false;
        plan.refusal_reason         = kRefusalQuietHours;
        plan.effective_parallel_cap = 0u;
        plan.queued_count           = pending_count;
        ++stats_.ticks_refused_quiet_hours;
        return plan;
    }

    // Dynamic VRAM capacity check.
    const uint32_t cap = compute_parallel_cap(
        model_weights_bytes, vram_free_bytes, active_ctx_len);
    plan.effective_parallel_cap = cap;
    if (cap == 0u) {
        plan.admitted       = false;
        plan.refusal_reason = kRefusalVram;
        plan.queued_count   = pending_count;
        ++stats_.ticks_refused_vram;
        return plan;
    }

    // Opt-in next-generation policy path (CYBER_LLAMA_NEXTGEN_SCHED=1).
    // With the gate off this block is skipped entirely and the scheduler
    // behaves exactly as before; nextgen telemetry stays at its defaults.
    NextgenOutcome ng;
    auto finalize = [&plan]() -> ScheduleTickPlan {
        if (plan.nextgen.enabled) {
            plan.nextgen.receipt_sha256 = compute_nextgen_receipt(plan.nextgen);
        }
        return plan;
    };
    if (nextgen_sched_enabled()) {
        if (!nextgen_) {
            nextgen_ = std::make_shared<NextgenState>(
                make_planner_config(cfg_, window),
                make_governor_config(cfg_, window),
                make_floquet_config());
            nextgen_->planner.set_adaptive_tuning_hook(nextgen_adaptive_hook);
        }
        ng = evaluate_nextgen(*nextgen_, cfg_, window, sessions_, pending_count,
                              model_weights_bytes, vram_free_bytes, active_ctx_len,
                              local_hour, cap, nextgen_input);
        plan.nextgen = ng.telemetry;
        if (!ng.ok) {
            plan.admitted               = false;
            plan.refusal_reason         = ng.refusal_reason;
            plan.effective_parallel_cap = 0u;
            plan.queued_count           = pending_count;
            return finalize();
        }
        plan.effective_parallel_cap = ng.cap;
    }

    plan.admitted = true;
    ++stats_.ticks_admitted;

    // Snapshot previously active sessions before rebuilding the tick dispatch set.
    std::vector<bool> was_active(sessions_.size(), false);
    for (size_t i = 0; i < sessions_.size(); ++i) {
        was_active[i] = sessions_[i].active;
        sessions_[i].active = false;
    }

    if (pending_count == 0u) {
        plan.queued_count = 0u;
        return finalize();
    }

    // 1. Group pending sessions by prefix hash to maximize Zone-A fork reuse.
    std::unordered_map<std::string, PrefixGroupSummary> groups;
    for (const auto& s : sessions_) {
        if (s.done) {
            continue;
        }
        auto& g = groups[s.prefix_hash];
        if (g.count == 0u) {
            g.prefix_hash = s.prefix_hash;
        }
        ++g.count;
        if (s.is_interactive) {
            g.has_interactive = true;
        }
        if (s.req_id < g.min_req_id) {
            g.min_req_id = s.req_id;
        }
    }

    bool               has_best = false;
    PrefixGroupSummary best{};
    for (const auto& kv : groups) {
        if (!has_best || better_group(kv.second, best)) {
            best     = kv.second;
            has_best = true;
        }
    }
    plan.chosen_prefix_hash = best.prefix_hash;

    // 2. Build batched decode set up to effective_parallel_cap:
    //    (a) Ready sessions in the chosen prefix group (interactive first, then earliest req_id).
    //    (b) Any remaining ready interactive sessions (prevents starvation behind large non-interactive groups).
    //    (c) Any remaining ready sessions that were already active (e.g. just finished chunked prefill),
    //        preserving KV residency without breaking prefix purity for un-admitted queued groups.
    std::vector<size_t> group_decode;
    std::vector<size_t> other_interactive_decode;
    std::vector<size_t> other_active_decode;
    for (size_t i = 0; i < sessions_.size(); ++i) {
        const auto& s = sessions_[i];
        if (!ready_for_decode(s)) {
            continue;
        }
        // Opt-in next-generation path: only sessions admitted by the resource
        // planner's KV/scratch budget may decode. `ng` is inert when the gate
        // is off (restrict_admission stays false), so the default path is
        // unchanged.
        if (ng.restrict_admission && ng.admitted.count(s.req_id) == 0u) {
            continue;
        }
        if (s.prefix_hash == plan.chosen_prefix_hash) {
            group_decode.push_back(i);
        } else if (s.is_interactive) {
            other_interactive_decode.push_back(i);
        } else if (was_active[i]) {
            other_active_decode.push_back(i);
        }
    }

    auto by_priority_then_id = [this](size_t lhs, size_t rhs) {
        const auto& a = sessions_[lhs];
        const auto& b = sessions_[rhs];
        if (a.is_interactive != b.is_interactive) {
            return a.is_interactive;
        }
        return a.req_id < b.req_id;
    };

    std::sort(group_decode.begin(), group_decode.end(), by_priority_then_id);
    std::sort(other_interactive_decode.begin(), other_interactive_decode.end(), by_priority_then_id);
    std::sort(other_active_decode.begin(), other_active_decode.end(), by_priority_then_id);

    for (size_t idx : group_decode) {
        if (plan.active_decode_ids.size() >= plan.effective_parallel_cap) {
            break;
        }
        sessions_[idx].active = true;
        plan.active_decode_ids.push_back(sessions_[idx].req_id);
    }
    for (size_t idx : other_interactive_decode) {
        if (plan.active_decode_ids.size() >= plan.effective_parallel_cap) {
            break;
        }
        sessions_[idx].active = true;
        plan.active_decode_ids.push_back(sessions_[idx].req_id);
    }
    for (size_t idx : other_active_decode) {
        if (plan.active_decode_ids.size() >= plan.effective_parallel_cap) {
            break;
        }
        sessions_[idx].active = true;
        plan.active_decode_ids.push_back(sessions_[idx].req_id);
    }

    // 3. Interleave up to one chunked-prefill micro-chunk (<= chunk_prefill_tokens).
    //    Priority:
    //      (0) interactive in chosen prefix group
    //      (1) non-interactive in chosen prefix group
    //      (2) interactive in another prefix group
    //      (3) non-interactive in another prefix group
    //    Ties broken by earliest req_id (default path). On the opt-in
    //    next-generation path, candidates must also be planner-admitted and
    //    floquet-cadence-open, and ties are broken by the plasma hint rank.
    if (cfg_.chunk_prefill_tokens > 0u) {
        bool     found_prefill    = false;
        size_t   best_prefill_idx = 0;
        uint32_t best_tier        = 99u;
        uint32_t best_plasma_rank = std::numeric_limits<uint32_t>::max();
        bool     any_prefill_after_planner = false;

        for (size_t i = 0; i < sessions_.size(); ++i) {
            const auto& s = sessions_[i];
            if (!needs_prefill(s)) {
                continue;
            }
            if (ng.restrict_admission && ng.admitted.count(s.req_id) == 0u) {
                continue;
            }
            any_prefill_after_planner = true;
            if (ng.floquet_gate && ng.floquet_open.count(s.req_id) == 0u) {
                continue;
            }
            const bool same_prefix = (s.prefix_hash == plan.chosen_prefix_hash);
            const uint32_t tier = prefill_tier(same_prefix, s.is_interactive);
            const uint32_t plasma_rank = ng.telemetry.enabled
                ? rank_in(ng.plasma_rank_ids, s.req_id)
                : std::numeric_limits<uint32_t>::max();

            if (!found_prefill
                || tier < best_tier
                || (tier == best_tier && plasma_rank < best_plasma_rank)
                || (tier == best_tier && plasma_rank == best_plasma_rank
                    && s.req_id < sessions_[best_prefill_idx].req_id)) {
                found_prefill    = true;
                best_prefill_idx = i;
                best_tier        = tier;
                best_plasma_rank = plasma_rank;
            }
        }

        if (ng.telemetry.enabled) {
            plan.nextgen.prefill_cadence_gated =
                any_prefill_after_planner && ng.floquet_gate && !found_prefill;
        }

        if (found_prefill) {
            auto& target = sessions_[best_prefill_idx];
            const uint32_t remaining = target.prompt_tokens - target.prefilled_tokens;
            const uint32_t chunk     = std::min(remaining, cfg_.chunk_prefill_tokens);
            target.active            = true;
            plan.prefill_chunk_req_id = target.req_id;
            plan.prefill_chunk_tokens = chunk;
        }
    }

    uint32_t queued_count = 0u;
    for (const auto& s : sessions_) {
        if (!s.done && !s.active) {
            ++queued_count;
        }
    }
    plan.queued_count = queued_count;
    return finalize();
}

void VulkanContinuousScheduler::mark_prefill_done(uint64_t req_id, uint32_t tokens_prefilled) {
    for (auto& s : sessions_) {
        if (s.req_id != req_id || s.done) {
            continue;
        }
        const uint32_t remaining = (s.prompt_tokens > s.prefilled_tokens)
            ? (s.prompt_tokens - s.prefilled_tokens)
            : 0u;
        const uint32_t applied = std::min(tokens_prefilled, remaining);
        s.prefilled_tokens += applied;
        stats_.total_prefill_tokens_dispatched += applied;

        if (s.prefilled_tokens >= s.prompt_tokens && s.decoded_tokens >= s.decode_budget) {
            s.done   = true;
            s.active = false;
            ++stats_.total_completed;
        }
        return;
    }
}

void VulkanContinuousScheduler::mark_decode_step(const std::vector<uint64_t>& req_ids) {
    for (uint64_t req_id : req_ids) {
        for (auto& s : sessions_) {
            if (s.req_id != req_id || s.done) {
                continue;
            }
            if (s.prefilled_tokens < s.prompt_tokens || s.decoded_tokens >= s.decode_budget) {
                break;
            }
            ++s.decoded_tokens;
            ++stats_.total_decode_steps_dispatched;

            if (s.decoded_tokens >= s.decode_budget) {
                s.done   = true;
                s.active = false;
                ++stats_.total_completed;
            }
            break;
        }
    }
}

SchedulerStats VulkanContinuousScheduler::stats() const noexcept {
    SchedulerStats snap = stats_;
    snap.active_sessions    = 0u;
    snap.queued_sessions    = 0u;
    snap.completed_sessions = 0u;
    for (const auto& s : sessions_) {
        if (s.done) {
            ++snap.completed_sessions;
        } else if (s.active) {
            ++snap.active_sessions;
        } else {
            ++snap.queued_sessions;
        }
    }
    return snap;
}

} // namespace cyber_llama::sched
