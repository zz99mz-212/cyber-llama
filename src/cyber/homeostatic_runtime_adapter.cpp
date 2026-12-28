// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (this lane, module homeostatic_runtime_adapter; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from the repository's own headers and the frozen P2-H3 pre-registration; no third-party code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.

#include "cyber_llama/homeostatic_runtime_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace homeo {
namespace runtime {

namespace {

bool finite_d(double v) noexcept { return std::isfinite(v); }

std::string canonical_decision(const RuntimeDecision & d) {
    std::ostringstream o;
    o << "receipt=" << d.receipt_version
      << ";class=" << d.execution_class
      << ";enabled=" << (d.adapter_enabled ? 1 : 0)
      << ";status=" << static_cast<int>(d.status)
      << ";admission=" << static_cast<int>(d.admission)
      << ";reason=" << d.reason
      << ";model=" << (d.selected_model_id.empty() ? "-" : d.selected_model_id)
      << ";model_index=" << d.selected_model_index
      << ";switched=" << (d.switched_model ? 1 : 0)
      << ";fallback=" << (d.fallback_used ? 1 : 0)
      << ";safety_fallback=" << (d.safety_fallback_used ? 1 : 0)
      << ";switch_hyst=" << (d.switch_hysteresis_blocked ? 1 : 0)
      << ";thermal_throttled=" << (d.thermal_throttled ? 1 : 0)
      << ";thermal_denied=" << (d.thermal_denied ? 1 : 0)
      << ";load_pressure=" << (d.load_pressure ? 1 : 0)
      << ";memory_pressure=" << (d.memory_pressure ? 1 : 0)
      << ";telemetry_used=" << (d.telemetry_used ? 1 : 0)
      << ";load_per_core=" << std::to_string(d.telemetry_load_per_core)
      << ";cpu_temp=" << std::to_string(d.telemetry_cpu_temp_c)
      << ";gpu_temp=" << std::to_string(d.telemetry_gpu_temp_c)
      << ";mem_available=" << std::to_string(d.telemetry_mem_available_bytes)
      << ";telemetry_sha=" << d.telemetry_sha256
      << ";pred=" << std::to_string(d.predicted_success)
      << ";eval_scale=" << std::to_string(d.eval_scale)
      << ";evals=" << d.evals_planned
      << ";bytes=" << d.bytes_planned
      << ";time_ms=" << d.time_ms_planned
      << ";ctrl_admission=" << static_cast<int>(d.controller_admission)
      << ";ctrl_decision_sha=" << d.controller_decision_sha256;
    return o.str();
}

std::string canonical_stats(const RuntimeStats & s) {
    std::ostringstream o;
    o << "requests=" << s.requests
      << ";admitted=" << s.admitted
      << ";refused=" << s.refused
      << ";pass_through=" << s.pass_through
      << ";safety_fallbacks=" << s.safety_fallbacks
      << ";load_fallbacks=" << s.load_fallbacks
      << ";memory_fallbacks=" << s.memory_fallbacks
      << ";fault_fallbacks=" << s.fault_fallbacks
      << ";thermal_denied=" << s.thermal_denied
      << ";telemetry_refused=" << s.telemetry_refused
      << ";invalid_requests=" << s.invalid_requests
      << ";switch_hyst_blocks=" << s.switch_hysteresis_blocks
      << ";model_switches=" << s.model_switches
      << ";runtime_failures=" << s.runtime_failures
      << ";fault_latch_remaining=" << s.fault_latch_remaining
      << ";controller_sha=" << s.controller_stats.receipt_sha256;
    return o.str();
}

std::string canonical_sample(const HostSample & s) {
    std::ostringstream o;
    o << "ts=" << s.timestamp_ms
      << ";load1=" << std::to_string(s.loadavg_1m)
      << ";load5=" << std::to_string(s.loadavg_5m)
      << ";load15=" << std::to_string(s.loadavg_15m)
      << ";cpu_busy=" << std::to_string(s.cpu_busy_fraction)
      << ";cpu_busy_valid=" << (s.cpu_busy_valid ? 1 : 0)
      << ";ncpu=" << s.ncpu
      << ";mem_total=" << s.mem_total_bytes
      << ";mem_avail=" << s.mem_available_bytes
      << ";mem_valid=" << (s.mem_valid ? 1 : 0)
      << ";cpu_temp=" << std::to_string(s.cpu_temp_c)
      << ";cpu_temp_valid=" << (s.cpu_temp_valid ? 1 : 0)
      << ";gpu_temp=" << std::to_string(s.gpu_temp_c)
      << ";gpu_temp_valid=" << (s.gpu_temp_valid ? 1 : 0)
      << ";fan=" << std::to_string(s.fan_rpm)
      << ";fan_valid=" << (s.fan_valid ? 1 : 0)
      << ";power=" << std::to_string(s.power_w)
      << ";power_valid=" << (s.power_valid ? 1 : 0)
      << ";throttle=" << s.throttle_flags;
    return o.str();
}

bool capability_ok(const homeo::ModelProfile & m, const homeo::DecisionRequest & req) {
    const tier_router::ModelCapability & c = m.capability;
    if (c.context_length < req.context_tokens) return false;
    if (req.constraints.required_context_tokens > c.context_length) return false;
    if (req.task.requires_tools && !c.supports_tools) return false;
    if (req.task.requires_web && !c.supports_web) return false;
    if (req.task.multi_hop_hops > c.max_hops) return false;
    if (req.constraints.min_quality > 0.0 && c.quality_score < req.constraints.min_quality) {
        return false;
    }
    if (req.constraints.vram_budget_mb > 0u && c.vram_mb > req.constraints.vram_budget_mb) {
        return false;
    }
    if (req.constraints.quiet_hours_active && !c.quiet_hours_safe) return false;
    if (req.constraints.latency_budget_ms > 0.0) {
        const double latency = c.fixed_latency_ms +
                (static_cast<double>(req.task.prompt_tokens) /
                 (c.tokens_per_sec > 0.0 ? c.tokens_per_sec : 1.0)) * 1000.0;
        if (latency > req.constraints.latency_budget_ms) return false;
    }
    if (req.constraints.cost_budget_units > 0.0) {
        const double cost = (static_cast<double>(req.task.prompt_tokens) / 1000.0) *
                c.cost_per_1k_tokens;
        if (cost > req.constraints.cost_budget_units) return false;
    }
    return true;
}

} // namespace

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "P2-H3 opt-in fail-closed runtime adapter seam over deterministic homeostatic "
           "controller; caller-injected host telemetry; no quantum claim; no throughput "
           "claim; default OFF is identity pass-through";
}

std::string sha256_hex(const std::string & text) { return homeo::sha256_hex(text); }

const char * runtime_status_name(RuntimeStatus status) noexcept {
    switch (status) {
        case RuntimeStatus::Ok: return "ok";
        case RuntimeStatus::Disabled: return "disabled-identity";
        case RuntimeStatus::Refused: return "refused";
        case RuntimeStatus::InvalidConfig: return "invalid-config";
        case RuntimeStatus::InvalidRequest: return "invalid-request";
        case RuntimeStatus::TamperDetected: return "tamper-detected";
    }
    return "unknown";
}

const char * runtime_status_reason(RuntimeStatus status) noexcept {
    switch (status) {
        case RuntimeStatus::Ok: return "OK";
        case RuntimeStatus::Disabled: return "OK:adapter-disabled-identity";
        case RuntimeStatus::Refused: return "NODATA:refused";
        case RuntimeStatus::InvalidConfig: return "RED:invalid-config";
        case RuntimeStatus::InvalidRequest: return "RED:invalid-request";
        case RuntimeStatus::TamperDetected: return "RED:tamper-detected";
    }
    return "RED:unknown-status";
}

const char * runtime_admission_name(RuntimeAdmission admission) noexcept {
    switch (admission) {
        case RuntimeAdmission::PassThrough: return "pass-through";
        case RuntimeAdmission::Admitted: return "admitted";
        case RuntimeAdmission::ThermalThrottled: return "thermal-throttled-admitted";
        case RuntimeAdmission::LoadFallback: return "load-fallback";
        case RuntimeAdmission::MemoryFallback: return "memory-fallback";
        case RuntimeAdmission::SafetyFallback: return "safety-fallback";
        case RuntimeAdmission::FaultFallback: return "fault-fallback";
        case RuntimeAdmission::ThermalDenied: return "thermal-denied";
        case RuntimeAdmission::RefusedTelemetry: return "refused-telemetry";
        case RuntimeAdmission::RefusedLoad: return "refused-load";
        case RuntimeAdmission::RefusedMemory: return "refused-memory";
        case RuntimeAdmission::RefusedThermal: return "refused-thermal";
        case RuntimeAdmission::RefusedBudget: return "refused-budget";
        case RuntimeAdmission::RefusedNoModel: return "refused-no-model";
        case RuntimeAdmission::RefusedPolicy: return "refused-policy";
    }
    return "unknown";
}

bool runtime_admission_admitted(RuntimeAdmission admission) noexcept {
    switch (admission) {
        case RuntimeAdmission::PassThrough:
        case RuntimeAdmission::Admitted:
        case RuntimeAdmission::ThermalThrottled:
        case RuntimeAdmission::LoadFallback:
        case RuntimeAdmission::MemoryFallback:
        case RuntimeAdmission::SafetyFallback:
        case RuntimeAdmission::FaultFallback:
            return true;
        default:
            return false;
    }
}

bool host_sample_structurally_valid(const HostSample & s) noexcept {
    if (s.timestamp_ms == 0u) return false;
    if (!finite_d(s.loadavg_1m) || !finite_d(s.loadavg_5m) || !finite_d(s.loadavg_15m)) {
        return false;
    }
    if (s.loadavg_1m < 0.0 || s.loadavg_1m > 1.0e9 || s.loadavg_5m < 0.0 ||
        s.loadavg_5m > 1.0e9 || s.loadavg_15m < 0.0 || s.loadavg_15m > 1.0e9) {
        return false;
    }
    if (s.ncpu == 0u || s.ncpu > 4096u) return false;
    if (s.cpu_busy_valid &&
        (!finite_d(s.cpu_busy_fraction) || s.cpu_busy_fraction < 0.0 ||
         s.cpu_busy_fraction > 1.0000001)) {
        return false;
    }
    if (s.mem_valid) {
        if (s.mem_total_bytes == 0u || s.mem_available_bytes > s.mem_total_bytes) return false;
    }
    if (s.cpu_temp_valid &&
        (!finite_d(s.cpu_temp_c) || s.cpu_temp_c < -60.0 || s.cpu_temp_c > 250.0)) {
        return false;
    }
    if (s.gpu_temp_valid &&
        (!finite_d(s.gpu_temp_c) || s.gpu_temp_c < -60.0 || s.gpu_temp_c > 250.0)) {
        return false;
    }
    if (s.fan_valid && (!finite_d(s.fan_rpm) || s.fan_rpm < 0.0 || s.fan_rpm > 100000.0)) {
        return false;
    }
    if (s.power_valid && (!finite_d(s.power_w) || s.power_w < 0.0 || s.power_w > 5000.0)) {
        return false;
    }
    if ((s.throttle_flags & ~thermal_governor::kAllThrottleFlags) != 0u) return false;
    return true;
}

std::string host_sample_sha256(const HostSample & sample) {
    return sha256_hex(canonical_sample(sample));
}

thermal_governor::TelemetryReading to_thermal_reading(const HostSample & sample) {
    thermal_governor::TelemetryReading r;
    r.timestamp_ms = sample.timestamp_ms;
    r.origin = thermal_governor::TelemetryOrigin::Sysfs;
    r.cpu_temp = thermal_governor::TempSensor{sample.cpu_temp_valid, sample.cpu_temp_c};
    r.gpu_temp = thermal_governor::TempSensor{sample.gpu_temp_valid, sample.gpu_temp_c};
    r.fan = thermal_governor::FanSensor{sample.fan_valid, sample.fan_rpm};
    r.power = thermal_governor::PowerSensor{
            sample.power_valid, sample.power_w, thermal_governor::PowerSource::Hwmon};
    r.throttle_flags = sample.throttle_flags;
    return r;
}

struct HomeostaticRuntimeAdapter::Impl {
    RuntimeConfig cfg;
    std::vector<RuntimeModel> models;
    std::vector<plan::KvShape> kv_shapes;
    bool configured = false;
    HomeostaticArchController controller;
    RuntimeStats stats;

    struct Pending {
        bool valid = false;
        bool controller_called = false;
        bool controller_admitted = false;
        bool admitted = false;
        bool safety_fallback_used = false;
        bool fault_fallback_used = false;
        bool load_fallback = false;
        bool memory_fallback = false;
        bool safety_fallback = false;
        bool thermal_denied = false;
        bool telemetry_refused = false;
        bool invalid_request = false;
        bool switched = false;
        bool switch_hysteresis_blocked = false;
        int32_t selected_model_index = -1;
        uint64_t request_id = 0;
        RuntimeAdmission admission = RuntimeAdmission::PassThrough;
    };
    Pending pending;

    uint32_t fault_latch_left = 0;
    int32_t fault_blocked_model_index = -1;

    void reset_runtime_state() {
        stats = RuntimeStats{};
        pending = Pending{};
        fault_latch_left = 0;
        fault_blocked_model_index = -1;
        if (cfg.enabled) controller.reset();
    }

    void sync_stats() {
        if (cfg.enabled) stats.controller_stats = controller.stats();
        seal_stats(stats);
    }

    uint64_t model_memory_bytes(std::size_t i) const {
        const RuntimeModel & m = models[i];
        if (m.measured_rss_bytes > 0u) return m.measured_rss_bytes;
        return m.profile.weights_bytes;
    }

    bool memory_fit(std::size_t i, const HostSample & sample,
                    const homeo::DecisionRequest & req) const {
        if (!sample.mem_valid) return false;
        const uint64_t need = model_memory_bytes(i);
        if (need > sample.mem_available_bytes) return false;
        if (sample.mem_available_bytes - need < cfg.mem_headroom_bytes) return false;
        plan::MemorySnapshot mem;
        mem.known = true;
        mem.vram_free_bytes = sample.mem_available_bytes;
        mem.vram_total_bytes = sample.mem_total_bytes;
        mem.model_weights_bytes = models[i].profile.weights_bytes;
        const plan::ParallelCapEstimate est = plan::estimate_parallel_cap(
                cfg.controller.planner, mem, kv_shapes[i], req.context_tokens, 1u, 0u);
        return est.status == plan::PlannerStatus::Ok && est.cap >= 1u;
    }

    // Returns candidate index or -1. When exclude >= 0 that model index is not
    // eligible (fault fallback must not immediately retry the failed model).
    int32_t select_safety_candidate(const HostSample & sample,
                                    const homeo::DecisionRequest & req,
                                    int32_t exclude) const {
        const int32_t declared = cfg.safety_fallback_model_index;
        if (declared >= 0 && static_cast<std::size_t>(declared) < models.size() &&
            declared != exclude) {
            return (capability_ok(models[static_cast<std::size_t>(declared)].profile, req) &&
                    memory_fit(static_cast<std::size_t>(declared), sample, req))
                    ? declared
                    : -1;
        }
        int32_t best = -1;
        uint64_t best_w = 0;
        for (std::size_t i = 0; i < models.size(); ++i) {
            if (static_cast<int32_t>(i) == exclude) continue;
            if (!capability_ok(models[i].profile, req)) continue;
            if (!memory_fit(i, sample, req)) continue;
            const uint64_t w = models[i].profile.weights_bytes;
            if (best < 0 || w < best_w || (w == best_w && static_cast<int32_t>(i) < best)) {
                best = static_cast<int32_t>(i);
                best_w = w;
            }
        }
        return best;
    }
};

HomeostaticRuntimeAdapter::HomeostaticRuntimeAdapter() : impl_(new Impl()) {}
HomeostaticRuntimeAdapter::~HomeostaticRuntimeAdapter() = default;
HomeostaticRuntimeAdapter::HomeostaticRuntimeAdapter(HomeostaticRuntimeAdapter &&) noexcept =
        default;
HomeostaticRuntimeAdapter & HomeostaticRuntimeAdapter::operator=(
        HomeostaticRuntimeAdapter &&) noexcept = default;

bool HomeostaticRuntimeAdapter::configured() const noexcept { return impl_ && impl_->configured; }
const RuntimeConfig & HomeostaticRuntimeAdapter::config() const noexcept { return impl_->cfg; }
const RuntimeStats & HomeostaticRuntimeAdapter::stats() const noexcept { return impl_->stats; }

void HomeostaticRuntimeAdapter::seal_stats(RuntimeStats & stats) {
    stats.receipt_sha256 = sha256_hex(canonical_stats(stats));
}

bool HomeostaticRuntimeAdapter::verify_stats(const RuntimeStats & stats) {
    if (stats.receipt_sha256.size() != 64u) return false;
    if (stats.receipt_sha256 != sha256_hex(canonical_stats(stats))) return false;
    if (!stats.controller_stats.receipt_sha256.empty()) {
        if (!HomeostaticArchController::verify_stats(stats.controller_stats)) return false;
    }
    return true;
}

bool HomeostaticRuntimeAdapter::verify_decision(const RuntimeDecision & decision) {
    if (decision.decision_sha256.size() != 64u) return false;
    return decision.decision_sha256 == sha256_hex(canonical_decision(decision));
}

RuntimeStatus HomeostaticRuntimeAdapter::configure(const std::vector<RuntimeModel> & models,
                                                   const RuntimeConfig & config,
                                                   std::string * reason) {
    auto set_reason = [&](const std::string & r) {
        if (reason) *reason = r;
    };
    Impl & im = *impl_;
    im.configured = false;
    im.pending = Impl::Pending{};

    if (!config.enabled) {
        // Default OFF: identity pass-through; no controller/config validation
        // that could break an existing caller that did not opt in.
        im.cfg = config;
        im.models = models;
        im.kv_shapes.clear();
        im.configured = true;
        im.reset_runtime_state();
        im.sync_stats();
        set_reason("OK:adapter-disabled-identity");
        return RuntimeStatus::Ok;
    }

    im.cfg = config;
    im.models = models;
    if (!config.fail_closed) {
        set_reason("RED:invalid-config:fail-closed-required");
        return RuntimeStatus::InvalidConfig;
    }
    if (models.empty() || models.size() > kMaxModels) {
        set_reason("RED:invalid-config:models");
        return RuntimeStatus::InvalidConfig;
    }
    if (!finite_d(config.deny_cpu_temp_c) || !finite_d(config.deny_gpu_temp_c) ||
        !finite_d(config.soft_cpu_temp_c) || !finite_d(config.soft_gpu_temp_c) ||
        config.deny_cpu_temp_c < -60.0 || config.deny_cpu_temp_c > 250.0 ||
        config.deny_gpu_temp_c < -60.0 || config.deny_gpu_temp_c > 250.0 ||
        config.soft_cpu_temp_c < -60.0 || config.soft_cpu_temp_c > 250.0 ||
        config.soft_gpu_temp_c < -60.0 || config.soft_gpu_temp_c > 250.0 ||
        config.soft_cpu_temp_c > config.deny_cpu_temp_c ||
        config.soft_gpu_temp_c > config.deny_gpu_temp_c) {
        set_reason("RED:invalid-config:temperature-thresholds");
        return RuntimeStatus::InvalidConfig;
    }
    if (!finite_d(config.max_load_per_core) || !finite_d(config.deny_load_per_core) ||
        !finite_d(config.max_cpu_busy_fraction) || config.max_load_per_core < 0.0 ||
        config.deny_load_per_core <= 0.0 || config.deny_load_per_core < config.max_load_per_core ||
        config.max_cpu_busy_fraction <= 0.0 || config.max_cpu_busy_fraction > 1.0) {
        set_reason("RED:invalid-config:load-thresholds");
        return RuntimeStatus::InvalidConfig;
    }
    if (config.min_mem_available_bytes > (1ULL << 60u) ||
        config.mem_headroom_bytes > (1ULL << 60u)) {
        set_reason("RED:invalid-config:memory-thresholds");
        return RuntimeStatus::InvalidConfig;
    }
    if (config.safety_fallback_model_index < -1 ||
        (config.safety_fallback_model_index >= 0 &&
         (static_cast<std::size_t>(config.safety_fallback_model_index) >= models.size()))) {
        set_reason("RED:invalid-config:safety-fallback-index");
        return RuntimeStatus::InvalidConfig;
    }
    if (config.fault_fallback_requests < 1u || config.fault_fallback_requests > 1000000u) {
        set_reason("RED:invalid-config:fault-fallback-requests");
        return RuntimeStatus::InvalidConfig;
    }
    if (config.max_switches_per_window > 0u &&
        (config.switch_window_requests == 0u ||
         config.switch_window_requests > 1000000u ||
         config.max_switches_per_window > config.switch_window_requests)) {
        set_reason("RED:invalid-config:switch-window");
        return RuntimeStatus::InvalidConfig;
    }
    if (config.switch_window_requests > 1000000u || config.min_resident_dwell_requests > 1000000u) {
        set_reason("RED:invalid-config:switch-hysteresis");
        return RuntimeStatus::InvalidConfig;
    }
    if ((config.min_resident_dwell_requests > 0u || config.max_switches_per_window > 0u) &&
        !config.controller.p2.enabled) {
        set_reason("RED:invalid-config:switch-hysteresis-requires-p2");
        return RuntimeStatus::InvalidConfig;
    }

    homeo::Config ccfg = config.controller;
    if (ccfg.p2.enabled) {
        ccfg.p2.switch_dwell_requests = config.min_resident_dwell_requests;
        ccfg.p2.switch_window_requests = config.switch_window_requests;
        ccfg.p2.max_switches_per_window = config.max_switches_per_window;
    }
    std::vector<homeo::ModelProfile> profiles;
    profiles.reserve(models.size());
    im.kv_shapes.clear();
    for (const RuntimeModel & m : models) {
        profiles.push_back(m.profile);
        im.kv_shapes.push_back(plan::kv_shape_from_descriptor(m.profile.arch, 16u, 0u));
    }
    std::string ctl_reason;
    const homeo::Status st = im.controller.configure(profiles, ccfg, &ctl_reason);
    if (st != homeo::Status::Ok) {
        set_reason(ctl_reason.empty() ? "RED:controller-config-failed" : ctl_reason);
        return RuntimeStatus::InvalidConfig;
    }
    im.cfg.controller = ccfg;
    im.configured = true;
    im.reset_runtime_state();
    im.sync_stats();
    set_reason("OK");
    return RuntimeStatus::Ok;
}

RuntimeDecision HomeostaticRuntimeAdapter::decide(const RuntimeRequest & request,
                                                  const HostSample & telemetry) {
    RuntimeDecision d;
    d.adapter_enabled = impl_->cfg.enabled;
    Impl & im = *impl_;
    im.pending = Impl::Pending{};

    auto seal = [&]() { d.decision_sha256 = sha256_hex(canonical_decision(d)); };
    auto finish_adapter_refusal = [&](RuntimeStatus st, RuntimeAdmission adm,
                                      const std::string & reason, bool telemetry_refused,
                                      bool thermal_denied, bool invalid_request,
                                      bool load_pressure, bool memory_pressure) {
        d.status = st;
        d.admission = adm;
        d.reason = reason;
        d.thermal_denied = thermal_denied;
        d.load_pressure = load_pressure;
        d.memory_pressure = memory_pressure;
        seal();
        im.pending.valid = true;
        im.pending.controller_called = false;
        im.pending.controller_admitted = false;
        im.pending.admitted = false;
        im.pending.thermal_denied = thermal_denied;
        im.pending.telemetry_refused = telemetry_refused;
        im.pending.invalid_request = invalid_request;
        im.pending.admission = adm;
        im.pending.request_id = request.controller.request_id;
        return d;
    };

    if (!im.configured) {
        return finish_adapter_refusal(RuntimeStatus::InvalidConfig,
                                      RuntimeAdmission::RefusedPolicy,
                                      "RED:not-configured", false, false, false, false, false);
    }
    const homeo::DecisionRequest & req = request.controller;
    if (req.request_id == 0u || req.family >= kMaxFamilies) {
        return finish_adapter_refusal(RuntimeStatus::InvalidRequest,
                                      RuntimeAdmission::RefusedPolicy,
                                      "RED:invalid-request", false, false, true, false, false);
    }

    if (!im.cfg.enabled) {
        d.adapter_enabled = false;
        d.status = RuntimeStatus::Disabled;
        d.admission = RuntimeAdmission::PassThrough;
        d.reason = "OK:adapter-disabled-identity";
        d.selected_model_id = request.passthrough_model_id;
        d.selected_model_index = request.passthrough_model_index;
        d.switched_model = false;
        d.fallback_used = false;
        d.safety_fallback_used = false;
        d.telemetry_used = false;
        seal();
        im.pending.valid = true;
        im.pending.controller_called = false;
        im.pending.controller_admitted = false;
        im.pending.admitted = false;
        im.pending.admission = RuntimeAdmission::PassThrough;
        im.pending.request_id = req.request_id;
        im.pending.selected_model_index = request.passthrough_model_index;
        return d;
    }

    const std::string tsha = host_sample_sha256(telemetry);
    d.telemetry_sha256 = tsha;
    if (!host_sample_structurally_valid(telemetry)) {
        return finish_adapter_refusal(RuntimeStatus::Refused, RuntimeAdmission::RefusedTelemetry,
                                      "RED:telemetry-invalid", true, false, false, false, false);
    }
    d.telemetry_used = true;
    d.telemetry_load_per_core = telemetry.loadavg_1m / static_cast<double>(telemetry.ncpu);
    if (telemetry.cpu_temp_valid) d.telemetry_cpu_temp_c = telemetry.cpu_temp_c;
    if (telemetry.gpu_temp_valid) d.telemetry_gpu_temp_c = telemetry.gpu_temp_c;
    d.telemetry_mem_available_bytes =
            telemetry.mem_valid ? static_cast<double>(telemetry.mem_available_bytes) : 0.0;

    if (im.cfg.require_telemetry) {
        if (!telemetry.mem_valid) {
            return finish_adapter_refusal(RuntimeStatus::Refused,
                                          RuntimeAdmission::RefusedTelemetry,
                                          "NODATA:telemetry-missing-memory", true, false, false,
                                          false, false);
        }
        if (!telemetry.cpu_temp_valid && !telemetry.gpu_temp_valid) {
            return finish_adapter_refusal(RuntimeStatus::Refused,
                                          RuntimeAdmission::RefusedTelemetry,
                                          "NODATA:telemetry-missing-temperature", true, false,
                                          false, false, false);
        }
    }

    const double load_per_core = d.telemetry_load_per_core;
    bool thermal_denied = false;
    if (telemetry.cpu_temp_valid && telemetry.cpu_temp_c >= im.cfg.deny_cpu_temp_c) {
        thermal_denied = true;
    }
    if (telemetry.gpu_temp_valid && telemetry.gpu_temp_c >= im.cfg.deny_gpu_temp_c) {
        thermal_denied = true;
    }
    if (thermal_denied) {
        return finish_adapter_refusal(RuntimeStatus::Refused, RuntimeAdmission::ThermalDenied,
                                      "RED:thermal-trip", false, true, false, false, false);
    }
    if (load_per_core >= im.cfg.deny_load_per_core) {
        return finish_adapter_refusal(RuntimeStatus::Refused, RuntimeAdmission::RefusedLoad,
                                      "NODATA:load-denied", false, false, false, true, false);
    }
    if (telemetry.mem_valid &&
        telemetry.mem_available_bytes < im.cfg.min_mem_available_bytes) {
        return finish_adapter_refusal(RuntimeStatus::Refused, RuntimeAdmission::RefusedMemory,
                                      "NODATA:memory-insufficient", false, false, false, false,
                                      true);
    }

    const bool load_pressure =
            (load_per_core > im.cfg.max_load_per_core) ||
            (telemetry.cpu_busy_valid &&
             telemetry.cpu_busy_fraction > im.cfg.max_cpu_busy_fraction);
    bool memory_pressure = false;
    if (telemetry.mem_valid) {
        for (std::size_t i = 0; i < im.models.size(); ++i) {
            if (capability_ok(im.models[i].profile, req) &&
                !im.memory_fit(i, telemetry, req)) {
                memory_pressure = true;
                break;
            }
        }
    }
    const bool soft_thermal_pressure =
            (telemetry.cpu_temp_valid && telemetry.cpu_temp_c >= im.cfg.soft_cpu_temp_c) ||
            (telemetry.gpu_temp_valid && telemetry.gpu_temp_c >= im.cfg.soft_gpu_temp_c);

    enum class ForceKind { None, Load, Memory, ThermalSoft, Fault };
    ForceKind force_kind = ForceKind::None;
    int32_t force_index = -1;
    const int32_t candidate_all = im.select_safety_candidate(telemetry, req,
                                                              im.fault_latch_left > 0u
                                                                      ? im.fault_blocked_model_index
                                                                      : -1);
    if (im.fault_latch_left > 0u) {
        if (candidate_all >= 0) {
            force_kind = ForceKind::Fault;
            force_index = candidate_all;
        } else {
            return finish_adapter_refusal(RuntimeStatus::Refused,
                                          RuntimeAdmission::RefusedPolicy,
                                          "NODATA:fault-fallback-unavailable", false, false,
                                          false, false, false);
        }
    } else if (load_pressure) {
        if (im.cfg.fallback_on_load_pressure && candidate_all >= 0) {
            force_kind = ForceKind::Load;
            force_index = candidate_all;
        } else {
            return finish_adapter_refusal(RuntimeStatus::Refused, RuntimeAdmission::RefusedLoad,
                                          "NODATA:load-fallback-unavailable", false, false, false,
                                          true, memory_pressure);
        }
    } else if (memory_pressure) {
        if (im.cfg.fallback_on_memory_pressure && candidate_all >= 0) {
            force_kind = ForceKind::Memory;
            force_index = candidate_all;
        } else {
            return finish_adapter_refusal(RuntimeStatus::Refused,
                                          RuntimeAdmission::RefusedMemory,
                                          "NODATA:memory-fallback-unavailable", false, false,
                                          false, false, true);
        }
    } else if (soft_thermal_pressure && im.cfg.fallback_on_thermal_soft) {
        if (candidate_all >= 0) {
            force_kind = ForceKind::ThermalSoft;
            force_index = candidate_all;
        } else {
            return finish_adapter_refusal(RuntimeStatus::Refused,
                                          RuntimeAdmission::RefusedThermal,
                                          "NODATA:thermal-fallback-unavailable", false, false,
                                          false, false, false);
        }
    }

    homeo::DecisionRequest creq = req;
    creq.reading = to_thermal_reading(telemetry);
    plan::MemorySnapshot mem;
    mem.known = telemetry.mem_valid;
    mem.vram_free_bytes = telemetry.mem_available_bytes;
    mem.vram_total_bytes = telemetry.mem_total_bytes;
    mem.model_weights_bytes = 0u;
    creq.memory = mem;
    if (force_index >= 0) creq.forced_model_index = force_index;

    const homeo::Decision cd = im.controller.decide(creq);
    im.pending.valid = true;
    im.pending.controller_called = true;
    im.pending.request_id = req.request_id;
    d.controller_decision_sha256 = cd.decision_sha256;
    d.controller_admission = cd.admission;
    if (!HomeostaticArchController::verify_decision(cd)) {
        im.pending.controller_called = false;
        d.status = RuntimeStatus::TamperDetected;
        d.admission = RuntimeAdmission::RefusedPolicy;
        d.reason = "RED:tamper:controller-decision";
        seal();
        im.pending.admitted = false;
        im.pending.controller_admitted = false;
        return d;
    }

    const bool admitted = (cd.admission == homeo::Admission::Admitted);
    im.pending.controller_admitted = admitted;
    im.pending.admitted = admitted;
    im.pending.switched = cd.switched_model;
    im.pending.switch_hysteresis_blocked = cd.switch_hysteresis_blocked;
    im.pending.selected_model_index = cd.selected_model_index;
    if (!admitted) {
        RuntimeAdmission ra = RuntimeAdmission::RefusedPolicy;
        bool ctrl_thermal = false;
        switch (cd.admission) {
            case homeo::Admission::ThermalDenied:
            case homeo::Admission::ThermalTrip:
                ra = RuntimeAdmission::RefusedThermal;
                ctrl_thermal = true;
                break;
            case homeo::Admission::EvalBudget:
            case homeo::Admission::ByteBudget:
            case homeo::Admission::TimeBudget:
                ra = RuntimeAdmission::RefusedBudget;
                break;
            case homeo::Admission::NoModel:
            case homeo::Admission::GeometryInfeasible:
                ra = RuntimeAdmission::RefusedNoModel;
                break;
            case homeo::Admission::InvalidRequest:
                ra = RuntimeAdmission::RefusedPolicy;
                break;
            default:
                ra = RuntimeAdmission::RefusedPolicy;
                break;
        }
        d.status = (cd.admission == homeo::Admission::InvalidRequest)
                           ? RuntimeStatus::InvalidRequest
                           : RuntimeStatus::Refused;
        d.admission = ra;
        d.reason = cd.reason.empty() ? cd.admission_reason : cd.reason;
        d.thermal_denied = ctrl_thermal;
        d.load_pressure = load_pressure;
        d.memory_pressure = memory_pressure;
        seal();
        im.pending.admission = ra;
        im.pending.thermal_denied = ctrl_thermal;
        im.pending.invalid_request = (d.status == RuntimeStatus::InvalidRequest);
        return d;
    }

    d.status = RuntimeStatus::Ok;
    d.reason = "OK";
    d.selected_model_id = cd.selected_model_id;
    d.selected_model_index = cd.selected_model_index;
    d.switched_model = cd.switched_model;
    d.fallback_used = cd.fallback_used || force_index >= 0;
    d.safety_fallback_used = force_index >= 0;
    d.switch_hysteresis_blocked = cd.switch_hysteresis_blocked;
    d.thermal_throttled = cd.thermal_throttled;
    d.thermal_denied = false;
    d.load_pressure = load_pressure;
    d.memory_pressure = memory_pressure;
    d.predicted_success = cd.predicted_success;
    d.eval_scale = cd.eval_scale;
    d.evals_planned = cd.evals_planned;
    d.bytes_planned = cd.bytes_planned;
    d.time_ms_planned = cd.time_ms_planned;
    if (force_kind == ForceKind::Load) {
        d.admission = RuntimeAdmission::LoadFallback;
        d.reason = "OK:load-safety-fallback";
        im.pending.load_fallback = true;
        im.pending.safety_fallback_used = true;
    } else if (force_kind == ForceKind::Memory) {
        d.admission = RuntimeAdmission::MemoryFallback;
        d.reason = "OK:memory-safety-fallback";
        im.pending.memory_fallback = true;
        im.pending.safety_fallback_used = true;
    } else if (force_kind == ForceKind::ThermalSoft) {
        d.admission = RuntimeAdmission::SafetyFallback;
        d.reason = "OK:thermal-soft-safety-fallback";
        im.pending.safety_fallback = true;
        im.pending.safety_fallback_used = true;
    } else if (force_kind == ForceKind::Fault) {
        d.admission = RuntimeAdmission::FaultFallback;
        d.reason = "OK:fault-safety-fallback";
        im.pending.fault_fallback_used = true;
        im.pending.safety_fallback_used = true;
    } else if (cd.thermal_throttled) {
        d.admission = RuntimeAdmission::ThermalThrottled;
    } else {
        d.admission = RuntimeAdmission::Admitted;
    }
    seal();
    im.pending.admission = d.admission;
    return d;
}

RuntimeStatus HomeostaticRuntimeAdapter::observe(const RuntimeOutcome & outcome,
                                                 std::string * reason) {
    auto fail = [&](const std::string & r, RuntimeStatus st) {
        if (reason) *reason = r;
        return st;
    };
    Impl & im = *impl_;
    if (!im.configured) return fail("RED:not-configured", RuntimeStatus::InvalidRequest);
    if (!im.pending.valid) {
        return fail("RED:observe-without-decision", RuntimeStatus::InvalidRequest);
    }
    if (outcome.controller.request_id != im.pending.request_id) {
        return fail("RED:observe-request-mismatch", RuntimeStatus::InvalidRequest);
    }
    const Impl::Pending p = im.pending;
    im.pending = Impl::Pending{};

    if (!im.cfg.enabled) {
        im.stats.requests++;
        im.stats.pass_through++;
        if (p.invalid_request) im.stats.invalid_requests++;
        if (outcome.controller.admitted) im.stats.admitted++;
        else im.stats.refused++;
        im.sync_stats();
        if (reason) *reason = "OK";
        return RuntimeStatus::Ok;
    }

    if (p.controller_called) {
        if (outcome.controller.admitted != p.controller_admitted) {
            return fail("RED:observe-admission-mismatch", RuntimeStatus::InvalidRequest);
        }
        std::string cr;
        const homeo::Status cst = im.controller.observe(outcome.controller, &cr);
        if (cst != homeo::Status::Ok) {
            return fail(cr.empty() ? "RED:controller-observe-failed" : cr,
                        RuntimeStatus::InvalidRequest);
        }
    }

    im.stats.requests++;
    if (p.admitted) im.stats.admitted++;
    else im.stats.refused++;
    if (p.safety_fallback_used) im.stats.safety_fallbacks++;
    if (p.load_fallback) im.stats.load_fallbacks++;
    if (p.memory_fallback) im.stats.memory_fallbacks++;
    if (p.fault_fallback_used) im.stats.fault_fallbacks++;
    if (p.thermal_denied) im.stats.thermal_denied++;
    if (p.telemetry_refused) im.stats.telemetry_refused++;
    if (p.invalid_request) im.stats.invalid_requests++;
    if (p.switch_hysteresis_blocked) im.stats.switch_hysteresis_blocks++;
    if (p.switched) im.stats.model_switches++;
    if (p.fault_fallback_used && im.fault_latch_left > 0u) im.fault_latch_left--;
    if (outcome.runtime_failure) {
        im.stats.runtime_failures++;
        im.fault_latch_left = im.cfg.fault_fallback_requests;
        im.fault_blocked_model_index = p.selected_model_index;
    }
    im.stats.fault_latch_remaining = im.fault_latch_left;
    im.sync_stats();
    if (reason) *reason = "OK";
    return RuntimeStatus::Ok;
}

RuntimeStatus HomeostaticRuntimeAdapter::reset(std::string * reason) {
    Impl & im = *impl_;
    if (!im.configured) {
        if (reason) *reason = "RED:not-configured";
        return RuntimeStatus::InvalidRequest;
    }
    im.reset_runtime_state();
    im.sync_stats();
    if (reason) *reason = "OK";
    return RuntimeStatus::Ok;
}

} // namespace runtime
} // namespace homeo
} // namespace cyber_llama
