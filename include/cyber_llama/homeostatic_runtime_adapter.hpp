// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (this lane, module homeostatic_runtime_adapter; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from the repository's own headers and the frozen P2-H3 pre-registration; no third-party code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// P2-H3 runtime adapter/seam for the homeostatic/dynamic architecture controller.
//
// CLASSICAL CPU ONLY. Deterministic pure policy layer. It composes the existing
// homeostatic_arch_controller with host telemetry inputs (injected by the caller
// from /proc, /sys or recorded traces) and adds:
//   * opt-in enable: default OFF => identity pass-through (caller route returned
//     unchanged, status Disabled, admission PassThrough); no behavior change.
//   * fail-closed admission: invalid/missing telemetry, hard thermal trip,
//     hard load or memory denial refuse with typed NODATA/RED tokens and no
//     model selection; enabled configs with fail_closed=false are rejected.
//   * budget/thermal admission from host telemetry mapped into the controller's
//     thermal governor reading + resource planner memory snapshot.
//   * eval-scale homeostasis and model selection delegated to the controller
//     (including P2-H3 switch dwell / rolling switch cap).
//   * safety fallback: on load/memory pressure or a latched runtime failure the
//     controller is asked for a declared (or smallest feasible) safe candidate
//     via DecisionRequest::forced_model_index; all geometry/thermal/budget gates
//     still apply. Hard thermal/memory/load denial never falls back silently.
//   * canonical deterministic receipts for every decision and stats snapshot,
//     with verify_decision()/verify_stats() recomputation tamper detection.
//
// The module performs NO I/O, NO wall-clock reads, NO threading and NO RNG.
// Host telemetry values are caller-provided snapshots. A live model run is
// outside this module; the R&D driver exercises real local models and injects
// measured telemetry. Production wiring seam is described in the P2-H3 receipt;
// default OFF preserves existing callers.
// -----------------------------------------------------------------------------

#include "cyber_llama/homeostatic_arch_controller.hpp"
#include "cyber_llama/thermal_power_governor.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyber_llama {
namespace homeo {
namespace runtime {

inline constexpr uint32_t kRuntimeReceiptVersion = 1u;

const char * execution_class() noexcept;
const char * scope_note() noexcept;
std::string sha256_hex(const std::string & text);

enum class RuntimeStatus : int32_t {
    Ok = 0,
    Disabled = 1,
    Refused = -1,
    InvalidConfig = -2,
    InvalidRequest = -3,
    TamperDetected = -4,
};

const char * runtime_status_name(RuntimeStatus status) noexcept;
const char * runtime_status_reason(RuntimeStatus status) noexcept;

enum class RuntimeAdmission : uint8_t {
    PassThrough = 0,
    Admitted = 1,
    ThermalThrottled = 2,
    LoadFallback = 3,
    MemoryFallback = 4,
    SafetyFallback = 5,
    FaultFallback = 6,
    ThermalDenied = 7,
    RefusedTelemetry = 8,
    RefusedLoad = 9,
    RefusedMemory = 10,
    RefusedThermal = 11,
    RefusedBudget = 12,
    RefusedNoModel = 13,
    RefusedPolicy = 14,
};

const char * runtime_admission_name(RuntimeAdmission admission) noexcept;
bool runtime_admission_admitted(RuntimeAdmission admission) noexcept;

// Host telemetry snapshot supplied by the caller (read-only from /proc,/sys).
struct HostSample {
    uint64_t timestamp_ms = 0;
    double loadavg_1m = 0.0;
    double loadavg_5m = 0.0;
    double loadavg_15m = 0.0;
    double cpu_busy_fraction = 0.0; // 0..1 from /proc/stat delta
    bool cpu_busy_valid = false;
    uint32_t ncpu = 0;
    uint64_t mem_total_bytes = 0;
    uint64_t mem_available_bytes = 0;
    bool mem_valid = false;
    double cpu_temp_c = 0.0;
    bool cpu_temp_valid = false;
    double gpu_temp_c = 0.0;
    bool gpu_temp_valid = false;
    double fan_rpm = 0.0;
    bool fan_valid = false;
    double power_w = 0.0;
    bool power_valid = false;
    uint32_t throttle_flags = 0;
};

bool host_sample_structurally_valid(const HostSample & sample) noexcept;
std::string host_sample_sha256(const HostSample & sample);
thermal_governor::TelemetryReading to_thermal_reading(const HostSample & sample);

struct RuntimeConfig {
    // Opt-in: false (default) => identity pass-through; controller not invoked.
    bool enabled = false;
    bool require_telemetry = true;
    bool fail_closed = true; // must stay true when enabled

    // Host admission / pressure policy.
    double deny_cpu_temp_c = 92.0;
    double deny_gpu_temp_c = 93.0;
    double soft_cpu_temp_c = 82.0;
    double soft_gpu_temp_c = 84.0;
    double max_load_per_core = 2.0;
    double deny_load_per_core = 4.0;
    double max_cpu_busy_fraction = 0.95;
    uint64_t min_mem_available_bytes = 512ULL * 1024ULL * 1024ULL;
    uint64_t mem_headroom_bytes = 256ULL * 1024ULL * 1024ULL;

    // Safety fallback policy.
    int32_t safety_fallback_model_index = -1; // -1 => smallest feasible model
    bool fallback_on_load_pressure = true;
    bool fallback_on_memory_pressure = true;
    bool fallback_on_thermal_soft = false;
    uint32_t fault_fallback_requests = 4; // >= 1 when enabled

    // Switch hysteresis wired into controller p2 options (0 => disabled).
    uint32_t min_resident_dwell_requests = 0;
    uint32_t max_switches_per_window = 0;
    uint32_t switch_window_requests = 0;

    // Controller configuration (caller supplies P2-H2/H3 options, budgets,
    // thermal governor, planner, loop policy). Adapter maps host telemetry into
    // request reading/memory and applies the switch-hysteresis fields above.
    homeo::Config controller{};
};

struct RuntimeModel {
    homeo::ModelProfile profile;
    uint64_t measured_rss_bytes = 0; // 0 => weights_bytes used for memory fit
    double measured_quality = 0.0;   // recorded evidence only
    std::string model_path;
    std::string model_sha256;
};

struct RuntimeRequest {
    homeo::DecisionRequest controller;
    // Identity fields returned verbatim when adapter is disabled (default OFF).
    std::string passthrough_model_id;
    int32_t passthrough_model_index = -1;
};

struct RuntimeOutcome {
    homeo::Outcome controller;
    bool runtime_failure = false; // execution failed (OOM / thermal abort / IO)
    std::string failure_reason;
};

struct RuntimeDecision {
    uint32_t receipt_version = kRuntimeReceiptVersion;
    std::string execution_class = "classical-cpu-deterministic";

    bool adapter_enabled = false;
    RuntimeStatus status = RuntimeStatus::Ok;
    RuntimeAdmission admission = RuntimeAdmission::PassThrough;
    std::string reason = "OK";

    std::string selected_model_id;
    int32_t selected_model_index = -1;
    bool switched_model = false;
    bool fallback_used = false;
    bool safety_fallback_used = false;
    bool switch_hysteresis_blocked = false;
    bool thermal_throttled = false;
    bool thermal_denied = false;
    bool load_pressure = false;
    bool memory_pressure = false;
    bool telemetry_used = false;

    double telemetry_load_per_core = 0.0;
    double telemetry_cpu_temp_c = 0.0;
    double telemetry_gpu_temp_c = 0.0;
    double telemetry_mem_available_bytes = 0.0;
    std::string telemetry_sha256;

    double predicted_success = 0.0;
    double eval_scale = 1.0;
    int64_t evals_planned = 0;
    int64_t bytes_planned = 0;
    uint64_t time_ms_planned = 0;

    homeo::Admission controller_admission = homeo::Admission::Admitted;
    std::string controller_decision_sha256;
    std::string decision_sha256;
};

struct RuntimeStats {
    uint64_t requests = 0;
    uint64_t admitted = 0;
    uint64_t refused = 0;
    uint64_t pass_through = 0;
    uint64_t safety_fallbacks = 0;
    uint64_t load_fallbacks = 0;
    uint64_t memory_fallbacks = 0;
    uint64_t fault_fallbacks = 0;
    uint64_t thermal_denied = 0;
    uint64_t telemetry_refused = 0;
    uint64_t invalid_requests = 0;
    uint64_t switch_hysteresis_blocks = 0;
    uint64_t model_switches = 0;
    uint64_t runtime_failures = 0;
    uint64_t fault_latch_remaining = 0;
    homeo::Stats controller_stats{};
    std::string receipt_sha256;
};

class HomeostaticRuntimeAdapter {
public:
    HomeostaticRuntimeAdapter();
    ~HomeostaticRuntimeAdapter();
    HomeostaticRuntimeAdapter(HomeostaticRuntimeAdapter &&) noexcept;
    HomeostaticRuntimeAdapter & operator=(HomeostaticRuntimeAdapter &&) noexcept;
    HomeostaticRuntimeAdapter(const HomeostaticRuntimeAdapter &) = delete;
    HomeostaticRuntimeAdapter & operator=(const HomeostaticRuntimeAdapter &) = delete;

    RuntimeStatus configure(const std::vector<RuntimeModel> & models,
                            const RuntimeConfig & config,
                            std::string * reason = nullptr);

    bool configured() const noexcept;
    const RuntimeConfig & config() const noexcept;

    RuntimeDecision decide(const RuntimeRequest & request, const HostSample & telemetry);

    RuntimeStatus observe(const RuntimeOutcome & outcome, std::string * reason = nullptr);

    RuntimeStatus reset(std::string * reason = nullptr);

    const RuntimeStats & stats() const noexcept;

    static bool verify_decision(const RuntimeDecision & decision);
    static bool verify_stats(const RuntimeStats & stats);
    static void seal_stats(RuntimeStats & stats);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace runtime
} // namespace homeo
} // namespace cyber_llama
