#pragma once

// -----------------------------------------------------------------------------
// Next-generation deterministic resource planner / admission scheduler
// (Plan 46 REQ-CC-06/11 invariants; clean-room C++17 prototype).
//
// Responsibilities:
//   - deterministic admission for slots/contexts/VRAM with usable budget
//     min(free * fraction, free - headroom), weights + KV (including loop KV)
//     + per-slot compute scratch accounting,
//   - parallel cap transitions {8,4,2,1,0} from live free VRAM,
//   - prefix affinity grouping + priority ordering,
//   - fail-closed quiet-hours gate with explicit override/dev-mode tags,
//   - admission and reclaim decisions (deterministic victim ordering),
//   - incremental telemetry + adaptive tuning hook,
//   - typed NODATA on unknown/insufficient memory and loop-KV guard breaches
//     (kv_bytes_looped / kv_bytes_base <= 1.25 by default).
//
// Dependencies: C++17 standard library + cyber_llama/dynamic_arch.hpp.
// -----------------------------------------------------------------------------

#include "cyber_llama/dynamic_arch.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace cyber_llama {
namespace plan {

enum class PlannerStatus : int32_t {
    Ok                    = 0,
    InvalidRequest        = -1,
    InvalidConfig         = -2,
    InvalidMemorySnapshot = -3,
    MemoryUnknown         = -4,
    InsufficientMemory    = -5,
    QuietHours            = -6,
    LoopKvBudgetExceeded  = -7,
    InvalidShape          = -8,
    DuplicateRequest      = -9,
    UnsupportedContext    = -10,
};

const char * planner_status_reason(PlannerStatus status) noexcept;

constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr uint64_t kDefaultVramHeadroomBytes = 512ULL * kMiB;
constexpr uint64_t kDefaultScratchBytesPerSlot = 64ULL * kMiB;
constexpr double   kDefaultMaxLoopKvRatio = 1.25;
constexpr double   kDefaultUsableVramFraction = 0.88;

struct PlannerConfig {
    uint32_t max_parallel_slots = 8u;      // 1..8, rounded down to pow2 cap
    double   vram_usable_fraction = kDefaultUsableVramFraction; // (0, 1]
    uint64_t vram_headroom_bytes = kDefaultVramHeadroomBytes;
    uint64_t compute_scratch_bytes_per_slot = kDefaultScratchBytesPerSlot;
    uint32_t reference_context_tokens = 4096u;
    uint32_t reference_loops = 1u;

    uint32_t quiet_start_hour = 21u;       // inclusive, local hour [0,23]
    uint32_t quiet_end_hour = 9u;          // exclusive, local hour [0,23]
    bool     force_allow_quiet_hours = false;
    bool     dev_mode = false;

    double   max_loop_kv_ratio = kDefaultMaxLoopKvRatio;
    bool     allow_experimental_loop_kv = false;

    double   adaptive_ema_alpha = 0.2;     // (0, 1]
};

PlannerStatus validate_planner_config(const PlannerConfig & cfg, std::string * reason = nullptr) noexcept;

// KV geometry assumptions for per-token estimate.
struct KvShape {
    uint32_t n_layers = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t kv_element_bits = 16u;        // 4, 8, 16 or 32
    uint32_t max_context_tokens = 0;
    uint32_t loopable_layers = 0;          // 0 => all layers when looping
    dynarch::KvSharedPolicy kv_shared_policy = dynarch::KvSharedPolicy::Shared;
    bool hop_supported = false;
};

PlannerStatus validate_kv_shape(const KvShape & shape, std::string * reason = nullptr) noexcept;

KvShape kv_shape_from_descriptor(
        const dynarch::ArchDescriptor & desc,
        uint32_t kv_element_bits = 16u,
        uint32_t context_override = 0u) noexcept;

struct KvEstimate {
    PlannerStatus status = PlannerStatus::Ok;
    std::string reason = "OK";
    uint64_t base_bytes_per_token = 0;
    uint64_t looped_bytes_per_token = 0;
    double loop_ratio = 1.0;
    bool loop_guard_ok = true;
    bool experimental_loop_kv = false;
    uint32_t loops = 1u;
};

// Deterministic estimate of base/looped KV bytes per token + 1.25x guard.
KvEstimate compute_kv_estimate(
        const KvShape & shape,
        uint32_t n_loops,
        const PlannerConfig & cfg);

// Memory input snapshot. known=false is typed NODATA:memory-unknown.
struct MemorySnapshot {
    bool known = true;
    uint64_t vram_free_bytes = 0;
    uint64_t vram_total_bytes = 0; // 0 => total unavailable (allowed)
    uint64_t model_weights_bytes = 0;
};

struct MemoryBreakdown {
    PlannerStatus status = PlannerStatus::Ok;
    std::string reason = "OK";
    uint64_t usable_by_fraction_bytes = 0;
    uint64_t usable_by_headroom_bytes = 0;
    uint64_t usable_vram_bytes = 0;
    uint64_t weights_bytes = 0;
    uint64_t available_for_kv_bytes = 0;
    uint64_t scratch_bytes_per_slot = 0;
    bool weights_fit = false;
};

MemoryBreakdown compute_usable_memory(
        const MemorySnapshot & mem,
        const PlannerConfig & cfg);

struct ParallelCapEstimate {
    PlannerStatus status = PlannerStatus::Ok;
    std::string reason = "OK";
    uint32_t cap = 0;
    uint32_t effective_max_slots = 0;
    uint64_t slot_cost_bytes = 0;
    MemoryBreakdown memory;
    KvEstimate kv;
};

// Pure deterministic cap estimator: usable = min(free*frac, free-headroom),
// subtract weights, divide by (looped KV per token * reference ctx + scratch),
// round down to {8,4,2,1} capped by config.max_parallel_slots and optional
// suggested_max_slots (0 = no suggestion).
ParallelCapEstimate estimate_parallel_cap(
        const PlannerConfig & cfg,
        const MemorySnapshot & mem,
        const KvShape & shape,
        uint32_t reference_context_tokens = 0u,
        uint32_t n_loops = 0u,
        uint32_t suggested_max_slots = 0u);

struct SlotRequest {
    uint64_t req_id = 0;
    std::string prefix_hash;
    uint32_t context_tokens = 0;
    uint32_t priority = 0; // higher value = more urgent
    bool interactive = false;
    uint32_t n_loops = 1u;
};

struct PlannerDecision {
    PlannerStatus status = PlannerStatus::Ok;
    std::string reason = "OK";
    bool admitted = false;
    bool quiet_hours = false;
    bool quiet_override_used = false;
    std::string override_reason; // "", "OK:sleep-window-override", "OK:dev-mode"
    uint32_t local_hour = 0;
    uint32_t effective_parallel_cap = 0;
    uint32_t max_parallel_slots = 0;
    uint32_t slots_reserved = 0;

    uint64_t usable_vram_bytes = 0;
    uint64_t weights_bytes = 0;
    uint64_t available_for_kv_bytes = 0;
    uint64_t kv_base_per_token_bytes = 0;
    uint64_t kv_looped_per_token_bytes = 0;
    double   kv_loop_ratio = 1.0;
    bool     loop_kv_guard_ok = true;
    bool     experimental_loop_kv = false;

    uint64_t reserved_kv_bytes = 0;
    uint64_t reserved_scratch_bytes = 0;
    uint64_t reserved_total_bytes = 0; // weights + kv + scratch
    uint64_t reclaimed_bytes = 0;
    uint64_t remaining_kv_budget_bytes = 0;

    std::string chosen_prefix_hash;
    std::vector<uint64_t> admitted_ids;
    std::vector<uint64_t> queued_ids;
    std::vector<uint64_t> reclaimed_ids;
    std::vector<uint64_t> newly_admitted_ids;
};

struct RuntimeSample {
    bool known = true;
    uint64_t vram_free_bytes = 0;
    uint64_t usable_vram_bytes = 0;
    uint64_t reserved_bytes = 0;
};

struct AdaptiveTuningState {
    uint64_t samples = 0;
    uint64_t hook_invocations = 0;
    double ema_used_fraction = 0.0;
    double ema_pressure = 0.0;
    uint32_t suggested_parallel_slots = 0; // 0 = no suggestion
    bool memory_unknown = false;
};

using AdaptiveTuningHook = std::function<void(
        const RuntimeSample &, AdaptiveTuningState &, PlannerConfig &)>;

struct PlannerTelemetry {
    uint64_t ticks_planned = 0;
    uint64_t ticks_admitted = 0;
    uint64_t ticks_refused_quiet_hours = 0;
    uint64_t ticks_refused_unknown_memory = 0;
    uint64_t ticks_refused_over_budget = 0;
    uint64_t ticks_refused_loop_kv_guard = 0;
    uint64_t ticks_refused_invalid = 0;
    uint64_t total_admissions = 0;
    uint64_t total_reclaims = 0;
    uint64_t total_reclaimed_bytes = 0;
    uint64_t telemetry_samples = 0;
    uint64_t peak_reserved_bytes = 0;
    uint64_t last_reserved_bytes = 0;
    uint32_t last_cap = 0;
    uint32_t cap_transitions = 0;
    uint32_t ticks_cap_8 = 0;
    uint32_t ticks_cap_4 = 0;
    uint32_t ticks_cap_2 = 0;
    uint32_t ticks_cap_1 = 0;
    uint32_t ticks_cap_0 = 0;
    uint32_t active_slots = 0;
    uint32_t queued_slots = 0;
    double   max_loop_kv_ratio_seen = 1.0;
};

// Deterministic stateful planner. No randomness, no wall-clock reads: local
// hour is supplied by the caller so tests and callers are reproducible.
class ResourcePlanner {
public:
    explicit ResourcePlanner(PlannerConfig cfg = {});

    bool config_valid() const noexcept { return config_valid_; }
    const PlannerConfig & config() const noexcept { return cfg_; }

    // Submit a request. Fails closed on invalid/duplicate req_id or parameters.
    PlannerStatus submit(const SlotRequest & req, std::string * err = nullptr);

    // Remove a request (completed or cancelled). Returns true if removed.
    bool complete(uint64_t req_id);
    bool cancel(uint64_t req_id);

    size_t pending_count() const noexcept;
    size_t active_count() const noexcept;

    // Produce one deterministic admission/reclaim decision for a tick.
    PlannerDecision plan_tick(
            const MemorySnapshot & mem,
            const KvShape & shape,
            uint32_t local_hour);

    // Incremental telemetry sample + optional adaptive tuning hook.
    void record_runtime_sample(const RuntimeSample & sample);
    void set_adaptive_tuning_hook(AdaptiveTuningHook hook);

    PlannerTelemetry telemetry() const noexcept { return telemetry_; }
    AdaptiveTuningState adaptive_state() const noexcept { return adaptive_; }

private:
    struct Entry {
        SlotRequest req;
        bool active = false;
        uint64_t reserved_kv = 0;
        uint64_t reserved_scratch = 0;
        uint64_t reserved_total = 0;
    };

    void reclaim_all(PlannerDecision & d);
    uint32_t effective_max_slots() const noexcept;
    void sanitize_config_after_hook(const PlannerConfig & prev);

    PlannerConfig cfg_;
    bool config_valid_ = true;
    std::vector<Entry> entries_;
    PlannerTelemetry telemetry_;
    AdaptiveTuningState adaptive_;
    AdaptiveTuningHook hook_;
};

} // namespace plan
} // namespace cyber_llama
