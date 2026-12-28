// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module vulkan_scheduler; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyber_llama::sched {

// Internal opt-in policy state (resource planner, thermal governor, floquet
// mirror). Defined in vulkan_scheduler.cpp; null until the first gated tick.
struct NextgenState;

// Configuration for the Dynamic RDNA2 Wave32 continuous-batching and
// prefix-affinity Vulkan scheduler.
struct SchedulerConfig {
    uint32_t max_parallel_sessions   = 8u;                            // clamped to [1..8]
    uint32_t chunk_prefill_tokens    = 512u;                          // max prefill micro-chunk per tick
    uint64_t vram_headroom_bytes     = 512ULL * 1024ULL * 1024ULL;    // 512 MiB safety reserve
    double   vram_usable_fraction    = 0.88;                          // free-VRAM fraction cap
    uint32_t quiet_start_hour        = 21u;                           // inclusive local hour [0..23]
    uint32_t quiet_end_hour          = 9u;                            // exclusive local hour [0..23]
    bool     force_allow_quiet_hours = false;                         // explicit operator override
    // Development toggle: env CYBER_LLAMA_DEV_MODE=1 or state file written by
    // scripts/cyber_llama_dev_mode.sh on also admits quiet-hour ticks.
    uint64_t kv_bytes_per_token      = 512ULL;                        // per-token KV cache footprint
};

// Tracked inference session submitted to the scheduler.
struct SessionRequest {
    uint64_t    req_id           = 0;
    std::string prefix_hash;
    uint32_t    prompt_tokens    = 0;
    uint32_t    prefilled_tokens = 0;
    uint32_t    decode_budget    = 64u;
    uint32_t    decoded_tokens   = 0;
    bool        is_interactive   = false;
    bool        active           = false;
    bool        done             = false;
};

// Opt-in inputs for the next-generation policy path
// (CYBER_LLAMA_NEXTGEN_SCHED=1). Default-constructed = no thermal telemetry,
// which fails closed with NODATA:sensors-unreadable once the gate is on.
// Fields are plain scalars so the production header stays free of the
// prototype headers; vulkan_scheduler.cpp maps them to the governor reading.
struct NextgenTickInput {
    bool        has_thermal_reading  = false;
    uint64_t    thermal_timestamp_ms = 0;
    bool        cpu_temp_readable    = false;
    double      cpu_temp_celsius     = 0.0;
    bool        gpu_temp_readable    = false;
    double      gpu_temp_celsius     = 0.0;
    bool        power_readable       = false;
    double      power_watts          = 0.0;
    uint32_t    throttle_flags       = 0;
    std::string thermal_route; // optional per-route governor policy id
};

// Per-tick next-generation telemetry. Every field stays at its default when
// the env gate is off. receipt_sha256 is a canonical SHA-256 over the other
// fields (see verify_nextgen_receipt); thermal_receipt_sha256 is the governor's
// own decision receipt.
struct NextgenTickTelemetry {
    bool        enabled                     = false;
    uint32_t    vram_cap                    = 0;
    int32_t     planner_status              = 0;
    std::string planner_reason;
    uint32_t    planner_cap                 = 0;
    uint32_t    planner_suggested_slots     = 0;
    uint64_t    adaptive_samples            = 0;
    double      adaptive_pressure           = 0.0;
    uint64_t    planner_available_kv_bytes  = 0;
    uint64_t    planner_reserved_kv_bytes   = 0;
    uint64_t    planner_reserved_scratch_bytes = 0;
    uint64_t    planner_reserved_total_bytes   = 0;
    uint32_t    planner_admitted            = 0;
    uint32_t    planner_queued              = 0;
    int32_t     thermal_state               = 0;
    int32_t     thermal_action              = 0;
    uint32_t    thermal_slots               = 0;
    std::string thermal_reason;
    std::string thermal_receipt_sha256;
    uint32_t    plasma_slots                = 0;
    uint32_t    plasma_prefix_groups        = 0;
    uint32_t    plasma_prefix_reuse_pairs   = 0;
    double      floquet_order_parameter     = 0.0;
    uint32_t    floquet_locked_slots        = 0;
    bool        floquet_degraded            = false;
    bool        prefill_cadence_gated       = false;
    std::string receipt_sha256;
};

// Deterministic scheduling plan emitted for a single Vulkan dispatch tick.
struct ScheduleTickPlan {
    bool                  admitted               = false;
    std::string           refusal_reason;
    uint32_t              effective_parallel_cap = 1u;
    std::string           chosen_prefix_hash;
    std::vector<uint64_t> active_decode_ids;
    uint64_t              prefill_chunk_req_id   = 0;
    uint32_t              prefill_chunk_tokens   = 0;
    uint32_t              queued_count           = 0;
    uint32_t              completed_count        = 0;
    NextgenTickTelemetry  nextgen{};
};

// Recomputes the composite next-generation receipt from the plan's nextgen
// fields and compares it with receipt_sha256. Returns false when the gate was
// off or the receipt is missing/tampered.
bool verify_nextgen_receipt(const ScheduleTickPlan & plan);

// Live accounting counters for the scheduler.
struct SchedulerStats {
    uint64_t ticks_planned                   = 0;
    uint64_t ticks_admitted                  = 0;
    uint64_t ticks_refused_quiet_hours       = 0;
    uint64_t ticks_refused_vram              = 0;
    uint64_t total_enqueued                  = 0;
    uint64_t total_completed                 = 0;
    uint64_t total_decode_steps_dispatched   = 0;
    uint64_t total_prefill_tokens_dispatched = 0;
    uint32_t active_sessions                 = 0;
    uint32_t queued_sessions                 = 0;
    uint32_t completed_sessions              = 0;
};

// Continuous-batching scheduler that:
//   - Dynamically dials parallel session capacity {8, 4, 2, 1, 0} from live VRAM.
//   - Enforces quiet-hours admission control with explicit override.
//   - Groups requests by prefix hash to maximize Zone-A zero-copy fork reuse.
//   - Interleaves at most one chunked-prefill micro-chunk alongside batched
//     decode steps so interactive sessions never starve during large ingestions.
class VulkanContinuousScheduler {
public:
    explicit VulkanContinuousScheduler(SchedulerConfig cfg = {});

    // Computes usable VRAM = min(vram_free_bytes * vram_usable_fraction,
    //                            vram_free_bytes - vram_headroom_bytes),
    // subtracts model_weights_bytes, divides by kv_bytes_per_token * active_ctx_len,
    // and rounds down to {8, 4, 2, 1} capped by max_parallel_sessions (1..8).
    // Returns 0 if even a single slot cannot fit or inputs fail closed.
    uint32_t compute_parallel_cap(
        uint64_t model_weights_bytes,
        uint64_t vram_free_bytes,
        uint32_t active_ctx_len) const noexcept;

    // Returns true when local_hour (mod 24) falls within [quiet_start_hour, quiet_end_hour).
    bool is_quiet_hours(uint32_t local_hour) const noexcept;

    // Adds a session to the scheduler queue. Fails closed on invalid or duplicate requests.
    bool enqueue(SessionRequest req, std::string* err = nullptr);

    // Produces a single dispatch tick plan without advancing token counters.
    ScheduleTickPlan plan_tick(
        uint64_t model_weights_bytes,
        uint64_t vram_free_bytes,
        uint32_t active_ctx_len,
        uint32_t local_hour);

    // Same contract, plus the opt-in next-generation policy inputs. The
    // extra inputs are only consulted when CYBER_LLAMA_NEXTGEN_SCHED=1;
    // otherwise this is exactly the four-argument overload.
    ScheduleTickPlan plan_tick(
        uint64_t model_weights_bytes,
        uint64_t vram_free_bytes,
        uint32_t active_ctx_len,
        uint32_t local_hour,
        const NextgenTickInput & nextgen_input);

    // Records completed prefill tokens for req_id (clamped to remaining prompt tokens).
    void mark_prefill_done(uint64_t req_id, uint32_t tokens_prefilled);

    // Records one decode step for each eligible (prefilled, unfinished) session in req_ids.
    void mark_decode_step(const std::vector<uint64_t>& req_ids);

    // Returns current accounting snapshot.
    SchedulerStats stats() const noexcept;

private:
    SchedulerConfig             cfg_;
    std::vector<SessionRequest> sessions_;
    SchedulerStats              stats_;
    std::shared_ptr<NextgenState> nextgen_; // lazily created on the first gated tick
};

} // namespace cyber_llama::sched
