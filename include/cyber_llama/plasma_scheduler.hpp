// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module plasma_scheduler; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: external-paper-method.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// plasma_scheduler.hpp - classical plasma/kinetic-inspired scheduler prototype.
//
// CLAIM BOUNDARY (read this first):
//   This is a purely classical CPU numerical prototype. "Plasma" here is a
//   mathematical mean-field load analogy (a phase-space density of queued
//   requests, a 1-D Poisson solve, leapfrog particle updates). It is NOT a
//   physical plasma simulation, and it makes NO quantum algorithm or quantum
//   speedup claim. The update is a deterministic classical floating-point
//   kernel with explicit finite guards and bounded fields.
//
// Model sketch:
//   - Each queued request is a macro-particle in a bounded 1-D phase space:
//       q in [0,1]   normalized memory footprint (position)
//       p in [-4,4]  normalized urgency momentum
//   - Particles are deposited cloud-in-cell onto a fixed 16-bin density field.
//   - A finite-difference Poisson solve with Dirichlet boundaries gives the
//     mean-field potential; the force is -grad(phi).
//   - A kick-drift-kick leapfrog advances q/p. damping == 0 is symplectic;
//     damping > 0 adds exponential phase-mixing damping (explicitly
//     non-symplectic, mimicking Landau phase mixing).
//   - Admission scores combine bounded priority, capped linear aging, prefix
//     affinity, an interactive bonus and a local-pressure penalty. Selection
//     groups by prefix hash for KV reuse while a per-group quota prevents a
//     hot prefix group from starving the rest of the queue.
//
// Dependencies: C++17 standard library only (no llama/ggml headers). The live
// ABI is untouched; nothing here is exported through cyber_llama_ext.h.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace plasma {

// Fixed continuum resolution of the phase-space density field.
constexpr uint32_t kPlasmaFieldBins = 16;

// Fail-closed status. Negative values are errors; Ok is 0. Every refusal maps
// to a stable "NODATA:<reason>" token for server/self-check telemetry.
enum class PlasmaStatus : int32_t {
    Ok               = 0,
    InvalidArgument  = -1, // bad config, non-zero req_id, out-of-range field
    NonFiniteField   = -2, // NaN/Inf in a bounded field or the Poisson solve
    Overloaded       = -3, // bounded queue is full
    InsufficientState = -4, // nothing queued / no usable state
    QuietHours       = -5, // local-model quiet window
    CapacityExceeded = -6, // no request fits the VRAM/RAM envelope
    DuplicateRequest = -7, // req_id already queued
    TamperDetected   = -8, // receipt digest mismatch
};

// Stable reason token: "OK" for Ok, otherwise "NODATA:<reason>".
const char * plasma_status_reason(PlasmaStatus status) noexcept;

// One-line, test-checkable statement of the claim boundary.
const char * plasma_boundary_notice() noexcept;

// Bounded scheduler configuration. All doubles must be finite and in range;
// an invalid configuration makes every operation fail closed.
struct PlasmaConfig {
    uint32_t max_slots           = 8;        // parallel batch cap, [1,64]
    uint32_t max_queue           = 1024;     // bounded queue, [1,1<<20]
    uint64_t vram_capacity_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
    uint64_t ram_capacity_bytes  = 32ULL * 1024ULL * 1024ULL * 1024ULL;
    uint64_t kv_bytes_per_token  = 512ULL;    // >= 1
    double   temperature         = 1.0;       // field temperature, (0,1e6]
    double   dt                  = 0.05;      // leapfrog step, (0,1]
    double   damping            = 0.1;       // phase mixing, [0,1)
    double   field_coupling     = 1.0;       // pressure weight, [0,16]
    double   affinity_weight    = 1.0;       // prefix affinity weight, [0,16]
    uint32_t aging_ticks        = 2;         // ticks per aging step, >= 1
    uint32_t quiet_start_hour   = 21;        // inclusive, mod 24
    uint32_t quiet_end_hour     = 9;         // exclusive, mod 24
    bool     allow_quiet_hours  = false;     // explicit operator override
};

// Inference request submitted to the scheduler. priority is bounded to
// [-8,8] and affinity to [0,1]; non-finite values are rejected.
struct PlasmaRequest {
    uint64_t    req_id        = 0;   // must be non-zero
    std::string prefix_hash;         // <= 128 bytes
    uint32_t    prompt_tokens = 0;
    uint32_t    decode_budget = 1;   // >= 1
    uint32_t    decoded_tokens = 0;  // <= decode_budget
    double      priority      = 0.0;
    double      affinity      = 0.0;
    bool        interactive   = false;
};

// Observable phase-space state of one queued request after the last tick.
struct PlasmaParticle {
    uint64_t req_id        = 0;
    double   q             = 0.0; // position, [0,1]
    double   p             = 0.0; // momentum, [-4,4]
    double   local_density = 0.0; // field density sampled at q
    double   potential     = 0.0; // field potential sampled at q
};

// One admitted slot in a tick plan.
struct PlasmaBatchEntry {
    uint64_t req_id       = 0;
    uint32_t slot         = 0; // 0-based dispatch order
    uint32_t prefix_group = 0; // contiguous group ordinal in this batch
    int64_t  score_milli  = 0; // deterministic integer score
};

// Deterministic plan for one tick. Non-mutating with respect to the queue.
struct PlasmaPlan {
    PlasmaStatus              status = PlasmaStatus::Ok;
    std::string               refusal_reason;
    uint64_t                  tick = 0;
    uint32_t                  effective_slots = 0;
    uint64_t                  reserved_bytes = 0;
    std::vector<PlasmaBatchEntry> batch;
    std::vector<uint64_t>      admitted_ids;
    uint32_t                  queued_count = 0;
    uint32_t                  completed_count = 0;
    uint32_t                  prefix_groups = 0;
    uint32_t                  prefix_reuse_pairs = 0;
    int64_t                   phase_energy_micro = 0;
    std::string               receipt_digest; // SHA-256 hex over plan fields
};

// Classical mean-field scheduler. Deterministic for a fixed call sequence:
// stable sort keys are (score desc, prefix asc, enqueue sequence asc, req_id).
class PlasmaScheduler {
public:
    explicit PlasmaScheduler(PlasmaConfig cfg = {});

    const PlasmaConfig & config() const noexcept { return cfg_; }

    // Validates and appends a request. Fails closed with a typed status.
    PlasmaStatus enqueue(const PlasmaRequest & req, std::string * err = nullptr);

    // Computes one dispatch plan. Does not remove admitted requests; the
    // caller reports completion through mark_completed().
    PlasmaPlan plan_tick(uint32_t local_hour);

    // Removes a finished request from the queue. Returns false if unknown.
    bool mark_completed(uint64_t req_id);

    const std::vector<PlasmaParticle> & last_particles() const noexcept { return particles_; }
    size_t   queue_size() const noexcept { return queue_.size(); }
    uint32_t completed_count() const noexcept { return completed_; }
    uint64_t tick_count() const noexcept { return tick_; }

private:
    struct Queued {
        PlasmaRequest req;
        uint64_t      seq = 0;
        uint32_t      wait_ticks = 0;
    };

    PlasmaConfig               cfg_;
    bool                       cfg_valid_ = true;
    std::vector<Queued>        queue_;
    std::vector<PlasmaParticle> particles_;
    uint64_t                   next_seq_ = 0;
    uint64_t                   tick_ = 0;
    uint32_t                   completed_ = 0;
};

// Recomputes the receipt digest from the plan fields (ignores receipt_digest).
std::string compute_plan_digest(const PlasmaPlan & plan);

// True when receipt_digest matches the recomputed digest.
bool verify_plan_digest(const PlasmaPlan & plan);

// -----------------------------------------------------------------------------
// Deterministic control baselines on synthetic workloads.
// -----------------------------------------------------------------------------

enum class PlasmaPolicy : int32_t {
    RoundRobin     = 0, // arrival order, no priority
    StaticPriority = 1, // strict priority, no aging
    PlasmaField    = 2, // field score + aging + prefix grouping quota
};

const char * plasma_policy_name(PlasmaPolicy policy) noexcept;

struct PlasmaPolicyStats {
    PlasmaPolicy policy = PlasmaPolicy::RoundRobin;
    uint32_t    completed = 0;
    uint32_t    starved = 0;          // never started within the horizon
    uint32_t    max_wait_ticks = 0;
    double      mean_wait_ticks = 0.0;
    double      jain_fairness = 0.0;  // Jain index over (wait + 1)
    uint64_t    prefix_reuse_pairs = 0;
    uint32_t    total_admissions = 0;
};

// Workload item for the synthetic simulator. release_tick staggers arrivals.
struct PlasmaWorkloadItem {
    PlasmaRequest request;
    uint32_t      release_tick = 0;
};

// Simulates one policy for horizon_ticks. Models slot occupancy, bounded
// queue admission and compute service only; memory admission is exercised by
// PlasmaScheduler directly. Fully deterministic and independent of wall time.
PlasmaPolicyStats simulate_plasma_policy(const std::vector<PlasmaWorkloadItem> & workload,
                            const PlasmaConfig & cfg,
                            PlasmaPolicy policy,
                            uint32_t horizon_ticks);

} // namespace plasma
} // namespace cyber_llama
