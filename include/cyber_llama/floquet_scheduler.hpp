// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module floquet_scheduler; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: external-paper-method.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// floquet_scheduler.hpp - classical phase-locked periodic scheduler prototype.
//
// CLAIM BOUNDARY (read this first):
//   This is a purely classical CPU numerical prototype. "Floquet" and
//   "Kuramoto" here name mathematical models of a periodically driven phase
//   field; they are NOT evidence of a time crystal, a discrete time-crystal
//   phase, quantum behaviour, or any quantum/thermodynamic speedup.
//   Subharmonic locking is ordinary classical k:1 phase-locked-loop
//   entrainment used as a periodic dispatch cadence. Every quantity below is a
//   deterministic bounded double computed on the CPU.
//
// Model sketch:
//   - Each queued inference request carries an oscillator phase theta in
//     [0, 2*pi) and a drive period P (ticks). The drive phase is
//     phi(t) = 2*pi * (t mod P) / P.
//   - Natural frequency is omega_i = (omega_drive / k_i) * spread, where
//     k_i is the request's classical subharmonic cadence and spread is a
//     bounded function of priority, affinity and interactive status.
//   - Coupling is K_drive * sin(phi - k_i*theta_i) plus a mean-field
//     Kuramoto term K_osc * r * sin(psi - theta_i), where r in [0,1] and psi
//     are the order parameter of the queued phases.
//   - A request is phase-locked at ratio k when |wrap(k*theta - phi)| is
//     below the configured tolerance. k == 1 is fundamental locking, k > 1
//     is a classical subharmonic (period k*P) cadence.
//   - Policy score = bounded priority + phase alignment + affinity +
//     interactive bonus + bounded aging + overdue-periodic bonus. A
//     per-prefix-group cap spreads service and a cadence gate honours the
//     k*P period unless a request is overdue (anti-starvation fallback).
//   - Period/frequency mismatch (low order parameter) degrades to a
//     fairness-first policy instead of failing closed; an invalid period is
//     a typed "NODATA:invalid-period".
//
// Dependencies: C++17 standard library only. Nothing here is exported through
// cyber_llama_ext.h; the ABI surface is untouched.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace floquet {

// Fail-closed status. Negative values are errors; Ok is 0. Every refusal maps
// to a stable "NODATA:<reason>" token for server/self-check telemetry.
enum class FloquetStatus : int32_t {
    Ok                 = 0,
    InvalidArgument    = -1, // bad config or request field
    NonFinitePhase     = -2, // NaN/Inf escaped the bounded phase step
    InvalidPeriod      = -3, // drive period is zero or out of range
    Overloaded         = -4, // bounded queue is full
    DuplicateRequest   = -5, // req_id already queued
    TamperDetected     = -6, // receipt digest mismatch
};

// Stable reason token: "OK" for Ok, otherwise "NODATA:<reason>".
const char * floquet_status_reason(FloquetStatus status) noexcept;

// One-line, test-checkable statement of the claim boundary.
const char * floquet_boundary_notice() noexcept;

// Bounded configuration. All doubles must be finite and in range; an invalid
// configuration makes every planning operation fail closed with a typed status.
struct FloquetConfig {
    uint32_t max_slots            = 8;      // parallel batch cap, [1,64]
    uint32_t max_queue            = 1024;   // bounded queue, [1,1<<20]
    uint32_t period_ticks         = 16;     // drive period P, [1,1<<20]
    double   dt                   = 1.0;    // phase step scale, (0,1]
    double   drive_coupling       = 0.8;    // K_drive, [0,8]
    double   oscillator_coupling  = 0.4;    // K_osc,   [0,8]
    uint32_t max_subharmonic      = 4;      // k cap,   [1,8]
    double   lock_tolerance       = 0.5;    // phase error (rad), (0,pi]
    double   lock_threshold       = 0.35;   // degrade if r below this, [0,1]
    uint32_t aging_ticks          = 2;      // ticks per aging step, >= 1
    uint32_t fairness_cap         = 8;      // per-prefix-group slots per tick
    double   stability_limit      = 1.5;    // max |dtheta| per tick (rad), (0,16]
};

// Inference request submitted to the scheduler. priority is bounded to
// [-8,8], affinity to [0,1], subharmonic to [1,max_subharmonic].
struct FloquetRequest {
    uint64_t    req_id        = 0;   // must be non-zero
    std::string prefix_hash;         // <= 128 bytes, affinity group key
    uint32_t    prompt_tokens = 0;
    uint32_t    decode_budget = 1;   // >= 1
    uint32_t    decoded_tokens = 0;  // <= decode_budget
    double      priority      = 0.0;
    double      affinity      = 0.0;
    bool        interactive   = false;
    uint32_t    subharmonic   = 1;   // classical periodic cadence k
};

// Observable oscillator state of one queued request after the last tick.
struct FloquetSlot {
    uint64_t req_id       = 0;
    double   phase        = 0.0; // radians, [0, 2*pi)
    double   omega        = 0.0; // natural frequency, rad/tick, bounded
    double   phase_step   = 0.0; // last bounded phase increment
    double   lock_error   = 0.0; // wrap(k*theta - phi), radians
    double   alignment    = 0.0; // cos(lock_error), [-1,1]
    uint32_t subharmonic  = 1;
    uint32_t locked_ratio = 0;   // k when locked, 0 otherwise
    bool     locked       = false;
};

// One admitted slot in a tick plan.
struct FloquetBatchEntry {
    uint64_t req_id       = 0;
    uint32_t slot         = 0; // 0-based dispatch order
    uint32_t prefix_group = 0; // contiguous group ordinal in this batch
    int64_t  score_micro  = 0; // deterministic integer score
    uint32_t subharmonic  = 1;
    bool     cadence_gated = false; // dispatched by the overdue fallback
};

// Deterministic plan for one tick. Advances the oscillator field and aging but
// does not remove admitted requests; the caller reports completion.
struct FloquetPlan {
    FloquetStatus             status = FloquetStatus::Ok;
    std::string               refusal_reason;
    uint64_t                  tick = 0;
    uint64_t                  drive_cycle = 0;
    uint32_t                  effective_slots = 0;
    double                    order_parameter = 0.0; // r in [0,1]
    double                    mean_phase = 0.0;      // psi in [0, 2*pi)
    uint32_t                  locked_slots = 0;
    uint32_t                  subharmonic_locks = 0;
    bool                      degraded = false; // fairness fallback active
    std::vector<FloquetBatchEntry> batch;
    std::vector<uint64_t>     admitted_ids;
    std::vector<FloquetSlot>  slots; // all queued oscillators
    uint32_t                  queued_count = 0;
    uint32_t                  completed_count = 0;
    std::string               receipt_digest; // SHA-256 hex over plan fields
};

// Classical phase-locked scheduler. Deterministic for a fixed call sequence:
// sort keys are (score desc, prefix asc, enqueue sequence asc, req_id asc).
class FloquetScheduler {
public:
    explicit FloquetScheduler(FloquetConfig cfg = {});

    const FloquetConfig & config() const noexcept { return cfg_; }

    // Validates and appends a request. Fails closed with a typed status.
    FloquetStatus enqueue(const FloquetRequest & req, std::string * err = nullptr);

    // Advances the oscillator field by one tick and computes one dispatch plan.
    FloquetPlan plan_tick();

    // Removes a finished request from the queue. Returns false if unknown.
    bool mark_completed(uint64_t req_id);

    const std::vector<FloquetSlot> & last_slots() const noexcept { return slots_; }
    size_t   queue_size() const noexcept { return queue_.size(); }
    uint32_t completed_count() const noexcept { return completed_; }
    uint64_t tick_count() const noexcept { return tick_; }

private:
    struct Queued {
        FloquetRequest req;
        uint64_t       seq = 0;
        double         theta = 0.0;
        double         omega = 0.0;
        double         phase_step = 0.0;
        double         lock_error = 0.0;
        double         alignment = 0.0;
        uint32_t       locked_ratio = 0;
        uint32_t       wait_ticks = 0;
    };

    FloquetConfig              cfg_;
    FloquetStatus              cfg_status_ = FloquetStatus::Ok;
    std::vector<Queued>        queue_;
    std::vector<FloquetSlot>   slots_;
    uint64_t                   next_seq_ = 0;
    uint64_t                   tick_ = 0;
    uint32_t                   completed_ = 0;
};

// Recomputes the receipt digest from plan fields (ignores receipt_digest).
std::string compute_plan_digest(const FloquetPlan & plan);

// True when receipt_digest matches the recomputed digest.
bool verify_plan_digest(const FloquetPlan & plan);

// -----------------------------------------------------------------------------
// Matched deterministic controls on synthetic workloads.
// -----------------------------------------------------------------------------

enum class SchedPolicy : int32_t {
    RoundRobin     = 0, // arrival order, no priority
    StaticPriority = 1, // strict priority, no aging
    FloquetPhase   = 2, // phase-locked score + aging + cadence + group cap
};

const char * sched_policy_name(SchedPolicy policy) noexcept;

// Synthetic workload item. release_tick staggers arrival.
struct WorkloadItem {
    FloquetRequest request;
    uint64_t       release_tick = 0;
};

struct PolicyStats {
    SchedPolicy policy = SchedPolicy::RoundRobin;
    uint32_t    completed = 0;
    uint32_t    starved = 0;          // never started within the horizon
    uint32_t    max_wait_ticks = 0;
    double      mean_wait_ticks = 0.0;
    double      jain_fairness = 0.0;  // Jain index over (wait + 1)
    uint32_t    total_admissions = 0;
    uint32_t    subharmonic_dispatches = 0;
    uint32_t    degraded_ticks = 0;
};

// Runs one policy over a synthetic workload. decode_budget is the number of
// service units a request needs; each admission delivers one unit. All three
// policies share the same service semantics and slot cap.
PolicyStats run_synthetic_workload(
    const std::vector<WorkloadItem> & workload,
    SchedPolicy policy,
    FloquetConfig cfg,
    uint32_t horizon_ticks);

} // namespace floquet
} // namespace cyber_llama
