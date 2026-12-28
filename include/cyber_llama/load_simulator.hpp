#pragma once

// -----------------------------------------------------------------------------
// load_simulator.hpp - deterministic discrete-event serving/load simulator
// (clean-room C++17 prototype, R181).
//
// CLAIM BOUNDARY (read first):
//   This is a CLASSICAL, deterministic, synthetic-trace simulator for a local
//   inference server. It performs no hardware measurement, no live benchmark
//   and no learning. Every latency it reports is a MODEL output over synthetic
//   requests, never a measurement of a real model or device. It makes no
//   quantum algorithm, quantum device, quantum speedup or physical-spacetime
//   claim.
//
// Model:
//   One serving instance with `slots` sequence slots and a KV arena cap. Time
//   is a discrete event timeline in nanoseconds. A step is one batched forward
//   pass: its duration is the prefill work plus decode work divided by the
//   effective (thermal-scaled) throughput. Requests arrive with prompt and
//   output token counts, a priority, an optional shared-prefix key and an
//   optional cancellation time.
//
// Laws encoded here:
//   - Determinism: event ordering is (time_ns, rank, sequence, id); there is no
//     randomness and no wall-clock read. Identical inputs produce an identical
//     receipt and SHA-256 on any run.
//   - Typed absence: an empty workload reports NODATA metrics, never
//     zeros-as-data (`Percentiles::available == false`).
//   - Bounded queues: an arrival beyond `max_queue` waiting requests is refused
//     with RED:queue-full, never silently dropped.
//   - No over-admission: on admission a request reserves its full
//     (prompt + output) KV bytes; reserved KV never exceeds the arena and the
//     running set never exceeds `slots`.
//   - Fail-closed gates: quiet hours refuse arrivals with
//     NODATA:local-model-forbidden-quiet-hours unless explicitly overridden; a
//     thermally denied service refuses arrivals with NODATA:thermal-unavailable.
//   - Cancellation releases the slot and KV immediately. The in-flight step
//     keeps its already-committed duration, so wasted compute is visible in
//     `busy_ns`, not hidden.
//
// Integration seams (the simulator is a policy leaf, not a server):
//   - `resource_planner` supplies slots / VRAM envelope and admission caps;
//   - `thermal_power_governor` supplies `thermal_factor` / `thermal_deny`;
//   - `plasma_scheduler` / `floquet_scheduler` choose the queue policy;
//   - `kv_arena` / `dynamic_arch` supply KV bytes per token;
//   - the server batch scheduler consumes `QueuePolicy` + `BatchingMode`.
//   The live C ABI (cyber_llama_ext.h) is untouched.
//
// Dependencies: C++17 standard library only.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyber_llama {
namespace load_simulator {

inline constexpr uint32_t kLoadSimReceiptVersion = 1u;

// -----------------------------------------------------------------------------
// Typed outcomes
// -----------------------------------------------------------------------------

enum class SimCode : int32_t {
    Ok                 = 0,  // OK
    InvalidArgument    = -1, // NODATA:invalid-argument
    InvalidConfig      = -2, // NODATA:invalid-config
    QueueFull          = -3, // RED:queue-full
    VramExceeded       = -4, // RED:vram-exceeded
    QuietHours         = -5, // NODATA:local-model-forbidden-quiet-hours
    ThermalUnavailable = -6, // NODATA:thermal-unavailable
    Cancelled          = -7, // NODATA:cancelled
    Overflow           = -8, // NODATA:overflow
    NonFinite          = -9, // NODATA:non-finite
    DuplicateRequest   = -10, // NODATA:duplicate-request
    StepLimit          = -11, // RED:step-limit
};

const char * sim_code_reason(SimCode code) noexcept;

struct Outcome {
    SimCode     code   = SimCode::Ok;
    std::string reason = "OK";

    bool ok() const noexcept { return code == SimCode::Ok; }
};

// -----------------------------------------------------------------------------
// Scheduling configuration
// -----------------------------------------------------------------------------

enum class QueuePolicy : int32_t {
    Fcfs           = 0, // admission and service in arrival order
    StaticPriority = 1, // higher `priority` first; arrival/id tie-break
    RoundRobin     = 2, // arrival order admission; equal-share prefill budget
};

enum class BatchingMode : int32_t {
    Static     = 0, // a batch drains before new work is admitted
    Continuous = 1, // freed slots are refilled while other sequences run
};

const char * queue_policy_name(QueuePolicy policy) noexcept;
const char * batching_mode_name(BatchingMode mode) noexcept;

struct ModelConfig {
    double   prefill_tokens_per_sec     = 2000.0; // prompt tokens / second
    double   decode_tokens_per_sec      = 50.0;   // output tokens / second
    uint32_t max_batch_tokens           = 256;    // prefill token budget per step
    uint32_t max_batch_requests         = 4;      // sequences per step
    uint32_t max_prefill_chunk          = 128;    // chunked prefill cap per request/step
    uint32_t slots                     = 2;      // resident sequence slots
    uint64_t kv_bytes_per_token        = 4096;   // KV bytes per prompt/output token
    uint64_t vram_kv_bytes             = 64ull << 20; // KV arena capacity
    double   prefix_hit_prefill_factor = 0.1;    // cached-prefix work fraction [0,1]
    bool     chunked_prefill           = true;   // false: one exclusive full prefill
};

struct ServiceConfig {
    bool     quiet_hours             = false;
    bool     quiet_hours_override    = false;
    uint64_t quiet_hours_until_ns    = 0;    // arrivals before this are refused while quiet
    bool     thermal_deny            = false; // refuse new arrivals when thermally denied
    double   thermal_factor          = 1.0;  // (0,1] throughput multiplier
    uint64_t starvation_threshold_ns = 1000000000ull; // 1 s queue-wait threshold
    uint64_t step_ns_floor           = 1;    // minimum step duration (> 0)
    uint32_t max_queue               = 1024; // waiting requests before RED:queue-full
};

struct SimConfig {
    ModelConfig  model;
    ServiceConfig service;
    QueuePolicy  policy   = QueuePolicy::Fcfs;
    BatchingMode batching = BatchingMode::Continuous;
};

// -----------------------------------------------------------------------------
// Requests
// -----------------------------------------------------------------------------

struct Request {
    uint64_t id                   = 0;  // unique within a run
    uint64_t arrival_ns           = 0;
    uint32_t prompt_tokens        = 0;
    uint32_t output_tokens        = 1;
    int32_t  priority            = 0;  // higher is more important
    uint64_t prefix_key          = 0;  // 0 = no shared prefix
    uint32_t cached_prefix_tokens = 0; // known prefix hit at arrival
    uint64_t cancel_at_ns        = 0;  // 0 = never
};

// -----------------------------------------------------------------------------
// Metrics
// -----------------------------------------------------------------------------

// Nearest-rank percentiles over the sampled values; `available == false` with
// `samples == 0` is typed NODATA (never a zero pretending to be data).
struct Percentiles {
    bool     available = false;
    uint64_t samples   = 0;
    double   mean_ns   = 0.0;
    double   p50_ns    = 0.0;
    double   p95_ns    = 0.0;
    double   p99_ns    = 0.0;
    double   max_ns    = 0.0;
};

struct PriorityStats {
    int32_t  priority     = 0;
    uint64_t requests     = 0;
    uint64_t starved      = 0; // completed with wait_ns > starvation threshold
    uint64_t max_wait_ns  = 0;
    double   mean_wait_ns = 0.0;
};

struct SimMetrics {
    bool     has_requests = false;

    uint64_t requests_total     = 0;
    uint64_t completed          = 0;
    uint64_t cancelled          = 0;
    uint64_t rejected           = 0;
    uint64_t rejected_queue_full = 0;
    uint64_t rejected_vram      = 0;
    uint64_t rejected_quiet_hours = 0;
    uint64_t rejected_thermal   = 0;
    uint64_t rejected_overflow  = 0;

    // Totals over completed requests only.
    uint64_t prompt_tokens       = 0;
    uint64_t output_tokens       = 0;
    uint64_t prefill_work_tokens = 0; // weighted: prefix hits cost the factor
    uint64_t prefix_hit_tokens   = 0;

    uint64_t steps      = 0;
    uint64_t makespan_ns = 0; // first arrival -> last completion/cancellation
    uint64_t busy_ns     = 0; // sum of committed step durations

    uint32_t slots              = 0;
    uint32_t peak_running       = 0;
    uint64_t kv_reserved_peak_bytes = 0;
    uint64_t kv_capacity_bytes  = 0;

    uint64_t starvation_events = 0;
    std::vector<PriorityStats> per_priority; // ascending priority

    Percentiles ttft_ns;   // time to first token, from arrival
    Percentiles tpot_ns;   // time per output token after the first
    Percentiles wait_ns;   // arrival -> admission (queueing delay)
    Percentiles latency_ns; // arrival -> completion

    bool   throughput_available = false;
    double output_tokens_per_sec = 0.0;
    double requests_per_sec     = 0.0;
    double utilization          = 0.0; // busy / makespan when makespan > 0
};

// One record per input request, in input order.
struct RequestRecord {
    uint64_t id       = 0;
    int32_t  priority = 0;
    SimCode  code     = SimCode::Ok; // Ok == completed; else the refusal/cancel code
    std::string reason = "OK";

    uint32_t prompt_tokens    = 0;
    uint32_t output_tokens    = 0;
    uint32_t output_generated = 0; // includes the first token

    uint64_t arrival_ns    = 0;
    uint64_t admitted_ns   = 0; // 0 when never admitted
    uint64_t first_token_ns = 0;
    uint64_t completion_ns = 0;

    uint64_t wait_ns    = 0; // admitted - arrival (completed requests)
    uint64_t ttft_ns    = 0; // first token - arrival
    uint64_t latency_ns = 0; // completion - arrival

    bool   has_ttft = false;
    bool   has_tpot = false;
    double tpot_ns  = 0.0;

    uint64_t prefill_work_tokens = 0;
    uint64_t prefix_hit_tokens   = 0;
    uint64_t kv_bytes           = 0; // peak reservation for this request
};

// Structural invariants checked while simulating. A violation means the
// simulator itself is inconsistent; the run then fails closed.
struct SimInvariants {
    bool bounded_queue          = true;
    bool no_slot_over_admission = true;
    bool kv_within_capacity     = true;
    bool monotonic_time         = true;
    bool requests_accounted     = true;

    bool ok() const noexcept {
        return bounded_queue && no_slot_over_admission && kv_within_capacity &&
               monotonic_time && requests_accounted;
    }
};

struct SimResult {
    Outcome outcome;
    SimMetrics metrics;
    SimInvariants invariants;
    std::vector<RequestRecord> requests; // input order, one per request
    std::string receipt_text;            // canonical deterministic receipt
    std::string receipt_sha256;          // SHA-256 over receipt_text
};

// -----------------------------------------------------------------------------
// Engine
// -----------------------------------------------------------------------------

class Simulator {
public:
    explicit Simulator(SimConfig config);
    ~Simulator();

    Simulator(Simulator && other) noexcept;
    Simulator & operator=(Simulator && other) noexcept;
    Simulator(const Simulator &) = delete;
    Simulator & operator=(const Simulator &) = delete;

    const SimConfig & config() const noexcept;

    // Validation of the constructor's configuration (never throws).
    Outcome config_status() const;

    // Seeds the shared-prefix cache. `tokens` is the cached prefix length.
    // Returns NODATA:invalid-argument for a zero length.
    Outcome prime_prefix(uint64_t key, uint32_t tokens);

    // Simulates the workload. The shared-prefix cache is seeded by
    // prime_prefix()/Request::cached_prefix_tokens and is not mutated across
    // runs (a run works on a copy), so repeated runs are bit-identical.
    SimResult run(const std::vector<Request> & requests);

    // Clears the seeded prefix cache.
    void reset();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Self-contained FIPS 180-4 SHA-256 (also used by the receipt tamper check).
// `data` may be nullptr when `len == 0`.
std::string sha256_hex(const uint8_t * data, size_t len);
std::string receipt_sha256(const std::string & receipt_text);

} // namespace load_simulator
} // namespace cyber_llama
