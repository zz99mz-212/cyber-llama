// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module pipeline_parallel; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// cyber-llama deterministic pipeline-parallel execution / prefetch planner
// prototype (clean-room, R233).
//
// Standalone, model-agnostic C++17 prototype. It consumes bounded descriptors
// of pipeline stages (layers) assigned to devices, of devices (GPU VRAM / CPU
// RAM with compute and interconnect hints) and of a microbatch/token sequence,
// and produces a deterministic event schedule (transfer / compute) with
// prefetch overlapped with compute, dependency ordering, per-stage double
// buffering, stall / backpressure accounting, memory-cap enforcement and
// cancellation / timeout handling.
//
// Execution model:
//   * stages form a DAG (`depends_on`); a stage executes on one device and
//     produces `activation_bytes` per microbatch for each successor;
//   * one compute engine per device serializes all compute on that device;
//     one ingress transfer engine per device serializes all activation
//     transfers into it;
//   * a stage owns `buffer_slots` input-activation buffers; a transfer into
//     the stage reserves one buffer per predecessor edge and holds it until
//     that stage's compute for the same microbatch completes.  Compute for a
//     microbatch is in-order per stage (microbatch m-1 before m), so with
//     `buffer_slots >= 2 * in_degree` the transfer for m+1 overlaps compute m
//     (double buffering); with `buffer_slots == in_degree` it cannot and the
//     schedule degrades to a no-prefetch pipeline;
//   * a transfer for microbatch m is only issued once compute m-1 of the same
//     stage has been *scheduled* (bounded lookahead depth 1), so every buffer
//     occupant has a known release time: buffer accounting is exact and the
//     schedule is deadlock-free by construction when the DAG is acyclic and
//     slots >= in_degree;
//   * durations are integer microseconds converted once from finite doubles
//     (compute: flops / (GFLOP/s * 1000); transfer: bytes / (GB/s * 1000) +
//     latency), so the event trace and its SHA-256 receipt are deterministic.
//
// Controls and comparison:
//   * `OverlapPrefetch` is the planner above;
//   * `PipelineNoPrefetch` is the matched control that forces one buffer per
//     input edge (no transfer/compute overlap on a stage's buffers);
//   * `Serial` executes microbatches one at a time, stage by stage, with no
//     overlap at all;
//   * `compare()` runs all three on the same input and reports makespan,
//     stall, throughput and speedups.
//
// Fail-closed typed status:
//   * OK                       -> "OK"
//   * empty/malformed/nonfinite/out-of-range/limit/cancelled input
//                              -> "NODATA:<reason>"
//   * cyclic stage graph, memory-cap violation, too few buffers, timeout or
//     scheduling deadlock           -> "RED:<reason>"
//
// Every schedule carries a canonical JSON preimage and a SHA-256 receipt
// (`input_sha256` + `schedule_sha256`); `verify_schedule()` detects trace,
// metric, digest or input-binding tampering and checks dependency, ordering
// and engine-serialization invariants.
//
// There is NO randomness, wall clock, filesystem, network, llama/ggml header,
// GPU driver or external library dependency. All arithmetic is classical
// scalar CPU logic. All costs are ESTIMATES derived from caller-supplied
// hints, not measurements. No quantum, plasma or physical-spacetime claim is
// made. Test fixtures in the accompanying unit test are SYNTHETIC.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace pipeline_parallel {

inline constexpr uint32_t kSchemaVersion = 1u;
inline constexpr uint32_t kHardMaxDevices = 64u;
inline constexpr uint32_t kHardMaxStages = 1024u;
inline constexpr uint32_t kHardMaxMicrobatches = 1024u;
inline constexpr uint32_t kHardMaxBufferSlots = 64u;
// Upper bound on stage_count * microbatch_count tasks.
inline constexpr uint32_t kHardMaxStageMicrobatchPairs = 1u << 20;
inline constexpr size_t kMaxNameBytes = 128u;

// "classical-cpu-deterministic" (explicitly contains no quantum claim).
const char * execution_class() noexcept;
// Audit note stating the synthetic/estimate scope and classical-only claim.
const char * scope_note() noexcept;

// ---------------------------------------------------------------------------
// Status / typed tokens
// ---------------------------------------------------------------------------

enum class Status : int32_t {
    Ok = 0,
    RedCycle = 1,               // cyclic stage dependency graph
    RedCapacityExceeded = 2,    // weights + buffers exceed device memory
    RedInsufficientBuffers = 3, // buffer_slots < in_degree
    RedTimeout = 4,            // max_time_us exceeded
    RedDeadlock = 5,           // scheduler could not make progress
    RedTamper = 6,             // receipt digest or input binding tampered
    RedInvariant = 7,          // receipt valid but trace/metrics inconsistent
    NoDataEmptyDevices = -1,
    NoDataEmptyStages = -2,
    NoDataEmptyMicrobatches = -3,
    NoDataInvalidConfig = -4,
    NoDataMissingField = -5,
    NoDataOutOfRange = -6,
    NoDataNonFinite = -7,
    NoDataLimitExceeded = -8,
    NoDataDuplicateId = -9,
    NoDataCancelled = -10,
};

const char * status_name(Status status) noexcept;
// Stable token: "OK", "RED:<reason>" or "NODATA:<reason>".
const char * status_token(Status status) noexcept;
bool status_is_ok(Status status) noexcept;
bool status_is_red(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;

enum class DeviceKind : int32_t { Gpu = 0, Cpu = 1 };
const char * device_kind_name(DeviceKind kind) noexcept;

enum class Mode : int32_t {
    OverlapPrefetch = 0,   // planner: prefetch overlapped with compute
    PipelineNoPrefetch = 1, // control: one buffer per input edge
    Serial = 2,            // control: no overlap at all
};
const char * mode_name(Mode mode) noexcept;

// ---------------------------------------------------------------------------
// Input schema
// ---------------------------------------------------------------------------

// All double fields must be finite. compute_gflops and bandwidth_gbps must be
// > 0; transfer_latency_us must be >= 0. memory_bytes is the hard VRAM/RAM cap
// for resident weights plus activation buffers on this device (0 means no
// capacity, which is only satisfiable by a stage-free device).
struct DeviceSpec {
    std::string id;                    // non-empty, unique
    DeviceKind kind = DeviceKind::Gpu;
    uint64_t memory_bytes = 0;
    double compute_gflops = 0.0;
    double bandwidth_gbps = 0.0;        // GB/s == 1000 bytes/us
    double transfer_latency_us = 0.0;
};

struct StageSpec {
    std::string name;
    uint32_t device_index = 0;
    uint64_t compute_flops_per_token = 0; // 0 is a legal pass-through stage
    uint64_t weight_bytes = 0;            // resident on the device
    uint64_t activation_bytes = 0;        // output per microbatch, per successor
    uint32_t buffer_slots = 2;            // 1..kHardMaxBufferSlots, >= in_degree
    std::vector<uint32_t> depends_on;     // predecessor stage indices
};

struct MicrobatchSpec {
    std::string id;
    uint32_t tokens = 1;    // >= 1
    uint64_t release_us = 0;
};

struct ScheduleConfig {
    Mode mode = Mode::OverlapPrefetch;
    uint64_t max_time_us = 0;     // 0 = no timeout
    uint64_t cancel_after_us = 0; // 0 = no time-based cancellation
    bool cancel_requested = false;
};

struct Input {
    ScheduleConfig config;
    std::vector<DeviceSpec> devices;
    std::vector<StageSpec> stages;
    std::vector<MicrobatchSpec> microbatches;
};

// ---------------------------------------------------------------------------
// Schedule output
// ---------------------------------------------------------------------------

enum class EventKind : int32_t { Transfer = 0, Compute = 1 };
const char * event_kind_name(EventKind kind) noexcept;

struct Event {
    uint32_t seq = 0;             // dense, canonical chronological order
    EventKind kind = EventKind::Compute;
    uint32_t stage_index = 0;
    uint32_t microbatch_index = 0;
    // Transfer: representative source device (lowest-index predecessor) and
    // the destination device whose ingress engine and buffers are used.
    // Compute: both equal the executing device.
    uint32_t src_device_index = 0;
    uint32_t dst_device_index = 0;
    uint32_t buffer_slots = 0; // held activation buffers (in_degree)
    uint64_t bytes = 0;       // transfer: summed activation bytes (0 compute)
    uint64_t ready_us = 0;    // dependency-ready time
    uint64_t start_us = 0;
    uint64_t duration_us = 0;
    uint64_t end_us = 0;
    uint64_t stall_us = 0;    // start_us - ready_us (resource/backpressure)
    bool prefetched = false;  // transfer overlapped a compute on dst_device
};

struct DeviceMetrics {
    uint32_t device_index = 0;
    std::string id;
    DeviceKind kind = DeviceKind::Gpu;
    uint64_t compute_busy_us = 0;
    uint64_t transfer_busy_us = 0;
    uint64_t idle_us = 0; // makespan - compute_busy_us (0 when saturated)
    uint32_t compute_events = 0;
    uint32_t transfer_events = 0;
};

struct Metrics {
    uint64_t makespan_us = 0;
    uint64_t total_compute_us = 0;
    uint64_t total_transfer_us = 0;
    uint64_t total_stall_us = 0;
    uint64_t critical_path_us = 0; // single-microbatch DAG lower bound
    uint64_t bubble_us = 0;        // device_count*makespan - compute busy
    uint32_t microbatch_count = 0;
    uint32_t stage_count = 0;
    uint32_t device_count = 0;
    uint32_t event_count = 0;
    uint32_t transfer_events = 0;
    uint32_t compute_events = 0;
    uint32_t prefetch_events = 0;
    uint64_t tokens = 0;
    double throughput_microbatches_per_s = 0.0;
    double throughput_tokens_per_s = 0.0;
    double compute_utilization = 0.0; // total_compute / (devices * makespan)
};

struct Schedule {
    uint32_t schema_version = kSchemaVersion;
    bool synthetic = true;
    std::string execution_class = "classical-cpu-deterministic";
    Mode mode = Mode::OverlapPrefetch;
    Status status = Status::NoDataEmptyStages;
    std::string reason = "NODATA:empty-stages";
    bool feasible = false;
    std::string input_sha256;
    Metrics metrics;
    std::vector<DeviceMetrics> devices;
    std::vector<Event> events;
    std::string schedule_sha256;
};

// Deterministic schedule for input.config.mode. Never throws for
// caller-controlled content; malformed or unsatisfiable input yields a typed
// status (with a partial, internally consistent trace where one exists).
Schedule schedule(const Input & input);

// ---------------------------------------------------------------------------
// Matched control comparison
// ---------------------------------------------------------------------------

struct Comparison {
    bool ok = false;
    std::string status_token = "NODATA:empty-stages";
    uint64_t serial_makespan_us = 0;
    uint64_t no_prefetch_makespan_us = 0;
    uint64_t overlap_makespan_us = 0;
    uint64_t serial_stall_us = 0;
    uint64_t no_prefetch_stall_us = 0;
    uint64_t overlap_stall_us = 0;
    double serial_throughput = 0.0;
    double no_prefetch_throughput = 0.0;
    double overlap_throughput = 0.0;
    double speedup_vs_serial = 0.0;
    double speedup_vs_no_prefetch = 0.0;
    uint64_t saved_vs_serial_us = 0;
    uint64_t saved_vs_no_prefetch_us = 0;
    std::string verdict;
};

// Runs OverlapPrefetch, PipelineNoPrefetch and Serial on the same input.
// ok is false (and verdict is the first failing status token) when any of the
// three schedules fails.
Comparison compare(const Input & input);

// ---------------------------------------------------------------------------
// Hashing / verification
// ---------------------------------------------------------------------------

// Lowercase 64-character SHA-256 hex digest (self-contained FIPS 180-4).
std::string sha256_hex(std::string_view data);

// Canonical JSON of the full input descriptor (including config mode).
std::string canonical_input_json(const Input & input);
std::string compute_input_sha256(const Input & input);

// Canonical JSON preimage of a schedule (all fields except schedule_sha256).
std::string canonical_schedule_json(const Schedule & schedule);
std::string compute_schedule_sha256(const Schedule & schedule);

// Checks receipt integrity, status/reason agreement, canonical event order,
// dense sequence numbers, dependency ordering, per-stage in-order compute,
// per-device compute serialization and metric/event consistency.
bool verify_schedule(const Schedule & schedule, std::string * error = nullptr);

// As above, plus input binding (input_sha256) and recomputation of every event
// duration, byte count, buffer count and device assignment from the input.
bool verify_schedule(const Schedule & schedule, const Input & input,
                     std::string * error = nullptr);

// Typed verification over the same checks:
//   OK                 -> receipt and invariants verified
//   NODATA:missing-field -> schedule_sha256 absent or malformed
//   RED:tamper         -> receipt digest mismatch or input binding mismatch
//   RED:invariant      -> receipt digest is valid but the trace/metrics violate
//                         an ordering, serialization or consistency invariant
// When input is null only the self-contained checks are performed.
Status verify_schedule_status(const Schedule & schedule,
                              const Input * input = nullptr,
                              std::string * error = nullptr);

} // namespace pipeline_parallel
} // namespace cyber_llama
