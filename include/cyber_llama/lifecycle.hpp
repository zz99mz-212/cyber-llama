// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module lifecycle; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (deterministic server lifecycle/health/readiness state machine).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// lifecycle.hpp - clean-room deterministic server lifecycle / health /
// readiness / drain / restart-backoff controller prototype (R250).
//
// CLAIM BOUNDARY (read first):
//   This is a purely CLASSICAL CPU, deterministic control-plane prototype.
//   There is no quantum algorithm, no quantum device and no quantum speedup
//   claim. No threads are required, no wall clock is read, no randomness is
//   used and no llama/ggml dependency is pulled in. Callers (or synthetic
//   tests) supply a monotonic millisecond timestamp and dependency health
//   reports; the controller supplies deterministic state transitions,
//   receipts and metrics.
//
// Responsibilities:
//   * explicit states Starting / Ready / Draining / Stopping / Stopped /
//     Failed with an allow-list transition graph and fail-closed rejection of
//     every other transition;
//   * liveness and readiness probes over four dependency checks (model load,
//     KV store, GPU/thermal, disk). Missing/unavailable checks are typed
//     NODATA ("NODATA:<reason>"), failing checks are RED; readiness is never
//     fabricated from an absent check. Liveness is process liveness plus the
//     model-load dependency;
//   * request admission/gate during states and dependency health; bounded
//     in-flight request tracking with deterministic IDs, completion, explicit
//     cancel and capacity guard;
//   * graceful drain with an in-flight drain timeout that cancels remaining
//     requests in ascending ID order, then a Stopping -> Stopped shutdown
//     sequence;
//   * deterministic jitter-free restart/backoff (base * multiplier^attempt,
//     hard cap, max attempts, exhausted), with attempt reset once Ready;
//   * signal/event abstraction (Terminate/Interrupt request graceful
//     shutdown; Hangup/User1 are deterministically ignored) that never
//     installs an OS handler and is driven only through explicit calls;
//   * monotonic event ordering, bounded transition history with chained
//     SHA-256 state receipts, canonical config digest, receipt verification,
//     chain verification, integrity verification and a fail-closed tamper
//     latch;
//   * metrics counters/gauges and matched control modes for synthetic
//     comparison only (ControlFailOpenReadiness, ControlZeroBackoff).
//
// Not wired to the live C ABI, server loop, model_hot_reload, thermal
// governor or metrics registry here; this prototype is standalone and only
// exposes integration seams through value types and pure controller calls.
//
// Integration seams (caller-owned adapters):
//   * server loop        -> Event/signal adapter -> handle_event/handle_signal
//   * model hot reload   -> report_health(Dependency::ModelLoad, ...)
//   * KV store / disk    -> report_health(Dependency::KvStore/Disk, ...)
//   * thermal governor   -> report_health(Dependency::GpuThermal, ...)
//   * metrics registry   -> scrape Metrics into the registry adapter
//   * supervisor         -> StateReceipt history / verify_receipt_chain
// -----------------------------------------------------------------------------

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace lifecycle {

inline constexpr uint32_t kReceiptVersion = 1u;
inline constexpr uint32_t kDependencyCount = 4u;

// Hard bounds; Config is rejected (fail closed) outside these ranges.
inline constexpr uint64_t kHardMaxTimestampMs = 1ULL << 52u;
inline constexpr uint64_t kHardMaxDurationMs = 86400000ULL; // one day
inline constexpr uint32_t kHardMaxInFlight = 65536u;
inline constexpr uint32_t kHardMaxHistory = 4096u;
inline constexpr uint32_t kHardMaxEvents = 16384u;
inline constexpr uint32_t kHardMaxRestartAttempts = 64u;
inline constexpr uint32_t kHardMaxBackoffMultiplier = 64u;
inline constexpr size_t kHardMaxDetailLen = 160u;

// Genesis predecessor digest for the first receipt in a chain (64 hex zeros).
inline constexpr const char * kGenesisReceiptSha256 =
    "0000000000000000000000000000000000000000000000000000000000000000";

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * execution_class() noexcept;
// Explicit scope statement for audits / receipts.
const char * claim() noexcept;

// -----------------------------------------------------------------------------
// States and transition graph
// -----------------------------------------------------------------------------

enum class State : int32_t {
    Starting = 0,
    Ready    = 1,
    Draining = 2,
    Stopping = 3,
    Stopped  = 4,
    Failed   = 5,
};

const char * state_name(State state) noexcept;
bool state_is_active(State state) noexcept;
// True only for the explicit allow-list transition graph:
//   Starting -> Ready | Stopping | Failed
//   Ready    -> Draining | Failed
//   Draining -> Stopping | Failed
//   Stopping -> Stopped | Failed
//   Failed   -> Starting
//   Stopped  -> (terminal)
bool transition_allowed(State from, State to) noexcept;

// -----------------------------------------------------------------------------
// Dependency health and typed absence
// -----------------------------------------------------------------------------

enum class Dependency : uint32_t {
    ModelLoad  = 0,
    KvStore    = 1,
    GpuThermal = 2,
    Disk       = 3,
};

const char * dependency_name(Dependency dependency) noexcept;

enum class HealthStatus : int32_t {
    Healthy = 0,
    Failing = 1,
    NoData  = 2, // check unavailable / unprobed; typed absence, fail closed
};

const char * health_status_name(HealthStatus status) noexcept;

struct DependencyCheck {
    HealthStatus status = HealthStatus::NoData;
    std::string reason = "unprobed";
};

struct HealthReport {
    std::array<DependencyCheck, kDependencyCount> deps{};
};

// -----------------------------------------------------------------------------
// Status codes and reason tokens
// -----------------------------------------------------------------------------

enum class Code : int32_t {
    Ok                   = 0,
    Nodata               = 1,
    Rejected             = 2,
    Wait                 = 3,
    InvalidConfig        = -1,
    InvalidTransition    = -2,
    NotReady             = -3,
    NoDataDependency     = -4,
    RequestRejected      = -5,
    UnknownRequest       = -6,
    TimestampRegression  = -7,
    Tampered             = -8,
    Exhausted            = -9,
    Capacity             = -10,
    InvalidArgument      = -11,
    Closed               = -12,
};

const char * code_name(Code code) noexcept;

struct Status {
    Code code = Code::Ok;
    std::string reason = "OK";

    bool ok() const noexcept { return code == Code::Ok; }
    bool nodata() const noexcept {
        return code == Code::Nodata || code == Code::NoDataDependency ||
               reason.rfind("NODATA:", 0) == 0;
    }
};

// -----------------------------------------------------------------------------
// Configuration and matched controls
// -----------------------------------------------------------------------------

enum class Mode : int32_t {
    Guarded = 0,
    // Synthetic matched control ONLY: ignores dependency health for liveness /
    // readiness / mark_ready / admission. Never a production default.
    ControlFailOpenReadiness = 1,
    // Synthetic matched control ONLY: restart backoff delay is always 0 while
    // max attempts still applies. Never a production default.
    ControlZeroBackoff = 2,
};

const char * mode_name(Mode mode) noexcept;

struct Config {
    Mode mode = Mode::Guarded;
    uint64_t drain_timeout_ms = 30000;
    uint32_t max_in_flight = 256;
    uint32_t max_history = 512;
    uint32_t max_events = 2048;
    uint64_t base_backoff_ms = 1000;
    uint64_t max_backoff_ms = 60000;
    uint32_t backoff_multiplier = 2;
    uint32_t max_restart_attempts = 5;
};

// "OK" or a stable "RED:invalid-config:<field>" token.
const char * config_error(const Config & cfg) noexcept;
bool config_valid(const Config & cfg) noexcept;
std::string config_sha256(const Config & cfg);

// -----------------------------------------------------------------------------
// Probes, admission, drain, restart results
// -----------------------------------------------------------------------------

struct ProbeResult {
    bool ok = false;
    bool nodata = false;
    State state = State::Starting;
    uint64_t state_generation = 0;
    std::string reason = "NODATA:unprobed";
};

struct Admission {
    Status status;
    bool admitted = false;
    uint64_t request_id = 0;
    State state = State::Starting;
};

struct DrainResult {
    Status status;
    bool drained = false;   // in-flight empty -> transitioned to Stopping
    bool timed_out = false; // deadline elapsed -> canceled in-flight
    uint32_t canceled = 0;
    uint32_t in_flight = 0;
    State state = State::Starting;
};

struct RestartResult {
    Status status;
    bool scheduled = false;
    bool restarted = false;
    bool waiting = false;
    bool exhausted = false;
    uint32_t attempt = 0;
    uint64_t delay_ms = 0;
    uint64_t next_restart_ms = 0;
    uint64_t wait_remaining_ms = 0;
};

struct InFlightInfo {
    uint64_t request_id = 0;
    uint64_t admitted_at_ms = 0;
};

// Pure deterministic jitter-free backoff: base * multiplier^(attempt-1),
// saturated at max_backoff_ms. Attempt is 1-based; attempt 0 maps to base.
// Config must be valid. ControlZeroBackoff always yields 0.
uint64_t backoff_delay_ms(const Config & cfg, uint32_t attempt);

// -----------------------------------------------------------------------------
// Receipts, events, signals
// -----------------------------------------------------------------------------

struct StateReceipt {
    uint32_t receipt_version = kReceiptVersion;
    uint64_t transition_seq = 0; // 1-based, contiguous state generation
    uint64_t event_seq = 0;      // triggering accepted event sequence
    uint64_t now_ms = 0;
    State from = State::Starting;
    State to = State::Starting;
    uint32_t in_flight_before = 0;
    std::string reason;
    std::string config_sha256;
    std::string prev_receipt_sha256;
    std::string receipt_sha256;
};

// Deterministic self-contained SHA-256 (lowercase hex, 64 chars).
std::string sha256_hex(const void * data, size_t len);
std::string sha256_hex(const std::string & text);

std::string state_receipt_sha256(const StateReceipt & receipt);
bool verify_receipt_sha256(const StateReceipt & receipt);
// Verifies an untruncated chain from kGenesisReceiptSha256: hashes, links,
// contiguous transition_seq, nondecreasing event_seq/now_ms, allowed
// transitions, state continuity and config continuity. Empty chain is OK.
bool verify_receipt_chain(const std::vector<StateReceipt> & receipts,
                          std::string * error = nullptr);

enum class EventKind : int32_t {
    MarkReady = 0,
    HealthUpdate = 1,
    AdmitRequest = 2,
    CompleteRequest = 3,
    CancelRequest = 4,
    BeginDrain = 5,
    DrainStep = 6,
    ShutdownRequest = 7,
    ShutdownFinish = 8,
    Failure = 9,
    RestartSchedule = 10,
    RestartAttempt = 11,
    Signal = 12,
    TamperGuard = 13,
};

const char * event_kind_name(EventKind kind) noexcept;

enum class SignalKind : int32_t {
    None = 0,
    Terminate = 1,
    Interrupt = 2,
    Hangup = 3,
    User1 = 4,
};

const char * signal_name(SignalKind signal) noexcept;

struct Event {
    EventKind kind = EventKind::MarkReady;
    uint64_t now_ms = 0;
    uint64_t request_id = 0;
    SignalKind signal = SignalKind::None;
    Dependency dependency = Dependency::ModelLoad;
    HealthStatus health = HealthStatus::NoData;
    std::string arg;
};

struct EventRecord {
    uint64_t event_seq = 0;
    uint64_t now_ms = 0;
    EventKind kind = EventKind::MarkReady;
    State state_before = State::Starting;
    State state_after = State::Starting;
    std::string reason;
};

struct EventOutcome {
    Status status;
    State state_before = State::Starting;
    State state_after = State::Starting;
    bool transitioned = false;
    bool admitted = false;
    uint64_t request_id = 0;
    bool waiting = false;
    bool exhausted = false;
    uint32_t restart_attempt = 0;
    uint64_t delay_ms = 0;
    uint64_t next_restart_ms = 0;
};

// -----------------------------------------------------------------------------
// Metrics (all counters monotonic unless noted; in_flight is a gauge)
// -----------------------------------------------------------------------------

struct Metrics {
    uint64_t events = 0;
    uint64_t transitions = 0;
    uint64_t rejected_operations = 0;
    uint64_t invalid_transitions = 0;
    uint64_t invalid_config_ops = 0;
    uint64_t invalid_argument_ops = 0;
    uint64_t timestamp_regressions = 0;
    uint64_t timestamp_range_errors = 0;

    uint64_t health_updates = 0;
    uint64_t health_healthy = 0;
    uint64_t health_failing = 0;
    uint64_t health_nodata = 0;

    uint64_t liveness_probes = 0;
    uint64_t liveness_live = 0;
    uint64_t liveness_dead = 0;
    uint64_t liveness_nodata = 0;
    uint64_t readiness_probes = 0;
    uint64_t readiness_ok = 0;
    uint64_t readiness_not_ready = 0;
    uint64_t readiness_nodata = 0;
    uint64_t ready_transitions = 0;
    uint64_t ready_transitions_blocked = 0;

    uint64_t requests_admitted = 0;
    uint64_t requests_completed = 0;
    uint64_t requests_cancelled = 0;
    uint64_t requests_rejected_state = 0;
    uint64_t requests_rejected_not_ready = 0;
    uint64_t requests_rejected_nodata = 0;
    uint64_t requests_rejected_capacity = 0;
    uint64_t requests_rejected_unknown = 0;
    uint64_t in_flight = 0;
    uint64_t in_flight_peak = 0;
    uint64_t in_flight_cancelled_failure = 0;

    uint64_t drain_started = 0;
    uint64_t drain_completed = 0;
    uint64_t drain_timeouts = 0;
    uint64_t drain_timed_out_requests = 0;

    uint64_t shutdowns_started = 0;
    uint64_t shutdowns_completed = 0;

    uint64_t failures = 0;

    uint64_t restarts_scheduled = 0;
    uint64_t restart_attempts = 0;
    uint64_t restarts_started = 0;
    uint64_t restart_waits = 0;
    uint64_t restarts_exhausted = 0;
    uint64_t restarts_reset = 0;

    uint64_t signals_received = 0;
    uint64_t signals_shutdown = 0;
    uint64_t signals_ignored = 0;

    uint64_t tamper_detections = 0;
    uint64_t tamper_ops_rejected = 0;
};

// -----------------------------------------------------------------------------
// Controller
// -----------------------------------------------------------------------------

class LifecycleController {
public:
    explicit LifecycleController(Config cfg = {});

    // ---- introspection ------------------------------------------------------
    bool config_valid() const noexcept { return config_valid_; }
    const char * config_error() const noexcept { return config_error_; }
    const Config & config() const noexcept { return cfg_; }
    const std::string & config_sha256() const noexcept { return config_sha256_; }

    State state() const noexcept { return state_; }
    uint64_t state_generation() const noexcept { return state_generation_; }
    uint64_t event_seq() const noexcept { return event_seq_; }
    uint64_t last_now_ms() const noexcept { return last_now_ms_; }
    bool tampered() const noexcept { return tampered_; }
    const std::string & tamper_reason() const noexcept { return tamper_reason_; }

    const HealthReport & health() const noexcept { return health_; }
    const std::vector<InFlightInfo> & in_flight_requests() const noexcept {
        return in_flight_;
    }
    uint32_t in_flight() const noexcept {
        return static_cast<uint32_t>(in_flight_.size());
    }
    uint64_t next_request_id() const noexcept { return next_request_id_; }

    uint32_t restart_attempts() const noexcept { return restart_attempts_; }
    bool restart_scheduled() const noexcept { return restart_scheduled_; }
    bool restart_exhausted() const noexcept { return restart_exhausted_; }
    uint64_t next_restart_ms() const noexcept { return next_restart_ms_; }
    uint64_t last_backoff_ms() const noexcept { return last_backoff_ms_; }

    const std::vector<StateReceipt> & receipts() const noexcept {
        return receipts_;
    }
    const std::vector<EventRecord> & events() const noexcept { return events_; }
    const std::string & last_receipt_sha256() const noexcept {
        return last_receipt_sha256_;
    }
    uint64_t history_truncated() const noexcept { return history_truncated_; }
    uint64_t events_truncated() const noexcept { return events_truncated_; }

    const Metrics & metrics() const noexcept { return metrics_; }

    // ---- health / probes ----------------------------------------------------
    // Report one dependency check. reason is sanitized and length-bounded.
    Status report_health(uint64_t now_ms, Dependency dependency,
                         HealthStatus status, const std::string & reason);
    Status report_health(const HealthReport & report, uint64_t now_ms);

    // Liveness: process state active and ModelLoad not failing/NoData.
    ProbeResult check_liveness();
    // Readiness: state Ready and all four dependencies Healthy. A failing
    // dependency is reported before a NoData dependency in fixed dependency
    // order. Unavailable checks are typed NODATA, never ready.
    ProbeResult check_readiness();

    // Starting -> Ready. Requires all dependencies Healthy (unless matched
    // fail-open control mode). Resets restart attempt backoff on success.
    Status mark_ready(uint64_t now_ms);

    // ---- request gate / in-flight ------------------------------------------
    Admission try_admit(uint64_t now_ms);
    Status complete_request(uint64_t request_id, uint64_t now_ms);
    Status cancel_request(uint64_t request_id, const std::string & reason,
                          uint64_t now_ms);

    // ---- drain / shutdown / failure ----------------------------------------
    Status begin_drain(uint64_t now_ms);
    DrainResult drain_step(uint64_t now_ms);
    // Graceful shutdown: Starting -> Stopping; Ready -> Draining; idempotent
    // while Draining/Stopping/Stopped; Failed is rejected.
    Status request_shutdown(uint64_t now_ms);
    Status finish_shutdown(uint64_t now_ms);
    Status on_failure(const std::string & reason, uint64_t now_ms);

    // ---- restart / backoff --------------------------------------------------
    // Failed -> schedule the next attempt with deterministic capped delay.
    RestartResult schedule_restart(uint64_t now_ms);
    // Failed -> Starting once the scheduled backoff has elapsed; returns
    // Code::Wait without state change while it remains in backoff.
    RestartResult try_restart(uint64_t now_ms);

    // ---- events / signals ---------------------------------------------------
    EventOutcome handle_event(const Event & event);
    EventOutcome handle_signal(SignalKind signal, uint64_t now_ms);

    // ---- integrity / tamper guards -----------------------------------------
    // Re-verifies receipt hashes/links and event ordering. On corruption this
    // fail-closes into the tamper latch.
    Status verify_integrity();
    // External supervisor hook: latch fail-closed when a persisted receipt or
    // chain fails verification. Every subsequent mutating call is rejected.
    Status latch_tamper(const std::string & reason, uint64_t now_ms);

private:
    struct GateResult {
        bool ok = false;
        bool nodata = true;
        std::string reason = "NODATA:unprobed";
    };

    Config cfg_{};
    bool config_valid_ = true;
    const char * config_error_ = "OK";
    std::string config_sha256_;

    State state_ = State::Starting;
    uint64_t state_generation_ = 0;
    uint64_t event_seq_ = 0;
    uint64_t last_now_ms_ = 0;

    HealthReport health_{};
    std::vector<InFlightInfo> in_flight_;
    uint64_t next_request_id_ = 1;

    uint64_t drain_start_ms_ = 0;
    uint64_t drain_deadline_ms_ = 0;

    uint32_t restart_attempts_ = 0;
    uint32_t pending_restart_attempt_ = 0;
    uint64_t last_backoff_ms_ = 0;
    uint64_t next_restart_ms_ = 0;
    bool restart_scheduled_ = false;
    bool restart_exhausted_ = false;

    bool tampered_ = false;
    std::string tamper_reason_;

    std::vector<StateReceipt> receipts_;
    uint64_t history_truncated_ = 0;
    std::vector<EventRecord> events_;
    uint64_t events_truncated_ = 0;
    std::string last_receipt_sha256_ = kGenesisReceiptSha256;

    Metrics metrics_{};

    Status common_check(uint64_t now_ms);
    GateResult dependency_gate() const;
    GateResult dependency_health_for_readiness() const;
    void append_event(uint64_t seq, uint64_t now_ms, EventKind kind,
                      State before, State after, const std::string & reason);
    void log_event(uint64_t now_ms, EventKind kind, State before, State after,
                   const std::string & reason);
    void transition_locked(State to, uint64_t now_ms, const std::string & reason,
                           EventKind kind);
    void cancel_all_in_flight_locked(bool due_to_timeout);
    Status request_shutdown_impl(uint64_t now_ms, EventKind kind,
                                 const std::string & prefix);
    Status latch_tamper_internal(const std::string & reason);
    std::string tamper_token() const;
};

} // namespace lifecycle
} // namespace cyber_llama
