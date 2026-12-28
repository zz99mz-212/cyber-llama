#pragma once

// -----------------------------------------------------------------------------
// server_scheduler_adapter.hpp - clean-room deterministic server request
// queue / lifecycle / scheduler adapter prototype (R295).
//
// CLAIM BOUNDARY (read first):
//   This is a purely CLASSICAL CPU, deterministic, single-threaded composition
//   prototype. There is no quantum algorithm, quantum device or quantum
//   speedup claim. Callers supply monotonic nanosecond/millisecond timestamps;
//   no wall clock, threads or randomness are used. The live llama-server
//   admission/accounting path is opt-in through server_reasoning_runtime
//   (default OFF); the frozen C ABI is untouched. Synthetic unit tests are
//   not production evidence.
//
// Purpose: compose four completed cyber-llama prototypes behind one adapter:
//   * request_queue (R261)           -- queueing, backpressure, priority
//                                      classes, aging/starvation, deadlines,
//                                      cancellation, slot/token/context/memory
//                                      admission and exact refunds;
//   * lifecycle (R250)               -- readiness, dependency health (thermal
//                                      included), drain, shutdown, restart-free
//                                      state machine;
//   * inference_engine (R274)        -- typed request-completion outcome
//                                      vocabulary (`inference::Code`) used to
//                                      map engine results onto queue
//                                      completion/cancellation;
//   * vulkan_scheduler + thermal_power_governor -- per-tick prefill/decode plan
//                                      shape, dynamic parallel cap, quiet-hours
//                                      predicate and the thermal decision gate.
//
// Default-deny policy (Guarded control):
//   * sleep: quiet hours deny admission unless allow_quiet_hours is set;
//   * thermal: no thermal reading yet, a NODATA governor decision or a thermal
//     deny blocks submission and dispatch;
//   * lifecycle: admission/dispatch requires Ready + a successful readiness
//     probe (drain/shutdown states are typed rejections; during drain only
//     already-dispatched work may continue);
//   * memory/token/context/slot: request_queue admission is all-or-nothing and
//     over-budget work is typed RED, never partially reserved.
//
// Matched controls (synthetic comparison only, never production defaults):
//   ControlFcfs            -- request_queue arrival-order policy, gates on;
//   ControlStaticPriority  -- request_queue strict class order, gates on;
//   ControlUnmanaged      -- arrival-order queue with sleep/thermal/lifecycle
//                            gates observed but NOT enforced (unsafe-admission
//                            control used to measure the guarded delta).
//
// Determinism / event order:
//   Every mutating call is validated (tamper latch, monotonic timestamps,
//   config), then runs a fixed sequence: thermal decision -> readiness probe ->
//   gate evaluation -> request_queue schedule (deadline/cancel sweep then
//   policy-ordered admission) -> mirror into the Vulkan plan -> bounded
//   prefill/decode dispatch -> typed receipt. Rejections never change queue
//   depth, reservations or the plan. The receipt chain links each operation
//   with SHA-256 and a canonical config digest.
//
// Integration seams (caller-owned; not wired here):
//   * server/request loop -> submit(), tick(), complete(), cancel();
//   * resource planner    -> Config::queue memory envelope fields;
//   * lifecycle/thermal   -> Config nested controllers + report_dependency();
//   * scheduler/plan      -> consume TickPlan prefill/decode ids and quotas;
//   * metrics registry    -> scrape Metrics()/queue()/lifecycle_controller();
//   * supervisor          -> receipts()/verify_integrity()/latch_tamper().
//
// Dependencies: completed cyber-llama prototype headers/sources only.
// -----------------------------------------------------------------------------

#include "cyber_llama/inference_engine.hpp"
#include "cyber_llama/lifecycle.hpp"
#include "cyber_llama/request_queue.hpp"
#include "cyber_llama/thermal_power_governor.hpp"
#include "cyber_llama/vulkan_scheduler.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace cyber_llama {
namespace server_sched {

inline constexpr uint32_t kAdapterReceiptVersion = 1u;
inline constexpr uint32_t kPriorityClassCount =
    request_queue::kPriorityClassCount;
inline constexpr const char * kGenesisReceiptSha256 =
    request_queue::kGenesisReceiptSha256;
inline constexpr uint64_t kHardMaxTimeNs = request_queue::kHardMaxTimeNs;
inline constexpr uint64_t kHardMaxTimeMs = lifecycle::kHardMaxTimestampMs;
inline constexpr uint32_t kHardMaxHistory = request_queue::kHardMaxHistory;
inline constexpr size_t kHardMaxDetailLen = request_queue::kHardMaxDetailLen;

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * execution_class() noexcept;
// Explicit scope statement for audits / receipts.
const char * claim() noexcept;

// -----------------------------------------------------------------------------
// Typed status
// -----------------------------------------------------------------------------

enum class Kind : int32_t {
    Ok     = 0,
    NoData = 1, // valid input, required data / capability / gate absent
    Red    = 2, // malformed, over budget, tampered or verifier-rejected
};

enum class Code : int32_t {
    Ok = 0,

    NoDataSleepGate     = 1,
    NoDataThermalGate   = 2,
    NoDataLifecycle     = 3,
    NoDataNotReady      = 4,
    NoDataDraining      = 5,
    NoDataStopped       = 6,
    NoDataQueue         = 7,
    NoDataScheduler     = 8,
    NoDataInference     = 9,
    NoDataInvalidConfig = 10,

    RedInvalidConfig  = 100,
    RedInvalidRequest = 101,
    RedQueueFull      = 102,
    RedBackpressure   = 103,
    RedOverBudget     = 104,
    RedDeadline       = 105,
    RedCancelled      = 106,
    RedDuplicate      = 107,
    RedUnknownRequest = 108,
    RedTimestamp      = 109,
    RedTamper         = 110,
    RedInference      = 111,
    RedThermalGate    = 112,
    RedLifecycleGate  = 113,
};

Kind code_kind(Code code) noexcept;
// Stable token: "OK" or a typed reason for the code.
const char * code_reason(Code code) noexcept;

struct Status {
    Kind        kind   = Kind::Ok;
    Code        code   = Code::Ok;
    std::string reason = "OK";

    bool ok() const noexcept { return kind == Kind::Ok; }
    bool nodata() const noexcept { return kind == Kind::NoData; }
    bool red() const noexcept { return kind == Kind::Red; }
};

// -----------------------------------------------------------------------------
// Control modes
// -----------------------------------------------------------------------------

enum class ControlMode : uint32_t {
    Guarded               = 0,
    ControlFcfs           = 1,
    ControlStaticPriority = 2,
    ControlUnmanaged      = 3,
};

const char * control_mode_name(ControlMode mode) noexcept;
bool control_is_matched(ControlMode mode) noexcept;
bool control_is_unmanaged(ControlMode mode) noexcept;

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

struct Config {
    // Nested completed controllers. The adapter derives the request_queue
    // policy from `control` (Guarded keeps queue.policy).
    request_queue::Config            queue;
    lifecycle::Config                lifecycle;
    thermal_governor::GovernorConfig  thermal;
    sched::SchedulerConfig           scheduler;

    ControlMode control = ControlMode::Guarded;

    // Envelope handed to the Vulkan scheduler's parallel-cap calculation.
    uint64_t model_weights_bytes = 64ULL << 20u;
    uint64_t vram_free_bytes     = 1ULL << 30u;
    uint32_t active_ctx_len      = 256u;

    // Caller-supplied local hour [0,23] for the sleep gate.
    uint32_t local_hour = 12u;
    // Explicit operator override of quiet hours (also propagated to the
    // thermal governor's quiet-hours composition).
    bool allow_quiet_hours = false;

    // Guarded default-deny gates. Controls still observe but do not enforce
    // them when control == ControlUnmanaged.
    bool enforce_sleep_gate     = true;
    bool enforce_thermal_gate   = true;
    bool enforce_lifecycle_gate = true;
    bool reject_on_hard_backpressure = true;

    // Per-tick dispatch quotas.
    uint32_t max_prefill_per_tick = 1u; // 0 or 1 (one Vulkan prefill chunk)
    uint32_t max_decode_per_tick  = 8u; // >= 1

    // Bounded adapter event/receipt history (oldest dropped).
    uint32_t max_history = 1024u;
};

bool config_valid(const Config & cfg) noexcept;
// "OK" or "NODATA:invalid-config:<field>".
const char * config_error(const Config & cfg) noexcept;
// Canonical composite SHA-256 over the four nested config digests plus the
// adapter scalar policy (lowercase hex, 64 chars).
std::string config_sha256(const Config & cfg);

// -----------------------------------------------------------------------------
// Operations
// -----------------------------------------------------------------------------

struct SubmitOutcome {
    Status status;
    uint64_t id = 0;
    bool queued = false;
    bool assigned_id = false;
    bool gate_blocked = false;
    bool unsafe = false; // accepted although a gate was closed (control only)
    request_queue::BackpressureLevel backpressure =
        request_queue::BackpressureLevel::None;
    uint32_t queue_depth = 0;
};

struct ThermalTickInput {
    bool has_reading = false;
    thermal_governor::TelemetryReading reading{};
    std::string route;
};

struct PlanEntry {
    uint64_t id = 0;
    uint32_t tokens = 0;
};

struct TickPlan {
    bool scheduler_admitted = false;
    bool dispatched = false;
    bool unsafe = false; // dispatched while a gate was closed (control only)
    std::string refusal_reason = "OK";

    uint32_t effective_parallel_cap = 0;
    uint32_t effective_slots = 0;
    uint32_t queued = 0;
    uint32_t active = 0;

    std::vector<PlanEntry> prefill;
    std::vector<uint64_t> decode_ids;
    std::vector<uint64_t> completed_ids;

    bool sleep_blocked = false;
    bool thermal_blocked = false;
    bool lifecycle_blocked = false;

    std::string plan_sha256 = "none";
};

struct TickResult {
    Status status;
    request_queue::ScheduleResult queue;
    lifecycle::ProbeResult readiness;
    thermal_governor::GovernorDecision thermal;
    uint32_t admitted = 0;
    uint32_t expired = 0;
    uint32_t auto_cancelled = 0;
    TickPlan plan;
};

struct DrainOutcome {
    Status status;
    lifecycle::DrainResult lifecycle_result;
    bool drained = false;
    uint32_t canceled_queued = 0;
    uint32_t canceled_active = 0;
};

// -----------------------------------------------------------------------------
// Metrics (counters monotonic; peaks marked)
// -----------------------------------------------------------------------------

struct Metrics {
    uint64_t submissions = 0;
    uint64_t submits_accepted = 0;
    uint64_t rejects_sleep = 0;
    uint64_t rejects_thermal = 0;
    uint64_t rejects_lifecycle = 0;
    uint64_t rejects_backpressure = 0;
    uint64_t rejects_queue = 0;
    uint64_t rejects_other = 0;

    uint64_t ticks = 0;
    uint64_t ticks_dispatched = 0;
    uint64_t ticks_blocked = 0;
    uint64_t ticks_unmanaged = 0;
    uint64_t prefill_dispatches = 0;
    uint64_t decode_dispatches = 0;
    uint64_t completions = 0;
    uint64_t cancellations = 0;
    uint64_t expirations = 0;
    uint64_t refunds = 0;

    uint64_t unsafe_admissions = 0;
    uint64_t unsafe_dispatches = 0;

    uint64_t thermal_denials = 0;
    uint64_t thermal_nodata = 0;
    uint64_t sleep_denials = 0;
    uint64_t lifecycle_blocks = 0;

    uint64_t drain_steps = 0;
    uint64_t drain_timeouts = 0;
    uint64_t shutdowns = 0;

    uint64_t tamper_detections = 0;
    uint64_t tamper_ops_rejected = 0;

    std::array<uint64_t, kPriorityClassCount> class_admissions{};

    uint64_t total_wait_ns = 0; // latency proxy: admitted_ns - arrival_ns
    uint64_t max_wait_ns = 0;   // gauge peak
};

// -----------------------------------------------------------------------------
// Events, receipts and verification
// -----------------------------------------------------------------------------

enum class EventKind : int32_t {
    Submit = 0,
    SubmitRejected = 1,
    Tick = 2,
    Dispatch = 3,
    Complete = 4,
    Cancel = 5,
    Expire = 6,
    Drain = 7,
    Shutdown = 8,
    TamperGuard = 9,
};

const char * event_kind_name(EventKind kind) noexcept;

struct EventRecord {
    uint64_t event_seq = 0;
    uint64_t now_ns = 0;
    uint64_t now_ms = 0;
    EventKind kind = EventKind::Tick;
    uint64_t request_id = 0;
    std::string reason = "OK";
};

struct Receipt {
    uint32_t receipt_version = kAdapterReceiptVersion;
    uint64_t seq = 0;
    uint64_t now_ns = 0;
    uint64_t now_ms = 0;
    EventKind kind = EventKind::Tick;
    uint64_t request_id = 0;
    std::string reason = "OK";
    std::string gate_token = "OK";
    std::string detail_sha256 = "none";

    uint32_t queue_depth = 0;
    uint32_t active_slots = 0;
    uint32_t admitted = 0;
    uint32_t unsafe = 0;

    std::string config_sha256;
    std::string prev_receipt_sha256;
    std::string receipt_sha256;
};

std::string compute_receipt_sha256(const Receipt & receipt);
bool verify_receipt_sha256(const Receipt & receipt);
// Verifies an untruncated chain from kGenesisReceiptSha256: hashes, links,
// contiguous seq from 1, nondecreasing now_ns/now_ms and config continuity.
// Empty chain is OK.
bool verify_receipt_chain(const std::vector<Receipt> & receipts,
                          std::string * error = nullptr);

// -----------------------------------------------------------------------------
// Adapter
// -----------------------------------------------------------------------------

class ServerSchedulerAdapter {
public:
    explicit ServerSchedulerAdapter(Config cfg = {});
    ServerSchedulerAdapter(const ServerSchedulerAdapter &) = delete;
    ServerSchedulerAdapter & operator=(const ServerSchedulerAdapter &) = delete;

    // ---- introspection ------------------------------------------------------
    bool config_valid() const noexcept { return config_valid_; }
    const char * config_error() const noexcept { return config_error_; }
    const Config & config() const noexcept { return cfg_; }
    const std::string & config_sha256() const noexcept {
        return config_sha256_;
    }
    ControlMode control_mode() const noexcept { return cfg_.control; }

    bool tampered() const noexcept { return tampered_; }
    const std::string & tamper_reason() const noexcept { return tamper_reason_; }
    uint64_t now_ns() const noexcept { return last_now_ns_; }
    uint64_t now_ms() const noexcept { return last_now_ms_; }
    uint64_t event_seq() const noexcept { return event_seq_; }

    request_queue::RequestQueueScheduler & queue() noexcept { return queue_; }
    const request_queue::RequestQueueScheduler & queue() const noexcept {
        return queue_;
    }
    lifecycle::LifecycleController & lifecycle_controller() noexcept {
        return lifecycle_;
    }
    const lifecycle::LifecycleController & lifecycle_controller() const noexcept {
        return lifecycle_;
    }
    thermal_governor::ThermalPowerGovernor & thermal_controller() noexcept {
        return thermal_;
    }
    const thermal_governor::ThermalPowerGovernor & thermal_controller() const noexcept {
        return thermal_;
    }
    const thermal_governor::GovernorDecision & last_thermal_decision() const noexcept {
        return last_thermal_;
    }
    bool has_thermal_decision() const noexcept { return has_thermal_; }

    const Metrics & metrics() const noexcept { return metrics_; }
    const std::vector<Receipt> & receipts() const noexcept { return receipts_; }
    const std::vector<EventRecord> & events() const noexcept { return events_; }
    const std::string & last_receipt_sha256() const noexcept {
        return last_receipt_sha256_;
    }
    uint64_t history_truncated() const noexcept { return history_truncated_; }
    uint64_t events_truncated() const noexcept { return events_truncated_; }

    // ---- lifecycle / health ------------------------------------------------
    Status report_dependency(lifecycle::Dependency dependency,
                             lifecycle::HealthStatus health,
                             const std::string & reason, uint64_t now_ms);
    // Starting -> Ready once all four dependencies are healthy.
    Status start(uint64_t now_ms);
    lifecycle::ProbeResult probe_readiness();

    // ---- request path -------------------------------------------------------
    SubmitOutcome submit(const request_queue::Request & request,
                         uint64_t now_ns, uint64_t now_ms);

    // One deterministic server tick: thermal/readiness/gate evaluation, queue
    // sweep + admission, Vulkan mirror plan, bounded prefill/decode dispatch.
    TickResult tick(uint64_t now_ns, uint64_t now_ms,
                    const ThermalTickInput & thermal = ThermalTickInput{});

    Status cancel(uint64_t request_id, const std::string & reason,
                  uint64_t now_ns, uint64_t now_ms);
    // Maps an inference-engine outcome onto request completion:
    //   Kind::Ok     -> request completed;
    //   Kind::NoData -> request cancelled with the engine's NODATA token;
    //   Kind::Red    -> request cancelled with the engine's RED token.
    Status complete(uint64_t request_id, inference::Code outcome,
                    uint64_t now_ns, uint64_t now_ms);

    // ---- drain / shutdown ---------------------------------------------------
    DrainOutcome drain(uint64_t now_ns, uint64_t now_ms);
    Status request_shutdown(uint64_t now_ms);
    Status finish_shutdown(uint64_t now_ms);

    // ---- integrity / tamper guards -----------------------------------------
    Status verify_integrity();
    Status latch_tamper(const std::string & reason, uint64_t now_ns,
                        uint64_t now_ms);

private:
    struct Tracked {
        uint64_t id = 0;
        request_queue::PriorityClass priority =
            request_queue::PriorityClass::Normal;
        uint32_t prompt_tokens = 0;
        uint32_t output_tokens = 0;
        uint32_t prefilled = 0;
        uint32_t decoded = 0;
        uint64_t prefix_key = 0;
        uint64_t lifecycle_id = 0;
        uint64_t admitted_ns = 0;
    };

    struct GateState {
        bool sleep_ok = true;
        bool thermal_ok = true;
        bool lifecycle_ok = true;
        std::string sleep_token = "OK";
        std::string thermal_token = "OK";
        std::string lifecycle_token = "OK";

        bool all_ok() const noexcept {
            return sleep_ok && thermal_ok && lifecycle_ok;
        }
    };

    Status common_check(uint64_t now_ns, uint64_t now_ms);
    Status invalid_config_status() const;
    GateState evaluate_gates(bool for_dispatch,
                             const lifecycle::ProbeResult & readiness) const;
    Status gate_status(const GateState & gates) const;
    void count_gate_rejection(const GateState & gates);
    void count_queue_rejection(request_queue::QueueCode code);

    void record_event(EventKind kind, uint64_t request_id,
                      const std::string & reason, uint64_t now_ns,
                      uint64_t now_ms);
    void append_receipt(EventKind kind, uint64_t request_id,
                        const std::string & reason,
                        const std::string & gate_token,
                        const std::string & detail_sha256, uint32_t admitted,
                        uint32_t unsafe, uint64_t now_ns, uint64_t now_ms);
    void trim_history();

    void process_queue_terminals(const request_queue::ScheduleResult & result,
                                 uint64_t now_ns, uint64_t now_ms);
    void process_queue_admissions(const request_queue::ScheduleResult & result,
                                  uint64_t now_ns);
    void cancel_tracked(uint64_t id, const std::string & reason,
                        uint64_t now_ns, uint64_t now_ms);
    void complete_tracked(uint64_t id, uint64_t now_ns, uint64_t now_ms,
                          const std::string & reason);
    bool ensure_dispatch_admitted(uint64_t id, uint64_t now_ms);
    void build_plan(uint64_t now_ns, uint64_t now_ms, const GateState & gates,
                    TickResult & out);
    Status latch_tamper_internal(const std::string & reason);

    Config cfg_{};
    bool config_valid_ = true;
    const char * config_error_ = "OK";
    std::string config_sha256_;
    thermal_governor::GovernorConfig thermal_cfg_{};

    request_queue::RequestQueueScheduler queue_;
    lifecycle::LifecycleController lifecycle_;
    thermal_governor::ThermalPowerGovernor thermal_;
    sched::VulkanContinuousScheduler resource_sched_;

    bool tampered_ = false;
    std::string tamper_reason_;
    bool has_now_ns_ = false;
    bool has_now_ms_ = false;
    uint64_t last_now_ns_ = 0;
    uint64_t last_now_ms_ = 0;

    bool has_thermal_ = false;
    thermal_governor::GovernorDecision last_thermal_{};

    std::map<uint64_t, Tracked> tracked_;
    std::map<uint64_t, uint64_t> lifecycle_by_queue_;

    uint64_t event_seq_ = 0;
    std::vector<EventRecord> events_;
    uint64_t events_truncated_ = 0;
    std::vector<Receipt> receipts_;
    uint64_t history_truncated_ = 0;
    std::string last_receipt_sha256_ = kGenesisReceiptSha256;

    Metrics metrics_{};
    bool draining_ = false;
};

} // namespace server_sched
} // namespace cyber_llama
