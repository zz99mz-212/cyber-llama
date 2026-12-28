#pragma once

// -----------------------------------------------------------------------------
// request_queue.hpp - clean-room deterministic request queue / admission /
// backpressure scheduler prototype (R261).
//
// CLAIM BOUNDARY (read first):
//   This is a purely CLASSICAL CPU, deterministic, single-threaded prototype.
//   There is no quantum algorithm, quantum device or quantum speedup claim.
//   No threads, wall clock or randomness are used: callers supply a monotonic
//   nanosecond timestamp and every event is ordered deterministically. It is
//   not wired into the live server, the frozen C ABI, lifecycle, resource
//   planner or model registry here. Synthetic tests are not production
//   evidence.
//
// Responsibilities:
//   * bounded waiting queue with soft/hard backpressure levels and typed
//     RED:queue-full rejection;
//   * three priority classes (Interactive > Normal > Batch) whose configured
//     weights set weighted fair share in Guarded mode, with wait aging and a
//     hard starvation threshold so no request waits forever;
//   * matched controls: PolicyMode::ControlFcfs (arrival/id only) and
//     PolicyMode::ControlStaticPriority (strict class order, no fairness or
//     aging) over the same trace and resource envelope;
//   * prefill/decode stages (Queued -> Prefill -> Decode -> Completed, or
//     Cancelled/Expired) with explicit stage transitions;
//   * deterministic admission against slot, token, context and a
//     resource-planner-like memory budget:
//       usable_total = min(floor(free * usable_percent / 100),
//                          max(0, free - headroom))
//       usable_for_requests = max(0, usable_total - model_weights)
//     each request reserves (prompt + output) token credits, context tokens,
//     KV memory (explicit bytes or context_tokens * kv_bytes_per_token) plus
//     per-slot compute scratch. Admission is all-or-nothing, never partially
//     reserved;
//   * typed rejections and refunds: resource pressure is RED:*-budget-exceeded
//     (or NODATA:memory-unknown), cancellation/completion/deadline expiry
//     refunds every reserved byte/token/slot exactly once;
//   * deadlines, explicit cancellation and optional auto-cancel-at timestamps
//     for queued and active requests;
//   * optional prefix hints (same non-zero prefix_key marks a hint hit and a
//     source id; no semantic KV coalescing or resource discount is claimed);
//   * deterministic event order, metrics, chained SHA-256 receipts, config
//     digest, receipt-chain verification, in-memory integrity verification and
//     a fail-closed tamper latch.
//
// Determinism / event order:
//   guarded selection at time t:
//     1. if starvation_threshold_ns > 0 and any waiting request has waited at
//        least that long, starving requests sort before non-starving ones;
//     2. among equally starving/non-starving requests, Guarded picks the class
//        with the lowest weighted normalized service (served[c] / weight[c]),
//        ties by Interactive, Normal, Batch; within a class it ranks by aging
//        boost, earliest non-zero deadline, arrival_ns, then id. Starving
//        requests rank by wait_ns descending, deadline, arrival_ns, id.
//     3. ControlFcfs ranks by (arrival_ns, id); ControlStaticPriority ranks by
//        (class rank descending, arrival_ns, id) with fixed ranks 3/2/1.
//   Deadline/cancel_at sweeps run in ascending request-id order (deadline
//   checked before cancel_at when both are due). Admission scans the ordered
//   waiting list and admits the first candidate that fits the atomic budget,
//   repeating until no slot/candidate admits. Rejections never change budget.
//
// Integration seams (caller-owned; not wired here):
//   * server/request loop -> submit(), schedule(now_ns), finish_prefill(),
//     complete_request(), cancel_request(); scrape Metrics()/receipts();
//   * resource_planner -> provide memory_free_bytes/model_weights_bytes/
//     compute_scratch_bytes_per_slot/kv_bytes_per_token or translate its
//     Decision; this prototype mirrors the usable-budget formula only;
//   * lifecycle / thermal governor -> gate calls before submit() using its
//     readiness/health state; feed back cancellation reasons;
//   * batch scheduler / kv arena -> consume AdmissionDecision resource needs
//     and prefix hints; prefix coalescing is intentionally left to the caller.
//
// Dependencies: C++17 standard library only.
// -----------------------------------------------------------------------------

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace cyber_llama {
namespace request_queue {

inline constexpr uint32_t kReceiptVersion = 1u;
inline constexpr uint32_t kPriorityClassCount = 3u;

// Genesis predecessor digest for the first receipt in a chain (64 hex zeros).
inline constexpr const char * kGenesisReceiptSha256 =
    "0000000000000000000000000000000000000000000000000000000000000000";

// Hard fail-closed bounds. Config/request values outside these are rejected.
inline constexpr uint64_t kHardMaxTimeNs = 1ULL << 60u;
inline constexpr uint32_t kHardMaxQueue = 65536u;
inline constexpr uint32_t kHardMaxSlots = 4096u;
inline constexpr uint32_t kHardMaxHistory = 65536u;
inline constexpr uint32_t kHardMaxPromptTokens = 1u << 24u;
inline constexpr uint32_t kHardMaxOutputTokens = 1u << 24u;
inline constexpr uint32_t kHardMaxContextTokens = 1u << 28u;
inline constexpr uint64_t kHardMaxBudgetTokens = 1ULL << 40u;
inline constexpr uint64_t kHardMaxMemoryBytes = 1ULL << 50u;
inline constexpr uint32_t kHardMaxAgingBoost = 64u;
inline constexpr uint32_t kHardMaxAgingStep = 1024u;
inline constexpr uint32_t kHardMaxClassWeight = 1024u;
inline constexpr size_t kHardMaxDetailLen = 160u;

// -----------------------------------------------------------------------------
// Labels and typed outcomes
// -----------------------------------------------------------------------------

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * execution_class() noexcept;
// Explicit scope statement for audits / receipts.
const char * claim() noexcept;

enum class PriorityClass : uint32_t {
    Interactive = 0,
    Normal      = 1,
    Batch       = 2,
};

const char * priority_class_name(PriorityClass priority) noexcept;

enum class PolicyMode : uint32_t {
    Guarded             = 0, // weighted fair classes + aging + starvation bound
    ControlFcfs         = 1, // matched synthetic control: arrival order only
    ControlStaticPriority = 2, // matched synthetic control: strict class order
};

const char * policy_mode_name(PolicyMode policy) noexcept;

enum class Stage : uint32_t {
    Queued    = 0,
    Prefill   = 1,
    Decode    = 2,
    Completed = 3,
    Cancelled = 4,
    Expired   = 5,
};

const char * stage_name(Stage stage) noexcept;
bool stage_is_active(Stage stage) noexcept;
bool stage_is_terminal(Stage stage) noexcept;

enum class QueueCode : int32_t {
    Ok                    = 0,
    InvalidConfig         = -1,
    InvalidRequest        = -2,
    InvalidTimestamp      = -3,
    TimestampRegression   = -4,
    QueueFull             = -5,
    BackpressureSoft      = -6,
    BackpressureHard      = -7,
    DuplicateRequest      = -8,
    NotFound              = -9,
    WrongStage            = -10,
    DeadlineExpired       = -11,
    Cancelled             = -12,
    SlotBudgetExceeded    = -13,
    TokenBudgetExceeded   = -14,
    ContextBudgetExceeded = -15,
    MemoryBudgetExceeded  = -16,
    MemoryUnknown         = -17,
    Tampered              = -18,
    Overflow              = -19,
    InvalidPolicy         = -20,
};

const char * queue_code_reason(QueueCode code) noexcept;

struct Status {
    QueueCode   code   = QueueCode::Ok;
    std::string reason = "OK";

    bool ok() const noexcept { return code == QueueCode::Ok; }
};

// -----------------------------------------------------------------------------
// Configuration and resource-planner-like memory budget
// -----------------------------------------------------------------------------

struct Config {
    PolicyMode policy = PolicyMode::Guarded;

    // Bounded waiting queue and backpressure watermark (waiting count).
    uint32_t max_queue = 64u;                       // 1..kHardMaxQueue
    uint32_t backpressure_soft_watermark = 48u;     // 1..max_queue

    // Admission resources for ACTIVE requests (Prefill or Decode).
    uint32_t max_active_slots = 4u;                 // 1..kHardMaxSlots
    uint64_t token_budget = 1ULL << 20u;            // prompt+output credits
    uint64_t context_budget_tokens = 1ULL << 20u;   // context tokens

    // Resource-planner-like memory envelope. memory_known=false is typed
    // NODATA:memory-unknown and blocks every admission fail-closed.
    bool     memory_known = true;
    uint64_t memory_free_bytes = 1ULL << 30u;
    uint32_t memory_usable_percent = 88u;           // 1..100
    uint64_t memory_headroom_bytes = 128ULL << 20u;
    uint64_t model_weights_bytes = 64ULL << 20u;
    uint64_t compute_scratch_bytes_per_slot = 1ULL << 20u;
    uint64_t kv_bytes_per_token = 4096u;

    // Priority-class weights used only in Guarded weighted fair selection.
    uint32_t class_weight_interactive = 4u;         // 1..1024
    uint32_t class_weight_normal = 2u;              // 1..1024
    uint32_t class_weight_batch = 1u;               // 1..1024

    // Aging diagnostics within a class plus hard starvation override.
    uint64_t aging_interval_ns = 1000u;             // > 0
    uint32_t aging_step = 1u;                       // 1..1024
    uint32_t max_aging_boost = 4u;                  // 0..64
    uint64_t starvation_threshold_ns = 5000u;       // 0 disables override

    // Bounded event/receipt history ring (oldest dropped, anchor retained).
    uint32_t max_history = 4096u;                   // 1..kHardMaxHistory
};

bool config_valid(const Config & cfg) noexcept;
// "OK" or "NODATA:invalid-config:<field>".
const char * config_error(const Config & cfg) noexcept;
// Canonical binary encoding SHA-256 (lowercase hex, 64 chars).
std::string config_sha256(const Config & cfg);
uint32_t priority_class_weight(const Config & cfg,
                               PriorityClass priority) noexcept;

struct MemoryBudget {
    QueueCode   status = QueueCode::Ok;
    std::string reason = "OK";
    bool        known = false;
    uint64_t    free_bytes = 0;
    uint64_t    usable_by_fraction_bytes = 0;
    uint64_t    usable_by_headroom_bytes = 0;
    uint64_t    usable_total_bytes = 0;
    uint64_t    model_weights_bytes = 0;
    uint64_t    usable_for_requests_bytes = 0;
};

// Pure deterministic usable-memory calculation (see formula in header banner).
MemoryBudget compute_memory_budget(const Config & cfg);

// -----------------------------------------------------------------------------
// Requests and results
// -----------------------------------------------------------------------------

struct Request {
    uint64_t id = 0;                    // 0 => auto-assign on accepted submit
    uint64_t arrival_ns = 0;            // 0 => submit time; must be <= now_ns
    PriorityClass priority = PriorityClass::Normal;
    uint32_t prompt_tokens = 1u;        // 1..kHardMaxPromptTokens
    uint32_t output_tokens = 1u;        // 1..kHardMaxOutputTokens
    uint32_t context_tokens = 0u;       // 0 => prompt_tokens + output_tokens
    uint64_t memory_bytes = 0u;         // 0 => context_tokens * kv_bytes_per_token
    uint64_t deadline_ns = 0u;          // 0 = none; expiry <= now
    uint64_t cancel_at_ns = 0u;         // 0 = none; auto-cancel <= now
    uint64_t prefix_key = 0u;           // 0 = no prefix hint
    uint32_t shared_prefix_tokens = 0u; // hint only; <= prompt_tokens
};

struct RequestInfo {
    uint64_t id = 0;
    uint64_t arrival_ns = 0;
    PriorityClass priority = PriorityClass::Normal;
    Stage stage = Stage::Queued;

    uint32_t prompt_tokens = 0;
    uint32_t output_tokens = 0;
    uint32_t context_tokens = 0;
    uint64_t tokens_needed = 0;
    uint64_t memory_bytes = 0;          // effective KV memory charged
    uint64_t memory_needed = 0;         // KV memory + per-slot scratch

    uint64_t deadline_ns = 0;
    uint64_t cancel_at_ns = 0;
    uint64_t prefix_key = 0;
    uint32_t shared_prefix_tokens = 0;
    bool     prefix_hit = false;
    uint64_t prefix_source_id = 0;

    uint64_t admitted_ns = 0;
    uint64_t finished_ns = 0;

    // Reservation mirrors for active requests; zero when queued/terminal.
    uint64_t reserved_tokens = 0;
    uint64_t reserved_context_tokens = 0;
    uint64_t reserved_memory_bytes = 0;

    std::string last_reason = "OK";
};

enum class BackpressureLevel : uint32_t {
    None = 0,
    Soft = 1,
    Hard = 2,
};

const char * backpressure_level_name(BackpressureLevel level) noexcept;

struct SubmitResult {
    Status status;
    uint64_t id = 0;
    bool queued = false;
    bool assigned_id = false;
    uint32_t queue_depth = 0;
    BackpressureLevel backpressure = BackpressureLevel::None;
};

struct AdmissionDecision {
    Status status;
    bool admitted = false;
    uint64_t request_id = 0;
    Stage stage = Stage::Queued;
    uint64_t tokens_needed = 0;
    uint64_t context_tokens_needed = 0;
    uint64_t memory_bytes_needed = 0;
    uint64_t wait_ns = 0;
    bool prefix_hit = false;
};

struct ScheduleResult {
    Status status;                          // operation status (OK if scheduled)
    uint64_t now_ns = 0;
    std::vector<uint64_t> expired_ids;      // deadline sweep, id order
    std::vector<uint64_t> auto_cancelled_ids; // cancel_at sweep, id order
    std::vector<AdmissionDecision> admissions; // admission order
    Status blocked_status;                  // typed reason if waiting remains blocked
    uint64_t blocked_request_id = 0;
    uint32_t queue_depth = 0;
    uint32_t active_slots = 0;
    BackpressureLevel backpressure = BackpressureLevel::None;
};

// -----------------------------------------------------------------------------
// Metrics (monotonic counters except gauges marked in comments)
// -----------------------------------------------------------------------------

struct Metrics {
    uint64_t submits_accepted = 0;
    uint64_t submissions_rejected = 0;
    uint64_t rejected_invalid_request = 0;
    uint64_t rejected_queue_full = 0;
    uint64_t rejected_duplicate = 0;
    uint64_t rejected_deadline = 0;
    uint64_t rejected_cancelled = 0;
    uint64_t rejected_other = 0;

    uint64_t schedules = 0;
    uint64_t admissions = 0;
    uint64_t admission_attempts = 0;        // explicit try_admit calls
    uint64_t admission_rejections = 0;      // explicit try_admit denials
    uint64_t admissions_blocked = 0;        // schedule blocked observations
    uint64_t rejected_slots = 0;
    uint64_t rejected_tokens = 0;
    uint64_t rejected_context = 0;
    uint64_t rejected_memory = 0;
    uint64_t rejected_memory_unknown = 0;
    uint64_t rejected_other_admission = 0;

    uint64_t prefill_transitions = 0;
    uint64_t completions = 0;
    uint64_t cancellations_queued = 0;
    uint64_t cancellations_active = 0;
    uint64_t auto_cancellations = 0;
    uint64_t deadline_expirations_queued = 0;
    uint64_t deadline_expirations_active = 0;

    uint64_t backpressure_soft_observations = 0;
    uint64_t backpressure_hard_observations = 0;

    uint64_t total_tokens_reserved = 0;
    uint64_t total_context_tokens_reserved = 0;
    uint64_t total_memory_bytes_reserved = 0;
    uint64_t total_tokens_refunded = 0;
    uint64_t total_context_tokens_refunded = 0;
    uint64_t total_memory_bytes_refunded = 0;

    uint64_t prefix_hint_hits = 0;
    uint64_t starvation_override_selections = 0;
    uint64_t operation_rejections = 0;
    uint64_t timestamp_rejections = 0;
    uint64_t tamper_detections = 0;
    uint64_t tamper_ops_rejected = 0;

    std::array<uint64_t, kPriorityClassCount> class_admissions{};

    uint64_t max_queue_depth = 0;             // gauge peak
    uint64_t peak_active_slots = 0;           // gauge peak
    uint64_t peak_reserved_tokens = 0;        // gauge peak
    uint64_t peak_reserved_context_tokens = 0; // gauge peak
    uint64_t peak_reserved_memory_bytes = 0;  // gauge peak
};

// -----------------------------------------------------------------------------
// Events, receipts, SHA-256 and chain verification
// -----------------------------------------------------------------------------

enum class EventKind : int32_t {
    Submit = 0,
    SubmitRejected = 1,
    Admit = 2,
    AdmitBlocked = 3,
    StageDecode = 4,
    Complete = 5,
    Cancel = 6,
    AutoCancel = 7,
    DeadlineExpired = 8,
    Schedule = 9,
    OperationRejected = 10,
};

const char * event_kind_name(EventKind kind) noexcept;

struct EventRecord {
    uint64_t event_seq = 0;
    uint64_t now_ns = 0;
    EventKind kind = EventKind::Submit;
    uint64_t request_id = 0;
    Stage stage = Stage::Queued;
    QueueCode code = QueueCode::Ok;
    std::string reason = "OK";
};

struct Receipt {
    uint32_t receipt_version = kReceiptVersion;
    uint64_t seq = 0;
    uint64_t now_ns = 0;
    EventKind kind = EventKind::Submit;
    uint64_t request_id = 0;
    Stage stage = Stage::Queued;
    QueueCode code = QueueCode::Ok;
    std::string reason = "OK";

    uint32_t queue_depth = 0;
    uint32_t active_slots = 0;
    uint64_t reserved_tokens = 0;
    uint64_t reserved_context_tokens = 0;
    uint64_t reserved_memory_bytes = 0;
    std::array<uint64_t, kPriorityClassCount> class_admissions{};

    std::string config_sha256;
    std::string prev_receipt_sha256;
    std::string receipt_sha256;
};

// Deterministic self-contained FIPS 180-4 SHA-256 (lowercase hex, 64 chars).
std::string sha256_hex(const void * data, size_t len);
std::string sha256_hex(const std::string & text);
bool is_sha256_hex(const std::string & text) noexcept;

std::string request_receipt_sha256(const Receipt & receipt);
bool verify_receipt_sha256(const Receipt & receipt);
// Verifies an untruncated chain from kGenesisReceiptSha256: hashes, links,
// contiguous seq from 1, nondecreasing now_ns and config continuity. Empty
// chain is OK.
bool verify_receipt_chain(const std::vector<Receipt> & receipts,
                          std::string * error = nullptr);

// -----------------------------------------------------------------------------
// Controller
// -----------------------------------------------------------------------------

class RequestQueueScheduler {
public:
    explicit RequestQueueScheduler(Config cfg = {});

    // ---- introspection ------------------------------------------------------
    bool config_valid() const noexcept { return config_valid_; }
    const char * config_error() const noexcept { return config_error_; }
    const Config & config() const noexcept { return cfg_; }
    const std::string & config_sha256() const noexcept {
        return config_sha256_;
    }

    bool tampered() const noexcept { return tampered_; }
    const std::string & tamper_reason() const noexcept { return tamper_reason_; }
    uint64_t now_ns() const noexcept { return last_now_ns_; }
    uint64_t event_seq() const noexcept { return event_seq_; }
    uint64_t next_request_id() const noexcept { return next_request_id_; }

    uint32_t queued_count() const noexcept { return queued_count_; }
    uint32_t active_count() const noexcept { return active_slots_; }
    uint32_t prefill_count() const noexcept { return prefill_count_; }
    uint32_t decode_count() const noexcept { return decode_count_; }
    uint64_t reserved_tokens() const noexcept { return reserved_tokens_; }
    uint64_t reserved_context_tokens() const noexcept {
        return reserved_context_tokens_;
    }
    uint64_t reserved_memory_bytes() const noexcept {
        return reserved_memory_bytes_;
    }
    MemoryBudget memory_budget() const { return compute_memory_budget(cfg_); }

    BackpressureLevel current_backpressure() const noexcept;
    Status backpressure_status() const;

    bool has_request(uint64_t id) const noexcept;
    const RequestInfo * request(uint64_t id) const noexcept;
    const std::map<uint64_t, RequestInfo> & requests() const noexcept {
        return requests_;
    }

    const std::vector<EventRecord> & events() const noexcept { return events_; }
    const std::vector<Receipt> & receipts() const noexcept { return receipts_; }
    const std::string & last_receipt_sha256() const noexcept {
        return last_receipt_sha256_;
    }
    uint64_t history_truncated() const noexcept { return history_truncated_; }
    const Metrics & metrics() const noexcept { return metrics_; }

    // ---- operations ---------------------------------------------------------
    // Queue a request. Rejections are typed and never change queue depth or
    // reserved budgets. Auto ids are consumed only when accepted.
    SubmitResult submit(const Request & req, uint64_t now_ns);

    // Sweep deadlines/cancel_at in ascending id order, then admit waiting
    // requests in policy order until slots/budgets are exhausted. Returns OK
    // operation status with admissions/blocked_status details.
    ScheduleResult schedule(uint64_t now_ns);

    // Attempt to admit one specific queued request. On denial the request
    // stays queued and no budget is reserved.
    AdmissionDecision try_admit(uint64_t id, uint64_t now_ns);

    Status finish_prefill(uint64_t id, uint64_t now_ns);
    Status complete_request(uint64_t id, uint64_t now_ns);
    Status cancel_request(uint64_t id, const std::string & reason,
                          uint64_t now_ns);

    // ---- integrity / tamper guards -----------------------------------------
    Status verify_integrity();
    Status latch_tamper(const std::string & reason, uint64_t now_ns);

private:
    Config cfg_{};
    bool config_valid_ = true;
    const char * config_error_ = "OK";
    std::string config_sha256_;

    bool tampered_ = false;
    std::string tamper_reason_;
    uint64_t last_now_ns_ = 0;
    uint64_t next_request_id_ = 1;

    std::map<uint64_t, RequestInfo> requests_;
    uint32_t queued_count_ = 0;
    uint32_t active_slots_ = 0;
    uint32_t prefill_count_ = 0;
    uint32_t decode_count_ = 0;
    uint64_t reserved_tokens_ = 0;
    uint64_t reserved_context_tokens_ = 0;
    uint64_t reserved_memory_bytes_ = 0;
    std::array<uint64_t, kPriorityClassCount> class_served_{};

    uint64_t event_seq_ = 0;
    std::vector<EventRecord> events_;
    std::vector<Receipt> receipts_;
    uint64_t history_truncated_ = 0;
    uint64_t history_anchor_seq_ = 0;
    std::string history_anchor_sha256_ = kGenesisReceiptSha256;
    std::string last_receipt_sha256_ = kGenesisReceiptSha256;

    Metrics metrics_{};

    Status common_check(uint64_t now_ns);
    Status validate_request(const Request & req, uint64_t now_ns,
                            uint64_t effective_arrival_ns) const;
    Status check_admission(const RequestInfo & info) const;
    Status admission_code_status(QueueCode code) const;
    void record_admission_failure(QueueCode code, bool explicit_attempt);
    void log_event(EventKind kind, uint64_t request_id, Stage stage,
                   QueueCode code, const std::string & reason, uint64_t now_ns);
    void trim_history();
    void release_active_reservations(RequestInfo & info, uint64_t now_ns);
    void expire_or_cancel_due(uint64_t now_ns, ScheduleResult & result);
    std::vector<uint64_t> ordered_waiting(uint64_t now_ns) const;
    void perform_admission(RequestInfo & info, uint64_t now_ns,
                           AdmissionDecision & decision, bool from_schedule);
    Status latch_tamper_internal(const std::string & detail, uint64_t now_ns);
};

} // namespace request_queue
} // namespace cyber_llama
