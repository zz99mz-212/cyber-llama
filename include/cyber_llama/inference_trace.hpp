#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic inference trace / span recorder and replay
// verifier prototype (R157).
//
// Purely CLASSICAL CPU, deterministic scalar C++17. No quantum algorithm, no
// speedup claim, no wall clock in the recorded data, no random sampling and no
// llama/ggml dependency. It records structured events for multi-hop / native
// reasoning / inference runs, chains them with SHA-256 and verifies an exported
// JSONL trace by replaying the event sequence and digests WITHOUT re-executing
// any model, tool or scheduler decision.
//
// Event kinds: request, span_begin, hop_start, hop_end, logits_metrics,
// tool_evidence, steering_decision, halt_decision, scheduler_decision,
// verifier_judge, final, span_end.
//
// Invariants enforced on capture and on replay:
//   * seq starts at 0 and increases by exactly 1;
//   * the logical clock strictly increases (no wall clock is ever stored);
//   * spans nest strictly (LIFO): a child opens only under the current span and
//     closes only when it is the current span;
//   * span ids are allocated monotonically;
//   * every non-lifecycle event references an open span;
//   * event_sha256 = SHA-256(canonical JSON body without the sha field) and each
//     event's prev_sha256 equals the previous event's digest (genesis = 64 '0');
//   * metrics are finite and in range when present; absent metrics are typed
//     absence (m=false), never a fabricated zero.
//
// Fail-closed tokens:
//   * Ok       -> "OBSERVED" (never a fabricated pass colour)
//   * NoData   -> "NODATA:<reason>" (empty trace, spill overflow, event limit,
//                 non-finite metric, span limit)
//   * Rejected -> "RED:<reason>" (out-of-order, span-order, span-not-open,
//                 oversize, chain tamper, seal mismatch, truncation)
//
// Tail truncation is only detectable against a TraceSeal: the chain of any
// prefix is still internally valid. replay_verify() therefore takes the seal
// optionally.
//
// Bounded storage: a fixed ring keeps the newest events for live query; events
// evicted from the ring spill into a bounded segment. Export is lossless while
// the spill has not overflowed; an overflow is reported as typed NODATA and the
// dropped count is exposed, never silently swallowed.
//
// The unit-test fixture is synthetic. A green unit test is not a production
// call path and is not a model-quality claim.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <string>
#include <vector>

namespace cyber_llama {
namespace inference_trace {

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * execution_class() noexcept;
// Human/audit label with the explicit no-quantum scope statement.
const char * scope_note() noexcept;

inline constexpr uint32_t kFormatVersion = 1u;
inline constexpr uint32_t kMaxHop = 1u << 20;
inline constexpr size_t kHardMaxRingCapacity = 1u << 20;
inline constexpr size_t kHardMaxSpillCapacity = 1u << 22;
inline constexpr size_t kHardMaxPayloadBytes = 1u << 20;

using TraceId = uint64_t;
using SpanId = uint64_t;
inline constexpr SpanId kNoSpan = 0u;

enum class TraceStatus : int32_t {
    Ok = 0,
    NoData = 1,
    Rejected = 2,
};

const char * status_name(TraceStatus status) noexcept;

struct TraceResult {
    TraceStatus status = TraceStatus::Ok;
    std::string reason = "OBSERVED";
    bool ok() const noexcept { return status == TraceStatus::Ok; }
};

enum class EventKind : int32_t {
    Request = 0,
    SpanBegin = 1,
    HopStart = 2,
    HopEnd = 3,
    LogitsMetrics = 4,
    ToolEvidence = 5,
    SteeringDecision = 6,
    HaltDecision = 7,
    SchedulerDecision = 8,
    VerifierJudge = 9,
    Final = 10,
    SpanEnd = 11,
};

const char * event_kind_name(EventKind kind) noexcept;
// Stable lowercase token used in reports ("hop_start", ...).
const char * event_kind_token(EventKind kind) noexcept;

// Per-event inference metrics. `present=false` is typed absence: every metric
// field is then ignored (and serialized as omitted), never treated as zero.
struct Metrics {
    bool present = false;
    double entropy = std::numeric_limits<double>::quiet_NaN();
    double top1_logit = std::numeric_limits<double>::quiet_NaN();
    double top1_prob = std::numeric_limits<double>::quiet_NaN();
    double margin = std::numeric_limits<double>::quiet_NaN();
    uint32_t token = 0;
};

// One immutable trace record. `parent` is the parent span of `span` (0 for a
// root span). `prev_sha256`/`event_sha256` form the SHA chain.
struct TraceEvent {
    uint32_t version = kFormatVersion;
    uint64_t seq = 0;
    uint64_t clock = 0;
    TraceId trace = 0;
    SpanId span = 0;
    SpanId parent = 0;
    EventKind kind = EventKind::Request;
    uint32_t hop = 0;
    std::string label;
    std::string payload;
    Metrics metrics;
    std::string prev_sha256;
    std::string event_sha256;
};

struct RecorderConfig {
    // The config is sanitized (clamped) by the Recorder constructor.
    bool enabled = true;
    size_t ring_capacity = 1024;
    size_t spill_capacity = 65536;
    bool redact_payloads = false;
    size_t max_payload_bytes = 4096;
    uint64_t max_events = 1000000;
    uint64_t clock_step = 1; // logical clock increment; clamped to >= 1
};

// Content-addressed summary of a complete (or partial) trace.
struct TraceSeal {
    uint32_t version = kFormatVersion;
    uint64_t events = 0;
    uint64_t spans = 0;      // closed spans
    uint64_t open_spans = 0; // spans still open at seal time
    std::string head_sha256; // last event digest, or 64 '0' when empty
    std::string seal_sha256; // digest over the canonical seal body
};

// Canonical JSON + SHA-256 helpers.
std::string sha256_hex(const std::string & bytes);
std::string canonical_event_body(const TraceEvent & event);
std::string canonical_event_json(const TraceEvent & event);
std::string event_sha256(const TraceEvent & event);
bool verify_event_sha256(const TraceEvent & event);
std::string canonical_seal_body(const TraceSeal & seal);
std::string seal_sha256(const TraceSeal & seal);
bool verify_seal(const TraceSeal & seal);

// Deterministic, non-reversible stand-in for a prompt / secret payload.
std::string redact_secret(const std::string & secret);

struct SpanOpenResult {
    TraceResult result;
    SpanId span = 0;
};

struct ExportResult {
    TraceResult result;
    std::string jsonl;
    TraceSeal seal;
    uint64_t dropped = 0;
};

// Query/filter over buffered events (spill + ring), oldest first.
struct SpanQuery {
    bool match_trace = false;
    TraceId trace = 0;
    bool match_span = false;
    SpanId span = 0;
    bool include_descendants = false;
    bool match_kind = false;
    EventKind kind = EventKind::Request;
    bool min_clock_set = false;
    uint64_t min_clock = 0;
    bool max_clock_set = false;
    uint64_t max_clock = 0;
    size_t limit = 0; // 0 = unlimited
};

// Deterministic span recorder. Not thread-safe; one recorder per trace.
class Recorder {
public:
    explicit Recorder(TraceId trace_id = 1, RecorderConfig config = RecorderConfig());

    TraceId trace_id() const noexcept { return trace_id_; }
    const RecorderConfig & config() const noexcept { return config_; }
    bool enabled() const noexcept { return config_.enabled; }
    uint64_t event_count() const noexcept { return total_recorded_; }
    uint64_t dropped_count() const noexcept { return dropped_; }
    size_t buffered_count() const noexcept { return spill_.size() + ring_.size(); }
    size_t open_span_count() const noexcept { return open_.size(); }
    std::string head_sha256() const { return head_sha256_; }

    // Clears events/spans/clock but keeps the trace id and config.
    void reset();

    // Opens a nested span under `parent` (must be the current span, or 0 when no
    // span is open). Returns span 0 with a typed reason on failure.
    SpanOpenResult open_span(SpanId parent, const std::string & label);
    // Closes `span`, which must be the current span.
    TraceResult close_span(SpanId span);

    // Generic event on an open span.
    TraceResult record(EventKind kind, SpanId span, const std::string & label);
    TraceResult record(EventKind kind, SpanId span, const std::string & label,
                       const Metrics & metrics);
    TraceResult record(EventKind kind, SpanId span, const std::string & label,
                       const std::string & payload,
                       const Metrics & metrics = Metrics());

    // Typed convenience wrappers (hop is carried for hop/logit events).
    TraceResult request(SpanId span, const std::string & label,
                        const std::string & payload = std::string());
    TraceResult hop_start(SpanId span, uint32_t hop,
                          const Metrics & metrics = Metrics());
    TraceResult hop_end(SpanId span, uint32_t hop,
                        const Metrics & metrics = Metrics());
    TraceResult logits_metrics(SpanId span, uint32_t hop, const Metrics & metrics);
    TraceResult tool_evidence(SpanId span, const std::string & label,
                              const std::string & payload);
    TraceResult steering_decision(SpanId span, const std::string & label,
                                  const std::string & payload);
    TraceResult halt_decision(SpanId span, const std::string & label,
                              const std::string & payload);
    TraceResult scheduler_decision(SpanId span, const std::string & label,
                                   const std::string & payload);
    TraceResult verifier_judge(SpanId span, const std::string & label,
                               const std::string & payload);
    TraceResult final(SpanId span, const std::string & label,
                      const std::string & payload);

    // All buffered events in order (spill then ring).
    std::vector<TraceEvent> snapshot() const;
    std::vector<TraceEvent> query(const SpanQuery & filter) const;

    // JSONL export: one canonical event per line. Empty trace -> empty string.
    std::string export_jsonl() const;
    ExportResult export_trace() const;
    TraceSeal seal() const;

private:
    struct OpenSpan {
        SpanId span = 0;
        SpanId parent = 0;
        uint64_t begin_clock = 0;
    };

    const OpenSpan * find_open(SpanId span) const;
    TraceResult record_at(EventKind kind, SpanId span, uint32_t hop,
                          const std::string & label, const std::string & payload,
                          const Metrics & metrics);
    TraceResult append_event(EventKind kind, SpanId span, SpanId parent, uint32_t hop,
                             const std::string & label, const std::string & payload,
                             const Metrics & metrics);
    void push_event(TraceEvent event);

    TraceId trace_id_ = 1;
    RecorderConfig config_{};
    std::vector<TraceEvent> ring_;
    size_t ring_head_ = 0;
    std::deque<TraceEvent> spill_;
    std::vector<OpenSpan> open_;
    uint64_t total_recorded_ = 0;
    uint64_t dropped_ = 0;
    uint64_t next_seq_ = 0;
    uint64_t clock_ = 0;
    SpanId next_span_ = 0;
    uint64_t closed_spans_ = 0;
    bool spill_overflow_ = false;
    std::string head_sha256_;
};

struct ParsedTrace {
    TraceStatus status = TraceStatus::Ok;
    std::string reason = "OBSERVED";
    size_t error_line = 0;
    std::vector<TraceEvent> events;
};

// Parses canonical JSONL back into events (syntax only; chain/order checks are
// performed by replay_verify()).
ParsedTrace parse_jsonl(const std::string & jsonl);

struct ReplayReport {
    TraceStatus status = TraceStatus::Ok;
    std::string reason = "OBSERVED";
    size_t error_line = 0;
    uint64_t events_verified = 0;
    uint64_t spans = 0;
    uint64_t last_seq = 0;
    std::string head_sha256;
    bool seal_checked = false;
    bool seal_matches = false;
};

// Replays an exported trace without re-execution: verifies every event digest,
// the prev-hash chain, seq/clock/span ordering and (when provided) the seal.
ReplayReport replay_verify(const std::string & jsonl,
                           const TraceSeal * expected_seal = nullptr);
inline ReplayReport replay_verify(const std::string & jsonl,
                                  const TraceSeal & expected_seal) {
    return replay_verify(jsonl, &expected_seal);
}

} // namespace inference_trace
} // namespace cyber_llama
