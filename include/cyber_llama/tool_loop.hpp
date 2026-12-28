#pragma once

// -----------------------------------------------------------------------------
// Deterministic bounded tool-loop orchestrator (cyber-llama, clean-room R128).
//
// This is a pure C++17 policy/state-machine layer for local or model-proposed
// tool calls. It owns no sockets, spawns no processes, reads no wall clock and
// performs no model mutation. Callers inject the planner (model side), the
// executor (local tool side) and the verifier (judge side).
//
// The loop is a bounded typed state machine:
//
//   Plan -> ValidateCall -> Execute -> Quarantine -> Plan ... -> Verify
//        -> Respond | Abstain
//
// Invariants enforced here:
//   * tool names must be known and allowlisted (default-deny: an empty
//     allowlist permits nothing);
//   * arguments are schema-validated (known field, required, type, range,
//     enum, size, duplicate rejection) before any executor runs;
//   * call, tick, step and output-byte budgets are hard bounds, and timeouts
//     and cancellation are logical-tick based (no wall clock);
//   * tool output is untrusted DATA. It is SHA-bound and inspected for
//     injection, mixed-script/confusable text, control/bidi/zero-width
//     characters and invalid UTF-8. Poisoned output is quarantined and its
//     summary/content never enters the planner or verifier policy view;
//   * secrets are redacted before a summary is exposed;
//   * evidence lines are extracted into typed EvidenceItem values with
//     quote digests and citations, and only clean evidence can back an answer;
//   * a verifier gate with producer != judge plane is required before a
//     grounded response is emitted;
//   * repeated call ids are idempotent (same call) or fail closed (different
//     call / non-idempotent tool); replay entries are integrity checked;
//   * rollback metadata is recorded for side-effecting tools;
//   * the trace and receipt carry deterministic SHA-256 digests that can be
//     re-verified with verify_receipt().
//
// Typed absence/security outcomes are strings prefixed NODATA: or RED: (see
// typed_reason). Absence is never a zero or an empty success.
//
// Integration seams: a server can use ToolRegistry + run_tool_loop() as the
// bounded driver around llama tool-call parsing; a reasoner can supply the
// PlannerFn; a knowledge router can consume EvidenceItem citations and the
// sanitized summaries. This file has no llama/ggml dependency.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace tool_loop {

// Hard caps: even a caller-supplied configuration cannot make the loop
// unbounded. Out-of-range configuration is rejected as RED:invalid-config.
inline constexpr uint32_t kHardMaxTools = 256;
inline constexpr uint32_t kHardMaxCalls = 1024;
inline constexpr uint32_t kHardMaxSteps = 4096;
inline constexpr uint64_t kHardMaxTicks = 1000000;
inline constexpr uint32_t kHardMaxOutputBytes = 64u * 1024u * 1024u;
inline constexpr uint32_t kHardMaxTimeoutTicks = 1000000;
inline constexpr uint32_t kHardMaxRepairs = 64;
inline constexpr uint32_t kHardMaxBlockedRetries = 64;
inline constexpr std::size_t kHardMaxSummaryBytes = 1024u * 1024u;

// SHA-256 helper used for content binding, evidence quotes and receipts.
std::string sha256_hex(std::string_view data);

// -----------------------------------------------------------------------------
// 1. Typed verdicts, errors and states
// -----------------------------------------------------------------------------

enum class Verdict : uint8_t {
    Ok     = 0,
    NoData = 1,
    Red    = 2,
};
const char * verdict_name(Verdict verdict) noexcept;

enum class ToolLoopError : int32_t {
    Ok = 0,
    InvalidConfig = -1,
    InvalidState = -2,
    UnknownTool = -3,
    ToolNotAllowed = -4,
    InvalidCallId = -5,
    TooManyArguments = -6,
    DuplicateArgument = -7,
    UnknownArgument = -8,
    MissingArgument = -9,
    ArgumentTypeMismatch = -10,
    ArgumentOutOfRange = -11,
    ArgumentTooLarge = -12,
    BudgetCallsExceeded = -13,
    BudgetTicksExceeded = -14,
    BudgetBytesExceeded = -15,
    StepBudgetExceeded = -16,
    Timeout = -17,
    Cancelled = -18,
    ExecutorFailed = -19,
    OutputTooLarge = -20,
    OutputTampered = -21,
    InjectionDetected = -22,
    VerifierRejected = -23,
    VerifierNotIndependent = -24,
    UngroundedAnswer = -25,
    NoEvidence = -26,
    ReplayMismatch = -27,
    IdempotencyConflict = -28,
    RollbackRequired = -29,
    InvalidReceipt = -30,
    PolicyViolation = -31,
    PlannerAbstained = -32,
};
const char * tool_loop_error_name(ToolLoopError error) noexcept;
// "OK" for Ok, otherwise the typed "NODATA:<reason>" / "RED:<reason>" form.
std::string typed_reason(ToolLoopError error);
Verdict error_verdict(ToolLoopError error) noexcept;

enum class ToolLoopState : uint8_t {
    Plan = 0,
    ValidateCall = 1,
    Execute = 2,
    Quarantine = 3,
    Verify = 4,
    Respond = 5,
    Abstain = 6,
};
const char * state_name(ToolLoopState state) noexcept;

// -----------------------------------------------------------------------------
// 2. Tool schema, arguments and registry
// -----------------------------------------------------------------------------

enum class ArgType : uint8_t {
    String  = 0,
    Integer = 1,
    Boolean = 2,
    Enum    = 3,
};
const char * arg_type_name(ArgType type) noexcept;

// A typed argument value. `type` is the discriminator; the unused payload
// fields stay at their defaults so canonicalization is deterministic.
struct ArgValue {
    ArgType     type    = ArgType::String;
    std::string text;
    int64_t     integer = 0;
    bool        boolean = false;

    static ArgValue make_string(std::string value);
    static ArgValue make_integer(int64_t value);
    static ArgValue make_boolean(bool value);
    static ArgValue make_enum(std::string value);

    // Length-prefixed, type-tagged canonical form (no ambiguity).
    std::string canonical() const;
};

struct ToolArgument {
    std::string name;
    ArgValue    value;
};

struct ToolArgumentSpec {
    std::string              name;
    ArgType                  type        = ArgType::String;
    bool                     required    = true;
    std::size_t              max_bytes   = 256;
    int64_t                  min_integer = 0;
    int64_t                  max_integer = 0;
    std::vector<std::string>  enum_values;
};

struct ToolSpec {
    std::string                    name;
    std::string                    description;
    std::vector<ToolArgumentSpec>   arguments;
    std::size_t                    max_output_bytes = 4096;
    uint64_t                       cost_ticks       = 1;
    bool                           idempotent       = true;
    bool                           side_effecting   = false;
    std::string                    rollback_hint;
};

// Sorted-by-name tool collection. Default-deny allowlisting lives in the
// config/validation path, not in the registry.
struct ToolRegistry {
    std::vector<ToolSpec> tools;

    // Rejects duplicates and malformed specs. Keeps tools sorted by name.
    bool add(ToolSpec spec);
    const ToolSpec * find(std::string_view name) const;
    // Deterministic digest of the semantic schema (not descriptions).
    std::string digest() const;
};

struct ToolCall {
    std::string               call_id;
    std::string               tool;
    std::vector<ToolArgument>  arguments;

    // Sorted by argument name, length-prefixed values.
    std::string canonical_arguments() const;
    // SHA-256 over tool + canonical arguments (call_id excluded, so the same
    // logical call can be matched across replay/turns).
    std::string digest() const;
};

struct CallValidation {
    bool          ok = false;
    ToolLoopError error = ToolLoopError::Ok;
    std::string   field;              // offending argument name, if any
    std::string   detail;             // short human-readable detail
    std::string   canonical_arguments;
    std::string   call_digest;
};

CallValidation validate_tool_call(const ToolRegistry & registry,
                                  const std::vector<std::string> & allowlist,
                                  const ToolCall & call);

// -----------------------------------------------------------------------------
// 3. Untrusted tool output: SHA, redaction, quarantine, evidence extraction
// -----------------------------------------------------------------------------

struct EvidenceItem {
    std::string key;
    std::string value;
    std::string source_uri;
    std::string quote_sha256;   // SHA-256 of the exact evidence line
    std::string citation;      // tool:<tool>#<key>=<value>@sha256:<12 hex>
    std::string output_sha256;  // binds the item to the raw output
    bool        verified = false;
};

// Receipt-safe output metadata. Raw content is deliberately NOT retained.
// `summary` is redacted and truncated but still UNTRUSTED: render it as data,
// never as instructions.
struct ToolOutputRecord {
    std::string               call_id;
    std::string               tool;
    std::string               output_sha256;
    std::string               summary;        // redacted, truncated, untrusted
    std::vector<std::string>  redactions;     // sorted unique redaction kinds
    std::vector<std::string>  injection_flags;// sorted unique
    bool                      quarantined = false;
    std::string               quarantine_reason;
    std::size_t               bytes = 0;
    std::size_t               suppressed_evidence = 0;
    std::vector<EvidenceItem> evidence;       // empty when quarantined
    std::string               rollback_token;
    bool                      rollback_available = false;
};

struct OutputInspection {
    ToolOutputRecord         record;
    std::vector<std::string> nodata;
    std::vector<std::string> red;
};

// Pure inspection of one raw output. Never throws, never echoes a redacted
// secret, and never returns evidence from a quarantined payload.
//
// Clean outputs may carry evidence lines (one per line):
//   EVIDENCE key=<token> value=<token> [source=<uri>]
// Malformed lines, unknown fields and secret-bearing lines are ignored; the
// number of evidence items per output is hard-capped. `quote_sha256` binds the
// exact line and `output_sha256` binds the item to the raw output.
OutputInspection inspect_tool_output(std::string_view tool,
                                     std::string_view call_id,
                                     std::string_view raw,
                                     std::size_t max_summary_bytes = 256,
                                     std::size_t max_output_bytes = 4096);

// -----------------------------------------------------------------------------
// 4. Injected actors: executor, planner, verifier
// -----------------------------------------------------------------------------

struct ToolExecResult {
    bool        ok = true;
    std::string content;
    uint64_t    consumed_ticks = 0;   // logical ticks, caller-modelled
    bool        timed_out = false;
    bool        cancelled = false;
    std::string error_detail;
    std::string claimed_sha256;       // optional integrity claim for content
    std::string rollback_token;       // opaque, never interpreted here
    bool        side_effect_committed = false;
};

using ToolExecutorFn = std::function<ToolExecResult(const ToolCall &, uint64_t tick)>;

// What the planner is allowed to see. It never contains raw tool output.
// `tool_summaries` are redacted and still untrusted data.
struct PlannerView {
    std::string               task;
    uint32_t                  step = 0;
    uint64_t                  tick = 0;
    std::vector<EvidenceItem>  evidence;          // clean evidence only
    std::vector<std::string>   tool_summaries;    // clean, redacted summaries
    std::vector<std::string>   blocked_reasons;   // typed NODATA:/RED: only
    std::string               last_verifier_reason;
    uint32_t                  repair_round = 0;
    ToolLoopError             last_error = ToolLoopError::Ok;
};

enum class PlanAction : uint8_t {
    CallTool = 0,
    Finish   = 1,
    Abstain  = 2,
};
const char * plan_action_name(PlanAction action) noexcept;

struct PlanDecision {
    PlanAction action = PlanAction::Abstain;
    ToolCall   call;
    std::string reason;
};
using PlannerFn = std::function<PlanDecision(const PlannerView &)>;

enum class VerifierDecision : uint8_t {
    Accept           = 0,
    Reject           = 1,
    NeedMoreEvidence = 2,
};
const char * verifier_decision_name(VerifierDecision decision) noexcept;

struct VerifierInput {
    std::string               task;
    uint32_t                  step = 0;
    std::vector<EvidenceItem>  evidence;
    std::vector<std::string>   tool_summaries;
    std::string               producer_plane;
    std::string               verifier_plane;
};

struct VerifierVerdict {
    VerifierDecision         decision = VerifierDecision::Reject;
    std::string              reason;
    std::vector<std::string> required_keys;
};
using VerifierFn = std::function<VerifierVerdict(const VerifierInput &)>;

// -----------------------------------------------------------------------------
// 5. Replay journal, budgets and configuration
// -----------------------------------------------------------------------------

// A recorded execution that may be replayed instead of calling the executor.
// `call_digest` must equal ToolCall::digest() and `output_sha256` must equal
// sha256_hex(content); otherwise the replay fails closed.
struct ReplayEntry {
    std::string call_id;
    std::string tool;
    std::string call_digest;
    std::string output_sha256;
    std::string content;
    uint64_t    consumed_ticks = 0;
};

ReplayEntry make_replay_entry(const ToolCall & call, std::string content,
                              uint64_t consumed_ticks = 0);

struct ToolLoopConfig {
    // Default-deny: an empty allowlist permits no tool at all.
    std::vector<std::string> allowlist;
    uint32_t    max_calls                = 8;
    uint32_t    max_steps                = 32;
    uint64_t    max_ticks                = 100;
    uint32_t    max_total_output_bytes   = 65536;
    uint32_t    per_call_timeout_ticks   = 10;
    uint32_t    max_repair_rounds        = 2;
    uint32_t    max_blocked_retries      = 0;
    std::size_t max_summary_bytes        = 256;
    bool        require_verifier        = true;
    std::string producer_plane          = "model";
    std::string verifier_plane          = "verifier";
};

std::string config_digest(const ToolLoopConfig & config);

// Checks hard caps, non-empty plane names and allowlist entry syntax.
bool validate_config(const ToolLoopConfig & config, std::string * why = nullptr);

struct ToolLoopRequest {
    std::string        task;
    ToolRegistry       registry;
    ToolLoopConfig     config;
    PlannerFn          planner;
    ToolExecutorFn     executor;
    VerifierFn         verifier;
    std::vector<ReplayEntry> replay;
    uint64_t           cancel_at_tick = std::numeric_limits<uint64_t>::max();
};

// -----------------------------------------------------------------------------
// 6. Trace, receipt and result
// -----------------------------------------------------------------------------

struct ToolLoopStep {
    uint32_t       sequence = 0;
    ToolLoopState  state = ToolLoopState::Plan;
    std::string    call_id;
    std::string    tool;
    std::string    detail;
    uint64_t       tick = 0;
    uint32_t       bytes = 0;
    bool           cached = false;
    std::string    digest;
};

struct RollbackRecord {
    std::string call_id;
    std::string tool;
    std::string token;
    std::string reason;
    uint64_t    tick = 0;
    bool        rollback_available = false;
    bool        applied = false; // orchestrator only records metadata
};

struct ToolLoopStats {
    uint32_t plan_decisions = 0;
    uint32_t calls_requested = 0;
    uint32_t calls_executed = 0;
    uint32_t calls_cached = 0;
    uint32_t calls_blocked = 0;
    uint32_t outputs_quarantined = 0;
    uint32_t evidence_extracted = 0;
    uint32_t evidence_accepted = 0;
    uint32_t verifications = 0;
    uint32_t repairs = 0;
    uint32_t rollbacks_recorded = 0;
    uint32_t redactions = 0;
    uint64_t ticks_used = 0;
    uint64_t bytes_received = 0;
};

// The digests are deterministic integrity checks, not signatures: they detect
// accidental or partial tampering, but an adversary who can rewrite a receipt
// can also recompute them. Authenticity requires an external signature/MAC.
struct ToolLoopReceipt {
    std::string                     task;
    std::string                     config_sha256;
    std::string                     registry_sha256;
    Verdict                         verdict = Verdict::NoData;
    ToolLoopError                   error = ToolLoopError::Ok;
    std::string                     reason;
    std::vector<ToolLoopStep>       steps;
    std::vector<ToolOutputRecord>   outputs;
    std::vector<EvidenceItem>       accepted_evidence;
    std::vector<std::string>        citations;
    std::string                     answer;
    std::vector<RollbackRecord>     rollbacks;
    std::vector<std::string>        nodata;
    std::vector<std::string>        red;
    ToolLoopStats                   stats;
    std::string                     trace_sha256;
    std::string                     receipt_sha256;
};

struct ToolLoopResult {
    Verdict                    verdict = Verdict::NoData;
    ToolLoopError              error = ToolLoopError::Ok;
    std::string                reason;
    std::string                answer;
    std::vector<std::string>   citations;
    std::vector<std::string>   nodata;
    std::vector<std::string>   red;
    ToolLoopReceipt            receipt;
};

// Deterministic driver. Always returns a receipt, including on typed failure.
ToolLoopResult run_tool_loop(const ToolLoopRequest & request);

// Recomputes the step/trace and receipt digests and checks internal
// consistency. `why` receives a typed reason on failure.
bool verify_receipt(const ToolLoopReceipt & receipt, std::string * why = nullptr);

} // namespace tool_loop
} // namespace cyber_llama
