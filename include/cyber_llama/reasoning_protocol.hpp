#pragma once

// -----------------------------------------------------------------------------
// cyber-llama deterministic native reasoning wire protocol + streaming
// controller (clean-room prototype, R114).
//
// This is a model-agnostic protocol between a server, a client and a
// deterministic controller for native reasoning (typed hops / evidence /
// claims / verification / citations / final answer). It is NOT chain-of-
// thought text: reasoning state is explicit, bounded, typed and auditable.
//
// Properties enforced by this module:
//   * request schema: task, budget, allowed tools/web, hop limits, timeout,
//     verifier independence policy;
//   * newline-delimited canonical JSON event frames with bounded frame size,
//     frame count, nesting depth and string lengths;
//   * a strict minimal JSON parser (integers only, duplicate keys rejected,
//     unknown fields rejected, canonical byte form required on the wire);
//   * typed ProtocolError for every malformed, oversized, batched, unknown or
//     out-of-order frame; fail-closed state transitions;
//   * no secrets: secret-like field names and known credential value patterns
//     are rejected without echoing the value;
//   * grounded evidence / claims / citations: claims must reference known
//     evidence, citations must bind an existing evidence quote digest and
//     source URI, and final answers may only cite verified, cited claims;
//   * explicit independent judge: claim verification and final answers carry
//     producer_plane / judge_plane (and verifier_plane) with
//     producer_plane != judge_plane enforced fail-closed;
//   * deterministic logical-tick cancellation / timeout / backpressure;
//   * deterministic SHA-256 transcript + receipt digest.
//
// No network, filesystem, randomness, wall clock, floating point, llama/ggml
// dependency or external library. C++17. All arithmetic is CPU scalar.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <variant>
#include <vector>

namespace cyber_llama {
namespace reasoning_protocol {

inline constexpr uint32_t kProtocolVersion = 1u;
inline constexpr uint32_t kHardMaxFrameBytes = 65536u;
inline constexpr uint32_t kHardMaxFrames = 1024u;
inline constexpr uint32_t kHardMaxJsonDepth = 16u;
inline constexpr uint32_t kDefaultMaxFrameBytes = 8192u;
inline constexpr uint32_t kDefaultMaxFrames = 256u;
inline constexpr uint32_t kDefaultJsonDepth = 8u;

inline constexpr uint32_t kMaxTaskBytes = 1024u;
inline constexpr uint32_t kMaxAnswerBytes = 2048u;
inline constexpr uint32_t kMaxClaimTextBytes = 1024u;
inline constexpr uint32_t kMaxQueryBytes = 512u;
inline constexpr uint32_t kMaxQuoteBytes = 512u;
inline constexpr uint32_t kMaxRationaleBytes = 512u;
inline constexpr uint32_t kMaxUriBytes = 256u;
inline constexpr uint32_t kMaxIdBytes = 64u;
inline constexpr uint32_t kMaxPlaneBytes = 64u;
inline constexpr uint32_t kMaxTools = 16u;
inline constexpr uint32_t kMaxRequestsPerSession = 64u;
inline constexpr uint32_t kMaxHopsPerSession = 32u;
inline constexpr uint32_t kMaxClaimsPerSession = 64u;
inline constexpr uint32_t kMaxCitationsPerSession = 128u;
inline constexpr uint32_t kMaxTokensPerSession = 1000000u;
inline constexpr uint32_t kMaxTimeoutTicks = 1000000u;

// ---------------------------------------------------------------------------
// Errors / states
// ---------------------------------------------------------------------------

enum class ProtocolError : int32_t {
    Ok = 0,
    InvalidArgument = -1,
    InvalidLimits = -2,
    InvalidJson = -3,
    NonCanonical = -4,
    DuplicateKey = -5,
    InvalidUtf8 = -6,
    DepthExceeded = -7,
    UnsupportedVersion = -8,
    UnknownFrameType = -9,
    UnknownField = -10,
    MissingField = -11,
    TypeMismatch = -12,
    InvalidField = -13,
    SecretDetected = -14,
    BatchNotAllowed = -15,
    FrameTooLarge = -16,
    TooManyFrames = -17,
    IncompleteFrame = -18,
    DecoderPoisoned = -19,
    InvalidSession = -20,
    InvalidSequence = -21,
    InvalidTick = -22,
    InvalidState = -23,
    SessionClosed = -24,
    Cancelled = -25,
    Timeout = -26,
    Backpressure = -27,
    BudgetExceeded = -28,
    HopLimitExceeded = -29,
    ClaimLimitExceeded = -30,
    CitationLimitExceeded = -31,
    PolicyViolation = -32,
    JudgeNotIndependent = -33,
    UnknownReference = -34,
    UngroundedClaim = -35,
    FabricatedCitation = -36,
    TypedReasonRequired = -37,
    ReceiptDigestMismatch = -38,
};

const char * protocol_error_name(ProtocolError error);

enum class SessionState : int32_t {
    Idle = 0,
    Active = 1,
    Completed = 2,
    Cancelled = 3,
    TimedOut = 4,
    Failed = 5,
};

const char * session_state_name(SessionState state);

// ---------------------------------------------------------------------------
// Request schema
// ---------------------------------------------------------------------------

struct ProtocolLimits {
    uint32_t max_frame_bytes = kDefaultMaxFrameBytes;
    uint32_t max_frames = kDefaultMaxFrames;
    uint32_t max_json_depth = kDefaultJsonDepth;
};

struct Budget {
    uint32_t max_tokens = 1024u;
    uint32_t max_evidence_requests = 8u;
    uint32_t max_frames = 64u;
};

struct HopLimits {
    uint32_t max_hops = 4u;
    uint32_t max_claims = 8u;
    uint32_t max_citations = 16u;
};

struct VerifierIndependencePolicy {
    // Mandatory floor: producer_plane != judge_plane is always enforced.
    // This flag must be true in a valid request.
    bool require_independent_judge = true;
    // When true, verifier_plane must differ from both producer_plane and
    // judge_plane.
    bool require_distinct_verifier = true;
};

struct Request {
    uint32_t protocol_version = kProtocolVersion;
    std::string session_id;
    std::string task;
    Budget budget;
    std::vector<std::string> allowed_tools; // canonical: sorted, unique
    bool allow_web = false;
    HopLimits hop_limits;
    VerifierIndependencePolicy verifier_policy;
    uint32_t timeout_ticks = 1000u;
};

ProtocolError validate_limits(const ProtocolLimits & limits);
ProtocolError validate_request(const Request & request);
ProtocolError validate_request(const Request & request,
                               const ProtocolLimits & limits);
ProtocolError serialize_request(const Request & request, std::string & out);
ProtocolError parse_request(const std::string & text, Request & out);

// ---------------------------------------------------------------------------
// Streaming event frames
// ---------------------------------------------------------------------------

enum class EventType : int32_t {
    HopStart = 0,
    HopEnd = 1,
    EvidenceRequest = 2,
    EvidenceResponse = 3,
    Claim = 4,
    Verification = 5,
    Citation = 6,
    FinalAnswer = 7,
    Cancel = 8,
    Backpressure = 9,
};

const char * event_type_name(EventType type);

struct HopStart {
    uint32_t hop = 0;
    std::string producer_plane;
    uint32_t token_budget_hint = 0;
};

struct HopEnd {
    uint32_t hop = 0;
    std::string producer_plane;
    std::string status; // "ok" | "nodata" | "red"
    uint32_t tokens_used = 0;
    uint32_t evidence_used = 0;
    uint64_t duration_ticks = 0;
};

struct EvidenceRequest {
    uint32_t hop = 0;
    std::string producer_plane;
    std::string request_id;
    std::string kind; // "local" | "tool" | "web"
    std::string tool; // non-empty only for kind == "tool"
    std::string query;
    uint32_t max_results = 1;
};

struct EvidenceResponse {
    uint32_t hop = 0;
    std::string producer_plane;
    std::string request_id;
    std::string evidence_id;
    std::string source_uri;
    std::string anchor;
    std::string quote;
    uint64_t retrieved_tick = 0;
};

struct Claim {
    uint32_t hop = 0;
    std::string producer_plane;
    std::string claim_id;
    std::string text;
    std::vector<std::string> evidence_ids;
};

struct Verification {
    std::string claim_id;
    std::string producer_plane;
    std::string verifier_plane;
    std::string judge_plane;
    std::string verdict; // "supports" | "contradicts" | "insufficient"
    std::vector<std::string> evidence_ids;
    std::string rationale;
};

struct Citation {
    std::string citation_id;
    std::string claim_id;
    std::string evidence_id;
    std::string producer_plane;
    std::string source_uri;
    std::string quote_sha256;
};

struct FinalAnswer {
    std::string status; // "ok" | "nodata" | "red"
    std::string answer;
    std::string reason; // required typed reason for nodata / red
    std::vector<std::string> claim_ids;
    std::vector<std::string> citation_ids;
    std::string producer_plane;
    std::string judge_plane;
};

struct Cancel {
    std::string reason; // "client_cancel" | "timeout" | "policy" | "shutdown"
    std::string by_plane;
};

struct Backpressure {
    bool active = false;
    uint32_t queue_depth = 0;
    uint32_t retry_after_ticks = 0;
    std::string producer_plane;
};

using EventPayload =
    std::variant<HopStart, HopEnd, EvidenceRequest, EvidenceResponse, Claim,
                 Verification, Citation, FinalAnswer, Cancel, Backpressure>;

EventType event_type_of(const EventPayload & payload);

struct Event {
    uint32_t protocol_version = kProtocolVersion;
    std::string session_id;
    uint64_t seq = 0;
    uint64_t tick = 0;
    EventPayload payload = HopStart{};
};

ProtocolError validate_event(const Event & event);
ProtocolError serialize_event(const Event & event, std::string & out);
ProtocolError parse_event(const std::string & text, Event & out);
// Canonical event JSON followed by '\n' (the wire frame delimiter).
ProtocolError encode_event_frame(const Event & event, std::string & out);

// Incremental newline-delimited frame decoder. Bounded by ProtocolLimits.
// Any malformed / oversized / batched / non-canonical frame poisons the
// decoder (fail-closed); call reset() to start a fresh stream.
class StreamDecoder {
public:
    explicit StreamDecoder(ProtocolLimits limits = ProtocolLimits());

    ProtocolError feed(const char * data, size_t len, std::vector<Event> & out,
                       std::string * detail = nullptr);
    ProtocolError feed(const std::string & chunk, std::vector<Event> & out,
                       std::string * detail = nullptr);
    // Requires the buffer to be empty (every frame must terminate with '\n').
    ProtocolError finish(std::vector<Event> & out,
                         std::string * detail = nullptr);
    void reset();

    size_t buffered_bytes() const;
    bool failed() const;
    const ProtocolLimits & limits() const;

private:
    ProtocolError fail(ProtocolError error, const char * detail);
    ProtocolError process_line(std::vector<Event> & out, std::string * detail);

    ProtocolLimits limits_{};
    bool limits_valid_ = true;
    bool failed_ = false;
    ProtocolError fail_error_ = ProtocolError::Ok;
    uint32_t frames_emitted_ = 0;
    std::string buffer_;
};

// ---------------------------------------------------------------------------
// Deterministic SHA-256 receipts
// ---------------------------------------------------------------------------

std::string sha256_hex(const std::string & data);
std::string quote_sha256_hex(const std::string & quote);

struct Receipt {
    uint32_t protocol_version = kProtocolVersion;
    std::string session_id;
    std::string outcome; // session_state_name(state)
    std::string request_sha256;
    std::string event_chain_sha256;
    std::string final_frame_sha256;
    uint32_t frames_accepted = 0;
    uint32_t frames_rejected = 0;
    uint64_t last_seq = 0;
    uint64_t last_tick = 0;
    uint32_t hops_started = 0;
    uint32_t hops_completed = 0;
    uint32_t evidence_units = 0;
    uint32_t verified_claims = 0;
    std::string digest; // SHA-256 of canonical receipt without "digest"
};

// Computed digest over canonical receipt fields excluding "digest".
std::string receipt_sha256(const Receipt & receipt);
ProtocolError seal_receipt(Receipt & receipt);
bool verify_receipt(const Receipt & receipt);
ProtocolError serialize_receipt(const Receipt & receipt, std::string & out);
ProtocolError parse_receipt(const std::string & text, Receipt & out);

// ---------------------------------------------------------------------------
// Deterministic streaming session controller
// ---------------------------------------------------------------------------

// Enforces the full state machine: request validation, sequential seq,
// monotonic logical ticks, deadline, hop lifecycle, budgets, tool/web policy,
// evidence/claim/citation grounding, independent judge fields, cancellation,
// timeout, backpressure, bounded frame count and transcript hashing.
class SessionController {
public:
    explicit SessionController(const Request & request,
                               ProtocolLimits limits = ProtocolLimits());
    ~SessionController();

    SessionController(const SessionController &) = delete;
    SessionController & operator=(const SessionController &) = delete;

    ProtocolError start();

    // Submit one decoded event. On a protocol violation the session fails
    // closed (except Backpressure which is a recoverable flow-control signal,
    // and timeout/cancellation which enter their terminal states).
    ProtocolError submit(const Event & event, std::string * detail = nullptr);

    // Advance logical time without a frame. If now_tick exceeds the request
    // deadline the session transitions to TimedOut and Timeout is returned.
    ProtocolError check_timeout(uint64_t now_tick, std::string * detail = nullptr);

    SessionState state() const;
    bool is_active() const;
    const Request & request() const;
    const ProtocolLimits & limits() const;
    uint32_t frames_accepted() const;
    uint32_t frames_rejected() const;
    uint64_t last_tick() const;

    // Deterministically sealed copy of the receipt for current state.
    Receipt receipt() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace reasoning_protocol
} // namespace cyber_llama
