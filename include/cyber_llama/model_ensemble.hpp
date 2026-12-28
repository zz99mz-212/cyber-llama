#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic multi-model ensemble / aggregation prototype (R166).
//
// CLASSICAL ONLY: no quantum algorithm, no quantum speedup claim, no random
// sampling, no wall-clock dependence, no llama/ggml/GPU dependency. This is a
// pure C++17 standard-library policy prototype for combining answers from
// several local models or experts. All fixtures in the test are synthetic; a
// green unit test is not a live model accuracy or production call-path claim.
//
// What it does:
//   * accepts member descriptors (id, capability, cost, latency, VRAM, context,
//     declared confidence, calibration, rights class);
//   * accepts answer candidates (member id, answer, evidence, citations,
//     confidence, verifier signal, OOD flag);
//   * validates config, members and request fail-closed with typed
//     "NODATA:<reason>" / "RED:<reason>" statuses;
//   * admits members under per-model capability/context checks and aggregate
//     VRAM / cost / time budgets plus a member cap (cheapest-first, stable);
//   * aggregates with one of four policies (best-confidence, weighted vote,
//     verifier-gated consensus, diversity-aware) or one of two matched controls
//     (single-best-model, uniform vote);
//   * handles ties, out-of-distribution candidates, low agreement, missing
//     verifier evidence and low confidence by abstaining with a typed reason;
//   * downweights uncalibrated members to zero and blocks unknown-quarantine
//     material (rights default-deny);
//   * binds every decision (success or typed refusal) to a canonical SHA-256
//     receipt digest that can be independently verified / tamper checked.
//
// No global state, no threads, no I/O, no ABI/export changes. Callers own the
// member fleet and decide whether to actually load or run any model.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace ensemble {

inline constexpr uint32_t kEnsembleReceiptVersion = 1u;
inline constexpr uint32_t kHardMaxMembers = 256u;
inline constexpr uint32_t kHardMaxCandidates = 4096u;
inline constexpr uint32_t kHardMaxMemberCap = 64u;
inline constexpr uint32_t kHardMaxContextTokens = 1u << 28;
inline constexpr size_t kHardMaxMemberIdLength = 128u;
inline constexpr size_t kHardMaxCapabilityLength = 128u;
inline constexpr size_t kHardMaxAnswerLength = 4096u;
inline constexpr size_t kHardMaxEvidenceLength = 4096u;
inline constexpr size_t kHardMaxCitationLength = 256u;
inline constexpr size_t kHardMaxCitations = 64u;
inline constexpr size_t kHardMaxQueryLength = 1u << 20;
inline constexpr double kHardMaxWeight = 16.0;
inline constexpr double kHardMaxCostUnits = 1.0e12;
inline constexpr double kHardMaxLatencyMs = 1.0e12;

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * execution_class() noexcept;
// Human/audit label with the explicit classical / no-quantum scope statement.
const char * claim_notice() noexcept;

// Self-contained SHA-256 (FIPS 180-4), lowercase hex.
std::string sha256_hex(const std::string & data);
std::string sha256_hex(const void * data, size_t len);

// ---------------------------------------------------------------------------
// Status
// ---------------------------------------------------------------------------

enum class EnsembleStatus : int32_t {
    Ok = 0,
    InvalidArgument = -1,
    InvalidConfig = -2,
    InvalidRequest = -3,
    NoMembers = -4,
    MalformedMember = -5,
    DuplicateMemberId = -6,
    MalformedCandidate = -7,
    NoCandidates = -8,
    MemberDisabled = -9,
    UnsupportedCapability = -10,
    ContextInfeasible = -11,
    VramInfeasible = -12,
    CostInfeasible = -13,
    TimeInfeasible = -14,
    BudgetInfeasible = -15,
    RightsQuarantined = -16,
    MissingVerifier = -17,
    NoWeightedEvidence = -18,
    OutOfDistribution = -19,
    LowAgreement = -20,
    TieUnresolved = -21,
    LowConfidence = -22,
    TamperDetected = -23,
};

// Stable human-readable reason: "OK", "NODATA:<reason>" or "RED:<reason>".
const char * status_reason(EnsembleStatus status) noexcept;

// ---------------------------------------------------------------------------
// Member descriptors
// ---------------------------------------------------------------------------

// Rights class. Default-deny: UnknownQuarantine members never participate.
enum class RightsClass : uint8_t {
    Owned = 0,
    Licensed = 1,
    UnknownQuarantine = 2,
};

const char * rights_name(RightsClass rights) noexcept;

struct MemberSpec {
    std::string id;              // non-empty, unique, <= 128 bytes
    std::string capability;      // free-form tag, e.g. "reasoning"/"code"
    uint64_t vram_mb = 0;         // resident footprint
    double cost_units = 0.0;      // finite, >= 0, per member call
    double latency_ms = 0.0;      // finite, >= 0, per member call
    double base_confidence = 0.0; // [0, 1] declared capability
    double calibration = 1.0;     // [0, 1]; 0 means uncalibrated -> weight 0
    RightsClass rights = RightsClass::Owned;
    uint32_t context_tokens = 0;  // declared context window
    bool enabled = true;
};

// ---------------------------------------------------------------------------
// Answer candidates
// ---------------------------------------------------------------------------

struct AnswerCandidate {
    std::string member_id;            // must reference a MemberSpec
    std::string answer;               // non-empty, canonical answer text
    std::string evidence;             // what supports the answer
    std::vector<std::string> citations;
    double confidence = 0.0;          // [0, 1] self-reported
    bool verifier_passed = false;
    double verifier_score = 0.0;      // [0, 1]
    bool out_of_distribution = false;
};

struct EnsembleRequest {
    uint64_t request_id = 1; // non-zero, echoed into the receipt
    std::string query;       // task/prompt text (bounded)
    std::vector<AnswerCandidate> candidates;
};

// ---------------------------------------------------------------------------
// Aggregation policy plus two matched controls
// ---------------------------------------------------------------------------

enum class AggregationPolicy : uint8_t {
    BestConfidence = 0,       // answer backed by the strongest single member
    WeightedVote = 1,         // sum of member weights per answer
    VerifierGatedConsensus = 2, // only verifier-passed candidates count
    DiversityAware = 3,      // dedupe shared evidence before summing
    SingleBestModel = 4,     // CONTROL: top member only, never abstains
    UniformVote = 5,         // CONTROL: one vote per member, ignores weights
};

const char * policy_name(AggregationPolicy policy) noexcept;

// True for SingleBestModel / UniformVote: matched baselines that do not use the
// ensemble's weighted evidence.
bool is_control(AggregationPolicy policy) noexcept;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

struct EnsembleConfig {
    AggregationPolicy policy = AggregationPolicy::WeightedVote;

    // Abstention policy.
    double min_agreement = 0.5;   // [0, 1]
    double min_confidence = 0.5;  // [0, 1]
    bool abstain_on_tie = true;
    bool abstain_on_disagreement = true;
    bool require_verifier = false;

    // Bounded weight terms. Every weight is in [0, 16]; at least one of the
    // confidence / calibration / verifier terms must be positive. Controls
    // ignore them but they are still validated.
    double confidence_weight = 1.0;
    double calibration_weight = 1.0;
    double verifier_weight = 1.0;
    double cost_weight = 0.0;      // penalizes expensive members

    // Resource envelope for the admitted member set. A zero limit means
    // "not constrained" (documented sentinel).
    uint64_t vram_budget_mb = 0;
    double cost_budget_units = 0.0;
    double time_budget_ms = 0.0;
    uint32_t required_context_tokens = 0;
    std::string required_capability; // empty = no requirement
    uint32_t max_members = 8;        // [1, 64]
};

// ---------------------------------------------------------------------------
// Receipt
// ---------------------------------------------------------------------------

struct MemberOutcome {
    std::string member_id;
    bool admitted = false;
    bool blocked = false;      // rights/quarantine or disabled
    bool downweighted = false; // zero effective weight (e.g. uncalibrated)
    EnsembleStatus reject_status = EnsembleStatus::Ok;
    std::string reject_reason = "OK";
    double weight = 0.0;       // best effective weight across its candidates
    uint32_t candidate_count = 0;
};

struct AnswerGroup {
    std::string answer;
    double support = 0.0;
    double share = 0.0;
    std::vector<std::string> member_ids;
    std::vector<std::string> citations; // union, sorted, unique
    uint32_t verifier_passed = 0;
};

struct EnsembleDecision {
    uint32_t receipt_version = kEnsembleReceiptVersion;
    std::string execution_class = "classical-cpu-deterministic";

    EnsembleStatus status = EnsembleStatus::Ok;
    std::string reason = "OK";

    AggregationPolicy policy = AggregationPolicy::WeightedVote;
    uint64_t request_id = 0;
    bool query_influenced = true; // false for every control policy
    bool abstain = false;

    std::string selected_answer;
    std::vector<std::string> selected_member_ids;
    double selected_score = 0.0;
    double agreement = 0.0;
    double confidence = 0.0;

    uint32_t admitted_members = 0;
    uint32_t evaluated_candidates = 0; // eligible samples that formed a group

    std::vector<MemberOutcome> members;
    std::vector<AnswerGroup> groups;

    // Canonical SHA-256 digests (lowercase hex).
    std::string input_sha256;
    std::string config_sha256;
    std::string members_sha256;
    std::string decision_sha256;
};

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

EnsembleStatus validate_config(const EnsembleConfig & cfg,
                               std::string * reason = nullptr) noexcept;

EnsembleStatus validate_members(const std::vector<MemberSpec> & members,
                                std::string * reason = nullptr);

EnsembleStatus validate_request(const EnsembleRequest & request,
                                const std::vector<MemberSpec> & members,
                                std::string * reason = nullptr);

// Validates, admits members under the resource envelope, aggregates according
// to cfg.policy and fills a receipt. Returns out.status. On refusal the numeric
// and group fields are still populated for observability where available.
EnsembleStatus aggregate(const EnsembleRequest & request,
                         const std::vector<MemberSpec> & members,
                         const EnsembleConfig & cfg,
                         EnsembleDecision & out);

// Recomputes the canonical decision digest and compares it with the stored one.
// Returns false on any field mutation (tamper) or a malformed digest.
bool verify_receipt(const EnsembleDecision & decision);

// Canonical JSON with fixed key order, integer micro-units for doubles and
// escaped strings. Includes decision_sha256 (verify_receipt covers the body).
std::string canonical_receipt_json(const EnsembleDecision & decision);

} // namespace ensemble
} // namespace cyber_llama
