#pragma once

// -----------------------------------------------------------------------------
// cyber-llama deterministic self-consistency / consensus decoding prototype
// (clean-room, R156).
//
// This is a standalone, model-agnostic C++17 prototype. It consumes a bounded
// list of already-generated candidate responses (synthetic or caller-supplied)
// and produces one typed consensus result plus a canonical SHA-256 receipt.
//
// Properties enforced by this module:
//   * normalized answer extraction (explicit "Answer:" / "Final answer:" /
//     "Final:" / "Result:" lines, else last non-empty line; lowercase, trimmed,
//     collapsed whitespace, canonical decimal numbers);
//   * deterministic answer clustering and voting: majority (one vote per
//     accepted sample), sample-weighted, and independent-verifier-weighted
//     (verifier_id must differ from producer_id);
//   * evidence / citation normalization and agreement reporting;
//   * near-duplicate sample dedup and an explicit diversity penalty so repeated
//     or near-identical samples cannot silently overcount;
//   * ambiguity handling: exact/epsilon ties abstain, optional agreement,
//     margin and calibrated-confidence floors abstain, all with typed tokens;
//   * fail-closed typed NODATA on empty/invalid/nonfinite/out-of-range inputs,
//     missing or non-independent verifiers, missing required evidence and
//     budget exhaustion;
//   * bounded sample/token/cost budget tracking with deterministic early stop;
//   * internal confidence heuristic plus optional bounded logistic calibration;
//   * deterministic seed-dependent cluster tie-break ordering, canonical JSON
//     and SHA-256 receipt binding both input and output;
//   * a matched single-sample / greedy control (`run_single_sample_greedy`)
//     using the same extraction, validation, budget and receipt machinery.
//
// There is NO randomness, wall clock, filesystem, network, llama/ggml header,
// GPU or external library dependency. All arithmetic is classical scalar CPU
// logic. No quantum, plasma, physical-spacetime or live-model accuracy claim
// is made. Test fixtures in the accompanying unit test are SYNTHETIC.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace self_consistency {

inline constexpr uint32_t kSchemaVersion = 1u;
inline constexpr uint32_t kHardMaxCandidates = 256u;
inline constexpr size_t kHardMaxRawBytes = 8192u;
inline constexpr size_t kMaxAnswerBytes = 256u;
inline constexpr size_t kMaxIdBytes = 128u;
inline constexpr size_t kMaxCitationBytes = 512u;
inline constexpr size_t kHardMaxCitationsPerCandidate = 32u;

// "classical-cpu-deterministic" (explicitly contains no quantum claim).
const char * execution_class() noexcept;
// Audit note stating the synthetic/prototype scope and classical-only claim.
const char * scope_note() noexcept;

// ---------------------------------------------------------------------------
// Status / typed tokens
// ---------------------------------------------------------------------------

enum class Status : int32_t {
    Ok = 0,
    AbstainTie = 1,
    AbstainLowAgreement = 2,
    AbstainLowMargin = 3,
    AbstainLowConfidence = 4,
    NoDataEmptyCandidates = -1,
    NoDataInvalidConfig = -2,
    NoDataNonFinite = -3,
    NoDataOutOfRange = -4,
    NoDataNoValidAnswers = -5,
    NoDataBudgetExhausted = -6,
    NoDataVerifierAbsent = -7,
    NoDataVerifierNotIndependent = -8,
    NoDataEvidenceAbsent = -9,
};

const char * status_name(Status status) noexcept;
// Stable token: "OK", "ABSTAIN:<reason>" or "NODATA:<reason>".
const char * status_token(Status status) noexcept;
bool status_is_ok(Status status) noexcept;
bool status_is_abstain(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;

enum class VotingMode : int32_t {
    Majority = 0,        // one unit vote per accepted sample
    Weighted = 1,        // sample_weight vote per accepted sample
    VerifierWeighted = 2 // sample_weight reweighted by independent verifier
};

const char * voting_mode_name(VotingMode mode) noexcept;

// ---------------------------------------------------------------------------
// Input schema
// ---------------------------------------------------------------------------

struct Candidate {
    // Raw generated response text. Answer is extracted from this field.
    std::string raw_text;
    // Optional stable sample identity. Non-empty duplicates are deduplicated.
    std::string sample_id;
    // Optional producer / verifier plane identities. A verifier only counts
    // when present, independent (verifier_id != producer_id) and non-empty.
    std::string producer_id = "model";
    std::string verifier_id;
    bool verifier_present = false;
    double verifier_score = 0.0; // finite, [0,1] when present
    double sample_weight = 1.0;  // finite, > 0, <= 1e6
    std::vector<std::string> citations; // normalized, sorted, deduplicated
    uint32_t tokens = 0u;
    double cost = 0.0; // finite, >= 0
};

struct Budget {
    uint32_t max_samples = 64u; // >= 1, <= kHardMaxCandidates
    uint32_t max_tokens = 0u;   // 0 = unlimited
    double max_cost = 0.0;      // 0 = unlimited; must be finite >= 0
    // Early stop once enough accepted samples agree.
    bool early_stop = false;
    uint32_t early_stop_min_samples = 3u;
    double early_stop_agreement = 0.8; // [0,1]
    double early_stop_margin = 0.1;    // [0,1]
};

struct CalibrationConfig {
    bool enabled = false;
    // z = slope * (raw_confidence - 0.5) + bias; p = sigmoid(z)
    double slope = 1.0; // finite > 0
    double bias = 0.0;  // finite
};

struct Config {
    VotingMode mode = VotingMode::Majority;
    uint64_t seed = 0u;
    double tie_epsilon = 1.0e-9; // finite, >= 0
    double min_agreement = 0.0;  // finite, [0,1]; 0 disables
    double min_margin = 0.0;     // finite, [0,1]; 0 disables
    double min_confidence = 0.0; // finite, [0,1]; 0 disables
    bool require_independent_verifier = true;
    bool require_evidence = false;
    // VerifierWeighted: factor = max(floor, 1 + gain * (score - 0.5)).
    double verifier_gain = 2.0;        // finite, >= 0, <= 100
    double verifier_floor_factor = 0.05; // finite, in (0,1]
    // Near-duplicate dedup: same answer + same citations + raw token Jaccard
    // similarity >= dedup_similarity. 1.0 = exact normalized raw token set.
    double dedup_similarity = 0.90;      // finite, in (0,1]
    double duplicate_weight_factor = 0.0; // finite, [0,1]; 0 = drop duplicate
    uint32_t max_candidates = 64u;       // >= 1, <= kHardMaxCandidates
    Budget budget;
    CalibrationConfig calibration;
};

struct Input {
    Config config;
    std::vector<Candidate> candidates;
};

// ---------------------------------------------------------------------------
// Normalization / extraction / helpers
// ---------------------------------------------------------------------------

struct Extraction {
    bool ok = false;
    std::string key;     // canonical normalized answer key
    std::string display; // collapsed-whitespace extracted answer (case kept)
    std::string reason;  // "OK:extracted" or "NODATA:<reason>"
};

// Extract the answer line from a raw response and normalize it.
Extraction extract_answer(std::string_view raw_text);

// Normalize an answer fragment to its canonical key (same rules as extraction).
// Returns empty string if the fragment is empty after normalization.
std::string normalize_answer(std::string_view raw_answer);

// Normalize one citation/evidence identifier: lowercase, trimmed, collapsed
// whitespace, trailing slash removed. Empty input -> empty string.
std::string normalize_citation(std::string_view raw_citation);

// Lowercase 64-character SHA-256 hex digest (self-contained FIPS 180-4).
std::string sha256_hex(std::string_view data);

// Bounded logistic calibration of a raw [0,1] confidence. Non-finite input
// returns 0.0; disabled calibration returns the clamped raw score.
double calibrate_confidence(double raw_confidence,
                            const CalibrationConfig & calibration);

// Canonical SHA-256 of the full input (config + candidates) bound to the given
// control kind ("consensus" or "single-sample-greedy").
std::string compute_input_sha256(const Input & input,
                                 std::string_view control = "consensus");

// ---------------------------------------------------------------------------
// Receipt
// ---------------------------------------------------------------------------

struct Cluster {
    std::string answer_key;
    std::string display_answer;
    double vote_weight = 0.0;
    double share = 0.0; // vote_weight / total_weight
    uint32_t raw_members = 0u;
    double citation_agreement = 0.0; // weighted mean Jaccard to consensus set
    bool has_citations = false;
    std::vector<std::string> citations; // consensus citations, sorted unique
    double mean_verifier_score = 0.0;
    uint32_t first_index = 0u;
    std::string tie_rank; // deterministic seed/key tie-break rank
};

struct Receipt {
    uint32_t schema_version = kSchemaVersion;
    bool synthetic = true;
    std::string execution_class = "classical-cpu-deterministic";
    std::string control = "consensus"; // or "single-sample-greedy"
    VotingMode mode = VotingMode::Majority;
    uint64_t seed = 0u;
    Status status = Status::NoDataEmptyCandidates;
    std::string reason = "NODATA:empty-candidates";
    bool has_answer = false;
    std::string answer;         // canonical normalized answer key when Ok
    std::string display_answer; // deterministic representative display text
    double winner_weight = 0.0;
    double total_weight = 0.0;
    double agreement = 0.0;
    double margin = 0.0;
    double raw_confidence = 0.0;
    double confidence = 0.0;
    bool confidence_calibrated = false;
    double citation_agreement = 0.0;
    bool has_citations = false;
    std::vector<std::string> citations;
    uint32_t considered = 0u;
    uint32_t evaluated = 0u;
    uint32_t accepted = 0u;
    uint32_t invalid = 0u;
    uint32_t duplicates_dropped = 0u;
    uint32_t duplicates_penalized = 0u;
    uint32_t non_independent_verifiers_ignored = 0u;
    uint32_t verifier_used_count = 0u;
    bool budget_stopped = false;
    bool early_stopped = false;
    std::string stop_reason = "NODATA:not-run";
    uint32_t tokens_used = 0u;
    double cost_used = 0.0;
    std::vector<Cluster> clusters;
    std::string input_sha256;
    std::string receipt_sha256;
};

// Run consensus decoding. Never throws for caller-controlled content; all
// malformed input is rejected fail-closed with a typed status/reason.
Receipt decode(const Input & input);

// Matched single-sample / greedy control: same extraction, validation, budget,
// confidence and receipt binding, but takes the first valid sample (no voting,
// no consensus, no dedup overcount repair).
Receipt run_single_sample_greedy(const Input & input);

// Canonical JSON preimage of the receipt (all fields except receipt_sha256).
std::string canonical_receipt_json(const Receipt & receipt);

// SHA-256 of canonical_receipt_json(receipt).
std::string compute_receipt_sha256(const Receipt & receipt);

// Verify receipt internal digest and status/answer consistency.
bool verify_receipt(const Receipt & receipt, std::string * error = nullptr);

// Verify both the receipt digest and that the receipt's input_sha256 matches
// the supplied input (recomputed for receipt.control).
bool verify_receipt(const Receipt & receipt, const Input & input,
                    std::string * error = nullptr);

} // namespace self_consistency
} // namespace cyber_llama
