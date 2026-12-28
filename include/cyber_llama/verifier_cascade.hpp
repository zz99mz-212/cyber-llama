#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic verifier / judge cascade (R152 prototype).
//
// Purely CLASSICAL CPU, deterministic scalar control logic. There is no
// quantum algorithm, no quantum speedup claim, no randomness, no wall clock,
// no filesystem/network access and no llama/ggml dependency. Callers supply a
// candidate artifact plus per-verifier observations; this module owns the
// cascade policy, independence gates, error-budget accounting and receipt.
//
// Pipeline:
//   1. validate policy, candidate, verifier descriptors and observations;
//   2. producer/judge independence gate (producer != judge and producer !=
//      prefilter; judge class >= policy minimum; judge code != prefilter code);
//   3. per-verifier calibration gate using Clopper-Pearson one-sided lower
//      bounds with a Bonferroni split of policy.family_alpha across active
//      verifiers, plus per-verifier detection/specificity/calibration
//      thresholds;
//   4. false-alarm union-bound gate (sum of CP upper false-alarm bounds must
//      fit policy.max_false_alarm_budget) and dependence-penalized effective
//      miss gate (must fit policy.miss_budget);
//   5. cheap prefilter stage: any Fail -> typed RED immediately (expensive
//      judge is not invoked); missing/error evidence -> typed NODATA;
//      abstain/ambiguous prefilter -> escalate to independent judge;
//   6. expensive independent judge stage (if configured): Fail -> RED,
//      clear Pass -> OK, abstain/ambiguous -> typed ABSTAIN or ESCALATE;
//   7. canonical JSON + SHA-256 receipt over every decision, including typed
//      failures, plus tamper verification.
//
// Per-verifier score threshold semantics: an observation score in [0,1] is
// compared against VerifierDescriptor::pass_threshold. Scores inside
// policy.ambiguity_margin of the threshold are typed Ambiguous (never coerced
// to Pass or Fail). Missing observations are typed absence, never zero.
//
// Synthetic test data is labelled synthetic; a green unit test is not a live
// model accuracy claim and not evidence of a production call path.
// -----------------------------------------------------------------------------

#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace verifier_cascade {

inline constexpr uint32_t kReceiptVersion = 1u;
inline constexpr uint32_t kMaxCalibrationTrials = 10000000u;

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * verifier_cascade_execution_class() noexcept;
// Human/audit claim with explicit classical-CPU/no-quantum scope statement.
const char * verifier_cascade_claim() noexcept;

// Self-contained SHA-256 (FIPS 180-4), lowercase 64-character hex digest.
std::string sha256_hex(std::string_view data);
std::string sha256_hex(const void * data, size_t len);
bool is_sha256_hex(std::string_view hex) noexcept;

// Clopper-Pearson one-sided bounds for a binomial proportion. `alpha` is the
// one-sided error (e.g. 0.025 -> 97.5% one-sided confidence). Returns NaN on
// invalid alpha or successes > trials. `lower <= k/n <= upper` for valid n>0.
double clopper_pearson_lower(uint32_t successes, uint32_t trials, double alpha);
double clopper_pearson_upper(uint32_t successes, uint32_t trials, double alpha);

enum class IndependenceClass : uint8_t {
    Correlated = 0,     // shares model/pipeline with producer or sibling
    SharedPipeline = 1, // separate component, same operating pipeline
    Independent = 2,    // independent implementation / owner
    ExternalOracle = 3, // external deterministic oracle / ground-truth check
};

const char * independence_class_name(IndependenceClass cls) noexcept;
bool independence_class_valid(IndependenceClass cls) noexcept;
// 0..3 for valid classes, 255 for invalid.
uint8_t independence_rank(IndependenceClass cls) noexcept;
// Base effective-independence weight used for cascade miss accounting.
double independence_weight(IndependenceClass cls) noexcept;

struct Calibration {
    uint32_t positive_trials = 0;
    uint32_t detected_positives = 0;
    uint32_t negative_trials = 0;
    uint32_t true_negatives = 0;
};

struct VerifierDescriptor {
    std::string id;
    std::string plane;      // e.g. "syntax", "semantic", "retrieval", "math"
    std::string code_sha256; // SHA-256 of verifier code/recipe (64 lowercase hex)
    std::string owner_id;   // producer/owner of this verifier (independence gate)
    IndependenceClass independence = IndependenceClass::Correlated;
    double cost = 0.0;          // finite, >= 0; budget units
    double detection = 0.0;     // sensitivity P(Fail | defective), in (0,1]
    double specificity = 0.0;   // P(Pass | clean), in (0,1]
    double pass_threshold = 0.5; // per-verifier score threshold, in [0,1]
    Calibration calibration{};
};

enum class ObservationStatus : uint8_t {
    Scored = 0,
    Abstain = 1, // verifier explicitly abstained
    Missing = 2, // verifier produced no evidence
    Error = 3,   // verifier errored / unavailable
    Tamper = 4,  // observation carries an integrity failure
};

const char * observation_status_name(ObservationStatus status) noexcept;
bool observation_status_valid(ObservationStatus status) noexcept;

struct Observation {
    std::string verifier_id;
    std::string candidate_sha256; // must bind to candidate content hash
    std::string code_sha256;      // must bind to descriptor code hash
    ObservationStatus status = ObservationStatus::Missing;
    double score = std::numeric_limits<double>::quiet_NaN(); // finite [0,1] if Scored
};

struct Candidate {
    std::string producer_id;
    std::string artifact_id;
    std::string content;
};

enum class ErrorControl : uint8_t {
    ClopperPearsonBonferroni = 0,
};

const char * error_control_name(ErrorControl control) noexcept;

struct CascadePolicy {
    // If prefilter_ids is empty and judge_id is non-empty, the cascade is a
    // single-stage judge (single-verifier control). If judge_id is empty and
    // require_independent_judge is false, only prefilters run.
    std::vector<std::string> prefilter_ids;
    std::string judge_id;
    bool require_independent_judge = true;
    IndependenceClass min_judge_independence = IndependenceClass::Independent;

    // Per-verifier calibration/quality thresholds (evaluated on conservative
    // CP lower bounds, not nominal point estimates).
    uint32_t min_calibration_trials = 64;
    double min_detection = 0.70;
    double min_specificity = 0.85;

    // Ambiguity band around each verifier's pass_threshold: |score - threshold|
    // < ambiguity_margin is typed Ambiguous. Zero disables the band.
    double ambiguity_margin = 0.0;

    // Fixed-sample error control: per-verifier alpha = family_alpha / active.
    double family_alpha = 0.05;
    double max_false_alarm_budget = 0.10; // union bound on clean false alarm
    double miss_budget = 0.25;            // bound on dependence-penalized miss
    double dependency_penalty = 0.75;     // weight multiplier per correlated peer
    double max_total_cost = 10.0;         // sum of invoked descriptor costs
    ErrorControl error_control = ErrorControl::ClopperPearsonBonferroni;

    // When true, verifier abstain/ambiguity yields Status::Escalate instead of
    // Status::Abstain. Missing/error evidence remains typed NODATA either way.
    bool escalate_on_abstain = false;
};

enum class Status : int32_t {
    Ok = 0,       // verified
    Red = 1,      // planted/observed defect detected (typed RED)
    Abstain = 2,  // insufficient/ambiguous evidence, withheld (typed ABSTAIN)
    Escalate = 3, // withheld and escalated for human/stronger review
    NoData = -1,  // typed absence / invalid or insufficient calibration
    Tamper = -2,  // independence/integrity/gate violation
};

const char * status_name(Status status) noexcept;
const char * status_token(Status status) noexcept; // OK/RED/ABSTAIN/ESCALATE/NODATA/TAMPER
bool status_is_verified(Status status) noexcept;
bool status_is_red(Status status) noexcept;
bool status_is_abstain(Status status) noexcept;
bool status_is_escalate(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;
bool status_is_tamper(Status status) noexcept;

enum class Verdict : uint8_t {
    Pass = 0,
    Fail = 1,
    Abstain = 2,
    Ambiguous = 3,
    Missing = 4,
    Error = 5,
    Tamper = 6,
    NotInvoked = 7,
};

const char * verdict_name(Verdict verdict) noexcept;
bool verdict_valid(Verdict verdict) noexcept;

struct VerifierReceipt {
    std::string verifier_id;
    std::string plane;
    std::string code_sha256;
    std::string owner_id;
    IndependenceClass independence = IndependenceClass::Correlated;
    double cost = 0.0;
    double detection = 0.0;
    double specificity = 0.0;
    double pass_threshold = 0.0;
    uint32_t positive_trials = 0;
    uint32_t detected_positives = 0;
    uint32_t negative_trials = 0;
    uint32_t true_negatives = 0;
    double per_verifier_alpha = 0.0;

    // Conservative calibration bounds at per_verifier_alpha.
    double detection_lower = std::numeric_limits<double>::quiet_NaN();
    double specificity_lower = std::numeric_limits<double>::quiet_NaN();
    double specificity_upper = std::numeric_limits<double>::quiet_NaN();
    double false_alarm_upper = std::numeric_limits<double>::quiet_NaN();

    double score = std::numeric_limits<double>::quiet_NaN();
    bool invoked = false;
    bool calibrated = false;
    bool independent_of_producer = false;
    Verdict verdict = Verdict::NotInvoked;
};

struct DecisionReceipt {
    uint32_t version = kReceiptVersion;
    Status status = Status::NoData;
    // Stable token such as "OK:verified-judge", "RED:defect-detected-judge",
    // "ABSTAIN:ambiguous-judge", "ESCALATE:ambiguous-judge",
    // "NODATA:calibration-insufficient", "TAMPER:producer-is-judge".
    std::string reason;
    // Optional verifier/field detail (deterministic string).
    std::string detail;

    std::string producer_id;
    std::string artifact_id;
    std::string candidate_sha256;
    std::string judge_id;

    bool require_independent_judge = false;
    bool judge_invoked = false;
    bool independent_judge_gate_passed = false;
    uint32_t active_verifier_count = 0;

    ErrorControl error_control = ErrorControl::ClopperPearsonBonferroni;
    double family_alpha = 0.0;
    double per_verifier_alpha = 0.0;
    double min_detection = 0.0;
    double min_specificity = 0.0;
    double ambiguity_margin = 0.0;
    double max_false_alarm_budget = 0.0;
    double false_alarm_upper_bound = std::numeric_limits<double>::quiet_NaN();
    double miss_budget = 0.0;
    double effective_miss = std::numeric_limits<double>::quiet_NaN();
    double effective_detection = std::numeric_limits<double>::quiet_NaN();
    double dependency_penalty = 0.0;
    double max_total_cost = 0.0;
    double total_cost = 0.0;

    // Deterministic order: prefilters sorted by (cost, id), then judge.
    std::vector<VerifierReceipt> verifiers;

    std::string receipt_sha256;
};

// Validation helpers. `detail` receives a deterministic failure token when
// non-null and invalid.
bool verifier_descriptor_valid(const VerifierDescriptor & descriptor,
                               std::string * detail = nullptr) noexcept;
bool cascade_policy_valid(const CascadePolicy & policy,
                          std::string * detail = nullptr) noexcept;
bool observation_valid(const Observation & observation,
                       std::string * detail = nullptr) noexcept;

// Deterministic cascade evaluation. Always returns a sealed SHA-256 receipt,
// including typed RED/NODATA/TAMPER/ABSTAIN/ESCALATE refusals.
DecisionReceipt evaluate_cascade(const std::vector<VerifierDescriptor> & descriptors,
                                 const CascadePolicy & policy,
                                 const Candidate & candidate,
                                 const std::vector<Observation> & observations);

// Canonical JSON over every receipt field except receipt_sha256, and its
// lowercase SHA-256 hex digest. Deterministic across runs/platforms.
std::string receipt_canonical_json(const DecisionReceipt & receipt);
std::string receipt_sha256(const DecisionReceipt & receipt);
bool verify_receipt_sha256(const DecisionReceipt & receipt);

} // namespace verifier_cascade
} // namespace cyber_llama
