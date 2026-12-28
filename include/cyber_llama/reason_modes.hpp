#pragma once

// -----------------------------------------------------------------------------
// cyber-llama clean-room deterministic non-deductive reasoning-mode engines
// (R248, prototype).
//
// Classic CPU-only, standard-library-only C++17 engines for modes that are
// deliberately NOT deductive proof search:
//
//   1. Abduction      bounded best explanations over a declared candidate pool,
//                     Horn forward closure, exclusion consistency, parsimony +
//                     prior/rule evidence ranking, typed underdetermination.
//   2. Counterfactual deterministic structural causal model with do() edge
//                     cutting, propagation, factual/counterfactual witnesses,
//                     cycle / unidentifiable-model detection.
//   3. Analogy        typed structure mapping between two finite graphs with
//                     explicit preserved/unmatched/conflict edges, candidate
//                     ranking and rejection when structural support is thin.
//   4. Defeasible     exceptions + preference overrides + typed unresolved
//                     conflict / oscillation detection over bounded rounds.
//   5. Temporal       half-open validity windows, event precedence and typed
//                     per-tick conflicts.
//
// Shared contract: every result carries a typed Status (OK / NODATA:... /
// RED:... / ERROR:...), an explicit finite-domain Certificate, a matched naive
// baseline Control, canonical JSON serialization and a SHA-256 sealed Receipt.
// Optional expected_input_sha256 provides a tamper guard; verify_*_result()
// re-serializes the result and re-checks the receipt.
//
// Honesty: all mechanisms are classical deterministic CPU algorithms. No
// quantum speedup, physical spacetime dimension, or general-intelligence claim
// is made. Synthetic unit tests exercise bounded prototypes, not open-domain
// reasoning competence.
//
// Integration seams: reason_core / native_reasoner can consume Certificate
// witnesses as evidence nodes; a server orchestrator can route observations /
// causal queries / analogy pairs / temporal claims into these pure functions
// and seal the returned Receipt through the harness receipt path. This module
// touches no ABI, CMake, llama/ggml or network/filesystem state.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace reason_modes {

inline constexpr uint32_t kReasonModesVersion = 1u;
inline constexpr const char * kReasonModesProducer = "reason_modes";

inline constexpr uint32_t kHardMaxAbductionAssumptions = 8u;
inline constexpr uint32_t kHardMaxAbductionSubsets = 65536u;
inline constexpr uint32_t kHardMaxAbductionExplanations = 1024u;
inline constexpr uint32_t kHardMaxAbductionDerivations = 100000u;
inline constexpr uint32_t kHardMaxCausalNodes = 256u;
inline constexpr uint32_t kHardMaxCausalMechanisms = 512u;
inline constexpr uint32_t kHardMaxCausalInputs = 16u;
inline constexpr uint32_t kHardMaxAnalogyNodes = 8u;
inline constexpr uint32_t kHardMaxAnalogyEdges = 64u;
inline constexpr uint32_t kHardMaxAnalogyCandidates = 256u;
inline constexpr uint32_t kHardMaxDefeasibleFacts = 256u;
inline constexpr uint32_t kHardMaxDefeasibleRules = 256u;
inline constexpr uint32_t kHardMaxDefeasibleRuleLits = 8u;
inline constexpr uint32_t kHardMaxDefeasibleRounds = 256u;
inline constexpr uint32_t kHardMaxTemporalClaims = 512u;
inline constexpr uint32_t kHardMaxTemporalEvents = 512u;
inline constexpr uint32_t kHardMaxTemporalTicks = 64u;

// Always "classical-cpu-deterministic".
const char * execution_class() noexcept;

// -----------------------------------------------------------------------------
// Shared typed results, provenance, witnesses, certificate, receipt, control
// -----------------------------------------------------------------------------

enum class Status : int32_t {
    Ok                 = 0,
    InvalidArgument    = -1, // ERROR:invalid-argument
    Underdetermined    = -2, // NODATA:underdetermined
    Inconsistent       = -3, // RED:inconsistent
    Unidentifiable     = -4, // NODATA:unidentifiable
    InsufficientEvidence = -5, // NODATA:insufficient-structural-evidence
    Tampered           = -6, // NODATA:tampered
    BudgetExhausted    = -7, // NODATA:budget-exhausted
    Conflict           = -8, // RED:unresolved-conflict
    NoExplanation      = -9, // NODATA:no-consistent-explanation
};

// Stable typed reason ("OK", "NODATA:...", "RED:...", "ERROR:...").
const char * status_reason(Status status) noexcept;

struct Provenance {
    std::string source;
    std::string anchor;
    std::string digest;
    bool empty() const noexcept {
        return source.empty() && anchor.empty() && digest.empty();
    }
};

struct Witness {
    std::string kind;
    std::string key;
    std::string value;
    std::string note;
};

struct Certificate {
    std::string mode;
    std::string scope;
    std::string claim;
    std::vector<std::string> steps;
    std::vector<Witness> witnesses;
    bool finite_domain_only = true;
    bool unbounded_claim = false;
};

struct Receipt {
    std::string canonical_json;
    std::string sha256;
};

struct Control {
    bool enabled = false;
    bool baseline_ran = false;
    bool baseline_agrees = false;
    bool baseline_would_accept = false;
    std::string baseline_name;
    std::string detail;
};

// Self-contained SHA-256, lowercase hex.
std::string sha256_hex(std::string_view data);

// Literal shared by defeasible and temporal modes.
struct Literal {
    std::string atom;
    bool negated = false;
};

std::string literal_key(const Literal & literal);

// Recomputes SHA-256 over receipt.canonical_json and compares.
bool verify_receipt(const Receipt & receipt);

// -----------------------------------------------------------------------------
// 1. Abduction
// -----------------------------------------------------------------------------

struct AbductionObservation {
    std::string atom;
    Provenance provenance;
};

struct Abducible {
    std::string atom;
    int64_t parsimony_cost = 1; // >= 0, lower is more parsimonious
    int32_t prior_ppm = 500000; // 0..1,000,000 prior evidence weight
    Provenance provenance;
};

struct AbductionRule {
    std::string id;
    std::vector<std::string> premises;
    std::string conclusion;
    int32_t strength_ppm = 1000000; // 0..1,000,000
    Provenance provenance;
};

struct AbductionExclusion {
    std::string a;
    std::string b;
    Provenance provenance;
};

struct AbductionProblem {
    std::vector<AbductionObservation> observations;
    std::vector<Abducible> abducibles;
    std::vector<AbductionRule> rules;
    std::vector<AbductionExclusion> exclusions;
    std::vector<std::string> known_facts;
};

struct AbductionConfig {
    uint32_t max_assumptions = 3;
    uint32_t max_explanations = 64;
    uint32_t max_search_nodes = 4096;
    uint32_t max_derivations = 1024;
    bool require_unique_best = true;
    bool matched_control = true;
    std::string expected_input_sha256; // optional tamper guard
};

struct AbductionExplanation {
    std::vector<std::string> assumptions; // sorted, unique
    std::vector<Provenance> assumption_provenance; // aligned with assumptions
    std::vector<std::string> closure;     // sorted
    std::vector<std::string> fired_rules; // sorted
    std::vector<Provenance> fired_rule_provenance; // aligned with fired_rules
    int64_t parsimony_cost = 0;
    uint32_t assumption_count = 0;
    int64_t prior_support_ppm = 0;
    int64_t rule_support_ppm = 0;
};

struct AbductionResult {
    Status status = Status::Ok;
    std::vector<AbductionExplanation> explanations; // ranked, truncated
    int32_t best = -1; // index into explanations when uniquely selected
    Certificate certificate;
    Control control;
    Receipt receipt;
    std::string input_sha256;
    uint32_t subsets_examined = 0;
    uint32_t consistent_candidates = 0;
    uint32_t rejected_inconsistent = 0;
    std::vector<std::string> notes;
};

AbductionResult abduce(const AbductionProblem & problem,
                       const AbductionConfig & config);

std::string canonical_abduction_result(const AbductionResult & result);
bool verify_abduction_result(const AbductionResult & result);

// -----------------------------------------------------------------------------
// 2. Counterfactual / intervention
// -----------------------------------------------------------------------------

enum class CausalOp : uint8_t {
    Constant = 0,
    Copy = 1,
    Sum = 2,
    Product = 3,
    Difference = 4,
    ThresholdGt = 5,
};

const char * causal_op_name(CausalOp op) noexcept;

struct CausalNode {
    std::string name;
    bool exogenous = false;
    int64_t value = 0; // used when exogenous
    Provenance provenance;
};

struct CausalMechanism {
    std::string target;
    CausalOp op = CausalOp::Constant;
    std::vector<std::string> inputs;
    int64_t constant = 0; // Constant value or ThresholdGt threshold
    Provenance provenance;
};

struct CausalModel {
    std::vector<CausalNode> nodes;
    std::vector<CausalMechanism> mechanisms;
};

struct Intervention {
    std::string variable;
    int64_t value = 0;
    Provenance provenance;
};

struct CausalValue {
    std::string variable;
    int64_t factual = 0;
    int64_t counterfactual = 0;
    Provenance provenance; // mechanism provenance for this node
};

struct CounterfactualConfig {
    bool matched_control = true;
    std::string expected_input_sha256;
};

struct CounterfactualResult {
    Status status = Status::Ok;
    std::vector<CausalValue> values; // sorted by variable
    std::vector<Witness> changes;    // kind == "change"
    uint32_t incoming_edges_removed = 0;
    Certificate certificate;
    Control control;
    Receipt receipt;
    std::string input_sha256;
    std::vector<std::string> notes;
};

CounterfactualResult evaluate_counterfactual(
    const CausalModel & model,
    const std::vector<Intervention> & interventions,
    const CounterfactualConfig & config);

std::string canonical_counterfactual_result(const CounterfactualResult & result);
bool verify_counterfactual_result(const CounterfactualResult & result);

// -----------------------------------------------------------------------------
// 3. Analogy / structure mapping
// -----------------------------------------------------------------------------

struct AnalogyNode {
    std::string id;
    std::string type;
    Provenance provenance;
};

struct AnalogyEdge {
    std::string from;
    std::string to;
    std::string relation;
    Provenance provenance;
};

struct AnalogyGraph {
    std::vector<AnalogyNode> nodes;
    std::vector<AnalogyEdge> edges;
};

struct MappingPair {
    std::string source;
    std::string target;
};

struct AnalogyMapping {
    std::vector<MappingPair> pairs; // sorted by source id
    int64_t similarity_ppm = 0;     // 0..1,000,000 over source-edge constraints
    uint32_t preserved_edges = 0;
    uint32_t unmatched_source_edges = 0;
    uint32_t relation_conflicts = 0;
    uint32_t unmatched_target_edges = 0;
    std::vector<Witness> conflicts; // relation/missing evidence witnesses
};

struct AnalogyConfig {
    uint32_t max_candidates = 16;
    uint32_t min_preserved_edges = 1;
    int64_t min_similarity_ppm = 500000;
    uint32_t max_relation_conflicts = 0;
    bool matched_control = true;
    std::string expected_input_sha256;
};

struct AnalogyResult {
    Status status = Status::Ok;
    std::vector<AnalogyMapping> candidates; // ranked, truncated
    int32_t best = -1; // index 0 when accepted, else -1
    uint32_t mappings_enumerated = 0;
    Certificate certificate;
    Control control;
    Receipt receipt;
    std::string input_sha256;
    std::vector<std::string> notes;
};

AnalogyResult evaluate_analogy(const AnalogyGraph & source,
                               const AnalogyGraph & target,
                               const AnalogyConfig & config);

std::string canonical_analogy_result(const AnalogyResult & result);
bool verify_analogy_result(const AnalogyResult & result);

// -----------------------------------------------------------------------------
// 4. Defeasible reasoning (exceptions + preference overrides)
// -----------------------------------------------------------------------------

struct DefeasibleFact {
    std::string id;
    Literal literal;
    int32_t priority = 0; // higher priority overrides lower
    Provenance provenance;
};

struct DefeasibleRule {
    std::string id;
    std::vector<Literal> premises;
    std::vector<Literal> exceptions; // any accepted exception suppresses rule
    Literal conclusion;
    int32_t priority = 0; // rule support priority
    Provenance provenance;
};

struct DefeasibleProblem {
    std::vector<DefeasibleFact> facts;
    std::vector<DefeasibleRule> rules;
};

struct DefeasibleConfig {
    uint32_t max_rounds = 32;
    bool matched_control = true;
    std::string expected_input_sha256;
};

struct DefeasibleConclusion {
    Literal literal;
    int32_t priority = 0;
    std::vector<std::string> support_ids; // facts + active rules
    std::vector<Provenance> support_provenance; // aligned with support_ids
};

struct DefeasibleResult {
    Status status = Status::Ok;
    std::vector<DefeasibleConclusion> accepted; // sorted by atom/literal
    std::vector<std::string> suppressed_rules;  // premise-active, exception-active
    Certificate certificate;
    Control control;
    Receipt receipt;
    std::string input_sha256;
    uint32_t rounds = 0;
    bool converged = false;
    std::vector<std::string> notes;
};

DefeasibleResult evaluate_defeasible(const DefeasibleProblem & problem,
                                     const DefeasibleConfig & config);

std::string canonical_defeasible_result(const DefeasibleResult & result);
bool verify_defeasible_result(const DefeasibleResult & result);

// -----------------------------------------------------------------------------
// 5. Temporal validity windows + event precedence
// -----------------------------------------------------------------------------

struct TemporalClaim {
    std::string id;
    Literal literal;
    int64_t valid_from = 0;
    int64_t valid_to = 0; // half-open [valid_from, valid_to), valid_from < valid_to
    int32_t priority = 0;
    Provenance provenance;
};

struct TemporalEvent {
    std::string id;
    Literal literal;
    int64_t timestamp = 0;
    int32_t priority = 0;
    Provenance provenance;
};

struct TemporalProblem {
    std::vector<TemporalClaim> claims;
    std::vector<TemporalEvent> events;
};

struct TemporalConfig {
    std::vector<int64_t> query_ticks; // non-empty, <= kHardMaxTemporalTicks
    bool matched_control = true;
    std::string expected_input_sha256;
};

struct TemporalSnapshot {
    int64_t tick = 0;
    Status status = Status::Ok;
    std::vector<DefeasibleConclusion> accepted;
    std::vector<Witness> conflicts;
    std::vector<Witness> overrides;
};

struct TemporalResult {
    Status status = Status::Ok;
    std::vector<TemporalSnapshot> snapshots; // sorted by tick, unique
    Certificate certificate;
    Control control;
    Receipt receipt;
    std::string input_sha256;
    std::vector<std::string> notes;
};

TemporalResult evaluate_temporal(const TemporalProblem & problem,
                                 const TemporalConfig & config);

std::string canonical_temporal_result(const TemporalResult & result);
bool verify_temporal_result(const TemporalResult & result);

} // namespace reason_modes
} // namespace cyber_llama
