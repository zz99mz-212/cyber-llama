#pragma once

// -----------------------------------------------------------------------------
// Deterministic answer/evidence attribution and faithfulness evaluator
// (cyber-llama, clean-room prototype, R208).
//
// Classical scalar CPU only: no GPU, network, filesystem, wall clock, random
// sampling, model weights or llama/ggml dependency. Every pass is a fixed
// number of deterministic arithmetic steps over sorted inputs, so the same
// logical input produces a bit-identical canonical receipt regardless of the
// order in which claims, evidence or citations were supplied.
//
// What it does
//   1. validates claims, evidence, citations, masking observations and config
//      (typed NODATA / RED on absence, malformed values, unmatched ids,
//      non-finite numbers and content-hash tamper);
//   2. tokenises claim and evidence text deterministically (ASCII fold,
//      contraction expansion, stop-word removal, negation parity);
//   3. scores every claim/evidence pair: lexical coverage, polarity mismatch,
//      support / contradiction / neutral relation and reliability-weighted
//      strength;
//   4. classifies each claim as Supported, Contradicted or Unattributed using
//      only the evidence it actually cites, while recording support that exists
//      elsewhere (a missing citation is not silently credited);
//   5. computes citation precision / recall / coverage, faithfulness fraction,
//      support / contradiction / unattributed fractions, ambiguity-weighted
//      uncertainty and a mean signed margin;
//   6. estimates per-evidence influence with a leave-one-evidence-out proxy,
//      overridden by caller-supplied counterfactual / masking score deltas;
//   7. runs matched controls: deterministic random re-citation and a
//      no-citation control;
//   8. emits a canonical JSON payload sealed with SHA-256 and a verifier that
//      rejects any tamper.
//
// Typed status
//   Ok       -> "OBSERVED"
//   NoData   -> "NODATA:<reason>"   (absence: no claims, no evidence, ...)
//   Rejected -> "RED:<reason>"      (malformed, unmatched, non-finite, tamper)
//
// The lexical relation is a conservative deterministic heuristic, not an NLI
// model: support requires that the claim's content tokens are covered by the
// evidence and that negation parity agrees. Test fixtures are SYNTHETIC; a
// green unit test is not a live-model faithfulness claim and this module is not
// a production call path by itself. No quantum algorithm or quantum speedup is
// claimed or modelled.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace attribution {

inline constexpr uint32_t kReceiptVersion = 1u;
inline constexpr std::size_t kMaxClaims = 1024u;
inline constexpr std::size_t kMaxEvidence = 1024u;
inline constexpr std::size_t kMaxMasks = 4096u;
inline constexpr const char * kReceiptSchema =
    "cyber-llama.attribution.receipt";

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * execution_class() noexcept;
// Human/audit label with the explicit no-quantum scope statement.
const char * scope_note() noexcept;

enum class Status : int32_t {
    Ok = 0,
    NoData = 1,
    Rejected = 2,
};

const char * status_name(Status status) noexcept;
// "OBSERVED" | "NODATA:<reason>" | "RED:<reason>".
std::string status_token(Status status, const std::string & reason);

// FIPS 180-4 SHA-256, lowercase hex. Deterministic, self-contained.
std::string sha256_hex(std::string_view data);
bool is_sha256_hex(std::string_view hex) noexcept;

// -----------------------------------------------------------------------------
// Inputs
// -----------------------------------------------------------------------------

enum class EvidenceKind : uint8_t {
    Retrieved = 0,  // retrieval / citation source
    Parametric = 1, // model parameters (provenance is a label, not a URL)
    Tool = 2,       // tool or executor output
    Memory = 3,     // episodic / session memory
};
const char * evidence_kind_name(EvidenceKind kind) noexcept;

// Provenance is mandatory for every evidence item: a URI for retrieved/tool
// sources or a stable label such as "parametric:model-weights". `content_sha256`
// is optional; when non-empty it must equal sha256_hex(text) or the pass is
// rejected as tampered. `reliability` must be finite and in [0,1].
struct Evidence {
    std::string id;
    std::string provenance;
    EvidenceKind kind = EvidenceKind::Retrieved;
    std::string text;
    double reliability = 1.0;
    std::string content_sha256;
};

// A claim/span of the answer. `citations` are evidence ids; duplicates inside a
// claim are rejected. `span` is optional free-form span text kept for callers
// and echoed in the receipt.
struct Claim {
    std::string id;
    std::string text;
    std::vector<std::string> citations;
    std::string span;
};

// Optional counterfactual observation: score with the evidence present versus
// the score with that evidence masked out. Both must be finite. The influence
// delta is baseline_score - masked_score (positive = evidence helped).
struct MaskObservation {
    std::string evidence_id;
    double baseline_score = std::numeric_limits<double>::quiet_NaN();
    double masked_score = std::numeric_limits<double>::quiet_NaN();
};

struct Config {
    // Fraction of claim content tokens that must appear in the evidence before
    // it can support the claim. 1.0 = conservative full containment.
    double support_threshold = 1.0;
    // Minimum coverage for a polarity-mismatched pair to count as contradiction.
    double conflict_threshold = 0.5;
    // Seed for the deterministic random-re-citation control.
    uint64_t control_seed = 0x9E3779B97F4A7C15ULL;
    std::size_t max_claims = kMaxClaims;
    std::size_t max_evidence = kMaxEvidence;
    std::size_t max_masks = kMaxMasks;
    bool verify_content_hash = true;
    bool run_controls = true;
};

// -----------------------------------------------------------------------------
// Outputs
// -----------------------------------------------------------------------------

enum class Relation : uint8_t {
    Support = 0,
    Contradict = 1,
    Neutral = 2,
};
const char * relation_name(Relation relation) noexcept;

enum class ClaimClass : uint8_t {
    Supported = 0,
    Contradicted = 1,
    Unattributed = 2,
};
const char * claim_class_name(ClaimClass cls) noexcept;

struct PairAttribution {
    std::string claim_id;
    std::string evidence_id;
    Relation relation = Relation::Neutral;
    double coverage = 0.0;
    double strength = 0.0;
    bool cited = false;
    bool polarity_mismatch = false;
};

struct ClaimAttribution {
    std::string claim_id;
    ClaimClass cls = ClaimClass::Unattributed;
    bool cited = false;
    bool has_supporting_evidence = false;
    bool has_contradicting_evidence = false;
    // Support exists somewhere but the claim does not cite any of it.
    bool missing_citation = false;
    // Both supporting and contradicting evidence exist (cited or not).
    bool conflict = false;
    std::vector<std::string> supporting_evidence;     // all, sorted unique
    std::vector<std::string> contradicting_evidence;  // all, sorted unique
    std::vector<std::string> cited_supporting_evidence;
    double best_support = 0.0;
    double best_contradiction = 0.0;
    double best_cited_support = 0.0;
    double best_cited_contradiction = 0.0;
    // best_support - best_contradiction over every evidence item.
    double margin = 0.0;
};

struct Influence {
    std::string evidence_id;
    // Observed (masking) delta when supplied, otherwise the leave-one-out proxy
    // (drop in best cited support when this evidence is removed).
    double delta = 0.0;
    bool observed = false;
};

struct Metrics {
    double citation_precision = std::numeric_limits<double>::quiet_NaN();
    double citation_recall = std::numeric_limits<double>::quiet_NaN();
    double citation_coverage = std::numeric_limits<double>::quiet_NaN();
    double faithfulness_fraction = std::numeric_limits<double>::quiet_NaN();
    double support_fraction = std::numeric_limits<double>::quiet_NaN();
    double contradiction_fraction = std::numeric_limits<double>::quiet_NaN();
    double unattributed_fraction = std::numeric_limits<double>::quiet_NaN();
    // Mean of (1 - |margin|): 0 = every claim is decided, 1 = fully ambiguous.
    double uncertainty = std::numeric_limits<double>::quiet_NaN();
    double mean_margin = std::numeric_limits<double>::quiet_NaN();
    uint32_t claims = 0;
    uint32_t supported = 0;
    uint32_t contradicted = 0;
    uint32_t unattributed = 0;
    uint32_t cited_claims = 0;
    uint32_t citations = 0;
    // A citation is precise when the cited evidence supports its claim.
    uint32_t precise_citations = 0;
    uint32_t missing_citation_claims = 0;
    // Unattributed claims with no supporting evidence anywhere.
    uint32_t hallucinated_claims = 0;
    uint32_t conflicts = 0;
};

struct ControlReport {
    // Deterministic permutation of citation slots among claims, preserving
    // each claim's citation count (an identity draw is rotated so the control
    // stays non-trivial).
    Metrics random_citation;
    Metrics no_citation;      // every citation removed
    // baseline faithfulness minus random-control faithfulness.
    double faithfulness_delta = std::numeric_limits<double>::quiet_NaN();
};

struct Receipt {
    uint32_t version = kReceiptVersion;
    // Canonical JSON payload (stable key order, %.17g numbers, sorted arrays).
    // The digest itself is not part of the payload.
    std::string canonical_json;
    std::string sha256;  // 64 lowercase hex chars when sealed
};

struct Report {
    Status status = Status::NoData;
    std::string reason;
    Config config;
    Metrics metrics;
    std::vector<ClaimAttribution> claims;  // sorted by claim id
    // Cited pairs plus each claim's best supporting/contradicting pair, sorted
    // by (claim_id, evidence_id) and de-duplicated.
    std::vector<PairAttribution> pairs;
    std::vector<Influence> influence;  // sorted by evidence id
    ControlReport controls;
    Receipt receipt;
};

// Evaluate attribution / faithfulness. Never throws for malformed input: the
// returned Report carries a typed status and reason, and its receipt is still
// sealed over the (empty) result. Inputs are copied and sorted by id.
Report evaluate(const std::vector<Claim> & claims,
                const std::vector<Evidence> & evidence,
                const std::vector<MaskObservation> & masks = {},
                const Config & config = {});

// Recomputes SHA-256 over receipt.canonical_json and checks the schema marker,
// the digest shape and equality. Any edit to the payload or digest fails.
bool verify_receipt(const Receipt & receipt) noexcept;

}  // namespace attribution
}  // namespace cyber_llama
