#pragma once

// -----------------------------------------------------------------------------
// cyber-llama deterministic scientific / invariant discovery engine prototype
// (R137). Clean-room, classical-CPU, standard-library-only C++17.
//
// Given a finite list of numeric (and optional symbolic) observations, this
// module runs a bounded, deterministic search over a small fixed grammar of
// invariants:
//
//   Constant          a_n = c
//   Arithmetic        a_n = a_0 + n*d
//   Geometric         a_n = a_0 * r^n
//   Polynomial2       a_n = a_0 + n*d1 + n(n-1)/2*d2
//   Periodic          a_n = a_{n-p}              (value AND symbol)
//   Parity            a_n == a_{n-q}  (mod 2)
//   LinearRecurrence  a_n = p*a_{n-1} + q*a_{n-2}
//
// Every candidate is fitted on a training prefix only and then validated on a
// held-out suffix. Outcomes are typed:
//
//   PROVEN_RESTRICTED  holds on every observed point of the finite domain.
//                      This is NEVER a proof over an infinite domain: the
//                      certificate carries scope "finite-observed-domain" and
//                      unbounded_claim == false.
//   MODEL              fits the training domain but was not validated
//                      (no held-out suffix).
//   REJECTED_FDR       fits, but fails the preregistered multiplicity /
//                      matched-control false-discovery guard.
//   REFUTED            a point contradicts it; a witness records
//                      (index, expected, actual).
//
// Absence is typed, never zeroed: NODATA:insufficient-data,
// NODATA:ambiguous, NODATA:tampered, NODATA:budget-exhausted,
// NODATA:no-invariant, and RED:all-candidates-refuted.
//
// Statistical guard: a hypothesis with k independent constraints over a value
// range of width W has null e-value W^k (matching k points by chance under a
// uniform null has probability W^-k). Bonferroni rejects unless W^k >= m/alpha
// with m the number of reported hypotheses. A permutation matched control
// (deterministic splitmix64 shuffle, seeded from seed ^ data hash) re-runs the
// same search on exchangeable data; any invariant family that fits under the
// null is demoted to REJECTED_FDR. e_value is saturated at 1e18 and p_ppm is
// p*1e6 as an integer (0 means p < 1e-6); both are exact integer encodings so
// the canonical receipt is byte-stable.
//
// Preregistration: seed, preregistration text, configuration and data are
// SHA-256 hashed into preregistration_hash; the whole result is emitted as
// canonical JSON sealed by SHA-256 (verify_receipt recomputes it).
//
// Explicitly: all mechanisms are classical CPU algorithms. No quantum
// algorithm, quantum speedup, or physical-spacetime claim is made.
//
// This is a prototype that intentionally touches no existing ABI, CMake or
// libllama wiring. Integration seams: native_reasoner (hypothesis / evidence
// nodes), the server tool loop (bounded discovery over observation logs), and
// cyber-harness receipts (SHA-sealed discovery certificates).
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace scientific_discovery {

inline constexpr uint32_t kScientificDiscoveryVersion = 1u;
inline constexpr uint32_t kHypothesisKindCount = 7u;
inline constexpr const char * kProducerId = "scientific_discovery";

// Documented hard caps. Config values above these fail closed.
inline constexpr uint32_t kMaxObservations = 4096u;
inline constexpr uint32_t kMaxNodes = 65536u;
inline constexpr uint32_t kMaxPeriod = 4096u;
inline constexpr uint32_t kMaxControlReplicates = 1024u;
inline constexpr uint64_t kMinAlphaPpm = 1u; // alpha >= 1e-6 for the ppm encoding

// Always "classical-cpu-deterministic" in this module.
const char * execution_class();

// Fail-closed status. Ok == 0, negative values are errors / typed absence.
enum class DiscoveryStatus : int32_t {
    Ok               = 0,
    InvalidArgument  = -1,
    InsufficientData = -2, // NODATA:insufficient-data
    Ambiguous        = -3, // NODATA:ambiguous
    Tampered         = -4, // NODATA:tampered
    BudgetExhausted  = -5, // NODATA:budget-exhausted
    NoInvariant      = -6, // NODATA:no-invariant
    Refuted          = -7, // RED:all-candidates-refuted
};

// Stable human-readable status ("OK", "NODATA:...", "RED:...", "ERROR:...").
const char * discovery_status_reason(DiscoveryStatus status);

// Invariant grammar. The order is the stable enumeration order.
enum class HypothesisKind : uint8_t {
    Constant         = 0,
    Arithmetic       = 1,
    Geometric        = 2,
    Polynomial2      = 3,
    Periodic         = 4,
    Parity           = 5,
    LinearRecurrence = 6,
};

const char * hypothesis_kind_name(HypothesisKind kind);

// Lower is simpler. Used for deterministic ordering and as the tie-break:
// Constant(0) < Arithmetic(1) = Geometric(1) < Periodic(2) = Polynomial2(2)
// < LinearRecurrence(3) < Parity(4).
uint32_t simplicity_rank(HypothesisKind kind);

enum class EvidenceStatus : uint8_t {
    Model            = 0, // MODEL
    ProvenRestricted = 1, // PROVEN_RESTRICTED (finite domain only)
    RejectedFdr      = 2, // REJECTED_FDR
    Refuted          = 3, // REFUTED
};

const char * evidence_status_name(EvidenceStatus status);

// One numeric observation with an optional symbolic label.
struct Observation {
    int64_t     value  = 0;
    std::string symbol;
};

struct Config {
    uint32_t    min_train          = 5;  // minimum training prefix
    uint32_t    holdout            = 2;  // held-out suffix; 0 means "unvalidated"
    uint32_t    max_period         = 6;  // periodic invariant period cap
    uint32_t    max_order          = 2;  // linear recurrence order cap (1 or 2)
    uint32_t    max_nodes          = 2048; // hypothesis evaluation cap
    double      alpha              = 0.05; // family-wise significance
    uint64_t    seed               = 0;
    std::string preregistration;          // preregistered statement (hashed)
    bool        matched_control    = true;
    uint32_t    control_replicates = 8;
    std::string expected_data_sha256;      // optional tamper check (not hashed)
};

struct Witness {
    uint32_t index    = 0;
    int64_t  expected = 0;
    int64_t  actual   = 0;
};

struct Hypothesis {
    HypothesisKind        kind            = HypothesisKind::Constant;
    std::vector<int64_t>  params;
    uint32_t              support         = 0; // matched constraint points
    uint32_t              free_parameters = 0;
    uint32_t              constraints     = 0; // max(0, support - free)
    uint64_t              e_value         = 1; // saturated W^constraints
    uint32_t              p_ppm           = 1000000; // p*1e6, integer
    EvidenceStatus        status          = EvidenceStatus::Model;
    std::vector<Witness>  witnesses;
    std::string           description;
};

// Finite-domain proof certificate. unbounded_claim is always false here.
struct Certificate {
    std::string          scope = "finite-observed-domain";
    std::vector<uint32_t> validated_indices;
    std::vector<uint32_t> refuted_indices;
    bool                 holds_on_domain = false;
    bool                 unbounded_claim = false;
    std::string          claim;
};

struct Control {
    bool     enabled          = false;
    uint32_t replicates       = 0;
    uint32_t false_discoveries = 0; // (replicate, family) full-domain fits
    uint32_t per_kind[kHypothesisKindCount] = {};
    bool     clean            = true;
};

struct Receipt {
    std::string canonical_json;
    std::string sha256;
};

struct Result {
    DiscoveryStatus        status = DiscoveryStatus::Ok;
    std::vector<Hypothesis> hypotheses; // deterministic order
    Certificate            certificate;
    Control                control;
    std::string            preregistration_hash;
    std::string            data_sha256;
    std::string            config_sha256;
    uint64_t               seed            = 0;
    uint32_t               nodes_evaluated = 0;
    uint32_t               node_budget     = 0;
    uint32_t               observations    = 0;
    uint32_t               train_size      = 0;
    uint32_t               holdout_size    = 0;
    int32_t                best            = -1; // index into hypotheses, or -1
    bool                   preregistered   = false;
    Receipt                receipt;
    std::vector<std::string> notes;
};

// Deterministic bounded discovery. Pure function of (observations, config):
// identical inputs always produce identical results and receipts.
Result discover(const std::vector<Observation> & observations, const Config & config);

// Recomputes SHA-256 over receipt.canonical_json and compares.
bool verify_receipt(const Receipt & receipt);

// Self-contained SHA-256 (hex, lowercase). Declared here so the receipt can be
// verified independently; the implementation lives in this module's TU.
std::string sha256_hex(std::string_view data);

} // namespace scientific_discovery
} // namespace cyber_llama
