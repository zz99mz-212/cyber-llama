#pragma once

// -----------------------------------------------------------------------------
// Deterministic diverse context/evidence selector (clean-room prototype, R194).
//
// Dependency-free C++17 selector for local inference contexts. It chooses a
// subset of evidence candidates under a hard token budget and an item budget
// while maximizing a diversity-aware objective:
//
//   marginal_gain(c | S) = relevance_weight   * relevance(c)
//                        + coverage_weight    * facility_location_gain(c, S)
//                        + importance_weight  * importance(c)
//                        + freshness_weight   * freshness(c)
//                        - redundancy_penalty * max_cosine(c, S)
//                        - source_penalty     * selected_count(source(c))
//                        - date_penalty       * selected_count(bucket(c))
//                        - conflict_penalty   * conflicts(c, S)
//
// facility_location_gain is the submodular coverage gain of c's sparse
// embedding support over the support already covered by S. The greedy loop is
// exact (linear scan) or lazy (upper-bound heap with stale-entry rejection);
// both produce the same ordering because every term is monotone non-increasing
// as S grows.
//
// Guarantees:
//   - pinned evidence is mandatory and selected first (unless quarantined),
//   - quarantined material is never selected (rights default-deny),
//   - exact duplicates are collapsed, near duplicates are penalized or, with
//     hard_dedup, dropped,
//   - conflicts between selected candidates are reported as pairs and can
//     fail closed (require_conflict_free) or hard-drop (drop_conflicting),
//   - typed NODATA/RED for empty input, invalid/non-finite data, missing
//     embeddings, impossible budgets and content-hash tamper,
//   - a canonical metadata-only JSON receipt and SHA-256 selection digest.
//
// Classical CPU only (sparse dot products, a binary heap, a greedy loop); no
// quantum speedup is claimed. No live weights, no llama/ggml headers, no
// throughput claims. Content is never copied into the canonical receipt.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace context_selector {

// Fail-closed status. Negative values are errors, Ok is 0.
enum class Status : int32_t {
    Ok                 = 0,
    EmptyInput         = -1, // no candidates
    InvalidCandidate   = -2, // empty/duplicate id, bad range, negative weight
    NonFinite          = -3, // NaN/Inf in a score or embedding weight
    MissingEmbedding   = -4, // require_embedding and candidate has none
    BudgetImpossible   = -5, // zero budget, or pinned cannot fit the budget
    Tampered           = -6, // content hash mismatch
    Malformed          = -7, // over a configured structural limit
    ConflictUnresolved = -8, // require_conflict_free and conflicts were found
};

const char * status_name(Status status) noexcept;
const char * status_reason(Status status) noexcept;
bool status_ok(Status status) noexcept;
bool reason_is_nodata(Status status) noexcept;

// One term of a sparse embedding. `dim` is an opaque non-negative feature id.
struct SparseTerm {
    uint32_t dim = 0;
    double   weight = 0.0;
};

using SparseVector = std::vector<SparseTerm>;

// Deterministic canonical form: sorted by dim, duplicate dims summed, zero
// weights removed. Input order never changes the result.
SparseVector canonicalize_sparse(const SparseVector & v);

double sparse_norm(const SparseVector & v) noexcept;
double sparse_dot(const SparseVector & a, const SparseVector & b) noexcept;
// Cosine similarity in [0,1] for non-negative weights; 0 when either side is
// empty or has zero norm.
double sparse_cosine(const SparseVector & a, const SparseVector & b) noexcept;

// FNV-1a 64-bit content integrity tag (cheap, not a cryptographic receipt).
uint64_t content_hash(const std::string & text) noexcept;
// Lowercase hex SHA-256 of the given bytes.
std::string sha256_hex(const std::string & data);

// Deterministic byte-based token estimate: ceil(bytes / bytes_per_token),
// non-empty text costs at least one token; bytes_per_token == 0 uses 1.
uint64_t estimate_tokens(const std::string & text, uint32_t bytes_per_token) noexcept;

// One evidence candidate. `embedding` is a sparse bag-of-features vector.
// `fact_id` is an optional label used only for coverage accounting (a needle,
// a distinct fact, a cluster); candidates without one count as their own fact.
struct Candidate {
    std::string  id;
    std::string  content;
    SparseVector embedding;
    std::string  source;
    std::string  provenance;
    double       importance = 0.5; // finite, in [0,1]
    double       freshness = 0.5;  // finite, in [0,1]
    std::string  conflict_group;   // empty = never conflicts
    int32_t      stance = 0;       // differing stances in one group conflict
    bool         quarantine = false;
    bool         pinned = false;
    uint64_t     tokens = 0;       // 0 = estimate from content
    uint64_t     timestamp = 0;    // opaque epoch-ish value for date diversity
    uint64_t     expected_hash = 0; // optional FNV-1a; 0 = unchecked
    std::string  fact_id;
    double       relevance = 0.0;  // optional precomputed relevance, clamped
};

struct SelectorConfig {
    uint64_t token_budget = 4096;
    uint32_t item_budget = 64;
    uint32_t bytes_per_token = 4;

    double relevance_weight = 1.0;
    double coverage_weight = 1.0;
    double importance_weight = 0.25;
    double freshness_weight = 0.1;
    double redundancy_penalty = 0.5;
    double source_penalty = 0.25;
    double date_penalty = 0.1;
    double conflict_penalty = 0.5;

    double near_dup_threshold = 0.95; // cosine at/above which a pair is near-dup
    uint32_t max_per_source = 0;      // 0 = unlimited
    uint32_t date_bucket_seconds = 86400;

    bool lazy_greedy = true;
    bool gain_per_token = false;
    bool hard_dedup = false;
    bool drop_conflicting = false;
    bool require_conflict_free = false;
    bool require_embedding = false;

    uint32_t max_candidates = 100000;
    uint32_t max_sparse_terms = 65536;
    uint32_t max_dim = 1u << 24;
    uint64_t random_seed = 0x9e3779b97f4a7c15ull;
};

struct SelectRequest {
    std::vector<Candidate> candidates;
    SparseVector query;
    SelectorConfig config;
};

enum class PickReason : uint32_t {
    Pinned    = 0,
    Relevance = 1,
    Coverage  = 2,
    Diversity = 3,
    Balanced  = 4,
};

enum class DropReason : uint32_t {
    Quarantine    = 0,
    ExactDuplicate = 1,
    NearDuplicate = 2,
    TokenBudget   = 3,
    ItemBudget    = 4,
    SourceCap     = 5,
    Conflict      = 6,
};

const char * pick_reason_name(PickReason reason) noexcept;
const char * drop_reason_name(DropReason reason) noexcept;

struct SelectionItem {
    std::string id;
    std::string source;
    uint64_t tokens = 0;
    double relevance = 0.0;
    double marginal_gain = 0.0;
    double cumulative_gain = 0.0;
    uint32_t rank = 0;
    PickReason reason = PickReason::Relevance;
    uint64_t content_fnv = 0;
};

struct DroppedItem {
    std::string id;
    DropReason reason = DropReason::TokenBudget;
};

// Two selected candidates that share a conflict group but disagree on stance.
struct ConflictPair {
    std::string group;
    std::string a_id;
    std::string b_id;
};

struct SelectionStats {
    uint32_t items = 0;
    uint64_t tokens = 0;
    uint32_t distinct_facts = 0;
    uint32_t support_dims = 0;
    double relevance_sum = 0.0;
    double gain_sum = 0.0;
    uint32_t pinned_kept = 0;
};

struct SelectionResult {
    Status status = Status::EmptyInput;
    std::string reason;
    std::vector<SelectionItem> selected;
    std::vector<DroppedItem> dropped;
    std::vector<ConflictPair> conflicts;
    SelectionStats stats;
    uint64_t token_budget = 0;
    uint32_t item_budget = 0;
    std::string selection_digest; // SHA-256 over ordered selected id+content tag
    std::string canonical_json;   // metadata only, no content
    std::string receipt_sha256;   // SHA-256 of canonical_json
};

// Select evidence. Never throws; every failure is typed in the result.
SelectionResult select(const SelectRequest & request);

// Deterministic canonical JSON over metadata only (no content, no embeddings).
std::string canonical_json(const SelectionResult & result);
// SHA-256 of canonical_json(result).
std::string receipt_sha256(const SelectionResult & result);
// Recompute canonical JSON and receipt from the fields and compare.
bool verify_receipt(const SelectionResult & result);

// Matched controls for the synthetic fixture comparison.
enum class Control : uint32_t {
    Diverse = 0, // this selector
    TopK    = 1, // pure relevance, deterministic id tie-break
    Random  = 2, // deterministic xorshift shuffle
    Full    = 3, // everything eligible, budget ignored (coverage ceiling)
};

const char * control_name(Control control) noexcept;
SelectionResult select_control(const SelectRequest & request, Control control);

struct ControlRow {
    std::string name;
    Status status = Status::EmptyInput;
    SelectionStats stats;
    double coverage_ratio = 0.0; // distinct_facts / full-context distinct_facts
    double relevance_ratio = 0.0; // relevance_sum / full-context relevance_sum
};

struct ControlReport {
    ControlRow diverse;
    ControlRow top_k;
    ControlRow random;
    ControlRow full;
    bool diverse_covers_at_least_top_k = false;
    bool diverse_covers_more_than_top_k = false;
};

// Run all four controls on the same request. The fixture is expected to be
// equal-token; the report exposes tokens so a caller can check that claim.
ControlReport compare_controls(const SelectRequest & request);

} // namespace context_selector
} // namespace cyber_llama
