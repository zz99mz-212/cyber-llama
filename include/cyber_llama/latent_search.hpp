#pragma once

// -----------------------------------------------------------------------------
// Deterministic classical-CPU latent tree search / speculative planning (R116).
//
// This is a CLEAN-ROOM PROTOTYPE, not wired into libllama or the C ABI. It is
// purely classical CPU code (C++17 standard library only): no GPU, no quantum
// algorithm, and no quantum-speedup claim. It models bounded beam/tree search
// over token continuations with:
//   - an append-only shared-prefix arena (nodes hold parent links and token
//     metadata; prefixes are shared by pointer, never copied as KV),
//   - fork descriptors (shared_prefix_len, parent/child node ids, branch rank)
//     and zero-copy rollback descriptors (logical abandoned branches; the arena
//     is never truncated and no KV bytes are copied),
//   - entropy-adaptive branching and speculative draft lookahead budgets with
//     hard node/verifier/token caps (bounded memory and work),
//   - deterministic scoring:
//         total = logprob_weight      * mean_logprob
//               + verifier_weight     * verifier_utility
//               - uncertainty_weight  * (mean_model_uncertainty + verifier_uncertainty)
//               - repetition_weight   * repetition_ratio
//               - contradiction_weight* contradiction
//     where a calibrated verifier reports utility [-1,1], uncertainty [0,1]
//     and contradiction [0,1],
//   - an exact greedy autoregressive matched control (SearchPolicy::GreedyMatchedAR),
//   - fail-closed typed NODATA statuses for absent budgets/verifiers/support,
//   - deterministic cancellation and tie ordering (score desc, token-sequence
//     lexicographic asc, node id asc), and
//   - a canonical SHA-256 receipt over the result fields with a verifier.
//
// This header intentionally does not depend on llama.h/ggml.h. Touching no
// existing ABI/CMake is deliberate: later integration seams are
// beyond_ar (fork shared prefix via llama_memory_seq_cp), llama-context (KV
// sequence leases) and the server loop (bounded candidate plans).
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace latent_search {

// Fail-closed status. Ok == 0, negative values are errors / typed absence.
enum class SearchStatus : int32_t {
    Ok                     = 0,
    InvalidArgument        = -1,
    NonFiniteInput         = -2,
    ModelError             = -3,
    VerifierError          = -4,
    Cancelled              = -5,
    VerifierAbsent         = -6,  // NODATA:verifier-absent
    UncalibratedVerifier   = -7,  // NODATA:verifier-uncalibrated
    BudgetAbsent           = -8,  // NODATA:budget-absent
    BudgetExhausted        = -9,  // NODATA:budget-exhausted
    NoSupport              = -10, // NODATA:no-support
};

// Stable human-readable status string ("OK", "NODATA:...", "ERROR:...", "CANCELLED").
const char * search_status_reason(SearchStatus status);

// Always "classical-cpu-deterministic" in this module.
const char * execution_class();

// Documented hard caps. Config values above these fail closed.
constexpr uint32_t kMaxBeamWidth        = 64;
constexpr uint32_t kMaxBranch           = 16;
constexpr uint32_t kMaxTokens           = 1024;
constexpr uint32_t kMaxNodes            = 65536;
constexpr uint32_t kMaxVerifierCalls    = 65536;
constexpr uint32_t kMaxDraftTokens      = 64;
constexpr uint32_t kMaxRepetitionWindow = 256;
constexpr uint32_t kMaxVocab            = 1u << 20;

// -----------------------------------------------------------------------------
// Pluggable deterministic toy/production interfaces
// -----------------------------------------------------------------------------

// Next-token transition model. next_logits fills out_logits with vocab_size()
// finite or -INFINITY entries (masked). Returning false signals model failure.
// NaN and +INFINITY entries are rejected as NonFiniteInput; all-masked support
// returns NoSupport. No RNG, no threading: identical prefixes must yield
// identical logits.
class TransitionModel {
public:
    virtual ~TransitionModel() = default;
    virtual uint32_t vocab_size() const = 0;
    virtual bool next_logits(const int32_t * prefix,
                             uint32_t        prefix_len,
                             std::vector<double> & out_logits) const = 0;
};

// Optional calibrated candidate verifier. verify receives the complete candidate
// token path (including any EOS token) and must fill finite, in-range fields:
// utility in [-1,1], uncertainty in [0,1], contradiction in [0,1], and
// calibrated == true. Returning false signals verifier failure.
struct VerifierOutput {
    double utility       = 0.0; // [-1,1], higher is better
    double uncertainty   = 0.0; // [0,1]
    double contradiction = 0.0; // [0,1]
    bool   calibrated    = true;
};

class CandidateVerifier {
public:
    virtual ~CandidateVerifier() = default;
    virtual bool verify(const int32_t * tokens,
                        uint32_t        token_count,
                        VerifierOutput & out) const = 0;
};

// Cooperative cancellation. Polled at deterministic boundaries (before each
// greedy step, frontier node expansion and draft token). A cancelled search
// fails closed: status Cancelled, no tokens committed.
class CancelSignal {
public:
    virtual ~CancelSignal() = default;
    virtual bool cancelled() const = 0;
};

// -----------------------------------------------------------------------------
// Config / scoring / metadata
// -----------------------------------------------------------------------------

enum class SearchPolicy : uint8_t {
    GreedyMatchedAR = 0, // exact greedy argmax AR matched control
    TreeBeam        = 1, // bounded latent beam/tree + optional speculative drafts
};

struct SearchConfig {
    SearchPolicy policy           = SearchPolicy::TreeBeam;

    // Bounded search width / work.
    uint32_t beam_width           = 4;     // 1..kMaxBeamWidth
    uint32_t max_branch           = 3;     // 1..kMaxBranch candidates per expansion
    uint32_t max_tokens           = 32;    // 1..kMaxTokens; 0 => NODATA:budget-absent
    uint32_t max_nodes            = 1024;  // 1..kMaxNodes arena cap; 0 => budget absent
    uint32_t max_verifier_calls   = 512;   // 0 with verifier needed => budget absent
    uint32_t max_draft_tokens     = 0;     // 0 disables speculative draft lookahead
    bool     adaptive_budget      = true;  // entropy-adaptive branch/draft budgets

    // Early stop controls.
    bool     stop_on_complete     = false; // halt at best complete (EOS) candidate
    bool     has_early_stop_score = false;
    double   early_stop_score     = 0.0;   // halt when best candidate score >= this
    int32_t  eos_token            = -1;    // -1 disables; otherwise in [0,vocab)

    // Deterministic scoring weights (finite, non-negative).
    uint32_t repetition_window    = 8;     // 0..kMaxRepetitionWindow
    double   logprob_weight       = 1.0;
    double   verifier_weight      = 1.0;
    double   uncertainty_weight   = 0.15;
    double   repetition_weight    = 0.25;
    double   contradiction_weight = 0.5;

    // If true, a verifier is required even when verifier_weight == 0.
    bool     require_verifier     = false;
};

struct ScoreBreakdown {
    double mean_logprob          = 0.0;
    double model_uncertainty     = 0.0; // mean normalized entropy [0,1]
    double verifier_utility      = 0.0; // [-1,1]
    double verifier_uncertainty  = 0.0; // [0,1]
    double contradiction         = 0.0; // raw severity [0,1]
    double repetition_ratio      = 0.0; // repeated token occurrences / depth
    double repetition_penalty    = 0.0; // repetition_weight * repetition_ratio
    double contradiction_penalty = 0.0; // contradiction_weight * contradiction
    double total                 = 0.0;
};

// One appended arena node that shares its parent's logical prefix (metadata
// only; no KV bytes are copied).
struct ForkDescriptor {
    uint32_t parent_node       = 0;
    uint32_t child_node        = 0; // > parent_node; append-only allocation
    uint32_t shared_prefix_len = 0; // parent node depth
    uint32_t branch_index      = 0; // candidate rank (0 = top)
    uint32_t search_step       = 0;
    bool     kv_copied         = false; // always false
};

// Logical abandon of an appended branch. The arena is never truncated and no
// KV bytes are copied: to_node is a retained ancestor/shared-prefix node.
struct RollbackDescriptor {
    uint32_t from_node               = 0;
    uint32_t to_node                 = 0;
    uint32_t depth_before            = 0;
    uint32_t depth_after             = 0;
    uint32_t dropped_frontier_nodes  = 0; // logical nodes dropped
    uint32_t arena_nodes_before      = 0;
    uint32_t arena_nodes_after       = 0; // equal to before (append-only)
    uint32_t search_step             = 0;
    bool     arena_truncated         = false; // always false
    bool     kv_copied               = false; // always false
};

struct SearchStats {
    uint64_t nodes_allocated       = 0;
    uint64_t logits_calls          = 0;
    uint64_t expansions            = 0;
    uint64_t verifier_calls        = 0;
    uint64_t branch_budget_sum     = 0;
    uint64_t draft_budget_sum      = 0;
    uint64_t drafted_tokens        = 0;
    uint64_t accepted_draft_tokens = 0;
    uint64_t rejected_drafts       = 0;
    uint64_t kv_copy_bytes         = 0; // always 0 (shared-prefix metadata only)
    uint32_t max_branch_budget_used = 0;
    uint32_t max_draft_budget_used  = 0;
    uint32_t peak_frontier          = 0;
    uint32_t peak_depth             = 0;
};

struct SearchResult {
    SearchStatus status            = SearchStatus::InvalidArgument;
    std::string  reason;           // stable status reason
    std::string  halt_reason;      // "complete"/"max-tokens"/"early-stop:*"/detail
    SearchPolicy policy            = SearchPolicy::GreedyMatchedAR;
    bool         matched_control   = false;
    bool         cancelled         = false;
    bool         budget_exhausted  = false;
    bool         verifier_used     = false;
    std::vector<int32_t> tokens;   // committed sequence on Ok; empty on error
    double       score             = 0.0;
    ScoreBreakdown terms;
    SearchStats  stats;
    std::vector<ForkDescriptor>     forks;
    std::vector<RollbackDescriptor> rollbacks;
    std::string  receipt_sha256;   // lowercase 64-hex canonical SHA-256
};

// Run a bounded deterministic search. verifier/cancel may be nullptr.
// Out is fully overwritten. On Ok, out.tokens is the selected continuation.
// On any non-Ok status out.tokens is empty and a sealed receipt is still set.
SearchStatus latent_tree_search(const TransitionModel & model,
                                const SearchConfig    & cfg,
                                const CandidateVerifier * verifier,
                                const CancelSignal    * cancel,
                                SearchResult          & out);

// Recompute and compare the canonical SHA-256 receipt. Tamper-detecting
// integrity check (not a signature/authentication scheme in this prototype).
bool verify_search_receipt(const SearchResult & result,
                           std::string        * out_reason = nullptr);

} // namespace latent_search
} // namespace cyber_llama
