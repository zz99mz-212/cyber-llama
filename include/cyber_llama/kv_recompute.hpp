#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic selective KV recomputation / refresh prototype (R191).
//
// Given a compressed KV entry model (salience, error estimate, attention mass,
// attention drift, age, cooldown state, pinned/evidence flags and diversity
// groups), choose a budgeted subset of entries for exact recomputation/refresh.
//
// Selection policy (deterministic, classical CPU only):
//   1. Validate inputs fail-closed with typed NODATA/RED statuses.
//   2. Pinned / evidence anchors are mandatory: they are selected first, ignore
//      cooldown and diversity caps, and must fit inside the refresh budget
//      (otherwise RED:over-budget).
//   3. Non-pinned entries with cooldown_remaining > 0 are skipped (hysteresis
//      against refresh flapping) unless below no threshold.
//   4. Remaining eligible entries are ranked by a deterministic impact score:
//          score = error_weight * error_estimate * (1 + attention_mass)
//                                   * (1 + drift_weight * attention_drift)
//                + salience_weight * salience
//                + recency_weight / (1 + age_steps)
//      Ties break by error-impact descending, error descending, then token_pos
//      ascending. Entries with score < min_score_threshold are skipped.
//   5. Diversity groups accept at most max_per_group non-pinned selections.
//   6. The final subset is canonicalised by token_pos ascending and sealed with
//      a deterministic SHA-256 plan receipt (verifiable, tamper-detecting).
//
// A synthetic benchmark models exact vs compressed KV vectors and a reference
// softmax attention proxy, and compares four controls at a fixed refresh budget:
// no-refresh, random refresh, selective refresh, and full recompute.
//
// Everything here is synthetic and deterministic. Metrics are labelled
// SYNTHETIC / MODEL, not measured production throughput. No quantum algorithm,
// quantum speedup, or hardware claim is made.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kv_recompute {

constexpr uint32_t kKvRecomputeVersion = 1u;
constexpr uint32_t kKvRecomputeHardMaxEntries = 4096u;
constexpr uint32_t kKvRecomputeHardMaxDim = 256u;
constexpr uint32_t kKvRecomputeHardMaxQueries = 512u;

// Typed fail-closed status. Negative values are rejections, Ok is 0.
enum class KvRecomputeCode : int32_t {
    Ok               = 0,
    InvalidConfig    = -1,  // RED: invalid planner/synthetic configuration
    InvalidArgument  = -2,  // RED: bad pointer/range/argument
    MissingEntry     = -3,  // NODATA: no entries or an entry marked absent
    DuplicateEntry   = -4,  // RED: duplicate token_pos or selected index
    NonFinite        = -5,  // RED: NaN/Inf in an estimate, weight or vector
    InvalidEstimate  = -6,  // RED: negative salience/error/attention/drift
    OverBudget       = -7,  // RED: budget/cap/limit exceeded
    Tamper           = -8,  // RED: receipt/fixture digest or invariant mismatch
};

const char * kv_recompute_code_name(KvRecomputeCode code) noexcept;
const char * kv_recompute_code_reason(KvRecomputeCode code) noexcept;
bool reason_is_nodata(const std::string & reason) noexcept;
bool reason_is_red(const std::string & reason) noexcept;

struct KvRecomputeOutcome {
    KvRecomputeCode code = KvRecomputeCode::Ok;
    std::string reason = "OK"; // "OK" | "NODATA:<reason>" | "RED:<reason>"

    bool ok() const noexcept { return code == KvRecomputeCode::Ok; }
};

// -----------------------------------------------------------------------------
// Compressed KV entry model
// -----------------------------------------------------------------------------

struct CompressedKvEntry {
    uint32_t token_pos = 0;          // unique token position / identity
    float salience = 0.0f;           // >= 0, task/evidence salience proxy
    float error_estimate = 0.0f;     // >= 0, estimated compression error
    float attention_mass = 0.0f;     // >= 0, relative attention mass (1 ~ uniform)
    float attention_drift = 0.0f;    // >= 0, recent attention drift magnitude
    uint32_t age_steps = 0;          // age since insertion in refresh steps
    uint32_t cooldown_remaining = 0; // > 0 => hysteresis skip (non-pinned only)
    uint32_t diversity_group = 0;    // group id for per-group diversity cap
    bool pinned = false;             // evidence anchor: mandatory if within budget
    bool present = true;             // false => NODATA:missing-entry
};

struct KvRecomputeConfig {
    uint32_t max_refresh_entries = 8; // refresh budget in entries
    uint32_t max_per_group = 0;       // max non-pinned per diversity group; 0 = no cap
    uint32_t cooldown_steps = 2;      // cooldown/hysteresis set on refresh
    double error_weight = 1.0;        // weight on error * attention impact
    double salience_weight = 0.5;     // weight on salience
    double drift_weight = 0.75;       // multiplier on attention drift
    double recency_weight = 0.05;     // bonus for young entries (1/(1+age))
    double min_score_threshold = 0.0; // entries below this score are skipped
};

// Deterministic refresh plan + SHA-256 receipt.
struct RefreshPlan {
    KvRecomputeOutcome outcome;
    // Canonical selection: selected_token_pos sorted ascending; selected_indices
    // holds the matching input-array index for each selected token_pos.
    std::vector<uint32_t> selected_token_pos;
    std::vector<uint32_t> selected_indices;
    uint32_t budget_used = 0;              // selected count (includes pinned)
    uint32_t budget_limit = 0;             // config max_refresh_entries
    uint32_t pinned_selected = 0;
    uint32_t skipped_cooldown = 0;
    uint32_t skipped_diversity = 0;
    uint32_t skipped_budget = 0;
    uint32_t skipped_below_threshold = 0;
    std::string plan_sha256;               // lowercase 64-char SHA-256 receipt
};

// Plans the budgeted refresh subset from `entries[0..n_entries)`.
// Returns a plan whose `outcome` is typed on failure (empty selections, still
// carrying a deterministic plan_sha256 over the failed plan).
RefreshPlan plan_kv_refresh(
        const CompressedKvEntry * entries,
        size_t n_entries,
        const KvRecomputeConfig & cfg);

RefreshPlan plan_kv_refresh(
        const std::vector<CompressedKvEntry> & entries,
        const KvRecomputeConfig & cfg);

// Deterministic SHA-256 over canonical binary plan fields (excludes plan_sha256).
std::string compute_plan_sha256(const RefreshPlan & plan);

// Recomputes the plan receipt and checks internal invariants.
// Returns Ok when valid, RED:tamper otherwise.
KvRecomputeOutcome verify_plan_receipt(const RefreshPlan & plan);

// Applies cooldown/hysteresis state after a plan: all existing cooldowns
// decrement (floor 0), then selected entries reset to `cooldown_steps`.
// Fails closed without mutation when the plan/entries mismatch.
KvRecomputeOutcome update_refresh_cooldowns(
        std::vector<CompressedKvEntry> & entries,
        const RefreshPlan & plan,
        uint32_t cooldown_steps);

// -----------------------------------------------------------------------------
// Synthetic exact-vs-compressed KV fixture and attention proxy
// -----------------------------------------------------------------------------
//
// A deterministic fixture plants large perturbations on selected token entries
// and small background perturbations elsewhere, then measures a softmax
// attention proxy over deterministic queries. All labels are SYNTHETIC.

struct SyntheticKvConfig {
    uint32_t num_tokens = 64;
    uint32_t dim = 16;
    uint32_t num_queries = 16;
    uint32_t refresh_budget = 8;
    uint32_t planted_errors = 8;
    uint32_t pinned_count = 2;     // chosen from planted entries (evidence anchors)
    uint32_t num_groups = 8;
    uint32_t max_per_group = 2;
    uint32_t cooldown_steps = 2;
    uint32_t seed = 191u;
    double background_noise = 0.02; // uniform perturbation scale
    double planted_noise = 0.85;    // uniform perturbation scale for planted errors
    double refresh_cost_units = 1.0; // deterministic modeled latency per refresh
};

struct SyntheticKvFixture {
    KvRecomputeOutcome outcome;
    SyntheticKvConfig config;
    std::vector<CompressedKvEntry> entries;
    std::vector<float> exact_k;   // num_tokens * dim, row-major
    std::vector<float> exact_v;   // num_tokens * dim, row-major
    std::vector<float> approx_k;  // compressed/approximate keys
    std::vector<float> approx_v;  // compressed/approximate values
    std::vector<float> queries;   // num_queries * dim, row-major
    std::vector<uint32_t> planted_token_pos;
    std::vector<uint32_t> pinned_token_pos;
    std::string fixture_sha256;
};

KvRecomputeOutcome build_synthetic_kv_fixture(
        const SyntheticKvConfig & cfg,
        SyntheticKvFixture & out);

std::string compute_fixture_sha256(const SyntheticKvFixture & fixture);
KvRecomputeOutcome verify_synthetic_fixture(const SyntheticKvFixture & fixture);

struct AttentionProxyQuality {
    double mean_rel_output_error = 0.0; // mean ||out_approx-out_exact|| / ||out_exact||
    double max_rel_output_error = 0.0;
    double mean_attention_l1 = 0.0;     // mean 0.5*||p_approx-p_exact||_1
};

// Evaluates exact vs approximate synthetic attention outputs.
KvRecomputeOutcome evaluate_attention_proxy(
        const float * exact_k,
        const float * exact_v,
        const float * approx_k,
        const float * approx_v,
        const float * queries,
        uint32_t n_tokens,
        uint32_t dim,
        uint32_t n_queries,
        AttentionProxyQuality & out);

// Copies exact K/V vectors for selected token positions over `approx_*`.
// Enforces budget_limit and selection validity (bounds, uniqueness, fixture
// receipt). Outputs full-size vectors and the refreshed count.
KvRecomputeOutcome apply_refresh_selection(
        const SyntheticKvFixture & fixture,
        const std::vector<uint32_t> & selected_token_pos,
        uint32_t budget_limit,
        std::vector<float> & out_approx_k,
        std::vector<float> & out_approx_v,
        uint32_t & out_refreshed);

struct SyntheticComparison {
    std::string label; // "no-refresh" | "random-refresh" | "selective-refresh" | "full-recompute"
    KvRecomputeOutcome outcome;
    AttentionProxyQuality quality;
    std::vector<uint32_t> refreshed_token_pos;
    uint32_t refreshed_count = 0;
    uint32_t budget_limit = 0;
    double refresh_cost_units = 0.0; // refreshed_count * configured cost unit
    bool within_budget = false;
};

struct SyntheticBenchmarkReceipt {
    KvRecomputeOutcome outcome;
    SyntheticKvConfig config;
    SyntheticComparison no_refresh;
    SyntheticComparison random_refresh;
    SyntheticComparison selective_refresh;
    SyntheticComparison full_recompute;
    RefreshPlan selective_plan;

    bool selective_improves_over_no_refresh = false;
    bool selective_improves_over_random = false;
    bool full_recompute_improves_over_selective = false;
    bool full_recompute_within_budget = false;
    bool selective_within_budget = false;
    bool pinned_anchors_retained = false;
    bool diversity_caps_respected = false;
    bool budgets_and_caps_enforced = false;
    std::string receipt_sha256; // lowercase 64-char SHA-256 receipt
};

// Builds the fixture, runs all four controls, and seals a deterministic receipt.
KvRecomputeOutcome run_synthetic_benchmark(
        const SyntheticKvConfig & cfg,
        SyntheticBenchmarkReceipt & out);

std::string compute_benchmark_receipt_sha256(const SyntheticBenchmarkReceipt & receipt);
KvRecomputeOutcome verify_benchmark_receipt(const SyntheticBenchmarkReceipt & receipt);

} // namespace kv_recompute
} // namespace cyber_llama
