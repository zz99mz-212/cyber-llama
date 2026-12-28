#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic CPU activation / head / token / expert pruning
// policy prototype (R154).
//
// CLASSICAL ONLY: no quantum algorithm, no quantum speedup claim, no runtime
// random sampling, no wall-clock dependence, no llama/ggml dependency and no
// ABI/export change. Pure C++17 standard-library control logic.
//
// All fixtures in the accompanying test are SYNTHETIC. A green unit test is
// not a live model accuracy, throughput or production call-path claim.
//
// What it does:
//   * accepts per-axis activation metadata for one group (Axis::Head,
//     Axis::Token or Axis::Expert) at a given current layer/hop: per-item
//     score, variance, entropy, attention salience, pinned/prior mask and
//     layer/hop binding;
//   * validates configuration, shapes, indices, finite values and bounds
//     fail-closed with typed "NODATA:<reason>" / "RED:<reason>" statuses;
//   * resolves a dynamic per-(layer, hop) budget schedule with exact-match
//     fail-closed lookup (or a static budget when the schedule is empty);
//   * enforces pinned/protected items and minimum coverage constraints
//     (absolute min_active plus min_coverage_ratio over total items), and
//     refuses impossible budgets/coverage with typed RED statuses;
//   * applies deterministic pruning policies: TopK (signed score), Magnitude
//     (|score|), Entropy (predictive entropy), AttentionSalience (bounded
//     weighted blend of attention/score/variance/entropy), RandomControl
//     (deterministic seeded counter-based score-blind uniform control) and
//     DenseControl (score-blind keep-all baseline);
//   * guards zero-support (no selectable items, all-zero metadata, or no
//     positive policy support) with typed NODATA:zero-support and an all-zero
//     mask instead of fabricating activity;
//   * emits a canonical deterministic mask SHA-256 plus a receipt SHA-256
//     binding input/config/mask/selection/counts, and offers a full
//     re-derivation verifier that reports RED:tamper on any modification;
//   * measures matched dense/uniform control compute reduction against a
//     synthetic reference-signal accuracy proxy (never a live accuracy
//     metric).
//
// Ranking semantics (all ranking keys must be finite and positive-support):
//   TopK               key = score (signed, descending)
//   Magnitude          key = |score| (descending)
//   Entropy            key = entropy (descending; higher = more informative)
//   AttentionSalience  key = w_attn*attention
//                          + w_score*max(score, 0)
//                          + w_var*variance
//                          + w_ent*entropy
//   RandomControl      key = splitmix64(seed, axis, layer, hop, item index)
//                      (score-blind matched uniform control)
//   DenseControl       keep every selectable item (matched dense baseline)
//
// Ties are broken by lower item index, then input position. Prior-masked
// (prior_mask == false) items are never activated; pinned items must be
// selectable and are always kept.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace activation_pruning {

inline constexpr uint32_t kReceiptVersion = 1u;
inline constexpr uint32_t kHardMaxItems = 1u << 20;
inline constexpr uint32_t kHardMaxIndex = 1u << 24;
inline constexpr uint32_t kHardMaxLayer = 1024u;
inline constexpr uint32_t kHardMaxHop = 64u;
inline constexpr uint32_t kHardMaxBudget = 1u << 20;
inline constexpr size_t kHardMaxSchedule = 4096u;

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * execution_class() noexcept;
// Explicit scope label: synthetic prototype, classical CPU, no-quantum.
const char * claim_notice() noexcept;

enum class Axis : uint8_t {
    Head = 0,
    Token = 1,
    Expert = 2,
};

const char * axis_name(Axis axis) noexcept;

enum class Policy : uint8_t {
    TopK = 0,
    Magnitude = 1,
    Entropy = 2,
    AttentionSalience = 3,
    RandomControl = 4,
    DenseControl = 5,
};

const char * policy_name(Policy policy) noexcept;
// True for score-blind matched controls (RandomControl, DenseControl).
bool policy_is_control(Policy policy) noexcept;

enum class Status : int32_t {
    Ok = 0,
    InvalidConfig = -1,
    InvalidArgument = -2,
    EmptyGroup = -3,
    ShapeMismatch = -4,
    DuplicateIndex = -5,
    NonFinite = -6,
    OutOfRange = -7,
    ZeroSupport = -8,
    ScheduleMissing = -9,
    InconsistentMask = -10,
    OverBudget = -11,
    CoverageUnmet = -12,
    TamperDetected = -13,
};

const char * status_name(Status status) noexcept;
// Stable typed token: "OK", "NODATA:<reason>" or "RED:<reason>".
const char * status_reason(Status status) noexcept;
bool status_is_error(Status status) noexcept;
bool reason_is_nodata(Status status) noexcept;
bool reason_is_red(Status status) noexcept;

// Per-item metadata for one axis group. `score` may be signed; variance,
// entropy and attention must be finite and >= 0. layer/hop must match the
// enclosing request. `prior_mask == false` means the item was already masked
// and cannot be reactivated. `pinned == true` marks a protected item that is
// always kept and must be selectable.
struct ActivationItem {
    uint32_t index = 0;
    double score = 0.0;
    double variance = 0.0;
    double entropy = 0.0;
    double attention = 0.0;
    bool pinned = false;
    bool prior_mask = true;
    uint32_t layer = 0;
    uint32_t hop = 0;
};

struct BudgetScheduleEntry {
    uint32_t layer = 0;
    uint32_t hop = 0;
    uint32_t budget = 0;
};

struct PruningConfig {
    Policy policy = Policy::AttentionSalience;

    // Static budget (used when budget_schedule is empty). For non-dense
    // policies it must be in [1, kHardMaxBudget]. DenseControl may use 0 to
    // mean "unconstrained keep-all".
    uint32_t budget = 1;

    // Minimum coverage: active_count >= max(min_active,
    // ceil(min_coverage_ratio * total_count)). Infeasible requests fail
    // closed with RED:coverage-unmet rather than violating the budget.
    uint32_t min_active = 0;
    double min_coverage_ratio = 0.0;

    // AttentionSalience weights: finite, >= 0, not all zero. Validated even
    // for policies that ignore them so a malformed config cannot pass.
    double attention_weight = 0.7;
    double score_weight = 0.25;
    double variance_weight = 0.05;
    double entropy_weight = 0.0;

    // Deterministic seed for RandomControl (no runtime RNG is used).
    uint64_t control_seed = 0x9E3779B97F4A7C15ULL;

    // Dynamic per-(layer, hop) budget schedule. Entries are matched exactly;
    // duplicates are rejected. Empty => static cfg.budget.
    std::vector<BudgetScheduleEntry> budget_schedule;
};

struct PruneRequest {
    Axis axis = Axis::Head;
    uint32_t layer = 0;
    uint32_t hop = 0;
    std::vector<ActivationItem> items;
};

struct PruneResult {
    uint32_t receipt_version = kReceiptVersion;
    std::string execution_class = "classical-cpu-deterministic";

    Status status = Status::Ok;
    std::string reason = "OK";

    Policy policy = Policy::AttentionSalience;
    Axis axis = Axis::Head;
    uint32_t layer = 0;
    uint32_t hop = 0;

    uint32_t total_count = 0;
    uint32_t selectable_count = 0; // prior_mask == true items
    uint32_t active_count = 0;
    uint32_t budget = 0;      // resolved budget (dense: see budget_enforced)
    uint32_t min_required = 0; // resolved minimum active coverage
    uint32_t pinned_count = 0;
    bool budget_enforced = true;

    // active_count / total_count, and 1 - active_count / selectable_count
    // (compute reduction relative to the matched dense baseline). Both are 0
    // on error results.
    double active_fraction = 0.0;
    double compute_reduction = 0.0;

    // Mask aligned with request.items (0/1). Error results that passed shape
    // validation carry an all-zero mask of length total_count; config/shape
    // refusals carry an empty mask.
    std::vector<uint8_t> mask;
    // Active item.index values, ascending. Empty on error results.
    std::vector<uint32_t> selected_indices;

    std::string input_sha256;
    std::string config_sha256;
    std::string mask_sha256;
    std::string receipt_sha256;
};

Status validate_config(const PruningConfig & cfg, std::string * reason = nullptr) noexcept;

// Resolves the effective budget for (layer, hop). Exact-match schedule lookup;
// a missing entry fails closed with NODATA:schedule-missing.
Status resolve_budget(const PruningConfig & cfg, uint32_t layer, uint32_t hop,
                      uint32_t * out_budget, std::string * reason = nullptr) noexcept;

// Computes max(min_active, ceil(min_coverage_ratio * total_count)). Returns
// RED:coverage-unmet when the required count exceeds total_count.
Status min_required_active(const PruningConfig & cfg, uint32_t total_count,
                           uint32_t * out_min, std::string * reason = nullptr) noexcept;

// Deterministic policy application. Never throws; every refusal returns a
// typed non-Ok result with SHA-bound receipt fields.
PruneResult prune(const PruningConfig & cfg, const PruneRequest & request) noexcept;

// Full re-derivation verifier: recomputes prune(cfg, request) and compares
// every field (including mask and both SHA digests). Any mismatch returns
// Status::TamperDetected with "RED:tamper". A valid error receipt verifies Ok.
Status verify_result(const PruningConfig & cfg, const PruneRequest & request,
                     const PruneResult & result, std::string * reason = nullptr) noexcept;

// Synthetic evaluation metrics. `reference_signal` is a caller-supplied
// non-negative importance/accuracy-proxy weight per item. The returned
// accuracy_proxy is retained/total reference weight, NOT a live model
// accuracy measurement.
struct RetentionMetrics {
    Status status = Status::Ok;
    std::string reason = "OK";
    uint32_t total_count = 0;
    uint32_t active_count = 0;
    double active_fraction = 0.0;
    double dense_ops = 0.0;
    double active_ops = 0.0;
    double compute_reduction = 0.0;
    double signal_total = 0.0;
    double signal_retained = 0.0;
    double accuracy_proxy = 0.0;
};

Status measure_retention(const PruneResult & result,
                         const std::vector<double> & reference_signal,
                         double ops_per_item,
                         RetentionMetrics * out,
                         std::string * reason = nullptr) noexcept;

// Runs the configured policy plus matched DenseControl and RandomControl
// (same request, schedule and seed) and evaluates all three against the same
// synthetic reference_signal. Returns the first failing status.
struct MatchedComparison {
    Status status = Status::Ok;
    std::string reason = "OK";
    PruneResult policy_result;
    PruneResult dense_control;
    PruneResult uniform_control;
    RetentionMetrics policy_metrics;
    RetentionMetrics dense_metrics;
    RetentionMetrics uniform_metrics;
};

Status compare_matched_controls(const PruningConfig & cfg,
                                const PruneRequest & request,
                                const std::vector<double> & reference_signal,
                                double ops_per_item,
                                MatchedComparison * out,
                                std::string * reason = nullptr) noexcept;

} // namespace activation_pruning
} // namespace cyber_llama
