#pragma once

// -----------------------------------------------------------------------------
// Deterministic sensitivity-aware mixed-precision / bit-rate allocator for KV
// blocks, layers and heads (R204 prototype).
//
// Input: a list of KV blocks. Each block carries
//   - identity (layer, head, K/V, block index),
//   - sensitivity metrics (attention mass, query norm, diagonal Fisher/Hessian
//     proxy, salience),
//   - an error-vs-rate curve (evaluated at a bit width or at a rank),
//   - storage constraints (min/max bits, an allowed quantization ladder, a
//     pinned bit width, optional rank / tensor-rank families, a byte floor and
//     ceiling).
//
// The allocator builds a deterministic feasible rung set per block and solves
// the byte-budgeted allocation problem with one classical CPU method:
//   - Greedy      : marginal weighted-error reduction per byte,
//   - Lagrangian  : binary-searched multiplier + greedy leftover fill,
//   - WaterFilling: importance-proportional continuous split + discretization,
//   - Knapsack    : exact dynamic program over quantized extra bytes.
//
// Objective (minimized):
//   sum_i w_i * err_i(rung_i),   w_i = base_weight + gain * importance_i
// subject to:
//   sum_i bytes_i(rung_i) <= total_byte_budget
//   per-block min/max bits, allowed quantization rungs, pinned rung,
//   rank/tensor-rank bounds, byte floor/ceiling.
// Pinned blocks are fixed to their pinned rung; sensitive blocks (importance
// >= sensitive_threshold) are protected with a minimum bit rate.
//
// Controls: a uniform-bit-rate allocation and a seeded random allocation over
// the same feasible sets, for matched comparison at equal-or-lower bytes.
//
// Every plan carries a canonical byte serialization, a SHA-256 plan digest and
// a SHA-256 receipt digest. Verification recomputes both.
//
// Typed absence: invalid/missing/non-finite input is NODATA:*; an infeasible
// budget or contradictory constraints is RED:*; a receipt that does not verify
// is NODATA:tampered-receipt.
//
// This is a classical CPU algorithm over a synthetic/model error curve. It
// makes no claim about real model quality, and makes no quantum algorithm,
// quantum speedup or hardware claim.
//
// Dependencies: C++17 standard library only.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvsens {

// -----------------------------------------------------------------------------
// Self-contained FIPS 180-4 SHA-256 (clean-room)
// -----------------------------------------------------------------------------

// Computes the raw 32-byte SHA-256 digest of [data, data + len).
// When len == 0, data may be nullptr (hashes the empty message).
void sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]);

// Formats a 32-byte digest as 64 lowercase hexadecimal characters.
std::string hex_digest(const uint8_t digest[32]);

// Computes SHA-256 over the given bytes and returns 64 lowercase hex chars.
std::string sha256_hex(const std::string & bytes);

// -----------------------------------------------------------------------------
// Block identity and sensitivity
// -----------------------------------------------------------------------------

enum class KvBlockKind : uint8_t {
    Key   = 0,
    Value = 1,
};

const char * kv_block_kind_name(KvBlockKind kind) noexcept;

struct KvBlockId {
    uint32_t    layer = 0;
    uint32_t    head  = 0;
    KvBlockKind kind  = KvBlockKind::Key;
    uint32_t    block = 0;
};

bool operator==(const KvBlockId & a, const KvBlockId & b) noexcept;
bool operator!=(const KvBlockId & a, const KvBlockId & b) noexcept;

// Stable canonical identity: "L<layer>.H<head>.<K|V>.B<block>".
std::string kv_block_id_string(const KvBlockId & id);

// Raw per-block importance signals. attention_mass and salience are expected in
// [0, 1]; query_norm and fisher_diagonal are non-negative magnitudes.
struct KvSensitivityMetrics {
    double attention_mass  = 0.0;
    double query_norm      = 0.0;
    double fisher_diagonal = 0.0; // diagonal Fisher / Hessian proxy
    double salience        = 0.0;
};

// Non-negative combination weights for the importance score.
struct KvImportanceWeights {
    double attention  = 0.25;
    double query_norm = 0.20;
    double fisher     = 0.35;
    double salience   = 0.20;
};

// Deterministic importance in [0, 1]. attention_mass and salience are clamped
// to [0, 1]; query_norm and fisher_diagonal are squashed with x / (1 + x).
// Returns 0 when the weight sum is not positive.
double kv_combined_importance(
        const KvSensitivityMetrics & metrics,
        const KvImportanceWeights & weights) noexcept;

// True when every field is finite and in range (attention/salience in [0, 1],
// norms >= 0). On failure, *reason is "NODATA:non-finite" or
// "NODATA:invalid-input" (when non-null).
bool kv_sensitivity_valid(
        const KvSensitivityMetrics & metrics,
        const char ** reason = nullptr) noexcept;

// -----------------------------------------------------------------------------
// Error-vs-rate curve
// -----------------------------------------------------------------------------

enum class KvErrorCurveKind : uint8_t {
    Exponential = 0, // floor + scale * exp(-exponent * rate)
    PowerLaw    = 1, // floor + scale / max(rate, eps)^exponent
    Tabulated   = 2, // piecewise-linear over ascending (rate, error) points
};

const char * kv_error_curve_kind_name(KvErrorCurveKind kind) noexcept;

struct KvErrorPoint {
    double rate  = 0.0;
    double error = 0.0;
};

struct KvErrorCurve {
    KvErrorCurveKind kind = KvErrorCurveKind::Exponential;
    double residual_floor = 0.0; // asymptote, >= 0
    double scale          = 1.0; // >= 0
    double exponent       = 1.0; // >= 0
    std::vector<KvErrorPoint> points; // Tabulated: ascending rate, >= 2 points

    // Deterministic, finite for finite non-negative rates. Tabulated curves
    // clamp to the first/last point and interpolate linearly in between.
    double error_at(double rate) const noexcept;

    // Validates the fields. On failure, *reason is a stable tag.
    bool valid(const char ** reason = nullptr) const noexcept;
};

// -----------------------------------------------------------------------------
// Per-block constraints and input block
// -----------------------------------------------------------------------------

struct KvBlockConstraints {
    uint8_t min_bits = 2;
    uint8_t max_bits = 8;

    // Optional quantization ladder; empty means "every integer in
    // [min_bits, max_bits]". Values outside the range are ignored.
    std::vector<uint8_t> allowed_bits;

    // A pinned block must use exactly pinned_bits. Pinned overrides the
    // sensitive floor and the global candidate ladder, but must still satisfy
    // [min_bits, max_bits] and allowed_bits.
    bool    pinned      = false;
    uint8_t pinned_bits = 8;

    // Optional low-rank family. A rank rung of rank r costs
    // rank_unit_bytes * r (+ the block overhead) and is scored at error_at(r).
    bool     allow_rank      = false;
    uint32_t rank_min        = 16;
    uint32_t rank_max        = 128;
    uint32_t rank_step       = 16;
    uint64_t rank_unit_bytes = 0;

    // Optional tensor-train style family, same cost/scoring convention.
    bool     allow_tensor      = false;
    uint32_t tensor_min        = 8;
    uint32_t tensor_max        = 64;
    uint32_t tensor_step       = 8;
    uint64_t tensor_unit_bytes = 0;

    // Byte floor/ceiling applied after rung construction. 0 = unbounded.
    uint64_t min_bytes = 0;
    uint64_t max_bytes = 0;
};

struct KvBlock {
    KvBlockId id;
    bool present = true; // false -> NODATA:missing-block
    uint64_t elements = 0; // scalar values stored by the block, > 0
    uint64_t overhead_bytes = 0;

    KvSensitivityMetrics sensitivity{};
    KvErrorCurve         curve{};
    KvBlockConstraints   constraints{};
};

// -----------------------------------------------------------------------------
// Rate families and allocator configuration
// -----------------------------------------------------------------------------

enum class KvRateKind : uint8_t {
    BitRate    = 0,
    Rank       = 1,
    TensorRank = 2,
};

const char * kv_rate_kind_name(KvRateKind kind) noexcept;

enum class KvAllocMethod : uint8_t {
    Greedy       = 0,
    Lagrangian   = 1,
    WaterFilling = 2,
    Knapsack     = 3,
};

const char * kv_alloc_method_name(KvAllocMethod method) noexcept;

struct KvAllocatorConfig {
    uint64_t total_byte_budget = 0;
    KvAllocMethod method = KvAllocMethod::Lagrangian;

    // Optional global candidate ladders. Empty bit ladder means "every integer
    // in the block range"; empty rank ladders mean "walk the block range".
    std::vector<uint8_t>  candidate_bits;
    std::vector<uint32_t> candidate_ranks;
    std::vector<uint32_t> candidate_tensor_ranks;

    KvImportanceWeights weights{};

    // Objective weight: w_i = base_weight + sensitivity_gain * importance_i.
    double base_weight      = 1.0;
    double sensitivity_gain = 4.0;

    // Sensitive-block protection. Blocks with importance >= threshold are held
    // at >= min(sensitive_min_bits, max_bits) bits when they expose bit rungs.
    double  sensitive_threshold = 0.75;
    uint8_t sensitive_min_bits  = 4;

    // Knapsack guards (typed NODATA:knapsack-space when exceeded).
    uint64_t knapsack_max_states          = 200000;
    uint64_t knapsack_max_choice_entries  = 8u * 1024u * 1024u;

    // Seed for the random-allocation control.
    uint64_t seed = 0x9E3779B97F4A7C15ULL;
};

// Validates the configuration. On failure *reason is a stable tag.
bool kv_allocator_config_valid(
        const KvAllocatorConfig & cfg,
        const char ** reason = nullptr) noexcept;

// -----------------------------------------------------------------------------
// Status
// -----------------------------------------------------------------------------

enum class KvAllocStatus : int32_t {
    Ok                   = 0,
    RedImpossibleBudget  = 2,
    RedConstraintConflict = 3,
    NoDataMissing        = -1,
    NoDataNonFinite      = -2,
    NoDataInvalid        = -3,
    NoDataTampered       = -4,
    NoDataKnapsackSpace  = -5,
};

// Stable reason token: "OK", "RED:..." or "NODATA:...".
const char * kv_alloc_status_reason(KvAllocStatus status) noexcept;

inline bool kv_alloc_status_ok(KvAllocStatus status) {
    return status == KvAllocStatus::Ok;
}

// Execution-class tag; never contains a quantum claim.
const char * kv_alloc_execution_class() noexcept;

// -----------------------------------------------------------------------------
// Plan and receipt
// -----------------------------------------------------------------------------

struct KvBlockAllocation {
    KvBlockId    id{};
    KvRateKind   kind = KvRateKind::BitRate;
    uint8_t      bits = 0;   // BitRate rungs only
    uint32_t     rank = 0;   // Rank / TensorRank rungs only
    uint64_t     bytes = 0;
    double       error = 0.0;
    double       importance = 0.0;
    double       weight = 0.0;
    double       weighted_error = 0.0;
    bool         pinned = false;
};

struct KvAllocPlan {
    KvAllocStatus status = KvAllocStatus::NoDataInvalid;
    const char *  reason = "NODATA:invalid-input";

    std::vector<KvBlockAllocation> allocations;

    uint64_t total_bytes    = 0;
    uint64_t byte_budget    = 0;
    uint64_t total_elements = 0;
    double   total_weighted_error = 0.0;
    double   total_error          = 0.0;
    double   mean_effective_bits  = 0.0; // 8 * total_bytes / total_elements
    uint32_t blocks = 0;

    std::string plan_digest;
    std::string receipt_digest;

    const char * execution_class = "classical-cpu-deterministic-synthetic";
};

// Canonical plan bytes (does not include either digest).
std::string kv_alloc_plan_canonical(const KvAllocPlan & plan);

// Recomputes the plan and receipt digests and compares them.
bool kv_verify_alloc_receipt(const KvAllocPlan & plan);

// Ok when the receipt verifies, NoDataTampered otherwise.
KvAllocStatus kv_alloc_integrity_status(const KvAllocPlan & plan);

// -----------------------------------------------------------------------------
// Allocation entry points
// -----------------------------------------------------------------------------

// Sensitivity-aware allocation using cfg.method.
KvAllocPlan kv_allocate(
        const std::vector<KvBlock> & blocks,
        const KvAllocatorConfig & cfg);

// Matched control: one common bit rate for every non-pinned block (the highest
// that fits the budget), pinned blocks fixed. NODATA:uniform-no-common-rate
// when the blocks share no bit rung.
KvAllocPlan kv_allocate_uniform(
        const std::vector<KvBlock> & blocks,
        const KvAllocatorConfig & cfg);

// Matched control: deterministic seeded random feasible allocation.
KvAllocPlan kv_allocate_random(
        const std::vector<KvBlock> & blocks,
        const KvAllocatorConfig & cfg);

// -----------------------------------------------------------------------------
// Matched comparison
// -----------------------------------------------------------------------------

struct KvAllocComparison {
    bool comparable = false;
    const char * reason = "NODATA:not-comparable";

    double weighted_error_alloc   = 0.0;
    double weighted_error_uniform = 0.0;
    double weighted_error_random  = 0.0;
    double alloc_vs_uniform_ratio  = 1.0; // alloc / uniform, < 1 is better
    double alloc_vs_random_ratio   = 1.0;

    uint64_t bytes_alloc   = 0;
    uint64_t bytes_uniform = 0;
    uint64_t bytes_random  = 0;

    bool alloc_beats_uniform = false;
    bool alloc_beats_random  = false;
};

KvAllocComparison kv_compare_allocations(
        const KvAllocPlan & alloc,
        const KvAllocPlan & uniform,
        const KvAllocPlan & random);

} // namespace kvsens
} // namespace cyber_llama
