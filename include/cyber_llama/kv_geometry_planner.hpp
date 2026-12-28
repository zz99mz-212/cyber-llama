#pragma once

// -----------------------------------------------------------------------------
// Latent-geometry-aware KV compression planner (R226 prototype).
//
// The planner consumes one latent signature per KV unit (a layer/head/K-or-V
// slice) and decides a compression budget per unit:
//   - the covariance eigenvalue spectrum (optional),
//   - an effective rank / participation ratio / spectral energy summary,
//   - principal angles against a reference subspace,
//   - a transport holonomy magnitude,
//   - an attention-sensitivity magnitude.
//
// From those it derives anisotropic-importance metrics:
//   effective dimension, participation ratio, principal-subspace overlap,
//   Grassmann distance, normalized holonomy and squashed sensitivity, and
//   combines them into an importance in [0, 1].
//
// A unit can be stored at a bit rate, a low rank, a tensor rank or losslessly.
// The planner builds a deterministic feasible rung set per unit and allocates
// bit/rank/tensor budgets under a global byte budget (or an equivalent
// compression-ratio budget) by one classical CPU method:
//   - Greedy      : marginal weighted-error reduction per byte,
//   - Lagrangian  : binary-searched multiplier plus greedy repair,
//   - WaterFilling: importance-proportional byte split plus greedy repair.
//
// Objective (minimized):
//   sum_i w_i * err_i(rung_i),   w_i = base_weight + gain * importance_i
// subject to:
//   sum_i bytes_i(rung_i) <= byte_budget,
//   per-unit bit/rank/tensor bounds, allowed rungs, byte floor/ceiling,
//   pinned rungs and attention-critical minimum rungs.
//
// Matched controls: a uniform common bit rate, a static fixed bit rate, and a
// geometry-blind allocation (equal importance weights over the same feasible
// rungs). When the geometry carries no differential signal (isotropic input)
// the geometry plan reduces exactly to the uniform control and reports
// geometry_informative = false rather than claiming a win.
//
// Every plan carries a canonical byte serialization, a SHA-256 plan digest and
// a SHA-256 receipt digest; verification recomputes both.
//
// Typed absence: invalid/missing/non-finite input is NODATA:*; an infeasible
// budget or contradictory constraints is RED:*; a receipt that does not verify
// is NODATA:tampered-receipt.
//
// Classical honesty: this is a deterministic classical CPU planner over a
// synthetic error model. The latent geometry is a mathematical index and
// invariant layer, NOT physical spacetime. There is no quantum algorithm, no
// quantum speedup claim and no hardware claim. Results on synthetic fixtures
// are proof obligations, not real-model quality claims.
//
// Integration seams (documented only; this prototype wires no production
// call path):
//   - `latent_geometry` spectral/principal-angle/holonomy kernels can fill a
//     KvGeomLatentSignature through a thin adapter.
//   - `kv_sensitivity_allocator` can consume the per-unit importance, weight
//     and rank/tensor budget as block sensitivity and constraints.
//   - `spectral_tensor_kv` (ASTR-KV) rank and residual-bit candidates map from
//     the allocated rank and bit rung.
//   - `kv_compression_tuner` can treat each allocation as a candidate config,
//     and a server seam would gate on an opt-in environment flag.
//
// Dependencies: C++17 standard library only.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvgeom {

// -----------------------------------------------------------------------------
// Self-contained FIPS 180-4 SHA-256 (clean-room)
// -----------------------------------------------------------------------------

// Computes the raw 32-byte SHA-256 digest of [data, data + len).
// When len == 0, data may be nullptr (hashes the empty message).
void kv_geom_sha256(const uint8_t * data, size_t len, uint8_t out[32]);

// Formats a 32-byte digest as 64 lowercase hexadecimal characters.
std::string kv_geom_hex_digest(const uint8_t digest[32]);

// Computes SHA-256 over the given bytes and returns 64 lowercase hex chars.
std::string kv_geom_sha256_hex(const std::string & bytes);

// -----------------------------------------------------------------------------
// Unit identity
// -----------------------------------------------------------------------------

enum class KvGeomStream : uint8_t {
    Key   = 0,
    Value = 1,
};

const char * kv_geom_stream_name(KvGeomStream stream) noexcept;

struct KvGeomUnitId {
    uint32_t     layer  = 0;
    uint32_t     head   = 0;
    KvGeomStream stream = KvGeomStream::Key;
};

bool operator==(const KvGeomUnitId & a, const KvGeomUnitId & b) noexcept;
bool operator!=(const KvGeomUnitId & a, const KvGeomUnitId & b) noexcept;

// Stable canonical identity: "L<layer>.H<head>.<K|V>".
std::string kv_geom_unit_id_string(const KvGeomUnitId & id);

// -----------------------------------------------------------------------------
// Latent signature and derived metrics
// -----------------------------------------------------------------------------

// One unit's latent geometry. At least one of covariance_eigenvalues or
// effective_rank must carry a positive value. Declared summaries are used only
// when the covariance is absent; a supplied covariance is authoritative.
struct KvGeomLatentSignature {
    // Eigenvalues of the latent covariance, non-increasing, finite, >= 0.
    std::vector<double> covariance_eigenvalues;

    // Declared summaries. 0 means "derive from the covariance".
    double effective_rank      = 0.0;
    double participation_ratio = 0.0;
    double spectral_energy     = 0.0;

    // Principal angles to a reference subspace, radians in [0, pi/2].
    std::vector<double> principal_angles;

    // Gauge-transport loop magnitude, >= 0 (radians by convention).
    double holonomy = 0.0;

    // Raw attention-sensitivity magnitude, >= 0.
    double attention_sensitivity = 0.0;
};

// Derived, bounded-anisotropy metrics. All ratios are normalized by the
// ambient dimension of the signature.
struct KvGeomDerivedMetrics {
    uint32_t ambient_dim          = 0;
    bool     has_covariance       = false;
    double   spectral_energy      = 0.0;
    double   max_eigenvalue       = 0.0;
    double   stable_rank          = 0.0;
    double   participation_ratio  = 0.0;
    double   effective_rank       = 0.0;
    double   anisotropy           = 0.0; // 1 - PR / ambient, in [0, 1]
    double   mean_principal_angle = 0.0;
    double   principal_overlap    = 0.0; // mean cos^2(angle), in [0, 1]
    double   grassmann_distance   = 0.0; // sqrt(sum angle^2)
    double   holonomy_normalized  = 0.0; // min(holonomy / pi, 1)
    double   sensitivity_normalized = 0.0; // s / (1 + s), in [0, 1)
};

// Validates a signature. On failure *reason is a stable tag:
// "NODATA:missing-geometry", "NODATA:non-finite" or "NODATA:invalid-input".
bool kv_geom_signature_valid(
        const KvGeomLatentSignature & sig,
        const char ** reason = nullptr) noexcept;

// Derives metrics. Fails closed (out reset) on an invalid signature.
bool kv_geom_derive_metrics(
        const KvGeomLatentSignature & sig,
        KvGeomDerivedMetrics & out,
        const char ** reason = nullptr) noexcept;

// Non-negative combination weights for the importance score.
struct KvGeomImportanceWeights {
    double effective_dimension = 0.30;
    double participation       = 0.20;
    double subspace            = 0.20;
    double holonomy            = 0.15;
    double attention           = 0.15;
};

// Deterministic importance in [0, 1]. Returns 0 when the weight sum is not
// positive. Low effective dimension, low participation ratio, low subspace
// overlap (large principal angles), high holonomy and high attention
// sensitivity all increase importance.
double kv_geom_importance(
        const KvGeomDerivedMetrics & metrics,
        const KvGeomImportanceWeights & weights) noexcept;

// -----------------------------------------------------------------------------
// Unit constraints
// -----------------------------------------------------------------------------

enum class KvGeomRateKind : uint8_t {
    BitRate    = 0,
    Rank       = 1,
    TensorRank = 2,
    Lossless   = 3,
};

const char * kv_geom_rate_kind_name(KvGeomRateKind kind) noexcept;

struct KvGeomUnitConstraints {
    uint8_t min_bits = 2;
    uint8_t max_bits = 8;

    // Optional bit ladder; empty means every integer in [min_bits, max_bits].
    std::vector<uint8_t> allowed_bits;

    // Optional low-rank family. A rank rung of rank r costs
    // rank_unit_bytes * r (+ the unit overhead).
    bool     allow_rank      = false;
    uint32_t rank_min        = 8;
    uint32_t rank_max        = 64;
    uint32_t rank_step       = 8;
    uint64_t rank_unit_bytes = 0;

    // Optional tensor-rank family, same cost convention.
    bool     allow_tensor      = false;
    uint32_t tensor_min        = 8;
    uint32_t tensor_max        = 32;
    uint32_t tensor_step       = 8;
    uint64_t tensor_unit_bytes = 0;

    // Lossless (raw IEEE-754) rung.
    bool allow_lossless = true;

    // A pinned unit must use exactly the pinned rung. Pinning overrides the
    // sensitive floor but must still be feasible under the other constraints.
    bool           pinned      = false;
    KvGeomRateKind pinned_kind = KvGeomRateKind::BitRate;
    uint8_t        pinned_bits = 8;
    uint32_t       pinned_rank = 0;

    // Force the lossless rung (rights/quality guard).
    bool require_lossless = false;

    // Byte floor/ceiling applied after rung construction. 0 = unbounded.
    uint64_t min_bytes = 0;
    uint64_t max_bytes = 0;
};

// Unit identities must be unique within one planning request.
struct KvGeomUnit {
    KvGeomUnitId id{};
    bool         present = true; // false -> NODATA:missing-unit
    uint64_t     elements = 0;   // scalar values stored by the unit, > 0
    uint64_t     overhead_bytes = 0;

    KvGeomLatentSignature geometry{};
    KvGeomUnitConstraints constraints{};

    // Explicit attention-critical guard, in addition to the importance
    // threshold in the planner config.
    bool attention_critical = false;
};

// -----------------------------------------------------------------------------
// Planner configuration
// -----------------------------------------------------------------------------

enum class KvGeomPlanMethod : uint8_t {
    Greedy        = 0,
    Lagrangian    = 1,
    WaterFilling  = 2,
    Uniform       = 3,
    Static        = 4,
    GeometryBlind = 5,
};

const char * kv_geom_plan_method_name(KvGeomPlanMethod method) noexcept;

struct KvGeomPlannerConfig {
    // Global budget. When target_compression_ratio > 0 as well, the smaller
    // derived budget wins. A ratio must be >= 1.
    uint64_t total_byte_budget     = 0;
    double   target_compression_ratio = 0.0;

    // Raw element width used for raw_bytes and the ratio budget (fp16 = 16).
    uint32_t raw_bits_per_element = 16;

    KvGeomPlanMethod        method = KvGeomPlanMethod::Greedy;
    KvGeomImportanceWeights weights{};

    // Objective weight: w_i = base_weight + importance_gain * importance_i.
    double base_weight     = 1.0;
    double importance_gain = 4.0;

    // Attention-critical protection. Units with importance >= threshold (or an
    // explicit critical flag) are held at >= sensitive_min_bits when they
    // expose bit rungs, and >= sensitive_min_rank on rank-like rungs.
    double  sensitive_threshold = 0.75;
    uint8_t sensitive_min_bits  = 4;
    uint32_t sensitive_min_rank = 0;

    // Fixed bit rate for the static control.
    uint8_t static_bits = 4;

    // When > 0, an attention-critical unit whose best compressed rung error
    // exceeds this threshold is forced to the lossless rung when it fits.
    // 0 disables the guard.
    double lossless_guard_error = 0.0;

    // Importance spread at or below this is treated as isotropic geometry.
    double isotropic_spread_threshold = 1e-9;

    // Tolerance for the matched comparison classification.
    double compare_tolerance = 1e-9;

    // Bounds.
    uint32_t max_units           = 4096;
    uint32_t max_rungs_per_unit  = 256;
};

// Validates the configuration. On failure *reason is a stable tag.
bool kv_geom_config_valid(
        const KvGeomPlannerConfig & cfg,
        const char ** reason = nullptr) noexcept;

// -----------------------------------------------------------------------------
// Status
// -----------------------------------------------------------------------------

enum class KvGeomStatus : int32_t {
    Ok                     = 0,
    RedImpossibleBudget    = 2,
    RedConstraintConflict  = 3,
    NoDataMissing          = -1,
    NoDataNonFinite        = -2,
    NoDataInvalid          = -3,
    NoDataTampered         = -4,
    NoDataEmpty            = -5,
    NoDataNoCommonRate     = -6,
    NoDataOversized        = -7,
};

// Stable reason token: "OK", "RED:..." or "NODATA:...".
const char * kv_geom_status_reason(KvGeomStatus status) noexcept;

inline bool kv_geom_status_ok(KvGeomStatus status) {
    return status == KvGeomStatus::Ok;
}

// Execution-class tag; never contains a quantum or spacetime claim.
const char * kv_geom_execution_class() noexcept;

// -----------------------------------------------------------------------------
// Plan and receipt
// -----------------------------------------------------------------------------

struct KvGeomUnitAllocation {
    KvGeomUnitId   id{};
    KvGeomRateKind kind = KvGeomRateKind::BitRate;
    uint8_t        bits = 0; // BitRate rungs only
    uint32_t       rank = 0; // Rank / TensorRank rungs only
    uint64_t       bytes = 0;
    double         error = 0.0;
    double         importance = 0.0;
    double         weight = 0.0;
    double         weighted_error = 0.0;
    bool           pinned = false;
    bool           protected_unit = false;
    bool           lossless_fallback = false;
};

struct KvGeomPlan {
    KvGeomStatus status = KvGeomStatus::NoDataInvalid;
    const char * reason = "NODATA:invalid-input";

    KvGeomPlanMethod method = KvGeomPlanMethod::Greedy;
    bool             geometry_informative = false;

    std::vector<KvGeomUnitAllocation> allocations;

    uint64_t byte_budget    = 0;
    uint64_t raw_bytes      = 0;
    uint64_t total_bytes    = 0;
    uint64_t total_elements = 0;

    double compression_ratio    = 0.0; // raw_bytes / total_bytes
    double total_error          = 0.0;
    double total_weighted_error = 0.0;
    double retention            = 0.0; // 1 - weighted_error / weight_sum
    double mean_effective_bits  = 0.0; // 8 * total_bytes / total_elements
    uint32_t units              = 0;

    std::string plan_digest;
    std::string receipt_digest;

    const char * execution_class = "classical-cpu-deterministic-synthetic";
};

// Canonical plan bytes (does not include either digest).
std::string kv_geom_plan_canonical(const KvGeomPlan & plan);

// Recomputes the plan and receipt digests and compares them.
bool kv_geom_verify_receipt(const KvGeomPlan & plan);

// Ok when the receipt verifies, NoDataTampered otherwise.
KvGeomStatus kv_geom_integrity_status(const KvGeomPlan & plan);

// -----------------------------------------------------------------------------
// Planning entry points
// -----------------------------------------------------------------------------

// Geometry-aware allocation using cfg.method (Greedy/Lagrangian/WaterFilling).
// Falls back exactly to the uniform control when the geometry importance
// spread is at or below cfg.isotropic_spread_threshold.
KvGeomPlan kv_geom_plan(
        const std::vector<KvGeomUnit> & units,
        const KvGeomPlannerConfig & cfg);

// Matched control: one common bit rate for every non-pinned unit (the highest
// that fits), pinned units fixed. NODATA:no-common-rate when the units share
// no bit rung.
KvGeomPlan kv_geom_plan_uniform(
        const std::vector<KvGeomUnit> & units,
        const KvGeomPlannerConfig & cfg);

// Matched control: static fixed bit rate (cfg.static_bits), degraded by lowest
// importance only when the budget requires it, pinned units fixed.
KvGeomPlan kv_geom_plan_static(
        const std::vector<KvGeomUnit> & units,
        const KvGeomPlannerConfig & cfg);

// Matched control: equal importance weights over the same feasible rungs and
// error model, isolating the value of the geometry-derived importance signal.
KvGeomPlan kv_geom_plan_geometry_blind(
        const std::vector<KvGeomUnit> & units,
        const KvGeomPlannerConfig & cfg);

// -----------------------------------------------------------------------------
// Matched comparison
// -----------------------------------------------------------------------------

struct KvGeomComparison {
    bool         comparable = false;
    const char * reason = "NODATA:not-comparable";

    // Own-objective weighted errors (each plan's own weights), informational.
    double error_geometry = 0.0;
    double error_uniform  = 0.0;
    double error_static   = 0.0;
    double error_blind    = 0.0;

    // Common-objective scores: every plan is re-scored with the geometry
    // plan's per-unit weights, so allocations are compared on one objective.
    double score_geometry = 0.0;
    double score_uniform  = 0.0;
    double score_static   = 0.0;
    double score_blind    = 0.0;

    double ratio_vs_uniform = 1.0; // geometry / control, < 1 is better
    double ratio_vs_static  = 1.0;
    double ratio_vs_blind   = 1.0;

    uint64_t bytes_geometry = 0;
    uint64_t bytes_uniform  = 0;
    uint64_t bytes_static   = 0;
    uint64_t bytes_blind    = 0;

    // A win requires a successful geometry plan that is geometry-informative,
    // uses no more bytes than the control, and has a strictly lower weighted
    // error beyond the tolerance.
    bool geometry_beats_uniform = false;
    bool geometry_beats_static  = false;
    bool geometry_beats_blind   = false;

    // Honest equality: both plans succeeded and the weighted errors agree
    // within the tolerance.
    bool geometry_equal_uniform = false;
    bool geometry_equal_static  = false;
    bool geometry_equal_blind   = false;
};

KvGeomComparison kv_geom_compare(
        const KvGeomPlan & geometry,
        const KvGeomPlan & uniform,
        const KvGeomPlan & static_control,
        const KvGeomPlan & blind,
        double tolerance = 1e-9);

// Convenience: runs the geometry plan and all three controls, then compares.
struct KvGeomControlSuite {
    KvGeomPlan       geometry;
    KvGeomPlan       uniform;
    KvGeomPlan       static_control;
    KvGeomPlan       blind;
    KvGeomComparison comparison;
};

KvGeomControlSuite kv_geom_plan_with_controls(
        const std::vector<KvGeomUnit> & units,
        const KvGeomPlannerConfig & cfg);

} // namespace kvgeom
} // namespace cyber_llama
