// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module latent_geometry; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: external-paper-method.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// Classical latent-geometry kernels (Plan 47 / R58 "real degrees of freedom").
//
// This module is PURELY CLASSICAL numerical linear algebra on CPU:
//   - deterministic Jacobi eigensolver on the smaller Gram matrix,
//   - spectral summaries (rank, stable rank, participation ratio, effective
//     rank, explained energy, top energy fractions),
//   - a bounded-memory streaming tracker (ring of rows + EMA second-moment
//     sketch),
//   - principal angles / Grassmann distance between subspaces,
//   - bivector (exterior 2-form) plane energies of a square operator,
//   - orthogonal-Procrustes transport and cycle holonomy,
//   - active-vs-gauge degrees of freedom against a readout/unembedding slice,
//   - rank recommendations with an explicit Frobenius error bound.
//
// There is no quantum algorithm, no quantum speedup claim, and no physical
// spacetime-dimension claim here. "k = 12 / 66 planes" is a forensic projection
// lens, never a model constant. Every reduction reports the energy it explains;
// degenerate, empty and non-finite inputs fail closed with a typed status.
//
// Dependencies: C++17 standard library only (no llama/ggml headers).
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cyber_llama {
namespace geometry {

// -----------------------------------------------------------------------------
// Status / limits
// -----------------------------------------------------------------------------

// Fail-closed status. Negative values are errors; GeometryStatus::Ok is 0.
enum class GeometryStatus : int32_t {
    Ok                 = 0,
    InvalidArgument    = -1, // null pointer, bad config, mismatched shapes
    NonFiniteInput     = -2, // NaN/Inf in an input array
    EmptyInput         = -3, // zero rows/dims/spectrum
    Degenerate         = -4, // eigen-solver did not converge or rank 0
    RankUnachievable   = -5, // requested error bound cannot be met under cap
    DimensionTooLarge  = -6, // exceeds a documented hard cap
    Disabled           = -7, // opt-in seam not enabled (NODATA:geometry-wiring-disabled)
};

// Human-readable, stable reason string (e.g. "OK" or "NODATA:degenerate").
const char * geometry_status_reason(GeometryStatus status);

// Execution-class tag. Always the classical CPU tag for this module.
const char * geometry_execution_class();

// Hard caps. They bound memory and worst-case work; they are not model values.
constexpr uint32_t kMaxTopK            = 64;   // C(64,2) = 2016 bivector planes
constexpr uint32_t kMaxSpectralWorkDim = 1024; // min(n,d) for the Gram eigensolver
constexpr uint32_t kMaxTrackerDims     = 1024; // d cap for the streaming tracker
constexpr uint32_t kMaxTrackerSamples  = 65536;
constexpr uint32_t kMaxBivectorPlanes  = 4096;
// Element cap for n*d matrices handed to a single kernel (64M floats = 256 MiB).
constexpr uint32_t kMaxGeometryElements = 64u * 1024u * 1024u;

// -----------------------------------------------------------------------------
// 1. Spectral summary
// -----------------------------------------------------------------------------

struct GeometrySpectralConfig {
    bool     center            = false; // subtract the per-column mean
    uint32_t top_k             = 8;      // 1..kMaxTopK energy fractions
    double   rank_tolerance    = 1e-6;   // singular value relative to sigma_max
    uint32_t max_work_dim      = kMaxSpectralWorkDim; // cap on min(n,d)
    uint32_t max_jacobi_sweeps = 50;
};

// Spectrum of an n x d row-major matrix (singular values of the data, or of the
// centered data when cfg.center). The eigensolver runs on the Gram matrix of
// the smaller dimension, so cost is O(n*d*min(n,d) + min(n,d)^3) and memory is
// O(min(n,d)^2) plus the caller's data.
struct GeometrySpectralSummary {
    uint32_t rank                = 0;   // # sigma_i > rank_tolerance * sigma_max
    double   stable_rank         = 0.0; // sum(sigma_i^2) / sigma_max^2
    double   participation_ratio = 0.0; // (sum sigma_i^2)^2 / sum sigma_i^4
    double   effective_rank      = 0.0; // exp(entropy of normalized sigma_i^2)
    double   explained_energy    = 0.0; // sum_{i<=rank} sigma_i^2 / total energy
    double   total_energy        = 0.0; // sum sigma_i^2
    double   max_singular_value  = 0.0;
    std::vector<double> top_energy_fractions; // sigma_i^2 / total, descending
    uint32_t ambient_dim         = 0;   // d
    uint32_t n_samples           = 0;   // n
    bool     centered            = false;
};

// Fails closed (output reset) on null/empty/oversized input, non-finite values,
// bad config, or a non-converged eigensolver.
GeometryStatus spectral_summary(
        const float                 * data,
        uint32_t                      n,
        uint32_t                      d,
        const GeometrySpectralConfig & cfg,
        GeometrySpectralSummary     & out);

// -----------------------------------------------------------------------------
// 2. Streaming geometry tracker
// -----------------------------------------------------------------------------
//
// Bounded memory = max_samples * dims floats (ring of the most recent rows)
// + dims doubles (EMA mean) + dims^2 doubles (EMA second moment, optional).
// Deterministic: the same row sequence produces bit-identical state and output.
// The ring keeps the LAST max_samples rows; the EMA sketch keeps a decayed
// second moment over the whole stream.

struct GeometryTrackerConfig {
    uint32_t max_samples = 256;  // 1..kMaxTrackerSamples
    uint32_t max_dims    = 1024; // 1..kMaxTrackerDims
    uint32_t top_k       = 8;    // 1..kMaxTopK
    double   ema_decay   = 0.9;  // [0,1)
    bool     center      = true;
    bool     ema_sketch  = true;
};

class GeometryTracker {
public:
    GeometryTracker();
    explicit GeometryTracker(const GeometryTrackerConfig & config);

    const GeometryTrackerConfig & config() const { return cfg_; }
    GeometryStatus config_status() const { return cfg_status_; }

    // Appends one row. Fails closed without mutating state on null/zero dims,
    // dimension mismatch, non-finite values, or a dimension above max_dims.
    GeometryStatus add_row(const float * row, uint32_t dims);

    // Clears rows/EMA; keeps config and allocated ring capacity.
    void reset();

    uint64_t rows_seen() const { return rows_seen_; }
    uint32_t rows_stored() const { return stored_; }
    uint32_t dims() const { return dims_; }
    uint64_t memory_bytes() const;

    // Spectral summary over the ring rows (same contract as spectral_summary).
    GeometryStatus summary(GeometrySpectralSummary & out) const;

    // Spectral summary of the EMA second-moment sketch (covariance when
    // cfg.center). EmptyInput when the sketch is disabled or has no rows.
    GeometryStatus sketch_summary(GeometrySpectralSummary & out) const;

    // Top-k right singular directions of the ring rows, orthonormal, stored as
    // out[k'] rows of length dims (row-major). k' <= min(k, rank). Fails closed
    // on k == 0, k > kMaxTopK, empty tracker, or a zero-rank buffer.
    GeometryStatus basis(uint32_t k, std::vector<float> & out) const;

private:
    GeometryTrackerConfig cfg_;
    GeometryStatus        cfg_status_ = GeometryStatus::Ok;
    std::vector<std::vector<float>> ring_;
    size_t                ring_pos_ = 0; // next write slot
    uint32_t              stored_   = 0;
    uint32_t              dims_     = 0;
    uint64_t              rows_seen_ = 0;
    bool                  ema_started_ = false;
    std::vector<double>   ema_mean_;
    std::vector<double>   ema_gram_; // dims x dims, row-major second moment
};

// -----------------------------------------------------------------------------
// 3. Principal angles / Grassmann geometry
// -----------------------------------------------------------------------------
//
// Both subspaces are given as row-major direction matrices: a_count rows of
// length dims, b_count rows of length dims. With orthonormalize == true each set
// is orthonormalized by modified Gram-Schmidt first (rank deficiency fails
// closed); otherwise the caller promises orthonormal rows.

struct PrincipalAngles {
    uint32_t count = 0;              // min(a_count, b_count)
    std::vector<double> cosines;     // descending, clamped to [0,1]
    std::vector<double> angles_rad;  // acos(cosine), ascending
    double max_angle_rad     = 0.0;
    double grassmann_distance = 0.0; // sqrt(sum theta_i^2), geodesic
    double chordal_distance   = 0.0; // sqrt(sum sin(theta_i)^2)
};

GeometryStatus principal_angles(
        const float * a,
        uint32_t      a_count,
        const float * b,
        uint32_t      b_count,
        uint32_t      dims,
        bool          orthonormalize,
        PrincipalAngles & out);

// -----------------------------------------------------------------------------
// 4. Bivector / head-pair coupling
// -----------------------------------------------------------------------------
//
// For a k x k row-major operator A:
//   H = 0.5*(A + A^T)   (symmetric part)
//   S = 0.5*(A - A^T)   (skew / bivector part)
//   plane energy E_ij  = 2 * S_ij^2   for i < j, so sum E_ij = ||S||_F^2.
// plane_energies is row-major over the upper triangle (i<j, i outer, j inner),
// matching plane_pairs (2 entries per plane: i, j). k may be any value in
// [2, kMaxTopK]; k = 12 yields C(12,2) = 66 planes. This is a forensic lens.

struct BivectorCoupling {
    uint32_t k = 0;
    uint32_t plane_count = 0;         // C(k,2), capped by max_planes
    double   symmetric_norm = 0.0;   // ||H||_F
    double   skew_norm      = 0.0;   // ||S||_F
    double   total_norm     = 0.0;   // ||A||_F
    double   skew_fraction  = 0.0;   // skew_norm / max(total_norm, 1e-30)
    double   symmetry_ratio = 0.0;   // ||A + A^T||_F / (2*max(||A||_F,1e-30))
    uint32_t dominant_plane = 0;
    double   dominant_energy = 0.0;
    std::vector<double>   plane_energies;
    std::vector<uint32_t> plane_pairs;
};

GeometryStatus bivector_coupling(
        const float * a,
        uint32_t      k,
        uint32_t      max_planes,
        BivectorCoupling & out);

// -----------------------------------------------------------------------------
// 5. Layer holonomy / Procrustes transport
// -----------------------------------------------------------------------------
//
// Bases are row-major k x dims direction matrices (orthonormal rows). The
// orthogonal Procrustes map R (k x k) between consecutive bases minimizes
// ||R B_i - B_{i+1}||_F; it is R = U V^T for B_{i+1} B_i^T = U S V^T.
// holonomy_angle_rad uses acos((trace(R) - (k-2)) / 2), which is exact for a
// single-plane rotation and a documented summary otherwise; the Frobenius
// holonomy ||R - I||_F is exact. Identity path => 0.

struct ProcrustesTransport {
    uint32_t k = 0;
    std::vector<double> rotation; // k x k row-major
    double residual_frobenius = 0.0; // ||R B_i - B_{i+1}||_F
    double angle_rad = 0.0;
};

GeometryStatus procrustes_transport(
        const float * a,
        const float * b,
        uint32_t      k,
        uint32_t      dims,
        ProcrustesTransport & out);

struct HolonomySummary {
    uint32_t k = 0;
    uint32_t steps = 0;
    bool     closed = false;
    std::vector<double> cycle_rotation; // k x k row-major
    std::vector<double> step_angles_rad;
    double holonomy_frobenius = 0.0; // ||R_cycle - I||_F
    double holonomy_angle_rad = 0.0;
    double closure_residual  = 0.0; // ||R_cycle B_0 - B_last||_F (open chain)
};

// bases: n_bases consecutive k x dims blocks (row-major, block after block).
// closed == true composes the return transport from the last basis to the first
// as well (a cycle); closed == false reports the open-chain composition.
GeometryStatus layer_holonomy(
        const float * bases,
        uint32_t      n_bases,
        uint32_t      k,
        uint32_t      dims,
        bool          closed,
        HolonomySummary & out);

// -----------------------------------------------------------------------------
// 6. Active vs gauge degrees of freedom
// -----------------------------------------------------------------------------
//
// X is n x d row-major hidden samples; W is m x d row-major readout rows (for
// example an unembedding slice). The row space of W is the "active" subspace;
// its orthogonal complement is "gauge" (read-null). Variance fractions are
// trace ratios of the corresponding Gram matrices; effective ranks come from
// the same deterministic eigensolver. cfg.center centers X first.

struct ActiveGaugeDof {
    uint32_t hidden_samples = 0;
    uint32_t hidden_dims = 0;
    uint32_t readout_rank = 0;
    uint32_t hidden_rank = 0;
    double   total_variance = 0.0;
    double   active_variance = 0.0;
    double   gauge_variance = 0.0;
    double   active_fraction = 0.0;
    double   gauge_fraction = 0.0;
    double   hidden_effective_rank = 0.0;
    double   active_effective_rank = 0.0;
    double   gauge_effective_rank = 0.0;
};

GeometryStatus active_vs_gauge_dof(
        const float                 * x,
        uint32_t                      n,
        uint32_t                      d,
        const float                 * w,
        uint32_t                      m,
        const GeometrySpectralConfig & cfg,
        ActiveGaugeDof              & out);

// -----------------------------------------------------------------------------
// 7. Rank recommendation for MPS / CKV
// -----------------------------------------------------------------------------
//
// For singular values sigma_i and a rank r:
//   discarded_ratio(r) = 1 - sum_{i<=r} sigma_i^2 / sum_i sigma_i^2
// The Frobenius relative error of a rank-r truncation is sqrt(discarded_ratio),
// so the minimal feasible r satisfies discarded_ratio(r) <= max_rel_error^2.
// rank == 0 with GeometryStatus::RankUnachievable means no r <= cap satisfies
// the bound (or the tail is unknown for the fractions-only overload).
//
// Wiring (this module does not edit those modules): a caller in
// cyber_llama::mps (mps_kv.hpp, MpsKvConfig::max_rank) or
// cyber_llama::horizon (long_horizon_kv.hpp, CKV rank selection) can map
// rec.rank into its rank cap after checking rec.feasible, and use
// recommend_rank_matched_control() as the rank-equalized control (CW_47_09).

struct RankRecommendation {
    uint32_t rank = 0;
    uint32_t cap = 0;
    uint32_t spectrum_size = 0;
    double   max_rel_error = 0.0;
    double   discarded_energy_ratio = 1.0;
    double   retained_energy_ratio = 0.0;
    bool     feasible = false;
    bool     matched_control = false;
    bool     tail_unknown = false; // fractions-only overload, unprovable tail
};

GeometryStatus recommend_rank_from_spectrum(
        const double * singular_values,
        uint32_t       count,
        double         max_rel_error,
        uint32_t       cap,
        RankRecommendation & out);

// top_energy_fractions: f_i = sigma_i^2 / sum sigma^2 for the leading i, in
// descending order. The unobserved tail is unknown, so a recommendation is
// only returned when the observed prefix already certifies the bound.
GeometryStatus recommend_rank_from_fractions(
        const double * top_energy_fractions,
        uint32_t       count,
        double         max_rel_error,
        uint32_t       cap,
        RankRecommendation & out);

// Matched control: forces rank = 1 (when count >= 1) with the same error
// accounting, so a measured error can be compared against the bound at equal
// spectrum while the rank is pinned to the trivial model.
GeometryStatus recommend_rank_matched_control(
        const double * singular_values,
        uint32_t       count,
        double         max_rel_error,
        RankRecommendation & out);

// -----------------------------------------------------------------------------
// 8. Subspace steering (Plan 47 L4)
// -----------------------------------------------------------------------------
//
// Deterministic projection of a steering direction onto an orthonormal basis
// (for example GeometryTracker::basis() or the active-DOF row space from
// active_vs_gauge_dof), followed by removal of the base-hidden component and a
// hard norm cap ||delta|| <= max_norm_ratio * ||hidden||.
//
// Contract:
//   - basis is basis_count x dims row-major; direction and hidden are length
//     dims. Rows are re-orthonormalized with two-pass MGS when
//     cfg.reorthogonalize; rows whose residual falls below cfg.rank_tolerance
//     of their original norm are dropped and counted in effective_rank.
//   - cfg.enabled == false is the matched control: returns Ok with an all-zero
//     delta and result.disabled = true (inputs are still validated).
//   - A direction orthogonal to the basis (or fully removed by the hidden
//     projection) returns Ok with an all-zero delta and zero_projection = true;
//     it never silently steers.
//   - Zero hidden norm, zero direction norm or a rank-0 basis are Degenerate.
//   - Non-finite direction/basis/hidden values are NonFiniteInput; shape or
//     config errors are InvalidArgument; oversized dims are DimensionTooLarge.
//   - Identical inputs produce bit-identical out_delta (no RNG, no threading).
struct SubspaceSteerConfig {
    bool   enabled            = true;  // false => matched no-op control
    bool   reorthogonalize    = true;  // two-pass MGS over basis rows
    bool   project_out_hidden = true;  // remove the base-hidden component
    double max_norm_ratio     = 0.05;  // cap in [0, 1] of ||hidden||
    double rank_tolerance     = 1e-6;  // in [0, 1), basis independence
};

struct SubspaceSteerResult {
    uint32_t basis_count        = 0;
    uint32_t effective_rank     = 0;
    uint32_t dims               = 0;
    double   hidden_norm        = 0.0;
    double   direction_norm     = 0.0;
    double   projected_norm     = 0.0;
    double   applied_norm       = 0.0;
    double   norm_ratio         = 0.0; // applied_norm / hidden_norm
    double   residual_fraction  = 1.0; // ||direction - proj|| / ||direction||
    double   max_hidden_cosine  = 0.0; // |cos(delta, hidden)| after projection
    bool     clamped            = false;
    bool     disabled           = false;
    bool     zero_projection    = false;
};

GeometryStatus subspace_steer_direction(
        const float               * direction,
        uint32_t                    dims,
        const float               * basis,
        uint32_t                    basis_count,
        const float               * hidden,
        uint32_t                    hidden_len,
        const SubspaceSteerConfig & cfg,
        std::vector<float>        & out_delta,
        SubspaceSteerResult       & out);

// -----------------------------------------------------------------------------
// 9. Opt-in latent retrieval seam (N3b wiring of N3 H1 G-Retrieve)
// -----------------------------------------------------------------------------
//
// Deterministic associative retrieval over an explicit key/value store:
//   1. stream the `count` key vectors (double) into a bounded GeometryTracker
//      (rows cast to float exactly as in the N3 matched-control driver);
//   2. take the top `basis_rank` right singular directions as an orthonormal
//      basis and project the query onto that subspace (geometry denoising);
//   3. pick the key with the highest cosine to the denoised query (ties toward
//      the lowest index, strict greater-than) and return its stored value.
//
// This is a classical CPU numerical-linear-algebra seam. It is OPT-IN:
// `cfg.enabled == false` (the default) returns GeometryStatus::Disabled with
// reason "NODATA:geometry-wiring-disabled" and leaves outputs cleared, so
// existing callers/behavior are unchanged. No hidden-state capture, model
// training or live-accuracy claim is made here.
//
// Matched controls for cutwires / A-B tests:
//   - ShuffleBasis: deterministic coordinate permutation of the tracker basis
//     (structure destroyed, same budget).
//   - NoInfo: deterministic random-unit probe (same budget). The RNG consumes
//     a coordinate permutation first and then the probe, matching the frozen
//     N3 control semantics for a given cfg.control_seed.
enum class RetrievalControl : uint32_t {
    None         = 0,
    ShuffleBasis = 1,
    NoInfo       = 2,
};

const char * retrieval_control_name(RetrievalControl control);

struct LatentRetrievalConfig {
    bool             enabled     = false; // opt-in; false => Disabled
    uint32_t         basis_rank  = 4;     // requested tracker basis rank [1..kMaxTopK]
    bool             center      = false; // center tracker key rows
    RetrievalControl control     = RetrievalControl::None;
    uint64_t         control_seed = 0;    // SplitMix64 seed for control RNG
};

struct LatentRetrievalResult {
    GeometryStatus      status         = GeometryStatus::Disabled;
    uint32_t            selected_index = 0;
    uint32_t            basis_rank     = 0; // realized basis rows (<= basis size/dims)
    double              best_cosine    = 0.0;
    uint64_t            evaluations    = 0; // logical: count key reads + projection + write
    bool                control_applied = false;
    std::vector<double> denoised_query;     // projected probe used for nearest-key cosine
    std::vector<double> value;              // retrieved value copy (length dims)
};

// Fails closed (result reset, status set) on null pointers, empty input,
// oversized count/dims/product, non-finite values, or invalid config.
// Result.value and result.denoised_query are length dims on Ok.
GeometryStatus retrieve_latent_value(
        const double                  * keys,
        const double                  * values,
        uint32_t                        count,
        uint32_t                        dims,
        const double                  * query,
        const LatentRetrievalConfig   & cfg,
        LatentRetrievalResult         & out);

} // namespace geometry
} // namespace cyber_llama
