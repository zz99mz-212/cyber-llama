// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module physics_steer; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// Classical inference steering / mobilization prototype layered on the
// deterministic CPU physics kernels in native_physics.hpp.
//
// Scope: every mechanism here is a classical discrete algorithm executed on
// the CPU -- PDE gradient descent, finite-group holonomy, FFT spectral moments
// and complex matrix binding. No quantum state is prepared, no quantum speedup
// is claimed, and the lattice-gauge vocabulary ("plaquette", "holonomy") is an
// algebraic consistency analogy only.
//
// This header is pure numerical: it needs no llama_context and can be linked
// against the physics kernels alone.

#include "cyber_llama/native_physics.hpp"

#include <cstdint>
#include <vector>

namespace cyber_llama::steer {

// Typed outcome of every gate. RED is a contradiction (the plan is
// inconsistent); NODATA is a refusal (the plan cannot be scored honestly).
enum class Status : int32_t {
    Ok              = 0,
    InvalidArgument = -1,
    NonFinite       = -2,
    ShapeMismatch   = -3,
    RedInconsistent = -4,
    NoDataUncertain = -5,
    Tampered        = -6,
    KernelError     = -7,
};

const char * status_name(Status s) noexcept;
const char * status_tag(Status s) noexcept; // "OK", "RED:...", "NODATA:...", "ERR:..."

// ---------------------------------------------------------------------------
// 1. Syntergic field steering (classical discrete PDE relaxation)
// ---------------------------------------------------------------------------
struct RelaxConfig {
    uint32_t rows      = 0;
    uint32_t cols      = 0;
    float    coupling  = 0.5f;
    float    step      = 0.25f;
    uint32_t max_iters = 128;
    // Norm guard: ||phi_after|| <= max_norm_ratio * max(||phi_before||, ||source||).
    // The ratio is clamped to [1.0, 4.0]. The analytic PDE envelope for a
    // non-expansive minimizer is 1.0; 2.0 leaves float slack.
    double   max_norm_ratio = 2.0;
};

struct RelaxReport {
    Status   status                  = Status::InvalidArgument;
    double   energy_before           = 0.0;
    double   energy_after            = 0.0;
    double   final_grad_norm         = 0.0;
    double   contraction_rho         = 1.0; // < 1 means contraction (telemetry)
    uint32_t iters_run               = 0;
    double   norm_before             = 0.0;
    double   norm_after              = 0.0;
    bool     energy_non_increasing   = false;
    bool     norm_bounded            = false;
    bool     contracting             = false;
};

// Smooths / denoises the candidate steering vector `phi` toward the evidence
// energy field `source` on a rows x cols lattice via
// relax_syntergic_field(). Both vectors must hold exactly rows*cols finite
// values.
//
//   - ShapeMismatch  : size(phi) != rows*cols or size(source) != rows*cols
//   - NonFinite      : any NaN/Inf input, or a non-finite kernel result
//   - InvalidArgument: zero dimensions, coupling < 0, step <= 0, non-finite cfg
//   - RedInconsistent: the relaxation increased energy or broke the norm bound
//
// `phi` is committed only when Status::Ok is returned; on any other status the
// caller's vector is left untouched. Contraction ratio is reported, not gated.
Status relax_steering_vector(
        std::vector<float>       & phi,
        const std::vector<float> & source,
        const RelaxConfig        & cfg,
        RelaxReport              * out);

// ---------------------------------------------------------------------------
// 2. Wilson plaquette / contradiction gate
// ---------------------------------------------------------------------------
struct PlaquetteVerdict {
    Status status               = Status::InvalidArgument;
    double holonomy_trace       = 0.0;
    double contradiction_defect = 2.0; // 0 = perfectly consistent, 2 = maximally contradictory
    bool   consistent           = false;
};

// Scores the claim/evidence loop  U_ab U_bc U_cd^dagger U_da^dagger  with
// wilson_plaquette_score() in packed 4x4 complex mode (n_edges == 32).
// A closed loop has zero defect and passes; defect > max_defect is RED.
//
//   - InvalidArgument: max_defect outside [0, 2] or non-finite
//   - NonFinite      : any NaN/Inf link entry
Status gate_plaquette_loop(
        const physics::Ghrr4x4 & claim_ab,
        const physics::Ghrr4x4 & evidence_bc,
        const physics::Ghrr4x4 & claim_cd,
        const physics::Ghrr4x4 & evidence_da,
        double                   max_defect,
        PlaquetteVerdict       * out);

// ---------------------------------------------------------------------------
// 3. Spectral uncertainty guard
// ---------------------------------------------------------------------------
struct SpectralGuard {
    Status status             = Status::InvalidArgument;
    double flatness           = 0.0; // Wiener geometric/arithmetic mean in [0, 1]
    double entropy_bits       = 0.0; // Shannon entropy of the |x|^2 distribution
    double max_entropy_bits   = 0.0; // log2(n)
    double normalized_entropy = 0.0; // entropy_bits / max_entropy_bits
    bool   collapsed          = false; // flatness < min_flatness (peaked / prompt basin)
    bool   noise_like         = false; // flatness > max_flatness
    bool   accepted           = false;
};

// Gates a steering plan on the shape of a logit / evidence distribution.
// `samples` must hold a power-of-two count >= 2 (radix2_fft constraint).
//
//   - InvalidArgument: non-power-of-two size, or min/max flatness outside
//                      [0, 1] with min_flatness > max_flatness
//   - NonFinite      : any NaN/Inf sample
//   - NoDataUncertain: distribution is collapsed (peaked) or noise-like
//
// A zero-energy vector is reported as collapsed (flatness 0, entropy 0).
Status guard_spectral_basin(
        const std::vector<float> & samples,
        double                     min_flatness,
        double                     max_flatness,
        SpectralGuard            * out);

// ---------------------------------------------------------------------------
// 4. GHRR evidence binding (deterministic, non-commutative, tamper-evident)
// ---------------------------------------------------------------------------
struct EvidenceRecord {
    uint64_t         provenance = 0;
    physics::Ghrr4x4 key{};   // unit key derived deterministically from provenance
    physics::Ghrr4x4 bound{}; // value * key
};

// Deterministic U(4) key from provenance bits (fixed integer mix -> angles).
// Same provenance always yields the identical key.
physics::Ghrr4x4 evidence_key(uint64_t provenance) noexcept;

// bound = value * key. Returns NonFinite for non-finite value entries,
// InvalidArgument for a null output.
Status bind_evidence(
        uint64_t                provenance,
        const physics::Ghrr4x4 & value,
        EvidenceRecord         * out);

// Recovers value = bound * key^dagger. Also checks that rec.key is the unit
// key for rec.provenance, so a rewritten provenance/key is detected.
//
//   - InvalidArgument: null out or negative/non-finite max_residual
//   - NonFinite      : non-finite key/bound entries
//   - Tampered       : rec.key != evidence_key(rec.provenance) within max_residual
Status unbind_evidence(
        const EvidenceRecord & rec,
        physics::Ghrr4x4     * out_value,
        double                 max_residual);

// Unbinds rec and compares against `expected`. Detects tampering of either the
// key (provenance mismatch) or the bound payload (residual mismatch).
// out_residual (optional) receives ||recovered - expected||_F.
Status verify_evidence(
        const EvidenceRecord & rec,
        const physics::Ghrr4x4 & expected,
        double                 max_residual,
        double               * out_residual = nullptr);

// ---------------------------------------------------------------------------
// 5. Composite steering plan (mobilization prototype)
// ---------------------------------------------------------------------------
struct SteeringPlan {
    RelaxConfig        relax{};
    std::vector<float> steering; // candidate steering vector (mutated on success)
    std::vector<float> evidence; // evidence energy field
    std::vector<float> spectral; // logit / evidence probe, power-of-two
    physics::Ghrr4x4   claim_ab{};
    physics::Ghrr4x4   evidence_bc{};
    physics::Ghrr4x4   claim_cd{};
    physics::Ghrr4x4   evidence_da{};
    EvidenceRecord     record{};
    physics::Ghrr4x4   expected{};
    bool               check_record = false;
};

struct PlanConfig {
    double max_defect    = 0.05;
    double min_flatness  = 0.08;
    double max_flatness  = 0.98;
    double bind_residual = 1e-4;
};

struct PlanReport {
    Status            status          = Status::InvalidArgument;
    Status            evidence_status = Status::InvalidArgument;
    double            bind_residual   = 0.0;
    PlaquetteVerdict  plaquette{};
    SpectralGuard     spectral{};
    RelaxReport       relax{};
};

// Runs every gate in order -- evidence record, plaquette contradiction,
// spectral uncertainty, syntergic relaxation -- and aggregates the worst
// status with precedence:
//   InvalidArgument > KernelError > NonFinite > ShapeMismatch >
//   Tampered > RedInconsistent > NoDataUncertain > Ok
// All sub-reports are filled. plan.steering is committed only when the
// relaxation stage itself succeeds.
Status evaluate_steering_plan(
        SteeringPlan     & plan,
        const PlanConfig & cfg,
        PlanReport       * out);

} // namespace cyber_llama::steer
