// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module native_physics; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

#include <cstdint>

namespace cyber_llama::physics {

// Runtime SIMD dispatch telemetry (classical CPU AVX2+FMA vs scalar oracle).
struct DispatchStats {
    uint64_t avx2_calls;
    uint64_t scalar_calls;
    bool     cpu_has_avx2_fma;
};

DispatchStats dispatch_stats() noexcept;
void          reset_dispatch_stats() noexcept;

// ---------------------------------------------------------------------------
// 1. Syntergic Lattice Field Relaxation (classical discrete PDE descent)
//    E(phi) = 0.5 * sum_i (phi_i - source_i)^2
//           + 0.5 * coupling * sum_{(i,j) in E} (phi_i - phi_j)^2
// ---------------------------------------------------------------------------
struct SyntergicResult {
    double   energy_before;
    double   energy_after;
    double   final_grad_norm;
    double   contraction_rho;
    uint32_t iters_run;
};

// Returns 0 on success, negative on error:
//   -1: null phi or source pointer
//   -2: invalid dimensions, negative coupling, or non-positive step
//   -3: non-finite parameter or input value
//   -4: allocation failure
int32_t relax_syntergic_field(
    float*           phi,
    const float*     source,
    uint32_t         rows,
    uint32_t         cols,
    float            coupling,
    float            step,
    uint32_t         max_iters,
    SyntergicResult* out,
    bool             force_scalar = false);

// ---------------------------------------------------------------------------
// 2. GHRR 4x4 Complex Unitary Binding & Unbinding (row-major 4x4 matrix)
// ---------------------------------------------------------------------------
struct Ghrr4x4 {
    float re[16];
    float im[16];
};

Ghrr4x4 ghrr_identity() noexcept;
Ghrr4x4 ghrr_dagger(const Ghrr4x4& m) noexcept;

// Generates a genuine non-diagonal unitary U(4) matrix (diagonal phase matrix
// composed with a cascade of complex Givens rotations) so that distinct
// angles with mix != 0 yield non-commuting bindings: ||bind(A,B)-bind(B,A)||_F > 0.
Ghrr4x4 ghrr_from_angles(const float angles[4], float mix) noexcept;

// Computes A * B (non-commutative binding).
Ghrr4x4 ghrr_bind(const Ghrr4x4& a, const Ghrr4x4& b, bool force_scalar = false) noexcept;

// Computes bound * B^dagger (exact left/right inverse when B is unitary).
Ghrr4x4 ghrr_unbind(const Ghrr4x4& bound, const Ghrr4x4& b, bool force_scalar = false) noexcept;

// Frobenius norm ||A - B||_F accumulated in double precision.
double ghrr_frobenius_diff(const Ghrr4x4& a, const Ghrr4x4& b) noexcept;

// ---------------------------------------------------------------------------
// 3. Wilson Plaquette Holonomy Contradiction Detector (ABI v5 entry point)
//
// Packed layouts selected by n_edges:
//   - n_edges == 32: single 4x4 complex unitary Ghrr4x4 per edge
//     (16 real floats followed by 16 imaginary floats).
//   - n_edges > 0 && n_edges % 32 == 0: average across (n_edges / 32)
//     4x4 complex plaquettes.
//     U_loop = U1 * U2 * U3^dagger * U4^dagger
//     holonomy_trace = clamp(0.25 * Re Tr(U_loop), -1.0, 1.0)
//     contradiction_defect = 1.0 - holonomy_trace in [0.0, 2.0]
//   - n_edges > 0 && n_edges % 4 == 0: average across (n_edges / 4)
//     SU(2) unit-quaternion plaquettes (w, x, y, z).
//     q_loop = q1 * q2 * conj(q3) * conj(q4)
//     holonomy_trace = clamp(q_loop.w, -1.0, 1.0)
//     contradiction_defect = 1.0 - holonomy_trace in [0.0, 2.0]
//
// Returns 0 on success:
//   -1: null input or output pointer
//   -2: invalid n_edges (<= 0 or not divisible by 4)
//   -3: non-finite input value or degenerate zero quaternion
// ---------------------------------------------------------------------------
int32_t wilson_plaquette_score(
    const float* u1,
    const float* u2,
    const float* u3,
    const float* u4,
    int32_t      n_edges,
    double*      out_holonomy_trace,
    double*      out_contradiction_defect,
    bool         force_scalar = false);

// ---------------------------------------------------------------------------
// 4. Radix-2 Complex FFT & Wiener Spectral Flatness
// ---------------------------------------------------------------------------

// In-place forward radix-2 Cooley-Tukey FFT. n must be a power of 2 >= 2.
// Returns 0 on success, -1 null pointers, -2 invalid n, -3 non-finite input.
int32_t radix2_fft(
    float*   re,
    float*   im,
    uint32_t n,
    bool     force_scalar = false);

// Computes Wiener spectral flatness (geometric mean / arithmetic mean of
// power spectrum bins [0..n/2], clamped to [0, 1]).
// Pure sinusoid -> ~0.0; flat spectrum -> 1.0; white Gaussian noise -> ~0.56.
// Returns 0 on success, -1 null pointers, -2 invalid n, -3 non-finite input,
// -4 allocation failure.
int32_t wiener_spectral_flatness(
    const float* samples,
    uint32_t     n,
    double*      out_flatness,
    bool         force_scalar = false);

} // namespace cyber_llama::physics
