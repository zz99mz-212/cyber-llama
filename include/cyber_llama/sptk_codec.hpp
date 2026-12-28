// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module sptk_codec; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: workspace-inspired-concept.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// Clean-room deterministic SPTK / VW-LRC KV codec prototype (R245).
//
// SPTK = "spectral phase-space token kernel"; VW-LRC = "Vlasov water-filled
// lattice-residual codec".  This is a CLASSICAL CPU numerical codec for a
// bounded KV micro-tile A in R^{rows x cols}.  The names are mathematical
// analogies only: there is no plasma, no physical phase space, no quantum
// algorithm and no quantum speedup here.  Everything is ordinary linear
// algebra, statistics and bit packing over the C++17 standard library.
//
// Method (focused viable subset of R65 section 4):
//   S1  orthogonal preconditioner: 2-D normalized Hadamard, or DCT-II on the
//       token axis plus Hadamard on the channel axis (identity is the control).
//   S2  spectral energy density rho[k,j] = |Ahat[k,j]|^2 / sum, with token and
//       channel marginals, second moments kappa_t / kappa_d, a fitted isotropic
//       Maxwellian reference rho_M(u,v) = exp(-(u^2+v^2)/2)/(2 pi), a robust
//       suprathermal tail mask, participation ratio, entropy, chi^2 divergence,
//       excess kurtosis before/after tail removal and a rank-r collective
//       energy fraction.  Degenerate spectra are typed
//       NODATA:phase-space-degenerate.
//   S3  deterministic low-rank PCA base by bounded subspace iteration (rank 0
//       is the mandatory control); the base is stored as fp16 factors and the
//       certificate uses the stored factors, never the unquantized ones.
//   S4  suprathermal exceptions: MAD thermal scale T_th = 1.4826*MAD, entries
//       with |R| > tau_out*T_th, phase-space tail cells first, capped, stored
//       as delta-varint indices plus fp16 values.
//   S5  sensitivity-weighted reverse water-filling over allocation units:
//           min sum_g w_g sigma_g^2 2^{-2 b_g}  s.t. sum_g n_g b_g <= B
//           b_g(nu) = clamp(0.5 log2(w_g sigma_g^2 / nu), b_min, b_max)
//       with bisection on nu and an exact integer greedy refinement.  Uniform
//       weights are the mandatory matched control.
//   S6  lattice residual with bounded error feedback, per unit:
//           y_i = x_i + d e_{i-1}, q_i = NearestLattice(y_i / s) s,
//           e_i = y_i - q_i
//       E8 = D8 union (D8 + 1/2) (Conway-Sloane parity construction), D4 =
//       checkerboard control, Z8 = cubic control, scalar = last resort.  The
//       encoder grows the scale until nothing clips; a surviving clip is
//       counted and never silently accepted.
//   S7  optional static byte-level RLE over the packed coordinate stream,
//       enabled only when it actually saves bytes (a flag records the choice).
//   S8  bounded deterministic candidate search over (transform, rank, lattice,
//       average bits): each candidate is encoded, decoded and measured exactly;
//       the winner is the smallest wire meeting the error budget, tie-broken by
//       (wire_bytes, rank, avg_bits, transform_id, lattice_id, ef_flag).
//   S9  optional periodic (Floquet-style) allocation schedule: the monodromy of
//       the diagonal per-stage operators A_l = I + eta diag(delta_l) is an
//       ordinary product of real numbers; a multiplier near -1 is ordinary
//       linear instability.  A subharmonic Fourier detector is provided too.
//   S10 exact encode-decode-measure certificate: e_cert is the sum of the
//       measured base, tail and residual Frobenius errors (triangle
//       inequality), so a certificate violation is a hard failure.
//   S11 self-describing SPTK container with FNV-1a 64 and dual SHA-256.
//
// Exact/lossless fallback: when the shape is not transformable, the metadata
// cannot be represented, the error budget is unsatisfiable, or the compressed
// wire is not smaller, the encoder emits a raw f32 record (codec = raw) that
// decodes bit-exactly.  Every fallback is counted and reason-tagged.
//
// Wire format (little-endian, self-describing, fail-closed), 144-byte header:
//   [  0..  4) magic        = "SPTK"
//   [  4..  6) version      = 1
//   [  6..  7) codec        = 0 compressed | 1 raw exact
//   [  7..  8) flags        = bit0 tail | bit1 base | bit2 error feedback
//                            | bit3 entropy RLE | bit4 spectral transform
//                            | bit5 raw fallback | bit6 search used
//   [  8.. 12) rows
//   [ 12.. 16) cols
//   [ 16.. 20) elements     = rows * cols
//   [ 20.. 24) base_rank
//   [ 24.. 28) tail_count
//   [ 28.. 32) group_size   = allocation unit elements
//   [ 32.. 36) num_groups
//   [ 36.. 40) avg_bits_q8  = residual payload bits per element * 8
//   [ 40]      lattice      = 0 E8 | 1 D4 | 2 Z8 | 3 scalar
//   [ 41]      transform    = 0 H2D | 1 DCT-token+H-channel | 2 identity
//   [ 42.. 44) reserved     = 0
//   [ 44.. 46) ef_gain_q16 (fixed point 1/65535)
//   [ 46.. 48) reserved     = 0
//   [ 48.. 56) payload_bytes
//   [ 56.. 64) raw_bytes    = elements * 4
//   [ 64.. 72) checksum     = FNV-1a 64 over header[0..64) || header[72..144)
//                            || payload
//   [ 72..104) raw SHA-256  = provenance of the original f32 bytes (verified
//                            after decode only for the raw exact codec)
//   [104..136) wire SHA-256 = over the header with this field zeroed, then
//                            the payload
//   [136..140) layer_id
//   [140..142) header_bytes = 144
//   [142..144) reserved     = 0
//
// Compressed payload sections, in order:
//   base   (flag bit1): rows*rank fp16 U, cols*rank fp16 V, rank*rank fp16 C
//   tail   (flag bit0): u32 count, count delta-varint indices (first absolute,
//          strictly increasing), count fp16 values
//   groups:             num_groups records { u8 bits, u8 tag, u16 scale_f16 }
//                       tag = 0 zero | 1 E8 | 2 D4 | 3 Z8 | 4 scalar
//   coords:             one packed coordinate stream for every non-zero group
//                       (bits-bit two's-complement integers, LSB-first, plus
//                       one coset bit per E8 sub-group), optionally byte-RLE
//                       (u32 uncompressed size, then u16 run, u8 value).
//
// Validation order: length -> magic -> version -> header bytes -> reserved ->
// shape/bounds arithmetic -> payload consistency -> checksum -> wire SHA ->
// section bounds -> group records -> packed coordinates -> decode ->
// finiteness -> raw SHA only for the raw exact codec.  Any single-byte tamper,
// truncation or trailing byte fails closed with a typed status.
//
// Typed absence: sptk_status_reason() renders "OK", "NODATA:<reason>" or
// "RED:<reason>".  Nothing silently succeeds, zeroes or guesses.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace sptk {

// -----------------------------------------------------------------------------
// Constants / hard bounds
// -----------------------------------------------------------------------------

constexpr uint8_t  kSptkMagic[4]        = {'S', 'P', 'T', 'K'};
constexpr uint16_t kSptkVersion         = 1;
constexpr size_t   kSptkHeaderBytes     = 144;
constexpr uint8_t  kSptkCodecCompressed = 0;
constexpr uint8_t  kSptkCodecRaw        = 1;

constexpr uint32_t kSptkMaxRows         = 4096;
constexpr uint32_t kSptkMaxCols         = 4096;
constexpr uint32_t kSptkMaxElements     = 1u << 20; // 1,048,576 floats
constexpr uint32_t kSptkMaxBaseRank     = 8;
constexpr uint8_t  kSptkMaxCoordBits    = 8;
constexpr uint8_t  kSptkMinNonzeroBits  = 2;
constexpr uint32_t kSptkMaxGroupSize    = 256;
constexpr uint32_t kSptkMaxSearchCandidates = 16;
constexpr uint64_t kSptkMaxPayloadBytes = 1ull << 31;

// Default deterministic parameters (frozen; R65 section 4.13).
constexpr double   kSptkDefaultTauTail  = 3.5;
constexpr double   kSptkDefaultTauOut   = 3.5;
constexpr uint32_t kSptkDefaultCollRank = 8;
constexpr float    kSptkDefaultEfGain   = 1.0f;

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------

enum class SptkStatus : int32_t {
    Ok                        = 0,
    InvalidArgument           = -1,
    InvalidConfig             = -2,
    ShapeMismatch             = -3,
    NonFiniteInput            = -4,
    SizeOverflow              = -5,
    TruncatedWire             = -6,
    TrailingBytes             = -7,
    BadMagic                  = -8,
    UnsupportedVersion        = -9,
    UnsupportedCodec          = -10,
    MalformedHeader           = -11,
    MalformedPayload          = -12,
    ChecksumMismatch          = -13,
    DigestMismatch            = -14,
    NonFiniteDecoded          = -15,
    ErrorBudgetUnsatisfiable  = -16,
    QuantizerOverflow         = -17,
    ResidualBoundViolated     = -18,
    UnsupportedShape          = -19,
    AllocationFailed          = -20,
};

const char * sptk_status_reason(SptkStatus status) noexcept;

inline bool sptk_ok(SptkStatus status) noexcept {
    return status == SptkStatus::Ok;
}

// "classical-cpu" - this prototype never claims an accelerator.
const char * sptk_execution_class() noexcept;

// -----------------------------------------------------------------------------
// Transforms / lattices
// -----------------------------------------------------------------------------

enum class SptkTransform : uint8_t {
    Hadamard2D    = 0, // H_rows A H_cols (normalized)
    DctTokenHadamard = 1, // DCT-II over tokens, Hadamard over channels
    Identity      = 2, // control
};

const char * sptk_transform_name(SptkTransform transform) noexcept;

enum class SptkLattice : uint8_t {
    E8     = 0,
    D4     = 1,
    Z8     = 2,
    Scalar = 3,
    Auto   = 255,
};

const char * sptk_lattice_name(SptkLattice lattice) noexcept;
uint32_t sptk_lattice_dim(SptkLattice lattice) noexcept;

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

struct SptkConfig {
    SptkTransform transform = SptkTransform::Hadamard2D;
    SptkLattice   lattice   = SptkLattice::E8;

    // Low-rank PCA base rank. 0 disables the base (mandatory control).
    uint32_t base_rank = 2;
    // Allocation unit in elements (multiple of the lattice sub-group dim).
    uint32_t group_size = 32;
    // Target residual payload bits per element (before metadata).
    uint8_t avg_bits = 4;
    uint8_t min_coord_bits = kSptkMinNonzeroBits;
    uint8_t max_coord_bits = kSptkMaxCoordBits;

    // Per-block relative Frobenius error budget, finite in [0, 1].
    double max_rel_error = 0.05;

    bool  error_feedback = true;
    float ef_gain = kSptkDefaultEfGain; // d in (0, 1]
    bool  entropy_rle = true;
    bool  lossless_fallback = true;
    bool  search = true;      // bounded deterministic candidate search
    bool  enable_tail = true;
    bool  enable_base = true;

    // Tail selector (S4).  tau_out * 1.4826 * MAD(|residual|).
    double tau_out = kSptkDefaultTauOut;
    // Phase-space tail mask (S2) feeds exception priority.
    double tau_tail = kSptkDefaultTauTail;
    uint32_t collective_rank = kSptkDefaultCollRank;

    uint32_t layer_id = 0;

    // Optional per-element attention-sensitivity weights in input layout
    // (rows*cols values).  Never stored in the wire.  nullptr = uniform
    // weights (the mandatory matched control).
    const float * sensitivity = nullptr;
};

bool sptk_config_valid(const SptkConfig & cfg, std::string * reason = nullptr);

// Number of allocation units: ceil(elements / group_size), 0 on overflow.
size_t sptk_group_count(size_t elements, uint32_t group_size) noexcept;

// -----------------------------------------------------------------------------
// Statistics / receipt
// -----------------------------------------------------------------------------

struct SptkStats {
    SptkStatus status = SptkStatus::Ok;

    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t elements = 0;

    bool lossless = false;      // raw exact codec
    bool transformed = false;   // spectral preconditioner applied
    bool base_used = false;
    bool tail_used = false;
    bool ef_used = false;
    bool rle_used = false;
    bool search_used = false;
    bool raw_fallback = false;

    SptkTransform transform = SptkTransform::Hadamard2D;
    SptkLattice   lattice   = SptkLattice::E8;

    uint32_t base_rank = 0;
    uint32_t tail_count = 0;
    uint32_t group_size = 0;
    uint32_t groups = 0;

    uint8_t min_bits_used = 0;
    uint8_t max_bits_used = 0;
    double  avg_bits = 0.0;

    uint64_t raw_bytes = 0;
    uint64_t payload_bytes = 0;
    uint64_t wire_bytes = 0;

    double bits_per_element_all_in = 0.0;
    double compression_ratio = 0.0; // raw_bytes / wire_bytes (higher better)
    double memory_ratio = 1.0;      // wire_bytes / raw_bytes

    double rel_frobenius_error = 0.0;
    double mae = 0.0;
    double max_abs_error = 0.0;
    double cosine = 0.0;

    double certificate = 0.0;
    bool   certificate_satisfied = true;

    uint32_t ef_clipped_groups = 0;
    double   cumulative_residual = 0.0;

    bool phase_space_available = false;

    uint8_t digest[32] = {}; // SHA-256 of the wire bytes
};

std::string sptk_stats_canonical(const SptkStats & stats);

// -----------------------------------------------------------------------------
// Encode / decode
// -----------------------------------------------------------------------------
//
// sptk_encode validates the input (finite, bounded shape), runs the bounded
// candidate search, measures every candidate exactly and writes the smallest
// wire that meets cfg.max_rel_error.  When no candidate fits it emits the raw
// exact fallback (if enabled) or fails with ErrorBudgetUnsatisfiable.  On any
// failure `wire` is cleared.
//
// sptk_decode validates the complete wire before producing output.  It never
// trusts the header independently of the payload.

SptkStatus sptk_encode(const float * a, uint32_t rows, uint32_t cols,
                       const SptkConfig & cfg,
                       std::vector<uint8_t> & wire,
                       SptkStats * stats = nullptr);

SptkStatus sptk_decode(const uint8_t * wire, size_t wire_len,
                       std::vector<float> & out,
                       SptkStats * stats = nullptr);

// -----------------------------------------------------------------------------
// Transform primitives (exposed for tests / integration)
// -----------------------------------------------------------------------------

SptkStatus sptk_transform_2d(const float * in, uint32_t rows, uint32_t cols,
                             SptkTransform transform, float * out);
SptkStatus sptk_inverse_transform_2d(const float * in, uint32_t rows,
                                    uint32_t cols, SptkTransform transform,
                                    float * out);

// -----------------------------------------------------------------------------
// Phase-space energy density (S2)
// -----------------------------------------------------------------------------

struct SptkPhaseSpaceParams {
    double tau_tail = kSptkDefaultTauTail;
    uint32_t collective_rank = kSptkDefaultCollRank;
    double floor_scale = 1e-6;
};

struct SptkPhaseSpaceDiagnostics {
    bool available = false;
    // Typed reason when !available: "phase-space-degenerate" or
    // "phase-space-nodata" (never a silent zero).
    const char * nodata_reason = nullptr;

    double kappa_token = 0.0;
    double kappa_channel = 0.0;
    double participation_ratio = 0.0;
    double entropy_bits = 0.0;
    double maxwell_chi2 = 0.0;
    double kurtosis_before = 0.0;
    double kurtosis_after = 0.0;
    double tail_energy_fraction = 0.0;
    double collective_energy_fraction = 0.0;
    uint32_t tail_cells = 0;
    uint32_t collective_rank = 0;
};

// Analyze already-transformed coefficients (rows x cols).  `tail_mask`, when
// non-null, receives one byte per cell (1 = suprathermal tail).
SptkStatus sptk_phase_space_from_coeffs(
    const float * coeffs, uint32_t rows, uint32_t cols,
    const SptkPhaseSpaceParams & params,
    SptkPhaseSpaceDiagnostics * out, uint8_t * tail_mask = nullptr);

// Transform then analyze.
SptkStatus sptk_phase_space(const float * a, uint32_t rows, uint32_t cols,
                            SptkTransform transform,
                            const SptkPhaseSpaceParams & params,
                            SptkPhaseSpaceDiagnostics * out,
                            uint8_t * tail_mask = nullptr);

// -----------------------------------------------------------------------------
// Water-filling allocator (S5)
// -----------------------------------------------------------------------------

struct SptkAllocGroup {
    double variance = 0.0; // measured residual variance sigma_g^2
    double weight = 1.0;   // attention-sensitivity weight w_g
    uint32_t size = 1;     // n_g elements
};

// Reverse water-filling.  Writes one integer bit width per group into
// bits_out (n_groups entries).  Returns Ok, or InvalidArgument for bad input,
// or ErrorBudgetUnsatisfiable when the budget cannot be distributed within
// [b_min, b_max].
SptkStatus sptk_reverse_waterfill(const SptkAllocGroup * groups,
                                  size_t n_groups, double total_bits,
                                  uint8_t b_min, uint8_t b_max,
                                  uint8_t * bits_out,
                                  double * nu_out = nullptr,
                                  double * used_bits_out = nullptr);

// -----------------------------------------------------------------------------
// Periodic (Floquet-style) allocation schedule (S9)
// -----------------------------------------------------------------------------

struct SptkMonodromyResult {
    double rho = 0.0;        // max |mu_j|
    double min_plus_one = 0.0; // min |mu_j + 1|
    bool stable = false;     // rho <= 1 + 1e-6 and min_plus_one >= 0.15
    uint32_t stages = 0;
    uint32_t period = 0;
};

// profiles is period x stages row-major: profiles[l*stages + s].
// A_l = I + eta diag(delta_l); M = A_{p-1} ... A_0 is diagonal, so its
// multipliers are products of ordinary real numbers.
SptkMonodromyResult sptk_monodromy(const double * profiles, uint32_t period,
                                   uint32_t stages, double eta);

// Fraction of the non-DC Fourier energy at bin period/2 (period-doubling
// detector). Returns 0 for invalid input.
double sptk_subharmonic_fraction(const double * sequence, size_t n,
                                uint32_t period);

// -----------------------------------------------------------------------------
// Attention-sensitivity error bound (S15 / R65 section 4.11)
// -----------------------------------------------------------------------------

struct SptkAttentionBound {
    double delta = 0.0;       // max_t |q . (k_hat_t - k_t)|
    double rel_key_error = 0.0; // max_t ||dk_t|| / ||k_t||
    double kl_bound = 0.0;    // delta^2 / 2 (Hoeffding)
    double tv_bound = 0.0;    // sqrt(kl_bound / 2)
    double l1_bound = 0.0;    // sqrt(2 kl_bound)
};

SptkStatus sptk_attention_bound(const float * q, const float * k,
                                const float * k_hat, uint32_t tokens,
                                uint32_t dim, SptkAttentionBound * out);

// Measured softmax KL(p || p_hat) for the same inputs (diagnostic / judge).
SptkStatus sptk_attention_kl(const float * q, const float * k,
                             const float * k_hat, uint32_t tokens,
                             uint32_t dim, double * kl_out);

// -----------------------------------------------------------------------------
// Hashing / receipt helpers
// -----------------------------------------------------------------------------

uint64_t sptk_fnv1a64(const uint8_t * data, size_t len) noexcept;
void sptk_sha256(const uint8_t * data, size_t len, uint8_t out[32]);
std::string sptk_sha256_hex(const void * data, size_t len);
std::string sptk_digest_hex(const uint8_t digest[32]);

} // namespace sptk
} // namespace cyber_llama
