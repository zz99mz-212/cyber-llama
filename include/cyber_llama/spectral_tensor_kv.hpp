#pragma once

// Adaptive Spectral-Tensor Residual KV ("ASTR-KV"), a clean-room classical
// CPU codec for KV-cache blocks (tokens x dim row-major float matrices).
//
// Pipeline (all deterministic, C++17 standard library only):
//   1. Per-block orthogonal Walsh-Hadamard spectral transform on column
//      chunks of power-of-two size B (padded_dim = ceil(dim/B)*B).
//   2. Weighted low-rank SVD tensor core (deterministic randomized SVD with
//      seeded subspace iteration and Jacobi eigendecomposition of the small
//      Gram matrix). Optional per-token salience weights re-weight the rows
//      during factorization and steer the error objective.
//   3. Error-budgeted scalar quantization of the spectral residual, with a
//      per-chunk symmetric scale and a selectable bit width from the ladder.
//   4. Deterministic search over (block_size, rank, residual_bits) under a
//      maximum weighted relative Frobenius error budget and/or a minimum
//      compression-ratio target.
//   5. Exact lossless raw fallback for outliers, high byte entropy, forced
//      lossless requests, or when no compressed candidate can satisfy the
//      constraints. The raw payload is the original IEEE-754 binary32 bits
//      and decodes bit-identically.
//
// Wire format (little-endian, self-describing, fail-closed), 96-byte header:
//   [ 0.. 4) magic "ASTR"
//   [ 4.. 6) version = 1 (u16)
//   [ 6]     codec: 0 = compressed spectral-tensor-residual, 1 = raw lossless
//   [ 7]     flags: bit0 spectral WHT, bit1 salience-weighted encode
//   [ 8..12) tokens (u32)
//   [12..16) dim (u32)
//   [16..20) padded_dim (u32)
//   [20..22) block_size (u16, 0 for raw)
//   [22..24) rank (u16, 0 for raw)
//   [24]     residual_bits (u8, 0 = no residual)
//   [25]     fallback_reason (u8, AstrFallbackReason; 0 for compressed)
//   [26..28) reserved0 = 0
//   [28..32) header_bytes = 96
//   [32..40) payload_bytes (u64)
//   [40..48) uncompressed_bytes = tokens*dim*4 (u64)
//   [48..56) checksum = FNV-1a 64 over header[0..48) || header[56..64) || payload
//   [56..64) reserved1 = 0
//   [64..96) sha256 = SHA-256 over header[0..64) || payload
//
// Compressed payload:
//   u_core: tokens x rank f32 row-major (row-unscaled left singular vectors
//           already absorbed with singular values)
//   v_core: rank x padded_dim f32 row-major (right singular vectors)
//   if residual_bits > 0, for each token row and each column chunk of
//   block_size: f32 scale (symmetric max-abs), then block_size codes of
//   residual_bits bits each (LSB-first packing, offset code = q + qmax).
//
// Raw payload: tokens x dim f32 in original order (bit-exact).
//
// Classical honesty: this is a classical CPU numerical-linear-algebra and
// scalar-quantization codec. There is no quantum algorithm, no quantum
// speedup claim, and no hardware claim. Stats on synthetic fixtures in tests
// are synthetic proof obligations, not model-quality claims.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "cyber_llama/spectral_kernels.hpp"

namespace cyber_llama {
namespace astr {

constexpr size_t   kAstrHeaderBytes    = 96;
constexpr uint16_t kAstrWireVersion    = 1;
constexpr uint32_t kAstrMaxRank        = 64;
constexpr uint32_t kAstrMaxElements    = 1024u * 1024u; // bounded encode/decode
constexpr uint32_t kAstrMaxTokens      = 65536u;
constexpr uint32_t kAstrMaxDim         = 65536u;
constexpr uint32_t kAstrMaxBlockSize   = 64u;
constexpr uint32_t kAstrMaxOversample  = 32u;
constexpr uint32_t kAstrMaxPowerIters  = 16u;

// -----------------------------------------------------------------------------
// Typed status / NODATA / RED reasons
// -----------------------------------------------------------------------------

enum class AstrStatus : int32_t {
    Ok                        = 0,
    InvalidArgument           = -1,
    InvalidConfig             = -2,
    EmptyInput                = -3,
    ShapeMismatch             = -4,
    NonFiniteInput            = -5,
    InvalidWeights            = -6,
    OverflowLimit             = -7,
    ErrorBudgetUnsatisfiable  = -8,
    TargetRatioUnsatisfiable  = -9,
    TruncatedWire             = -10,
    BadMagic                  = -11,
    UnsupportedVersion        = -12,
    UnsupportedCodec          = -13,
    MalformedHeader           = -14,
    PayloadSizeMismatch       = -15,
    ChecksumMismatch          = -16,
    ShaMismatch               = -17,
    MalformedPayload          = -18,
    DimensionMismatch         = -19,
    DecodeNonFinite           = -20,
    DecodeOverflow            = -21,
};

// "OK" or "NODATA:<reason>" / "RED:<reason>". Never asserts a pass for a
// failure and never renders a failure as zero.
const char * astr_status_reason(AstrStatus status);
const char * astr_status_reason(int32_t rc);
inline bool astr_status_ok(AstrStatus s) { return s == AstrStatus::Ok; }

enum class AstrFallbackReason : uint8_t {
    None                 = 0,
    NoFeasibleCandidate  = 1,
    OutlierScore         = 2,
    HighEntropy          = 3,
    ForcedLossless       = 4,
    CompressedNotSmaller = 5,
};

const char * astr_fallback_reason_name(AstrFallbackReason reason);

// Execution-class tag; classical CPU implementation only.
const char * astr_execution_class();

// -----------------------------------------------------------------------------
// Deterministic hash primitives (used by wire integrity and receipts)
// -----------------------------------------------------------------------------

uint64_t astr_fnv1a64(const uint8_t * data, size_t len);
void     astr_sha256(const uint8_t * data, size_t len, uint8_t out[32]);
std::string astr_sha256_hex(const uint8_t * data, size_t len);

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

struct AstrConfig {
    uint32_t max_rank      = 16;
    uint32_t min_rank      = 0;
    // Error budget mode: if enforce_error_budget is true, the measured
    // weighted relative Frobenius error must be <= max_rel_error.
    bool     enforce_error_budget = true;
    double   max_rel_error = 0.05; // [0, 1]
    // Ratio target mode: if target_ratio > 1.0, selected candidate must reach
    // compression_ratio >= target_ratio (minimal error among feasible).
    double   target_ratio  = 0.0;
    // Include/allow exact raw fallback.
    bool     lossless_fallback  = true;
    bool     force_lossless     = false;
    bool     lossless_on_outlier_or_high_entropy = true;
    double   outlier_score_threshold = 64.0;
    double   high_entropy_bits       = 7.75;
    // Search space (canonicalized/deduped internally).
    std::vector<uint32_t> block_sizes = { 8u, 16u, 32u, 64u };
    std::vector<uint8_t>  bit_ladder  = { 0u, 2u, 4u, 6u, 8u };
    uint32_t svd_oversample = 4;
    uint32_t svd_power_iters = 2;
    uint64_t seed = 0x9E3779B97F4A7C15ULL;
};

// True iff all config fields are self-consistent and within bounded limits.
bool astr_config_valid(const AstrConfig & cfg);

// -----------------------------------------------------------------------------
// Stats / deterministic receipts
// -----------------------------------------------------------------------------

struct AstrStats {
    uint32_t tokens    = 0;
    uint32_t dim       = 0;
    uint32_t padded_dim = 0;
    uint16_t rank_used = 0;
    uint16_t block_size = 0;
    uint8_t  bits_used = 0;
    bool     lossless  = false;
    bool     spectral_used = false;
    bool     weighted  = false;
    bool     error_measured = false;
    bool     bound_ok  = false;
    double   rel_frobenius_error = 0.0;           // weighted if weighted
    double   unweighted_rel_frobenius_error = 0.0;
    double   compression_ratio = 0.0;             // raw bytes / wire bytes
    uint64_t wire_bytes = 0;
    uint64_t payload_bytes = 0;
    double   outlier_score = 0.0;
    double   byte_entropy = 0.0;
    uint32_t candidates_evaluated = 0;
    AstrFallbackReason fallback_reason = AstrFallbackReason::None;
};

struct AstrReceipt {
    AstrStatus  status = AstrStatus::InvalidArgument;
    std::string reason;          // "OK" or typed "NODATA:*"/"RED:*"
    std::string wire_sha256_hex; // SHA-256 of the full wire byte string
    uint64_t checksum = 0;
    uint64_t wire_bytes = 0;
    uint64_t payload_bytes = 0;
    uint32_t tokens = 0;
    uint32_t dim = 0;
    uint32_t padded_dim = 0;
    uint32_t block_size = 0;
    uint32_t rank = 0;
    uint32_t bits = 0;
    bool     lossless = false;
    bool     weighted = false;
    AstrFallbackReason fallback_reason = AstrFallbackReason::None;
};

// Validates the wire envelope (header, checksum, SHA) and emits a
// deterministic receipt. Does not claim decoded payload finiteness.
AstrReceipt astr_make_receipt(const std::vector<uint8_t> & wire);

// Canonical single-line deterministic rendering of a receipt.
std::string astr_receipt_line(const AstrReceipt & receipt);

// -----------------------------------------------------------------------------
// Encode / decode
// -----------------------------------------------------------------------------

// Compresses a tokens x dim row-major float block into `out`.
// `weights` is optional: when non-null it must point to `tokens` finite,
// strictly-positive salience weights used both for the weighted low-rank core
// and for the weighted relative error objective.
// Returns 0 on success or a negative AstrStatus code. `out` is cleared on
// failure; `stats` is optional and populated on success.
int32_t astr_kv_compress(
        const float         * block,
        uint32_t              tokens,
        uint32_t              dim,
        const float         * weights,
        const AstrConfig    & cfg,
        std::vector<uint8_t> & out,
        AstrStats           * stats = nullptr);

// Decompresses `wire` into `out` (tokens x dim row-major). `out_tokens` and
// `out_dim` are optional. Fails closed on malformed/truncated/tampered wire
// and on non-finite decoded values. `out` is cleared on failure. Decode stats
// report header metadata only: error_measured is false and bound_ok is false.
int32_t astr_kv_decompress(
        const uint8_t       * wire,
        size_t                wire_len,
        std::vector<float>  & out,
        uint32_t            * out_tokens = nullptr,
        uint32_t            * out_dim = nullptr,
        AstrStats           * stats = nullptr);

// Additive dispatch hooks: identical wire format and behavior, with an
// explicit spectral-kernels dispatch choice for the per-block Walsh-Hadamard
// transforms (default entry points above use spectral_kernels::Kernel::Auto).
// Unsupported block sizes or kernel failures fall back to the scalar path.
int32_t astr_kv_compress_with_kernel(
        const float         * block,
        uint32_t              tokens,
        uint32_t              dim,
        const float         * weights,
        const AstrConfig    & cfg,
        spectral_kernels::Kernel kernel,
        std::vector<uint8_t> & out,
        AstrStats           * stats = nullptr);
int32_t astr_kv_decompress_with_kernel(
        const uint8_t       * wire,
        size_t                wire_len,
        spectral_kernels::Kernel kernel,
        std::vector<float>  & out,
        uint32_t            * out_tokens = nullptr,
        uint32_t            * out_dim = nullptr,
        AstrStats           * stats = nullptr);

} // namespace astr
} // namespace cyber_llama
