#pragma once

// Clean-room deterministic tensor-train (TT / matrix-product-state) KV tensor
// codec (R216).
//
// CLASSICAL ONLY: pure C++17 standard-library numerical linear algebra on the
// CPU. There is no quantum algorithm, no quantum speedup claim, no runtime
// randomness, no wall-clock dependence, no llama/ggml dependency and no ABI
// export change. All fixtures in the accompanying test are SYNTHETIC; a green
// unit test is a synthetic proof obligation, not a model-accuracy claim.
//
// What it does
//   * accepts a 3D KV tensor [d0, d1, d2] (e.g. [layers/heads, tokens, dim])
//     or a 2D matrix [rows, cols], with explicit reshape control:
//       AsGiven       - tensor stays 3D, matrix stays 2D
//       ForceMatrix   - 3D is reshaped to [d0*d1, d2] (mode 2, logical shape
//                       preserved on the wire), 2D stays 2D
//       ForceTensor3D - 2D input is rejected (shape mismatch)
//   * computes a bounded TT-SVD decomposition with a deterministic one-sided
//     Jacobi SVD (fixed sweep/pair order, deterministic sorting, no RNG);
//   * searches bond-rank allocations under relative-Frobenius and optional
//     max-abs error budgets plus an optional wire byte budget, choosing the
//     smallest feasible wire under the budgets (deterministic tie-breaks);
//   * optionally quantizes each core symmetrically to signed 8- or 16-bit
//     integer codes with per-core f32 scale; quantized candidate error is
//     measured on the exact decoded float reconstruction, never estimated
//     from a bound alone;
//   * emits a self-describing little-endian binary wire with zeroed reserved
//     fields, FNV-1a 64 checksum and SHA-256 digest, and fails closed on
//     tamper, truncation, trailing bytes, malformed header/payload, non-finite
//     values, bad ranks/shapes or overflow;
//   * supports an exact bit-preserving raw fallback (lossless) when no
//     compressed candidate is feasible and `lossless_fallback` is enabled;
//   * reports exact measured error/ratio stats and a SHA-256 receipt binding
//     input, wire, config and stats;
//   * exposes fixed-rank TT decompose/reconstruct and matched equal-byte
//     matrix / head-sharing f32 baselines for honest comparison tests.
//
// Typed absence / failure
//   Every failure renders as "NODATA:<reason>" (absence/invalid input/config)
//   or "RED:<reason>" (integrity, overflow, guard, unsatisfiable budget).
//   Success renders as "OK". A failure never renders as zero or a pass.
//
// Wire format (little-endian, header = 128 bytes):
//   [  0.. 4) magic "KVTT"
//   [  4.. 6) version u16 = 1
//   [  6]     codec (0 = TT compressed, 1 = raw lossless fallback)
//   [  7]     mode (0 = tensor3d, 1 = matrix2d, 2 = reshaped matrix)
//   [  8]     flags (bit0 quantized cores, bit1 lossless raw fallback)
//   [  9]     core_bits (0 f32, 8 int8 cores, 16 int16 cores)
//   [ 10..12) reserved0 = 0
//   [ 12..16) d0 logical/rows
//   [ 16..20) d1 logical/cols
//   [ 20..24) d2 logical (1 for matrix2d)
//   [ 24..28) rank0 (matrix rank, or first TT bond r0)
//   [ 28..32) rank1 (second TT bond r1; 0 for matrix)
//   [ 32..40) elements u64
//   [ 40..44) core_count (2 matrix, 3 tensor, 0 raw)
//   [ 44..48) reserved1 = 0
//   [ 48..56) payload_bytes u64
//   [ 56..64) uncompressed_bytes u64 (= elements * 4)
//   [ 64..72) checksum = FNV-1a 64 over header[0..64) || payload
//   [ 72..80) reserved2 = 0
//   [ 80..112) sha256 = SHA-256 over header[0..80) || payload
//   [112..128) reserved3 = 0
//
// Payload:
//   TT f32 cores:        each core's IEEE-754 binary32 values in core order
//                        (matrix: U_scaled [rows,r], V [r,cols];
//                         tensor: G0 [d0,r0], G1 [r0,d1,r1], G2 [r1,d2]).
//   TT quantized cores:  per core, f32 scale then codes (int8 or int16 LE).
//   raw fallback:        elements f32 values in original row-major order.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvtensor {

constexpr uint8_t  kKvTensorMagic[4]      = {'K', 'V', 'T', 'T'};
constexpr uint16_t kKvTensorVersion       = 1;
constexpr uint8_t  kKvTensorCodecTt       = 0;
constexpr uint8_t  kKvTensorCodecRaw      = 1;
constexpr uint8_t  kKvTensorModeTensor3D  = 0;
constexpr uint8_t  kKvTensorModeMatrix2D  = 1;
constexpr uint8_t  kKvTensorModeReshapedMatrix = 2;
constexpr size_t   kKvTensorHeaderBytes   = 128;

constexpr uint32_t kKvTensorMaxDim        = 4096u;
constexpr uint32_t kKvTensorMaxRank       = 64u;
constexpr uint64_t kKvTensorMaxElements   = 1ull << 20; // 1,048,576 floats
constexpr uint64_t kKvTensorMaxCoreElems  = 1ull << 24; // 16,777,216 floats
constexpr uint64_t kKvTensorMaxPayloadBytes = 1ull << 30; // 1 GiB

constexpr uint8_t kKvTensorFlagQuantized = 1u << 0;
constexpr uint8_t kKvTensorFlagLossless  = 1u << 1;
constexpr uint8_t kKvTensorKnownFlags =
    kKvTensorFlagQuantized | kKvTensorFlagLossless;

// -----------------------------------------------------------------------------
// Typed status / NODATA / RED
// -----------------------------------------------------------------------------

enum class KvTensorStatus : int32_t {
    Ok                         = 0,
    InvalidArgument            = -1,
    InvalidConfig              = -2,
    EmptyInput                 = -3,
    ShapeMismatch              = -4,
    ShapeOverflow              = -5,
    NonFiniteInput             = -6,
    RankInfeasible             = -7,
    UnsupportedQuantBits       = -8,
    DecompositionFailed        = -9,
    ErrorBudgetUnsatisfiable   = -10,
    ByteBudgetUnsatisfiable    = -11,
    LosslessTooLarge           = -12,
    TruncatedWire              = -13,
    TrailingBytes              = -14,
    BadMagic                   = -15,
    UnsupportedVersion         = -16,
    UnsupportedCodec           = -17,
    UnsupportedMode            = -18,
    MalformedHeader            = -19,
    ChecksumMismatch           = -20,
    ShaMismatch                = -21,
    PayloadSizeMismatch        = -22,
    MalformedPayload           = -23,
    DecodeOverflow             = -24,
    DecodeNonFinite            = -25,
    RankGuard                  = -26,
};

// "OK" or typed "NODATA:<reason>" / "RED:<reason>".
const char * kv_tensor_status_reason(KvTensorStatus status) noexcept;
const char * kv_tensor_status_reason(int32_t rc) noexcept;
inline bool kv_tensor_ok(KvTensorStatus s) noexcept {
    return s == KvTensorStatus::Ok;
}

// Execution-class tag and synthetic/no-quantum claim notice.
const char * kv_tensor_execution_class() noexcept;
const char * kv_tensor_claim_notice() noexcept;

// -----------------------------------------------------------------------------
// Shape / reshape / config
// -----------------------------------------------------------------------------

enum class KvTensorReshape : uint8_t {
    AsGiven       = 0,
    ForceMatrix   = 1,
    ForceTensor3D = 2,
};

struct KvTensorShape {
    uint32_t d0 = 0;
    uint32_t d1 = 0;
    uint32_t d2 = 1;
    // false: 3D tensor [d0,d1,d2]; true: 2D matrix [d0,d1] with d2 == 1.
    bool matrix = false;
};

struct KvTensorCodecConfig {
    KvTensorReshape reshape = KvTensorReshape::AsGiven;
    uint32_t max_rank = 16;            // [1, kKvTensorMaxRank]
    uint32_t min_rank = 1;             // [1, max_rank]
    double max_rel_error = 0.05;       // finite in [0, 1]
    double max_abs_error = -1.0;       // -1 disabled, else finite >= 0
    uint64_t max_bytes = 0;            // 0 = no wire byte cap
    std::vector<uint8_t> core_bit_ladder = {0}; // entries in {0, 8, 16}
    bool lossless_fallback = false;
    uint32_t jacobi_sweeps = 32;       // [1, 256]
    double jacobi_tol = 1e-12;         // finite in (0, 1e-3]
};

bool kv_tensor_config_valid(const KvTensorCodecConfig & cfg) noexcept;
// "OK" when valid, otherwise "NODATA:invalid-config".
const char * kv_tensor_config_reason(const KvTensorCodecConfig & cfg) noexcept;

// -----------------------------------------------------------------------------
// Deterministic hash primitives
// -----------------------------------------------------------------------------

uint64_t kv_tensor_fnv1a64(const uint8_t * data, size_t len) noexcept;
void kv_tensor_sha256(const uint8_t * data, size_t len, uint8_t out[32]);
std::string kv_tensor_digest_hex(const uint8_t digest[32]);

// -----------------------------------------------------------------------------
// Stats / receipts
// -----------------------------------------------------------------------------

struct KvTensorEncodeStats {
    uint32_t mode = 0;
    uint32_t d0 = 0, d1 = 0, d2 = 0;
    uint32_t rank0 = 0, rank1 = 0;
    uint32_t core_count = 0;
    uint8_t core_bits = 0;
    bool lossless = false;
    bool quantized = false;
    uint64_t elements = 0;
    uint64_t raw_bytes = 0;      // elements * 4 (uncompressed float bytes)
    uint64_t payload_bytes = 0;  // wire bytes after the 128-byte header
    uint64_t wire_bytes = 0;     // 128 + payload_bytes
    double rel_frobenius_error = 0.0;
    double max_abs_error = 0.0;
    double compression_ratio = 0.0; // raw_bytes / wire_bytes
    bool error_budget_ok = false;
    bool abs_budget_ok = false;
    bool byte_budget_ok = false;
    uint8_t input_sha256[32] = {};
    uint8_t wire_sha256[32] = {};
    uint8_t receipt_sha256[32] = {};
    std::string input_sha256_hex;
    std::string wire_sha256_hex;
    std::string receipt_sha256_hex;
};

struct KvTensorDecodeStats {
    uint32_t mode = 0;
    uint32_t d0 = 0, d1 = 0, d2 = 0;
    uint32_t rank0 = 0, rank1 = 0;
    uint32_t core_count = 0;
    uint8_t core_bits = 0;
    bool lossless = false;
    bool quantized = false;
    uint64_t elements = 0;
    uint64_t payload_bytes = 0;
    uint64_t wire_bytes = 0;
    uint8_t wire_sha256[32] = {};
};

// -----------------------------------------------------------------------------
// Encode / decode
// -----------------------------------------------------------------------------

// On failure, out_wire is cleared and out_stats (if non-null) is zeroed.
KvTensorStatus kv_tensor_encode(
        const float * data,
        const KvTensorShape & shape,
        const KvTensorCodecConfig & cfg,
        std::vector<uint8_t> & out_wire,
        KvTensorEncodeStats * out_stats = nullptr);

// On failure, out is cleared and out_stats (if non-null) is zeroed.
KvTensorStatus kv_tensor_decode(
        const uint8_t * wire,
        size_t wire_len,
        std::vector<float> & out,
        KvTensorDecodeStats * out_stats = nullptr);

// Recompute input/wire hashes and the receipt digest; returns true iff the
// stored hashes and receipt match the supplied artifacts and config.
bool kv_tensor_verify_receipt(
        const KvTensorEncodeStats & stats,
        const float * input,
        size_t input_count,
        const uint8_t * wire,
        size_t wire_len,
        const KvTensorCodecConfig & cfg);

// -----------------------------------------------------------------------------
// Fixed-rank TT decompose / reconstruct (for error-monotonicity checks)
// -----------------------------------------------------------------------------

struct KvTensorTtCores {
    uint8_t mode = 0;
    uint32_t d0 = 0, d1 = 0, d2 = 0;
    uint32_t rank0 = 0, rank1 = 0;
    uint32_t core_count = 0;
    // Row-major:
    //   matrix: core0 [rows, rank0] (U*S), core1 [rank0, cols] (V), core2 empty
    //   tensor: core0 [d0, rank0], core1 [rank0, d1, rank1], core2 [rank1, d2]
    std::vector<float> core0, core1, core2;
    double rel_frobenius_error = 0.0;
    double max_abs_error = 0.0;
};

KvTensorStatus kv_tensor_decompose_fixed(
        const float * data,
        const KvTensorShape & shape,
        KvTensorReshape reshape,
        uint32_t rank0,
        uint32_t rank1,
        KvTensorTtCores & out);

KvTensorStatus kv_tensor_reconstruct(
        const KvTensorTtCores & cores,
        std::vector<float> & out);

// -----------------------------------------------------------------------------
// Matched equal-byte f32 baselines (for honest comparison tests)
// -----------------------------------------------------------------------------

struct KvTensorBaselineResult {
    bool ok = false;
    uint32_t rank = 0;
    uint64_t stored_floats = 0;
    uint64_t wire_bytes = 0;
    double rel_frobenius_error = 0.0;
    double max_abs_error = 0.0;
};

// Flatten 3D [d0,d1,d2] to matrix [d0*d1, d2], or use a 2D matrix as given;
// pick the largest f32 matrix rank fitting max_wire_bytes (header + floats).
KvTensorStatus kv_tensor_baseline_matrix(
        const float * data,
        const KvTensorShape & shape,
        uint64_t max_wire_bytes,
        KvTensorBaselineResult & out);

// Shared token-space basis U (tokens x r) across all d0 slices/heads plus
// per-head coefficients V_h (r x d2): stored_floats = (tokens + heads*dim)*r.
// Requires a 3D shape. Picks the largest f32 rank fitting max_wire_bytes.
KvTensorStatus kv_tensor_baseline_head_sharing(
        const float * data,
        const KvTensorShape & shape,
        uint64_t max_wire_bytes,
        KvTensorBaselineResult & out);

} // namespace kvtensor
} // namespace cyber_llama
