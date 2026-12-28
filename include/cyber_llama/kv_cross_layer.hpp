#pragma once

// Clean-room classical cross-layer / cross-head predictive KV codec
// (prototype, bounded and deterministic).
//
// Problem: a transformer KV cache is a stack of layers, each a set of head
// matrices A[l][h] of shape [tokens x dim]. Adjacent layers and heads are
// usually correlated: layer l lies near a low-rank affine image of layer l-1,
//
//     A[l][h]  ~=  bias_h + A[l-1][h] * Q_h * C_h
//
// with Q_h : dim x rank an orthonormal basis of the previous-layer row space,
// C_h : rank x dim ridge coefficients, and bias_h : dim. Storing A[l] directly
// (even quantized) pays for the full signal; storing the residual
//
//     R[l][h] = A[l][h] - (bias_h + A[l-1][h] * Q_h * C_h)
//
// pays only for what the previous layer did not explain, then quantizes that
// residual at the same bit width. When the layers share a latent factor the
// residual is much smaller than A[l], so at equal quantization bits the
// reconstruction error drops. When the layers are independent the residual has
// the same energy as A[l] and the predictor is rejected - the codec reports an
// honest negative instead of forcing a win.
//
// Pipeline (all deterministic, C++17 standard library only):
//   1. For every layer l >= 1 and head h, fit a bounded affine low-rank
//      predictor with a deterministic holdout split (even tokens for fitting,
//      odd tokens for scoring). Rank is chosen from {0..max_rank} by holdout
//      relative error with a margin; rank 0 means "no predictor".
//   2. Predictor scope per layer is adaptive: one predictor shared across all
//      heads (amortized parameters, per-head bias) or one predictor per head.
//      The scope with the lower holdout error (by a margin) wins; ties prefer
//      the shared predictor because it stores fewer parameters.
//   3. The chosen predictor is refit on all tokens, the exact residual is
//      quantized, and the exact reconstruction error is measured. A head whose
//      residual error exceeds the configured budget is out-of-distribution and
//      falls back to the independent layer codec; if that also misses the
//      budget the head is stored as bit-exact raw floats (or the encoder fails
//      closed with RED:error-budget-unsatisfiable when the fallback is off).
//   4. Residual coding is per-block symmetric scalar quantization (fixed bit
//      width, per-block scale, optional normalized Hadamard rotation). The
//      independent baseline uses exactly the same quantizer settings, so
//      "equal bits" comparisons are literal.
//
// Predictor geometry is bounded: the Jacobi eigen-solve is only run for
// dim <= kKvxMaxPredictorDim. Larger dims fall back to independent layer
// coding (no silent failure, no unbounded O(dim^3) work).
//
// This is deterministic classical CPU numerical code. No quantum algorithm,
// quantum speedup, or hardware claim is made. All fixtures in the test are
// synthetic.
//
// Data layout for compress/decompress: layer-major, head-major, row-major
//     blocks[((l * num_heads + h) * tokens + t) * dim + d]
//
// Wire format (little-endian, self-describing, fail-closed), header = 96 bytes:
//   [ 0.. 4) magic        = "KVXL"
//   [ 4.. 6) version      = 1
//   [ 6.. 7) codec        = 0 (classical predictive)
//   [ 7.. 8) flags        = bit0 rotated | bit1 has_predictor | bit2 has_raw
//   [ 8..12) num_layers
//   [12..16) num_heads
//   [16..20) tokens
//   [20..24) dim
//   [24..25) bits         = residual quantizer bit width (2..8)
//   [25..28) reserved     = zero
//   [28..32) block_size
//   [32..36) max_rel_error (IEEE-754 binary32 bits)
//   [36..40) payload_bytes
//   [40..48) checksum     = FNV-1a 64 over header[0..40) || payload
//   [48..80) sha256       = SHA-256 over header[0..48) || payload
//   [80..96) reserved     = zero
//
// Payload, for every layer l in order:
//   u8  scope (0 none | 1 shared across heads | 2 per head)
//   u8  reserved0 = 0
//   u16 reserved1 = 0
//   if scope == 1:
//     u32 rank
//     f32 Q (dim x rank, row-major: Q[i * rank + j])
//     f32 C (rank x dim, row-major: C[j * dim + d])
//   for every head h in order:
//     u8  mode (0 independent quant | 1 predictor | 2 raw)
//     u8  reserved0 = 0
//     u16 reserved1 = 0
//     if scope == 2 and mode == 1:
//       u32 rank
//       f32 Q (dim x rank)
//       f32 C (rank x dim)
//     if mode == 1:
//       f32 bias (dim)      // shared scope: per-head bias; per-head scope: own
//     if mode == 2:
//       f32 A (tokens x dim, bit-exact copy)
//     else (mode 0 or 1):
//       per quant block of block_size values:
//         f32 scale
//         ceil(block_size * bits / 8) packed code bytes
//
// Every float is IEEE-754 binary32 little-endian. Decode rejects bad magic,
// version, codec, flags, reserved bytes, truncation, trailing bytes, checksum
// or SHA-256 mismatch, out-of-bounds dimensions/ranks, malformed records,
// non-finite parameters, and non-finite reconstructed values.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvx {

constexpr uint8_t  kKvxMagic[4]        = {'K', 'V', 'X', 'L'};
constexpr uint16_t kKvxVersion         = 1;
constexpr uint8_t  kKvxCodecClassical  = 0;
constexpr size_t   kKvxHeaderBytes     = 96;

// Bounds used by compress/decompress to fail closed before any allocation.
constexpr uint32_t kKvxMaxLayers        = 64;
constexpr uint32_t kKvxMaxHeads         = 1024;
constexpr uint32_t kKvxMaxTokens        = 4096;
constexpr uint32_t kKvxMaxDim           = 4096;
constexpr uint32_t kKvxMaxRank          = 64;
// Predictor fitting uses a dense symmetric Jacobi eigen-solve (O(dim^3)), so
// the predictive geometry is bounded. Larger dims use independent coding.
constexpr uint32_t kKvxMaxPredictorDim  = 256;
constexpr uint32_t kKvxMinBits          = 2;
constexpr uint32_t kKvxMaxBits          = 8;
constexpr uint32_t kKvxMaxBlockSize     = 4096;
constexpr uint64_t kKvxMaxElements      = 1ULL << 26; // 67,108,864 floats
constexpr uint64_t kKvxMaxPayloadBytes  = 1ULL << 30; // 1 GiB

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------
//
// Failure reasons render as stable typed tokens: "NODATA:<reason>" for
// absence/invalid inputs and "RED:<reason>" for integrity, overflow, or
// unsatisfiable-budget failures. Ok renders as "OK".

enum class KvxStatus : int32_t {
    Ok                       = 0,
    InvalidArgument          = -1,
    ConfigInvalid            = -2,
    NonFiniteInput           = -3,
    ShapeMismatch            = -4,
    SizeOverflow             = -5,
    ErrorBudgetUnsatisfiable = -6,
    TruncatedWire            = -7,
    BadMagic                 = -8,
    UnsupportedVersion       = -9,
    ChecksumMismatch         = -10,
    DigestMismatch           = -11,
    MalformedPayload         = -12,
    NonFiniteDecoded         = -13,
};

const char * kvx_status_reason(KvxStatus status);

inline bool kvx_ok(KvxStatus status) { return status == KvxStatus::Ok; }

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

struct KvCrossLayerConfig {
    // Maximum predictor rank. Must satisfy 1 <= max_rank <= kKvxMaxRank and the
    // encoder additionally clamps it to min(dim, fitted rows).
    uint32_t max_rank = 4;
    // Residual quantizer bit width, kKvxMinBits..kKvxMaxBits.
    uint32_t bits = 8;
    // Quantizer block size, 1..kKvxMaxBlockSize. Must be a power of two when
    // rotate_residual is true.
    uint32_t block_size = 32;
    // Ridge regularization added to the low-rank normal equations. Finite and
    // >= 0; a tiny floor is applied internally when 0.
    double ridge_lambda = 1e-3;
    // Per-head exact reconstruction budget (relative Frobenius). A predictor
    // head above it falls back to independent coding; an independent head above
    // it falls back to raw (or fails closed). Range [0, 1].
    double max_rel_error = 0.25;
    // Minimum relative holdout improvement required to keep a predictor (and to
    // prefer per-head over shared scope). Range [0, 1].
    double min_improvement = 0.02;
    // Normalized Hadamard rotation before per-block quantization.
    bool rotate_residual = true;
    // Candidate predictor scopes.
    bool allow_shared_predictor = true;
    bool allow_per_head_predictor = true;
    // Store a head as bit-exact raw floats when even independent quantization
    // misses max_rel_error. If false, compression fails closed.
    bool lossless_fallback = true;
};

// True iff every field is in range: rank in [1, kKvxMaxRank], bits in
// [2, 8], block_size in [1, kKvxMaxBlockSize] (power of two when rotating),
// ridge_lambda finite and >= 0, budgets finite and in [0, 1].
bool kv_cross_layer_config_valid(const KvCrossLayerConfig & cfg);

// -----------------------------------------------------------------------------
// Modes and statistics
// -----------------------------------------------------------------------------

enum class KvxPredictorScope : uint8_t {
    None                = 0,
    SharedAcrossHeads   = 1,
    PerHead             = 2,
};

enum class KvxHeadMode : uint8_t {
    IndependentQuant = 0,
    Predictor        = 1,
    LosslessRaw      = 2,
};

struct KvxHeadStats {
    uint32_t    layer = 0;
    uint32_t    head  = 0;
    KvxHeadMode mode  = KvxHeadMode::IndependentQuant;
    uint32_t    rank  = 0;              // 0 unless mode == Predictor
    uint32_t    bits  = 0;
    // NaN means "not measured" (typed absence, never a fake zero).
    double      rel_frobenius_error = std::numeric_limits<double>::quiet_NaN();
    uint64_t    predictor_param_bytes = 0;
    uint64_t    residual_code_bytes   = 0; // packed codes only
    uint64_t    scale_bytes          = 0;
    uint64_t    raw_bytes            = 0;
    bool        ood_fallback        = false; // predictor tried, budget missed
};

struct KvxLayerStats {
    uint32_t          layer = 0;
    KvxPredictorScope scope = KvxPredictorScope::None;
    uint32_t          shared_rank = 0;
    uint32_t          predictor_heads = 0;
    uint32_t          independent_heads = 0;
    uint32_t          raw_heads = 0;
    uint32_t          ood_fallback_heads = 0;
    double            mean_rel_error = std::numeric_limits<double>::quiet_NaN();
    uint64_t          predictor_param_bytes = 0;
    uint64_t          residual_code_bytes = 0;
    uint64_t          scale_bytes = 0;
};

struct KvCrossLayerStats {
    uint32_t num_layers = 0;
    uint32_t num_heads  = 0;
    uint32_t tokens     = 0;
    uint32_t dim        = 0;
    uint32_t bits       = 0;
    uint32_t block_size = 0;
    bool     rotated    = false;
    // false on decode-only stats: error fields are then NaN (not measured).
    bool     has_error_metrics = false;

    uint64_t raw_bytes  = 0; // num_layers * num_heads * tokens * dim * 4
    uint64_t wire_bytes = 0;
    double   memory_ratio = 1.0;      // wire_bytes / raw_bytes
    double   compression_ratio = 1.0; // raw_bytes / wire_bytes

    double   rel_frobenius_error = std::numeric_limits<double>::quiet_NaN();
    double   max_abs_error       = std::numeric_limits<double>::quiet_NaN();
    double   max_head_rel_error  = std::numeric_limits<double>::quiet_NaN();

    uint32_t predictor_heads   = 0;
    uint32_t independent_heads = 0;
    uint32_t raw_heads         = 0;
    uint32_t ood_fallback_heads = 0;
    uint32_t layers_with_predictor = 0;
    uint32_t shared_predictor_layers = 0;
    uint32_t per_head_predictor_layers = 0;

    uint64_t predictor_param_bytes = 0;
    uint64_t residual_code_bytes   = 0;
    uint64_t scale_bytes           = 0;
    uint64_t raw_fallback_bytes    = 0;

    bool budget_ok       = false;
    bool all_lossless_raw = false;
    bool has_raw_fallback = false;

    // One record per (layer, head), layer-major.
    std::vector<KvxHeadStats>  heads;
    // One record per layer.
    std::vector<KvxLayerStats> layers;
};

// -----------------------------------------------------------------------------
// Compress / decompress
// -----------------------------------------------------------------------------
//
// `blocks` is num_layers * num_heads contiguous tokens x dim float32 matrices
// in the layout documented above.
//
// kv_cross_layer_compress fits adaptive cross-layer predictors, codes residuals
// and writes a self-describing wire buffer. On failure `out_wire` is cleared and
// a negative KvxStatus is returned. `stats` is optional and filled on success.
int32_t kv_cross_layer_compress(
        const float               * blocks,
        uint32_t                    num_layers,
        uint32_t                    num_heads,
        uint32_t                    tokens,
        uint32_t                    dim,
        const KvCrossLayerConfig  & cfg,
        std::vector<uint8_t>      & out_wire,
        KvCrossLayerStats         * stats = nullptr);

// Independent layer control encoder: no cross-layer predictor, every head
// quantized (or raw) on its own. `bits`/`block_size` override the config's
// quantizer settings; rotation, budget, and fallback policy come from cfg.
// Used for equal-bits comparisons and as an integration seam.
int32_t kv_cross_layer_compress_independent(
        const float               * blocks,
        uint32_t                    num_layers,
        uint32_t                    num_heads,
        uint32_t                    tokens,
        uint32_t                    dim,
        const KvCrossLayerConfig  & cfg,
        uint32_t                    bits,
        uint32_t                    block_size,
        std::vector<uint8_t>      & out_wire,
        KvCrossLayerStats         * stats = nullptr);

// Decompresses a wire buffer into `out_blocks` (flat, layer-major, head-major,
// tokens x dim) and optionally returns shape. Fails closed on invalid
// arguments, headers, bounds, checksum/SHA mismatch, malformed payload,
// non-finite data, or overflow. `out_blocks` is cleared on failure.
//
// Decode-only stats have has_error_metrics == false and NaN error fields,
// because a decoder has no reference signal to grade against.
int32_t kv_cross_layer_decompress(
        const uint8_t        * wire,
        size_t                 wire_len,
        std::vector<float>   & out_blocks,
        uint32_t             * out_num_layers = nullptr,
        uint32_t             * out_num_heads = nullptr,
        uint32_t             * out_tokens = nullptr,
        uint32_t             * out_dim = nullptr,
        KvCrossLayerStats    * stats = nullptr);

// Equal-bits comparison against the independent layer codec: the predictor wire
// is encoded with cfg, then the independent wire is encoded with the SAME bits,
// block size and rotation (no predictor parameters), and both exact
// reconstruction errors are measured. Byte counts and the predictor parameter
// overhead are reported so the comparison never hides the rate cost.
struct KvCrossLayerComparison {
    bool     valid = false;
    uint64_t predictor_wire_bytes = 0;
    uint64_t predictor_param_bytes = 0;
    uint32_t predictor_heads = 0;
    uint32_t predictor_layers = 0;
    double   predictor_rel_error = 0.0;

    uint64_t independent_wire_bytes = 0;
    uint32_t independent_bits = 0;
    uint32_t independent_block_size = 0;
    double   independent_rel_error = 0.0;

    bool     equal_bits = false;
    double   byte_overhead_ratio = 0.0; // predictor_wire / independent_wire - 1
    double   error_reduction = 0.0;     // independent_rel_error - predictor_rel_error
    bool     predictor_wins = false;   // strictly lower error at equal bits
};

int32_t kv_cross_layer_compare_independent(
        const float               * blocks,
        uint32_t                    num_layers,
        uint32_t                    num_heads,
        uint32_t                    tokens,
        uint32_t                    dim,
        const KvCrossLayerConfig  & cfg,
        KvCrossLayerComparison    * comparison);

// -----------------------------------------------------------------------------
// Receipt / digest / execution class
// -----------------------------------------------------------------------------

struct KvCrossLayerReceipt {
    bool     valid = false;
    uint32_t num_layers = 0;
    uint32_t num_heads  = 0;
    uint32_t tokens     = 0;
    uint32_t dim        = 0;
    uint32_t bits       = 0;
    uint64_t raw_bytes  = 0;
    uint64_t wire_bytes = 0;
    uint64_t checksum   = 0;
    uint8_t  digest[32] = {}; // SHA-256 over the complete wire bytes
    std::string sha256_hex;
};

// Parses and integrity-checks the header (magic/version/codec/length/checksum/
// SHA-256) and returns a receipt whose digest is SHA-256 over the whole wire.
// Invalid wire yields valid=false and a zero digest.
KvCrossLayerReceipt kv_cross_layer_receipt(const uint8_t * wire, size_t wire_len);

// 64 lowercase hexadecimal characters for a 32-byte digest.
std::string kv_cross_layer_digest_hex(const uint8_t digest[32]);

// Deterministic canonical receipt string ("kvx-receipt/v1 ...").
std::string kv_cross_layer_receipt_canonical(const KvCrossLayerReceipt & receipt);

// Execution-class tag; classical CPU implementation only.
const char * kv_cross_layer_execution_class();

} // namespace kvx
} // namespace cyber_llama
