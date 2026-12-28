#pragma once

// Clean-room classical error-feedback (sigma-delta-like) codec for quantized
// KV blocks and weight blocks.
//
// Idea: a per-block scalar quantizer normally rounds each value independently,
// so its error is white and its running sum drifts like a random walk. Here the
// rounding error of one element is fed forward (with a bounded gain) into the
// next element's decision, and the leftover error is carried across blocks in
// token/head/layer order. The shaped error is high-pass: the *cumulative*
// error over a sequence stays bounded instead of growing with length, which is
// exactly what attention logits and long-horizon KV state care about.
//
// Nothing here is quantum or hardware-specific: it is deterministic C++17 CPU
// code on the standard library only. Given the same input the wire bytes are
// bit-identical.
//
// Bounds (documented, not asserted):
//   Let step be the per-block quantization step, gain g in [0, 2],
//   decay d in (0, 1], and f = 1/2 without dither, 3/4 with dither.
//   With round-to-nearest and no clipping, the carried residual e obeys
//     |e_i| <= d * f * step
//   and, for pure error-feedback blocks with g == 1,
//     |sum_i (x_i - q_i)| <= f*step + (1-d)*(N-1)*d*f*step
//   which collapses to |sum| <= f*step when d == 1: independent of N.
//   The encoder grows `step` deterministically until no value clips, so the
//   bound is never silently violated; a violation would be reported as
//   RED:residual-bound-violated.
//
// Wire format (little-endian, self-describing, fail-closed), 72-byte header:
//   [ 0.. 4)  magic        = "KVEC"
//   [ 4.. 6)  version      = 1
//   [ 6.. 7)  flags        = bit0 dither | bit1 raw lossless
//                          | bit2 auto fallback | bit3 integer fast path
//   [ 7.. 8)  bits         = default block bit width (2..16)
//   [ 8..12)  block_size
//   [12..16)  num_blocks   = 0 for raw
//   [16..20)  elements
//   [20..24)  gain         = f32 (metadata only)
//   [24..28)  decay        = f32 (metadata only)
//   [28..32)  payload_bytes
//   [32..40)  checksum     = FNV-1a 64 over header[0..32) then payload
//   [40..72)  sha256       = SHA-256 over header[0..40) then payload
//   [72..  )  payload
//
// Quantized payload: `num_blocks` records, each
//   u8 mode (0 error-feedback, 1 direct quant), u8 bits, u16 reserved = 0,
//   f32 step, then ceil(block_size * bits / 8) packed code bytes (LSB-first).
// Codes are symmetric offsets: signed code in [-half, half] with
// half = 2^(bits-1) - 1, stored as (signed + half). Every block packs
// `block_size` codes; the final block is zero-padded and only its first
// `count` values are emitted.
// Raw payload: `elements` f32 values, bit-exact (lossless baseline).

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvec {

// Header size of the KVEC wire format.
constexpr size_t   kKvEcHeaderBytes   = 72;
constexpr uint32_t kKvEcMaxBlockSize  = 4096;
constexpr size_t   kKvEcMaxElements   = 64ULL * 1024ULL * 1024ULL;
constexpr uint8_t  kKvEcMinBits       = 2;
constexpr uint8_t  kKvEcMaxBits       = 16;
constexpr uint8_t  kKvEcBlockModeEf   = 0; // error-feedback
constexpr uint8_t  kKvEcBlockModeDirect = 1; // direct (control) quant

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------
//
// Failures are typed. kv_ec_status_reason() renders them as "NODATA:<reason>"
// or "RED:<reason>" (never a zero, guess or pass). Ok renders as "OK".

enum class KvEcStatus : int32_t {
    Ok                       = 0,
    EmptyInput               = -1,
    InvalidArgument          = -2,
    ShapeMismatch            = -3,
    NonFiniteInput           = -4,
    InvalidConfig            = -5,
    InvalidBitWidth          = -6,
    TruncatedWire            = -7,
    BadMagic                 = -8,
    UnsupportedVersion       = -9,
    ChecksumMismatch         = -10,
    DigestMismatch           = -11,
    MalformedPayload         = -12,
    ResidualBoundViolated    = -13,
    NoMoreBlocks             = -14,
    StreamClosed             = -15,
    Overflow                 = -16,
    ErrorBudgetUnsatisfiable = -17,
};

const char * kv_ec_status_reason(KvEcStatus status);

inline bool kv_ec_ok(KvEcStatus status) { return status == KvEcStatus::Ok; }

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

struct KvEcConfig {
    // Elements per block (per head / per KV row slice), 1..4096.
    uint32_t block_size = 32;
    // Default quantized bit width, 2..16.
    uint8_t  bits = 8;
    // Error-feedback gain applied to the carried residual, [0, 2].
    float    gain = 1.0f;
    // Residual leak, (0, 1]. 1.0 = full carry (exact telescoping).
    float    decay = 1.0f;
    // Deterministic dither (hash-based, no RNG state), amplitude step/4.
    bool     dither = false;
    uint64_t dither_seed = 0x9E3779B97F4A7C15ULL;
    // Exact f32 baseline: store raw values, no quantization.
    bool     lossless_raw = false;
    // Per block, keep whichever of error-feedback / direct has lower SSE.
    bool     auto_fallback = true;
    // Use step = 1 when a block is already integral and representable.
    bool     integer_fast_path = true;
};

bool   kv_ec_config_valid(const KvEcConfig & cfg);
size_t kv_ec_block_count(size_t elements, uint32_t block_size);

// Per-element residual bound d*f*step (0 when the config cannot shape).
float  kv_ec_residual_bound(float step, const KvEcConfig & cfg);

// Cumulative-error bound over `elements` values (see the header comment).
// For a mixed direct/error-feedback stream this is a conservative envelope.
double kv_ec_cumulative_error_bound(const KvEcConfig & cfg, float step,
                                   size_t elements);

// -----------------------------------------------------------------------------
// Statistics
// -----------------------------------------------------------------------------

struct KvEcStats {
    uint32_t elements        = 0;
    uint32_t blocks          = 0;
    uint8_t  bits_used       = 0;
    uint8_t  min_block_bits  = 0;
    uint8_t  max_block_bits  = 0;
    bool     raw             = false;
    bool     dither          = false;
    uint32_t ef_blocks       = 0;
    uint32_t direct_blocks   = 0;
    uint32_t exact_blocks    = 0;
    uint64_t raw_bytes       = 0; // elements * sizeof(float)
    uint64_t wire_bytes      = 0;
    double   memory_ratio    = 1.0; // wire_bytes / raw_bytes
    double   rel_frobenius_error = 0.0;
    double   mae             = 0.0;
    double   max_abs_error   = 0.0;
    double   max_abs_residual = 0.0;
    double   residual_bound  = 0.0;
    bool     residual_bound_satisfied = true;
    double   cumulative_error = 0.0; // signed sum(x - q) over the stream
    double   cumulative_error_bound = 0.0;
    double   naive_rel_frobenius_error = 0.0; // direct-quant control, equal bits
    KvEcStatus status = KvEcStatus::Ok;
};

// -----------------------------------------------------------------------------
// One-shot encode / decode
// -----------------------------------------------------------------------------
//
// kv_ec_encode writes the wire bytes for `n` contiguous floats and optionally
// fills `stats` with exact reconstruction error, residual-bound checks and the
// direct-quant control error at the same bit width.
//
// kv_ec_decode validates magic, version, shape, per-block records, payload
// length, checksum and SHA-256 before producing `out`. It never trusts the
// header independently of the payload.

KvEcStatus kv_ec_encode(const float * data, size_t n, const KvEcConfig & cfg,
                        std::vector<uint8_t> & wire,
                        KvEcStats * stats = nullptr);

KvEcStatus kv_ec_decode(const uint8_t * wire, size_t wire_len,
                        std::vector<float> & out,
                        KvEcStats * stats = nullptr);

// Direct-quantization control at the same block size / bit width (gain forced
// to zero, no cross-block carry). Useful for honest A/B comparisons.
KvEcStatus kv_ec_naive_quantize(const float * data, size_t n,
                               const KvEcConfig & cfg,
                               std::vector<float> & out,
                               KvEcStats * stats = nullptr);

// -----------------------------------------------------------------------------
// Adaptive bit-width selection
// -----------------------------------------------------------------------------
//
// Evaluates the valid ladder entries and returns the smallest bit width whose
// relative Frobenius error is <= max_rel_error. On success `bits_out` is set
// and `stats` (if given) describes the chosen encoding. If no entry fits,
// returns ErrorBudgetUnsatisfiable and sets bits_out = 0.

KvEcStatus kv_ec_select_bits(const float * data, size_t n,
                             const KvEcConfig & cfg,
                             const uint8_t * ladder, size_t ladder_len,
                             double max_rel_error,
                             uint8_t & bits_out,
                             KvEcStats * stats = nullptr);

// -----------------------------------------------------------------------------
// Streaming API
// -----------------------------------------------------------------------------
//
// KvEcStreamEncoder carries the residual across push_block() calls in
// token/head/layer order. Each block may be 1..block_size values; a block
// shorter than block_size is final (further pushes are rejected). An optional
// per-block bit width overrides cfg.bits (0 = use cfg.bits).
//
// KvEcStreamDecoder validates the whole wire at init() and yields blocks in
// order. It borrows the wire buffer: the pointer must stay valid and unchanged
// until the decoder is destroyed or re-initialized.

class KvEcStreamEncoder {
public:
    KvEcStreamEncoder();

    KvEcStatus init(const KvEcConfig & cfg);
    KvEcStatus push_block(const float * data, size_t n, uint8_t bits_override = 0);
    KvEcStatus finish(std::vector<uint8_t> & wire, KvEcStats * stats = nullptr);

    bool     started() const { return started_; }
    bool     finished() const { return finished_; }
    float    residual() const { return residual_; }
    uint32_t blocks() const { return blocks_; }
    uint64_t elements() const { return elements_; }

    void reset();

private:
    KvEcConfig           cfg_{};
    bool                 started_  = false;
    bool                 finished_ = false;
    bool                 partial_  = false;
    float                residual_ = 0.0f;
    float                max_step_ = 0.0f;
    uint32_t             blocks_   = 0;
    uint64_t             elements_ = 0;
    uint8_t              min_bits_ = 0;
    uint8_t              max_bits_ = 0;
    uint32_t             ef_blocks_     = 0;
    uint32_t             direct_blocks_ = 0;
    uint32_t             exact_blocks_  = 0;
    double               max_residual_  = 0.0;
    double               cumulative_error_ = 0.0;
    std::vector<uint8_t> payload_;
};

class KvEcStreamDecoder {
public:
    KvEcStreamDecoder();

    KvEcStatus init(const uint8_t * wire, size_t wire_len);
    KvEcStatus next_block(std::vector<float> & out);

    bool     initialized() const { return initialized_; }
    bool     done() const;
    uint32_t block_count() const { return blocks_; }
    uint32_t element_count() const { return elements_; }
    uint8_t  bits() const { return bits_; }
    bool     raw() const { return raw_; }
    uint8_t  last_block_bits() const { return last_block_bits_; }
    uint8_t  last_block_mode() const { return last_block_mode_; }

private:
    const uint8_t * wire_      = nullptr;
    size_t          wire_len_  = 0;
    size_t          pos_       = 0;
    uint32_t        blocks_    = 0;
    uint32_t        elements_  = 0;
    uint32_t        emitted_   = 0;
    uint32_t        next_block_ = 0;
    uint32_t        block_size_ = 0;
    uint8_t         bits_      = 0;
    bool            raw_       = false;
    bool            initialized_ = false;
    uint8_t         last_block_bits_ = 0;
    uint8_t         last_block_mode_ = 0;
};

// -----------------------------------------------------------------------------
// SHA-256 / receipt
// -----------------------------------------------------------------------------

// Self-contained FIPS 180-4 SHA-256 of [data, data + len).
void kv_ec_sha256(const uint8_t * data, size_t len, uint8_t out[32]);

struct KvEcReceipt {
    uint32_t elements    = 0;
    uint32_t blocks      = 0;
    uint8_t  bits_used   = 0;
    uint32_t ef_blocks   = 0;
    uint32_t direct_blocks = 0;
    uint32_t exact_blocks  = 0;
    bool     raw         = false;
    uint64_t wire_bytes  = 0;
    double   rel_frobenius_error = 0.0;
    double   max_abs_residual   = 0.0;
    uint8_t  digest[32]  = {}; // SHA-256 of the wire bytes
};

// Computes SHA-256 over `wire` and packages the encoding facts into a receipt.
KvEcReceipt kv_ec_receipt(const std::vector<uint8_t> & wire,
                          const KvEcStats & stats);

// Lowercase hex of a 32-byte digest (64 characters).
std::string kv_ec_digest_hex(const uint8_t digest[32]);

// Deterministic one-line canonical form of a receipt.
std::string kv_ec_receipt_canonical(const KvEcReceipt & receipt);

} // namespace kvec
} // namespace cyber_llama
