#pragma once

// Clean-room deterministic sequence-predictive KV codec.
//
// This is a purely CLASSICAL CPU codec for a *sequence* of KV rows (one row per
// token, `row_width` floats each). Instead of quantizing every row
// independently, it predicts the next row from the reconstructed history with
// a small causal predictor (none / EMA / AR(1) / two-point linear
// extrapolation), encodes the residual, and falls back to an independent
// keyframe whenever the prediction stops paying for itself.
//
// Residual coding is a normalized Hadamard rotation (when the block size is a
// power of two) followed by symmetric per-block scalar quantization at a
// per-frame bit width. The bit width is allocated from the residual energy
// against a per-frame error target. A delta frame may instead be coded as an
// across-head low-rank residual (the row is viewed as `n_heads x head_dim` and
// the residual matrix is approximated by rank `r` factors, which are then
// block-quantized). Two exact escape hatches exist: raw f32 (bit-preserving)
// and int16 for integral values. Keyframes reset the predictor and the running
// energy estimate.
//
// Nothing here is quantum, GPU or hardware-specific. Given identical inputs
// the wire bytes are bit-identical.
//
// Wire format (little-endian, self-describing, fail-closed):
//   container header, 40 bytes
//     [ 0.. 4)  magic        = "KVDC"
//     [ 4.. 5)  version      = 1
//     [ 5.. 6)  flags        = bit0 rotate | bit1 adaptive predictor
//                             | bit2 adaptive bits | bit3 low-rank enabled
//                             | bit4 lossless fallback | bit5 integer exact
//     [ 6.. 7)  base_bits
//     [ 7.. 8)  max_bits
//     [ 8..12)  row_width
//     [12..16)  frame_count
//     [16..20)  block_size
//     [20..22)  head_dim       (0 = low-rank disabled)
//     [22..23)  low_rank
//     [23..24)  min_bits
//     [24..28)  payload_bytes
//     [28..32)  reserved     = 0
//     [32..36)  ema_alpha    = f32 (predictor coefficient)
//     [36..40)  ar1_coeff    = f32 (predictor coefficient)
//   frames payload
//   trailer, 32 bytes: SHA-256 over the container header and the frames payload
//
//   frame header, 16 bytes
//     [ 0.. 1)  kind        = 0 keyframe | 1 delta
//     [ 1.. 2)  predictor   = 0 none | 1 EMA | 2 AR(1) | 3 linear
//     [ 2.. 3)  mode        = 0 block quant | 1 raw f32 | 2 exact int16
//                             | 3 low-rank block quant
//     [ 3.. 4)  bits        (0 for raw / int16)
//     [ 4.. 8)  payload_bytes
//     [ 8..12)  elements    = row_width
//     [12..16)  checksum    = FNV-1a 32 over header[0..12) then payload
//   frame payload
//     block quant: per block: f32 scale then ceil(block_size * bits / 8)
//                  packed codes (LSB-first); the final block is zero padded
//                  before rotation and only `row_width` values are emitted.
//     raw f32:    row_width * 4 bytes, exact float bits.
//     exact i16:  row_width * 2 bytes, little-endian int16.
//     low rank:   u8 rank, u8 reserved, u16 reserved, u32 u_blocks,
//                 u32 v_blocks, then the block-quantized U (n_heads x rank)
//                 payload followed by the block-quantized V (rank x head_dim)
//                 payload. U and V use the frame bit width without rotation.
//
// Failures are typed: `NODATA:<reason>` for absent/invalid inputs and
// `RED:<reason>` for integrity violations (truncation, magic, checksum, digest,
// malformed payload). Nothing is ever reported as a silent zero or a pass.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvdelta {

// Container header / trailer sizes.
constexpr size_t   kKvDeltaHeaderBytes  = 40;
constexpr size_t   kKvDeltaTrailerBytes = 32;
constexpr size_t   kKvDeltaFrameHeaderBytes = 16;

constexpr uint32_t kKvDeltaMaxRowWidth = 1u << 20;
constexpr uint32_t kKvDeltaMaxRows     = 1u << 20;
constexpr uint32_t kKvDeltaMaxBlock    = 4096;
constexpr uint8_t  kKvDeltaMinBits     = 2;
constexpr uint8_t  kKvDeltaMaxBits     = 8;

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------

enum class KvDeltaStatus : int32_t {
    Ok                       = 0,
    InvalidArgument          = -1,
    InvalidConfig            = -2,
    ShapeMismatch            = -3,
    NonFiniteInput           = -4,
    Overflow                 = -5,
    EmptyInput               = -6,
    TruncatedWire            = -7,
    BadMagic                 = -8,
    UnsupportedVersion       = -9,
    ChecksumMismatch         = -10,
    DigestMismatch           = -11,
    MalformedPayload         = -12,
    StreamClosed             = -13,
    NoMoreRows               = -14,
    ErrorBudgetUnsatisfiable = -15,
};

// "OK", "NODATA:<reason>" or "RED:<reason>".
const char * kv_delta_status_reason(KvDeltaStatus status);

inline bool kv_delta_ok(KvDeltaStatus status) { return status == KvDeltaStatus::Ok; }

// -----------------------------------------------------------------------------
// Predictor / frame description
// -----------------------------------------------------------------------------

enum class KvDeltaPredictor : uint8_t {
    None                = 0,
    Ema                 = 1,
    Ar1                 = 2,
    LinearExtrapolation = 3,
};

const char * kv_delta_predictor_name(KvDeltaPredictor predictor);

enum class KvDeltaFrameKind : uint8_t { Keyframe = 0, Delta = 1 };

enum class KvDeltaFrameMode : uint8_t {
    BlockQuant = 0,
    Raw32      = 1,
    ExactI16   = 2,
    LowRank    = 3,
};

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

struct KvDeltaConfig {
    // Row width in floats (for KV rows usually n_heads * head_dim).
    uint32_t row_width = 0;
    // Elements per quantization block, 1..4096.
    uint32_t block_size = 32;
    // Head width for optional across-head low-rank residual coding. 0 disables
    // it; otherwise it must divide row_width.
    uint16_t head_dim = 0;
    // Default / minimum / maximum per-frame bit widths, 2..8.
    uint8_t  base_bits = 8;
    uint8_t  min_bits  = 2;
    uint8_t  max_bits  = 8;
    // Normalized Hadamard rotation before block quantization. Requires a
    // power-of-two block_size.
    bool     rotate = true;
    // Pick the predictor with the lowest residual energy each row.
    bool     adaptive_predictor = true;
    // Predictor used when adaptive_predictor is false.
    KvDeltaPredictor forced_predictor = KvDeltaPredictor::Ar1;
    // Allocate the bit width from the residual energy.
    bool     adaptive_bits = true;
    // Per-frame relative error target used by bit allocation.
    double   target_rel_error = 0.02;
    // Emit a keyframe at least every N rows (0 = only on breach).
    uint32_t keyframe_interval = 64;
    // Emit a keyframe when residual energy exceeds this multiple of the
    // running mean residual energy (after breach_min_rows delta rows).
    double   keyframe_breach_ratio = 4.0;
    uint32_t breach_min_rows = 4;
    // Predictor coefficients.
    float    ema_alpha = 0.5f;
    float    ar1_coeff = 1.0f;
    // Optional across-head low-rank residual mode.
    bool     allow_low_rank = false;
    uint8_t  low_rank = 0; // 0 = off
    // Exact escapes.
    bool     lossless_fallback = true;
    bool     integer_exact = true;
    // A frame whose relative reconstruction error exceeds this is re-coded
    // exactly (when lossless_fallback) and the next row starts a keyframe.
    double   max_frame_rel_error = 0.05;
};

bool kv_delta_config_valid(const KvDeltaConfig & cfg);

// -----------------------------------------------------------------------------
// Statistics / receipt
// -----------------------------------------------------------------------------

struct KvDeltaStats {
    uint32_t rows = 0;
    uint32_t keyframes = 0;
    uint32_t delta_frames = 0;
    uint32_t raw_frames = 0;
    uint32_t exact_frames = 0;
    uint32_t lowrank_frames = 0;
    uint32_t resets = 0;
    uint64_t raw_bytes = 0;   // rows * row_width * sizeof(float)
    uint64_t wire_bytes = 0;
    double   memory_ratio = 1.0; // wire_bytes / raw_bytes
    double   rel_frobenius_error = 0.0;
    double   mae = 0.0;
    double   max_abs_error = 0.0;
    uint64_t bits_sum = 0;
    uint8_t  bits_min = 0;
    uint8_t  bits_max = 0;
    uint32_t predictor_counts[4] = {0, 0, 0, 0};
    KvDeltaStatus status = KvDeltaStatus::Ok;
};

struct KvDeltaReceipt {
    uint32_t rows = 0;
    uint32_t keyframes = 0;
    uint32_t delta_frames = 0;
    uint64_t wire_bytes = 0;
    uint64_t raw_bytes = 0;
    double   memory_ratio = 1.0;
    double   rel_frobenius_error = 0.0;
    uint8_t  digest[32] = {}; // SHA-256 of the wire bytes
};

KvDeltaReceipt kv_delta_receipt(const std::vector<uint8_t> & wire,
                                const KvDeltaStats & stats);
std::string kv_delta_digest_hex(const uint8_t digest[32]);
std::string kv_delta_receipt_canonical(const KvDeltaReceipt & receipt);

// Raw SHA-256 helper. Decoders verify the trailer digest over
// `wire[0 .. wire_len - 32)`; tests and callers can use this to re-seal a
// deliberately tampered buffer and exercise the per-frame checksum path.
void kv_delta_sha256(const uint8_t * data, size_t len, uint8_t out[32]);

// -----------------------------------------------------------------------------
// Batch encode / decode
// -----------------------------------------------------------------------------
//
// `rows` holds row_count consecutive rows of row_width floats. Encode validates
// shape, finiteness and overflow; decode validates the SHA-256 trailer, every
// frame checksum, and every shape before emitting values.

KvDeltaStatus kv_delta_encode_sequence(const float * rows, size_t row_count,
                                        size_t row_width,
                                        const KvDeltaConfig & cfg,
                                        std::vector<uint8_t> & wire,
                                        KvDeltaStats * stats = nullptr);

KvDeltaStatus kv_delta_decode_sequence(const uint8_t * wire, size_t wire_len,
                                        std::vector<float> & rows,
                                        size_t & row_count,
                                        KvDeltaStats * stats = nullptr);

// -----------------------------------------------------------------------------
// Streaming encoder / decoder
// -----------------------------------------------------------------------------
//
// The encoder consumes one row at a time and emits the container at finish().
// The decoder is opened on a complete wire buffer, validates the container
// digest once, then yields rows frame by frame. Both are deterministic and
// produce exactly the same values as the batch entry points.

class KvDeltaEncoder {
public:
    explicit KvDeltaEncoder(const KvDeltaConfig & cfg);
    ~KvDeltaEncoder();
    KvDeltaEncoder(KvDeltaEncoder &&) noexcept;
    KvDeltaEncoder & operator=(KvDeltaEncoder &&) noexcept;
    KvDeltaEncoder(const KvDeltaEncoder &) = delete;
    KvDeltaEncoder & operator=(const KvDeltaEncoder &) = delete;

    KvDeltaStatus push_row(const float * row, size_t row_width);
    KvDeltaStatus finish(std::vector<uint8_t> & wire, KvDeltaStats * stats = nullptr);
    bool finished() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class KvDeltaDecoder {
public:
    KvDeltaDecoder();
    ~KvDeltaDecoder();
    KvDeltaDecoder(KvDeltaDecoder &&) noexcept;
    KvDeltaDecoder & operator=(KvDeltaDecoder &&) noexcept;
    KvDeltaDecoder(const KvDeltaDecoder &) = delete;
    KvDeltaDecoder & operator=(const KvDeltaDecoder &) = delete;

    KvDeltaStatus open(const uint8_t * wire, size_t wire_len);
    KvDeltaStatus next_row(std::vector<float> & row);
    KvDeltaStatus stats(KvDeltaStats & out) const;
    bool exhausted() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace kvdelta
} // namespace cyber_llama
