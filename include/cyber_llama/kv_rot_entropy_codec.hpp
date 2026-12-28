#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic deterministic classical CPU KV row/matrix codec:
// rotation + per-block scalar quantization + compressed scales + optional
// adaptive per-block bit allocation + optional outlier coefficient split +
// optional per-row entropy coding, with a fail-closed sealed wire format.
//
// This is a purely CLASSICAL numerical codec written on the C++17 standard
// library only. No quantum algorithm, quantum speedup, GPU or accelerator
// claim is made. Synthetic fixtures in tests are proof obligations, not model
// quality claims. Identical inputs and configurations produce bit-identical
// wire bytes.
//
// Design targets
// --------------
//   * Small token-row blocks (e.g. 512 floats = 8 KV heads x 64 dims) where a
//     fixed f32 scale per 32-float block (12.5% overhead) and a large per-wire
//     header dominate the compression ratio.
//   * Full attention layer matrices (rows x width), where one container header
//     amortises over all rows.
//
// Pipeline (per row, each block of `block_size` zero-padded floats):
//   1. Optional normalized Walsh-Hadamard rotation (orthonormal, power-of-two
//      block size), spreading heavy-tailed KV channels.
//   2. Symmetric (zero centred, codes -qmax..+qmax) or asymmetric (min/max)
//      uniform quantization at 2..8 bits per block.
//   3. Bit widths are either fixed (header) or adaptively water-filled per
//      block for each row under a relative-Frobenius error budget
//      (greedy largest MSE reduction per added bit, deterministic tie-break).
//   4. Optional outlier split: if a transformed block is strongly skewed
//      (max coefficient energy share >= threshold) and splitting the largest
//      coefficient exact (f32) significantly lowers block error, that single
//      coefficient is stored separately and the remainder is quantized.
//   5. Scale metadata is binary16 (2 B/block, asymmetric) or for symmetric
//      rows a shared row base + 8-bit logarithmic scale grid (1 B/block plus
//      4 B/row). The encoder searches the grid around the block scale and
//      picks the grid scale minimizing actual block MSE (so the coarse scale
//      grid also removes the exact-max clipping bias), strictly reducing
//      scale overhead at equal or better reconstruction error.
//   6. Optional entropy coding per row: canonical Huffman or RLE over the
//      quantized codes. It is emitted ONLY when its actual byte count
//      (including its own method/table header) is strictly smaller than fixed
//      bit-packing for that row; otherwise fixed packing is used.
//   7. Deterministic exact raw f32 fallback: per-row or whole-container raw
//      lane is selected when quantization would exceed the error budget with
//      max bits (if adaptive) or when the quantized row/container payload is
//      not smaller than the exact raw payload.
//
// Wire format (little-endian, self-describing, fail-closed):
//   Header, 32 bytes:
//     [ 0.. 4) magic "KVRE"
//     [ 4.. 6) version u16 = 1
//     [ 6]     flags: bit0 rotate, bit1 asymmetric, bit2 adaptive,
//              bit3 lossless_raw (whole container raw f32),
//              bit4 entropy_allowed, bit5 outlier_split_allowed,
//              bit6 scale_row_log8, bit7 row_raw_allowed
//     [ 7]     bits: fixed -> low nibble = bits (high nibble 0);
//              adaptive -> low nibble = min_bits, high nibble = max_bits
//     [ 8..10) block_size u16
//     [10..12) width u16
//     [12..16) rows u32
//     [16..20) total_blocks u32 (= rows * ceil(width / block_size))
//     [20..24) payload_bytes u32
//     [24..32) checksum u64 = FNV-1a 64 over header[0..24) then payload
//   Payload:
//     lossless_raw: rows*width little-endian binary32 values (bit exact).
//     otherwise, per row sequentially:
//       u8 row_tag: bit0 raw row (width f32 follows), bit1 entropy coded,
//                   bit2 outlier metadata present; bits3..7 must be 0.
//       if raw row: width f32 values (bit exact).
//       else:
//         [adaptive] 3 bits per block: value 0..6 -> bits = value + 2;
//                    value 7 invalid; packed LSB-first ceil(3*bpr/8) bytes.
//         scales:
//           fp16: bpr IEEE binary16 (u16) scales, non-negative finite.
//           row_log8: binary16 row_min_scale, binary16 log2_span, then bpr u8
//                     codes; block scale = row_min_scale * exp2(code*span/255).
//         [outlier present] ceil(bpr/8) flag bits, then for each flagged block
//                     u8 coefficient index (block_size <= 256) and f32 exact
//                     value (finite).
//         codes:
//           fixed: sequential LSB-first bitstream, each block contributes
//                  block_size codes of that block's bit width; trailing pad
//                  bits must be zero.
//           entropy: u8 method (0 = RLE, 1 = canonical Huffman), self-delimiting
//                  over exactly bpr*block_size code symbols:
//                  RLE: varint run_count, then (u8 symbol, varint run_len)
//                       pairs, adjacent symbols differ, run lengths sum to n.
//                  Huffman: u16 symbol_count, entries sorted strictly by
//                       ascending u8 symbol: (u8 symbol, u8 code_len 0..24),
//                       Kraft-checked, MSB-first canonical bitstream with
//                       zero padding bits.
//   Trailer, 32 bytes: SHA-256 over header[0..32) || payload.
//
//   Symmetric codes use offset binary code = q + qmax, q in [-qmax, qmax],
//   qmax = 2^(bits-1)-1; code 2^bits-1 is non-canonical and rejected.
//   Asymmetric codes use code = round((x-min)/scale) in [0, 2^bits-1].
//
// Failures are typed as "OK", "NODATA:<reason>" (absent/invalid inputs,
// unsatisfied budgets, limits) or "RED:<reason>" (integrity/tamper/parse).
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvrotent {

constexpr size_t   kKvRotHeaderBytes      = 32;
constexpr size_t   kKvRotTrailerBytes     = 32;
constexpr uint16_t kKvRotWireVersion      = 1;
constexpr uint32_t kKvRotMaxBlockSize     = 4096;
constexpr uint32_t kKvRotMaxWidth         = 65535;
constexpr uint32_t kKvRotMaxRows          = 1u << 20;
constexpr uint8_t  kKvRotMinBits          = 2;
constexpr uint8_t  kKvRotMaxBits          = 8;
constexpr uint64_t kKvRotHardMaxElements  = 1ull << 24; // 16M floats
constexpr uint64_t kKvRotHardMaxWireBytes = 256ull << 20;
constexpr uint64_t kKvRotHardMaxBlocks    = 1ull << 24;

// -----------------------------------------------------------------------------
// Typed status
// -----------------------------------------------------------------------------

enum class KvRotStatus : int32_t {
    Ok                        = 0,
    InvalidArgument           = -1,
    InvalidConfig             = -2,
    EmptyInput                = -3,
    NonFiniteInput            = -4,
    ShapeMismatch             = -5,
    ScaleOverflow             = -6,
    ErrorBudgetUnsatisfiable  = -7,
    EncodeLimit               = -8,
    TruncatedWire             = -10,
    BadMagic                  = -11,
    UnsupportedVersion        = -12,
    MalformedHeader           = -13,
    ChecksumMismatch          = -14,
    DigestMismatch            = -15,
    MalformedPayload          = -16,
    NonCanonical              = -17,
    DecodeLimit               = -18,
    TrailingData              = -19,
};

const char * kv_rot_status_reason(KvRotStatus status) noexcept;
inline bool kv_rot_ok(KvRotStatus status) noexcept { return status == KvRotStatus::Ok; }

// -----------------------------------------------------------------------------
// Configuration / limits
// -----------------------------------------------------------------------------

enum class KvRotQuantMode : uint8_t {
    Symmetric  = 0,
    Asymmetric = 1,
};

enum class KvRotBitMode : uint8_t {
    Fixed    = 0,
    Adaptive = 1,
};

enum class KvRotScaleFormat : uint8_t {
    Auto     = 0, // row_log8 for symmetric rows, fp16 for asymmetric rows
    Fp16     = 1,
    RowLog8  = 2, // symmetric rows only; fixed or adaptive bit widths
};

struct KvRotConfig {
    uint32_t block_size = 32;
    KvRotQuantMode quant_mode = KvRotQuantMode::Symmetric;
    KvRotBitMode bit_mode = KvRotBitMode::Fixed;
    uint8_t bits = 8; // fixed mode bits (2..8)
    uint8_t min_bits = 2; // adaptive candidate range
    uint8_t max_bits = 8;
    // Adaptive row relative Frobenius error target in [0, 1].
    double target_rel_error = 0.01;
    bool rotate = true;
    KvRotScaleFormat scale_format = KvRotScaleFormat::Auto;
    bool allow_entropy = true;       // still only if actual bytes win
    bool allow_outlier_split = true; // still only if energy skew threshold met
    double outlier_energy_threshold = 0.50; // top |coeff|^2 / block energy
    double outlier_min_error_gain = 0.25;   // require >=25% block MSE drop
    bool allow_raw_fallback = true;  // per-row/global exact raw fallback
    bool lossless_raw = false;       // force whole-container exact raw lane
    uint32_t max_rows = kKvRotMaxRows;
    uint32_t max_width = kKvRotMaxWidth;
    uint64_t max_elements = kKvRotHardMaxElements;
    uint64_t max_wire_bytes = kKvRotHardMaxWireBytes;
};

bool kv_rot_config_valid(const KvRotConfig & cfg, std::string * reason = nullptr) noexcept;

struct KvRotLimits {
    uint32_t max_rows = kKvRotMaxRows;
    uint32_t max_width = kKvRotMaxWidth;
    uint64_t max_elements = kKvRotHardMaxElements;
    uint64_t max_wire_bytes = kKvRotHardMaxWireBytes;
    uint64_t max_blocks = kKvRotHardMaxBlocks;
};

bool kv_rot_limits_valid(const KvRotLimits & limits, std::string * reason = nullptr) noexcept;

// -----------------------------------------------------------------------------
// Statistics / receipt
// -----------------------------------------------------------------------------

struct KvRotStats {
    uint32_t rows = 0;
    uint32_t width = 0;
    uint32_t block_size = 0;
    uint32_t blocks_per_row = 0;
    uint32_t total_blocks = 0;
    uint64_t elements = 0;       // rows * width
    uint64_t coded_values = 0;   // rows * blocks_per_row * block_size
    uint64_t raw_bytes = 0;      // elements * 4
    uint64_t payload_bytes = 0;
    uint64_t wire_bytes = 0;
    uint64_t scale_bytes = 0;
    uint64_t code_bytes = 0;
    uint64_t metadata_bytes = 0; // header + row tags + maps + outlier data
    uint32_t scale_bytes_blocks = 0;
    uint32_t code_bits_total = 0;
    uint32_t entropy_rows = 0;
    uint32_t rle_rows = 0;
    uint32_t huffman_rows = 0;
    uint32_t outlier_blocks = 0;
    uint32_t raw_rows = 0;
    uint32_t bits_used_min = 0;
    uint32_t bits_used_max = 0;
    uint32_t bits_histogram[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    double compression_ratio = 1.0;   // raw_bytes / wire_bytes (higher better)
    double memory_ratio = 1.0;        // wire_bytes / raw_bytes
    double bits_per_value = 0.0;      // wire_bytes * 8 / elements
    double rel_frobenius_error = 0.0; // measured on decoded float output
    double mae = 0.0;
    double max_abs_error = 0.0;
    bool rotated = false;
    bool asymmetric = false;
    bool adaptive = false;
    bool entropy_used = false;
    bool outlier_used = false;
    bool row_log8_scales = false;
    bool lossless = false;
    bool raw_fallback_used = false;
    KvRotStatus status = KvRotStatus::Ok;
};

// -----------------------------------------------------------------------------
// Encode / decode
// -----------------------------------------------------------------------------

// Encode a row-major rows x width float matrix. `wire` is replaced on success
// and cleared on failure. `stats` on success reports actual wire bytes,
// section accounting and exact decoder reconstruction error (measured against
// the same float reconstruction decode produces).
KvRotStatus kv_rot_encode(const float * data,
                          uint32_t rows,
                          uint32_t width,
                          const KvRotConfig & cfg,
                          std::vector<uint8_t> & wire,
                          KvRotStats * stats = nullptr);

// Validate header, checksum, SHA-256 trailer and full payload before producing
// `out` (rows x width row-major). `out` is cleared on failure.
KvRotStatus kv_rot_decode(const uint8_t * wire,
                          size_t wire_len,
                          std::vector<float> & out,
                          uint32_t * out_rows = nullptr,
                          uint32_t * out_width = nullptr,
                          KvRotStats * stats = nullptr,
                          const KvRotLimits & limits = KvRotLimits{});

// Self-contained primitives for receipts and wire integrity.
uint64_t kv_rot_fnv1a64(const uint8_t * data, size_t len) noexcept;
void kv_rot_sha256(const uint8_t * data, size_t len, uint8_t out[32]) noexcept;
std::string kv_rot_sha256_hex(const void * data, size_t len);

struct KvRotReceipt {
    uint32_t version = 1;
    uint32_t rows = 0;
    uint32_t width = 0;
    uint32_t block_size = 0;
    uint32_t total_blocks = 0;
    uint32_t bits_used_min = 0;
    uint32_t bits_used_max = 0;
    uint32_t entropy_rows = 0;
    uint32_t outlier_blocks = 0;
    uint32_t raw_rows = 0;
    uint64_t raw_bytes = 0;
    uint64_t payload_bytes = 0;
    uint64_t wire_bytes = 0;
    double compression_ratio = 1.0;
    double rel_frobenius_error = 0.0;
    bool rotated = false;
    bool asymmetric = false;
    bool adaptive = false;
    bool lossless = false;
    bool row_log8_scales = false;
    std::string wire_sha256;     // lowercase hex SHA-256 over wire bytes
    std::string canonical;       // deterministic single-line receipt
    std::string receipt_sha256;  // SHA-256 over `canonical`
};

std::string kv_rot_receipt_canonical(const KvRotReceipt & receipt);
KvRotReceipt kv_rot_receipt(const std::vector<uint8_t> & wire, const KvRotStats & stats);

} // namespace kvrotent
} // namespace cyber_llama
