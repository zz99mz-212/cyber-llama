#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic block FP8 / microscaling KV codec (PROTOTYPE).
//
// Purely CLASSICAL CPU numerical code (C++17 standard library only). No
// quantum algorithm, quantum speedup, GPU or accelerator claim is made. All
// fixtures in tests are synthetic proof obligations, not model-quality claims.
// Given identical inputs and configuration the wire bytes are bit-identical.
//
// Formats
// -------
//   E4M3 (OCP finite-only): sign 1, exponent 4 (bias 7), mantissa 3.
//         max finite = 448 (0x7E / 0xFE); 0x7F / 0xFF are NaN sentinels;
//         no Inf encoding. Min normal 2^-6, min subnormal 2^-9.
//   E5M2 (IEEE-like): sign 1, exponent 5 (bias 15), mantissa 2.
//         max finite = 57344 (0x7B / 0xFB); exp=31 (0x7C..0x7F / 0xFC..0xFF)
//         are Inf/NaN sentinels. Min normal 2^-14, min subnormal 2^-16.
//
// Block model / microscaling
// --------------------------
// A KV buffer is `rows` rows of `row_width` fp32 values (row_width == 0 means
// one flat row). Each row is cut into blocks of `block_size` (a power of two
// in [8, 4096]); the final partial block of a row has fewer values. A block
// shares one signed power-of-two exponent e (the "microscale"): every value is
// scaled by 2^-e, encoded as one FP8 byte, and decoded as fp8_value * 2^e.
// The base exponent puts the largest magnitude in (max_finite/2, max_finite],
// so the full code range is used without overflow. With adaptive_scale the
// encoder also tries exponents base-2 .. base+1 and deterministically keeps
// the one with the smallest exact block SSE (ties: nearest to base, then
// smaller exponent; overflow-on-error candidates are skipped).
//
// Optional rotation: full blocks are transformed with the orthonormal
// Walsh-Hadamard transform (FWHT) before FP8 quantization and the same
// transform (self-inverse) is applied after dequantization. Partial blocks
// are never rotated. Rotation spreads outlier energy across the block without
// changing the L2 norm; it is a classical orthogonal change of basis.
//
// Adaptive block size: when enabled, the encoder evaluates every block size in
// `block_size_ladder` (canonicalized sorted/unique), keeps candidates whose
// exact measured relative Frobenius error satisfies `max_rel_error` (when > 0),
// and picks the smallest wire; ties break on lower error, then smaller block
// size. If no candidate satisfies the error budget: exact raw fallback when
// allowed, otherwise NODATA:error-budget-unsatisfiable.
//
// Rounding modes (scalar and block): round-to-nearest-even, round-to-nearest
// half-away-from-zero, and truncate-toward-zero. Overflow policy: clamp to the
// signed max finite (default, counts saturated codes) or typed NODATA:overflow.
// Input NaN/Inf is always rejected by encode (NODATA:non-finite-input);
// sentinel FP8 codes (NaN or Inf bit patterns) are never emitted by encode and
// are rejected fail-closed by decode (RED:decode-sentinel).
//
// Wire format (little-endian, self-describing, fail-closed), 64-byte header:
//   [ 0.. 4) magic        = "KVF8"
//   [ 4.. 6) version      = 1 (u16)
//   [ 6]     format       u8: 0 = E4M3, 1 = E5M2
//   [ 7]     flags        u8: bit0 rotated | bit1 raw lane
//                              | bit2 adaptive_scale | bit3 adaptive_block_size
//                              (bits 4..7 reserved, must be 0)
//   [ 8..10) block_size   u16 (power of two 8..4096; 0 for raw lane)
//   [10..12) header_bytes u16 = 64
//   [12]     rounding     u8: 0 = nearest-even, 1 = nearest-away, 2 = toward-0
//   [13]     saturation   u8: 0 = clamp max finite, 1 = error on overflow
//   [14..16) reserved0    = 0
//   [16..24) elements     u64
//   [24..32) blocks       u64 (0 for raw lane)
//   [32..40) meta_bytes   u64 (= blocks * 2, or 0 for raw lane)
//   [40..48) payload_bytes u64 (= elements for FP8, or elements * 4 for raw)
//   [48..56) checksum     u64 = FNV-1a 64 over
//                              header[0..48) || header[56..64) || meta || payload
//   [56..60) rows         u32 (>= 1)
//   [60..64) row_width    u32 (>= 1); elements == rows * row_width (checked)
//   meta:    blocks x i16 little-endian signed power-of-two exponent per block
//   payload: FP8 lane: elements u8 codes in block order (block_size codes per
//            full block, partial tail per row); each code decodes to its fp8
//            value times 2^exponent_of_that_block.
//            raw lane: elements IEEE-754 binary32 little-endian values (the
//            original bit pattern, exact lossless fallback).
//   trailer: 32-byte SHA-256 over header || meta || payload.
//
// Decode validates, before returning output: sizes/truncation/trailing bytes,
// magic/version/header_bytes, format/flags/rounding/saturation/reserved,
// shape invariants (elements == rows*row_width, exact block count), hard
// element/block/wire ceilings, checksum, SHA-256, exponent range, sentinel
// codes, non-finite raw payload and finite reconstruction. Any failure clears
// `out` and returns a typed status rendered as "NODATA:<reason>" (absent or
// invalid input / unsatisfiable budget) or "RED:<reason>" (wire integrity or
// format violation).
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvfp8 {

constexpr size_t   kKvFp8HeaderBytes       = 64;
constexpr size_t   kKvFp8TrailerBytes      = 32;
constexpr uint16_t kKvFp8WireVersion       = 1;
constexpr uint32_t kKvFp8MinBlockSize      = 8;
constexpr uint32_t kKvFp8MaxBlockSize      = 4096;
constexpr uint64_t kKvFp8HardMaxElements   = 1ull << 24; // 16M floats
constexpr uint64_t kKvFp8HardMaxBlocks     = 1ull << 24;
constexpr uint64_t kKvFp8HardMaxWireBytes  = 256ull << 20; // 256 MiB
constexpr int      kKvFp8MinExponent       = -200;
constexpr int      kKvFp8MaxExponent       = 200;
constexpr uint32_t kKvFp8MaxBlockSizeLadder = 16;

// -----------------------------------------------------------------------------
// Typed status / NODATA / RED reasons
// -----------------------------------------------------------------------------

enum class KvFp8Status : int32_t {
    Ok                       = 0,
    InvalidArgument          = -1,
    InvalidConfig            = -2,
    EmptyInput               = -3,
    NonFiniteInput           = -4,
    ShapeMismatch            = -5,
    Overflow                 = -6,
    ErrorBudgetUnsatisfiable = -7,
    EncodeLimit              = -8,

    TruncatedWire            = -10,
    BadMagic                 = -11,
    UnsupportedVersion       = -12,
    MalformedHeader          = -13,
    ChecksumMismatch         = -14,
    ShaMismatch              = -15,
    MalformedPayload         = -16,
    NonCanonical             = -17,
    DecodeSentinel           = -18,
    DecodeOverflow           = -19,
    TrailingBytes            = -20,
    GuardViolation           = -21,
    DecodeRange              = -22,
    WireShapeMismatch        = -23,
    NonFinitePayload         = -24,
    DecodeLimit              = -25,
};

// "OK", "NODATA:<reason>" or "RED:<reason>".
const char * kv_fp8_status_reason(KvFp8Status status) noexcept;
inline bool kv_fp8_ok(KvFp8Status s) { return s == KvFp8Status::Ok; }
inline bool kv_fp8_red(KvFp8Status s) { return static_cast<int32_t>(s) <= -10; }

// -----------------------------------------------------------------------------
// Formats, rounding, scalar FP8 primitives
// -----------------------------------------------------------------------------

enum class KvFp8Format : uint8_t {
    E4M3 = 0,
    E5M2 = 1,
};

enum class KvFp8Rounding : uint8_t {
    NearestEven         = 0,
    NearestAwayFromZero = 1,
    TowardZero          = 2,
};

enum class KvFp8Overflow : uint8_t {
    ClampMaxFinite = 0,
    ErrorOnOverflow = 1,
};

const char * kv_fp8_format_name(KvFp8Format format) noexcept;
const char * kv_fp8_rounding_name(KvFp8Rounding rounding) noexcept;
const char * kv_fp8_overflow_name(KvFp8Overflow overflow) noexcept;
const char * kv_fp8_execution_class() noexcept; // "CLASSICAL_CPU_NO_QUANTUM"

double kv_fp8_max_finite(KvFp8Format format) noexcept;

// True iff `code` is a NaN/Inf sentinel bit pattern for the format.
bool kv_fp8_is_sentinel(KvFp8Format format, uint8_t code) noexcept;

// Exact finite value of `code` in the FP8 numeric domain (does not apply any
// block exponent). Returns false for a NaN/Inf sentinel without touching
// `value_out`.
bool kv_fp8_decode_scalar(KvFp8Format format, uint8_t code,
                          double & value_out) noexcept;

// Encodes finite `value` into an FP8 code with the selected rounding and
// overflow policy. `saturated_out` is set true iff the value exceeded the
// finite maximum and was clamped. Non-finite input -> NODATA:non-finite-input;
// out-of-range with ErrorOnOverflow -> NODATA:overflow. `code_out` is left
// untouched on failure.
KvFp8Status kv_fp8_encode_scalar(KvFp8Format format, double value,
                                 KvFp8Rounding rounding,
                                 KvFp8Overflow overflow,
                                 uint8_t & code_out,
                                 bool & saturated_out) noexcept;

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

struct KvFp8Config {
    KvFp8Format   format   = KvFp8Format::E4M3;
    KvFp8Rounding rounding = KvFp8Rounding::NearestEven;
    KvFp8Overflow overflow = KvFp8Overflow::ClampMaxFinite;

    // Elements per block, power of two in [8, 4096] (ignored when
    // adaptive_block_size is true in favour of block_size_ladder).
    uint32_t block_size = 32;

    // 0 = one flat row; otherwise every row has exactly row_width elements
    // and row_width must divide the element count.
    uint32_t row_width = 0;

    // Orthonormal Hadamard rotation of full blocks.
    bool rotate = true;

    // Try power-of-two exponents base-2 .. base+1 per block, pick min SSE.
    bool adaptive_scale = true;

    // Search block_size_ladder by measured error/wire size.
    bool adaptive_block_size = false;
    std::vector<uint32_t> block_size_ladder = { 16u, 32u, 64u, 128u };

    // Exact raw-f32 lane: forced request, or fallback when an error budget is
    // requested and no compressed candidate satisfies it.
    bool force_raw = false;
    bool allow_raw_fallback = true;

    // Relative Frobenius error budget, [0, 1]; 0 disables the budget gate.
    double max_rel_error = 0.0;

    uint64_t max_elements = kKvFp8HardMaxElements;
    uint64_t max_wire_bytes = kKvFp8HardMaxWireBytes;
};

// True iff every field is self-consistent and within hard ceilings. On failure
// writes "NODATA:invalid-config:<detail>" to reason when given.
bool kv_fp8_config_valid(const KvFp8Config & cfg, std::string * reason = nullptr);

// Number of blocks for a flat element count and block size; 0 when invalid.
size_t kv_fp8_block_count(size_t elements, uint32_t block_size);

// -----------------------------------------------------------------------------
// Statistics and receipt
// -----------------------------------------------------------------------------

struct KvFp8Stats {
    KvFp8Status status = KvFp8Status::Ok;
    uint64_t elements = 0;
    uint64_t rows = 0;
    uint64_t row_width = 0;
    uint64_t blocks = 0;
    uint64_t raw_bytes = 0;       // elements * 4
    uint64_t wire_bytes = 0;
    uint64_t meta_bytes = 0;
    uint64_t payload_bytes = 0;
    // Error metrics against the original input are available only to encode
    // (decode has no original); decode leaves error_metrics_valid false.
    bool     error_metrics_valid = false;
    double   rel_frobenius_error = 0.0;
    double   mae = 0.0;
    double   max_abs_error = 0.0;
    double   memory_ratio = 1.0;  // wire_bytes / raw_bytes
    // Saturated (clamped) code count; only encode can observe it.
    bool     saturated_codes_valid = false;
    uint64_t saturated_codes = 0;
    KvFp8Format   format = KvFp8Format::E4M3;
    KvFp8Rounding rounding = KvFp8Rounding::NearestEven;
    KvFp8Overflow overflow = KvFp8Overflow::ClampMaxFinite;
    uint32_t block_size = 0;
    bool     rotated = false;
    bool     raw_fallback = false;
    bool     adaptive_scale = false;
    bool     adaptive_block_size = false;
};

// -----------------------------------------------------------------------------
// Encode / decode
// -----------------------------------------------------------------------------
//
// kv_fp8_encode validates config, shape and finite input, searches candidate
// block sizes when enabled, and emits a canonical wire. `stats` (optional)
// receives the exact reconstruction error that decode will produce. On any
// failure `wire` is cleared.
//
// kv_fp8_decode validates the complete untrusted envelope before producing
// `out`; it never trusts the header independently of meta/payload. On any
// failure `out` is cleared.

KvFp8Status kv_fp8_encode(const float * data, size_t n, const KvFp8Config & cfg,
                          std::vector<uint8_t> & wire,
                          KvFp8Stats * stats = nullptr);

KvFp8Status kv_fp8_decode(const uint8_t * wire, size_t wire_len,
                          std::vector<float> & out,
                          KvFp8Stats * stats = nullptr);

// -----------------------------------------------------------------------------
// Wire primitives / receipt
// -----------------------------------------------------------------------------

uint64_t kv_fp8_fnv1a64(const uint8_t * data, size_t len) noexcept;
void     kv_fp8_sha256(const uint8_t * data, size_t len, uint8_t out[32]) noexcept;
std::string kv_fp8_hex_digest(const uint8_t digest[32]);
std::string kv_fp8_sha256_hex(const void * data, size_t len);

struct KvFp8Receipt {
    uint16_t version = kKvFp8WireVersion;
    KvFp8Format format = KvFp8Format::E4M3;
    KvFp8Rounding rounding = KvFp8Rounding::NearestEven;
    KvFp8Overflow overflow = KvFp8Overflow::ClampMaxFinite;
    uint64_t elements = 0;
    uint64_t rows = 0;
    uint64_t row_width = 0;
    uint64_t blocks = 0;
    uint64_t raw_bytes = 0;
    uint64_t wire_bytes = 0;
    uint64_t meta_bytes = 0;
    uint64_t payload_bytes = 0;
    uint32_t block_size = 0;
    bool     rotated = false;
    bool     raw_fallback = false;
    bool     adaptive_scale = false;
    bool     adaptive_block_size = false;
    bool     error_metrics_valid = false;
    bool     saturated_codes_valid = false;
    uint64_t saturated_codes = 0;
    double   rel_frobenius_error = 0.0;
    double   memory_ratio = 1.0;
    std::string sha256;          // lowercase hex SHA-256 of the wire bytes
    std::string canonical;       // deterministic one-line receipt
    std::string receipt_sha256;  // SHA-256 of `canonical`
};

KvFp8Receipt kv_fp8_receipt(const std::vector<uint8_t> & wire,
                            const KvFp8Stats & stats);
std::string kv_fp8_receipt_canonical(const KvFp8Receipt & receipt);

// -----------------------------------------------------------------------------
// Matched int8 / KVQL-style scalar quantizer control (synthetic comparison)
// -----------------------------------------------------------------------------
//
// In-module clean-room control with the same flat block tiling, same full-block
// FWHT rotation, and per-block symmetric scalar quantization at `bits` 2..8
// (bits=8 is the matched int8 control). Uses a float block scale = max_abs /
// qmax rather than a power-of-two microscale, and deterministic round-to-
// nearest. It returns measured error and an accounting-only byte estimate; it
// is not a wire codec. Used only to compare synthetic error/ratio behaviour.

struct KvFp8ControlStats {
    KvFp8Status status = KvFp8Status::Ok;
    uint64_t elements = 0;
    uint64_t blocks = 0;
    uint64_t raw_bytes = 0;
    uint64_t wire_bytes = 0;
    uint8_t  bits = 8;
    uint32_t block_size = 0;
    bool     rotated = false;
    double   rel_frobenius_error = 0.0;
    double   mae = 0.0;
    double   max_abs_error = 0.0;
    double   memory_ratio = 1.0;
};

KvFp8Status kv_fp8_control_roundtrip(const float * data, size_t n, uint8_t bits,
                                     uint32_t block_size, bool rotate,
                                     KvFp8ControlStats * stats = nullptr);

} // namespace kvfp8
} // namespace cyber_llama
