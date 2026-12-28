#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic lossless entropy/RLE/bit-level codec for quantized
// KV residuals and quantized coefficients (int32 residuals, int8, int4).
//
// Purely CLASSICAL CPU code (C++17 standard library only). No quantum, GPU,
// accelerator, llama/ggml or network dependency. Synthetic fixtures in tests
// are proof obligations, not model-quality claims. Given identical inputs the
// output wire bytes are bit-identical.
//
// Container (little-endian, self-describing, fail-closed):
//   64-byte header
//     [ 0.. 4) magic "KVEN"
//     [ 4.. 6) version u16 = 1
//     [ 6]     value kind u8: 0=int32 residual, 1=int8, 2=int4 [-8,7]
//     [ 7]     flags u8: bit0 row layout (row_width > 0)
//     [ 8..12) row_width u32 (0 = flat; else value_count % row_width == 0)
//     [12..16) block_size u32 (1..4096)
//     [16..24) value_count u64 (> 0)
//     [24..28) block_count u32 (= ceil(value_count / block_size))
//     [28..32) row_count u32 (0 flat; else value_count / row_width)
//     [32..40) payload_bytes u64
//     [40..48) checksum64 = FNV-1a 64 over header[0..40) || header[48..64)
//                            || payload
//     [48..56) reserved = 0
//     [56..60) modes_used u32 bitmask (bits 0..3; matches actual block modes)
//     [60..62) header_bytes u16 = 64
//     [62..64) reserved = 0
//   payload_bytes of block records:
//     u8 mode (0 fixed, 1 huffman, 2 rice, 3 rle), u8 reserved=0,
//     u16 reserved=0, u32 encoded_len, encoded_len bytes of mode payload.
//   32-byte trailer: SHA-256 over header[0..64) || payload.
//
// Per-block modes (all exact lossless; selection minimizes actual payload bytes
// in Auto mode, deterministic tie-break to the lower mode number):
//   Fixed   : u8 bits (0..kind width), zigzag values bit-packed LSB-first,
//             exact canonical width = max zigzag bit length of the block.
//   Huffman : canonical Huffman table sorted by ascending signed symbol value
//             (varint zigzag value + u8 code length; single symbol len 0),
//             bitstream MSB-first, Kraft-checked, padding bits zero.
//   Rice    : u8 k (0..31), zigzag values coded as unary(q) + k remainder bits
//             LSB-first, where k is the bit-cost-minimizing parameter.
//   RLE     : varint run_count, then (varint zigzag value, varint run length)
//             pairs; adjacent runs must not repeat the same value.
//
// Varints are canonical unsigned LEB128 (5-byte max for u32, no overlong
// forms). Decode validates magic/version/header/reserved fields/exact sizes/
// block bounds/checksum/SHA/canonical codebooks/padding/trailing bytes and
// enforces typed limits against truncation, tamper and expansion bombs.
//
// Failures are typed as "NODATA:<reason>" for absent/invalid inputs or
// "RED:<reason>" for integrity violations. Nothing silently succeeds or zeroes.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kventropy {

constexpr size_t   kKvEntropyHeaderBytes   = 64;
constexpr size_t   kKvEntropyTrailerBytes  = 32;
constexpr size_t   kKvEntropyBlockHeaderBytes = 8;
constexpr uint16_t kKvEntropyWireVersion   = 1;
constexpr uint32_t kKvEntropyMaxBlockSize  = 4096;
constexpr uint8_t  kKvEntropyMaxHuffBits   = 24;
constexpr uint64_t kKvEntropyHardMaxValues = 1ull << 24;      // 16,777,216 values
constexpr uint64_t kKvEntropyHardMaxWireBytes = 256ull << 20; // 256 MiB

// -----------------------------------------------------------------------------
// Typed status / NODATA / RED reasons
// -----------------------------------------------------------------------------

enum class KvEntropyStatus : int32_t {
    Ok                   = 0,
    InvalidArgument      = -1,
    InvalidConfig        = -2,
    EmptyInput           = -3,
    ShapeMismatch        = -4,
    InvalidValue         = -5,
    UnsupportedMode      = -6,
    EncodeLimit          = -7,
    TruncatedWire        = -10,
    BadMagic             = -11,
    UnsupportedVersion   = -12,
    MalformedHeader      = -13,
    ChecksumMismatch     = -14,
    ShaMismatch          = -15,
    MalformedPayload     = -16,
    NonCanonical         = -17,
    ExpandedBomb         = -18,
    DecodeOverflow       = -19,
    DecodeRange          = -20,
    TrailingData         = -21,
};

// "OK", "NODATA:<reason>" or "RED:<reason>".
const char * kv_entropy_status_reason(KvEntropyStatus status);
inline bool kv_entropy_ok(KvEntropyStatus status) {
    return status == KvEntropyStatus::Ok;
}

// -----------------------------------------------------------------------------
// Enums / configuration / limits
// -----------------------------------------------------------------------------

enum class KvEntropyMode : uint8_t {
    Fixed   = 0,
    Huffman = 1,
    Rice    = 2,
    Rle     = 3,
    Auto    = 4, // per-block smallest actual payload among allowed modes
};

const char * kv_entropy_mode_name(KvEntropyMode mode);

enum class KvEntropyValueKind : uint8_t {
    Residual32 = 0, // arbitrary signed int32 quantized residual
    Int8       = 1, // signed int8
    Int4       = 2, // signed int4 in [-8, 7]
};

const char * kv_entropy_value_kind_name(KvEntropyValueKind kind);
uint8_t kv_entropy_kind_baseline_bits(KvEntropyValueKind kind);

// Execution-class tag; classical CPU implementation only.
const char * kv_entropy_execution_class();

struct KvEntropyConfig {
    uint32_t block_size = 256; // 1..4096 values per block
    uint32_t row_width = 0;    // 0 = flat; else must divide the value count
    KvEntropyMode mode = KvEntropyMode::Auto;
    // Which modes Auto may pick. Forced modes ignore these flags.
    bool allow_fixed = true;
    bool allow_huffman = true;
    bool allow_rice = true;
    bool allow_rle = true;
    uint64_t max_values = kKvEntropyHardMaxValues;
    uint64_t max_wire_bytes = kKvEntropyHardMaxWireBytes;
};

// True iff all config fields are self-consistent and within hard ceilings.
// On failure writes "NODATA:<detail>" to reason if given.
bool kv_entropy_config_valid(const KvEntropyConfig & cfg,
                             std::string * reason = nullptr);

struct KvEntropyLimits {
    uint64_t max_values = kKvEntropyHardMaxValues;
    uint64_t max_wire_bytes = kKvEntropyHardMaxWireBytes;
    uint32_t max_block_size = kKvEntropyMaxBlockSize;
    uint32_t max_blocks = 1u << 24;
};

bool kv_entropy_limits_valid(const KvEntropyLimits & limits,
                             std::string * reason = nullptr);

// -----------------------------------------------------------------------------
// Statistics / deterministic receipt
// -----------------------------------------------------------------------------

struct KvEntropyStats {
    KvEntropyValueKind kind = KvEntropyValueKind::Residual32;
    uint64_t values = 0;
    uint32_t rows = 0;
    uint32_t row_width = 0;
    uint32_t blocks = 0;
    uint64_t baseline_bytes = 0; // ceil(values * kind_bits / 8)
    uint64_t payload_bytes = 0;
    uint64_t wire_bytes = 0;
    double memory_ratio = 0.0;      // wire_bytes / baseline_bytes
    double compression_ratio = 0.0; // baseline_bytes / wire_bytes (higher better)
    double bits_per_value_payload = 0.0;
    uint32_t mode_counts[4] = {0, 0, 0, 0};
    uint32_t modes_used = 0;
    KvEntropyStatus status = KvEntropyStatus::Ok;
};

struct KvEntropyReceipt {
    uint32_t version = 1;
    KvEntropyValueKind kind = KvEntropyValueKind::Residual32;
    uint64_t values = 0;
    uint32_t rows = 0;
    uint32_t row_width = 0;
    uint32_t blocks = 0;
    uint32_t mode_counts[4] = {0, 0, 0, 0};
    uint32_t modes_used = 0;
    uint64_t baseline_bytes = 0;
    uint64_t payload_bytes = 0;
    uint64_t wire_bytes = 0;
    double compression_ratio = 0.0;
    std::string sha256;          // lowercase hex SHA-256 over raw wire bytes
    std::string canonical;       // deterministic canonical one-line receipt
    std::string receipt_sha256;  // SHA-256 over `canonical`
};

// Self-contained primitives used by wire integrity and receipts.
uint64_t kv_entropy_fnv1a64(const uint8_t * data, size_t len);
std::string kv_entropy_sha256_hex(const void * data, size_t len);

// Deterministic canonical form of a receipt (single line, no locale-dependent
// decimal formatting). `kv_entropy_receipt` binds it to the exact wire bytes.
std::string kv_entropy_receipt_canonical(const KvEntropyReceipt & receipt);
KvEntropyReceipt kv_entropy_receipt(const std::vector<uint8_t> & wire,
                                    const KvEntropyStats & stats);

// -----------------------------------------------------------------------------
// One-shot encode / decode
// -----------------------------------------------------------------------------
//
// Encode returns Ok and fills `wire` (replacing previous contents); on failure
// `wire` is cleared and stats->status (if given) names the failure.
// Decode validates the entire wire before producing `out`; on failure `out` is
// cleared. Generic decode accepts any value kind and emits int32 values; typed
// decoders require a matching header kind and validate range.

KvEntropyStatus kv_entropy_encode_residual32(const int32_t * data, size_t n,
                                             const KvEntropyConfig & cfg,
                                             std::vector<uint8_t> & wire,
                                             KvEntropyStats * stats = nullptr);
KvEntropyStatus kv_entropy_encode_int8(const int8_t * data, size_t n,
                                       const KvEntropyConfig & cfg,
                                       std::vector<uint8_t> & wire,
                                       KvEntropyStats * stats = nullptr);
KvEntropyStatus kv_entropy_encode_int4(const int8_t * data, size_t n,
                                       const KvEntropyConfig & cfg,
                                       std::vector<uint8_t> & wire,
                                       KvEntropyStats * stats = nullptr);

// Alias for residual32.
inline KvEntropyStatus kv_entropy_encode_int32(const int32_t * data, size_t n,
                                               const KvEntropyConfig & cfg,
                                               std::vector<uint8_t> & wire,
                                               KvEntropyStats * stats = nullptr) {
    return kv_entropy_encode_residual32(data, n, cfg, wire, stats);
}

KvEntropyStatus kv_entropy_decode(const uint8_t * wire, size_t wire_len,
                                  std::vector<int32_t> & out,
                                  KvEntropyStats * stats = nullptr,
                                  const KvEntropyLimits & limits = KvEntropyLimits{});
KvEntropyStatus kv_entropy_decode_int8(const uint8_t * wire, size_t wire_len,
                                       std::vector<int8_t> & out,
                                       KvEntropyStats * stats = nullptr,
                                       const KvEntropyLimits & limits = KvEntropyLimits{});
KvEntropyStatus kv_entropy_decode_int4(const uint8_t * wire, size_t wire_len,
                                       std::vector<int8_t> & out,
                                       KvEntropyStats * stats = nullptr,
                                       const KvEntropyLimits & limits = KvEntropyLimits{});

// Packed int4 helpers: two's-complement nibbles, low nibble first (value 2i in
// bits 0..3, value 2i+1 in bits 4..7); odd-count high nibble is zero.
KvEntropyStatus kv_entropy_pack_int4(const int8_t * values, size_t n,
                                     std::vector<uint8_t> & packed);
KvEntropyStatus kv_entropy_unpack_int4(const uint8_t * packed, size_t packed_bytes,
                                       size_t n, std::vector<int8_t> & out);

// -----------------------------------------------------------------------------
// Streaming / bounded two-pass encoder
// -----------------------------------------------------------------------------
//
// begin() resets the encoder. push*() accepts values in arbitrary chunks;
// complete blocks are two-pass encoded (pass 1 gathers statistics/max bits/
// frequencies, pass 2 emits) and appended immediately, so working memory is
// bounded by one block plus the growing payload. finish() flushes the final
// partial block, validates row layout, and emits header + payload + SHA-256
// trailer. Chunking never changes the output bytes: streaming and one-shot
// produce bit-identical wire. On any error the failing status is latched and
// returned by subsequent push/finish calls.

class KvEntropyEncoder {
public:
    KvEntropyEncoder();

    KvEntropyStatus begin(const KvEntropyConfig & cfg, KvEntropyValueKind kind);
    KvEntropyStatus push(const int32_t * values, size_t n);
    KvEntropyStatus push_int8(const int8_t * values, size_t n);
    KvEntropyStatus push_int4(const int8_t * values, size_t n);
    KvEntropyStatus finish(std::vector<uint8_t> & wire,
                           KvEntropyStats * stats = nullptr);

    KvEntropyStats stats() const;

private:
    KvEntropyStatus accept_value(int32_t value);
    KvEntropyStatus flush_block(bool final_block);
    void fill_stats(KvEntropyStats & stats, uint64_t wire_bytes) const;

    KvEntropyConfig cfg_;
    KvEntropyValueKind kind_ = KvEntropyValueKind::Residual32;
    bool started_ = false;
    bool finished_ = false;
    KvEntropyStatus status_ = KvEntropyStatus::Ok;
    uint64_t total_values_ = 0;
    uint32_t blocks_ = 0;
    uint32_t mode_counts_[4] = {0, 0, 0, 0};
    uint32_t modes_used_ = 0;
    std::vector<int32_t> pending_;
    std::vector<uint8_t> payload_;
};

} // namespace kventropy
} // namespace cyber_llama
