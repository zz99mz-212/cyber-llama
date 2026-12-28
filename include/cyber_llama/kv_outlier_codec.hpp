#pragma once

// Clean-room deterministic outlier-aware channel-splitting KV block codec.
//
// This is a purely CLASSICAL CPU codec for a KV block (a row-major matrix of
// `rows` tokens x `width` channels). KV activation blocks are heavy tailed: a
// handful of channels (or coordinates) carry most of the energy while the rest
// are small. Uniform quantization spends the same bit width everywhere, so the
// outliers force a huge scale and crush the dense remainder.
//
// This codec splits the block instead:
//   1. Detect/select the top-k outlier channels (by summed squared energy over
//      the rows) or coordinates (by magnitude), deterministically, ties broken
//      by index.
//   2. Store the outliers at high precision (IEEE-754 binary32, or binary16
//      with an automatic per-channel binary32 fallback when a value is not
//      representable in binary16).
//   3. Flatten the remaining dense values, split them into power-of-two blocks,
//      apply a normalized Hadamard rotation (optional) and symmetric per-block
//      scalar quantization. The bit width of every block is allocated from an
//      error budget (or fixed), with an exact raw binary32 fallback for blocks
//      that stay over budget ("high entropy" escape).
//
// The selection, rotation, scale, rounding and packing are all deterministic:
// identical inputs produce bit-identical wire bytes.
//
// Nothing here is quantum, GPU or hardware-specific, and no quantum speedup is
// claimed. Synthetic fixtures in the test are proof obligations, not claims
// about model quality.
//
// Wire format (little-endian, self-describing, fail-closed):
//   container header, 48 bytes
//     [ 0.. 4)  magic        = "KVOC"
//     [ 4.. 6)  version      = 1 (u16)
//     [ 6.. 7)  flags        = bit0 rotate | bit1 adaptive bits
//                             | bit2 exact fallback
//     [ 7.. 8)  select_mode  = 0 channel | 1 coordinate
//     [ 8..12)  rows
//     [12..16)  width
//     [16..20)  outlier_count (actual selected k)
//     [20..24)  block_size
//     [24..25)  min_bits
//     [25..26)  max_bits
//     [26..27)  base_bits
//     [27..28)  outlier_precision (0 f32 | 1 f16 requested)
//     [28..32)  dense_blocks
//     [32..36)  payload_bytes
//     [36..40)  reserved     = 0
//     [40..48)  checksum     = FNV-1a 64 over header[0..40) then payload
//   payload
//   trailer, 32 bytes: SHA-256 over the header and the payload
//
//   payload
//     precision bitmap: ceil(k/8) bytes, bit i = 1 -> binary16 for the i-th
//                       selected index (in ascending index order)
//     indices: k x u16 channel ids (channel mode) or k x u32 flat ids
//              (coordinate mode), strictly ascending
//     outlier values: per selected index, `rows` values in channel mode
//                     (or one value in coordinate mode), binary16 or
//                     binary32 bits per the bitmap
//     dense blocks: for each block of the flattened non-outlier values
//                   (row-major, block_size values, final block short):
//                     u8 meta  = bits in [0..6], bit7 = raw binary32 escape
//                     f32 scale (absent for raw)
//                     ceil(block_size * bits / 8) packed code bytes (LSB-first,
//                     symmetric offset code = q + (2^(bits-1) - 1)), or
//                     `count` x f32 for a raw block
//
// Failures are typed: `NODATA:<reason>` for absent/invalid inputs and
// `RED:<reason>` for integrity violations (truncation, magic, version,
// checksum, digest, malformed payload). Nothing is ever reported as a silent
// zero or a pass.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvoutlier {

// Container header / trailer sizes.
constexpr size_t   kKvOutlierHeaderBytes = 48;
constexpr size_t   kKvOutlierDigestBytes = 32;

// Hard bounds (fail-closed, checked before any pointer arithmetic).
constexpr uint32_t kKvOutlierMaxRows      = 1u << 20;
constexpr uint32_t kKvOutlierMaxWidth     = 1u << 20;
constexpr uint64_t kKvOutlierMaxElements  = 1ull << 26; // 64M floats = 256 MiB
constexpr uint32_t kKvOutlierMaxBlockSize = 4096;
constexpr uint8_t  kKvOutlierMinBits      = 2;
constexpr uint8_t  kKvOutlierMaxBits      = 8;
// Channel ids are u16 on the wire.
constexpr uint32_t kKvOutlierMaxChannelId = 65535;

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------

enum class KvOutlierStatus : int32_t {
    Ok                       = 0,
    InvalidArgument          = -1,
    InvalidConfig            = -2,
    ShapeMismatch            = -3,
    NonFiniteInput           = -4,
    Overflow                 = -5,
    EmptyInput               = -6,
    ErrorBudgetUnsatisfiable = -7,
    TruncatedWire            = -8,
    BadMagic                 = -9,
    UnsupportedVersion       = -10,
    ChecksumMismatch         = -11,
    DigestMismatch           = -12,
    MalformedPayload         = -13,
};

// "OK", "NODATA:<reason>" or "RED:<reason>".
const char * kv_outlier_status_reason(KvOutlierStatus status);

inline bool kv_outlier_ok(KvOutlierStatus status) { return status == KvOutlierStatus::Ok; }

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

enum class KvOutlierSelectMode : uint8_t {
    Channel    = 0, // top-k channels by summed squared energy across rows
    Coordinate = 1, // top-k individual elements by magnitude
};

const char * kv_outlier_select_mode_name(KvOutlierSelectMode mode);

enum class KvOutlierPrecision : uint8_t {
    F32 = 0, // exact binary32 outlier values
    F16 = 1, // binary16, per-channel binary32 fallback when not representable
};

struct KvOutlierConfig {
    // Dense quantization block, 1..4096. Rotation requires a power of two.
    uint32_t block_size = 64;
    // Maximum number of outlier channels/coordinates. Clamped to the number of
    // non-zero-energy candidates (and to width / rows*width).
    uint32_t outlier_k = 4;
    KvOutlierSelectMode select_mode = KvOutlierSelectMode::Channel;
    KvOutlierPrecision outlier_precision = KvOutlierPrecision::F16;
    // Fixed bit width used when adaptive_bits is false.
    uint8_t  base_bits = 4;
    uint8_t  min_bits  = 2;
    uint8_t  max_bits  = 8;
    // Normalized Hadamard rotation before dense quantization.
    bool     rotate = true;
    // Allocate each dense block's bit width from `target_rel_error`.
    bool     adaptive_bits = true;
    // Per-block relative Frobenius error budget for the dense values.
    double   target_rel_error = 0.01;
    // Fall back to exact binary32 when a block cannot meet the budget.
    // With this false an unsatisfiable budget is a typed error.
    bool     exact_fallback = true;
};

// True iff the config is self-consistent. `width` (0 = unknown at config time)
// additionally bounds channel-mode ids and channel-mode selection.
bool kv_outlier_config_valid(const KvOutlierConfig & cfg, uint32_t width = 0);

// -----------------------------------------------------------------------------
// Statistics / receipt
// -----------------------------------------------------------------------------

struct KvOutlierStats {
    uint32_t rows = 0;
    uint32_t width = 0;
    uint32_t outlier_count = 0;
    uint32_t dense_elements = 0;
    uint64_t raw_bytes = 0;   // rows * width * sizeof(float)
    uint64_t wire_bytes = 0;
    double   memory_ratio = 1.0; // wire_bytes / raw_bytes
    // Actual byte accounting; the sections sum to wire_bytes.
    uint64_t header_bytes = 0; // container header + SHA-256 digest trailer (80)
    uint64_t index_bytes = 0;        // precision bitmap + indices
    uint64_t outlier_bytes = 0;      // high-precision outlier values
    uint64_t dense_meta_bytes = 0;   // per-block meta + scales
    uint64_t dense_payload_bytes = 0; // packed quantized codes
    uint64_t raw_fallback_bytes = 0; // exact binary32 escape blocks
    uint32_t dense_blocks = 0;
    uint32_t raw_blocks = 0;
    uint32_t f16_outliers = 0;
    uint32_t f32_outliers = 0;
    uint64_t bits_sum = 0;
    uint8_t  bits_min = 0;
    uint8_t  bits_max = 0;
    // Reconstruction error against the reference (encode side only; a decode
    // has no reference, so these stay zero there).
    double   rel_frobenius_error = 0.0;
    double   mae = 0.0;
    double   max_abs_error = 0.0;
    KvOutlierStatus status = KvOutlierStatus::Ok;
};

struct KvOutlierReceipt {
    uint32_t rows = 0;
    uint32_t width = 0;
    uint32_t outlier_count = 0;
    uint64_t wire_bytes = 0;
    uint64_t raw_bytes = 0;
    double   memory_ratio = 1.0;
    double   rel_frobenius_error = 0.0;
    uint8_t  digest[32] = {}; // SHA-256 of the wire bytes
};

KvOutlierReceipt kv_outlier_receipt(const std::vector<uint8_t> & wire,
                                    const KvOutlierStats & stats);
std::string kv_outlier_digest_hex(const uint8_t digest[32]);
std::string kv_outlier_receipt_canonical(const KvOutlierReceipt & receipt);

// -----------------------------------------------------------------------------
// Primitives exposed for receipts and forensic test vectors
// -----------------------------------------------------------------------------

void     kv_outlier_sha256(const uint8_t * data, size_t len, uint8_t out[32]);
uint64_t kv_outlier_fnv1a64(const uint8_t * data, size_t len);

// Recomputes the header checksum and the SHA-256 trailer in place.
// For test-vector construction and forensic repair only: production decode
// never calls this; it always verifies the sealed wire as received.
KvOutlierStatus kv_outlier_reseal(std::vector<uint8_t> & wire);

// -----------------------------------------------------------------------------
// Encode / decode
// -----------------------------------------------------------------------------
//
// `data` holds rows * width floats, row-major, all finite. Encode validates the
// shape, the config and finiteness; decode validates the digest, the checksum,
// every field, every index and every block before emitting values. `out` is
// cleared on failure.

KvOutlierStatus kv_outlier_encode_block(const float * data, size_t rows, size_t width,
                                        const KvOutlierConfig & cfg,
                                        std::vector<uint8_t> & wire,
                                        KvOutlierStats * stats = nullptr);

KvOutlierStatus kv_outlier_decode_block(const uint8_t * wire, size_t wire_len,
                                        std::vector<float> & out,
                                        size_t & rows, size_t & width,
                                        KvOutlierStats * stats = nullptr);

// -----------------------------------------------------------------------------
// Selection helpers (integration seam for kv_engine / spectral_tensor_kv)
// -----------------------------------------------------------------------------

// Per-channel summed squared energy across rows (deterministic, double).
void kv_outlier_channel_energy(const float * data, size_t rows, size_t width,
                               std::vector<double> & energy);

// Deterministic top-k channel ids (ascending id order), skipping zero energy.
std::vector<uint16_t> kv_outlier_select_channels(const float * data, size_t rows,
                                                 size_t width, uint32_t k);

} // namespace kvoutlier
} // namespace cyber_llama
