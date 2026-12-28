#pragma once

// Clean-room deterministic lattice / vector-quantization KV codec (R205).
//
// A KV cache block (a contiguous run of `block_size` floats from one head or
// row slice) is preconditioned by a normalized Hadamard rotation and then
// vector-quantized against a fixed low-dimensional lattice:
//
//   * E8  (8-D Gosset lattice)  - best shaping gain, one extra parity bit/group
//   * D4  (4-D checkerboard)    - cheaper, no parity bit
//   * Z8  (scaled integer)      - plain cubic-lattice control
//
// Nearest-point quantization uses the Conway-Sloane style parity / coset
// construction for E8 and D4 (rounded point, parity fix on the coordinate with
// the largest rounding residual, compare the D8 point with the D8+1/2 coset)
// and plain rounding for Z8.  The per-block scale is chosen by a bounded,
// deterministic candidate enumeration followed by at most two least-squares
// scale refinements; a candidate is rejected if any integer coordinate leaves
// the signed `coord_bits` range.  The encoder walks a bounded ladder of
// (lattice kind, coordinate bit width) candidates and keeps the smallest record
// that meets the per-block relative-Frobenius error budget.  Blocks that
// overflow every lattice candidate fall back to a symmetric scalar quantizer;
// blocks that cannot meet the budget fall back to an exact raw f32 record when
// `lossless_fallback` is enabled, otherwise the encoder fails closed.
//
// This is classical CPU numerical code (C++17 standard library only).  No
// quantum algorithm, quantum speedup, or hardware claim is made.  Every test
// fixture is synthetic.  Identical inputs produce bit-identical wire bytes and
// receipts.
//
// Wire format (little-endian, self-describing, fail-closed).
//
// Container header, 96 bytes:
//   [ 0.. 4) magic        = "KVLQ"
//   [ 4.. 6) version      = 1
//   [ 6.. 7) codec        = 0 (classical lattice VQ)
//   [ 7.. 8) flags        = bit0 rotated | bit1 raw fallback used
//                          | bit2 scalar fallback used
//   [ 8..12) block_size
//   [12..16) elements
//   [16..20) num_blocks
//   [20..24) layer_id
//   [24..25) requested_lattice (0 E8 | 1 D4 | 2 Z8 | 255 auto)
//   [25..26) min_coord_bits
//   [26..27) max_coord_bits
//   [27..28) reserved = 0
//   [28..32) max_rel_error (f32 metadata bits)
//   [32..36) payload_bytes
//   [36..40) block_records_bytes (= payload_bytes)
//   [40..44) raw_blocks
//   [44..48) scalar_blocks
//   [48..56) checksum = FNV-1a 64 over header[0..48) || payload
//   [56..64) reserved = 0
//   [64..96) sha256   = SHA-256 over header[0..64) || payload
//
// Per-block record (16-byte prefix, then packed payload):
//   [ 0] tag        = 0 E8 | 1 D4 | 2 Z8 | 3 scalar | 4 raw
//   [ 1] dim        = lattice group dimension (8 or 4); 0 for scalar/raw
//   [ 2] coord_bits = lattice coordinate width, or scalar bit width
//   [ 3] flags      = 0 (reserved)
//   [ 4.. 6) count  = valid elements in this block (1..block_size)
//   [ 6.. 8) reserved = 0
//   [ 8..12) scale  = f32 (0 only for an all-zero block)
//   [12..16) rel_error = f32 encoder-measured block relative error
//   lattice payload: for every group of `dim` coordinates, `dim` signed
//                    two's-complement coordinates of `coord_bits` bits, then
//                    (E8 only) one parity bit; LSB-first bit packing.
//   scalar payload:  `count` signed two's-complement codes of `coord_bits` bits.
//   raw payload:     `count` IEEE-754 f32 values (bit-exact).
//
// Decode rejects bad magic/version/codec/flags, non-zero reserved bytes,
// out-of-bounds shapes, arithmetic overflow, trailing/truncated bytes, checksum
// or SHA-256 mismatch, malformed records, invalid lattice/bit widths,
// non-finite or negative scales, non-zero codes under a zero scale, and
// non-finite decoded values.  Failures render as typed "NODATA:<reason>"
// (absent/invalid input) or "RED:<reason>" (integrity, overflow, or
// unsatisfiable budget).

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvlattice {

constexpr uint8_t  kKvLatticeMagic[4]      = {'K', 'V', 'L', 'Q'};
constexpr uint16_t kKvLatticeVersion       = 1;
constexpr uint8_t  kKvLatticeCodec         = 0;
constexpr size_t   kKvLatticeHeaderBytes   = 96;
constexpr size_t   kKvLatticeRecordPrefix = 16;

constexpr uint32_t kKvLatticeMaxBlockSize  = 512;
constexpr uint32_t kKvLatticeMaxElements   = 1u << 24; // 16,777,216 floats
constexpr uint64_t kKvLatticeMaxPayload    = 1ull << 30; // 1 GiB
constexpr uint8_t  kKvLatticeMinCoordBits  = 2;
constexpr uint8_t  kKvLatticeMaxCoordBits  = 12;

constexpr uint8_t kKvLatticeTagE8     = 0;
constexpr uint8_t kKvLatticeTagD4     = 1;
constexpr uint8_t kKvLatticeTagZ8     = 2;
constexpr uint8_t kKvLatticeTagScalar = 3;
constexpr uint8_t kKvLatticeTagRaw    = 4;

constexpr uint8_t kKvLatticeFlagRotated       = 1u << 0;
constexpr uint8_t kKvLatticeFlagRawFallback   = 1u << 1;
constexpr uint8_t kKvLatticeFlagScalarFallback = 1u << 2;
constexpr uint8_t kKvLatticeKnownFlags =
    kKvLatticeFlagRotated | kKvLatticeFlagRawFallback | kKvLatticeFlagScalarFallback;

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------

enum class KvLatticeStatus : int32_t {
    Ok                      = 0,
    InvalidArgument         = -1,
    ConfigInvalid           = -2,
    ShapeMismatch           = -3,
    NonFiniteInput          = -4,
    SizeOverflow            = -5,
    TruncatedWire           = -6,
    TrailingBytes           = -7,
    BadMagic                = -8,
    UnsupportedVersion      = -9,
    UnsupportedCodec        = -10,
    MalformedPayload        = -11,
    ChecksumMismatch        = -12,
    DigestMismatch          = -13,
    NonFiniteDecoded        = -14,
    ErrorBudgetUnsatisfiable = -15,
    QuantizerOverflow       = -16,
};

const char * kv_lattice_status_reason(KvLatticeStatus status) noexcept;

inline bool kv_lattice_ok(KvLatticeStatus status) noexcept {
    return status == KvLatticeStatus::Ok;
}

// -----------------------------------------------------------------------------
// Lattice primitives (exposed for tests and integration)
// -----------------------------------------------------------------------------

enum class KvLatticeKind : uint8_t {
    E8      = 0,
    D4      = 1,
    Integer = 2,
    Auto    = 255,
};

uint32_t kv_lattice_kind_dim(KvLatticeKind kind) noexcept;
const char * kv_lattice_kind_name(KvLatticeKind kind) noexcept;

// Nearest point of the lattice to `in` (classical, deterministic).
// E8/D4 use the rounded-point + parity-fix + coset-comparison construction.
void kv_lattice_nearest_e8(const double in[8], double out[8]) noexcept;
void kv_lattice_nearest_d4(const double in[4], double out[4]) noexcept;
void kv_lattice_nearest_z8(const double in[8], double out[8]) noexcept;

// In-place normalized Hadamard (Walsh-Hadamard) rotation. `n` must be a power
// of two.  The transform is orthogonal and self-inverse.
bool kv_lattice_hadamard(float * v, size_t n) noexcept;

// True if `p` is a point of E8/D4 (integrality + parity), used by tests.
bool kv_lattice_is_e8_point(const double p[8]) noexcept;
bool kv_lattice_is_d4_point(const double p[4]) noexcept;

// -----------------------------------------------------------------------------
// Codec configuration / statistics
// -----------------------------------------------------------------------------

struct KvLatticeConfig {
    // Elements per block.  8..kKvLatticeMaxBlockSize, a multiple of 8, and a
    // power of two when `rotate` is set.
    uint32_t block_size = 64;
    // Requested lattice, or Auto to let the encoder pick per block.
    KvLatticeKind lattice = KvLatticeKind::Auto;
    // Coordinate bit-width ladder tried by the adaptive encoder.
    uint8_t min_coord_bits = 3;
    uint8_t max_coord_bits = 6;
    // Apply the normalized Hadamard rotation before quantizing.
    bool rotate = true;
    // Per-block relative Frobenius error budget, finite in [0, 1].
    double max_rel_error = 0.05;
    // Exact raw f32 fallback for over-budget blocks.
    bool lossless_fallback = true;
    // Layer tag preserved in the header, statistics and receipts.
    uint32_t layer_id = 0;
};

bool kv_lattice_config_valid(const KvLatticeConfig & cfg) noexcept;

// ceil(elements / block_size), with overflow guards (returns 0 on overflow).
size_t kv_lattice_block_count(size_t elements, uint32_t block_size) noexcept;

struct KvLatticeStats {
    uint32_t elements = 0;
    uint32_t blocks = 0;
    uint32_t layer_id = 0;
    bool     rotated = false;
    bool     error_metrics_available = false;

    uint32_t lattice_blocks = 0;
    uint32_t scalar_blocks = 0;
    uint32_t raw_blocks = 0;
    uint32_t e8_blocks = 0;
    uint32_t d4_blocks = 0;
    uint32_t z8_blocks = 0;

    uint8_t  min_bits_used = 0;
    uint8_t  max_bits_used = 0;
    double   mean_bits_used = 0.0;

    uint64_t raw_bytes = 0;
    uint64_t wire_bytes = 0;
    uint64_t payload_bytes = 0;
    double   bits_per_element = 0.0; // wire_bytes * 8 / elements
    double   memory_ratio = 1.0;     // wire_bytes / raw_bytes

    double   rel_frobenius_error = 0.0;
    double   max_block_rel_error = 0.0;
    double   mae = 0.0;
    double   max_abs_error = 0.0;
    bool     lossless_fallback_used = false;

    KvLatticeStatus status = KvLatticeStatus::Ok;
};

// Encode `n` contiguous floats (row-major KV block run) into `wire`.
// `data` is never retained.  On failure `wire` is cleared and, when given,
// `stats.status` carries the typed error.
KvLatticeStatus kv_lattice_encode(const float * data, size_t n,
                                 const KvLatticeConfig & cfg,
                                 std::vector<uint8_t> & wire,
                                 KvLatticeStats * stats = nullptr);

// Decode a KVLQ wire into `out`.  On failure `out` is cleared and, when given,
// `stats.status` carries the typed error.
KvLatticeStatus kv_lattice_decode(const uint8_t * wire, size_t wire_len,
                                 std::vector<float> & out,
                                 KvLatticeStats * stats = nullptr);

// Adaptive rate control: tries `ladder` entries in ascending order (duplicates
// and out-of-range widths ignored) and returns the smallest width whose
// relative error is <= max_rel_error.  Returns ErrorBudgetUnsatisfiable and
// sets bits_out = 0 when no entry fits.
KvLatticeStatus kv_lattice_select_rate(const float * data, size_t n,
                                      const KvLatticeConfig & cfg,
                                      const uint8_t * ladder, size_t ladder_len,
                                      double max_rel_error,
                                      uint8_t & bits_out,
                                      KvLatticeStats * stats = nullptr);

// -----------------------------------------------------------------------------
// Self-contained FIPS 180-4 SHA-256 / digest formatting (clean-room)
// -----------------------------------------------------------------------------

void kv_lattice_sha256(const uint8_t * data, size_t len, uint8_t out[32]);
std::string kv_lattice_digest_hex(const uint8_t digest[32]);

// -----------------------------------------------------------------------------
// Receipts
// -----------------------------------------------------------------------------

struct KvLatticeReceipt {
    uint32_t elements = 0;
    uint32_t blocks = 0;
    uint32_t layer_id = 0;
    uint8_t  min_bits_used = 0;
    uint8_t  max_bits_used = 0;
    uint32_t lattice_blocks = 0;
    uint32_t scalar_blocks = 0;
    uint32_t raw_blocks = 0;
    bool     rotated = false;
    uint64_t wire_bytes = 0;
    double   bits_per_element = 0.0;
    double   rel_frobenius_error = 0.0;
    uint8_t  digest[32] = {}; // SHA-256 of the full wire
};

// Computes SHA-256 over `wire` and packages the encoding facts into a receipt.
KvLatticeReceipt kv_lattice_receipt(const std::vector<uint8_t> & wire,
                                    const KvLatticeStats & stats);

// Deterministic one-line canonical form (locale-independent).
std::string kv_lattice_receipt_canonical(const KvLatticeReceipt & receipt);

} // namespace kvlattice
} // namespace cyber_llama
