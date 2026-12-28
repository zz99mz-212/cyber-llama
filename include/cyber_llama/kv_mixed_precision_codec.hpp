#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic mixed-precision KV codec (PROTOTYPE).
//
// Purely CLASSICAL CPU numerical code (C++17 standard library only). No
// quantum algorithm, quantum speedup, GPU or accelerator claim is made.
// Everything here is deterministic: identical inputs produce bit-identical
// wire bytes.
//
// Idea
// ----
// A KV tensor is viewed as `rows` rows of `row_width` floats (a flat buffer is
// one row). Each row is cut into power-of-two tiles. A full tile is rotated
// with an orthonormal Walsh-Hadamard transform (FWHT), which spreads outlier
// energy over the tile and keeps the L2 error invariant. Every tile then gets
// its own bit width from the ladder {2,3,4,5,6,8,raw32} (plus the opt-in v2
// rungs {10,12,16}), chosen by a
// deterministic rate/error allocator that minimizes real wire bytes subject to
// a global (and optional per-tile) relative Frobenius error bound. Per-tile
// scales are binary16 and widths are run-length encoded, so metadata stays
// small instead of one header per 32 values. A tile may also be entropy packed
// (Rice) when that is strictly smaller than fixed packing, or stored raw f32.
// The whole buffer falls back to an exact raw f32 lane when that is not larger.
//
// Wire format (little-endian, self-describing, fail-closed), 64-byte header:
//   [ 0.. 4) magic "KVMP"
//   [ 4.. 6) version u16 = 1
//   [ 6]     flags u8: bit0 rotated | bit1 raw lane | bit2 rice used
//                     | bit3 per-tile bound enforced
//   [ 7]     reserved = 0
//   [ 8..10) tile_size u16
//   [10..12) header_bytes u16 = 64
//   [12..16) rows u32
//   [16..20) row_width u32
//   [20..24) tiles_per_row u32
//   [24..32) elements u64
//   [32..40) payload_bytes u64
//   [40..48) meta_bytes u64
//   [48..56) checksum64 = FNV-1a 64 over header[0..48) || header[56..64)
//                          || meta || payload
//   [56..60) tiles u32
//   [60..64) reserved = 0
//   meta:
//     u32 widths_bytes
//     widths RLE: (u8 code, u8 run 1..255)* ; code = level | (rice ? 8 : 0)
//                 level 0..6 = {2,3,4,5,6,8,raw32}
//     scales: tiles * u16 binary16 (0 for raw tiles)
//   payload: tile records in tile order
//     fixed : ceil(count * bits / 8) bytes, codes packed LSB-first, pad zero
//     rice  : u8 k, then per value unary(zigzag >> k) ones + zero,
//             then k remainder bits LSB-first, byte-aligned with zero pad
//     raw32 : count * f32 original (un-rotated) values
//   trailer: 32-byte SHA-256 over header || meta || payload
//
// Raw lane: flags bit1 set, tiles = tiles_per_row = 0, meta_bytes = 0,
// payload = elements * 4, payload is the original f32 values.
//
// Opt-in v2 wire (wire_version = 2; v1 remains the default and is unchanged):
//   [4..6) version u16 = 2
//   [6]    flags bit0..3 as v1, plus
//          bit4 packed width codes | bit5 scales elided for raw tiles
//   meta:
//     u32 widths_bytes
//     width blob (widths_bytes):
//       RLE (bit4 clear): (u8 code, u8 run 1..255)*, code = level | (rice<<4),
//                         level 0..9 = {2,3,4,5,6,8,raw32,10,12,16}
//       packed (bit4 set): 5 bits per tile LSB-first, code = level | (rice<<4),
//                          byte-aligned with zero pad
//     scales: one u16 binary16 per tile, except raw tiles are skipped when
//             bit5 is set (raw tiles have no scale).
//   payload: identical tile record grammar as v1 (fixed / rice / raw32).
// The v2 extras are only reachable through the additive KvMpConfig fields
// (wire_version, compact_metadata, allow_w10/w12/w16); every default config
// still emits the byte-identical v1 wire. The exact raw lane stays v1.
//
// Partial final tile per row (count < tile_size) is never rotated: FWHT is
// defined on the full power-of-two tile. Full tiles are rotated iff the
// rotated flag is set. Decode mirrors this rule exactly.
//
// Typed absence: statuses render as "OK", "NODATA:<reason>" (absent/invalid
// input, unsatisfiable budget) or "RED:<reason>" (integrity/format violation).
// Nothing silently succeeds or zeroes.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvmp {

constexpr size_t   kKvMpHeaderBytes  = 64;
constexpr size_t   kKvMpShaBytes     = 32;
constexpr uint16_t kKvMpWireVersion  = 1;
// Opt-in extended wire (v2). v1 stays the default and is byte-identical.
constexpr uint16_t kKvMpWireVersionExtended = 2;
constexpr uint32_t kKvMpMinTileSize  = 8;
constexpr uint32_t kKvMpMaxTileSize  = 4096;
// Size of the legacy v1 ladder {2,3,4,5,6,8,raw32}. The extended rungs
// (w10/w12/w16) are opt-in v2 additions tracked separately so that every
// existing consumer indexing this array keeps its exact meaning.
constexpr uint32_t kKvMpWidthLevels  = 7;
constexpr uint32_t kKvMpExtWidthLevels = 3;
constexpr uint64_t kKvMpHardMaxElements = 1ull << 24;      // 16,777,216 floats
constexpr uint64_t kKvMpHardMaxWireBytes = 256ull << 20;   // 256 MiB
constexpr uint32_t kKvMpHardMaxTiles = 1u << 20;

// -----------------------------------------------------------------------------
// Typed status / NODATA / RED reasons
// -----------------------------------------------------------------------------

enum class KvMpStatus : int32_t {
    Ok                      = 0,
    InvalidArgument         = -1,
    InvalidConfig           = -2,
    EmptyInput              = -3,
    NonFiniteInput          = -4,
    ShapeMismatch           = -5,
    ErrorBudgetUnsatisfiable = -6,
    EncodeLimit             = -7,

    TruncatedWire           = -10,
    BadMagic                = -11,
    UnsupportedVersion      = -12,
    MalformedHeader         = -13,
    ChecksumMismatch        = -14,
    ShaMismatch             = -15,
    MalformedPayload        = -16,
    NonCanonical            = -17,
    ExpandedBomb            = -18,
    GuardViolation          = -19,
    TrailingBytes           = -20,
    DecodeOverflow          = -21,
    DecodeRange             = -22,
};

// "OK", "NODATA:<reason>" or "RED:<reason>".
const char * kv_mp_status_reason(KvMpStatus status) noexcept;
inline bool kv_mp_ok(KvMpStatus status) { return status == KvMpStatus::Ok; }

// -----------------------------------------------------------------------------
// Per-tile precision ladder
// -----------------------------------------------------------------------------

enum class KvMpWidth : uint8_t {
    W2    = 0,
    W3    = 1,
    W4    = 2,
    W5    = 3,
    W6    = 4,
    W8    = 5,
    Raw32 = 6,
    W10   = 7, // v2 only
    W12   = 8, // v2 only
    W16   = 9, // v2 only
};

uint8_t kv_mp_width_bits(KvMpWidth width) noexcept;
const char * kv_mp_width_name(KvMpWidth width) noexcept;

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

struct KvMpConfig {
    // Elements per tile; power of two in [8, 4096].
    uint32_t tile_size = 64;
    // 0 = flat (one row); else must divide the element count.
    uint32_t row_width = 0;
    // Orthonormal FWHT on full tiles before quantization.
    bool rotate = true;
    // Allow per-tile Rice packing when strictly smaller than fixed packing.
    bool allow_entropy = true;
    // Allow the per-tile exact f32 level.
    bool allow_raw_tiles = true;
    // Allow the whole-buffer exact f32 lane when it is not larger (also used
    // when the error budget cannot be met by the mixed ladder).
    bool allow_raw_fallback = true;
    // Which ladder levels the allocator may use (indexed by KvMpWidth).
    // This array keeps its v1 meaning for all kKvMpWidthLevels entries.
    bool allow_bits[kKvMpWidthLevels] = { true, true, true, true, true, true, true };
    // Global relative Frobenius bound, [0, 1].
    double max_rel_error = 0.02;
    // Optional per-tile relative bound, [0, 1]; 0 disables.
    double max_tile_rel_error = 0.0;
    // Optional per-tile max |error| bound; 0 disables.
    double max_abs_error = 0.0;
    uint64_t max_elements = kKvMpHardMaxElements;
    uint64_t max_wire_bytes = kKvMpHardMaxWireBytes;

    // ---- additive v2 / tuning options (defaults reproduce v1 exactly) ----
    // Wire generation to emit: 1 (default, legacy) or 2 (opt-in extended).
    uint16_t wire_version = kKvMpWireVersion;
    // v2 only: packed 5-bit width codes when smaller than RLE, and scale
    // elision for raw tiles (raw tiles carry no fp16 scale entry).
    bool compact_metadata = false;
    // v2 only: extended ladder rungs (10/12/16-bit) in addition to allow_bits.
    bool allow_w10 = false;
    bool allow_w12 = false;
    bool allow_w16 = false;
    // Rate/error allocator: 0 = legacy greedy (default, unchanged), 1 = legacy
    // greedy followed by a deterministic byte-saving downgrade refinement that
    // never exceeds the configured error budget.
    uint8_t allocator = 0;
};

// True iff every field is self-consistent and within hard ceilings. On failure
// writes "NODATA:<detail>" to reason when given.
bool kv_mp_config_valid(const KvMpConfig & cfg, std::string * reason = nullptr);

// Tile count for a geometry; 0 when the geometry is invalid.
size_t kv_mp_tile_count(size_t elements, uint32_t row_width, uint32_t tile_size,
                        size_t * tiles_per_row = nullptr);

// -----------------------------------------------------------------------------
// Statistics
// -----------------------------------------------------------------------------

struct KvMpStats {
    KvMpStatus status = KvMpStatus::Ok;
    uint64_t elements = 0;
    uint64_t rows = 0;
    uint64_t row_width = 0;
    uint64_t tiles = 0;
    uint64_t raw_bytes = 0;       // elements * 4
    uint64_t wire_bytes = 0;
    uint64_t meta_bytes = 0;
    uint64_t payload_bytes = 0;
    // Error metrics against the original input. Only encode can see the
    // original, so decode leaves `error_metrics_valid` false.
    bool     error_metrics_valid = false;
    double   rel_frobenius_error = 0.0;
    double   mae = 0.0;
    double   max_abs_error = 0.0;
    double   memory_ratio = 1.0;  // wire_bytes / raw_bytes
    uint32_t width_counts[kKvMpWidthLevels] = { 0, 0, 0, 0, 0, 0, 0 };
    uint32_t rice_tiles = 0;
    uint32_t raw_tiles = 0;
    bool     rotated = false;
    bool     raw_fallback = false;
    // v2 additions (zero for legacy v1 wires).
    uint16_t wire_version = kKvMpWireVersion;
    uint32_t w10_tiles = 0;
    uint32_t w12_tiles = 0;
    uint32_t w16_tiles = 0;
    uint32_t width_meta_bytes = 0; // width RLE / packed blob only
    uint32_t scale_bytes = 0;      // fp16 scale entries actually stored
    bool     packed_widths = false;
    bool     scale_elision = false;
};

// -----------------------------------------------------------------------------
// Encode / decode
// -----------------------------------------------------------------------------
//
// kv_mp_encode validates the config and the geometry, rejects non-finite input,
// allocates a width per tile, and writes a self-describing wire. `stats`
// (optional) receives the exact reconstruction error that decode will produce.
//
// kv_mp_decode validates magic, version, flags, reserved fields, exact sizes,
// limits, checksum and SHA-256 before producing `out`; it never trusts the
// header independently of the payload. On failure `out` is cleared.

KvMpStatus kv_mp_encode(const float * data, size_t n, const KvMpConfig & cfg,
                        std::vector<uint8_t> & wire,
                        KvMpStats * stats = nullptr);

KvMpStatus kv_mp_decode(const uint8_t * wire, size_t wire_len,
                        std::vector<float> & out,
                        KvMpStats * stats = nullptr);

// -----------------------------------------------------------------------------
// Wire primitives / receipt
// -----------------------------------------------------------------------------

uint64_t kv_mp_fnv1a64(const uint8_t * data, size_t len);
std::string kv_mp_sha256_hex(const void * data, size_t len);

struct KvMpReceipt {
    uint16_t version = kKvMpWireVersion;
    uint64_t elements = 0;
    uint64_t rows = 0;
    uint64_t row_width = 0;
    uint64_t tiles = 0;
    uint64_t raw_bytes = 0;
    uint64_t wire_bytes = 0;
    uint64_t meta_bytes = 0;
    uint64_t payload_bytes = 0;
    uint32_t width_counts[kKvMpWidthLevels] = { 0, 0, 0, 0, 0, 0, 0 };
    uint32_t rice_tiles = 0;
    uint32_t raw_tiles = 0;
    bool     rotated = false;
    bool     raw_fallback = false;
    bool     error_metrics_valid = false;
    double   rel_frobenius_error = 0.0;
    // v2 additions (zero / v1 for legacy receipts).
    uint32_t w10_tiles = 0;
    uint32_t w12_tiles = 0;
    uint32_t w16_tiles = 0;
    std::string sha256;          // lowercase hex SHA-256 of the wire bytes
    std::string canonical;       // deterministic one-line receipt
    std::string receipt_sha256;  // SHA-256 of `canonical`
};

KvMpReceipt kv_mp_receipt(const std::vector<uint8_t> & wire, const KvMpStats & stats);
std::string kv_mp_receipt_canonical(const KvMpReceipt & receipt);

// Execution-class tag; always "CLASSICAL_CPU_NO_QUANTUM" here.
const char * kv_mp_execution_class() noexcept;

} // namespace kvmp
} // namespace cyber_llama
