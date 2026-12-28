#pragma once

// Clean-room classical KV-cache quantization ladder.
//
// This is a purely CLASSICAL numerical codec for KV blocks: an optional
// normalized Hadamard (Walsh-Hadamard) rotation followed by per-block scalar
// quantization at a selectable bit width (the "ladder", e.g. 8/4/2-bit), with
// symmetric or asymmetric ranges, optional custom symmetric codebooks, bit
// packing, a self-describing wire format, dequantization, and error accounting.
//
// The rotation is an orthogonal change of basis: it spreads the energy of a
// single large outlier across the whole block, which lowers the quantization
// error for heavy-tailed KV blocks at the cost of one O(n log n) pass. This is
// the same idea popularized by rotation-based KV quantizers; the implementation
// here is written from scratch on the C++17 standard library only.
//
// No quantum algorithm, quantum speedup, or hardware claim is made. Everything
// is deterministic CPU code: identical inputs produce bit-identical wire bytes.
//
// Wire format (little-endian, self-describing, fail-closed), 40-byte header:
//   [ 0.. 4)  magic        = "KVQL"
//   [ 4.. 6)  version      = 1
//   [ 6.. 7)  flags        = bit0 rotated | bit1 asymmetric | bit2 raw
//                          | bit3 codebook
//   [ 7.. 8)  bits         = quantized bit width (0 for raw)
//   [ 8..12)  block_size
//   [12..16)  elements
//   [16..20)  num_blocks
//   [20..24)  reserved     = 0
//   [24..32)  payload_bytes
//   [32..40)  checksum     = FNV-1a 64 over header[0..32) then payload
//   [40..  )  payload
//
// Quantized payload:
//   [optional codebook] u16 count, then count x f32 levels
//   per block: f32 scale, [f32 min if asymmetric],
//              ceil(block_size * bits / 8) packed code bytes
// Raw payload: elements x f32 (bit-exact lossless baseline).
//
// Every block always packs `block_size` codes. When `elements` is not a
// multiple of `block_size` the final block is zero-padded before the rotation
// and only its first `count` reconstructed values are emitted.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "cyber_llama/spectral_kernels.hpp"

namespace cyber_llama {
namespace kvquant {

// Header size of the kv_quant_ladder wire format.
constexpr size_t kKvQuantHeaderBytes = 40;

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------
//
// Failures are typed. kv_quant_status_reason() renders them as
// "NODATA:<reason>" (never a zero, guess or pass). Ok renders as "OK".

enum class KvQuantStatus : int32_t {
    Ok                        = 0,
    InvalidArgument           = -1,
    ShapeMismatch             = -2,
    NonFiniteInput            = -3,
    InvalidBitWidth           = -4,
    TruncatedWire             = -5,
    BadMagic                  = -6,
    UnsupportedVersion        = -7,
    ChecksumMismatch          = -8,
    MalformedPayload          = -9,
    ErrorBudgetUnsatisfiable  = -10,
};

const char * kv_quant_status_reason(KvQuantStatus status);

inline bool kv_quant_ok(KvQuantStatus status) { return status == KvQuantStatus::Ok; }

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

enum class KvQuantMode : uint8_t {
    Symmetric  = 0, // codes centred on zero, one scale per block
    Asymmetric = 1, // codes over [min, max], scale + min per block
};

struct KvQuantConfig {
    // Elements per quantization block (per head / per KV row slice). Rotation
    // requires a power-of-two block_size; without rotation any size >= 1 works.
    uint32_t    block_size = 32;
    // Quantized bit width, 2..16 (the ladder is typically 8/4/2). Ignored when
    // lossless_raw is set.
    uint8_t     bits = 8;
    KvQuantMode mode = KvQuantMode::Symmetric;
    // Apply the normalized Hadamard rotation before quantizing.
    bool        rotate = true;
    // Exact bit-preserving baseline: store raw f32 payload, no quantization.
    bool        lossless_raw = false;
    // Optional custom symmetric codebook (levels, not codes). Empty = uniform
    // grid. Requires KvQuantMode::Symmetric; size must be in [2, 2^bits].
    std::vector<float> codebook;
};

// True iff the config is self-consistent (block size, bit width, mode,
// codebook size/values, rotation power-of-two).
bool kv_quant_config_valid(const KvQuantConfig & cfg);

// Number of blocks used for `elements` values at `block_size`.
size_t kv_quant_block_count(size_t elements, uint32_t block_size);

// -----------------------------------------------------------------------------
// Statistics
// -----------------------------------------------------------------------------

struct KvQuantStats {
    uint32_t      elements  = 0;
    uint32_t      blocks    = 0;
    uint8_t       bits_used = 0;
    bool          rotated  = false;
    bool          asymmetric = false;
    bool          lossless = false;
    uint64_t      raw_bytes = 0; // elements * sizeof(float)
    uint64_t      wire_bytes = 0;
    double        memory_ratio = 1.0; // wire_bytes / raw_bytes
    double        rel_frobenius_error = 0.0;
    double        mae = 0.0;
    double        max_abs_error = 0.0;
    KvQuantStatus status = KvQuantStatus::Ok;
};

// -----------------------------------------------------------------------------
// Encode / decode
// -----------------------------------------------------------------------------
//
// kv_quant_encode writes the wire bytes for `n` contiguous floats and
// optionally fills `stats` with the exact error of the reconstruction that
// decode will produce (measured after the inverse rotation).
//
// kv_quant_decode validates magic, version, shape, payload length and checksum
// before producing `out`. It never trusts the header independently of the
// payload.

KvQuantStatus kv_quant_encode(const float * data, size_t n, const KvQuantConfig & cfg,
                              std::vector<uint8_t> & wire,
                              KvQuantStats * stats = nullptr);

KvQuantStatus kv_quant_decode(const uint8_t * wire, size_t wire_len,
                              std::vector<float> & out,
                              KvQuantStats * stats = nullptr);

// Additive dispatch hooks: identical behavior/wire layout, with an explicit
// spectral-kernels dispatch choice for the normalized Hadamard rotation
// (default entry points above use spectral_kernels::Kernel::Auto). Unsupported
// block sizes or kernel failures fall back to the scalar rotation.
KvQuantStatus kv_quant_encode_with_kernel(const float * data, size_t n,
                                          const KvQuantConfig & cfg,
                                          spectral_kernels::Kernel kernel,
                                          std::vector<uint8_t> & wire,
                                          KvQuantStats * stats = nullptr);
KvQuantStatus kv_quant_decode_with_kernel(const uint8_t * wire, size_t wire_len,
                                          spectral_kernels::Kernel kernel,
                                          std::vector<float> & out,
                                          KvQuantStats * stats = nullptr);

// -----------------------------------------------------------------------------
// Adaptive bit-width selection
// -----------------------------------------------------------------------------
//
// Tries the ladder entries in ascending order (duplicates and out-of-range
// widths are ignored) and returns the smallest bit width whose relative
// Frobenius error is <= max_rel_error. On success `bits_out` is set and `stats`
// (if given) describes the chosen encoding. If no ladder entry fits, returns
// ErrorBudgetUnsatisfiable and sets bits_out = 0.

KvQuantStatus kv_quant_select_bits(const float * data, size_t n,
                                   const KvQuantConfig & cfg,
                                   const uint8_t * ladder, size_t ladder_len,
                                   double max_rel_error,
                                   uint8_t & bits_out,
                                   KvQuantStats * stats = nullptr);

// -----------------------------------------------------------------------------
// Canonical receipt / digest
// -----------------------------------------------------------------------------
//
// The digest is the SHA-256 of the wire bytes. The receipt is a fixed-order
// record of the encoding facts; kv_quant_receipt_canonical() renders it as one
// deterministic line (no locale-dependent formatting).

struct KvQuantReceipt {
    uint32_t elements  = 0;
    uint32_t blocks    = 0;
    uint8_t  bits_used = 0;
    bool     rotated   = false;
    bool     asymmetric = false;
    bool     lossless  = false;
    uint64_t wire_bytes = 0;
    double   rel_frobenius_error = 0.0;
    uint8_t  digest[32] = {}; // SHA-256 of the wire bytes
};

// Computes SHA-256 over `wire` and packages the encoding facts into a receipt.
KvQuantReceipt kv_quant_receipt(const std::vector<uint8_t> & wire,
                                const KvQuantStats & stats);

// Lowercase hex of a 32-byte digest (64 characters).
std::string kv_quant_digest_hex(const uint8_t digest[32]);

// Deterministic one-line canonical form of a receipt.
std::string kv_quant_receipt_canonical(const KvQuantReceipt & receipt);

} // namespace kvquant
} // namespace cyber_llama
