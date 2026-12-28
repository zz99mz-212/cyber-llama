// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_polar_codec; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention (PolarTurboQuant (PTQ v1) KV codec design).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// PolarTurboQuant (PTQ v1): polar/orthogonal-rotation + block-scalar KV codec.
//
// Clean-room, deterministic, classical CPU numerical codec for KV micro-tiles
// (tokens x head_dim float blocks). The codec is GPU-layout-ready (a flat,
// pointer-free metadata stream followed by an aligned packed-code stream) but
// v1 ships only the CPU scalar and AVX2 kernels. No GPU kernel was executed,
// so no GPU performance or correctness claim is made here.
//
// CLASSICAL ONLY: C++17 standard library on the CPU. No quantum algorithm,
// quantum speedup, hardware or physical-spacetime claim is made. There is no
// trained model: the rotation is data-independent and the codebooks are
// uniform scalar grids. Test fixtures are synthetic unless explicitly labelled
// OBSERVED-CAPTURED from a read-only capture bundle.
//
// -----------------------------------------------------------------------------
// Algorithm (PTQ v1)
//
// For a per-head matrix X (rows = tokens, dim = head_dim):
//
//   R1 ROTATE   Build one orthogonal R per (dim, seed, layer, head, mode):
//                 Identity : R = I (honest matched control).
//                 Hadamard : normalized Walsh-Hadamard H/sqrt(d), d a power of 2.
//                 Polar    : G = deterministic uniform matrix from splitmix64;
//                            R = polar(G) = G (G^T G)^(-1/2), computed by the
//                            Newton-Schulz iteration
//                              X0 = G / ||G||_F,
//                              X_{k+1} = 0.5 X_k (3I - X_k^T X_k)
//                            (matrix multiplications only; GPU-friendly).
//                            For dim > kPtqMaxPolarDim the full d x d polar
//                            factor is replaced by the bounded block-polar
//                            construction below (the mode field still records
//                            Polar; the construction is a pure function of
//                            dim, seed, layer, head and mode).
//                 BlockPolar: optional Hadamard, then one small polar factor per
//                            contiguous group (16, else 8, else identity tail).
//               Y = X R^T, i.e. each token row y = R x. R is orthogonal, so
//               ||Y||_F = ||X||_F and the relative error is rotation-invariant.
//               R is never stored: it is a pure function of header fields.
//
//   R2 BLOCK    Split Y into contiguous blocks of `block_size` elements
//               (the final block may be partial). With the default
//               block_size | dim, blocks stay inside one head segment.
//
//   R3 QUANT    Per block, a bounded candidate ladder:
//                 scalar  : b1 bits, symmetric (one scale) or asymmetric
//                           (scale + zero point);
//                 turbo   : scalar b1 bits, then a symmetric residual stage of
//                           b2 bits on r = y - y1 (a second scale).
//               Every candidate is encoded AND decoded and its exact
//               relative-Frobenius error is measured. The allocator keeps the
//               smallest candidate whose error is <= max_rel_error, breaking
//               ties by smaller error then smaller bit width. If no candidate
//               meets the budget, the block becomes exact raw f32 when
//               allow_raw_fallback is set, else the encoder fails closed with
//               ErrorBudgetUnsatisfiable.
//
//   R4 ENVELOPE header + compact metadata stream + 16-byte aligned packed-code
//               stream + FNV-1a 64 + SHA-256.
//
//   R5 RESTORE  Validate everything, dequantize, inverse-rotate (R^T), reject
//               non-finite output.
//
// -----------------------------------------------------------------------------
// Wire format (little-endian, self-describing, fail-closed), 128-byte header:
//
//   [  0..  4) magic "PTQK"
//   [  4..  6) version u16 = 1
//   [  6..  8) header_bytes u16 = 128
//   [  8..  9) codec u8 = 1 (PolarTurboQuant)
//   [  9.. 10) flags u8: bit0 rotated | bit1 polar-mode | bit2 asymmetric
//                        | bit3 residual used | bit4 raw fallback used
//   [ 10.. 12) dim u16 (head_dim / row width)
//   [ 12.. 14) block_size u16
//   [ 14.. 16) layer_id u16
//   [ 16.. 18) head_id u16
//   [ 18.. 19) rotation_mode u8 (resolved PtqRotation, never Auto)
//   [ 19.. 20) quant_mode u8 (0 symmetric, 1 asymmetric)
//   [ 20.. 24) rotation_seed u32
//   [ 24.. 28) elements u32
//   [ 28.. 32) rows u32
//   [ 32.. 36) blocks u32
//   [ 36.. 40) meta_bytes u32 (unpadded metadata length)
//   [ 40.. 44) code_bytes u32
//   [ 44.. 45) bits_min u8
//   [ 45.. 46) bits_max u8
//   [ 46.. 48) heads u16 (independent per-head rotations per token row)
//   [ 48.. 56) raw_bytes u64 = elements * 4
//   [ 56.. 64) wire_bytes u64 = exact envelope length
//   [ 64.. 72) payload_bytes u64 = padded_meta_bytes + code_bytes
//   [ 72.. 80) checksum u64 = FNV-1a 64 over header (checksum and sha256
//              fields zeroed) followed by the payload
//   [ 80.. 84) residual_blocks u32
//   [ 84.. 88) reserved u32 = 0
//   [ 88..120) sha256 = SHA-256 over header (checksum and sha256 fields
//              zeroed) followed by the payload
//   [120..128) reserved u64 = 0
//
// Then, at offset 128:
//   metadata stream (meta_bytes bytes, then zero padding to a 16-byte boundary)
//   packed-code stream (code_bytes bytes)
//
// Per-block metadata record (in block order):
//   u8 tagbits = tag (2 bits: 0 scalar, 1 residual, 2 raw)
//                | bits1 (4 bits, << 2)
//                | residual flag (1 bit, << 6)
//                | asymmetric flag (1 bit, << 7)
//   if tag != raw:
//     bf16 scale1
//     if asymmetric: bf16 zero1
//     if residual:   u8 bits2, bf16 scale2
//
// Per-block code payload:
//   scalar   : count codes of bits1, LSB-first packed.
//   residual : count codes of bits1, then count codes of bits2.
//   raw      : count IEEE-754 binary32 values in rotated order. Exact in the
//              rotated domain; with a non-identity rotation the inverse
//              transform adds f32 rounding (use Identity for bit-exact raw).
//
// count = min(block_size, elements - block_index*block_size); it is derived,
// never stored. bf16 (8-bit exponent, 7-bit mantissa) is used for metadata so
// every finite f32 range is representable without a range guard; the 2^-9
// relative metadata rounding is documented as a measured quality limit.
//
// Validation on decode: length -> magic -> version/header size -> codec ->
// flags/reserved -> shape/limits/overflow -> wire/payload sizes -> checksum ->
// SHA-256 -> padding zero -> per-block metadata (tag, bit widths, flags,
// finite non-negative scales, finite zero) -> exact metadata tiling ->
// canonical bit packing (unused high bits zero) -> exact code tiling ->
// zero-scale canonical codes -> dequantized finiteness -> inverse rotation
// finiteness. Failures are typed "NODATA:<reason>" (absent/invalid input or
// unsatisfiable budget) or "RED:<reason>" (integrity, overflow, tamper).
//
// Determinism (fixed build): no RNG state, no wall clock and a fixed reduction
// order. Same input + config => bit-identical wire bytes and decoded floats.
//
// GPU-ready layout: the header is fixed-size; the metadata stream and the
// 16-byte-aligned code stream are contiguous and pointer-free. A dequant
// kernel can walk metadata records sequentially (or a host prefix-sum can
// precompute per-block code offsets) and each code is `value = code*scale+zero`
// with LSB-first bit extraction. `ptq_wire_spans` exposes the two spans. This
// is layout readiness only: no Vulkan shader was built or run.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace ptq {

// -----------------------------------------------------------------------------
// Constants / limits
// -----------------------------------------------------------------------------

constexpr uint8_t  kPtqMagic[4]      = {'P', 'T', 'Q', 'K'};
constexpr uint16_t kPtqVersion       = 1;
constexpr uint8_t  kPtqCodec         = 1;
constexpr size_t   kPtqHeaderBytes   = 128;
constexpr size_t   kPtqCodeAlign     = 16;

constexpr uint32_t kPtqMaxDim        = 512;
constexpr uint32_t kPtqMaxBlockSize  = 512;
constexpr uint32_t kPtqMaxElements   = 1u << 24;  // 16,777,216 floats
constexpr uint64_t kPtqMaxPayload    = 1ull << 30; // 1 GiB
constexpr uint32_t kPtqMaxPolarDim   = 256;        // full d x d polar cost guard
                                                  // (above it Polar uses the
                                                  // block-polar construction)
constexpr uint8_t  kPtqMaxBits       = 8;

// Header field offsets (documentation / adversarial tests).
constexpr size_t kPtqOffsetMagic        = 0;
constexpr size_t kPtqOffsetVersion      = 4;
constexpr size_t kPtqOffsetHeaderBytes  = 6;
constexpr size_t kPtqOffsetCodec        = 8;
constexpr size_t kPtqOffsetFlags        = 9;
constexpr size_t kPtqOffsetDim          = 10;
constexpr size_t kPtqOffsetBlockSize    = 12;
constexpr size_t kPtqOffsetLayer        = 14;
constexpr size_t kPtqOffsetHead         = 16;
constexpr size_t kPtqOffsetRotationMode = 18;
constexpr size_t kPtqOffsetQuantMode    = 19;
constexpr size_t kPtqOffsetSeed         = 20;
constexpr size_t kPtqOffsetElements     = 24;
constexpr size_t kPtqOffsetRows         = 28;
constexpr size_t kPtqOffsetBlocks       = 32;
constexpr size_t kPtqOffsetMetaBytes    = 36;
constexpr size_t kPtqOffsetCodeBytes    = 40;
constexpr size_t kPtqOffsetBitsMin      = 44;
constexpr size_t kPtqOffsetBitsMax      = 45;
constexpr size_t kPtqOffsetHeads        = 46;
constexpr size_t kPtqOffsetRawBytes     = 48;
constexpr size_t kPtqOffsetWireBytes    = 56;
constexpr size_t kPtqOffsetPayloadBytes = 64;
constexpr size_t kPtqOffsetChecksum     = 72;
constexpr size_t kPtqOffsetResidual     = 80;
constexpr size_t kPtqOffsetReserved32   = 84;
constexpr size_t kPtqOffsetSha256       = 88;
constexpr size_t kPtqOffsetReserved1    = 120;

// Global envelope flags.
constexpr uint8_t kPtqFlagRotated      = 1u << 0;
constexpr uint8_t kPtqFlagPolarMode    = 1u << 1;
constexpr uint8_t kPtqFlagAsymmetric   = 1u << 2;
constexpr uint8_t kPtqFlagResidual     = 1u << 3;
constexpr uint8_t kPtqFlagRawFallback  = 1u << 4;
constexpr uint8_t kPtqKnownFlags =
    kPtqFlagRotated | kPtqFlagPolarMode | kPtqFlagAsymmetric |
    kPtqFlagResidual | kPtqFlagRawFallback;

// Per-block tags.
constexpr uint8_t kPtqTagScalar   = 0;
constexpr uint8_t kPtqTagResidual = 1;
constexpr uint8_t kPtqTagRaw      = 2;

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------

enum class PtqStatus : int32_t {
    Ok                       = 0,
    InvalidArgument          = -1,
    ConfigInvalid            = -2,
    ShapeMismatch            = -3,
    NonFiniteInput           = -4,
    SizeOverflow             = -5,
    TruncatedWire            = -6,
    TrailingBytes            = -7,
    BadMagic                 = -8,
    UnsupportedVersion       = -9,
    UnsupportedCodec         = -10,
    MalformedPayload         = -11,
    ChecksumMismatch         = -12,
    DigestMismatch           = -13,
    NonFiniteDecoded         = -14,
    ErrorBudgetUnsatisfiable = -15,
    QuantizerOverflow        = -16,
};

const char * ptq_status_reason(PtqStatus status) noexcept;

inline bool ptq_ok(PtqStatus status) noexcept {
    return status == PtqStatus::Ok;
}

const char * ptq_execution_class() noexcept;

// -----------------------------------------------------------------------------
// Rotation
// -----------------------------------------------------------------------------

enum class PtqRotation : uint8_t {
    Identity   = 0,
    Hadamard   = 1,
    Polar      = 2,
    BlockPolar = 3,
    Auto       = 255,
};

const char * ptq_rotation_name(PtqRotation rotation) noexcept;

// Resolve Auto for a dimension (pure, deterministic).
PtqRotation ptq_resolve_rotation(PtqRotation requested, uint32_t dim) noexcept;

// Builds the dim x dim row-major orthogonal rotation R used by the codec.
// `out` is resized to dim*dim. Deterministic in (dim, seed, layer, head, mode).
// `mode` must be resolved (not Auto). Returns false on invalid arguments or an
// unsupported explicit mode for the dimension (Hadamard requires a power of
// two; Polar is supported for every dim <= kPtqMaxDim, using the bounded
// block-polar construction above kPtqMaxPolarDim).
bool ptq_make_rotation(uint32_t dim, uint32_t seed, uint32_t layer, uint32_t head,
                       PtqRotation mode, std::vector<float> & out);

// -----------------------------------------------------------------------------
// Codec configuration / statistics
// -----------------------------------------------------------------------------

enum class PtqQuantMode : uint8_t {
    Symmetric  = 0,
    Asymmetric = 1,
};

struct PtqConfig {
    // Quantization block size, 8..kPtqMaxBlockSize. It should divide `dim`
    // for per-head block alignment (the default), but any size is valid: the
    // last block may be partial and, with heads > 1, a block may span head
    // segments (still a correct codec, just a coarser scale group).
    uint32_t block_size = 32;
    // Per-head width (row width = dim * heads). 8..kPtqMaxDim; input length
    // must be a multiple of dim * heads.
    uint32_t dim = 64;
    // Number of independently rotated heads packed in each token row (a
    // realistic KV layout: one wire per layer/role instead of one per head).
    uint32_t heads = 1;
    // Preserved in the header and rotation seed (u16 each).
    uint32_t layer_id = 0;
    uint32_t head_id = 0;
    uint32_t rotation_seed = 0x50545131u; // "PTQ1"
    PtqRotation rotation = PtqRotation::Auto;
    PtqQuantMode mode = PtqQuantMode::Symmetric;
    // Adaptive ladder: try min_bits..max_bits (and residual stages).
    bool adaptive = true;
    // Fixed bit width used when adaptive == false (1..8).
    uint8_t bits = 4;
    uint8_t min_bits = 3;
    uint8_t max_bits = 6;
    // Maximum turbo residual bits considered when adaptive, or the exact
    // residual width when fixed. 0 disables the residual stage (1..4 else).
    uint8_t residual_bits = 2;
    // Per-block relative-Frobenius budget, finite in [0, 1].
    double max_rel_error = 0.05;
    // Enforce the budget (adaptive ladder / raw fallback). When false the
    // requested fixed widths are used even if the measured error exceeds the
    // budget (used for matched-quality controls).
    bool enforce_error_budget = true;
    // Exact raw f32 fallback for over-budget blocks.
    bool allow_raw_fallback = true;
};

bool ptq_config_valid(const PtqConfig & cfg, std::string * reason = nullptr) noexcept;

// ceil(elements / block_size), 0 on overflow.
size_t ptq_block_count(size_t elements, uint32_t block_size) noexcept;

struct PtqStats {
    PtqStatus status = PtqStatus::Ok;

    uint32_t elements = 0;
    uint32_t rows = 0;
    uint32_t dim = 0;
    uint32_t heads = 1;
    uint32_t blocks = 0;
    uint32_t layer_id = 0;
    uint32_t head_id = 0;

    uint64_t raw_bytes = 0;
    uint64_t wire_bytes = 0;
    uint64_t header_bytes = 0;
    uint64_t meta_bytes = 0;
    uint64_t code_bytes = 0;
    uint64_t padding_bytes = 0;

    double memory_ratio = 1.0;    // wire_bytes / raw_bytes (lower is better)
    double compression_ratio = 1.0; // raw_bytes / wire_bytes (higher is better)
    double bits_per_value = 0.0;  // wire_bytes * 8 / elements

    // Error metrics against the original input. Only encode can see the
    // original, so decode leaves `error_metrics_valid` false.
    bool error_metrics_valid = false;
    double rel_frobenius_error = 0.0;
    double mae = 0.0;
    double max_abs_error = 0.0;
    double cosine = 0.0;
    // Analytic per-block bound: max over blocks of
    //   step1/2 + step2/2 + bf16-metadata allowance,
    // plus the measured f32 rotation round-trip. step = scale in both
    // quantizer modes; raw blocks contribute only the rotation term. This
    // bounds the per-block L-infinity error in the rotated domain.
    double max_abs_error_bound = 0.0;
    // Observed max |error| in the rotated domain (the domain the L-infinity
    // bound applies to).
    double max_abs_error_rotated = 0.0;
    // Certified relative-Frobenius bound: sqrt(sum_blocks count*B_block^2 +
    // rotation term^2) / ||input||_F, where B_block is the L-infinity bound
    // above. Valid but conservative (worst-case error inside each block).
    double rel_frobenius_error_bound = 0.0;

    uint8_t bits_min = 0;
    uint8_t bits_max = 0;
    uint32_t bits_histogram[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t scalar_blocks = 0;
    uint32_t residual_blocks = 0;
    uint32_t raw_blocks = 0;

    bool rotated = false;
    bool asymmetric = false;
    bool residual_used = false;
    bool raw_fallback_used = false;
    PtqRotation rotation_used = PtqRotation::Identity;
};

// -----------------------------------------------------------------------------
// Encode / decode
// -----------------------------------------------------------------------------
//
// `data` is rows x dim row-major (rows = n / dim). Encode rejects non-finite
// input, invalid shapes/configs and overflow; it writes a self-describing wire
// and, optionally, the exact decoder error metrics. `wire` is replaced on
// success and cleared on failure.
PtqStatus ptq_encode(const float * data, size_t n, const PtqConfig & cfg,
                     std::vector<uint8_t> & wire, PtqStats * stats = nullptr);

// Validates the complete envelope before producing `out`. `out` is cleared on
// failure. `stats` receives wire facts (error metrics invalid).
PtqStatus ptq_decode(const uint8_t * wire, size_t wire_len,
                     std::vector<float> & out, PtqStats * stats = nullptr);

// -----------------------------------------------------------------------------
// GPU-ready spans (host-side layout description)
// -----------------------------------------------------------------------------

struct PtqSpans {
    uint64_t header_bytes = kPtqHeaderBytes;
    uint64_t meta_offset = kPtqHeaderBytes;
    uint64_t meta_bytes = 0;       // unpadded metadata length
    uint64_t padding_bytes = 0;    // zero padding before the code stream
    uint64_t code_offset = 0;      // 16-byte aligned
    uint64_t code_bytes = 0;
    uint64_t wire_bytes = 0;
    uint32_t blocks = 0;
    uint32_t block_size = 0;
    uint32_t dim = 0;
    uint32_t heads = 1;
};

// Parses and validates the header (including checksum and SHA-256) and returns
// the metadata/code spans. Does not dequantize.
PtqStatus ptq_wire_spans(const uint8_t * wire, size_t wire_len, PtqSpans & out);

// -----------------------------------------------------------------------------
// Quantization kernels (twin scalar / AVX2, exposed for tests)
// -----------------------------------------------------------------------------
//
// Dequantizes `count` LSB-first packed codes of `bits` bits:
//   symmetric   : value = (code - (2^(bits-1)-1)) * scale
//   asymmetric  : value = code * scale + zero
// The AVX2 entry point is only defined/used on x86-64; it must produce
// bit-identical f32 output to the scalar entry point for 4- and 8-bit codes
// (documented requirement, tested on an AVX2 host). Both use separate IEEE
// multiply and add (no fused multiply-add), matching the repository's
// -ffp-contract=off build flag.
void ptq_dequant_block_scalar(const uint8_t * codes, size_t count, uint8_t bits,
                              bool asymmetric, float scale, float zero,
                              float * out) noexcept;

#if defined(__x86_64__)
void ptq_dequant_block_avx2(const uint8_t * codes, size_t count, uint8_t bits,
                            bool asymmetric, float scale, float zero,
                            float * out) noexcept;
#endif

// Runtime-dispatched entry point (AVX2 for 4/8-bit when available, else scalar).
void ptq_dequant_block(const uint8_t * codes, size_t count, uint8_t bits,
                       bool asymmetric, float scale, float zero,
                       float * out) noexcept;

bool ptq_avx2_available() noexcept;

// Exact max(|v|) reduction, scalar and (when available) AVX2, for the same
// input. Max is order-independent so both must return the identical value.
float ptq_block_absmax_scalar(const float * v, size_t count) noexcept;
#if defined(__x86_64__)
float ptq_block_absmax_avx2(const float * v, size_t count) noexcept;
#endif
float ptq_block_absmax(const float * v, size_t count) noexcept;

// -----------------------------------------------------------------------------
// Wire primitives (exposed for receipts / adversarial tests)
// -----------------------------------------------------------------------------

uint64_t ptq_fnv1a64(const uint8_t * data, size_t len) noexcept;
void ptq_sha256(const uint8_t * data, size_t len, uint8_t out[32]) noexcept;
std::string ptq_sha256_hex(const void * data, size_t len);
std::string ptq_digest_hex(const uint8_t digest[32]);

// bfloat16 round-to-nearest-even helpers (all wire metadata is bf16).
uint16_t ptq_f32_to_bf16(float value) noexcept;
float ptq_bf16_to_f32(uint16_t value) noexcept;

} // namespace ptq
} // namespace cyber_llama
