#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic CALIBRATED HYBRID KV codec (PROTOTYPE, R289).
//
// This module composes three completed, independently-tested codecs:
//
//   * kv_rotation_calibrator (kvrot)  - per-block/per-row transform + scale
//                                       calibration search (identity, Hadamard,
//                                       block Hadamard, seeded random
//                                       orthogonal, Givens, channel scale).
//   * kv_mixed_precision_codec (kvmp) - per-tile precision ladder allocator.
//   * kv_rot_entropy_codec (kvrotent)  - fixed/adaptive bit allocation, scale
//                                       grids, canonical entropy coding and a
//                                       per-block outlier coefficient split.
//
// and adds an optional SPARSE OUTLIER SPLIT of its own: after the calibrated
// transform, coefficients larger than sigma * row-RMS are stored exactly
// (sorted delta-coded index + f32 value) and the residual is coded by the
// inner codec. Everything is measured end to end: a candidate is only accepted
// after the exact wire it would emit has been decoded by this module's own
// decoder and compared with the input in the ORIGINAL space.
//
// Training (kv_ch_train)
// ----------------------
// Given calibration samples (rows x width, the same geometry as the data):
//   1. The width is cut into blocks of `transform_dim` (a power-of-two divisor
//      of width, <= 256). Calibration blocks are grouped per row and per block
//      and handed to kvrot::calibrate(), whose best transform (spec + scales)
//      becomes one candidate; identity, Hadamard, block Hadamard, seeded random
//      orthogonal and channel-scale smoothing are always explicit candidates.
//   2. For each transform, the calibration matrix is transformed once and a
//      fixed, explicit grid of inner codec configurations is tried:
//        KVMP   : tile size x global error bound x {outer outlier split}
//        KVRE   : block size x {fixed bits, adaptive} x {built-in outlier}
//                 x {outer outlier split}
//      Inner rotation is only allowed when the outer transform is identity, so
//      the identity-transform control is a fair plain-codec baseline and no
//      candidate silently rotates twice.
//   3. Every candidate is materialised as a complete wire, decoded, measured
//      (relative Frobenius error, MAE, max abs error) and counted in bytes.
//      Candidates must satisfy the global error budget AND the byte cap.
//   4. Selection is deterministic: minimise (wire_bytes, rel_error, then a
//      total lexicographic key). The Pareto front over (bytes, error) and the
//      identity / uniform-codec controls are reported alongside the winner.
//   5. If no candidate satisfies both budgets, an EXACT raw f32 lane is used
//      when it fits the byte cap (error 0, bit-exact decode); otherwise the
//      result is a typed NODATA (budget or byte cap unsatisfiable).
//
// Wire format (little-endian, self-describing, fail-closed):
//   Header, 64 bytes:
//     [ 0.. 4) magic "KVCH"
//     [ 4.. 6) version u16 = 1
//     [ 6]     flags u8: bit0 raw lane | bit1 outer outlier split
//                       | bit2 inner codec KVRE (0 = KVMP)
//                       | bit3 calibrated (transform selected from data)
//                       | bit4 inner KVRE built-in outlier
//                       | bits5..7 reserved = 0
//     [ 7]     reserved = 0
//     [ 8..12) rows u32
//     [12..16) width u32
//     [16..20) quant_block u32 (0 for raw)
//     [20..24) transform_dim u32 (0 for raw)
//     [24..32) elements u64 (= rows * width)
//     [32..40) transform_meta_bytes u64
//     [40..48) codec_meta_bytes u64
//     [48..56) outlier_meta_bytes u64
//     [56..64) payload_bytes u64
//   Meta, in order:
//     transform meta (binary, absent for raw):
//       u8 kind; u8 origin (1 = selected from data calibration, 0 = fixed
//       control); u16 dim; u16 block; u16 reserved 0;
//       u64 seed; f64 angle bits; f64 alpha bits;
//       u16 scales_count; u16 reserved 0; scales_count * f64
//       (scales only for ChannelScale, exactly dim finite positive values)
//     codec meta (canonical ASCII line, '\n'-terminated, ';'-separated
//       key=value pairs; keys are fixed per codec and strictly validated):
//       codec=kvmp|kvre|raw;quant_block=...
//       kvmp: tile_size,rotate,entropy,raw_tiles,max_rel_error,
//             outer_outlier[,outlier_sigma,outlier_max_fraction],raw_fallback
//             (v1 config: exactly these keys. Opt-in v2 candidates append
//             wire_version,compact_metadata,allow_w10,allow_w12,allow_w16,
//             allocator after max_rel_error; all-or-none strictly validated)
//       kvre: block_size,rotate,bits,min_bits,max_bits,adaptive,entropy,
//             builtin_outlier,target_rel_error,scale_format,
//             outer_outlier[,outlier_sigma,outlier_max_fraction],raw_fallback
//     outlier meta (binary, absent when bit1 is clear):
//       u32 count; then count * u32 delta indices (first absolute, then
//       strictly increasing deltas); then count * f32 exact values.
//   Payload: the inner KVMP or KVRE wire, byte for byte (raw lane: rows*width
//     little-endian f32 original values).
//   Trailer, 40 bytes:
//     [0..8)   FNV-1a 64 over header || meta || payload
//     [8..40)  SHA-256 over header || meta || payload
//
// Decode verifies magic, version, flags, reserved fields, geometry, exact
// section sizes (no trailing bytes), the FNV checksum and the SHA-256 digest
// BEFORE parsing the metadata or dispatching to the inner codec; it then
// validates the transform meta, restores the transform, validates the codec
// meta against the header and the inner wire's own flags, decodes the inner
// payload, re-applies the exact outlier values IN THE TRANSFORMED SPACE and
// only then applies the inverse transform. Every failure is typed.
//
// Opt-in KVMP v2 candidate extension (additive; default grid and every
// default wire stay v1 and byte-identical):
//   HybridConfig::allow_kvmp_v2 = true adds KVMP candidates that call the
//   kv_mixed_precision_codec opt-in v2 wire (wire_version = 2) with compact
//   metadata (packed 5-bit width codes / raw-scale elision when smaller),
//   the extended 10/12-bit rungs (w16 opt-in) and the deterministic
//   byte-saving allocator refinement. The KVCH container stays version 1; the
//   inner wire version and selected knobs are recorded in the codec meta and
//   candidate/model summary, so v1 wires decode unchanged and v2 wires are
//   self-describing and fail closed if their metadata disagrees with the
//   inner KVMP header.
//
// Typed absence: "OK", "NODATA:<reason>" (absent/invalid input, unsatisfiable
// budget/cap, limits) or "RED:<reason>" (integrity/format/guard violation).
// Nothing silently succeeds, zeroes or guesses.
//
// Classical honesty: pure classical CPU numerical linear algebra and scalar
// quantization (C++17 standard library only). No quantum algorithm, quantum
// speedup, GPU or accelerator claim. SYNTHETIC test fixtures are proof
// obligations, not model-quality claims; OBSERVED-CAPTURED rows come from the
// read-only R214 capture and are labelled as such.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "cyber_llama/kv_rotation_calibrator.hpp"

namespace cyber_llama {
namespace kvch {

// -----------------------------------------------------------------------------
// Wire constants / hard bounds
// -----------------------------------------------------------------------------

constexpr size_t   kKvChHeaderBytes   = 64;
constexpr size_t   kKvChTrailerBytes  = 40; // FNV-1a 64 + SHA-256
constexpr uint16_t kKvChWireVersion   = 1;
constexpr uint32_t kKvChMaxDim        = 256;
constexpr uint32_t kKvChMaxRows       = 1u << 20;
constexpr uint32_t kKvChMaxWidth      = 65535;
constexpr uint64_t kKvChHardMaxElements  = 1ull << 22;   // 4,194,304 floats
constexpr uint64_t kKvChHardMaxWireBytes = 256ull << 20; // 256 MiB
constexpr uint32_t kKvChMaxOutliers   = 1u << 20;
constexpr uint32_t kKvChMaxPareto     = 32;

// -----------------------------------------------------------------------------
// Typed status
// -----------------------------------------------------------------------------

enum class KvChStatus : int32_t {
    Ok = 0,
    // NODATA (absence / unsatisfied budgets / limits)
    NoCalibration = 1,
    NoCandidate = 2,
    BudgetUnsatisfiable = 3,
    ByteCapUnsatisfiable = 4,
    // RED (invalid input, config, format, integrity)
    InvalidArgument = -1,
    InvalidConfig = -2,
    NonFiniteInput = -3,
    ShapeMismatch = -4,
    OverflowLimit = -5,
    MalformedSerialization = -6,
    UnsupportedVersion = -7,
    ChecksumMismatch = -8,
    DigestMismatch = -9,
    TruncatedWire = -10,
    TrailingBytes = -11,
    InnerCodecFailure = -12,
    TransformRestoreFailure = -13,
    ModelMismatch = -14,
};

// "OK", "NODATA:<reason>" or "RED:<reason>".
const char * kv_ch_status_reason(KvChStatus status) noexcept;
// Same token with a caller-supplied reason override (empty keeps the default).
std::string kv_ch_status_token(KvChStatus status, const std::string & reason);
inline bool kv_ch_ok(KvChStatus status) noexcept { return status == KvChStatus::Ok; }

// -----------------------------------------------------------------------------
// Codec identity
// -----------------------------------------------------------------------------

enum class KvChCodec : uint8_t {
    Kvmp = 0,
    Kvre = 1,
};

const char * kv_ch_codec_name(KvChCodec codec) noexcept;
bool kv_ch_codec_from_name(const std::string & name, KvChCodec & out) noexcept;

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

struct HybridConfig {
    // Outer calibrated transform.
    uint32_t transform_dim = 64;   // 0 = auto (power-of-two divisor of width, <= 64)
    uint32_t quant_block = 32;     // calibrator quantization block; 0 = one per row
    uint8_t  calib_bits = 4;       // target bits for the calibrator search
    bool     use_calibrator_search = true; // kvrot::calibrate() best is a candidate
    bool     include_identity = true;
    bool     include_hadamard = true;
    bool     include_block_hadamard = true;
    bool     include_random = true;        // seeded RandomOrthogonal
    bool     include_channel_scale = true; // column-RMS diagonal smoothing
    uint32_t random_seeds = 1;
    uint64_t seed = 0x9E3779B97F4A7C15ULL;
    uint64_t control_seed = 0xD1B54A32D192ED03ULL;
    double   channel_alpha = 1.0;

    // Inner KVMP candidate grid.
    std::vector<uint32_t> kvmp_tile_sizes = {32, 64};
    std::vector<double>   kvmp_error_bounds = {0.005, 0.01, 0.02};
    // Additive opt-in KVMP v2 candidates. Default false preserves the v1
    // candidate grid, selection and wires exactly. When true, each KVMP grid
    // point also gets a v2 candidate with the config below.
    bool     allow_kvmp_v2 = false;
    bool     kvmp_v2_compact_metadata = true;
    bool     kvmp_v2_allow_w10 = true;
    bool     kvmp_v2_allow_w12 = true;
    bool     kvmp_v2_allow_w16 = false;
    uint8_t  kvmp_v2_allocator = 1;

    // Inner KVRE candidate grid.
    std::vector<uint32_t> kvre_block_sizes = {32, 64};
    std::vector<uint8_t>  kvre_bits = {4, 6, 8};
    bool     kvre_adaptive = true;   // one adaptive candidate at max_rel_error
    uint8_t  kvre_min_bits = 2;
    uint8_t  kvre_max_bits = 8;
    bool     kvre_allow_entropy = true;
    bool     kvre_allow_outlier = true; // built-in KVRE outlier split candidates

    // Outer sparse outlier split candidates (1 = disabled, else one per sigma).
    bool     allow_outlier_split = true;
    std::vector<double> outlier_sigmas = {4.0, 6.0};
    double   outlier_max_fraction = 0.02; // per row cap
    uint64_t max_outliers = kKvChMaxOutliers;

    // Budgets.
    double   max_rel_error = 0.02;  // global relative Frobenius budget [0, 1]
    uint64_t max_wire_bytes = kKvChHardMaxWireBytes;
    uint64_t max_elements = kKvChHardMaxElements;
    bool     allow_raw_fallback = true;

    // Search safety.
    size_t   max_candidates = 4096;
};

bool hybrid_config_valid(const HybridConfig & cfg, std::string * reason = nullptr) noexcept;

// -----------------------------------------------------------------------------
// Candidates / trained model
// -----------------------------------------------------------------------------

struct HybridCandidate {
    bool valid = false;
    KvChCodec codec = KvChCodec::Kvmp;
    bool     raw = false;             // exact raw lane (no transform, no outlier)
    kvrot::TransformSpec transform;
    std::vector<double> scales;      // ChannelScale only
    uint32_t quant_block = 0;
    uint32_t tile_or_block = 0;       // KVMP tile size / KVRE block size
    uint8_t  bits = 0;                // KVRE fixed bits (0 when adaptive)
    uint8_t  min_bits = 0;
    uint8_t  max_bits = 0;
    bool     adaptive = false;
    bool     entropy = false;
    bool     inner_rotate = false;
    bool     builtin_outlier = false;
    bool     outer_outlier = false;
    double   outlier_sigma = 0.0;
    double   outlier_max_fraction = 0.0; // per-row outlier cap when split
    uint64_t outlier_max_total = 0;      // global outlier cap when split
    double   inner_error_bound = 0.0;
    // Inner KVMP wire/config (v1 defaults; v2 is opt-in from HybridConfig).
    uint16_t wire_version = 1;
    bool     compact_metadata = false;
    bool     allow_w10 = false;
    bool     allow_w12 = false;
    bool     allow_w16 = false;
    uint8_t  allocator = 0;
    bool     calibrated = false;      // transform selected from data calibration
    uint64_t wire_bytes = 0;
    uint64_t payload_bytes = 0;
    uint64_t outlier_count = 0;
    double   rel_frobenius = 0.0;
    double   mae = 0.0;
    double   max_abs_error = 0.0;
    bool     meets_budget = false;
    bool     meets_cap = false;
};

struct HybridModel {
    KvChStatus status = KvChStatus::NoCalibration;
    std::string reason = "no-calibration";
    std::string token = "NODATA:no-calibration";
    uint32_t rows = 0;
    uint32_t width = 0;
    uint32_t dim = 0;
    uint64_t elements = 0;
    uint64_t calibration_elements = 0;
    bool     raw = false;
    HybridCandidate best;
    HybridCandidate identity_control;
    HybridCandidate uniform_control;
    HybridCandidate calibrated_control; // best among data-calibrated transforms
    std::vector<HybridCandidate> pareto;
    uint32_t candidates_evaluated = 0;
    uint64_t checksum = 0;   // FNV-1a 64 of the canonical summary
    std::string digest;     // SHA-256 hex of the canonical summary
};

// Trains the calibrated hybrid on `calibration` (rows x width row-major) and
// fills `out`. On failure `out` is a typed NODATA/RED result (never a silent
// pass). `out.best` is only meaningful when the status is Ok.
KvChStatus kv_ch_train(const float * calibration, uint32_t rows, uint32_t width,
                       const HybridConfig & cfg, HybridModel & out);

// Canonical one-line model summary (selected candidate, controls, metrics,
// checksum and SHA-256). Not a wire format; the wire is self-describing.
std::string kv_ch_model_text(const HybridModel & model);

// -----------------------------------------------------------------------------
// Encode / decode
// -----------------------------------------------------------------------------

struct HybridStats {
    KvChStatus status = KvChStatus::Ok;
    uint32_t rows = 0;
    uint32_t width = 0;
    uint32_t quant_block = 0;
    uint32_t transform_dim = 0;
    uint64_t elements = 0;
    uint64_t raw_bytes = 0;
    uint64_t wire_bytes = 0;
    uint64_t transform_meta_bytes = 0;
    uint64_t codec_meta_bytes = 0;
    uint64_t outlier_meta_bytes = 0;
    uint64_t payload_bytes = 0;
    uint32_t outliers = 0;
    uint8_t  bits = 0;
    kvrot::TransformKind transform_kind = kvrot::TransformKind::Identity;
    KvChCodec codec = KvChCodec::Kvmp;
    bool     calibrated = false;
    bool     raw_fallback = false;
    bool     outer_outlier = false;
    bool     builtin_outlier = false;
    bool     inner_kvre = false;
    bool     inner_rotate = false;
    uint16_t inner_wire_version = 1; // 1 = legacy inner wire, 2 = opt-in KVMP v2
    bool     kvmp_compact_metadata = false;
    bool     kvmp_allow_w10 = false;
    bool     kvmp_allow_w12 = false;
    bool     kvmp_allow_w16 = false;
    uint8_t  kvmp_allocator = 0;
    bool     error_metrics_valid = false;
    double   rel_frobenius_error = 0.0;
    double   mae = 0.0;
    double   max_abs_error = 0.0;
    double   memory_ratio = 1.0; // wire_bytes / raw_bytes
};

// Encodes `data` (rows x width) with a trained model. The model must have been
// trained for the same width and must be Ok. `stats` reports exact wire bytes
// and the reconstruction error measured by decoding the emitted wire.
KvChStatus kv_ch_encode(const float * data, uint32_t rows, uint32_t width,
                        const HybridModel & model, std::vector<uint8_t> & wire,
                        HybridStats * stats = nullptr);

// Trains on `calibration` (calib_rows x width) then encodes `data` (rows x width).
KvChStatus kv_ch_encode_auto(const float * data, uint32_t rows, uint32_t width,
                             const float * calibration, uint32_t calib_rows,
                             const HybridConfig & cfg, std::vector<uint8_t> & wire,
                             HybridModel * model = nullptr,
                             HybridStats * stats = nullptr);

struct DecodeLimits {
    uint32_t max_rows = kKvChMaxRows;
    uint32_t max_width = kKvChMaxWidth;
    uint64_t max_elements = kKvChHardMaxElements;
    uint64_t max_wire_bytes = kKvChHardMaxWireBytes;
    uint64_t max_outliers = kKvChMaxOutliers;
};

bool decode_limits_valid(const DecodeLimits & limits, std::string * reason = nullptr) noexcept;

// Decodes and validates a wire. `out` is replaced with rows x width values on
// success and cleared on failure. Decode cannot see the original, so
// `stats->error_metrics_valid` is false; shapes and accounting are filled.
KvChStatus kv_ch_decode(const uint8_t * wire, size_t wire_len,
                        std::vector<float> & out,
                        uint32_t * out_rows = nullptr,
                        uint32_t * out_width = nullptr,
                        HybridStats * stats = nullptr,
                        const DecodeLimits & limits = DecodeLimits{});

// -----------------------------------------------------------------------------
// Wire primitives / receipt
// -----------------------------------------------------------------------------

uint64_t kv_ch_fnv1a64(const uint8_t * data, size_t len) noexcept;
void kv_ch_sha256(const uint8_t * data, size_t len, uint8_t out[32]) noexcept;
std::string kv_ch_sha256_hex(const void * data, size_t len);

struct HybridReceipt {
    uint16_t version = kKvChWireVersion;
    KvChCodec codec = KvChCodec::Kvmp;
    bool     raw = false;
    bool     calibrated = false;
    bool     outer_outlier = false;
    bool     builtin_outlier = false;
    uint32_t rows = 0;
    uint32_t width = 0;
    uint32_t quant_block = 0;
    uint32_t transform_dim = 0;
    uint32_t transform_kind = 0;
    uint8_t  bits = 0;
    uint64_t elements = 0;
    uint64_t raw_bytes = 0;
    uint64_t wire_bytes = 0;
    uint64_t payload_bytes = 0;
    uint64_t outliers = 0;
    uint16_t inner_wire_version = 1;
    bool     kvmp_compact_metadata = false;
    bool     kvmp_allow_w10 = false;
    bool     kvmp_allow_w12 = false;
    bool     kvmp_allow_w16 = false;
    uint8_t  kvmp_allocator = 0;
    bool     error_metrics_valid = false;
    double   rel_frobenius_error = 0.0;
    double   mae = 0.0;
    double   max_abs_error = 0.0;
    double   memory_ratio = 1.0;
    std::string wire_sha256;    // lowercase hex SHA-256 over the wire bytes
    std::string canonical;      // deterministic single-line receipt
    std::string receipt_sha256; // SHA-256 over `canonical`
};

HybridReceipt kv_ch_receipt(const std::vector<uint8_t> & wire, const HybridStats & stats);
std::string kv_ch_receipt_canonical(const HybridReceipt & receipt);

// Execution-class tag; always "CLASSICAL_CPU_NO_QUANTUM" here.
const char * kv_ch_execution_class() noexcept;
const char * kv_ch_scope_note() noexcept;

} // namespace kvch
} // namespace cyber_llama
