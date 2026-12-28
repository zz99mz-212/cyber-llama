#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic KV block/layer feature extractor prototype (R275).
//
// This is a classical CPU, C++17 standard-library-only feature extractor for
// KV compression policy selection and calibration. No quantum algorithm,
// quantum speedup, hardware or real-model quality claim is made. Fixtures are
// labelled SYNTHETIC or CAPTURED by provenance metadata; synthetic receipts
// are never presented as measurements from a real model.
//
// Inputs accepted (all fail closed on non-finite data, shape mismatch, bounds
// or overflow):
//   - KvFeatMatrix (double, row-major tokens x (heads*head_dim));
//   - flat float32 row-major input, or raw little-endian float32 bytes;
//   - KvFeatCapture (layers x {K,V} matrices + optional per-token attention);
//   - a per-(layer, stream) callback source;
//   - a self-describing binary capture file ("KVFCAP1") serializer/parser.
//
// Features extracted per block (tokens x channels, optionally partitioned into
// heads):
//   - normalized covariance eigenvalue spectrum via deterministic cyclic Jacobi
//     when min(tokens-1, cols) <= max_jacobi_dim, otherwise deterministic
//     bounded subspace iteration for the top R eigenvalues with a uniform tail
//     model (flagged approximate);
//   - effective rank exp(H)/m, normalized spectral entropy H/log(m),
//     participation ratio (1/sum p_i^2)/m, stable rank, numerical rank and
//     top-1/2/4/8/k energy concentration;
//   - outlier channel ratio (robust column-RMS MAD), outlier coordinate ratio
//     (robust |x| MAD), normalized sample value entropy, variance CV, row
//     variance CV, dynamic range relative to RMS, zero/sparsity ratios;
//   - optional attention-weight features: attention-weighted vs uniform RMS
//     sensitivity, attention-vs-token-energy total variation, normalized
//     attention entropy, and token norm CV (token-position sensitivity proxy).
// Group features:
//   - head sharing overlap (mean pairwise normalized head covariance cosine);
//   - layer sharing overlap and K/V subspace principal-angle summaries
//     (mean principal cosine, mean cos^2 overlap, normalized mean angle,
//     normalized Grassmann distance) from orthonormal top-r channel subspaces.
//
// Invariance contract (exercised by tests):
//   - row/token permutation: all features invariant;
//   - positive uniform scaling: all dimensionless vector features invariant
//     (raw diagnostics mean_abs/rms/variance/dynamic_range scale);
//   - simultaneous orthogonal rotation of channels: spectral features, head
//     sharing (within-head rotation), layer sharing and K/V principal-angle
//     features invariant; coordinate-dependent features (outlier ratios,
//     value entropy, zero/sparsity ratios, dynamic range) are basis-dependent
//     by construction and documented as such;
//   - attention permutation follows token rows; positive scaling of attention
//     weights is normalized away.
//
// All 28 entries of KvFeatResult::feature_vector are finite and in [0, 1].
// Extraction also builds a canonical JSON receipt and its SHA-256 digest. The
// envelope serializer wraps the canonical JSON with magic, version, length,
// FNV-1a 64 checksum and SHA-256; verification fails closed with typed RED
// statuses on tamper/truncation/malformed data. The digest is tamper-evident,
// not an authenticated signature.
//
// Matched naive baselines are provided for comparison: raw scale/rotation
// dependent summaries and direct covariance eigenvalues.
//
// Integration seams (documented only; no production call path is wired here):
//   - kv_policy_classifier: map selected aggregate features into
//     KvPolicyFeatures (effective rank, energy concentration, outlier ratio,
//     entropy, head sharing, attention sensitivity) and attach the canonical
//     receipt digest to experiment records.
//   - kv_geometry_planner: feed normalized eigenvalues and principal-angle
//     summaries into KvGeomLatentSignature, and use subspace overlap as the
//     principal-overlap term.
//   - kv_compression_tuner: use per-block feature vectors/availability to
//     constrain candidate codecs/configs and to calibrate error/byte models.
//   - Plan 50 (STR-KV adaptive spectral-tensor residual KV compression):
//     rank/energy concentration and outlier features calibrate residual bit
//     allocation and low-rank truncation thresholds; receipts bind calibration
//     inputs by SHA-256.
//
// Dependencies: C++17 standard library only.
// -----------------------------------------------------------------------------

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvfeat {

constexpr uint32_t kKvFeatSchemaVersion = 1u;
constexpr size_t   kKvFeatVectorDim     = 28u;
constexpr uint32_t kKvFeatCaptureVersion = 1u;
constexpr size_t   kKvFeatCaptureHeaderBytes = 72u;
constexpr size_t   kKvFeatMaxEnvelopeBytes = 1u << 20;

// Hard input bounds.
constexpr uint32_t kKvFeatMaxRows        = 65536u;
constexpr uint32_t kKvFeatMaxCols        = 65536u;
constexpr uint32_t kKvFeatMaxLayers      = 256u;
constexpr uint32_t kKvFeatMaxHeads       = 256u;
constexpr uint32_t kKvFeatMaxHeadDim     = 8192u;
constexpr uint64_t kKvFeatHardMaxElements = 1ull << 24; // 16M elements per block
constexpr uint64_t kKvFeatHardMaxTotalElements = 1ull << 25; // 32M per capture

// -----------------------------------------------------------------------------
// Typed status / NODATA / RED reasons
// -----------------------------------------------------------------------------

enum class KvFeatStatus : int32_t {
    Ok = 0,

    // NODATA:<reason> (absent/invalid/degenerate input or bounded absence)
    NoDataMissing = -1,          // NODATA:missing-input
    NoDataEmpty = -2,            // NODATA:empty-input
    NoDataNonFinite = -3,        // NODATA:non-finite
    NoDataShape = -4,            // NODATA:shape-mismatch
    NoDataBounds = -5,           // NODATA:bounds-exceeded
    NoDataInvalidConfig = -6,    // NODATA:invalid-config
    NoDataInvalidInput = -7,     // NODATA:invalid-input
    NoDataInvalidAttention = -8, // NODATA:invalid-attention
    NoDataZeroVariance = -9,     // NODATA:zero-variance
    NoDataOverflow = -10,        // NODATA:overflow-guard
    NoDataSpectral = -11,        // NODATA:spectral-failed
    NoDataInsufficient = -12,    // NODATA:insufficient-data
    NoDataIo = -13,              // NODATA:capture-io
    NoDataNotObserved = -14,     // NODATA:not-observed

    // RED:<reason> (integrity / tamper / structural violation)
    RedMalformedEnvelope = -20,   // RED:malformed-envelope
    RedShaMismatch = -21,         // RED:sha-mismatch
    RedChecksumMismatch = -22,    // RED:checksum-mismatch
    RedBadMagic = -23,            // RED:bad-magic
    RedUnsupportedVersion = -24,  // RED:unsupported-version
    RedTruncatedCapture = -25,    // RED:truncated-capture
    RedTrailingBytes = -26,       // RED:trailing-bytes
    RedMalformedCapture = -27,    // RED:malformed-capture
    RedOverflow = -28,            // RED:overflow-guard
    RedTamperedFeature = -29,     // RED:tampered-feature
    RedLengthMismatch = -30,      // RED:length-mismatch
};

const char * kv_feat_status_reason(KvFeatStatus status) noexcept;
bool kv_feat_status_ok(KvFeatStatus status) noexcept;
bool kv_feat_status_is_nodata(KvFeatStatus status) noexcept;
bool kv_feat_status_is_red(KvFeatStatus status) noexcept;

const char * kv_feat_execution_class() noexcept;
const char * kv_feat_scope_note() noexcept;

// -----------------------------------------------------------------------------
// Self-contained FIPS 180-4 SHA-256 and FNV-1a 64 (clean-room)
// -----------------------------------------------------------------------------

void kv_feat_sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]);
std::string kv_feat_hex_digest(const uint8_t digest[32]);
std::string kv_feat_sha256_hex(const std::string & bytes);
uint64_t kv_feat_fnv1a64(const void * data, size_t len);
std::string kv_feat_fnv1a64_hex(const std::string & bytes);

// -----------------------------------------------------------------------------
// Canonical feature vector indices (all values bounded to [0, 1])
// -----------------------------------------------------------------------------

enum class KvFeatDim : size_t {
    EffectiveRank = 0,
    SpectralEntropy = 1,
    ParticipationRatio = 2,
    StableRank = 3,
    Top1Energy = 4,
    Top2Energy = 5,
    Top4Energy = 6,
    Top8Energy = 7,
    TopKEnergy = 8,
    NumericalRank = 9,
    OutlierChannelRatio = 10,
    OutlierCoordinateRatio = 11,
    ValueEntropy = 12,
    VarianceCV = 13,
    RowVarianceCV = 14,
    DynamicRangeRel = 15,
    ZeroRatio = 16,
    SparsityRatio = 17,
    AttentionSensitivity = 18,
    AttentionEnergyTV = 19,
    AttentionEntropy = 20,
    TokenNormCV = 21,
    HeadSharing = 22,
    LayerSharing = 23,
    KvCorrelation = 24,
    KvPrincipalOverlap = 25,
    KvPrincipalAngleMean = 26,
    KvGrassmannDistance = 27,
};

const char * kv_feat_dim_name(size_t index) noexcept;
const char * kv_feat_dim_name(KvFeatDim dim) noexcept;
size_t kv_feat_dim_index(KvFeatDim dim) noexcept;

// -----------------------------------------------------------------------------
// Inputs
// -----------------------------------------------------------------------------

enum class KvFeatStream : uint8_t {
    Key = 0,
    Value = 1,
};

const char * kv_feat_stream_name(KvFeatStream stream) noexcept;

struct KvFeatConfig {
    uint32_t top_k = 4;                    // [1, 16]
    uint32_t max_jacobi_dim = 128;         // [8, 256]
    uint32_t power_iterations = 32;        // [1, 128]
    uint32_t subspace_rank = 8;            // [1, 16]
    uint32_t histogram_bins = 64;          // [8, 256]
    double outlier_sigma = 6.0;            // [2, 20]
    double numerical_rank_rel = 1e-6;      // [1e-12, 1e-1]
    double sparsity_rel_eps = 1e-6;        // [0, 1e-2]
    uint64_t max_elements = 1ull << 22;    // [1, kKvFeatHardMaxElements]
    std::string source_label = "SYNTHETIC"; // "SYNTHETIC" | "CAPTURED"
};

bool kv_feat_config_valid(const KvFeatConfig & config,
                          std::string * reason = nullptr) noexcept;

struct KvFeatMatrix {
    uint32_t rows = 0;      // tokens
    uint32_t cols = 0;      // heads * head_dim
    uint32_t heads = 1;
    uint32_t head_dim = 0;  // 0 is invalid; helper builders fill cols
    std::vector<double> data; // row-major [row * cols + col], finite
};

bool kv_feat_matrix_valid(const KvFeatMatrix & matrix,
                          const KvFeatConfig & config,
                          std::string * reason = nullptr) noexcept;

// Builds a matrix from flat float32 row-major input.
KvFeatStatus kv_feat_matrix_from_f32(
        const float * data,
        size_t count,
        uint32_t rows,
        uint32_t cols,
        uint32_t heads,
        uint32_t head_dim,
        KvFeatMatrix & out,
        std::string * reason = nullptr);

// Builds a matrix from raw little-endian IEEE-754 float32 bytes.
KvFeatStatus kv_feat_matrix_from_raw_f32(
        const uint8_t * bytes,
        size_t byte_len,
        uint32_t rows,
        uint32_t cols,
        uint32_t heads,
        uint32_t head_dim,
        KvFeatMatrix & out,
        std::string * reason = nullptr);

struct KvFeatCapture {
    uint32_t layers = 0;
    uint32_t tokens = 0;
    uint32_t heads = 0;
    uint32_t head_dim = 0;
    std::vector<KvFeatMatrix> key;   // size layers, rows=tokens
    std::vector<KvFeatMatrix> value; // size layers, rows=tokens
    // Empty, or size layers with each entry either empty or length tokens.
    std::vector<std::vector<double>> attention;
    std::string source_label = "SYNTHETIC"; // "SYNTHETIC" | "CAPTURED"
};

bool kv_feat_capture_valid(const KvFeatCapture & capture,
                           const KvFeatConfig & config,
                           std::string * reason = nullptr) noexcept;

struct KvFeatCallbackSource {
    uint32_t layers = 0;
    uint32_t tokens = 0;
    uint32_t heads = 0;
    uint32_t head_dim = 0;
    // Fills out with a token x (heads*head_dim) matrix for (layer, stream).
    // Return Ok on success or a NODATA/RED status to abort extraction.
    KvFeatStatus (*fill)(uint32_t layer,
                         KvFeatStream stream,
                         KvFeatMatrix & out,
                         void * user) = nullptr;
    void * user = nullptr;
    std::string source_label = "SYNTHETIC";
};

// -----------------------------------------------------------------------------
// Feature output and receipts
// -----------------------------------------------------------------------------

struct KvFeatBlockFeatures {
    uint32_t layer = 0;
    KvFeatStream stream = KvFeatStream::Key;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t heads = 0;
    uint32_t head_dim = 0;

    double effective_rank = 0.0;
    double spectral_entropy = 0.0;
    double participation_ratio = 0.0;
    double stable_rank = 0.0;
    double numerical_rank = 0.0;
    double top1_energy = 0.0;
    double top2_energy = 0.0;
    double top4_energy = 0.0;
    double top8_energy = 0.0;
    double topk_energy = 0.0;

    double outlier_channel_ratio = 0.0;
    double outlier_coordinate_ratio = 0.0;
    double value_entropy = 0.0;
    double variance_cv = 0.0;
    double row_variance_cv = 0.0;
    double dynamic_range_rel = 0.0;
    double zero_ratio = 0.0;
    double sparsity_ratio = 0.0;

    double attention_sensitivity = 0.0;
    double attention_energy_tv = 0.0;
    double attention_entropy = 0.0;
    bool attention_present = false;

    double token_norm_cv = 0.0;

    bool head_sharing_available = false;
    double head_sharing = 0.0;

    // Raw diagnostics (finite, non-negative, scale-dependent).
    double mean_abs = 0.0;
    double rms = 0.0;
    double variance = 0.0;
    double dynamic_range = 0.0;
    double max_abs = 0.0;

    // Normalized covariance eigenvalues (sum to ~1). For exact paths this is
    // the full nonzero spectrum length m=min(rows-1,cols); for subspace
    // iteration it is the modeled spectrum: top-R Ritz values plus a uniform
    // tail over the remaining m-R dimensions.
    std::vector<double> normalized_eigenvalues;
    bool spectral_approximate = false;
    std::string spectral_method; // "jacobi-full" | "jacobi-row-gram" | "subspace-iteration"
};

struct KvFeatResult {
    KvFeatStatus status = KvFeatStatus::NoDataMissing;
    std::string reason = "NODATA:missing-input";

    uint32_t layers = 0;
    uint32_t tokens = 0;
    uint32_t heads = 0;
    uint32_t head_dim = 0;
    std::string source_label = "SYNTHETIC";

    std::vector<KvFeatBlockFeatures> blocks;
    std::array<double, kKvFeatVectorDim> feature_vector{};

    bool attention_available = false;
    bool head_sharing_available = false;
    bool layer_sharing_available = false;
    bool kv_cross_available = false;

    // Mean raw diagnostics across blocks.
    double mean_abs = 0.0;
    double rms = 0.0;
    double variance = 0.0;
    double dynamic_range = 0.0;

    // Canonical JSON receipt and SHA-256 of that JSON.
    std::string canonical_json;
    std::string sha256;
};

// -----------------------------------------------------------------------------
// Naive baselines (matched controls, scale/rotation dependent by construction)
// -----------------------------------------------------------------------------

struct KvFeatNaiveBaseline {
    double frobenius_norm = 0.0;
    double raw_mean_abs = 0.0;
    double raw_rms = 0.0;
    double raw_variance = 0.0;
    double raw_dynamic_range = 0.0;
    double raw_zero_ratio = 0.0;
    double column_energy_share_top1 = 0.0;
    double column_energy_cv = 0.0;
    double row_energy_cv = 0.0;
};

KvFeatStatus kv_feat_naive_baseline(const KvFeatMatrix & matrix,
                                    KvFeatNaiveBaseline & out,
                                    std::string * reason = nullptr);

// Direct dense covariance eigenvalues (rows centered, normalized to sum 1),
// sorted descending. Requires cols <= config.max_jacobi_dim.
KvFeatStatus kv_feat_naive_covariance_eigenvalues(
        const KvFeatMatrix & matrix,
        const KvFeatConfig & config,
        std::vector<double> & eigenvalues,
        std::string * reason = nullptr);

// -----------------------------------------------------------------------------
// Extraction
// -----------------------------------------------------------------------------

// Single matrix / block extraction. attention_weights, when non-empty, must
// have length matrix.rows (finite, non-negative, positive sum).
KvFeatStatus kv_feat_extract_matrix(
        const KvFeatMatrix & matrix,
        const KvFeatConfig & config,
        const std::vector<double> & attention_weights,
        KvFeatResult & out,
        std::string * reason = nullptr);

KvFeatStatus kv_feat_extract_matrix(
        const KvFeatMatrix & matrix,
        const KvFeatConfig & config,
        KvFeatResult & out,
        std::string * reason = nullptr);

// Multi-layer K/V capture extraction. Missing/corrupt data fails closed.
KvFeatStatus kv_feat_extract_capture(
        const KvFeatCapture & capture,
        const KvFeatConfig & config,
        KvFeatResult & out,
        std::string * reason = nullptr);

// Callback-driven extraction; fetches K then V for layer 0..layers-1.
KvFeatStatus kv_feat_extract_callback(
        const KvFeatCallbackSource & source,
        const KvFeatConfig & config,
        KvFeatResult & out,
        std::string * reason = nullptr);

// -----------------------------------------------------------------------------
// Canonical JSON / SHA-256 / tamper-evident envelope
// -----------------------------------------------------------------------------

// Builds result.canonical_json and result.sha256 from the current result
// fields. Fails closed (NODATA:non-finite / NODATA:invalid-input) if any
// feature is out of range or a label is unrecognized.
KvFeatStatus kv_feat_finalize_receipt(KvFeatResult & result,
                                      std::string * reason = nullptr);

std::string kv_feat_canonical_json(const KvFeatResult & result);
std::string kv_feat_result_sha256(const KvFeatResult & result);

// Recomputes canonical JSON and SHA-256 from the struct and compares against
// the stored strings. Tampering in either direction fails closed.
KvFeatStatus kv_feat_verify_result_receipt(
        const KvFeatResult & result,
        std::string * reason = nullptr);

// Envelope layout (UTF-8/little-endian irrelevant; byte-exact):
//   "KVFEAT1\n"
//   "version 1\n"
//   "body_len <n>\n"
//   "checksum <16 lowercase hex of FNV-1a 64(body)>\n"
//   "sha256 <64 lowercase hex of SHA-256(body)>\n"
//   <body: exactly n bytes of canonical JSON>
KvFeatStatus kv_feat_serialize_receipt(
        const KvFeatResult & result,
        std::string & envelope,
        std::string * reason = nullptr);

KvFeatStatus kv_feat_verify_receipt_envelope(
        const std::string & envelope,
        std::string * canonical_json = nullptr,
        std::string * sha256 = nullptr,
        std::string * reason = nullptr);

// -----------------------------------------------------------------------------
// Binary capture file ("KVFCAP1") serializer / parser
// -----------------------------------------------------------------------------
//
// Little-endian header, 72 bytes:
//   [ 0.. 8) magic "KVFCAP1\0"
//   [ 8..12) version u32 = 1
//   [12..16) layers u32
//   [16..20) tokens u32
//   [20..24) heads u32
//   [24..28) head_dim u32
//   [28..32) flags u32 (bit0 CAPTURED provenance, bit1 attention present)
//   [32..40) payload_bytes u64
//   [40..72) SHA-256 of payload
// Payload: for each layer, K then V little-endian float32 row-major tokens x
// (heads*head_dim), then (if attention flag) tokens float32 weights.

KvFeatStatus kv_feat_capture_serialize(
        const KvFeatCapture & capture,
        const KvFeatConfig & config,
        std::vector<uint8_t> & out_bytes,
        std::string * reason = nullptr);

KvFeatStatus kv_feat_capture_parse(
        const uint8_t * bytes,
        size_t len,
        const KvFeatConfig & config,
        KvFeatCapture & out,
        std::string * reason = nullptr);

KvFeatStatus kv_feat_capture_write_file(
        const std::string & path,
        const KvFeatCapture & capture,
        const KvFeatConfig & config,
        std::string * reason = nullptr);

KvFeatStatus kv_feat_capture_read_file(
        const std::string & path,
        const KvFeatConfig & config,
        KvFeatCapture & out,
        std::string * reason = nullptr);

// Convenience: read capture file and extract features.
KvFeatStatus kv_feat_extract_capture_file(
        const std::string & path,
        const KvFeatConfig & config,
        KvFeatResult & out,
        std::string * reason = nullptr);

} // namespace kvfeat
} // namespace cyber_llama
