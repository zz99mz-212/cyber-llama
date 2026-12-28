#pragma once

// -----------------------------------------------------------------------------
// Deterministic cross-model KV transfer / adaptation bridge (clean-room CPU).
//
// Maps KV head tensors between heterogeneous local models: different layer
// counts, head counts, head widths and rotary bases. The adapter is a linear
// map fitted on paired synthetic alignments with one of:
//   Ridge            - full-rank regularized least squares
//   LowRankProcrustes- rank-r truncated SVD polar alignment with optimal gains
//   Linear           - unregularized pseudoinverse least squares
//
// K samples are optionally de-rotated with the source RoPE geometry before
// fitting and re-rotated with the target RoPE geometry after mapping, which
// separates rotary-base mismatch from the learned linear alignment.
//
// Every fit reports shape/rank/scale checks, residual quality, an OOD
// (diagonal Mahalanobis) threshold and a per-sample confidence. The transfer
// path enforces rights, isolation, session, authority, confidence and OOD
// gates, records provenance for optional graft/fork modes, and falls back to
// a typed recompute / translate-text action on OOD or low confidence.
//
// Typed outcomes use the harness vocabulary, e.g.
//   NODATA:kv-bridge-not-calibrated, NODATA:kv-bridge-insufficient-pairs,
//   RED:kv-bridge-tamper, RED:kv-bridge-out-of-distribution,
//   RED:kv-bridge-low-confidence, RED:kv-bridge-rights-denied.
//
// This is classical numerical linear algebra on the CPU. There is no quantum
// algorithm, no quantum speedup claim, and no physical-spacetime claim.
//
// Dependencies: C++17 standard library only (no llama/ggml headers).
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvb {

// -----------------------------------------------------------------------------
// Status / reasons
// -----------------------------------------------------------------------------

enum class KvBridgeStatus : int32_t {
    Ok = 0,
    InvalidArgument = -1,
    NonFiniteInput = -2,
    EmptyInput = -3,
    Degenerate = -4,
    DimensionTooLarge = -5,
    InsufficientPairs = -6,
    NotCalibrated = -7,
    LowConfidence = -8,
    OutOfDistribution = -9,
    TamperDetected = -10,
    RightsDenied = -11,
    AuthorityDenied = -12,
    IsolationDenied = -13,
    SessionDenied = -14,
    ShapeMismatch = -15,
    RankInvalid = -16,
    ScaleInvalid = -17,
    SerializationError = -18,
    Truncated = -19,
    ForkDenied = -20,
};

// Stable reason string such as "OK" or "NODATA:kv-bridge-not-calibrated".
const char * kv_bridge_status_reason(KvBridgeStatus status);

// Execution-class tag. Always the classical CPU tag for this module.
const char * kv_bridge_execution_class();

// Hard caps. They bound memory and worst-case work; they are not model values.
constexpr uint32_t kKvBridgeMaxWidth = 128;
constexpr uint32_t kKvBridgeMaxPairs = 16384;
constexpr uint32_t kKvBridgeMaxLayers = 256;
constexpr uint64_t kKvBridgeMaxMapElements =
        static_cast<uint64_t>(kKvBridgeMaxWidth) * kKvBridgeMaxWidth;

// -----------------------------------------------------------------------------
// Geometry and adapter configuration
// -----------------------------------------------------------------------------

enum class KvAdapterMethod : uint32_t {
    Ridge = 0,
    LowRankProcrustes = 1,
    Linear = 2,
};

// Stable lowercase method name ("ridge", "low-rank-procrustes", "linear").
const char * kv_adapter_method_name(KvAdapterMethod method);

struct KvGeometry {
    uint32_t n_layers = 1;
    uint32_t n_heads = 2;
    uint32_t head_dim = 8;
    double rotary_base = 10000.0;
    uint32_t rotary_dim = 0; // 0 -> head_dim
    uint32_t gqa_group = 1;
};

// Width of one token's flattened head vector (n_heads * head_dim).
uint32_t kv_geometry_width(const KvGeometry & geometry);
// Number of coordinates rotated by RoPE (rotary_dim == 0 means head_dim).
uint32_t kv_geometry_rotary_dim(const KvGeometry & geometry);

struct KvBridgeSpec {
    KvGeometry src;
    KvGeometry tgt;
};

struct KvAdapterConfig {
    KvAdapterMethod method = KvAdapterMethod::Ridge;
    double ridge_lambda = 1e-3;
    uint32_t max_rank = 16;
    uint32_t min_pairs = 8;
    double rank_tolerance = 1e-8;
    double min_retained_energy = 0.90; // LowRankProcrustes spectral floor
    double ood_sigma = 3.0;
    double min_scale_ratio = 1e-6;
    double max_scale_ratio = 1e6;
    uint32_t max_jacobi_sweeps = 60;
    bool rotary_align = false;
};

// -----------------------------------------------------------------------------
// Model / training
// -----------------------------------------------------------------------------

// Per-channel adapter: map is tgt_width x src_width row-major, applied as
//   y = map * (x - src_mean) + tgt_mean
struct KvChannelAdapter {
    KvBridgeStatus fit_status = KvBridgeStatus::NotCalibrated;
    bool calibrated = false;

    uint32_t src_width = 0;
    uint32_t tgt_width = 0;
    uint32_t rank = 0;
    uint32_t pairs = 0;

    double ridge_lambda = 0.0;
    double residual_rel_rms = 0.0;
    double residual_rel_std = 0.0;
    double alignment_energy = 0.0;
    double scale_ratio = 0.0;
    double output_rms = 0.0;
    double train_maha_mean = 0.0;
    double train_maha_std = 0.0;
    double ood_maha_threshold = 0.0;

    std::vector<double> src_mean;        // src_width
    std::vector<double> tgt_mean;        // tgt_width
    std::vector<double> src_var;         // src_width (floored variance)
    std::vector<double> map;             // tgt_width * src_width
    std::vector<double> singular_values; // rank, descending

    std::string dataset_sha; // 64 hex chars over paired input bytes
    std::string params_sha;  // 64 hex chars over canonical adapter JSON
};

struct KvLayerAdapter {
    KvChannelAdapter k;
    KvChannelAdapter v;
};

struct KvBridgeModel {
    KvBridgeSpec spec;
    KvAdapterConfig config;
    KvBridgeStatus fit_status = KvBridgeStatus::NotCalibrated;
    bool calibrated = false;
    bool rotary_aligned = false;
    std::vector<KvLayerAdapter> layers;
    std::string dataset_sha; // 64 hex chars over all layer datasets
    std::string params_sha;  // 64 hex chars over canonical model JSON
};

// Paired samples for one layer. Arrays are n_pairs * width row-major. For K,
// positions are optional and default to pair index 0..n_pairs-1 when empty.
struct KvPairedLayer {
    uint32_t n_pairs = 0;
    std::vector<float> src_k;
    std::vector<float> src_v;
    std::vector<float> tgt_k;
    std::vector<float> tgt_v;
    std::vector<uint32_t> positions;
};

// Fits a bridge over all layers. On any failure `out` is reset to an
// uncalibrated model whose fit_status records the typed error.
KvBridgeStatus fit_kv_bridge(
        const KvBridgeSpec & spec,
        const KvAdapterConfig & config,
        const std::vector<KvPairedLayer> & layers,
        KvBridgeModel & out);

// Recomputes canonical SHA-256 values and validates shapes, finiteness, rank,
// scale, variance floor and parameter hashes. Returns TamperDetected on any
// parameter SHA mismatch, ShapeMismatch/RankInvalid/ScaleInvalid on schema
// violations, NotCalibrated for an unfit model.
KvBridgeStatus verify_kv_bridge_model(const KvBridgeModel & model);

// -----------------------------------------------------------------------------
// Rotary helper + read-only mapping / confidence
// -----------------------------------------------------------------------------

// In-place RoPE rotation over flattened heads. inverse=true de-rotates (the
// angle is negated). Only the first rotary_dim coordinates of each head are
// rotated in (2i, 2i+1) pairs; a trailing odd coordinate is left untouched.
void kv_apply_rotary(
        float * vec,
        uint32_t n_heads,
        uint32_t head_dim,
        uint32_t rotary_dim,
        double rotary_base,
        uint32_t position,
        bool inverse);

enum class KvChannel : uint32_t {
    Key = 0,
    Value = 1,
};

struct KvTransferConfidence {
    KvBridgeStatus status = KvBridgeStatus::NotCalibrated;
    bool in_distribution = false;
    double mahalanobis = 0.0;
    double ood_threshold = 0.0;
    double confidence = 0.0; // [0, 1]
    double expected_rel_residual = 0.0;
};

// Estimates OOD distance and confidence for one source token vector. If the
// model is rotary-aligned the key is de-rotated with `position` first. OOD is
// not an error here: status is Ok with in_distribution == false. A tampered
// or unfit model is a typed error.
KvBridgeStatus estimate_kv_confidence(
        const KvBridgeModel & model,
        uint32_t layer,
        KvChannel channel,
        const float * src,
        uint32_t src_width,
        uint32_t position,
        KvTransferConfidence & out);

// Read-only vector map. Never mutates the model. Applies optional rotary
// de-alignment/re-alignment on keys. On failure `out` is cleared.
KvBridgeStatus map_kv_vector(
        const KvBridgeModel & model,
        uint32_t layer,
        KvChannel channel,
        const float * src,
        uint32_t src_width,
        uint32_t position,
        std::vector<float> & out,
        KvTransferConfidence * confidence = nullptr);

// -----------------------------------------------------------------------------
// Gated transfer: rights / isolation / session / authority / confidence / OOD
// -----------------------------------------------------------------------------

constexpr uint32_t kKvAuthorityObserver = 1;
constexpr uint32_t kKvAuthorityOperator = 2;
constexpr uint32_t kKvAuthorityAuthority = 3;

struct KvTransferRights {
    bool read_source_kv = false;
    bool write_target_kv = false;
    bool graft_target = false;
    bool fork_session = false;
};

struct KvTransferAuthority {
    uint32_t level = 0;
    bool signed_command = false;
};

struct KvIsolationTag {
    std::string session_id;
    std::string isolation_domain;
    std::string model_id;
    bool quarantined = false;
};

enum class KvTransferMode : uint32_t {
    Translate = 0,
    Graft = 1,
    Fork = 2,
};

enum class KvFallbackAction : uint32_t {
    None = 0,
    RecomputeTargetKv = 1,
    TranslateText = 2,
};

const char * kv_transfer_mode_name(KvTransferMode mode);
const char * kv_fallback_action_name(KvFallbackAction action);

struct KvTransferPolicy {
    double min_confidence = 0.75;
    bool allow_out_of_distribution = false;
    bool require_signed_command = true;
    bool allow_cross_session = false;
    bool allow_cross_isolation = false;
    uint32_t min_authority = kKvAuthorityOperator;
    KvFallbackAction fallback_on_reject = KvFallbackAction::RecomputeTargetKv;
};

struct KvProvenance {
    KvTransferMode mode = KvTransferMode::Translate;
    bool grafted = false;
    bool forked = false;
    bool fallback = false;
    KvFallbackAction fallback_action = KvFallbackAction::None;
    uint32_t layer = 0;
    uint32_t n_tokens = 0;
    uint32_t position_start = 0;
    std::string source_session;
    std::string target_session;
    std::string source_isolation_domain;
    std::string target_isolation_domain;
    std::string source_model_id;
    std::string target_model_id;
    std::string model_params_sha;
    std::string input_sha;
    std::string output_sha;
    std::string receipt_sha;
};

struct KvTransferRequest {
    uint32_t layer = 0;
    uint32_t n_tokens = 0;
    std::vector<float> src_k; // n_tokens * src_width
    std::vector<float> src_v; // n_tokens * src_width
    std::vector<uint32_t> positions; // optional; empty -> 0..n_tokens-1
    KvTransferMode mode = KvTransferMode::Translate;
    KvTransferRights rights;
    KvTransferAuthority authority;
    KvIsolationTag source;
    KvIsolationTag target;
    KvTransferPolicy policy;
};

struct KvTransferResult {
    KvBridgeStatus status = KvBridgeStatus::NotCalibrated;
    bool applied = false;
    KvFallbackAction fallback = KvFallbackAction::None;
    std::string reason;
    uint32_t layer = 0;
    uint32_t n_tokens = 0;
    uint32_t tgt_width = 0;
    uint32_t in_distribution_tokens = 0;
    uint32_t rejected_tokens = 0;
    double min_confidence = 0.0;
    double mean_confidence = 0.0;
    std::vector<float> mapped_k; // n_tokens * tgt_width when applied
    std::vector<float> mapped_v;
    std::vector<double> token_confidence; // per-token min(K, V) confidence
    KvProvenance provenance;
};

// Gate order: model integrity -> rights -> isolation -> session -> authority
// -> request shape/finiteness -> per-token confidence/OOD. On rejection
// mapped buffers are empty, result.status is typed, and result.fallback is
// policy.fallback_on_reject for OOD/low-confidence outcomes.
KvBridgeStatus transfer_kv_block(
        const KvBridgeModel & model,
        const KvTransferRequest & req,
        KvTransferResult & out);

// -----------------------------------------------------------------------------
// Matched controls (synthetic evaluation helper)
// -----------------------------------------------------------------------------

// Metrics on held-out paired samples against:
//   bridge           - the fitted adapter (with rotary alignment if enabled)
//   no_transfer      - naive truncate/pad of raw source to target width
//   random_control   - deterministic random matrix with matched Frobenius norm
//   recompute_oracle - ground-truth target KV (0 error ceiling / fallback ref)
// Attention proxy: fixed queries = true target K, full softmax self-attention
// over the held-out token set, per target head; compares relative RMS output
// error of the attention-weighted V.
struct KvControlMetrics {
    KvBridgeStatus status = KvBridgeStatus::Ok;
    uint32_t n_samples = 0;
    double bridge_rel_error = 0.0;
    double bridge_k_rel_error = 0.0;
    double bridge_v_rel_error = 0.0;
    double no_transfer_rel_error = 0.0;
    double no_transfer_k_rel_error = 0.0;
    double no_transfer_v_rel_error = 0.0;
    double random_control_rel_error = 0.0;
    double random_control_k_rel_error = 0.0;
    double random_control_v_rel_error = 0.0;
    double recompute_oracle_rel_error = 0.0;
    double bridge_attention_error = 0.0;
    double no_transfer_attention_error = 0.0;
    double random_attention_error = 0.0;
    double recompute_oracle_attention_error = 0.0;
};

KvBridgeStatus evaluate_kv_bridge_controls(
        const KvBridgeModel & model,
        uint32_t layer,
        const KvPairedLayer & heldout,
        KvControlMetrics & out);

// -----------------------------------------------------------------------------
// Canonical JSON / SHA / receipts / wire serialization
// -----------------------------------------------------------------------------

// SHA-256 as lowercase hex. Deterministic, dependency-free.
std::string kv_bridge_sha256_hex(const void * data, size_t len);

// Canonical one-line JSON of model parameters; excludes `params_sha` itself
// and is the SHA-256 preimage.
std::string kv_bridge_params_canonical_json(const KvBridgeModel & model);
// SHA-256 of kv_bridge_params_canonical_json(model), lowercase hex.
std::string kv_bridge_params_sha256(const KvBridgeModel & model);

struct KvBridgeReceipt {
    KvBridgeStatus status = KvBridgeStatus::NotCalibrated;
    bool applied = false;
    KvFallbackAction fallback = KvFallbackAction::None;
    std::string status_reason;
    uint32_t layer = 0;
    uint32_t n_tokens = 0;
    uint32_t in_distribution_tokens = 0;
    uint32_t rejected_tokens = 0;
    double min_confidence = 0.0;
    double mean_confidence = 0.0;
    bool grafted = false;
    bool forked = false;
    std::string source_session;
    std::string target_session;
    std::string source_model_id;
    std::string target_model_id;
    std::string model_params_sha;
    std::string input_sha;
    std::string output_sha;
    std::string receipt_sha;
};

// Builds a receipt from a transfer result and computes receipt_sha. Returns
// result.status (receipt is still populated on a rejected transfer).
KvBridgeStatus emit_kv_bridge_receipt(
        const KvTransferResult & result,
        KvBridgeReceipt & out);

// Canonical receipt JSON preimage without `receipt_sha`.
std::string kv_bridge_receipt_preimage_json(const KvBridgeReceipt & receipt);
// Canonical receipt JSON including `receipt_sha`.
std::string kv_bridge_receipt_canonical_json(const KvBridgeReceipt & receipt);

// Deterministic little-endian wire envelope:
//   [ 0.. 4) magic "KVB1"
//   [ 4.. 8) version u32 = 1
//   [ 8..16) payload_len u64
//   [16..48) wire_sha256 = SHA-256(header[0..16) || payload)
//   [48..  ) payload (canonical binary of model parameters)
KvBridgeStatus serialize_kv_bridge(
        const KvBridgeModel & model,
        std::vector<uint8_t> & wire);

KvBridgeStatus deserialize_kv_bridge(
        const uint8_t * wire,
        size_t wire_len,
        KvBridgeModel & out);

} // namespace kvb
} // namespace cyber_llama
