#pragma once

// -----------------------------------------------------------------------------
// Cross-model embedding bridge / LATENT-BUS (Plan 39, R58 bridge note).
//
// A clean-room, deterministic CPU prototype of a read/write split between two
// frozen embedding spaces:
//
//   READ  - a read-only latent probe projects a source embedding into a target
//           space. It never mutates model state or the bridge parameters.
//   WRITE - a gated write-back channel is the only path that may copy a
//           projected latent into caller-owned target storage. It requires
//           explicit rights, an authority level, a signed command when the
//           policy asks for one, an in-distribution sample and a confidence
//           above the policy floor.
//
// Alignment is fitted from paired embeddings with one of three classical
// estimators:
//   Ridge       - regularized least squares  W = (Cxx + lambda I)^-1 Cxy
//   Procrustes  - rank-r orthogonal map from the SVD of the cross-covariance
//   CcaLike     - Procrustes on whitened coordinates (regularized CCA geometry)
//
// Every fit reports a residual-based quality, an OOD (Mahalanobis) summary and
// a canonical parameter SHA-256. There is no fabricated mapping: an unfit or
// failed model is not calibrated and every consumer returns a typed status.
//
// Typed outcomes follow the harness vocabulary:
//   NODATA:bridge-not-calibrated, NODATA:insufficient-pairs, NODATA:* guards
//   RED:bridge-tamper, RED:bridge-low-confidence, RED:bridge-out-of-distribution,
//   RED:bridge-rights-denied, RED:bridge-authority-denied
//
// This is classical numerical linear algebra on CPU. There is no quantum
// algorithm, no quantum speedup claim, and no physical spacetime claim.
//
// Dependencies: C++17 standard library only (no llama/ggml headers).
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace bridge {

// -----------------------------------------------------------------------------
// Status / reasons
// -----------------------------------------------------------------------------

// Fail-closed status. Negative values are errors; BridgeStatus::Ok is 0.
enum class BridgeStatus : int32_t {
    Ok                = 0,
    InvalidArgument   = -1, // null pointer, bad config, shape mismatch, cap
    NonFiniteInput    = -2, // NaN/Inf in an input array or fitted parameter
    EmptyInput        = -3, // zero pairs, zero dimensions
    Degenerate        = -4, // rank 0, singular system, eigensolver failure
    DimensionTooLarge = -5, // exceeds a documented hard cap
    InsufficientPairs = -6, // fewer pairs than the configured minimum
    NotCalibrated     = -7, // no successful fit; nothing may be mapped
    LowConfidence     = -8, // confidence below the write policy floor
    OutOfDistribution = -9, // source sample outside the fitted support
    TamperDetected    = -10, // stored parameter SHA does not match contents
    RightsDenied      = -11, // missing read/write right
    AuthorityDenied   = -12, // authority level or signed command missing
    Disabled          = -13, // opt-in seam not enabled (NODATA:bridge-wiring-disabled)
};

// Stable human-readable reason, e.g. "OK" or "NODATA:bridge-not-calibrated".
const char * bridge_status_reason(BridgeStatus status);

// Execution-class tag. Always the classical CPU tag for this module.
const char * bridge_execution_class();

// Hard caps. They bound memory and worst-case work; they are not model values.
constexpr uint32_t kMaxBridgeDim      = 512;    // source or target width
constexpr uint32_t kMaxBridgePairs    = 65536;  // paired samples
constexpr uint64_t kMaxBridgeElements = 16ull * 1024ull * 1024ull; // n*d or d*d

// -----------------------------------------------------------------------------
// Alignment model
// -----------------------------------------------------------------------------

enum class AlignmentMethod : uint32_t {
    Ridge      = 0,
    Procrustes = 1,
    CcaLike    = 2,
};

// Stable lowercase method name ("ridge", "procrustes", "cca-like").
const char * alignment_method_name(AlignmentMethod method);

struct AlignmentConfig {
    AlignmentMethod method          = AlignmentMethod::Ridge;
    double          ridge_lambda    = 1e-3; // > 0 for CcaLike; >= 0 otherwise
    uint32_t        max_rank        = 16;   // spectral truncation cap
    uint32_t        min_pairs       = 8;    // below this: InsufficientPairs
    double          rank_tolerance  = 1e-8; // relative singular-value floor
    double          min_retained_energy = 0.99; // spectral energy floor; 0 disables
    uint32_t        max_jacobi_sweeps = 60;
};

// A fitted linear bridge  y_hat = map * (x - src_mean) + bias.
// `map` is tgt_dim x src_dim row-major; `bias` is length tgt_dim.
// `calibrated == false` means nothing may be mapped through this model.
struct AlignmentModel {
    AlignmentMethod method      = AlignmentMethod::Ridge;
    BridgeStatus    fit_status  = BridgeStatus::NotCalibrated;
    bool            calibrated  = false;

    uint32_t src_dim = 0;
    uint32_t tgt_dim = 0;
    uint32_t rank    = 0;
    uint32_t pairs   = 0;
    uint32_t jacobi_sweeps = 0;

    double ridge_lambda          = 0.0;
    double residual_rel_rms      = 0.0; // sqrt(mean ||y_hat-y||^2 / ||y||^2)
    double residual_rel_std      = 0.0;
    double alignment_energy      = 0.0; // held-out-free R^2 on the paired fit
    double mean_canonical_corr   = 0.0; // CcaLike only, 0 otherwise
    double train_maha_mean       = 0.0;
    double train_maha_std        = 0.0;
    double ood_maha_threshold    = 0.0;

    std::vector<double> src_mean;        // src_dim
    std::vector<double> tgt_mean;        // tgt_dim
    std::vector<double> src_var;         // src_dim, diagonal variance (floored)
    std::vector<double> map;             // tgt_dim * src_dim
    std::vector<double> bias;            // tgt_dim
    std::vector<double> singular_values; // rank, descending

    std::string data_fingerprint; // 64 hex chars over the paired input bytes
    std::string params_sha;      // 64 hex chars over the canonical params JSON
};

// Fits the bridge. On any failure `out` is reset to an uncalibrated model whose
// fit_status records the typed error, and no partial mapping is retained.
//
// Guards: null/empty/shape -> InvalidArgument/EmptyInput; NaN/Inf ->
// NonFiniteInput; oversize -> DimensionTooLarge; fewer than cfg.min_pairs ->
// InsufficientPairs; singular covariance or eigensolver failure -> Degenerate.
BridgeStatus fit_alignment(
        const float * src,
        const float * tgt,
        uint32_t      n_pairs,
        uint32_t      src_dim,
        uint32_t      tgt_dim,
        const AlignmentConfig & cfg,
        AlignmentModel & out);

// Recomputes the canonical parameter SHA and checks shapes/finiteness.
// Returns NotCalibrated for an unfit model, TamperDetected on a SHA mismatch,
// InvalidArgument on a shape mismatch and NonFiniteInput on a bad parameter.
BridgeStatus verify_alignment_model(const AlignmentModel & model);

// -----------------------------------------------------------------------------
// Read side: confidence + read-only probe
// -----------------------------------------------------------------------------

struct BridgeConfidence {
    BridgeStatus status           = BridgeStatus::NotCalibrated;
    bool         in_distribution  = false;
    double       mahalanobis      = 0.0; // mean squared z-score over source dims
    double       ood_threshold    = 0.0;
    double       expected_rel_residual = 0.0;
    double       confidence       = 0.0; // [0, 1]
};

// Estimates OOD distance and confidence for one source embedding. An OOD
// sample is not an error here: status is Ok with in_distribution == false, so
// the write gate can decide. A tampered or unfit model is a typed error.
BridgeStatus estimate_confidence(
        const AlignmentModel & model,
        const float * src,
        uint32_t      src_dim,
        BridgeConfidence & out);

// Read-only projection. Never mutates `model`. On failure `out` is cleared.
BridgeStatus map_latent(
        const AlignmentModel & model,
        const float * src,
        uint32_t      src_dim,
        std::vector<float> & out,
        BridgeConfidence * confidence = nullptr);

// Read-only latent probe interface. Holds a const model pointer plus the
// integrity status observed at construction.
class LatentProbe {
public:
    explicit LatentProbe(const AlignmentModel & model);

    // Integrity status at construction (Ok, NotCalibrated or TamperDetected).
    BridgeStatus status() const { return status_; }

    // Re-checks integrity, then maps. Never mutates the model.
    BridgeStatus read(
            const float * src,
            uint32_t src_dim,
            std::vector<float> & out,
            BridgeConfidence * confidence = nullptr) const;

private:
    const AlignmentModel * model_;
    BridgeStatus           status_;
};

// -----------------------------------------------------------------------------
// Write side: rights / authority / confidence gates
// -----------------------------------------------------------------------------

struct WriteBackRights {
    bool read_latent   = false;
    bool write_latent  = false;
    bool write_verified = false;
};

// Authority levels. Higher levels include the lower ones.
constexpr uint32_t kBridgeAuthorityObserver  = 1;
constexpr uint32_t kBridgeAuthorityOperator  = 2;
constexpr uint32_t kBridgeAuthorityAuthority = 3;

struct WriteBackAuthority {
    uint32_t level          = 0; // 0 none, 1 observer, 2 operator, 3 authority
    bool     signed_command = false;
};

struct WriteBackPolicy {
    double min_confidence          = 0.75;
    bool   allow_out_of_distribution = false;
    bool   require_signed_command  = true;
    bool   require_verified_write  = false;
};

// Gate bits set in WriteBackDecision::gate_mask when the gate passed.
enum : uint32_t {
    kGateModelVerified  = 1u << 0,
    kGateCalibrated     = 1u << 1,
    kGateRightsRead     = 1u << 2,
    kGateRightsWrite    = 1u << 3,
    kGateRightsVerified = 1u << 4,
    kGateAuthority      = 1u << 5,
    kGateSignedCommand  = 1u << 6,
    kGateConfidence     = 1u << 7,
    kGateInDistribution = 1u << 8,
    kGateTargetCapacity = 1u << 9,
};

struct WriteBackDecision {
    bool         allowed        = false;
    BridgeStatus status         = BridgeStatus::NotCalibrated;
    double       confidence     = 0.0;
    bool         in_distribution = false;
    uint32_t     gate_mask      = 0;
    std::string  reason;
};

// The only path that writes a projected latent into caller storage.
//
// Order: model integrity -> calibration -> read right -> write right ->
// optional verified-write right -> authority level -> signed command ->
// confidence/OOD -> target capacity. On any failure `target_out` is untouched
// and decision.status carries the typed reason.
BridgeStatus gated_write_back(
        const AlignmentModel & model,
        const float * src,
        uint32_t      src_dim,
        const WriteBackRights & rights,
        const WriteBackAuthority & authority,
        const WriteBackPolicy & policy,
        float * target_out,
        uint32_t target_capacity,
        WriteBackDecision & decision);

// -----------------------------------------------------------------------------
// Canonical JSON / receipts
// -----------------------------------------------------------------------------

// SHA-256 as lowercase hex. Deterministic, dependency-free.
std::string bridge_sha256_hex(const void * data, size_t len);

// Canonical one-line JSON of the model parameters. It deliberately excludes
// `params_sha` itself: this string is the SHA-256 preimage.
std::string bridge_params_canonical_json(const AlignmentModel & model);

// SHA-256 of bridge_params_canonical_json(model), lowercase hex.
std::string bridge_params_sha256(const AlignmentModel & model);

struct BridgeReceipt {
    BridgeStatus status          = BridgeStatus::NotCalibrated;
    bool         write_allowed   = false;
    bool         calibrated      = false;
    bool         in_distribution = false;
    double       confidence      = 0.0;
    uint32_t     gate_mask       = 0;
    std::string  gate_reason;
    std::string  params_sha;
    std::string  receipt_sha; // SHA-256 of the canonical receipt JSON preimage
};

// Builds a receipt for a write decision. `receipt_sha` is the SHA-256 of the
// canonical JSON without the receipt_sha field. Returns decision.status.
BridgeStatus emit_bridge_receipt(
        const AlignmentModel & model,
        const WriteBackDecision & decision,
        BridgeReceipt & out);

// Canonical one-line receipt JSON including `receipt_sha`.
std::string bridge_receipt_canonical_json(const BridgeReceipt & receipt);

// -----------------------------------------------------------------------------
// Opt-in boosted alignment ensemble (N3b wiring of N3 H2 winning bridge)
// -----------------------------------------------------------------------------
//
// Iterative residual boosting: fit a base model with fit_alignment(), then for
// each round fit a new model to the float-rounded residual (target - current
// ensemble prediction) of the training pairs and append it if it fits and
// verifies. Prediction sums every component's double-precision map in order
// (the same arithmetic as the frozen N3 matched-control driver), then may cast
// to float for the production convenience overload.
//
// OPT-IN and fail-closed: boost_cfg.enabled == false (the default) returns
// BridgeStatus::Disabled ("NODATA:bridge-wiring-disabled") with `out` reset and
// no fit work performed. Existing fit_alignment()/map_latent() behavior is
// unchanged. A residual round whose fit/verify fails terminates boosting and
// retains the already-verified components (rounds_completed records actual
// rounds); base fit failure returns that typed status.
constexpr uint32_t kMaxBridgeBoostRounds = 64;

struct AlignmentBoostConfig {
    bool     enabled    = false; // opt-in; false => Disabled
    uint32_t max_rounds = 8;     // residual refit rounds [0..kMaxBridgeBoostRounds]
};

struct AlignmentEnsemble {
    AlignmentBoostConfig boost{};
    BridgeStatus fit_status      = BridgeStatus::Disabled;
    bool         enabled         = false;
    bool         calibrated      = false;
    uint32_t     src_dim         = 0;
    uint32_t     tgt_dim         = 0;
    uint32_t     rounds_requested = 0;
    uint32_t     rounds_completed = 0;
    double       train_residual_rel_rms = 0.0; // final ensemble train residual (RMS)
    std::vector<AlignmentModel> models;        // models[0] base, then boosters
    std::string  ensemble_sha;                 // 64 hex over canonical ensemble JSON
};

// Fits the opt-in ensemble. When enabled and max_rounds == 0 this is exactly
// the one-shot base fit wrapped in an ensemble (matched one-shot control).
BridgeStatus fit_alignment_boosted(
        const float * src,
        const float * tgt,
        uint32_t      n_pairs,
        uint32_t      src_dim,
        uint32_t      tgt_dim,
        const AlignmentConfig & cfg,
        const AlignmentBoostConfig & boost_cfg,
        AlignmentEnsemble & out);

// Canonical one-line JSON of the ensemble (excluding `ensemble_sha`): the SHA
// preimage. Includes boost config, dimensions/rounds, residual, and each
// component's canonical params JSON.
std::string ensemble_params_canonical_json(const AlignmentEnsemble & ensemble);

// SHA-256 of ensemble_params_canonical_json(ensemble), lowercase hex.
std::string ensemble_sha256(const AlignmentEnsemble & ensemble);

// Re-verifies every component model (shape/finiteness/params SHA) and the
// canonical ensemble SHA. Returns Disabled if boost opt-in is off, NotCalibrated
// if unfit, TamperDetected on any mismatch, or the propagated typed error.
BridgeStatus verify_alignment_ensemble(const AlignmentEnsemble & ensemble);

// Read-only ensemble projection. Confidence/OOD summary comes from the base
// component (models[0]); the projected value is the sum of all components.
// `_f64` returns the exact double-precision ensemble output (N3 arithmetic);
// the default overload rounds the final result to float32.
BridgeStatus map_latent_ensemble(
        const AlignmentEnsemble & ensemble,
        const float * src,
        uint32_t      src_dim,
        std::vector<float> & out,
        BridgeConfidence * confidence = nullptr);

BridgeStatus map_latent_ensemble_f64(
        const AlignmentEnsemble & ensemble,
        const float * src,
        uint32_t      src_dim,
        std::vector<double> & out,
        BridgeConfidence * confidence = nullptr);

} // namespace bridge
} // namespace cyber_llama
