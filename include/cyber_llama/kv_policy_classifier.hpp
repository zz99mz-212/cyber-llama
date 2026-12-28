#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic learned KV-codec/policy classifier prototype (R234).
//
// This is a purely CLASSICAL CPU, C++17-standard-library-only prototype. No
// quantum algorithm, quantum speedup, hardware claim or real-model quality
// claim is made. Synthetic fixtures are explicitly labelled SYNTHETIC.
//
// What it does
//   - Models a KV block/layer/head by a 7-D feature vector:
//       effective rank, energy spectrum concentration, outlier ratio, entropy,
//       head sharing, attention sensitivity, raw block bytes.
//   - Candidate actions cover:
//       lossless, quantisation at 2/3/4/6/8 bits, spectral low-rank, tensor
//       train, head sharing, dictionary, error-feedback, and composed.
//   - Trains from experiment records (features -> action -> measured relative
//     error and encoded bytes). The deterministic model is:
//       * per-action ridge-linear regressors for relative error and byte ratio
//         on a fixed 36-term quadratic feature basis;
//       * a multinomial logistic (softmax) action classifier with optional
//         inverse-frequency class weights and holdout temperature calibration;
//       * deterministic stratified train/holdout split, per-action conservative
//         error calibration, confidence and standardized OOD rejection.
//   - Decisions enforce a hard relative-error budget: only actions whose
//     calibrated predicted error fits the budget are eligible, the smallest
//     predicted encoded size wins, and lossless is the fail-closed fallback.
//   - Canonical line-oriented model serialization with length guard, FNV-1a 64
//     checksum and self-contained FIPS 180-4 SHA-256; tamper/guards fail closed.
//   - Canonical JSON decision receipt + SHA-256 digest.
//   - Evaluation helpers compare a learned policy with an oracle upper bound
//     and budget-safe fixed / heuristic controls on the same synthetic samples.
//
// Typed outcomes
//   "OK" | "OK:fallback-..." | "NODATA:<reason>" | "RED:<reason>"
//
// Integration seams (not modified here)
//   - kv_compression_tuner: use tensor/head/rank/bytes features to select an
//     action, map action config to KvCompressionConfig, feed measured telemetry
//     back as KvPolicyRecord trials.
//   - kv_codec_registry: map action names/configs to registered codec ids,
//     enforce registry round-trip before executing the selected action.
//   - kv_engine / long_horizon_kv / mps_kv / server: collect per-block/layer/
//     head features at capture time, apply the selected lossless/compressed
//     codec, and record receipts/telemetry. Never call llama_memory_seq_rm().
//
// Dependencies: C++17 standard library only.
// -----------------------------------------------------------------------------

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvpolicy {

constexpr uint32_t kKvPolicySchemaVersion = 1u;
constexpr size_t kKvPolicyFeatureCount = 7u;
constexpr size_t kKvPolicyActionCount = 12u;
constexpr size_t kKvPolicyBasisDim = 36u;

const char * kv_policy_execution_class() noexcept;
const char * kv_policy_scope_note() noexcept;

// -----------------------------------------------------------------------------
// Self-contained hashing helpers (clean-room)
// -----------------------------------------------------------------------------

void sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]);
std::string hex_digest(const uint8_t digest[32]);
std::string sha256_hex(const std::string & bytes);
uint64_t fnv1a64(const void * data, size_t len);
std::string fnv1a64_hex(const std::string & bytes);

// -----------------------------------------------------------------------------
// Typed fail-closed status
// -----------------------------------------------------------------------------

enum class KvPolicyStatus : int32_t {
    Ok = 0,
    FallbackLossless = 1,       // OK:fallback-lossless
    FallbackOod = 2,            // OK:fallback-ood
    FallbackLowConfidence = 3,  // OK:fallback-low-confidence
    FallbackNoFeasible = 4,     // OK:fallback-no-feasible

    NoDataInsufficient = -1,    // NODATA:insufficient-records
    NoDataClassSamples = -2,    // NODATA:insufficient-class-samples
    NoDataHoldout = -3,         // NODATA:insufficient-holdout
    NoDataMalformedRecord = -4, // NODATA:malformed-record
    NoDataNonFinite = -5,       // NODATA:non-finite
    NoDataInvalidFeature = -6,  // NODATA:invalid-feature
    NoDataInvalidBudget = -7,   // NODATA:invalid-budget
    NoDataInvalidConfig = -8,   // NODATA:invalid-config
    NoDataEmptyModel = -9,      // NODATA:empty-model
    NoDataMalformedModel = -10, // NODATA:malformed-model

    RedInvalidModel = -11,      // RED:invalid-model
    RedChecksumMismatch = -12,  // RED:checksum-mismatch
    RedShaMismatch = -13,       // RED:sha-mismatch
    RedUnsupportedVersion = -14,// RED:unsupported-version
    RedModelTooLarge = -15,     // RED:model-too-large
    RedTooManyRecords = -16,    // RED:too-many-records
    RedMalformedEnvelope = -17, // RED:malformed-envelope
    RedSerialization = -18,     // RED:serialization-failed
};

const char * kv_policy_status_reason(KvPolicyStatus status) noexcept;
bool kv_policy_status_usable(KvPolicyStatus status) noexcept;
bool kv_policy_status_is_nodata(KvPolicyStatus status) noexcept;
bool kv_policy_status_is_red(KvPolicyStatus status) noexcept;

// -----------------------------------------------------------------------------
// Candidate actions
// -----------------------------------------------------------------------------

enum class KvPolicyActionId : uint8_t {
    Lossless = 0,
    Quant2 = 1,
    Quant3 = 2,
    Quant4 = 3,
    Quant6 = 4,
    Quant8 = 5,
    SpectralLowRank = 6,
    TensorTrain = 7,
    HeadSharing = 8,
    Dictionary = 9,
    ErrorFeedback = 10,
    Composed = 11,
};

const char * kv_policy_action_name(KvPolicyActionId action) noexcept;
// Stable integration config string, e.g. "kind=quant;bits=4;feedback=0".
std::string kv_policy_action_config(KvPolicyActionId action);
uint8_t kv_policy_action_quant_bits(KvPolicyActionId action) noexcept;
uint8_t kv_policy_action_rank(KvPolicyActionId action) noexcept;
bool kv_policy_action_valid(KvPolicyActionId action) noexcept;
bool kv_policy_action_from_name(const std::string & name, KvPolicyActionId & out) noexcept;

// -----------------------------------------------------------------------------
// Feature vector and experiment records
// -----------------------------------------------------------------------------

struct KvPolicyFeatures {
    // All shape fields are finite and in [0, 1].
    double effective_rank = 0.0;        // rank energy fraction (low = compressible)
    double energy_concentration = 0.0;  // top spectral energy concentration
    double outlier_ratio = 0.0;         // fraction of outlier channels
    double entropy = 0.0;               // normalized spectral entropy
    double head_sharing = 0.0;          // cross-head redundancy
    double attention_sensitivity = 0.0; // attention sensitivity proxy
    uint64_t block_bytes = 0;           // raw KV block bytes, > 0
};

bool kv_policy_features_valid(const KvPolicyFeatures & features,
                              std::string * reason = nullptr) noexcept;

struct KvPolicyRecord {
    KvPolicyFeatures features;
    KvPolicyActionId action = KvPolicyActionId::Lossless;
    double measured_error = 0.0;  // relative reconstruction error [0, 1]
    uint64_t encoded_bytes = 0;   // measured encoded bytes, > 0
    double weight = 1.0;          // finite > 0 sample weight
};

bool kv_policy_record_valid(const KvPolicyRecord & record,
                            std::string * reason = nullptr) noexcept;

// -----------------------------------------------------------------------------
// Training configuration and model
// -----------------------------------------------------------------------------

struct KvPolicyTrainConfig {
    uint64_t split_seed = 0x52323334504F4C31ULL; // deterministic split offset
    double holdout_fraction = 0.25;              // [0.10, 0.50]
    uint32_t min_records = 24;
    uint32_t min_records_per_action = 4;
    uint32_t max_records = 20000;
    double ridge_lambda = 1e-5;                  // [0, 1]
    uint32_t classifier_iterations = 260;        // [1, 5000]
    double classifier_learning_rate = 0.20;      // (0, 1]
    double classifier_l2 = 1e-4;                 // [0, 1]
    bool class_weight_balanced = true;
    double calibration_safety = 1.02;            // [1, 2]
    double error_margin = 0.002;                 // [0, 0.1]
    double ood_z_threshold = 4.0;                // [1, 50]
};

bool kv_policy_train_config_valid(const KvPolicyTrainConfig & config,
                                  std::string * reason = nullptr) noexcept;

struct KvPolicyActionCalibration {
    bool observed = false;
    uint32_t train_records = 0;
    uint32_t holdout_records = 0;
    double error_scale = 1.0;
    double error_mae = 0.0;
    double error_rmse = 0.0;
    double bytes_ratio_mae = 0.0;
};

struct KvPolicyClassificationMetrics {
    uint32_t samples = 0;
    uint32_t correct = 0;
    double accuracy = 0.0;
    double balanced_accuracy = 0.0;
    double macro_precision = 0.0;
    double macro_recall = 0.0;
    double macro_f1 = 0.0;
    double log_loss = 0.0;
    double ece = 0.0;             // 10-bin expected calibration error
    double mean_confidence = 0.0;
    double temperature = 1.0;
    std::array<uint32_t, kKvPolicyActionCount> support{};
    std::array<uint32_t, kKvPolicyActionCount> predicted{};
    std::array<uint32_t, kKvPolicyActionCount> correct_per_action{};
    std::array<double, kKvPolicyActionCount> recall{};
    std::array<double, kKvPolicyActionCount> class_weight{};
};

struct KvPolicyModel {
    uint32_t schema_version = kKvPolicySchemaVersion;
    uint32_t feature_dim = static_cast<uint32_t>(kKvPolicyFeatureCount);
    uint32_t action_count = static_cast<uint32_t>(kKvPolicyActionCount);
    uint32_t basis_dim = static_cast<uint32_t>(kKvPolicyBasisDim);

    double holdout_fraction = 0.25;
    double calibration_safety = 1.02;
    double error_margin = 0.002;
    double ood_z_threshold = 4.0;
    bool class_weight_balanced = true;
    double classifier_temperature = 1.0;

    std::array<double, kKvPolicyFeatureCount> norm_mean{};
    std::array<double, kKvPolicyFeatureCount> norm_std{};
    std::array<uint32_t, kKvPolicyActionCount> train_counts{};
    std::array<uint32_t, kKvPolicyActionCount> holdout_counts{};
    std::array<uint8_t, kKvPolicyActionCount> observed{};
    std::array<double, kKvPolicyActionCount> error_scale{};

    // Row-major [action][basis].
    std::vector<double> reg_error;
    std::vector<double> reg_bytes;
    std::vector<double> clf_weights;

    std::array<KvPolicyActionCalibration, kKvPolicyActionCount> calibration{};
    KvPolicyClassificationMetrics clf_metrics{};
};

bool kv_policy_model_valid(const KvPolicyModel & model,
                           std::string * reason = nullptr) noexcept;

// Canonical model body SHA-256 ("sha256" is not part of the returned digest).
std::string kv_policy_model_sha256(const KvPolicyModel & model);

// Envelope: magic line, body_len, checksum (FNV-1a 64), sha256, then exact body.
KvPolicyStatus kv_policy_serialize_model(const KvPolicyModel & model,
                                         std::string & envelope,
                                         std::string * reason = nullptr);
KvPolicyStatus kv_policy_deserialize_model(const std::string & envelope,
                                           KvPolicyModel & model,
                                           std::string * reason = nullptr);
KvPolicyStatus kv_policy_verify_envelope(const std::string & envelope,
                                         std::string * digest = nullptr,
                                         std::string * reason = nullptr);

// -----------------------------------------------------------------------------
// Decisions, classification and receipts
// -----------------------------------------------------------------------------

struct KvPolicyDecisionConfig {
    double error_budget = 0.05; // hard maximum relative error [0, 1]
    double min_confidence = 0.0; // [0, 1]; below -> lossless fallback
    // Feasible actions are ranked by
    //   predicted_bytes + error_weight * predicted_error * block_bytes.
    // 0 reproduces pure minimum-bytes-under-budget (oracle-style objective).
    double error_weight = 4.0; // [0, 100]
};

bool kv_policy_decision_config_valid(const KvPolicyDecisionConfig & config,
                                     std::string * reason = nullptr) noexcept;

struct KvPolicyDecision {
    KvPolicyStatus status = KvPolicyStatus::NoDataInvalidFeature;
    std::string reason = "NODATA:invalid-feature";
    bool allowed = false;
    bool used_fallback = false;
    bool ood = false;

    KvPolicyActionId action = KvPolicyActionId::Lossless;
    std::string action_name;
    std::string action_config;

    double error_budget = 0.0;
    double predicted_error = 0.0;
    uint64_t predicted_bytes = 0;
    double confidence = 0.0;             // classifier max probability
    double selected_probability = 0.0;   // classifier probability of chosen action
    double max_abs_z = 0.0;

    std::string model_sha256;
    std::string canonical_json;
    std::string receipt_sha256;
};

struct KvPolicyClassification {
    KvPolicyStatus status = KvPolicyStatus::NoDataInvalidFeature;
    std::string reason = "NODATA:invalid-feature";
    KvPolicyActionId predicted_action = KvPolicyActionId::Lossless;
    double confidence = 0.0;
    double max_abs_z = 0.0;
    bool ood = false;
    std::array<double, kKvPolicyActionCount> probabilities{};
};

std::string kv_policy_decision_receipt_json(const KvPolicyDecision & decision);

// -----------------------------------------------------------------------------
// Learned classifier / policy engine
// -----------------------------------------------------------------------------

class KvPolicyClassifier {
public:
    KvPolicyClassifier();

    // Trains a fresh model. On failure the previously loaded model is cleared.
    KvPolicyStatus train(const std::vector<KvPolicyRecord> & records,
                         const KvPolicyTrainConfig & config = KvPolicyTrainConfig());

    // Loads a validated model (canonical body digest is recomputed).
    KvPolicyStatus load_model(const KvPolicyModel & model,
                              std::string * reason = nullptr);
    KvPolicyStatus load_serialized(const std::string & envelope,
                                   std::string * reason = nullptr);

    KvPolicyStatus serialize(std::string & envelope,
                             std::string * reason = nullptr) const;

    bool valid() const noexcept { return valid_; }
    const KvPolicyModel & model() const noexcept { return model_; }
    const std::string & model_sha256() const noexcept { return model_sha256_; }
    const KvPolicyClassificationMetrics & classification_metrics() const noexcept {
        return model_.clf_metrics;
    }
    const std::array<KvPolicyActionCalibration, kKvPolicyActionCount> &
    calibration() const noexcept {
        return model_.calibration;
    }

    // Classifies features into an action without enforcing an error budget.
    // Invalid features are NODATA; far-from-training features set ood.
    KvPolicyClassification classify(const KvPolicyFeatures & features) const;

    // Selects the smallest calibrated-error-feasible action that fits the hard
    // error budget; lossless is the fail-closed fallback for OOD, low
    // confidence, or when no compressed action is feasible.
    KvPolicyDecision decide(const KvPolicyFeatures & features,
                            const KvPolicyDecisionConfig & config) const;

private:
    bool valid_ = false;
    KvPolicyModel model_{};
    std::string model_sha256_;
};

// -----------------------------------------------------------------------------
// Synthetic / recorded response evaluation and controls
// -----------------------------------------------------------------------------

struct KvPolicySample {
    KvPolicyFeatures features;
    std::array<double, kKvPolicyActionCount> measured_error{};
    std::array<uint64_t, kKvPolicyActionCount> measured_bytes{};
};

bool kv_policy_sample_valid(const KvPolicySample & sample,
                            std::string * reason = nullptr) noexcept;

struct KvPolicyEvalMetrics {
    uint32_t samples = 0;
    uint32_t budget_violations = 0;
    uint32_t fallback_count = 0;
    uint32_t lossless_count = 0;
    double budget = 0.0;
    double avg_error = 0.0;
    double avg_compression_ratio = 0.0; // sum(raw) / sum(encoded)
    double avg_compressed_bytes = 0.0;
    double avg_confidence = 0.0;
    std::array<uint32_t, kKvPolicyActionCount> action_counts{};
};

struct KvPolicyEvalResult {
    KvPolicyStatus status = KvPolicyStatus::Ok;
    std::string reason = "OK";
    KvPolicyEvalMetrics metrics;
};

KvPolicyEvalResult kv_policy_evaluate_learned(
        const KvPolicyClassifier & classifier,
        const std::vector<KvPolicySample> & samples,
        const KvPolicyDecisionConfig & config);

// Oracle upper bound: picks the smallest measured-byte action whose measured
// error fits the budget (lossless on ties/no feasibility).
KvPolicyEvalResult kv_policy_evaluate_oracle(
        const std::vector<KvPolicySample> & samples,
        double error_budget);

// Matched fixed control: always proposes one action, but falls back to lossless
// when that action's measured error exceeds the hard budget.
KvPolicyEvalResult kv_policy_evaluate_fixed(
        const std::vector<KvPolicySample> & samples,
        KvPolicyActionId fixed_action,
        double error_budget);

// Hand-written feature heuristic control with the same hard-budget lossless
// fallback (no learning, no model).
KvPolicyEvalResult kv_policy_evaluate_heuristic(
        const std::vector<KvPolicySample> & samples,
        double error_budget);

} // namespace kvpolicy
} // namespace cyber_llama
