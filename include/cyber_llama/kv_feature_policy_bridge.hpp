// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_feature_policy_bridge; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic KV feature -> policy/geometry bridge (R285).
//
// This bridge is classical CPU, C++17-standard-library-only glue between:
//   - the R275 KV feature extractor (kv_feature_extractor.hpp),
//   - the R234 KV policy classifier (kv_policy_classifier.hpp),
//   - the R226 latent-geometry-aware KV planner (kv_geometry_planner.hpp),
//   - the R189 online KV compression tuner (kv_compression_tuner.hpp).
//
// No existing file is modified. The bridge only consumes their public APIs.
//
// What it does
//   - Verifies a KvFeatResult receipt (SHA-256, shape, block bookkeeping and
//     block-to-aggregate consistency) and maps its canonical features into the
//     7-field KvPolicyFeatures. block_bytes is derived deterministically from
//     the block shape (rows * cols * raw_element_bytes summed over represented
//     blocks) and never guessed from feature values.
//   - Binds the canonical feature receipt SHA into bridge-level policy records
//     (KvBridgeBoundRecord) and model provenance (KvBridgeModelProvenance).
//     KvPolicyRecord/KvPolicyModel have no provenance field and are not edited;
//     provenance is carried by new bridge types whose canonical JSON/SHA binds
//     feature_sha256 + records_sha256 + model_sha256. Plain KvPolicyRecord
//     vectors for KvPolicyClassifier::train() are extracted after validating
//     that binding.
//   - Constructs KvPolicyRecord samples from measured codec trials supplied by
//     the caller (feature result -> mapped KvPolicyFeatures -> trial stats ->
//     KvBridgeBoundRecord / KvPolicyRecord). Trial numbers are caller data;
//     the bridge never invents a measured error or byte count.
//   - Maps block covariance eigenvalues, sharing/principal overlap and
//     attention sensitivity into KvGeomLatentSignature / derived metrics and
//     builds KvGeomUnit vectors for kv_geom_plan / kv_geom_plan_with_controls.
//     Principal angles are taken from K/V principal overlap when the capture
//     provides it, otherwise from head/layer sharing as an explicitly tagged
//     invertible proxy (cos(angle) = sqrt(overlap)). Holonomy has no extractor
//     field and is left at 0.0 ("no transport loop supplied").
//   - Provides matched controls:
//       * feature-based mapping (structured extractor features), versus
//       * naive mapping (raw-diagnostic x/(1+x) policy heuristic, uniform
//         spectra for geometry), which deliberately ignores structured
//         eigenvalues, sharing and attention.
//     On structured SYNTHETIC fixtures the feature mapping routes regimes
//     correctly and yields geometry-informative plans; the naive mapping does
//     not. On identical/unstructured blocks both geometry mappings are
//     non-informative and claim no win (honest parity/negative).
//   - Provides a canonical JSON + SHA-256 bridge receipt that combines the
//     feature receipt SHA with policy features/records/model/decision and
//     geometry signature/plan/receipt digests. Verification fails closed with
//     typed RED statuses on tamper/truncation/malformed data.
//
// Typed absence / fail-closed rules
//   - Missing/non-finite/malformed/shape-incompatible feature results are
//     NODATA:*; receipt tamper and structural integrity violations are RED:*.
//   - Policy mapping requires attention and head-sharing availability because
//     KvPolicyFeatures has no availability flags. It never substitutes 0.0 for
//     an unobserved field. Geometry mapping is strict by default too, with
//     explicit opt-in flags for absent attention/overlap (availability is
//     recorded in the mapping output).
//   - Digests are tamper-evident SHA-256 values, not authenticated signatures.
//
// Honesty
//   - Classical CPU deterministic code. No quantum algorithm, quantum speedup,
//     hardware or real-model quality claim is made.
//   - SYNTHETIC/CAPTURED labels are provenance metadata copied from the
//     extractor. Synthetic fixtures are proof obligations, not measurements.
//
// Integration seams (documented; existing files not wired/changed here)
//   - kv_policy_classifier: feed kv_bridge_plain_records() output to train(),
//     map features through kv_bridge_policy_features_from_result(), and bind
//     the trained model with kv_bridge_model_provenance().
//   - kv_compression_tuner: map exact policy actions to KvCompressionConfig via
//     kv_bridge_action_to_tuner_config(); unsupported policy kinds fail closed
//     with NODATA:unsupported-action instead of a silent approximation.
//   - kv_engine / kernel capture path: collect KvFeatCapture from live KV
//     blocks, extract features, and persist the bridge receipt alongside the
//     decision. No llama_memory_seq_rm() call is introduced.
//   - Plan 50 (STR-KV): spectral entropy/effective-rank/top-k concentration and
//     outlier/attention features can parameterize residual bit allocation and
//     truncation thresholds; feature and geometry digests bind calibration
//     inputs. No plan quality bar is promoted by this prototype.
// -----------------------------------------------------------------------------

#include "cyber_llama/kv_feature_extractor.hpp"
#include "cyber_llama/kv_geometry_planner.hpp"
#include "cyber_llama/kv_policy_classifier.hpp"
#include "cyber_llama/kv_compression_tuner.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvbridge {

constexpr uint32_t kKvBridgeSchemaVersion = 1u;
constexpr uint32_t kKvBridgeModelProvenanceSchemaVersion = 1u;
constexpr size_t   kKvBridgeMaxBlocks = 512u; // 2 * kvfeat max layers

const char * kv_bridge_execution_class() noexcept;
const char * kv_bridge_scope_note() noexcept;
std::string kv_bridge_sha256_hex(const std::string & bytes);

// -----------------------------------------------------------------------------
// Typed status
// -----------------------------------------------------------------------------

enum class KvBridgeStatus : int32_t {
    Ok = 0,

    // NODATA:<reason>
    NoDataMissing = -1,             // NODATA:missing-input
    NoDataEmpty = -2,               // NODATA:empty-input
    NoDataNonFinite = -3,           // NODATA:non-finite
    NoDataShape = -4,               // NODATA:incompatible-shape
    NoDataInvalidFeature = -5,      // NODATA:invalid-feature
    NoDataInvalidConfig = -6,       // NODATA:invalid-config
    NoDataInvalidResult = -7,       // NODATA:invalid-result
    NoDataMissingAttention = -8,    // NODATA:missing-attention
    NoDataMissingHeadSharing = -9,  // NODATA:missing-head-sharing
    NoDataMissingOverlap = -10,     // NODATA:missing-overlap
    NoDataMissingGeometry = -11,    // NODATA:missing-geometry
    NoDataInvalidTrial = -12,       // NODATA:invalid-trial
    NoDataInvalidRecord = -13,      // NODATA:invalid-record
    NoDataInsufficient = -14,       // NODATA:insufficient-records
    NoDataUnsupportedAction = -15,  // NODATA:unsupported-action
    NoDataBounds = -16,             // NODATA:bounds-exceeded

    // RED:<reason>
    RedTamperedFeature = -20,       // RED:tampered-feature
    RedShaMismatch = -21,           // RED:sha-mismatch
    RedMalformedEnvelope = -22,     // RED:malformed-envelope
    RedInvalidProvenance = -23,     // RED:invalid-provenance
    RedTamperedReceipt = -24,       // RED:tampered-receipt
    RedOverflow = -25,              // RED:overflow-guard
    RedInvalidModel = -26,          // RED:invalid-model
    RedUnsupportedVersion = -27,    // RED:unsupported-version
    RedImpossibleBudget = -28,      // RED:impossible-budget
    RedConstraintConflict = -29,    // RED:constraint-conflict
};

const char * kv_bridge_status_reason(KvBridgeStatus status) noexcept;
bool kv_bridge_status_ok(KvBridgeStatus status) noexcept;
bool kv_bridge_status_is_nodata(KvBridgeStatus status) noexcept;
bool kv_bridge_status_is_red(KvBridgeStatus status) noexcept;

// -----------------------------------------------------------------------------
// Bridge configuration
// -----------------------------------------------------------------------------

struct KvBridgeConfig {
    // Raw storage element width used to derive block_bytes and geometry unit
    // raw bytes. 2 = fp16 (default KV storage convention), 4 = fp32, 1 = int8.
    uint8_t raw_element_bytes = 2;

    // Geometry mapping only: explicit opt-in to map an unobserved attention
    // sensitivity or overlap as 0 / no principal angles. Default false fails
    // closed with NODATA:missing-attention / NODATA:missing-overlap.
    bool allow_absent_geometry_attention = false;
    bool allow_absent_geometry_overlap = false;
};

bool kv_bridge_config_valid(const KvBridgeConfig & config,
                            std::string * reason = nullptr) noexcept;

// -----------------------------------------------------------------------------
// Feature result -> policy features
// -----------------------------------------------------------------------------

struct KvPolicyFeatureMapping {
    KvBridgeStatus status = KvBridgeStatus::NoDataMissing;
    std::string reason = "NODATA:missing-input";

    kvpolicy::KvPolicyFeatures features{};
    std::string source_label;
    std::string feature_sha256;      // canonical extractor receipt SHA
    std::string canonical_json;      // canonical policy-feature JSON
    std::string policy_features_sha256;
    uint32_t blocks_used = 0;
};

// Validates the feature result (receipt, shape, block/aggregate consistency),
// then maps KvFeatDim::EffectiveRank -> effective_rank, TopKEnergy ->
// energy_concentration, OutlierChannelRatio -> outlier_ratio, SpectralEntropy
// -> entropy, HeadSharing -> head_sharing, AttentionSensitivity ->
// attention_sensitivity, and shape/raw_element_bytes -> block_bytes.
KvBridgeStatus kv_bridge_policy_features_from_result(
        const kvfeat::KvFeatResult & result,
        const KvBridgeConfig & config,
        KvPolicyFeatureMapping & out,
        std::string * reason = nullptr);

// Matched control: raw-diagnostic normalized heuristic. It ignores the
// structured spectral/sharing/attention features and maps
//   effective_rank = rms/(1+rms),
//   energy_concentration = dynamic_range/(1+dynamic_range),
//   outlier_ratio = variance/(1+variance),
//   entropy = mean_abs/(1+mean_abs),
//   head_sharing = 0, attention_sensitivity = 0,
// with block_bytes still derived from shape/raw_element_bytes. Scale-dependent
// by construction; used only as a matched naive control.
KvBridgeStatus kv_bridge_naive_policy_features_from_result(
        const kvfeat::KvFeatResult & result,
        const KvBridgeConfig & config,
        KvPolicyFeatureMapping & out,
        std::string * reason = nullptr);

std::string kv_bridge_policy_features_canonical_json(
        const kvpolicy::KvPolicyFeatures & features);
std::string kv_bridge_policy_features_sha256(
        const kvpolicy::KvPolicyFeatures & features);

// -----------------------------------------------------------------------------
// Measured-trial training records and feature-SHA provenance binding
// -----------------------------------------------------------------------------

struct KvBridgeCodecTrial {
    kvpolicy::KvPolicyActionId action = kvpolicy::KvPolicyActionId::Lossless;
    double measured_error = 0.0;   // relative [0, 1]
    uint64_t encoded_bytes = 0;    // > 0
    double weight = 1.0;           // finite > 0
};

bool kv_bridge_codec_trial_valid(const KvBridgeCodecTrial & trial,
                                 uint64_t block_bytes = 0,
                                 std::string * reason = nullptr) noexcept;

struct KvBridgeBoundRecord {
    kvpolicy::KvPolicyRecord record{};
    std::string feature_sha256; // canonical extractor receipt SHA
    std::string source_label;   // SYNTHETIC | CAPTURED
};

// Constructs one bound record from a feature result and one measured trial.
// The resulting KvPolicyRecord is validated by kv_policy_record_valid().
KvBridgeStatus kv_bridge_bound_record_from_trial(
        const kvfeat::KvFeatResult & result,
        const KvBridgeCodecTrial & trial,
        const KvBridgeConfig & config,
        KvBridgeBoundRecord & out,
        std::string * reason = nullptr);

// Constructs bound records for all supplied trials (actions must be unique,
// in-range and finite). Empty trials -> NODATA:insufficient-records.
KvBridgeStatus kv_bridge_bound_records_from_trials(
        const kvfeat::KvFeatResult & result,
        const std::vector<KvBridgeCodecTrial> & trials,
        const KvBridgeConfig & config,
        std::vector<KvBridgeBoundRecord> & out,
        std::string * reason = nullptr);

// Extracts plain KvPolicyRecord values for KvPolicyClassifier::train() after
// validating that every bound record carries a valid feature receipt SHA and
// a recognized source label.
KvBridgeStatus kv_bridge_plain_records(
        const std::vector<KvBridgeBoundRecord> & bound,
        std::vector<kvpolicy::KvPolicyRecord> & out,
        std::string * reason = nullptr);

// Canonical digest of bound records (feature SHA + record contents).
KvBridgeStatus kv_bridge_bound_records_digest(
        const std::vector<KvBridgeBoundRecord> & bound,
        std::string & sha256_out,
        std::string * reason = nullptr);

// External model provenance. KvPolicyModel has no provenance field; this
// canonical record binds the sorted unique feature receipt SHAs, the bound
// records digest and the trained model's canonical SHA-256.
struct KvBridgeModelProvenance {
    KvBridgeStatus status = KvBridgeStatus::NoDataMissing;
    std::string reason = "NODATA:missing-input";
    std::string source_label;
    std::string features_sha256; // canonical digest of unique feature SHAs
    std::string records_sha256;  // canonical bound-records digest
    std::string model_sha256;    // KvPolicyClassifier::model_sha256()
    std::string canonical_json;
    std::string sha256;
};

KvBridgeStatus kv_bridge_model_provenance(
        const std::vector<KvBridgeBoundRecord> & bound,
        const kvpolicy::KvPolicyClassifier & classifier,
        KvBridgeModelProvenance & out,
        std::string * reason = nullptr);

KvBridgeStatus kv_bridge_verify_model_provenance(
        const KvBridgeModelProvenance & provenance,
        std::string * reason = nullptr);

// -----------------------------------------------------------------------------
// Combined feature + policy/geometry receipt
// -----------------------------------------------------------------------------

struct KvBridgeReceiptInputs {
    std::string source_label = "SYNTHETIC";
    std::string feature_sha256;             // required
    std::string policy_features_sha256;     // policy feature or geometry
    std::string policy_records_sha256;
    std::string policy_model_sha256;
    std::string policy_decision_sha256;
    std::string geometry_signature_sha256;  // required if no policy features
    std::string geometry_plan_digest;
    std::string geometry_receipt_digest;
};

struct KvBridgeReceipt {
    KvBridgeStatus status = KvBridgeStatus::NoDataMissing;
    std::string reason = "NODATA:missing-input";
    KvBridgeReceiptInputs inputs;
    std::string canonical_json;
    std::string sha256;
};

KvBridgeStatus kv_bridge_make_receipt(
        const KvBridgeReceiptInputs & inputs,
        KvBridgeReceipt & out,
        std::string * reason = nullptr);

KvBridgeStatus kv_bridge_verify_receipt(
        const KvBridgeReceipt & receipt,
        std::string * reason = nullptr);

// -----------------------------------------------------------------------------
// Geometry mapping and planner adapter
// -----------------------------------------------------------------------------

struct KvBridgeGeometryConstraints {
    uint8_t min_bits = 2;
    uint8_t max_bits = 8;
    bool allow_rank = true;
    uint32_t rank_min = 4;
    uint32_t rank_max = 32;
    uint32_t rank_step = 4;
    bool allow_tensor = false;
    uint32_t tensor_min = 4;
    uint32_t tensor_max = 16;
    uint32_t tensor_step = 4;
    bool allow_lossless = true;
    bool attention_critical = false;
    uint64_t overhead_bytes = 0;
};

bool kv_bridge_geometry_constraints_valid(
        const KvBridgeGeometryConstraints & constraints,
        std::string * reason = nullptr) noexcept;

struct KvBridgeGeometryBlock {
    kvgeom::KvGeomUnitId id{};
    kvgeom::KvGeomLatentSignature signature{};
    kvgeom::KvGeomDerivedMetrics metrics{};
    double importance = 0.0;
    uint64_t elements = 0;
    uint32_t spectral_dim = 0;
    bool spectral_approximate = false;
    bool attention_available = false;
    std::string principal_overlap_source; // kv-principal-overlap | *-sharing-proxy | none
};

struct KvBridgeGeometryMapping {
    KvBridgeStatus status = KvBridgeStatus::NoDataMissing;
    std::string reason = "NODATA:missing-input";
    std::string source_label;
    std::string feature_sha256;
    std::vector<KvBridgeGeometryBlock> blocks;
    std::vector<kvgeom::KvGeomUnit> units;
    std::string canonical_json;
    std::string signature_sha256;
};

// Maps each extractor block (layer/stream; head=0 because the extractor block
// spans all heads) to an eigenvalue covariance signature, derived geometry
// metrics, importance and a planner-ready KvGeomUnit. Per-unit rank/tensor
// storage width is derived as (rows + cols) * raw_element_bytes.
KvBridgeStatus kv_bridge_geometry_from_result(
        const kvfeat::KvFeatResult & result,
        const KvBridgeConfig & config,
        const KvBridgeGeometryConstraints & constraints,
        KvBridgeGeometryMapping & out,
        std::string * reason = nullptr);

// Matched naive geometry control: identical uniform eigenvalues (1/m) for every
// block, no principal angles and zero attention sensitivity, ignoring the
// structured spectrum/sharing/attention features. Units use the same shape,
// element count and constraints.
KvBridgeStatus kv_bridge_naive_geometry_units_from_result(
        const kvfeat::KvFeatResult & result,
        const KvBridgeConfig & config,
        const KvBridgeGeometryConstraints & constraints,
        std::vector<kvgeom::KvGeomUnit> & out,
        std::string * reason = nullptr);

struct KvBridgeGeometryPlanResult {
    KvBridgeStatus status = KvBridgeStatus::NoDataMissing;
    std::string reason = "NODATA:missing-input";

    std::string feature_sha256;
    std::string geometry_signature_sha256;
    std::vector<KvBridgeGeometryBlock> blocks;
    std::vector<kvgeom::KvGeomUnit> units;

    kvgeom::KvGeomPlan geometry;
    kvgeom::KvGeomPlan uniform;
    kvgeom::KvGeomPlan static_control;
    kvgeom::KvGeomPlan blind;
    kvgeom::KvGeomComparison comparison;

    bool geometry_integrity_ok = false;
    bool uniform_integrity_ok = false;
    bool static_integrity_ok = false;
    bool blind_integrity_ok = false;
};

// Validates planner config (including raw_bits_per_element ==
// 8 * raw_element_bytes), maps the feature result to units and runs
// kv_geom_plan_with_controls(). All plan receipts are verified.
KvBridgeStatus kv_bridge_plan_geometry_from_result(
        const kvfeat::KvFeatResult & result,
        const KvBridgeConfig & config,
        const KvBridgeGeometryConstraints & constraints,
        const kvgeom::KvGeomPlannerConfig & planner_config,
        KvBridgeGeometryPlanResult & out,
        std::string * reason = nullptr);

// -----------------------------------------------------------------------------
// Matched mapping controls
// -----------------------------------------------------------------------------

enum class KvBridgeControlRoute : uint8_t {
    Unknown = 0,
    SpectralLowRank = 1,
    HeadSharing = 2,
    OutlierFeedback = 3,
    AttentionSensitive = 4,
    QuantHigh = 5,
    QuantMid = 6,
};

const char * kv_bridge_control_route_name(KvBridgeControlRoute route) noexcept;

// Deterministic control-only router over mapped policy features. It is used to
// compare feature-based vs naive mappings; it is not a production classifier.
KvBridgeControlRoute kv_bridge_control_route(
        const kvpolicy::KvPolicyFeatures & features) noexcept;

struct KvBridgeControlFixture {
    std::string name;
    kvfeat::KvFeatResult result;
    KvBridgeControlRoute expected_route = KvBridgeControlRoute::Unknown;
};

struct KvBridgeControlReport {
    KvBridgeStatus status = KvBridgeStatus::NoDataMissing;
    std::string reason = "NODATA:missing-input";

    uint32_t structured_cases = 0;
    uint32_t feature_routed_correct = 0;
    uint32_t naive_routed_correct = 0;
    bool feature_beats_naive_routing = false;

    bool feature_geometry_informative = false;
    bool naive_geometry_informative = false;
    bool feature_geometry_beats_uniform = false;
    bool naive_geometry_beats_uniform = false;
    bool feature_beats_naive_geometry = false;

    bool isotropic_feature_informative = false;
    bool isotropic_naive_informative = false;
    bool isotropic_feature_beats_uniform = false;
    bool isotropic_naive_beats_uniform = false;
    bool isotropic_no_win = false;
};

// Evaluates:
//   - routing on structured fixtures (feature vs naive policy mapping),
//   - geometry plans on structured_geometry_capture (feature vs naive),
//   - geometry plans on isotropic_capture (feature vs naive; honest no-win).
KvBridgeStatus kv_bridge_evaluate_controls(
        const std::vector<KvBridgeControlFixture> & routing_fixtures,
        const kvfeat::KvFeatResult & structured_geometry_capture,
        const kvfeat::KvFeatResult & isotropic_capture,
        const KvBridgeConfig & config,
        const KvBridgeGeometryConstraints & constraints,
        const kvgeom::KvGeomPlannerConfig & planner_config,
        KvBridgeControlReport & out,
        std::string * reason = nullptr);

// -----------------------------------------------------------------------------
// Tuner adapter (exact mappings only)
// -----------------------------------------------------------------------------

// Maps policy actions with exact tuner equivalents:
//   Lossless -> Lossless
//   Quant2/3/4/6/8 -> NaiveQuant(quant_bits)
//   SpectralLowRank -> Spectral(spectral_components or action rank 8)
//   TensorTrain -> Tensor(rank or action rank 4)
// Other policy kinds (HeadSharing/Dictionary/ErrorFeedback/Composed) have no
// exact tuner kind and fail closed with NODATA:unsupported-action.
KvBridgeStatus kv_bridge_action_to_tuner_config(
        kvpolicy::KvPolicyActionId action,
        uint32_t spectral_components,
        uint32_t tensor_rank,
        kvtune::KvCompressionConfig & out,
        std::string * reason = nullptr);

} // namespace kvbridge
} // namespace cyber_llama
