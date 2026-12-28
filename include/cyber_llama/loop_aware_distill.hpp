// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module loop_aware_distill; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention (W13 loop-aware training/distillation objective and BPTT trainer).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// loop_aware_distill.hpp - loop-aware training / distillation objective for
// looped fixed-point cores (W13, Plans 26/48/49 seam).
//
// What this is
// ------------
// A deterministic, classical CPU trainer for a small looped core
//     q_k = W h_k + U x + b + B_k (A_k h_k)      (optional per-loop low-rank)
//     f_k = tanh(q_k)
//     h_{k+1} = (1 - alpha) h_k + alpha f_k
//     commit = f_{K-1}                            (committing evaluation)
//     logits = V commit + c
// trained with the loop-aware objective
//     L = ce_weight * CE_mix(softmax(logits), y)
//         + consistency_weight * mean_{k>=1} || f_k - h_k ||^2
//     CE_mix = (1 - pass_ce_weight) * CE(commit)
//              + pass_ce_weight * mean_k CE(V f_k + c)
// where the second term is the fixed-point consistency of the iterate and
// pass_ce_weight (default 0) is optional deep supervision over every pass's
// committing evaluation. The gradient is the exact analytic reverse-mode
// (BPTT) gradient of that objective through the unrolled loop; it is
// finite-difference verified by the test. This is a real (if small) training
// path: real parameters, real gradients, real held-out splits, real matched
// controls. It is NOT a 1.2B model training run and makes no production
// model-quality claim.
//
// Data plane
// ----------
// Two sources:
//   * dataset_from_workspace_records(): consumes metadata-only TaskRecord
//     values from the rights-gated workspace distillation plane
//     (workspace_distill.hpp). Rights are default-deny; only owner-authorized,
//     permissive, public-domain and operator-owned records are admitted.
//     Content is never copied: records carry evidence references and hashes.
//     Split isolation is re-checked (a group may not appear in both splits).
//   * make_attractor_fixture(): a deterministic synthetic pattern-completion
//     fixture used for the bounded real experiment (fixed-point attractors).
// No prompt/response text is stored in any example.
//
// Matched controls
// ----------------
//   LoopAware        : K loops, CE + fixed-point consistency.
//   NoConsistency    : K loops, CE only (consistency_weight = 0).
//   NoLoop           : K = 1, CE only (the ordinary single core pass).
//   ShuffledData     : LoopAware objective on deterministically shuffled labels.
//   FrozenCore       : K loops, only the readout is trained.
//   PerLoopAdapter   : LoopAware objective with the per-loop low-rank bank.
// All arms share seed, split, epochs, optimizer and parameter initialisation.
// Every trained seed is additionally evaluated at each depth in
// ExperimentConfig::eval_depths, so the per-depth paired comparison against
// the unlooped baseline is honest (same split, same depth protocol, paired by
// seed index) rather than a single-seed table.
//
// Honesty / scope
// ---------------
//   * Classical CPU arithmetic only (C++17 standard library). No GPU, no
//     quantum mechanism, no quantum speedup claim.
//   * Checkpoints are canonical text with hex-float values and SHA-256
//     digests. They are integrity-checked, not signed.
//   * The experiment receipt is canonical JSON with a payload SHA-256 over the
//     exact body bytes; verify_experiment_receipt() recomputes it and detects
//     tamper. A receipt is evidence of what ran, not of production quality.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "cyber_llama/loop_adapter_bank.hpp"
#include "cyber_llama/workspace_distill.hpp"

namespace cyber_llama {
namespace loop_distill {

// "classical-cpu-deterministic" (contains no quantum claim).
const char * execution_class() noexcept;
// Explicit scope statement (synthetic/bounded, classical CPU, no speedup).
const char * scope_note() noexcept;

// ---------------------------------------------------------------------------
// Typed status
// ---------------------------------------------------------------------------

enum class Status : int32_t {
    Ok = 0,
    NoData = 1,
    Rejected = 2,
};

const char * status_name(Status status) noexcept;
// "OBSERVED" | "NODATA:<reason>" | "RED:<reason>".
std::string status_token(Status status, const std::string & reason);

inline constexpr double kNoValue = std::numeric_limits<double>::quiet_NaN();
inline constexpr uint32_t kNoLabel = 0xFFFFFFFFu;

inline constexpr uint32_t kSchemaVersion = 1u;
inline constexpr std::size_t kMaxExamples = 1u << 16;
inline constexpr uint32_t kMaxFeatureDim = 512u;
inline constexpr uint32_t kMaxHiddenDim = 256u;
inline constexpr uint32_t kMaxClasses = 64u;
inline constexpr uint32_t kMaxLoops = 16u;
inline constexpr uint32_t kMaxRank = 16u;
inline constexpr uint32_t kMaxEpochs = 1000u;
inline constexpr double kMaxAbsParameter = 1.0e12;
inline constexpr std::size_t kMaxCheckpointBytes = 64u << 20;

bool finite(double value) noexcept;

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4, lowercase hex)
// ---------------------------------------------------------------------------

std::string sha256_hex(std::string_view bytes);
bool is_sha256_hex(std::string_view value) noexcept;

// ---------------------------------------------------------------------------
// Rights gate (default-deny, reuses the workspace-distill vocabulary)
// ---------------------------------------------------------------------------

// True only for OwnerAuthorized, Permissive, PublicDomain, OperatorOwned.
bool rights_trainable(distill::RightsBasis basis) noexcept;
bool parse_rights_basis(std::string_view name, distill::RightsBasis & out) noexcept;

// ---------------------------------------------------------------------------
// Examples / dataset
// ---------------------------------------------------------------------------

// One metadata-only training example. No source text is stored.
struct Example {
    std::string example_id;
    std::string split;                 // "train" or "eval"
    std::string group;                 // leak-detection group id
    std::vector<double> features;      // length Dataset::feature_dim
    uint32_t label = 0;
    distill::RightsBasis rights = distill::RightsBasis::Unknown;
    std::string provenance_sha256;     // content/evidence hash, never content
};

struct Dataset {
    std::string dataset_id = "synthetic";
    uint32_t feature_dim = 0;
    uint32_t num_classes = 0;
    std::vector<Example> examples;
};

struct DatasetReport {
    Status status = Status::NoData;
    std::string token = "NODATA:uninitialized";
    std::string detail;
    std::size_t train_count = 0;
    std::size_t eval_count = 0;
    std::string dataset_sha256;

    bool ok() const noexcept { return status == Status::Ok; }
};

// Shape, finiteness, identifier, rights, split and leakage validation.
DatasetReport validate_dataset(const Dataset & dataset);
// Canonical SHA-256 over id, dims and every record field (hex floats).
std::string dataset_sha256(const Dataset & dataset);

// ---------------------------------------------------------------------------
// Rights-gated adapter from the workspace/distillation data plane
// ---------------------------------------------------------------------------

struct FeaturizerConfig {
    uint32_t feature_dim = 32;                       // [1, kMaxFeatureDim]
    std::string salt = "loop-aware-distill-v1";
};

// Deterministic hashed bag-of-tokens featurizer over prompt + expected
// behavior. Lowercase ASCII alphanumeric tokens; FNV-1a + splitmix64; signed
// bucket accumulation; L2 normalisation. Returns an empty vector on an empty
// token stream (typed absence upstream, never a zero vector).
std::vector<double> featurize_text(std::string_view prompt,
                                  std::string_view expected_behavior,
                                  const FeaturizerConfig & config);

struct WorkspaceAdapterConfig {
    FeaturizerConfig featurizer;
    uint32_t num_classes = 4;
    // The rights gate is mandatory (default-deny law): false is rejected.
    bool require_trainable_rights = true;
    // When non-empty, records are re-split by this group salt instead of
    // trusting TaskRecord::split. Isolation is always re-checked.
    std::string resplit_salt;
    uint32_t eval_percent = 20;  // [0,100] when resplitting
};

struct WorkspaceAdapterReport {
    Status status = Status::NoData;
    std::string token = "NODATA:uninitialized";
    std::string detail;
    Dataset dataset;
    std::vector<std::string> excluded;  // "<record_id>:<typed reason>"
    std::vector<std::string> nodata;    // sorted unique typed absences
    std::string records_sha256;        // over the admitted record metadata
    std::string manifest_sha256;       // over the canonical JSONL of metadata

    bool ok() const noexcept { return status == Status::Ok; }
};

// `label_of` returns kNoLabel to skip a record (typed NODATA), otherwise the
// class in [0, config.num_classes). Duplicate record ids, non-finite
// featurization, non-trainable rights (when required) and train/eval group
// leakage are rejected or excluded as typed entries; no record is fabricated.
WorkspaceAdapterReport dataset_from_workspace_records(
        const std::vector<distill::TaskRecord> & records,
        const std::function<uint32_t(const distill::TaskRecord &)> & label_of,
        const WorkspaceAdapterConfig & config = WorkspaceAdapterConfig{});

// ---------------------------------------------------------------------------
// Deterministic attractor fixture (bounded real experiment)
// ---------------------------------------------------------------------------

struct FixtureConfig {
    uint32_t num_classes = 4;   // [2, kMaxClasses]
    uint32_t pattern_dim = 8;   // [2, kMaxFeatureDim] feature = pattern space
    uint32_t cue_visible = 4;   // [1, pattern_dim] visible bits per cue
    uint32_t train_per_class = 24;
    uint32_t eval_per_class = 12;
    double noise = 0.15;         // additive cue noise
    uint64_t seed = 0x5eed10c0ULL;
};

struct FixtureReport {
    Status status = Status::NoData;
    std::string token = "NODATA:uninitialized";
    std::string detail;
    Dataset dataset;
    // Ground-truth attractor per class (deterministic +/-1 patterns).
    std::vector<std::vector<double>> attractors;

    bool ok() const noexcept { return status == Status::Ok; }
};

// Pattern completion: the input is a masked, noisy view of a class attractor;
// the label is the class. A looped core that converges to the attractor solves
// it; held-out cues are generated from disjoint masks/seeds.
FixtureReport make_attractor_fixture(const FixtureConfig & config);

// ---------------------------------------------------------------------------
// Looped core model
// ---------------------------------------------------------------------------

struct ModelConfig {
    uint32_t feature_dim = 0;   // [1, kMaxFeatureDim]
    uint32_t hidden_dim = 0;    // [1, kMaxHiddenDim]
    uint32_t num_classes = 0;   // [1, kMaxClasses]
    uint32_t n_loops = 4;       // [1, kMaxLoops]
    double alpha = 1.0;         // (0, 1]
    uint32_t adapter_rank = 0;  // 0 = no adapter; else [1, kMaxRank]
    uint32_t seed = 0x10C0FFEEu;
};

struct Parameters {
    uint32_t feature_dim = 0;
    uint32_t hidden_dim = 0;
    uint32_t num_classes = 0;
    uint32_t n_loops = 0;
    uint32_t adapter_rank = 0;
    // Loop step scale in (0, 1]. It is a model hyperparameter in the flat
    // layout (so finite differences see it) but is never updated by train().
    double alpha = 1.0;
    std::vector<double> w_core;  // hidden x hidden, row-major
    std::vector<double> u_in;    // hidden x feature, row-major
    std::vector<double> b_core;  // hidden
    std::vector<double> v_out;   // classes x hidden, row-major
    std::vector<double> b_out;   // classes
    // Per-loop low-rank bank: a is n_loops x rank x hidden,
    // b is n_loops x hidden x rank. Zero factors are the exact identity.
    std::vector<double> adapter_a;
    std::vector<double> adapter_b;
};

std::size_t parameter_count(const Parameters & parameters) noexcept;
bool parameters_valid(const Parameters & parameters) noexcept;
std::vector<double> pack_parameters(const Parameters & parameters);
Parameters unpack_parameters(const std::vector<double> & flat,
                             uint32_t feature_dim, uint32_t hidden_dim,
                             uint32_t num_classes, uint32_t n_loops,
                             uint32_t adapter_rank);
Parameters initial_parameters(const ModelConfig & config);
std::string parameters_sha256(const Parameters & parameters);
bool parameters_equal_exact(const Parameters & a, const Parameters & b) noexcept;

// Exports the trained per-loop low-rank bank as a sealed, versioned artifact
// (see loop_adapter_bank.hpp). The provenance digests bind the artifact to the
// exact training configuration and dataset; "none" means not supplied.
// NODATA:no-adapter-bank when the model has no per-loop adapter (rank 0).
loop_adapter::Report trained_adapter_bank(
        const Parameters & parameters,
        const std::string & config_sha256 = "none",
        const std::string & dataset_sha256 = "none");

// One forward pass over the unrolled loop, retaining the tape for BPTT.
struct ForwardTrace {
    std::vector<double> h_init;               // h_0
    std::vector<std::vector<double>> h;       // h_0 .. h_K
    std::vector<std::vector<double>> pre;     // q_0 .. q_{K-1}
    std::vector<std::vector<double>> f;       // f_0 .. f_{K-1}
    std::vector<double> commit;               // f_{K-1} (committing evaluation)
    std::vector<double> logits;
    std::vector<double> residual_norm;        // ||f_k - h_k|| per pass
    double mean_residual_sq = kNoValue;       // over k >= 1
    double final_residual = kNoValue;         // ||f_{K-1} - h_{K-1}||
};

ForwardTrace forward(const Parameters & parameters,
                     const std::vector<double> & features);

// ---------------------------------------------------------------------------
// Objective (single differentiable seam, exact analytic gradient)
// ---------------------------------------------------------------------------

struct ObjectiveConfig {
    double ce_weight = 1.0;
    double consistency_weight = 0.5;
    // Deep supervision: mixture weight in [0,1] of the mean per-pass CE
    //     CE_mix = (1 - w) CE(commit) + w * mean_k CE(V f_k + c)
    // 0 keeps the committing-only objective bit-identical (default).
    double pass_ce_weight = 0.0;
};

struct Objective {
    double ce_loss = kNoValue;
    double consistency_loss = kNoValue;
    double total_loss = kNoValue;
    // Flat gradient in pack_parameters() layout, averaged over the batch.
    std::vector<double> gradient;
    std::size_t batch_size = 0;
};

// Empty batch -> NoData-shaped Objective (non-finite losses, empty gradient).
Objective batch_objective(const Parameters & model,
                          const std::vector<Example> & batch,
                          const ObjectiveConfig & config);

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

struct Metrics {
    Status status = Status::NoData;
    std::string reason = "unset";
    std::size_t count = 0;
    double loss = kNoValue;             // mean cross-entropy
    double accuracy = kNoValue;
    double consistency_loss = kNoValue;
    double final_residual = kNoValue;
    double mean_residual = kNoValue;
};

Metrics evaluate(const Parameters & model, const Dataset & dataset,
                 const std::string & split, const ObjectiveConfig & config);

// ---------------------------------------------------------------------------
// Training
// ---------------------------------------------------------------------------

enum class OptimizerKind : int32_t { Sgd = 0, AdamW = 1 };
const char * optimizer_name(OptimizerKind kind) noexcept;

struct TrainConfig {
    uint32_t seed = 0x5eed1234u;
    uint32_t epochs = 40;
    uint32_t batch_size = 8;
    OptimizerKind optimizer = OptimizerKind::AdamW;
    double learning_rate = 0.02;
    double weight_decay = 0.0;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double epsilon = 1.0e-8;
    double grad_clip_norm = 1.0;
    double ce_weight = 1.0;
    double consistency_weight = 0.5;
    // Deep-supervision mixture weight [0,1] over the per-pass CE (0 = the
    // committing-only objective).
    double pass_ce_weight = 0.0;
    uint32_t eval_every = 1;
    bool shuffle = true;
    // Loop core (W, U, b) is trained when true; the readout (V, c) always
    // trains. The per-loop adapter follows train_adapter.
    bool train_core = true;
    bool train_adapter = false; // no-op unless the model has an adapter rank
};

struct ConfigReport {
    Status status = Status::NoData;
    std::string token = "NODATA:uninitialized";
    std::string detail;

    bool ok() const noexcept { return status == Status::Ok; }
};

ConfigReport validate_train_config(const ModelConfig & model,
                                   const TrainConfig & config);
std::string config_sha256(const ModelConfig & model, const TrainConfig & config);

struct EpochRecord {
    uint32_t epoch = 0;
    double train_loss = kNoValue;
    double train_ce = kNoValue;
    double train_consistency = kNoValue;
    double train_accuracy = kNoValue;
    double eval_loss = kNoValue;
    double eval_accuracy = kNoValue;
    double eval_final_residual = kNoValue;
    double grad_norm = kNoValue;
    std::string parameters_sha256;
};

struct TrainResult {
    Status status = Status::NoData;
    std::string token = "NODATA:uninitialized";
    std::string detail;
    Parameters parameters;      // best-eval-loss parameters (deterministic tie)
    Metrics eval_before;
    Metrics eval_after;
    Metrics train_after;
    std::vector<EpochRecord> history;
    double best_eval_loss = kNoValue;
    uint32_t best_epoch = 0;
    std::string parameters_sha256;
    std::string checkpoint_sha256;

    bool ok() const noexcept { return status == Status::Ok; }
};

// Full-batch deterministic minibatch loop; best-eval checkpoints are kept.
TrainResult train(const Dataset & dataset, const ModelConfig & model,
                  const TrainConfig & config);

// ---------------------------------------------------------------------------
// Checkpoints (canonical text, SHA-bound)
// ---------------------------------------------------------------------------

struct Checkpoint {
    uint32_t schema_version = kSchemaVersion;
    uint32_t epoch = 0;
    uint32_t step = 0;
    ModelConfig model;
    TrainConfig train;
    std::string dataset_sha256;
    Parameters parameters;
    double best_eval_loss = kNoValue;
    uint32_t best_epoch = 0;
    std::string weights_sha256;
    std::string config_sha256;
    std::string checkpoint_sha256;
};

std::string checkpoint_body(const Checkpoint & checkpoint);
std::string checkpoint_sha256(const Checkpoint & checkpoint);
std::string serialize_checkpoint(const Checkpoint & checkpoint);

struct CheckpointReport {
    Status status = Status::NoData;
    std::string token = "NODATA:uninitialized";
    std::string detail;
    Checkpoint checkpoint;

    bool ok() const noexcept { return status == Status::Ok; }
};

// Malformed text -> RED:checkpoint-malformed; digest mismatch ->
// RED:checkpoint-tamper.
CheckpointReport deserialize_checkpoint(std::string_view text);
CheckpointReport verify_checkpoint(const Checkpoint & checkpoint);

// ---------------------------------------------------------------------------
// Bounded matched-control experiment + sealed receipt
// ---------------------------------------------------------------------------

enum class Arm : int32_t {
    LoopAware = 0,
    NoConsistency = 1,
    NoLoop = 2,
    ShuffledData = 3,
    FrozenCore = 4,
    PerLoopAdapter = 5,
};

const char * arm_name(Arm arm) noexcept;

// One depth's paired comparison. Accuracy/residual values are means over the
// same seeds for every arm; wins/losses/ties count paired accuracy deltas
// (LoopAware vs NoLoop) per seed.
struct DepthComparison {
    uint32_t n_loops = 0;
    double loop_aware_accuracy = kNoValue;
    double no_consistency_accuracy = kNoValue;
    double no_loop_accuracy = kNoValue;
    double accuracy_delta = kNoValue;      // loop_aware - no_loop
    double no_consistency_delta = kNoValue; // loop_aware - no_consistency
    double loop_aware_residual = kNoValue;
    double no_consistency_residual = kNoValue;
    double no_loop_residual = kNoValue;
    uint32_t wins = 0;
    uint32_t losses = 0;
    uint32_t ties = 0;
    bool all_seeds_nonnegative = false;
    uint32_t seeds = 0;
};

struct ExperimentConfig {
    FixtureConfig fixture;
    ModelConfig model;
    TrainConfig train;
    uint32_t seeds = 3;        // [1, 16] consecutive splitmix seeds
    uint32_t base_seed = 0x5eed1234u;
    // Loop depths evaluated for the depth-generalization table.
    std::vector<uint32_t> eval_depths = {1, 2, 4, 8};
};

struct ArmMetrics {
    Arm arm = Arm::LoopAware;
    std::string arm_name;
    std::string status;                 // typed token
    Metrics eval_before;
    Metrics eval_after;
    Metrics train_after;
    // Eval CE / accuracy / final residual per depth for the best seed model.
    std::vector<uint32_t> depth;
    std::vector<double> depth_loss;
    std::vector<double> depth_accuracy;
    std::vector<double> depth_final_residual;
    // Per-seed held-out accuracy / CE / residual after training.
    std::vector<double> seed_accuracy;
    std::vector<double> seed_loss;
    std::vector<double> seed_final_residual;
    std::string parameters_sha256;
};

struct ExperimentReport {
    Status status = Status::NoData;
    std::string token = "NODATA:uninitialized";
    std::string conclusion = "NODATA:not-run";
    std::string dataset_sha256;
    std::string config_sha256;
    std::string fixture_attractors_sha256;
    // Arms sorted by Arm value.
    std::vector<ArmMetrics> arms;
    // Paired advantage (LoopAware - NoConsistency) on held-out accuracy,
    // averaged over seeds.
    double paired_accuracy_advantage = kNoValue;
    double paired_loss_advantage = kNoValue;
    double paired_residual_advantage = kNoValue;

    // Per-depth honest comparison against the unlooped baseline. Each arm's
    // trained model (every seed) is evaluated at the same depth with the same
    // split; deltas are paired by seed index.
    std::vector<DepthComparison> depth_comparison;
    // Mean over depths of (loop-aware accuracy - unlooped accuracy).
    double paired_accuracy_advantage_vs_no_loop = kNoValue;
    // Pre-registered: every depth has a positive mean delta and no seed loss.
    bool loop_aware_beats_unlooped_all_depths = false;
    // ADVANTAGE_ALL_DEPTHS | ADVANTAGE_PARTIAL_DEPTHS | NO_ADVANTAGE_VS_UNLOOPED
    std::string unlooped_conclusion = "NODATA:not-run";

    // Exact configuration that produced this report (echoed in the receipt).
    ExperimentConfig config;
    std::string payload_sha256;

    bool ok() const noexcept { return status == Status::Ok; }
};

ExperimentReport run_experiment(const ExperimentConfig & config);

// Canonical receipt body (everything except payload_sha256).
std::string experiment_receipt_body(const ExperimentReport & report);
// Body with the trailing payload_sha256 field.
std::string experiment_receipt_json(const ExperimentReport & report);
// Recomputes the payload SHA-256 over the exact body prefix and reports
// tamper. Never trusts the embedded digest.
bool verify_experiment_receipt(std::string_view json, std::string * reason = nullptr);

// ---------------------------------------------------------------------------
// Replication suite (avoids single-config cherry-picking)
// ---------------------------------------------------------------------------

struct SuiteReport {
    Status status = Status::NoData;
    std::string token = "NODATA:uninitialized";
    // REPLICATED_ADVANTAGE (all), PARTIAL_ADVANTAGE (majority),
    // NO_ADVANTAGE_OBSERVED, or NODATA:*.
    std::string conclusion = "NODATA:not-run";
    std::vector<ExperimentReport> experiments;
    uint32_t advantage_count = 0;
    uint32_t residual_advantage_count = 0;
    // Experiments where loop-aware training beat the unlooped baseline at
    // every evaluated depth (all seeds non-negative), and where it won at
    // least one depth but not all.
    uint32_t unlooped_all_depths_count = 0;
    uint32_t unlooped_partial_count = 0;
    // Provenance (path -> SHA-256) supplied by the emit driver.
    std::vector<std::pair<std::string, std::string>> files;
    std::string tests_summary;
    std::string payload_sha256;

    bool ok() const noexcept { return status == Status::Ok; }
};

// Runs every config with the same code path. The suite conclusion is a tiered,
// pre-registered statement: all replications ADVANTAGE_OBSERVED ->
// REPLICATED_ADVANTAGE; a majority -> PARTIAL_ADVANTAGE; else
// NO_ADVANTAGE_OBSERVED. Residual-advantage count is always reported.
SuiteReport run_replication_suite(const std::vector<ExperimentConfig> & configs);

std::string suite_receipt_body(const SuiteReport & report);
std::string suite_receipt_json(const SuiteReport & report);
bool verify_suite_receipt(std::string_view json, std::string * reason = nullptr);

}  // namespace loop_distill
}  // namespace cyber_llama
