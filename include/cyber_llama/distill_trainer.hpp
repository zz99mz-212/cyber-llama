#pragma once

// -----------------------------------------------------------------------------
// R224 clean-room deterministic toy distillation / preference training loop
// prototype for cyber-llama (C++17, classical CPU only).
//
// Scope and honesty statement:
//   - This is a SYNTHETIC teaching prototype. It trains a tiny linear model with
//     an optional LoRA-style low-rank adapter on synthetic records. It is not a
//     real model-training path, not a benchmark, and a green unit test is not a
//     claim of production LLM quality.
//   - Everything here is deterministic classical CPU arithmetic using only the
//     C++17 standard library: no GPU, network, filesystem I/O, wall clock,
//     threads, llama/ggml dependency, or quantum mechanism. No quantum speedup
//     is claimed.
//   - The supervised objective is multiclass cross-entropy. The preference
//     objective is a DPO-style pairwise logistic loss against a frozen
//     reference snapshot of the initial parameters. The two are blended by
//     configurable weights.
//   - Fail-closed result tokens:
//       Ok       -> "OBSERVED"
//       NoData   -> "NODATA:<reason>" (empty dataset/split, no trainable
//                   parameters, nothing left to run, checkpoint absent)
//       Rejected -> "RED:<reason>"    (malformed record/config, nonfinite or
//                   out-of-range values, rights denial, train/eval leak,
//                   duplicate identity, checkpoint tamper)
//   - Rights are default-deny: only owner-authorized, permissive,
//     public-domain and operator-owned records are trainable. Unknown,
//     proprietary and no-license material is rejected, never trained on.
//   - Checkpoints are canonical text with hex-float values, a weights SHA-256,
//     a config SHA-256 and a whole-body SHA-256. They are integrity-checked,
//     NOT signed: a party able to rewrite the bytes can also recompute hashes.
//
// Integration seams (comments only; no edits to other lanes):
//   * distill_loader: feed its metadata-only records here after a rights check;
//     map record_id -> Example::example_id and content_sha256 -> provenance.
//   * workspace_distill: use this loop as the deterministic optimizer/checkpoint
//     core once a workspace curriculum has selected records.
//   * lora_delta: the trained adapter_a/adapter_b pair is the same A (rank x
//     cols) / B (rows x rank) shape used there; export via that codec's
//     envelope after a rights check rather than inventing a second wire format.
//   * future training tooling: batch_objective() is the single differentiable
//     seam (analytic gradient, finite-difference testable); train() is the
//     deterministic loop around it.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace distill_train {

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * execution_class() noexcept;
// Explicit synthetic/prototype/classical scope statement.
const char * scope_note() noexcept;

// -----------------------------------------------------------------------------
// Typed status
// -----------------------------------------------------------------------------

enum class Status : int32_t {
    Ok = 0,
    NoData = 1,
    Rejected = 2,
};

const char * status_name(Status status) noexcept;
// "OBSERVED" | "NODATA:<reason>" | "RED:<reason>".
std::string status_token(Status status, const std::string & reason);

inline constexpr double kNoValue = std::numeric_limits<double>::quiet_NaN();

inline constexpr uint32_t kSchemaVersion = 1u;
inline constexpr std::size_t kMaxExamples = 1u << 16;
inline constexpr uint32_t kMaxFeatureDim = 256u;
inline constexpr uint32_t kMaxClasses = 64u;
inline constexpr uint32_t kMaxRank = 32u;
inline constexpr uint32_t kMaxEpochs = 1000u;
inline constexpr uint32_t kMaxBins = 64u;
inline constexpr double kMaxAbsFeature = 1.0e6;
inline constexpr double kMaxAbsParameter = 1.0e12;
inline constexpr std::size_t kMaxCheckpointBytes = 64u << 20;

bool finite(double value) noexcept;

// -----------------------------------------------------------------------------
// SHA-256 (self-contained, lowercase hex)
// -----------------------------------------------------------------------------

std::string sha256_hex(std::string_view bytes);
bool is_sha256_hex(std::string_view value) noexcept;

// -----------------------------------------------------------------------------
// Rights vocabulary (default-deny)
// -----------------------------------------------------------------------------

enum class RightsBasis : uint8_t {
    Unknown = 0,
    OwnerAuthorized = 1,
    Permissive = 2,
    Proprietary = 3,
    NoLicense = 4,
    PublicDomain = 5,
    OperatorOwned = 6,
};

const char * rights_basis_name(RightsBasis basis) noexcept;
bool parse_rights_basis(std::string_view name, RightsBasis & out) noexcept;
// True only for OwnerAuthorized, Permissive, PublicDomain, OperatorOwned.
bool rights_trainable(RightsBasis basis) noexcept;

// -----------------------------------------------------------------------------
// Synthetic records and dataset
// -----------------------------------------------------------------------------

// One synthetic record: prompt features -> expected class, plus a DPO-style
// (chosen, rejected) pair over class scores. No prompt or response text exists.
struct Example {
    std::string example_id;
    std::string split;               // "train" or "eval"
    std::vector<double> features;     // length Dataset::feature_dim
    uint32_t label = 0;              // supervised class
    uint32_t chosen_label = 0;       // preferred class for the pair loss
    uint32_t rejected_label = 0;     // dispreferred class for the pair loss
    RightsBasis rights = RightsBasis::Unknown;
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

// Validates shape, finiteness, identifiers, rights, split membership and
// train/eval leakage. Returns a typed report; never throws.
DatasetReport validate_dataset(const Dataset & dataset);
// Canonical SHA-256 over the dataset (id, dims, every record field, hex floats).
std::string dataset_sha256(const Dataset & dataset);

// -----------------------------------------------------------------------------
// Training configuration
// -----------------------------------------------------------------------------

enum class OptimizerKind : int32_t { Sgd = 0, AdamW = 1 };
enum class ScheduleKind : int32_t { Constant = 0, Cosine = 1, WarmupCosine = 2 };

const char * optimizer_name(OptimizerKind kind) noexcept;
const char * schedule_name(ScheduleKind kind) noexcept;

struct TrainConfig {
    uint32_t seed = 0x5eed1234u;
    uint32_t epochs = 8;
    uint32_t schedule_epochs = 0;   // 0 => epochs (LR-horizon, absolute)
    uint32_t stop_after_epoch = 0;  // 0 => epochs (per-call early cap)
    uint32_t batch_size = 8;
    uint32_t rank = 2;              // low-rank adapter rank
    bool use_adapter = true;
    bool train_base = true;
    OptimizerKind optimizer = OptimizerKind::AdamW;
    ScheduleKind schedule = ScheduleKind::WarmupCosine;
    double learning_rate = 0.05;
    double final_lr_ratio = 0.1;
    uint32_t warmup_steps = 4;
    double weight_decay = 0.01;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double epsilon = 1.0e-8;
    double grad_clip_norm = 1.0;
    double ce_weight = 1.0;
    double dpo_weight = 0.5;
    double dpo_beta = 0.5;
    uint32_t early_stop_patience = 3;
    double early_stop_min_delta = 1.0e-6;
    uint32_t calibration_bins = 5;
};

struct ConfigReport {
    Status status = Status::NoData;
    std::string token = "NODATA:uninitialized";
    std::string detail;

    bool ok() const noexcept { return status == Status::Ok; }
};

// `schedule_epochs` is filled in (from epochs) before validation. Returns
// RED:invalid-config:<field> for malformed values and NODATA:no-trainable-
// parameters when both the base and adapter are frozen.
ConfigReport validate_config(const TrainConfig & config);
std::string config_sha256(const TrainConfig & config);
// Compares every hyperparameter except the per-call epoch budget fields
// (epochs, stop_after_epoch), so a partial run can resume a longer target.
bool resume_compatible(const TrainConfig & requested,
                       const TrainConfig & checkpointed) noexcept;

// -----------------------------------------------------------------------------
// Tiny model: logits = x . base + (x . A) . B
// -----------------------------------------------------------------------------

struct Parameters {
    uint32_t feature_dim = 0;
    uint32_t num_classes = 0;
    uint32_t rank = 0;
    std::vector<double> base;       // feature_dim x num_classes, row-major
    std::vector<double> adapter_a;  // feature_dim x rank, row-major
    std::vector<double> adapter_b;  // rank x num_classes, row-major
};

std::size_t parameter_count(const Parameters & parameters) noexcept;
bool parameters_valid(const Parameters & parameters) noexcept;
std::vector<double> pack_parameters(const Parameters & parameters);
Parameters unpack_parameters(const std::vector<double> & flat, uint32_t feature_dim,
                             uint32_t num_classes, uint32_t rank);
// Deterministic seeded initialisation (base Xavier-ish, adapter small).
Parameters initial_parameters(uint32_t feature_dim, uint32_t num_classes,
                              uint32_t rank, uint32_t seed);
std::vector<double> forward_logits(const Parameters & parameters,
                                   const std::vector<double> & features);
std::string parameters_sha256(const Parameters & parameters);
bool parameters_equal_exact(const Parameters & a, const Parameters & b) noexcept;

// -----------------------------------------------------------------------------
// Differentiable objective (single seam; analytic gradient)
// -----------------------------------------------------------------------------

struct Objective {
    double ce_loss = kNoValue;
    double dpo_loss = kNoValue;
    double total_loss = kNoValue;
    // Flat gradient in pack_parameters() layout, averaged over the batch.
    std::vector<double> gradient;
};

// Frozen `reference` supplies the DPO reference margin. Empty batch -> NoData
// shaped Objective with nonfinite losses and an empty gradient.
Objective batch_objective(const Parameters & model, const Parameters & reference,
                          const std::vector<Example> & batch,
                          const TrainConfig & config);

// -----------------------------------------------------------------------------
// Metrics
// -----------------------------------------------------------------------------

struct Metrics {
    Status status = Status::NoData;
    std::string reason = "unset";
    std::size_t count = 0;
    double loss = kNoValue;               // mean cross-entropy
    double nll = kNoValue;                // == loss
    double dpo_loss = kNoValue;
    double accuracy = kNoValue;           // argmax class == label
    double preference_accuracy = kNoValue; // chosen logit > rejected logit
    double mean_margin = kNoValue;        // mean logp(chosen) - logp(rejected)
    double brier = kNoValue;              // multiclass Brier
    double ece = kNoValue;                // expected calibration error
};

Metrics evaluate(const Parameters & model, const Parameters & reference,
                 const Dataset & dataset, const std::string & split,
                 uint32_t bins, double dpo_beta = 0.5);

// -----------------------------------------------------------------------------
// Overfit / early-stop guard (pure decision, directly testable)
// -----------------------------------------------------------------------------

enum class GuardAction : int32_t { Continue = 0, EarlyStop = 1, OverfitStop = 2 };
const char * guard_action_name(GuardAction action) noexcept;
// `stale_epochs` includes the epoch just finished. An improved eval loss always
// continues; otherwise a full patience window stops, classified as overfit
// when the train loss still improved.
GuardAction guard_decide(bool train_improved, bool eval_improved,
                         uint32_t stale_epochs, uint32_t patience) noexcept;

// -----------------------------------------------------------------------------
// Checkpoints (canonical text, SHA-bound)
// -----------------------------------------------------------------------------

struct Checkpoint {
    uint32_t schema_version = kSchemaVersion;
    uint32_t epoch = 0;
    uint32_t step = 0;
    TrainConfig config;
    std::string dataset_sha256;
    Parameters parameters;
    Parameters reference;
    std::vector<double> adam_m;
    std::vector<double> adam_v;
    double best_eval_loss = kNoValue;
    uint32_t best_epoch = 0;
    uint32_t stale_epochs = 0;
    std::string weights_sha256;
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

// Parses canonical text and verifies body SHA-256, weights SHA-256 and config
// SHA-256. Malformed text -> RED:checkpoint-malformed; any digest mismatch ->
// RED:checkpoint-tamper.
CheckpointReport deserialize_checkpoint(std::string_view text);
// Structural + digest verification of an in-memory checkpoint.
CheckpointReport verify_checkpoint(const Checkpoint & checkpoint);

// -----------------------------------------------------------------------------
// Deterministic training loop
// -----------------------------------------------------------------------------

struct EpochRecord {
    uint32_t epoch = 0;
    uint32_t step = 0;
    double learning_rate = 0.0;
    double train_loss = kNoValue;
    double train_dpo_loss = kNoValue;
    double train_accuracy = kNoValue;
    double eval_loss = kNoValue;
    double eval_accuracy = kNoValue;
    double eval_ece = kNoValue;
    double eval_preference_accuracy = kNoValue;
    double grad_norm = kNoValue;  // max pre-clip batch gradient norm
};

struct TrainResult {
    Status status = Status::NoData;
    std::string token = "NODATA:uninitialized";
    std::string detail;
    Parameters parameters;
    Metrics final_eval;
    std::vector<EpochRecord> history;
    Checkpoint checkpoint;  // state at the last completed epoch
    uint32_t epochs_completed = 0;
    bool early_stopped = false;
    std::string stop_reason;
    double best_eval_loss = kNoValue;
    uint32_t best_epoch = 0;
    std::string parameters_sha256;

    bool ok() const noexcept { return status == Status::Ok; }
};

// Runs from `resume` (if any) to config.epochs, capped by stop_after_epoch.
// Identical dataset/config/seed and resume state reproduce bit-identical
// parameters. `resume` must be verified and compatible with the dataset.
TrainResult train(const Dataset & dataset, const TrainConfig & config,
                  const Checkpoint * resume = nullptr);

}  // namespace distill_train
}  // namespace cyber_llama
