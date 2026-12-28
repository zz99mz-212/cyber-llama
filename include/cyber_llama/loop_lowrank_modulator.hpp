#pragma once

// -----------------------------------------------------------------------------
// loop_lowrank_modulator.hpp - clean-room deterministic per-loop low-rank
// modulation / hyper-adapter bank prototype for looped transformers (R324).
//
// Claim boundary:
//   * Pure CLASSICAL CPU scalar arithmetic (C++17 standard library only).
//     No GPU/Vulkan kernel, no quantum algorithm, no physical time-crystal or
//     plasma claim, no speedup claim. Deterministic synthetic fixtures only; a
//     green unit test is not a live-model accuracy claim and this prototype has
//     no production llama/ggml call path yet.
//   * Adapters are additive residual modulations applied per loop:
//         delta(h) = B * (A * h)              (LowRank, rank <= rank_cap)
//                  + (gamma - 1) .* h + beta   (FiLM, identity gamma=1,beta=0)
//     for LowRank, Film or Hybrid entries. The zero/empty bank is an exact
//     identity control; a zero-factor entry is also an exact identity.
//   * The bank is bounded by rank cap, per-entry energy / operator-norm
//     budgets, bank energy budget, instantaneous delta-norm budget and output
//     state-norm budget. Guards fail closed with typed RED/NODATA statuses.
//   * Rights are default-deny (UnknownQuarantine). Add/apply/merge/EMA/
//     serialize/deserialize require Rights::Allowed.
//   * Wire format is an integrity-checked canonical binary envelope with
//     magic/version, header CRC-32, payload CRC-32 and payload SHA-256. It is
//     not a digital signature: an adversary able to rewrite bytes can also
//     recompute checksums. Tamper/truncation/malformed inputs are typed RED.
//   * Optional per-loop EMA and consensus-across-passes are deterministic
//     convex blends of flattened entry parameters.
//   * The synthetic benchmark compares per-loop low-rank specialization with
//     matched controls (plain loop, zero adapter, phase schedule only, frozen
//     static adapter, shared single adapter, FiLM arms) and reports task MSE /
//     RMS residual and effective parameter / byte cost.
//
// Integration seams (comments only; no existing files are modified):
//   * looped_transformer / llama-graph: after computing a shared core layer,
//     call AdapterBank::apply(loop_index, hidden) and add the returned delta
//     with the loop step scale. loop_commits_state() should still commit only
//     the final pass; intermediate loops use the ephemeral working latent.
//   * lora_delta: an entry's (A,B) uses the same row-major rank x cols and
//     rows x rank convention; lora_delta can own dense merge/quantization while
//     this bank owns loop-indexed scheduling and guards.
//   * adapter_runtime: the bank wire bytes / content_sha256 can be registered
//     as an adapter payload and bound to ActivationHandle/Rights policy.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace loop_mod {

inline constexpr uint32_t kFormatVersion = 1u;
inline constexpr uint32_t kReceiptVersion = 1u;
inline constexpr uint32_t kHeaderBytes = 128u;
inline constexpr std::string_view kMagic = "CLLM";

inline constexpr uint32_t kHardMaxDim = 256u;
inline constexpr uint32_t kHardMaxLoops = 64u;
inline constexpr uint32_t kHardMaxRank = 32u;
inline constexpr uint32_t kHardMaxEntries = 256u;
inline constexpr size_t kHardMaxSerializedBytes = size_t(16) << 20; // 16 MiB
inline constexpr double kHardMaxAbs = 1.0e6;

// "classical-cpu-deterministic"
const char * execution_class() noexcept;
// Explicit scope notice: synthetic, classical CPU, no quantum mechanism/claim.
const char * claim() noexcept;

// ---------------------------------------------------------------------------
// Typed status / rights / kinds
// ---------------------------------------------------------------------------

enum class Status : int32_t {
    Ok = 0,
    NoDataInvalidConfig = -1,  // NODATA:invalid-config
    NoDataEmpty = -2,          // NODATA:empty
    NoDataNonFinite = -3,      // NODATA:non-finite
    NoDataMissing = -4,        // NODATA:missing
    RedUnauthorized = -10,     // RED:unauthorized
    RedShapeMismatch = -11,    // RED:shape-mismatch
    RedRankInvalid = -12,      // RED:rank-invalid
    RedRankCap = -13,          // RED:rank-cap
    RedNormBudget = -14,       // RED:norm-budget
    RedEnergyBudget = -15,     // RED:energy-budget
    RedStateBudget = -16,      // RED:state-budget
    RedTamper = -17,           // RED:tamper
    RedTruncated = -18,        // RED:truncated
    RedChecksum = -19,         // RED:checksum
    RedMalformed = -20,        // RED:malformed
    RedConflict = -21,         // RED:conflict
    RedOverflow = -22,         // RED:overflow
    RedUnsupportedVersion = -23, // RED:unsupported-version
    RedLimitExceeded = -24,    // RED:limit-exceeded
    RedNonFinite = -25,        // RED:non-finite
};

const char * status_name(Status status) noexcept;
// Stable token: "OK", "NODATA:<reason>" or "RED:<reason>".
const char * status_token(Status status) noexcept;
bool status_is_ok(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;
bool status_is_red(Status status) noexcept;

enum class Rights : int32_t {
    UnknownQuarantine = 0, // default-deny
    Denied = 1,
    Allowed = 2,
};

const char * rights_name(Rights rights) noexcept;

enum class ModulationKind : int32_t {
    LowRank = 1, // a: rank x dim, b: dim x rank
    Film = 2,    // gamma: dim (identity 1), beta: dim (identity 0)
    Hybrid = 3,  // both LowRank and FiLM in one entry
};

const char * modulation_kind_name(ModulationKind kind) noexcept;

// How entries are selected per loop.
//   Off        : exact identity, no entry is applied.
//   PerLoop    : entries whose loop_index == current loop (additive, priority).
//   Shared     : entries with loop_index == 0 reused on every loop.
//   PhaseGated : entries whose loop_index == current loop, scaled by
//                phase_gate(config, loop_index) in [0, 1]; gate 0 is identity.
enum class ScheduleMode : int32_t {
    Off = 0,
    PerLoop = 1,
    Shared = 2,
    PhaseGated = 3,
};

const char * schedule_mode_name(ScheduleMode mode) noexcept;

// ---------------------------------------------------------------------------
// Configuration / budgets
// ---------------------------------------------------------------------------

struct Guards {
    double entry_energy_budget = 64.0;  // sum of squared params (incl gamma-1)
    double entry_norm_budget = 16.0;    // Frobenius norm of linear delta operator
    double bank_energy_budget = 256.0;  // sum over all entries
    double delta_norm_budget = 64.0;    // L2 norm of one loop's accumulated delta
    double state_norm_budget = 1024.0;  // L2 norm of output hidden state
};

struct Config {
    uint32_t dim = 16;          // [2, kHardMaxDim]
    uint32_t n_loops = 4;       // [1, kHardMaxLoops]
    uint32_t rank_cap = 4;      // [1, min(kHardMaxRank, dim)]
    uint32_t max_entries = 64;  // [1, kHardMaxEntries]
    ScheduleMode schedule = ScheduleMode::PerLoop;
    uint32_t phase_period = 4;      // >= 1
    uint32_t phase_multiplier = 1;  // >= 1
    double phase_offset = 0.0;      // finite
    double phase_threshold = 0.0;   // [0, 1]
    Guards guards;
    Rights rights = Rights::UnknownQuarantine; // default-deny
};

Status validate_config(const Config & config, std::string * reason = nullptr);
// Deterministic phase gate in [0,1]. Off -> 0; PerLoop/Shared -> 1;
// PhaseGated -> 0.5*(1+cos(2*pi*mult*(loop+1)/period + offset)), zeroed when
// below phase_threshold. Invalid config/loop returns 0 (fail closed).
double phase_gate(const Config & config, uint32_t loop_index) noexcept;

struct AdapterEntry {
    uint32_t loop_index = 0;
    ModulationKind kind = ModulationKind::LowRank;
    uint32_t rank = 0;       // required >=1 for LowRank/Hybrid, 0 for Film
    int32_t priority = 0;    // applied ascending, stable on input order
    // LowRank/Hybrid: a is rank x dim (row-major), b is dim x rank (row-major).
    std::vector<double> a;
    std::vector<double> b;
    // Film/Hybrid: gamma and beta are dim; identity is gamma=1, beta=0.
    std::vector<double> gamma;
    std::vector<double> beta;
};

Status validate_entry(const Config & config, const AdapterEntry & entry,
                      std::string * reason = nullptr);
// Sum of squares of stored modulation parameters:
//   sum(a^2) + sum(b^2) + sum((gamma-1)^2) + sum(beta^2).
double entry_energy(const AdapterEntry & entry, uint32_t dim) noexcept;
// Frobenius norm of the linear delta operator B*A + diag(gamma-1)
// (bias beta is affine and excluded). Returns +inf on malformed shapes.
double entry_operator_norm(const AdapterEntry & entry, uint32_t dim) noexcept;
uint64_t entry_param_count(const AdapterEntry & entry) noexcept;
// True when the entry's applied delta is exactly zero (A/B zero, gamma==1,
// beta==0). Malformed shapes return false.
bool entry_is_zero_modulation(const AdapterEntry & entry, uint32_t dim) noexcept;

// ---------------------------------------------------------------------------
// Hashing / checksums / receipts
// ---------------------------------------------------------------------------

std::string sha256_hex(const uint8_t * data, size_t size);
std::string sha256_hex(std::string_view data);
uint32_t crc32_bytes(const uint8_t * data, size_t size);

struct Receipt {
    uint32_t version = kReceiptVersion;
    uint64_t sequence = 0;
    std::string operation;
    Status status = Status::NoDataInvalidConfig;
    std::string detail;
    uint32_t dim = 0;
    uint32_t n_loops = 0;
    uint32_t rank_cap = 0;
    uint32_t entries = 0;
    uint64_t param_count = 0;
    uint64_t payload_bytes = 0;
    double bank_energy = 0.0;
    double delta_norm = 0.0;
    double state_norm = 0.0;
    uint32_t loop_index = 0;
    uint32_t applied_entries = 0;
    bool identity_exact = false;
    std::string content_sha256;
    std::string digest; // SHA-256 over canonical receipt text
};

std::string canonical_receipt(const Receipt & receipt);
bool verify_receipt(const Receipt & receipt) noexcept;

// ---------------------------------------------------------------------------
// Adapter bank
// ---------------------------------------------------------------------------

struct ApplyResult {
    Status status = Status::NoDataInvalidConfig;
    std::vector<double> out; // empty on failure; bitwise input on identity
    double delta_norm = 0.0;
    uint32_t applied_entries = 0;
    bool identity_exact = false;
    Receipt receipt;
    bool ok() const noexcept { return status == Status::Ok; }
};

class AdapterBank {
public:
    AdapterBank();
    explicit AdapterBank(const Config & config);

    bool valid() const noexcept { return config_ok_; }
    Status status() const noexcept { return config_status_; }
    const std::string & invalid_reason() const noexcept { return config_reason_; }
    const Config & config() const noexcept { return config_; }
    uint64_t sequence() const noexcept { return sequence_; }

    // Mutating operations are atomic on failure and return a sealed receipt.
    Status add_entry(const AdapterEntry & entry, Receipt * receipt = nullptr);
    Status clear(Receipt * receipt = nullptr);
    // Additive delta merge/composition of another compatible bank. Entries are
    // combined and applied in ascending priority, stable order on ties.
    Status merge_from(const AdapterBank & other, Receipt * receipt = nullptr);
    // Optional per-loop EMA: blend the unique entry for loop_index with the
    // incoming entry of the same kind/shape: theta <- decay*theta+(1-decay)*new.
    // If the loop has no entry yet, incoming is inserted (validated).
    Status ema_update(uint32_t loop_index, const AdapterEntry & incoming,
                      double decay, Receipt * receipt = nullptr);
    // Optional consensus across passes: for `passes` iterations blend every
    // entry toward their parameter mean: theta <- (1-w)*theta + w*mean.
    // Requires all entries to share kind/rank/vector lengths.
    Status consensus_update(double weight, uint32_t passes,
                            Receipt * receipt = nullptr);

    // Apply the scheduled modulation at one loop index:
    // out = h + accumulated delta. Guard failure leaves *out unchanged in the
    // status-returning overload and clears ApplyResult::out.
    ApplyResult apply(uint32_t loop_index, const std::vector<double> & h);
    Status apply(uint32_t loop_index, const std::vector<double> & h,
                 std::vector<double> * out, Receipt * receipt = nullptr);

    size_t entry_count() const noexcept { return entries_.size(); }
    const std::vector<AdapterEntry> & entries() const noexcept { return entries_; }
    uint64_t param_count() const noexcept;
    uint64_t effective_bytes_f32() const noexcept; // param_count * 4
    double bank_energy() const noexcept;
    double max_operator_norm() const noexcept;
    bool zero_modulation() const noexcept; // Off, empty, or all-zero entries
    std::string content_sha256() const;

private:
    Receipt make_receipt(const char * operation, Status status) const;
    void sort_entries();
    Status add_entry_internal(const AdapterEntry & entry);

    Config config_;
    bool config_ok_ = false;
    Status config_status_ = Status::NoDataInvalidConfig;
    std::string config_reason_;
    std::vector<AdapterEntry> entries_;
    uint64_t sequence_ = 0;
};

// ---------------------------------------------------------------------------
// Canonical binary serialization / deserialization
// ---------------------------------------------------------------------------

struct SerializeResult {
    Status status = Status::NoDataInvalidConfig;
    std::vector<uint8_t> bytes;
    std::string sha256; // SHA-256 of the complete envelope (header + payload)
    Receipt receipt;
    bool ok() const noexcept { return status == Status::Ok; }
};

struct DeserializeResult {
    Status status = Status::NoDataInvalidConfig;
    AdapterBank bank;
    Receipt receipt;
    bool ok() const noexcept { return status == Status::Ok; }
};

SerializeResult serialize_bank(const AdapterBank & bank);
DeserializeResult deserialize_bank(const uint8_t * data, size_t size);
DeserializeResult deserialize_bank(const std::vector<uint8_t> & bytes);

// ---------------------------------------------------------------------------
// Deterministic synthetic looped-core benchmark
// ---------------------------------------------------------------------------

enum class SyntheticTask : int32_t {
    AlternatingStages = 0, // two alternating rank-2 diagonal stages per loop
    RotationStages = 1,    // alternating rank-2 planar rotations (off-diagonal)
    LoopUniform = 2,       // same rank-2 planar rotation on every loop (parity)
};

const char * synthetic_task_name(SyntheticTask task) noexcept;

enum class BenchMode : int32_t {
    PlainLoop = 0,
    ZeroAdapter = 1,
    PhaseScheduleOnly = 2,
    FrozenStaticAdapter = 3,
    SharedAdapter = 4,
    PerLoopAdapter = 5,
    SharedFilm = 6,
    PerLoopFilm = 7,
};

const char * bench_mode_name(BenchMode mode) noexcept;

struct BenchConfig {
    SyntheticTask task = SyntheticTask::AlternatingStages;
    BenchMode mode = BenchMode::PerLoopAdapter;
    uint32_t dim = 8;          // [4, 32]
    uint32_t n_loops = 4;      // [2, 16]
    uint32_t rank_cap = 2;     // [1, min(4, dim)]
    uint32_t train_samples = 64; // >= dim, <= 256
    uint32_t eval_samples = 32;  // [4, 256]
    uint64_t seed = 0x9e3779b97f4a7c15ULL;
};

Status validate_bench_config(const BenchConfig & config,
                             std::string * reason = nullptr);

struct BenchResult {
    Status status = Status::NoDataInvalidConfig;
    SyntheticTask task = SyntheticTask::AlternatingStages;
    BenchMode mode = BenchMode::PlainLoop;
    uint32_t dim = 0;
    uint32_t n_loops = 0;
    uint32_t rank_cap = 0;
    uint32_t train_samples = 0;
    uint32_t eval_samples = 0;
    double train_mse = 0.0;
    double eval_mse = 0.0;
    double eval_rms = 0.0;
    double plain_reference_mse = 0.0;
    double bank_energy = 0.0;
    uint64_t param_count = 0;
    uint64_t effective_bytes_f32 = 0;
    uint64_t wire_bytes = 0;
    uint32_t bank_entries = 0;
    bool guards_ok = false;
    Receipt receipt;
    bool ok() const noexcept { return status == Status::Ok; }
};

BenchResult run_synthetic_task(const BenchConfig & config);

} // namespace loop_mod
} // namespace cyber_llama
