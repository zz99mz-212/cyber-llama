#pragma once

// -----------------------------------------------------------------------------
// Deterministic online KV-compression policy selector / tuner (R189 prototype).
//
// Chooses a KV-cache compression configuration per layer from a finite,
// explicit candidate set:
//   - lossless (exact baseline),
//   - naive scalar quantization at a bit width,
//   - spectral / low-component projection,
//   - tensor (TT-style) rank budget,
//   - plain low-rank budget,
//   - explicit reconstruction-error budget,
//   - salience-based eviction budget.
//
// Every candidate has a deterministic cost model: per-token bytes, per-layer
// and total VRAM, latency, estimated reconstruction error and estimated quality.
// The controller consumes telemetry (reconstruction error, attention-KL proxy,
// drift, acceptance, quality violations, current VRAM/latency), validates it
// with typed absence, and then runs a bounded bandit:
//   - UCB exploitation + decaying epsilon exploration,
//   - recency-decayed arm rewards,
//   - hysteresis + minimum dwell to avoid oscillation,
//   - a hard quality floor and hard VRAM/latency safety guards,
//   - a bounded multiplicative e-process safety gate,
//   - conservative fallback to the lossless arm.
// Per-layer and global VRAM/error budgets are enforced on every selection.
//
// Config strings, decision receipts and digests are canonical and
// deterministic (self-contained FIPS 180-4 SHA-256, lowercase hex). A receipt
// that does not verify is reported as NODATA:tampered-receipt.
//
// This is a classical CPU control loop over synthetic/telemetry inputs. It
// makes no claim about real model quality, and no quantum algorithm, quantum
// speedup or hardware claim is made.
//
// Dependencies: C++17 standard library only.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvtune {

// -----------------------------------------------------------------------------
// Self-contained FIPS 180-4 SHA-256 (clean-room)
// -----------------------------------------------------------------------------

// Computes the raw 32-byte SHA-256 digest of [data, data + len).
// When len == 0, data may be nullptr (hashes the empty message).
void sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]);

// Formats a 32-byte digest as 64 lowercase hexadecimal characters.
std::string hex_digest(const uint8_t digest[32]);

// Computes SHA-256 over the given bytes and returns 64 lowercase hex chars.
std::string sha256_hex(const std::string & bytes);

// -----------------------------------------------------------------------------
// Candidate configuration
// -----------------------------------------------------------------------------

enum class KvCompressionKind : uint8_t {
    Lossless     = 0, // exact baseline
    NaiveQuant   = 1, // per-block scalar quantization at quant_bits
    Spectral     = 2, // keep spectral_components of head_dim
    Tensor       = 3, // tensor-train style rank budget
    Rank         = 4, // plain low-rank budget
    ErrorBudget  = 5, // target reconstruction error
    SalienceEvict = 6, // evict low-salience tokens
};

const char * kv_compression_kind_name(KvCompressionKind kind) noexcept;

struct KvCompressionConfig {
    KvCompressionKind kind = KvCompressionKind::Lossless;
    uint8_t  quant_bits          = 0;   // NaiveQuant: 2..16
    uint32_t rank                = 0;   // Tensor/Rank: >= 1
    uint32_t spectral_components = 0;   // Spectral: >= 1
    double   error_budget        = 0.0; // ErrorBudget: (0, 1]
    double   salience_threshold  = 0.0; // SalienceEvict: [0, 1]
    uint32_t evict_tokens        = 0;   // SalienceEvict: >= 1
};

bool operator==(const KvCompressionConfig & a, const KvCompressionConfig & b) noexcept;
bool operator!=(const KvCompressionConfig & a, const KvCompressionConfig & b) noexcept;

// Kind-aware field validation. Lossless ignores the other fields.
bool kv_compression_config_valid(const KvCompressionConfig & cfg) noexcept;

// Canonical "key=value;..." bytes and their SHA-256 digest ("sha256:<hex>").
std::string kv_compression_config_canonical(const KvCompressionConfig & cfg);
std::string kv_compression_config_digest(const KvCompressionConfig & cfg);

// -----------------------------------------------------------------------------
// Workload shape and deterministic cost model
// -----------------------------------------------------------------------------

struct KvWorkloadShape {
    uint32_t layers        = 32;
    uint32_t heads         = 32;
    uint32_t head_dim      = 128;
    uint32_t context_tokens = 4096;
};

// Lossless KV bytes per token per layer: 2 (K and V) * heads * head_dim * 2B.
uint64_t kv_lossless_bytes_per_token(const KvWorkloadShape & shape) noexcept;

struct KvCostEstimate {
    uint64_t bytes_per_token     = 0;
    uint64_t layer_vram_bytes    = 0; // one layer at context_tokens
    uint64_t total_vram_bytes    = 0; // all layers at context_tokens
    double   latency_us_per_token = 0.0;
    double   estimated_error     = 0.0; // relative reconstruction error
    double   estimated_quality   = 1.0; // 1 - estimated_error
    double   compression_ratio   = 1.0; // lossless bytes / compressed bytes
};

// Deterministic closed-form estimate for one config under one shape. It is a
// model, not a measurement; callers must feed real telemetry to the tuner.
KvCostEstimate kv_estimate_cost(
        const KvCompressionConfig & cfg,
        const KvWorkloadShape & shape) noexcept;

// -----------------------------------------------------------------------------
// Budgets and telemetry
// -----------------------------------------------------------------------------

struct KvBudget {
    uint64_t global_vram_bytes       = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    uint64_t per_layer_vram_bytes    = 256ULL * 1024ULL * 1024ULL;
    double   global_error_ceiling    = 0.20;
    double   per_layer_error_ceiling = 0.12;
    double   latency_budget_us      = 5000.0;
};

struct KvTelemetry {
    bool     present             = true;
    uint64_t sample_count        = 0;
    double   reconstruction_error = 0.0; // relative, [0, 1]
    double   attention_kl        = 0.0; // attention-KL proxy, >= 0
    double   drift               = 0.0; // distribution drift proxy, [0, 1]
    double   acceptance          = 1.0; // [0, 1]
    uint32_t quality_violations  = 0;
    uint64_t current_vram_bytes  = 0;
    double   current_latency_us  = 0.0;
};

// -----------------------------------------------------------------------------
// Typed status
// -----------------------------------------------------------------------------

enum class KvTunerStatus : int32_t {
    Ok                  = 0,
    FallbackLossless    = 1,
    RedQualityFloor     = 2,
    RedSafety           = 3,
    RedUnsafe           = 4,
    NoDataMissing       = -1,
    NoDataNonFinite     = -2,
    NoDataInsufficient  = -3,
    NoDataInvalid       = -4,
    NoDataUnsafe        = -5,
    NoDataTampered      = -6,
    InvalidConfig       = -7,
};

// Stable reason token: "OK", "OK:...", "RED:..." or "NODATA:...".
const char * kv_tuner_status_reason(KvTunerStatus status) noexcept;

// True for Ok and FallbackLossless (a usable decision was produced).
inline bool kv_tuner_status_ok(KvTunerStatus status) {
    return status == KvTunerStatus::Ok || status == KvTunerStatus::FallbackLossless;
}

// Execution-class tag; never contains a quantum claim.
const char * kv_tuner_execution_class() noexcept;

// -----------------------------------------------------------------------------
// Tuner configuration
// -----------------------------------------------------------------------------

struct KvTunerConfig {
    KvWorkloadShape shape{};
    KvBudget        budget{};

    uint32_t min_samples             = 2;
    double   exploration_c           = 0.25;
    double   exploration_decay       = 0.02;
    double   reward_decay            = 0.85;
    double   hysteresis_margin       = 0.08;
    uint32_t dwell_steps             = 3;
    double   epsilon0                = 0.10;
    double   epsilon_decay           = 0.02;

    // Hard quality floor and telemetry ceilings.
    double   quality_floor           = 0.75;
    double   error_ceiling           = 0.10;
    double   attention_kl_ceiling    = 0.06;
    double   drift_ceiling           = 0.15;
    double   min_acceptance          = 0.60;
    uint32_t max_quality_violations  = 0;

    // Conservative predicted-quality guard applied before an arm can be
    // selected. assumed_sensitivity is the initial 0 (tolerant) .. 1 (brittle)
    // guess; the controller adapts a per-layer estimate from telemetry. An arm
    // must predict at least quality_floor + quality_margin.
    double   assumed_sensitivity     = 0.50;
    double   quality_margin          = 0.05;

    // Reward shaping: quality + compression bonus - latency penalty.
    double   compression_weight      = 0.30;
    double   latency_weight          = 0.20;

    // Bounded e-process safety gate.
    double   e_safe_factor           = 1.10;
    double   e_breach_factor         = 0.10;
    double   e_fallback_threshold    = 0.50;
    uint32_t safety_cooldown         = 3;
    // An arm quarantined by the e-process is retried after this many steps so
    // that a changed sensitivity estimate can rehabilitate it.
    uint32_t quarantine_steps        = 24;

    uint64_t seed                    = 0x9E3779B97F4A7C15ULL;
};

// Validates the config. On failure, *reason (when non-null) is a stable tag.
bool kv_tuner_config_valid(const KvTunerConfig & cfg, const char ** reason = nullptr) noexcept;

// -----------------------------------------------------------------------------
// Decisions and receipts
// -----------------------------------------------------------------------------

struct KvTunerDecision {
    KvTunerStatus        status           = KvTunerStatus::NoDataMissing;
    bool                 allowed          = false; // safe to execute this config
    bool                 accepted_telemetry = false;
    bool                 used_fallback    = false;
    const char         * reason           = "NODATA:missing-telemetry";
    uint32_t             arm              = 0;
    uint32_t             layer            = 0;
    KvCompressionConfig  config{};
    KvCostEstimate       estimate{};
    uint64_t             step             = 0;
    double               quality_observed = 0.0;
    std::string          telemetry_digest;
    std::string          config_digest;
    std::string          receipt_digest;
    const char         * execution_class  = "classical-cpu-deterministic-synthetic";
};

// Canonical receipt bytes (does not include receipt_digest itself).
std::string kv_decision_receipt_canonical(const KvTunerDecision & decision);

// Recomputes config and receipt digests and compares them.
bool kv_verify_decision_receipt(const KvTunerDecision & decision);

// Ok when the receipt verifies, NoDataTampered otherwise.
KvTunerStatus kv_decision_integrity_status(const KvTunerDecision & decision);

// -----------------------------------------------------------------------------
// Online controller
// -----------------------------------------------------------------------------

struct KvArmSnapshot {
    uint32_t layer          = 0;
    uint32_t arm            = 0;
    KvCompressionConfig config{};
    uint64_t pulls          = 0;
    double   mean_reward    = 0.0;
    double   e_value        = 1.0;
    uint64_t safety_breaches = 0;
    uint64_t last_pull_step = 0;
    bool     quarantined    = false;
    bool     active         = false;
};

class OnlineKvCompressionTuner {
public:
    explicit OnlineKvCompressionTuner(KvTunerConfig cfg = {});

    bool config_valid() const noexcept { return config_valid_; }
    const char * config_error() const noexcept { return config_error_; }
    const KvTunerConfig & config() const noexcept { return cfg_; }

    const std::vector<KvCompressionConfig> & candidates() const noexcept { return candidates_; }
    uint32_t lossless_arm() const noexcept { return lossless_arm_; }
    uint32_t layer_count() const noexcept { return static_cast<uint32_t>(layers_.size()); }

    // Active config for a layer (lossless before the first accepted decision).
    KvCompressionConfig active_config(uint32_t layer) const;

    // One online step. Valid telemetry updates the active arm, runs the safety
    // gate, and selects the next arm for `layer`. Invalid telemetry is rejected
    // with typed NODATA and leaves learning state intact.
    KvTunerDecision decide(const KvTelemetry & telemetry, uint32_t layer = 0);

    uint64_t step_count() const noexcept { return step_; }
    uint64_t accepted_count() const noexcept { return accepted_; }
    uint64_t rejected_count() const noexcept { return rejected_; }
    uint64_t fallback_count() const noexcept { return fallbacks_; }
    uint32_t active_arm(uint32_t layer) const;
    uint32_t cooldown_remaining() const noexcept { return cooldown_remaining_; }

    // Decaying exploration probability used at a given accepted step.
    double epsilon_at(uint64_t step) const noexcept;

    std::vector<KvArmSnapshot> snapshot() const;

private:
    struct ArmState {
        uint64_t pulls = 0;
        double   mean_reward = 0.0;
        double   e_value = 1.0;
        uint64_t safety_breaches = 0;
        uint64_t last_pull_step = 0;
        uint64_t retry_after_step = 0;
    };
    struct LayerState {
        uint32_t active_arm = 0;
        bool     has_active = false;
        uint64_t last_switch_step = 0;
        uint64_t selected_bytes = 0;
        double   sensitivity_estimate = 0.5;
        std::vector<ArmState> arms;
    };

    KvTunerConfig              cfg_;
    bool                       config_valid_ = true;
    const char               * config_error_ = "OK";
    std::vector<KvCompressionConfig> candidates_;
    uint32_t                   lossless_arm_ = 0;
    std::vector<LayerState>    layers_;

    uint64_t step_ = 0;
    uint64_t accepted_ = 0;
    uint64_t rejected_ = 0;
    uint64_t fallbacks_ = 0;
    uint64_t global_selected_bytes_ = 0;
    uint32_t cooldown_remaining_ = 0;
    uint64_t rng_state_ = 1;

    void build_candidates();
    uint64_t next_random();
    bool eligible_under_budget(
            const KvCompressionConfig & cand,
            const KvCostEstimate & est,
            uint32_t layer) const;
    uint32_t select_arm(uint32_t layer);
    void commit_selection(uint32_t layer, uint32_t arm);
    KvTunerDecision make_decision(
            KvTunerStatus status,
            bool allowed,
            bool accepted,
            bool fallback,
            const char * reason,
            uint32_t arm,
            uint32_t layer,
            const KvTelemetry & telemetry,
            double quality_observed);
    KvTunerDecision fallback_decision(
            KvTunerStatus status,
            uint32_t layer,
            const KvTelemetry & telemetry,
            double quality_observed);
};

// -----------------------------------------------------------------------------
// Matched controls (same telemetry validation, no adaptation)
// -----------------------------------------------------------------------------

// Fixed-rung control: always returns the same config and never learns.
class StaticRungControl {
public:
    explicit StaticRungControl(KvCompressionConfig fixed = {});

    KvTunerDecision decide(
            const KvTelemetry & telemetry,
            const KvTunerConfig & cfg = {},
            uint32_t layer = 0) const;

    const KvCompressionConfig & config() const noexcept { return fixed_; }

private:
    KvCompressionConfig fixed_;
};

// Always-lossless control: a StaticRungControl pinned to the exact baseline.
class AlwaysLosslessControl {
public:
    KvTunerDecision decide(
            const KvTelemetry & telemetry,
            const KvTunerConfig & cfg = {},
            uint32_t layer = 0) const;
};

// -----------------------------------------------------------------------------
// Synthetic closed-loop trace evaluation
// -----------------------------------------------------------------------------

// One environment step. The response model below is SYNTHETIC: it derives
// telemetry from the deterministic cost estimate plus the step's sensitivity
// and injected drift. It is not a measurement of any model.
struct KvTraceStep {
    uint32_t layer                = 0;
    uint32_t sample_count         = 8;
    double   attention_sensitivity = 0.25; // 0 tolerant .. 1 brittle
    double   drift_event          = 0.0;   // injected drift
    uint64_t vram_base_bytes      = 0;
    double   latency_base_us      = 0.0;
};

struct KvTrace {
    std::vector<KvTraceStep> steps;
};

// Synthetic telemetry response for a config under a trace step.
KvTelemetry kv_simulate_telemetry(
        const KvCompressionConfig & cfg,
        const KvWorkloadShape & shape,
        const KvTraceStep & step,
        const KvTunerConfig & tuner_cfg = {});

struct KvRunSummary {
    uint64_t steps            = 0;
    uint64_t accepted         = 0;
    uint64_t rejected         = 0;
    uint64_t fallbacks        = 0;
    uint64_t switches         = 0;
    // Counts executed NON-lossless configs whose observed quality is below the
    // hard floor. The exact lossless baseline is never blamed for an
    // environment-induced quality drop (for example injected drift).
    uint64_t quality_floor_violations = 0;
    uint64_t vram_violations  = 0;
    uint64_t peak_global_vram_bytes = 0;
    double   mean_quality     = 0.0;
    double   mean_compression_ratio = 1.0;
    double   mean_latency_us  = 0.0;
    uint32_t distinct_configs = 0;
    std::string final_receipt_digest;
    std::vector<KvTunerDecision> decisions;
};

KvRunSummary kv_run_tuner_trace(OnlineKvCompressionTuner & tuner, const KvTrace & trace);
KvRunSummary kv_run_static_trace(
        const StaticRungControl & control,
        const KvTrace & trace,
        const KvTunerConfig & cfg = {});
KvRunSummary kv_run_lossless_trace(
        const KvTrace & trace,
        const KvTunerConfig & cfg = {});

} // namespace kvtune
} // namespace cyber_llama
