#pragma once

// -----------------------------------------------------------------------------
// Deterministic bounded online autotuner (R110 clean-room prototype).
//
// Telemetry-driven policy over a small, safe, finite candidate set of
// inference/scheduler/hop parameters. Purely classical CPU control logic:
//   - typed telemetry validation (missing / non-finite / insufficient /
//     tainted / out-of-domain => typed NODATA, no state mutation),
//   - deterministic UCB exploitation + decaying epsilon exploration +
//     recency decay on arm rewards,
//   - hysteresis + minimum dwell to prevent oscillation,
//   - hard safety bounds and resource-fit filter for every candidate,
//   - bounded multiplicative e-process safety gate with conservative fallback,
//   - canonical config and receipt digest strings (FNV-1a 64, non-cryptographic).
//
// No live benchmark is performed here. Callers feed observed telemetry and
// execute the returned parameter set. Classical only: no quantum claim.
// -----------------------------------------------------------------------------

#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace autotune {

enum class KvCodec : uint8_t {
    LosslessCkv2 = 0,
    MpsLowRank   = 1,
};

const char * kv_codec_name(KvCodec codec) noexcept;

struct TunerParams {
    uint32_t max_slots       = 4;
    uint32_t max_parallel    = 2;
    uint32_t context_tokens  = 4096;
    uint32_t loop_passes     = 2;
    KvCodec  kv_codec        = KvCodec::LosslessCkv2;
    uint32_t threads         = 8;
    uint32_t ccx_hint        = 0;
    uint32_t hop_budget      = 2;
};

bool operator==(const TunerParams & a, const TunerParams & b) noexcept;

struct SafeBounds {
    uint32_t min_slots           = 1;
    uint32_t max_slots           = 8;
    uint32_t min_parallel        = 1;
    uint32_t max_parallel        = 8;
    uint32_t min_context_tokens  = 512;
    uint32_t max_context_tokens  = 32768;
    uint32_t min_loop_passes     = 1;
    uint32_t max_loop_passes     = 8;
    uint32_t min_hop_budget      = 0;
    uint32_t max_hop_budget      = 8;
    uint32_t min_threads         = 1;
    uint32_t max_threads         = 64;
    uint32_t max_ccx_hints       = 4; // ccx_hint in [0, max_ccx_hints - 1]
    KvCodec  max_kv_codec        = KvCodec::MpsLowRank;
    uint64_t min_vram_headroom_bytes = 256ULL * 1024ULL * 1024ULL;
    uint64_t min_ram_headroom_bytes  = 256ULL * 1024ULL * 1024ULL;
    double   max_kv_ratio        = 0.90;
    double   max_p95_latency_ms  = 1500.0;
    uint32_t max_queue_depth     = 32;
    uint32_t max_errors          = 4;
};

struct Telemetry {
    bool     present             = true;
    uint64_t sample_count        = 0;
    double   latency_p50_ms      = 0.0;
    double   latency_p95_ms      = 0.0;
    double   tokens_per_sec      = 0.0;
    uint64_t vram_headroom_bytes = 0;
    uint64_t ram_headroom_bytes  = 0;
    double   kv_ratio            = 0.0;
    uint32_t loop_depth          = 0;
    uint32_t hop_depth           = 0;
    uint32_t queue_depth         = 0;
    uint32_t error_count         = 0;
    uint32_t nodata_count        = 0;
    uint32_t safety_violations   = 0;
};

enum class AutotuneStatus : int32_t {
    Ok                  = 0,
    FallbackSafety      = 1,
    NoDataMissing       = -1,
    NoDataNonFinite     = -2,
    NoDataInsufficient  = -3,
    NoDataTainted       = -4,
    NoDataUnsafe        = -5,
    NoDataNoSafeArm     = -6,
    InvalidConfig       = -7,
};

const char * autotune_status_reason(AutotuneStatus status) noexcept;
const char * autotune_execution_class() noexcept;

struct ResourceEstimate {
    uint64_t vram_bytes = 0;
    uint64_t ram_bytes  = 0;
};

ResourceEstimate estimate_resources(const TunerParams & params) noexcept;
bool params_within_bounds(const TunerParams & params, const SafeBounds & bounds) noexcept;
bool params_safe_for_telemetry(
        const TunerParams & params,
        const Telemetry & telemetry,
        const SafeBounds & bounds) noexcept;
double telemetry_score(const Telemetry & telemetry) noexcept;

struct TunerConfig {
    SafeBounds bounds{};
    uint32_t   min_samples            = 2;
    uint32_t   max_nodata_count       = 0;
    double     exploration_c          = 0.25;
    double     exploration_decay      = 0.02;
    double     reward_decay           = 0.85;
    double     hysteresis_margin      = 0.08;
    uint32_t   dwell_steps            = 2;
    double     epsilon0               = 0.10;
    double     epsilon_decay          = 0.02;
    uint32_t   safety_cooldown        = 3;
    double     e_safe_factor          = 1.10;
    double     e_breach_factor        = 0.10;
    double     e_fallback_threshold   = 0.50;
    uint64_t   seed                   = 0x9E3779B97F4A7C15ULL;
};

struct Decision {
    AutotuneStatus status = AutotuneStatus::NoDataMissing;
    bool           allowed = false;       // false => do not execute/learn
    bool           accepted_telemetry = false;
    bool           used_fallback = false; // conservative params returned
    const char   * reason = "NODATA:missing-telemetry";
    uint32_t       arm = 0;
    TunerParams    params{};
    uint64_t       step = 0;
    std::string    config_digest;
    std::string    receipt_digest;
    const char   * execution_class = "classical-cpu-deterministic";

    // Conservative parameters may still be safe on NODATA, but allowed=false
    // tells the caller not to treat the rejection as an autotune decision.
};

struct TelemetryValidation {
    AutotuneStatus status = AutotuneStatus::Ok;
    const char   * reason = "OK";
    bool           ok = false;
};

TelemetryValidation validate_telemetry(
        const Telemetry & telemetry,
        const TunerConfig & cfg) noexcept;

struct ArmSnapshot {
    uint32_t    arm = 0;
    TunerParams params{};
    uint64_t    pulls = 0;
    double      mean_reward = 0.0;
    double      e_value = 1.0;
    uint64_t    safety_breaches = 0;
    bool        quarantined = false;
    bool        eligible_under_last_telemetry = false;
};

class OnlineAutotuner {
public:
    explicit OnlineAutotuner(TunerConfig cfg = {});

    bool config_valid() const noexcept { return config_valid_; }
    const char * config_error() const noexcept { return config_error_; }
    const TunerConfig & config() const noexcept { return cfg_; }

    const std::vector<TunerParams> & candidates() const noexcept { return candidates_; }
    uint32_t conservative_arm() const noexcept { return conservative_arm_; }
    TunerParams conservative_params() const noexcept { return candidates_[conservative_arm_]; }

    // One online step. `telemetry` describes the most recently executed arm (or
    // baseline context on the first accepted call). Valid telemetry updates the
    // active arm, runs the safety gate, and selects the next arm. Invalid
    // telemetry is rejected with typed NODATA and leaves learning state intact.
    Decision decide(const Telemetry & telemetry);

    uint64_t step_count() const noexcept { return step_; }
    uint64_t accepted_count() const noexcept { return accepted_; }
    uint64_t rejected_count() const noexcept { return rejected_; }
    uint64_t safety_fallbacks() const noexcept { return safety_fallbacks_; }
    uint32_t active_arm() const noexcept { return active_arm_; }
    bool has_active_arm() const noexcept { return has_active_; }
    uint32_t cooldown_remaining() const noexcept { return cooldown_remaining_; }

    std::vector<ArmSnapshot> snapshot() const;

    // Deterministic canonical digest helpers (FNV-1a 64, 16 hex chars,
    // prefixed "fnv1a64:"). Stable across runs and platforms.
    static std::string canonical_digest_hex(const std::string & canonical_bytes);
    static std::string params_digest(const TunerParams & params);

private:
    TunerConfig              cfg_;
    bool                     config_valid_ = true;
    const char             * config_error_ = "OK";
    std::vector<TunerParams> candidates_;
    uint32_t                 conservative_arm_ = 0;

    struct ArmState {
        uint64_t pulls = 0;
        double   mean_reward = 0.0;
        double   e_value = 1.0;
        uint64_t safety_breaches = 0;
        uint64_t last_pull_step = 0;
    };
    std::vector<ArmState> arms_;

    uint64_t step_ = 0;
    uint64_t accepted_ = 0;
    uint64_t rejected_ = 0;
    uint64_t safety_fallbacks_ = 0;
    uint32_t active_arm_ = 0;
    bool     has_active_ = false;
    uint32_t cooldown_remaining_ = 0;
    uint64_t last_switch_step_ = 0;
    uint64_t rng_state_ = 1;
    double   reward_scale_ = 1.0;

    void build_candidates();
    bool telemetry_safety_breach(const Telemetry & tel) const noexcept;
    double reward_of(const Telemetry & tel) const noexcept;
    double ucb_score(uint32_t arm, uint64_t step) const noexcept;
    double epsilon_at(uint64_t step) const noexcept;
    uint64_t next_random();
    Decision make_decision(
            AutotuneStatus status,
            bool allowed,
            bool accepted,
            bool fallback,
            const char * reason,
            uint32_t arm,
            const Telemetry & telemetry);
};

// Matched static-control baseline: always returns the same fixed parameters
// (default: conservative safe config) and never learns. Telemetry validation
// is shared with the tuner so comparisons use the same accepted samples.
class StaticControlBaseline {
public:
    explicit StaticControlBaseline(TunerParams fixed = {});
    Decision decide(const Telemetry & telemetry, const TunerConfig & cfg = {}) const;
    const TunerParams & params() const noexcept { return fixed_; }

private:
    TunerParams fixed_;
};

} // namespace autotune
} // namespace cyber_llama
