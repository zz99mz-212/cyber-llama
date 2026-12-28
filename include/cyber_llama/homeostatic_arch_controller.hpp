// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (this lane, module homeostatic_arch_controller; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from the repository's own headers, the frozen N6 pre-registration and standard mathematics; no third-party code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// homeostatic_arch_controller.hpp - deterministic closed-loop controller for
// heterogeneous local-model fleets under geometry/resource/thermal constraints.
//
// CLASSICAL CPU ONLY. No quantum algorithm or speedup claim, no physical
// spacetime claim, no live-model quality claim. All model/task/thermal numbers
// used by the R&D driver and the unit tests are SYNTHETIC fixtures. This module
// composes existing prototypes:
//   - model_tier_router  (difficulty estimate + dynamic/static policy proposals)
//   - dynamic_arch       (architecture descriptors/probes)
//   - resource_planner   (KV geometry + VRAM/slot admission)
//   - thermal_power_governor (hysteretic thermal/power admission)
//   - adaptive_loop_policy   (per-row loop depth/mode allocation)
//   - calibration        (online temperature scaling of predicted success)
// and adds the missing time-scale separation:
//   * FAST (per request): geometry-aware feasible model selection with a
//     router proposal, online competence/exploration ranking, residency
//     hysteresis (to avoid model-switch thrash), loop compute allocation under
//     a per-request eval budget, thermal admission and fail-closed budgets.
//   * SLOW (per 20-request window): sliding-window temperature calibration of
//     predicted success, and a bounded PI + deadband + slew-rate homeostatic
//     eval_scale controller targeting a declared error setpoint.
//
// No global state, no wall-clock reads, no threads, no runtime RNG. Every
// decision is deterministic and sealed with a canonical SHA-256 digest that
// verify_decision() recomputes to detect tampering. The module has NO production
// call path (no inference_engine/server seam).
// -----------------------------------------------------------------------------

#include "cyber_llama/adaptive_loop_policy.hpp"
#include "cyber_llama/calibration.hpp"
#include "cyber_llama/dynamic_arch.hpp"
#include "cyber_llama/model_tier_router.hpp"
#include "cyber_llama/resource_planner.hpp"
#include "cyber_llama/thermal_power_governor.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyber_llama {
namespace homeo {

inline constexpr uint32_t kReceiptVersion = 1u;
inline constexpr uint32_t kMaxModels = 16u;
inline constexpr uint32_t kMaxFamilies = 16u;

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * execution_class() noexcept;
// Honest prototype scope statement.
const char * claim_notice() noexcept;
const char * scope_note() noexcept;

std::string sha256_hex(const std::string & text);

enum class Status : int32_t {
    Ok = 0,
    InvalidConfig = -1,
    InvalidRequest = -2,
    NoModels = -3,
    Refused = -4,
    TamperDetected = -5,
};

const char * status_reason(Status status) noexcept;

enum class Mode : uint8_t {
    Homeostatic = 0,
    StaticTier = 1,
    FixedSmall = 2,
    FixedLarge = 3,
    UniformBudget = 4,
    NoAdaptation = 5,
    RandomSelection = 6,
    Oracle = 7,
};

const char * mode_name(Mode mode) noexcept;
bool mode_valid(Mode mode) noexcept;

enum class Admission : uint8_t {
    Admitted = 0,
    GeometryInfeasible = 1,
    ThermalDenied = 2,
    ThermalTrip = 3,
    EvalBudget = 4,
    ByteBudget = 5,
    TimeBudget = 6,
    NoModel = 7,
    InvalidRequest = 8,
    PolicyRefused = 9,
};

const char * admission_name(Admission admission) noexcept;
bool admission_is_failure(Admission admission) noexcept;

// A model geometry + routing capability descriptor. The controller probes
// `arch` with DynamicArchRegistry::builtin() and derives KV geometry through
// resource_planner::kv_shape_from_descriptor; callers do not supply KV bytes.
struct ModelProfile {
    tier_router::ModelCapability capability;
    dynarch::ArchDescriptor arch;
    uint64_t weights_bytes = 0; // resident weights in bytes, > 0
    double load_ms = 0.0;       // finite, >= 0 reload cost
    // Optional P2-H3 per-family competence prior calibrated from local measured
    // prompts (up to kMaxFamilies entries in [0,1]); empty preserves legacy
    // behavior and falls back to capability.quality_score for every family.
    std::vector<double> family_quality;
};

// Phase-2 R&D options (all default off => exact legacy N6 behavior). They are
// additive and validated when enabled. `cost_aware` maximizes expected success
// minus normalized eval/time/size/thermal cost (a Lagrangian accuracy-per-cost
// objective); `escalation_gate` admits a larger-weights model only when its
// predicted success gain exceeds a declared privacy-free budget margin. The
// remaining flags select competence-prioritized UCB, anti-windup/hysteresis PI,
// thermal-aware non-overthrottling, and demand-weighted loop compute allocation.
struct P2Options {
    bool enabled = false;

    // Competence estimation / exploration.
    bool latent_competence = false; // logistic residual SGD vs legacy accuracy EMA
    double latent_residual_clip = 0.0; // >0 clips |y-p| before latent SGD update
    bool competence_ucb = false;    // competence-prioritized, size-aware UCB
    double ucb_prior_strength = 2.0;
    double ucb_beta = 0.15;
    double ucb_size_cost = 0.0;
    double explore_error_boost = 0.0;   // scale UCB beta when window error > target
    double skill_alpha_error_boost = 0.0; // scale SGD/EMA alpha on high error
    bool hierarchical_skill = false;    // blend family skill with pooled model skill
    double global_blend_k = 2.0;        // pseudo-count weight of pooled model skill
    // Error-triggered regime-change exploration (classical change detection).
    bool change_detection = false;
    double change_error_level = 0.15;
    double change_error_jump = 0.06;
    uint32_t change_burst_windows = 2;
    double change_beta_multiplier = 4.0;
    double gain_coeff = 0.9;

    // Cost-aware model objective.
    bool cost_aware = false;
    double cost_eval_weight = 0.0;
    double cost_time_weight = 0.0;
    double cost_size_weight = 0.0;
    double cost_eval_ref = 20.0;
    double cost_time_ref_ms = 1000.0;

    // Escalation gate for larger models.
    bool escalation_gate = false;
    double escalation_min_gain = 0.0;
    double escalation_cost_weight = 0.0;

    // Stable PI eval-scale controller.
    bool pi_stable = false;
    double scale_up_deadband = 0.04;
    double scale_down_deadband = 0.04;
    int32_t scale_confirm_windows = 2;
    double integral_leak = 0.15;
    double antiwindup_backcalc = 0.5;

    // Thermal-aware non-overthrottling.
    bool thermal_aware = false;
    double thermal_soft_temp = 68.0;
    double thermal_deny_temp = 92.0;
    double thermal_cost_weight = 0.0;
    bool thermal_scale_guard = false;

    // Demand-weighted per-task compute allocation.
    bool demand_alloc = false;
    double demand_alloc_strength = 0.8;
    double demand_alloc_baseline = 0.60;
    double demand_alloc_min = 0.55;
    double demand_alloc_max = 1.55;

    // Remaining-budget pacing (operator-declared expected batch horizon).
    bool budget_pacing = false;
    uint32_t expected_requests = 0;

    // --- Phase-2 H2 robust extensions (all default off/1 => exact H1 behavior) ---
    // Safe-fallback challenger guard: a non-fallback model is admissible only
    // when its cost/thermal-adjusted utility beats the greedy (no-exploration)
    // fallback by guard_margin and has guard_min_obs family observations.
    bool safe_fallback_guard = false;
    double guard_margin = 0.0;
    double guard_prior_k = 2.0;
    uint32_t guard_min_obs = 0u;
    // Use pooled global model skill (blended with prior) for the safe fallback
    // instead of per-family skill; guards against noisy low-data family drops.
    bool guard_global_fallback = false;
    // Adaptive guard: relax guard_margin to guard_margin_relaxed during a
    // detected regime burst / high-error window (unless thermally latched),
    // raising confidence again once the window error subsides.
    bool guard_relax_on_burst = false;
    double guard_margin_relaxed = 0.0;
    // Update rate for the pooled fallback competence estimate (lower is more
    // conservative under noisy Bernoulli outcomes than skill_alpha).
    double guard_skill_alpha = 0.15;
    // Exponentially-decayed Beta posterior competence estimator (alternative
    // to EMA/latent SGD; shrinks noisy small samples toward the model prior).
    bool beta_competence = false;
    double competence_decay = 0.95;     // forgetting factor per cell update
    double competence_prior_k = 2.0;    // prior pseudo-observation weight
    // Explicit per-switch utility penalty away from the resident model.
    double switch_cost = 0.0;
    // P2-H3 runtime switch hysteresis: minimum admitted requests with the
    // current resident before a switch is allowed, and optional rolling cap on
    // switches per admitted-request window. 0 => disabled (legacy behavior).
    // Hysteresis never blocks a switch when the resident model is infeasible
    // for the current request, nor a forced safety-fallback candidate.
    uint32_t switch_dwell_requests = 0;
    uint32_t switch_window_requests = 0;
    uint32_t max_switches_per_window = 0;
    // Conservative exploration: optional hard cap on the UCB bonus.
    double ucb_bonus_cap = 0.0;
    // Latent-SGD stabilisation: scale alpha and clip residual (clip already
    // exists above); alpha_scale multiplies alpha_eff in latent mode only.
    double latent_alpha_scale = 1.0;
    // Improved regime/shift detector (separate from legacy change_detection).
    bool regime_detect = false;
    double regime_error_level = 0.14;
    double regime_error_jump = 0.07;
    uint32_t regime_confirm_windows = 2;
    bool regime_reset_counts = false;
    bool regime_revert_resident = false;
    // Thermal hysteresis latch: once soft pressure/throttle is seen, keep the
    // guard latched until temperature falls below soft - release_margin.
    bool thermal_hysteresis = false;
    double thermal_release_margin = 4.0;
    double thermal_latch_pressure = 0.5;
    // Extra size-based logit penalty applied while the thermal latch is active.
    double thermal_latch_size_penalty = 0.0;
    // Eval-scale hysteresis: hold N windows after any update / after a flip.
    uint32_t scale_cooldown_windows = 0;
    uint32_t scale_flip_cooldown_windows = 0;
    // Pacing safety slack (>1 relaxes the remaining-budget cap).
    double pacing_slack = 1.0;
};

struct Config {
    Mode mode = Mode::Homeostatic;

    // Base module configurations. The controller overrides per-request loop
    // eval/byte budgets from eval_scale; other fields are passed through.
    tier_router::RouterConfig router{};
    adaptive_loop_policy::PolicyConfig loop{};
    thermal_governor::GovernorConfig thermal{};
    plan::PlannerConfig planner{};

    // Fixed global budgets (one arm = one controller instance).
    uint64_t max_total_evals = 12000;
    uint64_t max_total_bytes = 12000ULL * 4096ULL;
    uint64_t max_total_time_ms = 10000000ULL;

    // Deterministic request timing model (metric, not a hardware measurement).
    double ms_per_eval = 0.4;
    double prefill_factor = 20.0;
    double thermal_throttle_time_factor = 1.35;
    double thermal_heat_factor = 0.55;

    // Homeostatic window controller (SLOW timescale).
    double target_error = 0.18;
    double kp = 0.5;
    double ki = 0.08;
    double eval_scale_min = 0.6;
    double eval_scale_max = 1.6;
    double slew_max = 0.08;
    double deadband = 0.02;
    uint32_t window = 20;
    uint32_t warmup_windows = 1;

    // Model-selection feedback / hysteresis.
    double skill_alpha = 0.25;
    double switch_margin = 0.06;
    double explore_coef = 0.15;

    // Online calibration.
    uint32_t calibration_window = 64;
    uint64_t calibration_split_seed = 0x4E365EE0ULL;
    uint32_t calibration_bins = 10;

    // Deterministic controls.
    int32_t uniform_depth = 2;
    int32_t uniform_mode = 1;
    uint64_t control_seed = 0x9E3779B97F4A7C15ULL;

    std::string evidence_label = "SYNTHETIC";

    P2Options p2{};
};

struct DecisionRequest {
    uint64_t request_id = 0;
    uint32_t family = 0;
    uint32_t local_hour = 12;

    tier_router::TaskFeatures task;
    tier_router::RouteConstraints constraints;
    uint32_t context_tokens = 0;
    uint32_t output_tokens = 0;

    // Observable per-row loop-policy features (reference_gain must stay NaN
    // for every non-oracle mechanism; only Mode::Oracle may supply it).
    std::vector<adaptive_loop_policy::TokenFeatures> rows;

    thermal_governor::TelemetryReading reading;
    plan::MemorySnapshot memory;

    // Used only when mode == Mode::Oracle (hidden-world oracle hint).
    int32_t oracle_model_hint = -1;

    // P2-H3 optional forced candidate (e.g. a runtime safety fallback chosen
    // by the host adapter). -1 disables and preserves legacy behavior. When
    // >= 0 it must be a valid model index; the controller restricts feasibility
    // to that model and still enforces geometry/thermal/eval/time/budget gates.
    int32_t forced_model_index = -1;
};

struct Decision {
    uint32_t receipt_version = kReceiptVersion;
    std::string execution_class = "classical-cpu-deterministic";

    Status status = Status::Ok;
    std::string reason = "OK";
    Mode mode = Mode::Homeostatic;
    Admission admission = Admission::Admitted;
    std::string admission_reason = "OK";

    uint64_t request_id = 0;
    uint32_t family = 0;

    std::string selected_model_id;
    int32_t selected_model_index = -1;
    bool switched_model = false;
    bool fallback_used = false;
    bool switch_hysteresis_blocked = false;
    bool router_abstained = false;
    tier_router::RouteStatus router_status = tier_router::RouteStatus::Ok;
    double router_score = 0.0;

    double raw_predicted_success = 0.0;
    double predicted_success = 0.0;
    double eval_scale = 1.0;
    double loop_gain = 0.0;
    int32_t mean_depth = 0;
    double mean_depth_exact = 0.0;
    double mean_mode_evals = 1.0;

    int64_t evals_planned = 0;
    int64_t bytes_planned = 0;
    uint64_t time_ms_planned = 0;
    uint64_t load_ms_planned = 0;

    bool thermal_throttled = false;
    bool thermal_admitted = false;
    bool geometry_ok = false;
    uint32_t geometry_cap = 0;
    uint64_t kv_bytes_per_token = 0;

    std::string router_receipt_sha256;
    std::string loop_receipt_sha256;
    std::string thermal_receipt_sha256;
    std::string decision_sha256;
};

struct Outcome {
    uint64_t request_id = 0;
    bool admitted = false;
    bool correct = false;
    uint64_t evals_used = 0;
    uint64_t bytes_used = 0;
    uint64_t time_ms = 0;
};

struct Stats {
    uint64_t requests = 0;
    uint64_t admitted = 0;
    uint64_t refused = 0;
    uint64_t correct = 0;
    uint64_t answered_incorrect = 0;

    uint64_t total_evals = 0;
    uint64_t total_bytes = 0;
    uint64_t total_time_ms = 0;
    uint64_t total_load_ms = 0;
    uint64_t model_switches = 0;

    uint32_t windows = 0;
    uint32_t window_updates = 0;
    uint32_t window_holds = 0;
    uint32_t warmup_windows_seen = 0;
    uint64_t calibration_fits = 0;
    uint64_t calibration_failures = 0;
    std::string last_calibration_reason = "no-fit-yet";

    double eval_scale = 1.0;
    double integral = 0.0;
    int32_t resident_model = -1;
    std::vector<double> eval_scale_history; // one entry per completed window
    // Phase-2 scale-stability telemetry (zero when P2 is off).
    uint64_t eval_scale_sign_flips = 0;
    uint64_t eval_scale_updates_up = 0;
    uint64_t eval_scale_updates_down = 0;
    uint64_t eval_scale_band_holds = 0;
    uint64_t eval_scale_confirm_holds = 0;
    uint64_t eval_scale_thermal_holds = 0;
    int32_t last_scale_direction = 0;
    // Phase-2 H2 robust telemetry (zero when unused).
    uint64_t guard_fallbacks = 0;
    uint64_t guard_overrides = 0;
    uint64_t switch_cost_blocks = 0;
    uint64_t regime_events = 0;
    uint64_t thermal_guard_holds = 0;
    uint64_t eval_scale_cooldown_holds = 0;
    uint64_t switch_hysteresis_blocks = 0;
    std::string receipt_sha256;             // set by seal_stats()
};

class HomeostaticArchController {
public:
    HomeostaticArchController();
    ~HomeostaticArchController();
    HomeostaticArchController(HomeostaticArchController &&) noexcept;
    HomeostaticArchController & operator=(HomeostaticArchController &&) noexcept;
    HomeostaticArchController(const HomeostaticArchController &) = delete;
    HomeostaticArchController & operator=(const HomeostaticArchController &) = delete;

    // Validates config + models, probes every architecture, derives KV shapes
    // and resets all state. On failure the controller remains unconfigured and
    // *reason receives a typed "NODATA:..." / "RED:..." token.
    Status configure(const std::vector<ModelProfile> & models,
                     const Config & config,
                     std::string * reason = nullptr);

    bool configured() const noexcept;
    const Config & config() const noexcept;
    const std::vector<ModelProfile> & models() const noexcept;

    // Produces one deterministic decision. increments no execution budget;
    // driver must call observe(outcome) exactly once for the returned decision.
    Decision decide(const DecisionRequest & request);

    Status observe(const Outcome & outcome, std::string * reason = nullptr);

    // Resets state/counters/history while keeping validated config + models.
    Status reset(std::string * reason = nullptr);

    const Stats & stats() const noexcept;
    // Recomputes decision digest over all fields (tamper detection).
    static bool verify_decision(const Decision & decision);
    // Verifies stats seal.
    static bool verify_stats(const Stats & stats);

    // Deterministic self-seal helper for stats.
    static void seal_stats(Stats & stats);

    // Exposed pure helpers (also used by tests/drivers).
    static double sigmoid(double x) noexcept;
    static double loop_gain_from(double mean_depth, double mean_mode_evals) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace homeo
} // namespace cyber_llama
