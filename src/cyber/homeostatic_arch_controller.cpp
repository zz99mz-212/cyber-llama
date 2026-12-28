// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (this lane, module homeostatic_arch_controller; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from the repository's own headers, the frozen N6 pre-registration and standard mathematics; no third-party code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.

#include "cyber_llama/homeostatic_arch_controller.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace homeo {

namespace {

const char * kExecClass = "classical-cpu-deterministic";

double clampd(double v, double lo, double hi) noexcept {
    if (!std::isfinite(v)) return lo;
    return v < lo ? lo : (v > hi ? hi : v);
}

bool finite_nonneg(double v) noexcept {
    return std::isfinite(v) && v >= 0.0;
}

double finite_or(double v, double d) noexcept {
    return std::isfinite(v) ? v : d;
}

uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

int32_t tier_rank(tier_router::Tier tier) noexcept {
    switch (tier) {
        case tier_router::Tier::Small: return 0;
        case tier_router::Tier::Medium: return 1;
        case tier_router::Tier::Large: return 2;
    }
    return 0;
}

std::string canonical_decision(const Decision & d) {
    std::ostringstream o;
    o << "receipt=" << d.receipt_version
      << ";class=" << d.execution_class
      << ";status=" << static_cast<int>(d.status)
      << ";reason=" << d.reason
      << ";mode=" << static_cast<int>(d.mode)
      << ";admission=" << static_cast<int>(d.admission)
      << ";admission_reason=" << d.admission_reason
      << ";request=" << d.request_id
      << ";family=" << d.family
      << ";selected=" << (d.selected_model_id.empty() ? "-" : d.selected_model_id)
      << ";index=" << d.selected_model_index
      << ";switched=" << (d.switched_model ? 1 : 0)
      << ";fallback=" << (d.fallback_used ? 1 : 0)
      << ";switch_hyst=" << (d.switch_hysteresis_blocked ? 1 : 0)
      << ";abstained=" << (d.router_abstained ? 1 : 0)
      << ";router_status=" << static_cast<int>(d.router_status)
      << ";router_score=" << std::to_string(d.router_score)
      << ";raw_pred=" << std::to_string(d.raw_predicted_success)
      << ";pred=" << std::to_string(d.predicted_success)
      << ";eval_scale=" << std::to_string(d.eval_scale)
      << ";loop_gain=" << std::to_string(d.loop_gain)
      << ";mean_depth=" << d.mean_depth
      << ";mean_depth_exact=" << std::to_string(d.mean_depth_exact)
      << ";mean_mode_evals=" << std::to_string(d.mean_mode_evals)
      << ";evals=" << d.evals_planned
      << ";bytes=" << d.bytes_planned
      << ";time_ms=" << d.time_ms_planned
      << ";load_ms=" << d.load_ms_planned
      << ";throttled=" << (d.thermal_throttled ? 1 : 0)
      << ";thermal_admitted=" << (d.thermal_admitted ? 1 : 0)
      << ";geometry_ok=" << (d.geometry_ok ? 1 : 0)
      << ";geometry_cap=" << d.geometry_cap
      << ";kv_bytes_per_token=" << d.kv_bytes_per_token
      << ";router_sha=" << d.router_receipt_sha256
      << ";loop_sha=" << d.loop_receipt_sha256
      << ";thermal_sha=" << d.thermal_receipt_sha256;
    return o.str();
}

std::string canonical_stats(const Stats & s) {
    std::ostringstream o;
    o << "requests=" << s.requests
      << ";admitted=" << s.admitted
      << ";refused=" << s.refused
      << ";correct=" << s.correct
      << ";answered_incorrect=" << s.answered_incorrect
      << ";evals=" << s.total_evals
      << ";bytes=" << s.total_bytes
      << ";time_ms=" << s.total_time_ms
      << ";load_ms=" << s.total_load_ms
      << ";switches=" << s.model_switches
      << ";windows=" << s.windows
      << ";updates=" << s.window_updates
      << ";holds=" << s.window_holds
      << ";warmup=" << s.warmup_windows_seen
      << ";cal_fits=" << s.calibration_fits
      << ";cal_fail=" << s.calibration_failures
      << ";cal_reason=" << s.last_calibration_reason
      << ";eval_scale=" << std::to_string(s.eval_scale)
      << ";integral=" << std::to_string(s.integral)
      << ";resident=" << s.resident_model
      << ";sign_flips=" << s.eval_scale_sign_flips
      << ";updates_up=" << s.eval_scale_updates_up
      << ";updates_down=" << s.eval_scale_updates_down
      << ";band_holds=" << s.eval_scale_band_holds
      << ";confirm_holds=" << s.eval_scale_confirm_holds
      << ";thermal_holds=" << s.eval_scale_thermal_holds
      << ";last_dir=" << s.last_scale_direction
      << ";guard_fallbacks=" << s.guard_fallbacks
      << ";guard_overrides=" << s.guard_overrides
      << ";switch_cost_blocks=" << s.switch_cost_blocks
      << ";regime_events=" << s.regime_events
      << ";thermal_guard_holds=" << s.thermal_guard_holds
      << ";scale_cooldown_holds=" << s.eval_scale_cooldown_holds
      << ";switch_hyst_blocks=" << s.switch_hysteresis_blocks
      << ";scale_history=";
    for (std::size_t i = 0; i < s.eval_scale_history.size(); ++i) {
        if (i) o << ",";
        o << std::to_string(s.eval_scale_history[i]);
    }
    return o.str();
}

bool capability_feasible(const ModelProfile & m, const DecisionRequest & req) {
    const tier_router::ModelCapability & c = m.capability;
    if (c.context_length < req.context_tokens) return false;
    if (req.constraints.required_context_tokens > c.context_length) return false;
    if (req.task.requires_tools && !c.supports_tools) return false;
    if (req.task.requires_web && !c.supports_web) return false;
    if (req.task.multi_hop_hops > c.max_hops) return false;
    if (req.constraints.min_quality > 0.0 && c.quality_score < req.constraints.min_quality) {
        return false;
    }
    if (req.constraints.vram_budget_mb > 0u && c.vram_mb > req.constraints.vram_budget_mb) {
        return false;
    }
    if (req.constraints.quiet_hours_active && !c.quiet_hours_safe) return false;
    if (req.constraints.latency_budget_ms > 0.0) {
        const double latency = c.fixed_latency_ms +
                (static_cast<double>(req.task.prompt_tokens) /
                 (c.tokens_per_sec > 0.0 ? c.tokens_per_sec : 1.0)) * 1000.0;
        if (latency > req.constraints.latency_budget_ms) return false;
    }
    if (req.constraints.cost_budget_units > 0.0) {
        const double cost = (static_cast<double>(req.task.prompt_tokens) / 1000.0) *
                c.cost_per_1k_tokens;
        if (cost > req.constraints.cost_budget_units) return false;
    }
    return true;
}

struct LoopSummary {
    bool ok = false;
    std::string reason = "NODATA:loop-not-run";
    int64_t evals = 0;
    int64_t bytes = 0;
    double mean_depth = 0.0;
    double mean_mode_evals = 1.0;
    double gain = 0.0;
    std::string receipt_sha;
};

LoopSummary run_loop_policy(const Config & cfg,
                            const std::vector<adaptive_loop_policy::TokenFeatures> & rows,
                            Mode mode,
                            double eval_scale) {
    LoopSummary s;
    adaptive_loop_policy::PolicyConfig lc = cfg.loop;
    const int64_t bpe = (lc.bytes_per_eval > 0) ? lc.bytes_per_eval : 4096;
    const int64_t n = static_cast<int64_t>(rows.size());
    adaptive_loop_policy::BatchDecision bd;
    if (mode == Mode::Homeostatic) {
        const double sc = std::isfinite(eval_scale) && eval_scale > 0.0 ? eval_scale : 1.0;
        int64_t budget = static_cast<int64_t>(std::llround(
                static_cast<double>(n) * 2.0 * sc));
        if (budget < 1) budget = 1;
        lc.eval_budget = budget;
        lc.byte_budget = budget * bpe;
        bd = adaptive_loop_policy::decide_batch(rows, lc);
    } else if (mode == Mode::UniformBudget || mode == Mode::StaticTier ||
               mode == Mode::FixedSmall || mode == Mode::FixedLarge ||
               mode == Mode::NoAdaptation) {
        const int32_t per = std::max<int32_t>(
                1, adaptive_loop_policy::mode_core_evaluations(
                           adaptive_loop_policy::mode_from_looped_transformer(cfg.uniform_mode)));
        int64_t budget = n * static_cast<int64_t>(std::max<int32_t>(1, cfg.uniform_depth)) *
                static_cast<int64_t>(per);
        if (budget < 1) budget = 1;
        lc.eval_budget = budget;
        lc.byte_budget = budget * bpe;
        bd = adaptive_loop_policy::decide_uniform(rows, lc, cfg.uniform_depth, cfg.uniform_mode);
    } else if (mode == Mode::RandomSelection) {
        const int32_t per = std::max<int32_t>(
                1, adaptive_loop_policy::mode_core_evaluations(
                           adaptive_loop_policy::mode_from_looped_transformer(cfg.uniform_mode)));
        int64_t budget = n * static_cast<int64_t>(std::max<int32_t>(1, cfg.uniform_depth)) *
                static_cast<int64_t>(per);
        if (budget < 1) budget = 1;
        lc.eval_budget = budget;
        lc.byte_budget = budget * bpe;
        bd = adaptive_loop_policy::decide_random(rows, lc);
    } else if (mode == Mode::Oracle) {
        int64_t budget = n * 64;
        if (budget < 1) budget = 1;
        lc.eval_budget = budget;
        lc.byte_budget = budget * bpe;
        bd = adaptive_loop_policy::decide_oracle(rows, lc);
    } else {
        s.reason = "NODATA:unknown-mode";
        return s;
    }
    if (bd.status != adaptive_loop_policy::Status::Ok) {
        s.reason = adaptive_loop_policy::status_reason(bd.status);
        return s;
    }
    double depth_sum = 0.0;
    double mode_sum = 0.0;
    std::size_t count = 0;
    for (const adaptive_loop_policy::TokenDecision & td : bd.rows) {
        int32_t dp = td.depth;
        if (dp < 1) dp = 1;
        int32_t me = adaptive_loop_policy::mode_core_evaluations(td.mode);
        if (me < 1) me = 1;
        depth_sum += static_cast<double>(dp);
        mode_sum += static_cast<double>(me);
        ++count;
    }
    if (count == 0) {
        s.reason = "NODATA:empty-loop-rows";
        return s;
    }
    s.mean_depth = depth_sum / static_cast<double>(count);
    s.mean_mode_evals = mode_sum / static_cast<double>(count);
    s.evals = bd.evaluations_used;
    s.bytes = bd.bytes_used;
    s.gain = HomeostaticArchController::loop_gain_from(s.mean_depth, s.mean_mode_evals);
    s.receipt_sha = bd.receipt_sha256;
    s.ok = true;
    s.reason = "OK";
    return s;
}

struct PendingState {
    bool valid = false;
    uint64_t request_id = 0;
    uint32_t family = 0;
    int32_t model_index = -1;
    bool admitted = false;
    bool switched = false;
    bool oracle_mode = false;
    double raw_pred = 0.0;
    double predicted = 0.0;
    double theta = 0.0;
    double loop_gain = 0.0;
    double temp_c = 0.0;
    bool thermal_throttled = false;
    uint64_t evals = 0;
    uint64_t bytes = 0;
    uint64_t time_ms = 0;
    uint64_t load_ms = 0;
    uint64_t rows_count = 0;
    bool guard_fallback = false;
    bool guard_override = false;
    bool switch_cost_blocked = false;
    bool switch_hysteresis_blocked = false;
    bool thermal_guard_latched = false;
};

} // namespace

const char * execution_class() noexcept { return kExecClass; }

const char * claim_notice() noexcept {
    return "classical-cpu-deterministic prototype; synthetic fixtures only; "
           "no quantum claim; no live-model accuracy/throughput claim; no production call path";
}

const char * scope_note() noexcept {
    return "homeostatic/dynamic-model controller over declared geometry and resource "
           "prototypes; all measurement fixtures are synthetic";
}

std::string sha256_hex(const std::string & text) {
    return tier_router::sha256_hex(text);
}

const char * status_reason(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "OK";
        case Status::InvalidConfig: return "RED:invalid-config";
        case Status::InvalidRequest: return "RED:invalid-request";
        case Status::NoModels: return "RED:no-models";
        case Status::Refused: return "NODATA:refused";
        case Status::TamperDetected: return "RED:tamper-detected";
    }
    return "RED:unknown-status";
}

const char * mode_name(Mode mode) noexcept {
    switch (mode) {
        case Mode::Homeostatic: return "homeostatic";
        case Mode::StaticTier: return "static-tier";
        case Mode::FixedSmall: return "fixed-small";
        case Mode::FixedLarge: return "fixed-large";
        case Mode::UniformBudget: return "uniform-budget";
        case Mode::NoAdaptation: return "no-adaptation";
        case Mode::RandomSelection: return "random-selection";
        case Mode::Oracle: return "oracle";
    }
    return "unknown";
}

bool mode_valid(Mode mode) noexcept {
    return static_cast<uint32_t>(mode) <= static_cast<uint32_t>(Mode::Oracle);
}

const char * admission_name(Admission admission) noexcept {
    switch (admission) {
        case Admission::Admitted: return "admitted";
        case Admission::GeometryInfeasible: return "geometry-infeasible";
        case Admission::ThermalDenied: return "thermal-denied";
        case Admission::ThermalTrip: return "thermal-trip";
        case Admission::EvalBudget: return "eval-budget-exhausted";
        case Admission::ByteBudget: return "byte-budget-exhausted";
        case Admission::TimeBudget: return "time-budget-exhausted";
        case Admission::NoModel: return "no-feasible-model";
        case Admission::InvalidRequest: return "invalid-request";
        case Admission::PolicyRefused: return "policy-refused";
    }
    return "unknown";
}

bool admission_is_failure(Admission admission) noexcept {
    return admission != Admission::Admitted;
}

struct HomeostaticArchController::Impl {
    Config cfg;
    bool configured = false;
    std::vector<ModelProfile> models;
    std::vector<plan::KvShape> kv_shapes;
    std::vector<dynarch::ArchCapabilities> arch_caps;
    std::unique_ptr<thermal_governor::ThermalPowerGovernor> governor;

    Stats stats;
    std::vector<std::vector<double>> skill; // [model][family]
    std::vector<std::vector<uint32_t>> counts;
    std::vector<uint32_t> family_counts;
    std::vector<double> global_skill; // [model] pooled across families
    std::vector<uint32_t> global_counts;
    std::vector<double> fallback_skill; // [model] conservative safe-fallback estimate
    std::vector<uint32_t> fallback_counts;
    // Exponentially-decayed Beta posterior state (when beta_competence).
    std::vector<std::vector<double>> beta_succ; // [model][family]
    std::vector<std::vector<double>> beta_cnt;  // [model][family]
    std::vector<double> beta_g_succ;            // [model] pooled
    std::vector<double> beta_g_cnt;             // [model] pooled

    double eval_scale = 1.0;
    double integral = 0.0;
    uint32_t win_requests = 0;
    uint32_t win_answered = 0;
    uint32_t win_correct = 0;
    uint32_t win_refused = 0;

    calibration::CalibrationParams calib{};
    bool has_calib = false;
    std::vector<calibration::Sample> calib_history;

    // Phase-2 state (unused / zero when p2 is off).
    int32_t scale_pending_dir = 0;
    int32_t scale_pending_count = 0;
    int32_t last_scale_dir = 0;
    uint32_t win_throttled = 0;
    double win_temp_max = 0.0;
    bool win_temp_seen = false;
    uint64_t rows_seen_total = 0;
    double last_window_error = 0.0;
    bool has_window_error = false;
    uint32_t burst_windows_left = 0;
    // Phase-2 H2 robust state (zero/false when unused).
    bool thermal_latched = false;
    uint32_t scale_cooldown_left = 0;
    uint32_t regime_bad_windows = 0;
    // Phase-2 H3 runtime switch hysteresis state (zero when unused).
    uint64_t admitted_since_switch = 0;
    uint64_t switch_window_start_admitted = 0;
    uint64_t switches_in_window = 0;

    PendingState pending;

    void reset_state() {
        stats = Stats{};
        const std::size_t n = models.size();
        skill.assign(n, std::vector<double>(kMaxFamilies, 0.0));
        counts.assign(n, std::vector<uint32_t>(kMaxFamilies, 0u));
        family_counts.assign(kMaxFamilies, 0u);
        global_skill.assign(n, 0.0);
        global_counts.assign(n, 0u);
        fallback_skill.assign(n, 0.0);
        fallback_counts.assign(n, 0u);
        beta_succ.assign(n, std::vector<double>(kMaxFamilies, 0.0));
        beta_cnt.assign(n, std::vector<double>(kMaxFamilies, 0.0));
        beta_g_succ.assign(n, 0.0);
        beta_g_cnt.assign(n, 0.0);
        for (std::size_t m = 0; m < n; ++m) {
            const double q = clampd(models[m].capability.quality_score, 0.0, 1.0);
            global_skill[m] = q;
            fallback_skill[m] = q;
            for (std::size_t f = 0; f < kMaxFamilies; ++f) {
                skill[m][f] = family_prior(m, static_cast<uint32_t>(f));
            }
        }
        governor.reset(new thermal_governor::ThermalPowerGovernor(cfg.thermal));
        eval_scale = 1.0;
        integral = 0.0;
        win_requests = win_answered = win_correct = win_refused = 0;
        calib = calibration::CalibrationParams{};
        has_calib = false;
        calib_history.clear();
        scale_pending_dir = 0;
        scale_pending_count = 0;
        last_scale_dir = 0;
        win_throttled = 0;
        win_temp_max = 0.0;
        win_temp_seen = false;
        rows_seen_total = 0;
        last_window_error = 0.0;
        has_window_error = false;
        burst_windows_left = 0;
        thermal_latched = false;
        scale_cooldown_left = 0;
        regime_bad_windows = 0;
        admitted_since_switch = 0;
        switch_window_start_admitted = 0;
        switches_in_window = 0;
        pending = PendingState{};
        stats.eval_scale = 1.0;
        stats.integral = 0.0;
        stats.resident_model = -1;
        stats.last_calibration_reason = "no-fit-yet";
        stats.receipt_sha256 = sha256_hex(canonical_stats(stats));
    }

    double calibrate(double raw) const {
        const double p = clampd(raw, 0.0, 1.0);
        if (!has_calib) return p;
        double out = p;
        std::string reason;
        if (calibration::apply(calib, p, out, reason) == calibration::Status::Ok &&
            std::isfinite(out)) {
            return clampd(out, 0.0, 1.0);
        }
        return p;
    }

    double family_prior(std::size_t model_index, uint32_t family) const {
        if (model_index < models.size()) {
            const ModelProfile & m = models[model_index];
            if (family < m.family_quality.size()) {
                return clampd(m.family_quality[family], 0.0, 1.0);
            }
            return clampd(m.capability.quality_score, 0.0, 1.0);
        }
        return 0.5;
    }

    double rank_probability(uint32_t model_index, uint32_t family, double theta,
                            double gain, bool with_bonus, double * raw_out = nullptr,
                            double * logit_out = nullptr) const {
        double s = 0.0;
        if (model_index < skill.size() && family < kMaxFamilies) {
            s = skill[model_index][family];
            double n = static_cast<double>(counts[model_index][family]);
            if (cfg.p2.enabled && cfg.p2.beta_competence &&
                model_index < beta_cnt.size() && family < beta_cnt[model_index].size()) {
                n = beta_cnt[model_index][family];
            }
            if (cfg.p2.enabled && cfg.p2.hierarchical_skill &&
                model_index < global_skill.size()) {
                const double ws = cfg.p2.global_blend_k;
                const double den = n + ws;
                if (den > 1e-12) {
                    double gs = global_skill[model_index];
                    if (model_index < models.size() &&
                        models[model_index].family_quality.size() > family) {
                        gs = family_prior(model_index, family);
                    } else if (cfg.p2.beta_competence && model_index < beta_g_cnt.size()) {
                        const double prior =
                                clampd(models[model_index].capability.quality_score,
                                       0.0, 1.0);
                        const double pk = cfg.p2.competence_prior_k;
                        gs = clampd((beta_g_succ[model_index] + pk * prior) /
                                            (beta_g_cnt[model_index] + pk),
                                    0.0, 1.0);
                    }
                    s = clampd((n * s + ws * gs) / den, 0.0, 1.0);
                }
            }
            if (cfg.p2.enabled && cfg.p2.competence_ucb &&
                !cfg.p2.beta_competence) {
                const double prior = family_prior(model_index, family);
                const double ws = cfg.p2.ucb_prior_strength;
                s = clampd((n * s + ws * prior) / (n + ws), 0.0, 1.0);
            }
            if (with_bonus) {
                const double fc = static_cast<double>(family_counts[family]) + 1.0;
                const double mc = n + 1.0;
                if (cfg.p2.enabled && cfg.p2.competence_ucb) {
                    double wmin = models[model_index].weights_bytes;
                    double wmax = wmin;
                    for (const ModelProfile & m : models) {
                        if (m.weights_bytes < wmin) wmin = m.weights_bytes;
                        if (m.weights_bytes > wmax) wmax = m.weights_bytes;
                    }
                    const double lo = std::max<double>(1.0, static_cast<double>(wmin));
                    const double span = (wmax > wmin)
                            ? std::log2(static_cast<double>(wmax) / lo)
                            : 1.0;
                    const double size_frac = (span > 1e-12)
                            ? clampd(std::log2(static_cast<double>(models[model_index].weights_bytes) / lo) / span,
                                     0.0, 1.0)
                            : 0.0;
                    double beta = cfg.p2.ucb_beta;
                    if (cfg.p2.explore_error_boost > 0.0 && has_window_error &&
                        last_window_error > cfg.target_error) {
                        const double excess =
                                (last_window_error - cfg.target_error) /
                                std::max(0.02, cfg.target_error);
                        beta *= (1.0 + cfg.p2.explore_error_boost * excess);
                    }
                    if (cfg.p2.change_detection && burst_windows_left > 0u) {
                        beta *= cfg.p2.change_beta_multiplier;
                    }
                    if (cfg.p2.regime_detect && burst_windows_left > 0u) {
                        beta *= cfg.p2.change_beta_multiplier;
                    }
                    double bonus = beta * std::sqrt(std::log(fc + 1.0) / mc);
                    bonus *= (0.25 + 0.75 * s) / (1.0 + cfg.p2.ucb_size_cost * size_frac);
                    if (cfg.p2.ucb_bonus_cap > 0.0) {
                        bonus = std::min(bonus, cfg.p2.ucb_bonus_cap);
                    }
                    s = clampd(s + bonus, 0.0, 1.0);
                } else {
                    const double bonus = cfg.explore_coef * std::sqrt(std::log(fc + 1.0) / mc);
                    s = clampd(s + bonus, 0.0, 1.0);
                }
            }
        }
        const double gain_coeff = cfg.p2.enabled ? cfg.p2.gain_coeff : 0.9;
        const double logit_val = 4.0 * (s + gain_coeff * gain - theta);
        const double raw = clampd(HomeostaticArchController::sigmoid(logit_val), 0.0, 1.0);
        if (raw_out != nullptr) *raw_out = raw;
        if (logit_out != nullptr) *logit_out = logit_val;
        return calibrate(raw);
    }

    int32_t fallback_static(Mode mode, const std::vector<int32_t> & feasible) const {
        if (feasible.empty()) return -1;
        int32_t best = feasible.front();
        for (int32_t idx : feasible) {
            const ModelProfile & a = models[idx];
            const ModelProfile & b = models[best];
            bool better = false;
            if (mode == Mode::FixedSmall) {
                const int32_t ra = tier_rank(a.capability.tier);
                const int32_t rb = tier_rank(b.capability.tier);
                better = (ra < rb) || (ra == rb && a.capability.id < b.capability.id);
            } else if (mode == Mode::FixedLarge) {
                const int32_t ra = tier_rank(a.capability.tier);
                const int32_t rb = tier_rank(b.capability.tier);
                better = (ra > rb) || (ra == rb && a.capability.id < b.capability.id);
            } else { // StaticTier / NoAdaptation
                better = (a.capability.static_rank < b.capability.static_rank) ||
                         (a.capability.static_rank == b.capability.static_rank &&
                          a.capability.id < b.capability.id);
            }
            if (better) best = idx;
        }
        return best;
    }
};

HomeostaticArchController::HomeostaticArchController()
    : impl_(new Impl()) {}

HomeostaticArchController::~HomeostaticArchController() = default;
HomeostaticArchController::HomeostaticArchController(HomeostaticArchController &&) noexcept = default;
HomeostaticArchController & HomeostaticArchController::operator=(HomeostaticArchController &&) noexcept = default;

double HomeostaticArchController::sigmoid(double x) noexcept {
    if (!std::isfinite(x)) return 0.5;
    const double xc = clampd(x, -40.0, 40.0);
    return 1.0 / (1.0 + std::exp(-xc));
}

double HomeostaticArchController::loop_gain_from(double mean_depth, double mean_mode_evals) noexcept {
    const double d = std::max(1.0, finite_or(mean_depth, 1.0));
    const double m = std::max(1.0, finite_or(mean_mode_evals, 1.0));
    return 0.06 * std::log2(1.0 + d) + 0.018 * std::log2(m);
}

Status HomeostaticArchController::configure(const std::vector<ModelProfile> & models,
                                            const Config & config,
                                            std::string * reason) {
    auto set_reason = [&](const std::string & r) {
        if (reason) *reason = r;
    };
    impl_->configured = false;
    impl_->pending = PendingState{};

    if (models.empty()) {
        set_reason("RED:no-models");
        return Status::NoModels;
    }
    if (models.size() > kMaxModels) {
        set_reason("RED:too-many-models");
        return Status::InvalidConfig;
    }
    if (!mode_valid(config.mode)) {
        set_reason("RED:invalid-config:mode");
        return Status::InvalidConfig;
    }

    std::string r;
    if (tier_router::validate_config(config.router, &r) != tier_router::RouteStatus::Ok) {
        set_reason(r.empty() ? "RED:invalid-config:router" : r);
        return Status::InvalidConfig;
    }
    if (!adaptive_loop_policy::config_valid(config.loop)) {
        set_reason("RED:invalid-config:loop");
        return Status::InvalidConfig;
    }
    if (!thermal_governor::config_valid(config.thermal)) {
        set_reason("RED:invalid-config:thermal:" + thermal_governor::config_error(config.thermal));
        return Status::InvalidConfig;
    }
    if (plan::validate_planner_config(config.planner, &r) != plan::PlannerStatus::Ok) {
        set_reason(r.empty() ? "RED:invalid-config:planner" : r);
        return Status::InvalidConfig;
    }
    if (config.uniform_depth < 1 || config.uniform_depth > 8 ||
        !adaptive_loop_policy::mode_valid(config.uniform_mode)) {
        set_reason("RED:invalid-config:uniform");
        return Status::InvalidConfig;
    }
    if (config.max_total_evals == 0 || config.max_total_bytes == 0 ||
        config.max_total_time_ms == 0) {
        set_reason("RED:invalid-config:budget");
        return Status::InvalidConfig;
    }
    if (config.p2.enabled) {
        const P2Options & p2 = config.p2;
        const bool finite_nonneg_all =
                finite_nonneg(p2.ucb_prior_strength) && finite_nonneg(p2.ucb_beta) &&
                finite_nonneg(p2.ucb_size_cost) && finite_nonneg(p2.gain_coeff) &&
                finite_nonneg(p2.explore_error_boost) &&
                finite_nonneg(p2.skill_alpha_error_boost) &&
                finite_nonneg(p2.global_blend_k) &&
                finite_nonneg(p2.latent_residual_clip) &&
                finite_nonneg(p2.change_error_level) &&
                finite_nonneg(p2.change_error_jump) &&
                finite_nonneg(p2.change_beta_multiplier) &&
                finite_nonneg(p2.cost_eval_weight) &&
                finite_nonneg(p2.cost_time_weight) &&
                finite_nonneg(p2.cost_size_weight) && finite_nonneg(p2.cost_eval_ref) &&
                finite_nonneg(p2.cost_time_ref_ms) &&
                finite_nonneg(p2.escalation_min_gain) &&
                finite_nonneg(p2.escalation_cost_weight) &&
                finite_nonneg(p2.scale_up_deadband) &&
                finite_nonneg(p2.scale_down_deadband) &&
                finite_nonneg(p2.integral_leak) &&
                finite_nonneg(p2.antiwindup_backcalc) &&
                std::isfinite(p2.thermal_soft_temp) &&
                std::isfinite(p2.thermal_deny_temp) &&
                finite_nonneg(p2.thermal_cost_weight) &&
                finite_nonneg(p2.demand_alloc_strength) &&
                finite_nonneg(p2.demand_alloc_baseline) &&
                finite_nonneg(p2.demand_alloc_min) &&
                finite_nonneg(p2.demand_alloc_max) &&
                finite_nonneg(p2.guard_margin) &&
                finite_nonneg(p2.guard_prior_k) &&
                finite_nonneg(p2.guard_margin_relaxed) &&
                finite_nonneg(p2.guard_skill_alpha) &&
                finite_nonneg(p2.competence_decay) &&
                finite_nonneg(p2.competence_prior_k) &&
                finite_nonneg(p2.switch_cost) &&
                finite_nonneg(p2.ucb_bonus_cap) &&
                finite_nonneg(p2.regime_error_level) &&
                finite_nonneg(p2.regime_error_jump) &&
                finite_nonneg(p2.thermal_release_margin) &&
                finite_nonneg(p2.thermal_latch_pressure) &&
                finite_nonneg(p2.thermal_latch_size_penalty) &&
                std::isfinite(p2.latent_alpha_scale) &&
                std::isfinite(p2.pacing_slack);
        if (!finite_nonneg_all || p2.cost_eval_ref <= 0.0 ||
            p2.cost_time_ref_ms <= 0.0 || p2.scale_confirm_windows < 1 ||
            p2.integral_leak > 1.0 || p2.antiwindup_backcalc > 1.0 ||
            p2.thermal_deny_temp <= p2.thermal_soft_temp ||
            p2.demand_alloc_min <= 0.0 ||
            p2.demand_alloc_max < p2.demand_alloc_min || p2.demand_alloc_baseline > 1.0 ||
            p2.change_burst_windows == 0u ||
            p2.regime_confirm_windows < 1u || p2.regime_error_level > 1.0 ||
            p2.guard_prior_k < 0.0 || p2.latent_alpha_scale <= 0.0 ||
            p2.thermal_latch_pressure > 1.0 || p2.pacing_slack <= 0.0 ||
            p2.scale_cooldown_windows > 64u || p2.scale_flip_cooldown_windows > 64u ||
            p2.switch_dwell_requests > 1000000u ||
            (p2.max_switches_per_window > 0u &&
             (p2.switch_window_requests == 0u || p2.switch_window_requests > 1000000u ||
              p2.max_switches_per_window > p2.switch_window_requests)) ||
            (p2.switch_window_requests > 1000000u) ||
            (p2.budget_pacing && p2.expected_requests == 0u)) {
            set_reason("RED:invalid-config:p2");
            return Status::InvalidConfig;
        }
    }
    if (!finite_nonneg(config.ms_per_eval) || !finite_nonneg(config.thermal_throttle_time_factor) ||
        !finite_nonneg(config.thermal_heat_factor) || config.thermal_throttle_time_factor <= 0.0 ||
        config.thermal_heat_factor <= 0.0 || !(std::isfinite(config.prefill_factor)) ||
        config.prefill_factor <= 0.0) {
        set_reason("RED:invalid-config:timing");
        return Status::InvalidConfig;
    }
    if (!std::isfinite(config.target_error) || config.target_error <= 0.0 ||
        config.target_error >= 1.0 || !finite_nonneg(config.kp) || !finite_nonneg(config.ki) ||
        !std::isfinite(config.eval_scale_min) || !std::isfinite(config.eval_scale_max) ||
        config.eval_scale_min <= 0.0 || config.eval_scale_max < config.eval_scale_min ||
        !finite_nonneg(config.slew_max) || !finite_nonneg(config.deadband) ||
        config.window == 0 || !finite(config.skill_alpha) || config.skill_alpha <= 0.0 ||
        config.skill_alpha > 1.0 || !finite_nonneg(config.switch_margin) ||
        !finite_nonneg(config.explore_coef) || config.calibration_window < 8u ||
        config.calibration_bins == 0u) {
        set_reason("RED:invalid-config:homeostat");
        return Status::InvalidConfig;
    }

    std::vector<tier_router::ModelCapability> caps;
    caps.reserve(models.size());
    for (const ModelProfile & m : models) caps.push_back(m.capability);
    if (tier_router::validate_models(caps, &r) != tier_router::RouteStatus::Ok) {
        set_reason(r.empty() ? "RED:invalid-models" : r);
        return Status::InvalidConfig;
    }

    std::vector<plan::KvShape> shapes;
    std::vector<dynarch::ArchCapabilities> arch_caps;
    shapes.reserve(models.size());
    arch_caps.reserve(models.size());
    for (std::size_t i = 0; i < models.size(); ++i) {
        const ModelProfile & m = models[i];
        if (m.weights_bytes == 0) {
            set_reason("RED:invalid-model:weights:" + m.capability.id);
            return Status::InvalidConfig;
        }
        if (!finite_nonneg(m.load_ms)) {
            set_reason("RED:invalid-model:load-ms:" + m.capability.id);
            return Status::InvalidConfig;
        }
        if (!m.family_quality.empty()) {
            if (m.family_quality.size() > kMaxFamilies) {
                set_reason("RED:invalid-model:family-quality-size:" + m.capability.id);
                return Status::InvalidConfig;
            }
            for (double fq : m.family_quality) {
                if (!std::isfinite(fq) || fq < 0.0 || fq > 1.0) {
                    set_reason("RED:invalid-model:family-quality:" + m.capability.id);
                    return Status::InvalidConfig;
                }
            }
        }
        const dynarch::ArchProbeResult probe =
                dynarch::DynamicArchRegistry::builtin().probe(m.arch);
        if (probe.status != dynarch::ArchStatus::Ok) {
            set_reason("NODATA:arch-probe:" + m.capability.id + ":" + probe.reason);
            return Status::InvalidConfig;
        }
        plan::KvShape ks = plan::kv_shape_from_descriptor(m.arch, 16u, 0u);
        std::string kr;
        if (plan::validate_kv_shape(ks, &kr) != plan::PlannerStatus::Ok) {
            set_reason("NODATA:kv-shape:" + m.capability.id + ":" + kr);
            return Status::InvalidConfig;
        }
        shapes.push_back(ks);
        arch_caps.push_back(probe.capabilities);
    }

    impl_->cfg = config;
    impl_->models = models;
    impl_->kv_shapes = std::move(shapes);
    impl_->arch_caps = std::move(arch_caps);
    impl_->configured = true;
    impl_->reset_state();
    set_reason("OK");
    return Status::Ok;
}

bool HomeostaticArchController::configured() const noexcept { return impl_ && impl_->configured; }
const Config & HomeostaticArchController::config() const noexcept { return impl_->cfg; }
const std::vector<ModelProfile> & HomeostaticArchController::models() const noexcept {
    return impl_->models;
}
const Stats & HomeostaticArchController::stats() const noexcept { return impl_->stats; }

void HomeostaticArchController::seal_stats(Stats & stats) {
    stats.receipt_sha256 = sha256_hex(canonical_stats(stats));
}

bool HomeostaticArchController::verify_stats(const Stats & stats) {
    if (stats.receipt_sha256.size() != 64u) return false;
    return stats.receipt_sha256 == sha256_hex(canonical_stats(stats));
}

bool HomeostaticArchController::verify_decision(const Decision & decision) {
    if (decision.decision_sha256.size() != 64u) return false;
    return decision.decision_sha256 == sha256_hex(canonical_decision(decision));
}

Decision HomeostaticArchController::decide(const DecisionRequest & req) {
    Decision d;
    d.mode = impl_->cfg.mode;
    d.request_id = req.request_id;
    d.family = req.family;
    d.eval_scale = 1.0;

    auto seal = [&]() {
        if (impl_->cfg.mode == Mode::Homeostatic) d.eval_scale = impl_->eval_scale;
        d.decision_sha256 = sha256_hex(canonical_decision(d));
    };

    if (!impl_->configured) {
        d.status = Status::InvalidConfig;
        d.admission = Admission::InvalidRequest;
        d.admission_reason = "RED:not-configured";
        d.reason = "RED:not-configured";
        seal();
        return d;
    }

    Impl & im = *impl_;
    im.pending = PendingState{};

    auto finish_refused = [&](Admission adm, const std::string & admission_reason,
                              Status st, const std::string & reason) -> Decision {
        d.status = st;
        d.admission = adm;
        d.admission_reason = admission_reason.empty() ? "NODATA:refused" : admission_reason;
        d.reason = reason.empty() ? d.admission_reason : reason;
        seal();
        im.pending = PendingState{};
        im.pending.valid = true;
        im.pending.request_id = req.request_id;
        im.pending.family = req.family;
        im.pending.model_index = d.selected_model_index;
        im.pending.admitted = false;
        im.pending.rows_count = req.rows.size();
        im.pending.thermal_guard_latched =
                im.cfg.p2.thermal_aware && im.cfg.p2.thermal_hysteresis && im.thermal_latched;
        return d;
    };

    if (req.request_id == 0u) {
        return finish_refused(Admission::InvalidRequest, "RED:invalid-request:req-id",
                              Status::InvalidRequest, "RED:invalid-request");
    }
    if (req.family >= kMaxFamilies) {
        return finish_refused(Admission::InvalidRequest, "RED:invalid-request:family",
                              Status::InvalidRequest, "RED:invalid-request");
    }
    if (req.context_tokens == 0u) {
        return finish_refused(Admission::InvalidRequest, "RED:invalid-request:context",
                              Status::InvalidRequest, "RED:invalid-request");
    }
    if (req.rows.empty() || req.rows.size() > 256u) {
        return finish_refused(Admission::InvalidRequest, "RED:invalid-request:rows",
                              Status::InvalidRequest, "RED:invalid-request");
    }
    if (req.forced_model_index != -1 &&
        (req.forced_model_index < 0 ||
         static_cast<std::size_t>(req.forced_model_index) >= impl_->models.size())) {
        return finish_refused(Admission::InvalidRequest, "RED:invalid-request:forced-model",
                              Status::InvalidRequest, "RED:invalid-request");
    }
    std::string task_reason;
    if (tier_router::validate_task(req.task, &task_reason) != tier_router::RouteStatus::Ok) {
        return finish_refused(Admission::InvalidRequest,
                              task_reason.empty() ? "RED:invalid-request:task" : task_reason,
                              Status::InvalidRequest, "RED:invalid-request");
    }

    const std::size_t n = im.models.size();
    std::vector<uint8_t> cap_ok(n, 0u);
    std::vector<uint8_t> geom_ok(n, 0u);
    std::vector<uint32_t> geom_caps(n, 0u);
    std::vector<uint64_t> kv_tokens(n, 0u);
    std::vector<int32_t> feasible;
    for (std::size_t i = 0; i < n; ++i) {
        if (req.forced_model_index >= 0 &&
            static_cast<int32_t>(i) != req.forced_model_index) {
            continue;
        }
        if (!capability_feasible(im.models[i], req)) continue;
        cap_ok[i] = 1u;
        plan::MemorySnapshot mem = req.memory;
        mem.model_weights_bytes = im.models[i].weights_bytes;
        const plan::ParallelCapEstimate est = plan::estimate_parallel_cap(
                im.cfg.planner, mem, im.kv_shapes[i], req.context_tokens, 1u, 0u);
        if (est.status == plan::PlannerStatus::Ok && est.cap >= 1u) {
            geom_ok[i] = 1u;
            geom_caps[i] = est.cap;
            kv_tokens[i] = est.kv.base_bytes_per_token;
            feasible.push_back(static_cast<int32_t>(i));
        }
    }
    if (feasible.empty()) {
        bool any_cap = false;
        for (uint8_t ok : cap_ok) any_cap = any_cap || (ok != 0u);
        if (any_cap) {
            return finish_refused(Admission::GeometryInfeasible,
                                  "NODATA:geometry-infeasible", Status::Refused,
                                  "NODATA:geometry-infeasible");
        }
        return finish_refused(Admission::NoModel, "NODATA:no-feasible-model", Status::Refused,
                              "NODATA:no-feasible-model");
    }

    // Readable temperature (synthetic telemetry in fixtures; typed absence when
    // unreadable). Used only by Phase-2 thermal-aware options.
    double temp_now = -1.0e9;
    if (req.reading.cpu_temp.readable && std::isfinite(req.reading.cpu_temp.celsius)) {
        temp_now = std::max(temp_now, req.reading.cpu_temp.celsius);
    }
    if (req.reading.gpu_temp.readable && std::isfinite(req.reading.gpu_temp.celsius)) {
        temp_now = std::max(temp_now, req.reading.gpu_temp.celsius);
    }
    const bool temp_readable = (temp_now > -1.0e8);

    // Thermal admission (pre-registered order: geometry/capability -> thermal).
    const bool obey_thermal = (im.cfg.mode != Mode::NoAdaptation);
    bool thermal_throttled = false;
    if (obey_thermal) {
        const thermal_governor::GovernorDecision td =
                im.governor->evaluate(req.reading, std::string(), req.local_hour);
        d.thermal_receipt_sha256 = td.receipt_sha256;
        d.thermal_throttled = td.throttled;
        if (!td.admitted ||
            (td.action != thermal_governor::AdmissionAction::Admit &&
             td.action != thermal_governor::AdmissionAction::Throttle)) {
            d.thermal_admitted = false;
            const std::string reason = td.reason.empty() ? "NODATA:thermal-denied" : td.reason;
            return finish_refused(Admission::ThermalDenied, reason, Status::Refused, reason);
        }
        d.thermal_admitted = true;
        thermal_throttled = td.throttled;
        d.thermal_throttled = thermal_throttled;
    } else {
        if (temp_readable && temp_now >= 95.0) {
            d.thermal_admitted = false;
            d.thermal_throttled = false;
            return finish_refused(Admission::ThermalTrip, "RED:thermal-trip", Status::Refused,
                                  "RED:thermal-trip");
        }
        d.thermal_admitted = true;
        d.thermal_throttled = false;
    }

    const bool p2_active = im.cfg.p2.enabled && im.cfg.mode == Mode::Homeostatic;

    // Loop compute allocation (model-independent nominal pass; Phase-2 demand
    // allocation / budget pacing may run one deterministic refinement after the
    // first model choice).
    double pacing_cap = 10.0;
    if (p2_active && im.cfg.p2.budget_pacing && im.cfg.p2.expected_requests > 0u) {
        const double requests_done = static_cast<double>(im.stats.requests);
        const double remaining_requests =
                im.cfg.p2.expected_requests > im.stats.requests
                        ? static_cast<double>(im.cfg.p2.expected_requests - im.stats.requests)
                        : 1.0;
        const double avg_rows = im.stats.requests > 0u
                ? static_cast<double>(im.rows_seen_total) / requests_done
                : static_cast<double>(req.rows.size());
        const double expected_remaining_rows =
                std::max(1.0, avg_rows * remaining_requests);
        const double remaining_evals = im.cfg.max_total_evals > im.stats.total_evals
                ? static_cast<double>(im.cfg.max_total_evals - im.stats.total_evals)
                : 0.0;
        pacing_cap = remaining_evals / (2.0 * expected_remaining_rows) *
                     im.cfg.p2.pacing_slack;
        if (pacing_cap < 0.5) pacing_cap = 0.5;
    }
    const double base_loop_scale =
            (im.cfg.mode == Mode::Homeostatic)
                    ? std::min(im.eval_scale, pacing_cap)
                    : 1.0;
    LoopSummary loop = run_loop_policy(im.cfg, req.rows, im.cfg.mode,
                                       base_loop_scale > 0.0 ? base_loop_scale : 1.0);
    if (!loop.ok) {
        return finish_refused(Admission::PolicyRefused, loop.reason, Status::Refused, loop.reason);
    }

    // Router proposal on capability/geometry-feasible models only.
    std::vector<tier_router::ModelCapability> fcaps;
    std::vector<int32_t> fmap;
    fcaps.reserve(feasible.size());
    fmap.reserve(feasible.size());
    for (int32_t idx : feasible) {
        fcaps.push_back(im.models[static_cast<std::size_t>(idx)].capability);
        fmap.push_back(idx);
    }
    tier_router::RouterConfig rcfg = im.cfg.router;
    switch (im.cfg.mode) {
        case Mode::FixedSmall: rcfg.policy = tier_router::RoutePolicy::FixedSmall; break;
        case Mode::FixedLarge: rcfg.policy = tier_router::RoutePolicy::FixedLarge; break;
        case Mode::StaticTier: rcfg.policy = tier_router::RoutePolicy::StaticTier; break;
        default: rcfg.policy = tier_router::RoutePolicy::Difficulty; break;
    }
    tier_router::RouteRequest rr;
    rr.request_id = req.request_id;
    rr.task = req.task;
    rr.constraints = req.constraints;
    rr.constraints.required_context_tokens = std::max(
            rr.constraints.required_context_tokens, req.context_tokens);
    tier_router::RouteDecision rd;
    const tier_router::RouteStatus rs = tier_router::route(rr, fcaps, rcfg, rd);
    d.router_status = rs;
    d.router_abstained = (rs != tier_router::RouteStatus::Ok);
    d.router_receipt_sha256 = rd.decision_sha256;
    d.router_score = clampd(rd.difficulty.score, 0.0, 1.0);
    int32_t router_idx = -1;
    if (rs == tier_router::RouteStatus::Ok) {
        for (std::size_t k = 0; k < fcaps.size(); ++k) {
            if (fcaps[k].id == rd.selected_model_id) {
                router_idx = fmap[k];
                break;
            }
        }
        if (router_idx < 0) d.fallback_used = true;
    }
    const double theta = d.router_score;

    int32_t chosen = -1;
    bool pending_guard_fb = false;
    bool pending_guard_ov = false;
    bool pending_switch_blocked = false;
    bool pending_switch_hysteresis = false;
    if (p2_active) {
        // Phase-2 ranked selection with optional cost-aware objective,
        // competence-prioritized UCB, escalation gate and thermal penalty.
        double wmin = static_cast<double>(im.models[static_cast<std::size_t>(feasible.front())].weights_bytes);
        double wmax = wmin;
        for (int32_t idx : feasible) {
            const double w = static_cast<double>(im.models[static_cast<std::size_t>(idx)].weights_bytes);
            if (w < wmin) wmin = w;
            if (w > wmax) wmax = w;
        }
        const double wlogspan = (wmax > wmin && wmin > 0.0) ? std::log2(wmax / wmin) : 1.0;
        const int32_t resident = im.stats.resident_model;
        double temp_pressure = 0.0;
        if (im.cfg.p2.thermal_aware) {
            if (temp_readable) {
                temp_pressure = clampd(
                        (temp_now - im.cfg.p2.thermal_soft_temp) /
                                (im.cfg.p2.thermal_deny_temp - im.cfg.p2.thermal_soft_temp),
                        0.0, 1.0);
            }
            if (thermal_throttled) temp_pressure = std::max(temp_pressure, 0.5);
            if (im.cfg.p2.thermal_hysteresis) {
                const bool hot_trigger = temp_readable &&
                        (temp_now >= im.cfg.p2.thermal_soft_temp);
                if (hot_trigger) {
                    im.thermal_latched = true;
                } else if (im.thermal_latched && temp_readable &&
                           temp_now <= im.cfg.p2.thermal_soft_temp -
                                                im.cfg.p2.thermal_release_margin &&
                           !thermal_throttled) {
                    im.thermal_latched = false;
                }
                if (im.thermal_latched) {
                    temp_pressure = std::max(temp_pressure,
                                             im.cfg.p2.thermal_latch_pressure);
                }
            }
        }
        bool sel_guard_fb = false;
        bool sel_guard_ov = false;
        bool sel_switch_blocked = false;
        bool sel_switch_hysteresis = false;
        auto select_p2 = [&](const LoopSummary & lp, int32_t & out_chosen,
                             double & out_pred, double & out_raw) {
            sel_guard_fb = false;
            sel_guard_ov = false;
            sel_switch_blocked = false;
            sel_switch_hysteresis = false;
            std::vector<double> util(n, -1.0e300);
            std::vector<double> util_no(n, -1.0e300);
            std::vector<double> logit_no(n, 0.0);
            std::vector<double> p_no(n, 0.0);
            std::vector<double> raw_no(n, 0.0);
            for (int32_t idx : feasible) {
                const std::size_t ui = static_cast<std::size_t>(idx);
                double raw_plain = 0.0;
                double logit_plain = 0.0;
                const double pn = im.rank_probability(static_cast<uint32_t>(idx), req.family,
                                                      theta, lp.gain, false, &raw_plain,
                                                      &logit_plain);
                p_no[ui] = pn;
                raw_no[ui] = raw_plain;
                double py = pn;
                double logit_py = logit_plain;
                if (im.cfg.p2.competence_ucb) {
                    double raw_bonus = 0.0;
                    py = im.rank_probability(static_cast<uint32_t>(idx), req.family,
                                             theta, lp.gain, true, &raw_bonus, &logit_py);
                }
                logit_no[ui] = logit_py;
                // Cost-aware objective in log-odds (utility) space: maximize
                // expected occupancy log-odds per unit eval/time/size/thermal
                // cost. The unsquashed logit preserves exact model order when
                // cost terms are zero and avoids sigmoid saturation artifacts.
                (void)py;
                double u = logit_py;
                double cost_pen = 0.0;
                const ModelProfile & mm = im.models[ui];
                const double size_frac = (wmax > wmin && wmin > 0.0)
                        ? clampd(std::log2(static_cast<double>(mm.weights_bytes) / wmin) / wlogspan,
                                 0.0, 1.0)
                        : 0.0;
                if (im.cfg.p2.cost_aware) {
                    const double load = (resident == idx) ? 0.0 : mm.load_ms;
                    const double prompt_ms =
                            (static_cast<double>(req.task.prompt_tokens) /
                             (mm.capability.tokens_per_sec *
                              (im.cfg.prefill_factor > 0.0 ? im.cfg.prefill_factor : 1.0))) *
                            1000.0;
                    const double decode_ms =
                            static_cast<double>(req.output_tokens) /
                            (mm.capability.tokens_per_sec > 0.0
                                     ? mm.capability.tokens_per_sec
                                     : 1.0) *
                            1000.0;
                    double est_ms = load + mm.capability.fixed_latency_ms + prompt_ms +
                                    decode_ms +
                                    static_cast<double>(lp.evals) * im.cfg.ms_per_eval;
                    if (thermal_throttled) est_ms *= im.cfg.thermal_throttle_time_factor;
                    const double eval_norm = static_cast<double>(lp.evals) /
                                             im.cfg.p2.cost_eval_ref;
                    const double time_norm = est_ms / im.cfg.p2.cost_time_ref_ms;
                    cost_pen += im.cfg.p2.cost_eval_weight * eval_norm;
                    cost_pen += im.cfg.p2.cost_time_weight * time_norm;
                    cost_pen += im.cfg.p2.cost_size_weight * size_frac;
                }
                if (im.cfg.p2.thermal_aware) {
                    cost_pen += im.cfg.p2.thermal_cost_weight * temp_pressure * size_frac;
                    if (im.cfg.p2.thermal_hysteresis && im.thermal_latched) {
                        cost_pen += im.cfg.p2.thermal_latch_size_penalty * size_frac;
                    }
                }
                u -= cost_pen;
                util[ui] = u;
                // Greedy no-exploration utility for the safe fallback.
                if (im.cfg.p2.guard_global_fallback) {
                    const double prior = im.family_prior(ui, req.family);
                    double gs = prior;
                    double gn = 0.0;
                    if (ui < im.fallback_skill.size()) {
                        gs = im.fallback_skill[ui];
                        gn = static_cast<double>(im.fallback_counts[ui]);
                    } else if (ui < im.global_skill.size()) {
                        gs = im.global_skill[ui];
                        gn = static_cast<double>(im.global_counts[ui]);
                    }
                    const double ws = im.cfg.p2.guard_prior_k;
                    const double s_safe = clampd((gn * gs + ws * prior) / (gn + ws),
                                                 0.0, 1.0);
                    const double gcoef =
                            im.cfg.p2.enabled ? im.cfg.p2.gain_coeff : 0.9;
                    util_no[ui] = 4.0 * (s_safe + gcoef * lp.gain - theta) - cost_pen;
                } else {
                    util_no[ui] = logit_plain - cost_pen;
                }
            }
            int32_t best_before_switch_cost = -1;
            {
                double best_pre = -1.0e300;
                for (int32_t idx : feasible) {
                    const double v = util[static_cast<std::size_t>(idx)];
                    if (v > best_pre + 1e-12) {
                        best_pre = v;
                        best_before_switch_cost = idx;
                    }
                }
            }
            // Explicit per-switch cost away from the resident model.
            if (im.cfg.p2.switch_cost > 0.0 && resident >= 0 &&
                static_cast<std::size_t>(resident) < n &&
                geom_ok[static_cast<std::size_t>(resident)] &&
                cap_ok[static_cast<std::size_t>(resident)]) {
                for (int32_t idx : feasible) {
                    if (idx != resident) {
                        util[static_cast<std::size_t>(idx)] -= im.cfg.p2.switch_cost;
                    }
                }
            }
            int32_t best = -1;
            if (im.cfg.p2.escalation_gate) {
                int32_t cheap = feasible.front();
                for (int32_t idx : feasible) {
                    const ModelProfile & a = im.models[static_cast<std::size_t>(idx)];
                    const ModelProfile & b = im.models[static_cast<std::size_t>(cheap)];
                    if (a.weights_bytes < b.weights_bytes ||
                        (a.weights_bytes == b.weights_bytes &&
                         (tier_rank(a.capability.tier) < tier_rank(b.capability.tier) ||
                          (tier_rank(a.capability.tier) == tier_rank(b.capability.tier) &&
                           a.capability.id < b.capability.id)))) {
                        cheap = idx;
                    }
                }
                double best_u = -1.0e300;
                for (int32_t idx : feasible) {
                    bool pass = true;
                    const std::size_t ui = static_cast<std::size_t>(idx);
                    const std::size_t ci = static_cast<std::size_t>(cheap);
                    const double w = static_cast<double>(im.models[ui].weights_bytes);
                    const double wc = static_cast<double>(im.models[ci].weights_bytes);
                    if (idx != cheap && w > wc) {
                        const double rel = (w - wc) / std::max(1.0, wc);
                        const double required = im.cfg.p2.escalation_min_gain +
                                                im.cfg.p2.escalation_cost_weight * rel;
                        if (logit_no[ui] - logit_no[ci] < required) pass = false;
                    }
                    if (pass && util[ui] > best_u + 1e-12) {
                        best_u = util[ui];
                        best = idx;
                    }
                }
                if (best < 0) best = cheap;
            } else {
                double best_u = -1.0e300;
                for (int32_t idx : feasible) {
                    const std::size_t ui = static_cast<std::size_t>(idx);
                    if (util[ui] > best_u + 1e-12) {
                        best_u = util[ui];
                        best = idx;
                    }
                }
            }
            if (best < 0) best = feasible.front();
            int32_t safe_fb = -1;
            if (im.cfg.p2.safe_fallback_guard) {
                double best_no = -1.0e300;
                for (int32_t idx : feasible) {
                    const double v = util_no[static_cast<std::size_t>(idx)];
                    if (v > best_no + 1e-12) {
                        best_no = v;
                        safe_fb = idx;
                    }
                }
                if (safe_fb < 0) safe_fb = feasible.front();
                if (best != safe_fb) {
                    bool enough_obs = true;
                    if (im.cfg.p2.guard_min_obs > 0u) {
                        const std::size_t bi = static_cast<std::size_t>(best);
                        const uint32_t cnt = (req.family < kMaxFamilies && bi < im.counts.size())
                                ? im.counts[bi][req.family]
                                : 0u;
                        enough_obs = cnt >= im.cfg.p2.guard_min_obs;
                    }
                    double margin_eff = im.cfg.p2.guard_margin;
                    const bool thermal_locked = im.cfg.p2.thermal_hysteresis &&
                                                im.thermal_latched;
                    const bool burst = (im.burst_windows_left > 0u) ||
                            (im.has_window_error &&
                             im.last_window_error >
                                     im.cfg.target_error + im.cfg.p2.regime_error_jump);
                    if (im.cfg.p2.guard_relax_on_burst && burst && !thermal_locked) {
                        margin_eff = std::min(margin_eff,
                                              im.cfg.p2.guard_margin_relaxed);
                    }
                    const double adv = util[static_cast<std::size_t>(best)] -
                                       util[static_cast<std::size_t>(safe_fb)];
                    if (!enough_obs || adv <= margin_eff + 1e-12) {
                        sel_guard_ov = true;
                        best = safe_fb;
                    }
                }
            }
            if (!sel_guard_ov && resident >= 0 &&
                static_cast<std::size_t>(resident) < n &&
                geom_ok[static_cast<std::size_t>(resident)] &&
                cap_ok[static_cast<std::size_t>(resident)] &&
                util[static_cast<std::size_t>(resident)] >=
                        util[static_cast<std::size_t>(best)] - im.cfg.switch_margin) {
                if (resident != best) sel_switch_blocked = true;
                best = resident;
            }
            if (im.cfg.p2.switch_cost > 0.0 && resident >= 0 &&
                best == resident && best_before_switch_cost >= 0 &&
                best_before_switch_cost != resident) {
                sel_switch_blocked = true;
            }
            // P2-H3 runtime switch hysteresis: dwell + rolling switch cap.
            if (best != resident && resident >= 0 &&
                static_cast<std::size_t>(resident) < n &&
                geom_ok[static_cast<std::size_t>(resident)] &&
                cap_ok[static_cast<std::size_t>(resident)]) {
                bool hyst_block = false;
                if (im.cfg.p2.switch_dwell_requests > 0u &&
                    im.admitted_since_switch < im.cfg.p2.switch_dwell_requests) {
                    hyst_block = true;
                }
                if (!hyst_block && im.cfg.p2.max_switches_per_window > 0u &&
                    im.cfg.p2.switch_window_requests > 0u) {
                    uint64_t eff_switches = im.switches_in_window;
                    if (im.stats.admitted >=
                        im.switch_window_start_admitted + im.cfg.p2.switch_window_requests) {
                        eff_switches = 0;
                    }
                    if (eff_switches >= im.cfg.p2.max_switches_per_window) {
                        hyst_block = true;
                    }
                }
                if (hyst_block) {
                    sel_switch_hysteresis = true;
                    best = resident;
                }
            }
            sel_guard_fb = (safe_fb >= 0 && best == safe_fb);
            out_chosen = best;
            double raw_final = 0.0;
            out_pred = im.rank_probability(static_cast<uint32_t>(best), req.family, theta,
                                           lp.gain, false, &raw_final);
            out_raw = raw_final;
            (void)raw_no;
        };
        double pred_tmp = 0.0, raw_tmp = 0.0;
        select_p2(loop, chosen, pred_tmp, raw_tmp);
        if (im.cfg.p2.demand_alloc) {
            const double marginal = clampd(raw_tmp * (1.0 - raw_tmp) / 0.25, 0.0, 1.0);
            const double factor = clampd(
                    1.0 + im.cfg.p2.demand_alloc_strength *
                                  (marginal - im.cfg.p2.demand_alloc_baseline),
                    im.cfg.p2.demand_alloc_min, im.cfg.p2.demand_alloc_max);
            double eff_scale = base_loop_scale * factor;
            if (eff_scale > pacing_cap) eff_scale = pacing_cap;
            if (eff_scale < 0.5) eff_scale = 0.5; // >= 1 baseline eval/row
            LoopSummary loop2 = run_loop_policy(im.cfg, req.rows, Mode::Homeostatic,
                                                eff_scale > 0.0 ? eff_scale : 1.0);
            if (!loop2.ok) {
                return finish_refused(Admission::PolicyRefused, loop2.reason, Status::Refused,
                                      loop2.reason);
            }
            loop = loop2;
            select_p2(loop, chosen, pred_tmp, raw_tmp);
        }
        d.predicted_success = pred_tmp;
        d.raw_predicted_success = raw_tmp;
        pending_guard_fb = sel_guard_fb;
        pending_guard_ov = sel_guard_ov;
        pending_switch_blocked = sel_switch_blocked;
        pending_switch_hysteresis = sel_switch_hysteresis;
    } else if (im.cfg.mode == Mode::Homeostatic || im.cfg.mode == Mode::UniformBudget) {
        double best_score = -1.0;
        int32_t best = -1;
        std::vector<double> scores(n, -1.0);
        for (int32_t idx : feasible) {
            const double sc = im.rank_probability(static_cast<uint32_t>(idx), req.family,
                                                  theta, loop.gain, true);
            scores[static_cast<std::size_t>(idx)] = sc;
            if (sc > best_score + 1e-12) {
                best_score = sc;
                best = idx;
            }
        }
        if (best < 0) best = feasible.front();
        int32_t proposal = best;
        if (rs == tier_router::RouteStatus::Ok && router_idx >= 0) {
            proposal = router_idx;
        } else {
            d.fallback_used = true;
        }
        int32_t candidate = proposal;
        if (best != proposal &&
            scores[static_cast<std::size_t>(best)] >
                    scores[static_cast<std::size_t>(proposal)] + 0.01) {
            candidate = best;
        }
        const int32_t resident = im.stats.resident_model;
        if (resident >= 0 && static_cast<std::size_t>(resident) < n &&
            geom_ok[static_cast<std::size_t>(resident)] &&
            cap_ok[static_cast<std::size_t>(resident)] &&
            scores[static_cast<std::size_t>(resident)] >=
                    scores[static_cast<std::size_t>(candidate)] - im.cfg.switch_margin) {
            candidate = resident;
        }
        chosen = candidate;
        double raw_actual = 0.0;
        d.predicted_success = im.rank_probability(static_cast<uint32_t>(chosen), req.family,
                                                  theta, loop.gain, false, &raw_actual);
        d.raw_predicted_success = raw_actual;
    } else if (im.cfg.mode == Mode::RandomSelection) {
        const uint64_t h = splitmix64(im.cfg.control_seed ^ req.request_id ^
                                      (static_cast<uint64_t>(req.family) << 32));
        chosen = feasible[static_cast<std::size_t>(
                h % static_cast<uint64_t>(feasible.size()))];
        d.predicted_success = im.rank_probability(static_cast<uint32_t>(chosen), req.family,
                                                  theta, loop.gain, false,
                                                  &d.raw_predicted_success);
    } else if (im.cfg.mode == Mode::Oracle) {
        if (req.oracle_model_hint >= 0 &&
            static_cast<std::size_t>(req.oracle_model_hint) < n &&
            geom_ok[static_cast<std::size_t>(req.oracle_model_hint)] &&
            cap_ok[static_cast<std::size_t>(req.oracle_model_hint)]) {
            chosen = req.oracle_model_hint;
        } else {
            d.fallback_used = true;
            double best_score = -1.0;
            for (int32_t idx : feasible) {
                const double sc = im.rank_probability(static_cast<uint32_t>(idx), req.family,
                                                      theta, loop.gain, true);
                if (sc > best_score + 1e-12) {
                    best_score = sc;
                    chosen = idx;
                }
            }
            if (chosen < 0) chosen = feasible.front();
        }
        d.predicted_success = im.rank_probability(static_cast<uint32_t>(chosen), req.family,
                                                  theta, loop.gain, false,
                                                  &d.raw_predicted_success);
    } else if (im.cfg.mode == Mode::NoAdaptation) {
        // True no-adaptation control: frozen prior, no outcome/thermal/loop
        // feedback. Difficulty proposal from task features only; on abstention
        // picks the highest-prior-quality feasible model. Distinct from every
        // static order control even when the thermal governor never binds.
        if (rs == tier_router::RouteStatus::Ok && router_idx >= 0) {
            chosen = router_idx;
        } else {
            d.fallback_used = true;
            double best_q = -1.0;
            for (int32_t idx : feasible) {
                const ModelProfile & a = im.models[static_cast<std::size_t>(idx)];
                const double q = a.capability.quality_score;
                if (q > best_q + 1e-12 ||
                    (std::fabs(q - best_q) <= 1e-12 &&
                     (chosen < 0 ||
                      tier_rank(a.capability.tier) >
                              tier_rank(im.models[static_cast<std::size_t>(chosen)].capability.tier) ||
                      (tier_rank(a.capability.tier) ==
                               tier_rank(im.models[static_cast<std::size_t>(chosen)].capability.tier) &&
                       a.capability.id <
                               im.models[static_cast<std::size_t>(chosen)].capability.id)))) {
                    best_q = q;
                    chosen = idx;
                }
            }
        }
        if (chosen < 0) chosen = feasible.front();
        d.predicted_success = im.rank_probability(static_cast<uint32_t>(chosen), req.family,
                                                  theta, loop.gain, false,
                                                  &d.raw_predicted_success);
    } else {
        if (rs == tier_router::RouteStatus::Ok && router_idx >= 0) {
            chosen = router_idx;
        } else {
            chosen = im.fallback_static(im.cfg.mode, feasible);
            d.fallback_used = true;
        }
        if (chosen < 0) chosen = feasible.front();
        d.predicted_success = im.rank_probability(static_cast<uint32_t>(chosen), req.family,
                                                  theta, loop.gain, false,
                                                  &d.raw_predicted_success);
    }

    d.evals_planned = loop.evals;
    d.bytes_planned = loop.bytes;
    d.mean_depth = static_cast<int32_t>(std::llround(loop.mean_depth));
    d.mean_depth_exact = loop.mean_depth;
    d.mean_mode_evals = loop.mean_mode_evals;
    d.loop_gain = loop.gain;
    d.loop_receipt_sha256 = loop.receipt_sha;
    d.eval_scale = (im.cfg.mode == Mode::Homeostatic) ? im.eval_scale : 1.0;

    const ModelProfile & model = im.models[static_cast<std::size_t>(chosen)];
    d.selected_model_index = chosen;
    d.selected_model_id = model.capability.id;
    d.geometry_ok = true;
    d.geometry_cap = geom_caps[static_cast<std::size_t>(chosen)];
    d.kv_bytes_per_token = kv_tokens[static_cast<std::size_t>(chosen)];

    const bool load_needed = (im.stats.resident_model != chosen);
    const bool switched = (im.stats.resident_model >= 0 && im.stats.resident_model != chosen);
    d.switched_model = switched;
    d.switch_hysteresis_blocked = pending_switch_hysteresis;
    const double load_ms = load_needed ? model.load_ms : 0.0;
    const double prompt_ms = static_cast<double>(req.task.prompt_tokens) /
            (model.capability.tokens_per_sec * im.cfg.prefill_factor) * 1000.0;
    const double decode_ms = static_cast<double>(req.output_tokens) /
            model.capability.tokens_per_sec * 1000.0;
    double raw_time = load_ms + model.capability.fixed_latency_ms + prompt_ms + decode_ms +
            static_cast<double>(loop.evals) * im.cfg.ms_per_eval;
    if (thermal_throttled) raw_time *= im.cfg.thermal_throttle_time_factor;
    if (!std::isfinite(raw_time) || raw_time < 0.0) raw_time = 0.0;
    const uint64_t time_ms = static_cast<uint64_t>(std::llround(raw_time));
    d.load_ms_planned = static_cast<uint64_t>(std::llround(load_ms));
    d.time_ms_planned = time_ms;

    if (im.cfg.mode != Mode::Oracle) {
        if (loop.evals < 0 || loop.bytes < 0 ||
            im.stats.total_evals + static_cast<uint64_t>(loop.evals) > im.cfg.max_total_evals) {
            return finish_refused(Admission::EvalBudget, "NODATA:eval-budget-exhausted",
                                  Status::Refused, "NODATA:eval-budget-exhausted");
        }
        if (im.stats.total_bytes + static_cast<uint64_t>(loop.bytes) > im.cfg.max_total_bytes) {
            return finish_refused(Admission::ByteBudget, "NODATA:byte-budget-exhausted",
                                  Status::Refused, "NODATA:byte-budget-exhausted");
        }
        if (im.stats.total_time_ms + time_ms > im.cfg.max_total_time_ms) {
            return finish_refused(Admission::TimeBudget, "NODATA:time-budget-exhausted",
                                  Status::Refused, "NODATA:time-budget-exhausted");
        }
    }

    d.status = Status::Ok;
    d.reason = "OK";
    d.admission = Admission::Admitted;
    d.admission_reason = "OK";
    if (req.forced_model_index >= 0) d.fallback_used = true;
    seal();

    im.pending = PendingState{};
    im.pending.valid = true;
    im.pending.request_id = req.request_id;
    im.pending.family = req.family;
    im.pending.model_index = chosen;
    im.pending.admitted = true;
    im.pending.switched = switched;
    im.pending.oracle_mode = (im.cfg.mode == Mode::Oracle);
    im.pending.raw_pred = d.raw_predicted_success;
    im.pending.predicted = d.predicted_success;
    im.pending.theta = theta;
    im.pending.loop_gain = loop.gain;
    im.pending.temp_c = temp_readable ? temp_now : -1.0e9;
    im.pending.thermal_throttled = thermal_throttled;
    im.pending.evals = static_cast<uint64_t>(loop.evals);
    im.pending.bytes = static_cast<uint64_t>(loop.bytes);
    im.pending.time_ms = time_ms;
    im.pending.load_ms = d.load_ms_planned;
    im.pending.rows_count = req.rows.size();
    im.pending.guard_fallback = pending_guard_fb;
    im.pending.guard_override = pending_guard_ov;
    im.pending.switch_cost_blocked = pending_switch_blocked;
    im.pending.switch_hysteresis_blocked = pending_switch_hysteresis;
    im.pending.thermal_guard_latched =
            im.cfg.p2.thermal_aware && im.cfg.p2.thermal_hysteresis && im.thermal_latched;
    return d;
}

Status HomeostaticArchController::observe(const Outcome & outcome, std::string * reason) {
    auto fail = [&](const std::string & r) {
        if (reason) *reason = r;
        return Status::InvalidRequest;
    };
    if (!impl_->configured) return fail("RED:not-configured");
    Impl & im = *impl_;
    if (!im.pending.valid) return fail("RED:observe-without-decision");
    if (outcome.request_id != im.pending.request_id) return fail("RED:observe-request-mismatch");
    if (outcome.admitted != im.pending.admitted) return fail("RED:observe-admission-mismatch");

    const PendingState p = im.pending;
    im.pending = PendingState{};

    im.rows_seen_total += p.rows_count;
    im.stats.requests++;
    im.win_requests++;
    if (p.guard_fallback) im.stats.guard_fallbacks++;
    if (p.guard_override) im.stats.guard_overrides++;
    if (p.switch_cost_blocked) im.stats.switch_cost_blocks++;
    if (p.switch_hysteresis_blocked) im.stats.switch_hysteresis_blocks++;
    if (p.thermal_guard_latched) im.stats.thermal_guard_holds++;
    if (p.thermal_throttled) im.win_throttled++;
    if (p.temp_c > -1.0e8) {
        if (!im.win_temp_seen || p.temp_c > im.win_temp_max) {
            im.win_temp_max = p.temp_c;
            im.win_temp_seen = true;
        }
    }
    if (!p.admitted) {
        im.stats.refused++;
        im.win_refused++;
    } else {
        im.stats.admitted++;
        if (im.cfg.p2.enabled) {
            if (im.cfg.p2.max_switches_per_window > 0u &&
                im.cfg.p2.switch_window_requests > 0u &&
                im.stats.admitted >=
                        im.switch_window_start_admitted + im.cfg.p2.switch_window_requests) {
                im.switch_window_start_admitted = im.stats.admitted;
                im.switches_in_window = 0;
            }
            if (p.switched) {
                im.switches_in_window += 1u;
                im.admitted_since_switch = 0;
            } else {
                im.admitted_since_switch += 1u;
            }
        }
        if (p.switched) im.stats.model_switches++;
        im.stats.total_load_ms += p.load_ms;
        im.stats.total_time_ms += p.time_ms;
        im.stats.total_evals += p.evals;
        im.stats.total_bytes += p.bytes;
        if (p.model_index >= 0) {
            im.stats.resident_model = p.model_index;
            if (im.cfg.mode != Mode::NoAdaptation &&
                p.family < kMaxFamilies &&
                static_cast<std::size_t>(p.model_index) < im.skill.size()) {
                const double c = outcome.correct ? 1.0 : 0.0;
                double & s = im.skill[static_cast<std::size_t>(p.model_index)][p.family];
                double alpha_eff = im.cfg.skill_alpha;
                if (im.cfg.p2.enabled && im.cfg.p2.skill_alpha_error_boost > 0.0 &&
                    im.has_window_error && im.last_window_error > im.cfg.target_error) {
                    const double excess = (im.last_window_error - im.cfg.target_error) /
                                          std::max(0.02, im.cfg.target_error);
                    alpha_eff *= (1.0 + im.cfg.p2.skill_alpha_error_boost * excess);
                }
                alpha_eff = clampd(alpha_eff, 0.0, 1.0);
                if (im.cfg.p2.enabled && im.cfg.p2.latent_competence &&
                    im.cfg.p2.latent_alpha_scale != 1.0) {
                    alpha_eff = clampd(alpha_eff * im.cfg.p2.latent_alpha_scale, 0.0, 1.0);
                }
                const std::size_t mi_obs = static_cast<std::size_t>(p.model_index);
                const bool beta_mode = im.cfg.p2.enabled &&
                        im.cfg.p2.beta_competence &&
                        mi_obs < im.beta_succ.size() &&
                        p.family < im.beta_cnt[mi_obs].size();
                if (beta_mode) {
                    const double prior = im.family_prior(mi_obs, p.family);
                    const double d = clampd(im.cfg.p2.competence_decay, 0.0, 1.0);
                    const double pk = im.cfg.p2.competence_prior_k;
                    double & succ = im.beta_succ[mi_obs][p.family];
                    double & cnt = im.beta_cnt[mi_obs][p.family];
                    succ = d * succ + c;
                    cnt = d * cnt + 1.0;
                    s = clampd((succ + pk * prior) / (cnt + pk), 0.0, 1.0);
                    if (mi_obs < im.beta_g_succ.size()) {
                        double & gsucc = im.beta_g_succ[mi_obs];
                        double & gcnt = im.beta_g_cnt[mi_obs];
                        gsucc = d * gsucc + c;
                        gcnt = d * gcnt + 1.0;
                        if (mi_obs < im.global_skill.size()) {
                            im.global_skill[mi_obs] = clampd(
                                    (gsucc + pk * prior) / (gcnt + pk), 0.0, 1.0);
                        }
                    }
                } else if (im.cfg.mode == Mode::Homeostatic && im.cfg.p2.enabled &&
                    im.cfg.p2.latent_competence) {
                    // Logistic residual SGD on latent competence: do not add
                    // measurable difficulty/gain into the competence estimate.
                    const double pred = clampd(p.raw_pred, 0.001, 0.999);
                    double res = c - pred;
                    if (im.cfg.p2.latent_residual_clip > 0.0) {
                        res = clampd(res, -im.cfg.p2.latent_residual_clip,
                                     im.cfg.p2.latent_residual_clip);
                    }
                    s = clampd(s + alpha_eff * res, 0.0, 1.0);
                } else {
                    s = clampd(s + alpha_eff * (c - s), 0.0, 1.0);
                }
                im.counts[static_cast<std::size_t>(p.model_index)][p.family] += 1u;
                im.family_counts[p.family] += 1u;
                if (im.cfg.p2.enabled && !beta_mode &&
                    (im.cfg.p2.hierarchical_skill || im.cfg.p2.safe_fallback_guard) &&
                    static_cast<std::size_t>(p.model_index) < im.global_skill.size()) {
                    double & gs = im.global_skill[static_cast<std::size_t>(p.model_index)];
                    if (im.cfg.mode == Mode::Homeostatic && im.cfg.p2.latent_competence) {
                        const double pred = clampd(p.raw_pred, 0.001, 0.999);
                        double res = c - pred;
                        if (im.cfg.p2.latent_residual_clip > 0.0) {
                            res = clampd(res, -im.cfg.p2.latent_residual_clip,
                                         im.cfg.p2.latent_residual_clip);
                        }
                        gs = clampd(gs + alpha_eff * res, 0.0, 1.0);
                    } else {
                        gs = clampd(gs + alpha_eff * (c - gs), 0.0, 1.0);
                    }
                    im.global_counts[static_cast<std::size_t>(p.model_index)] += 1u;
                } else if (im.cfg.p2.enabled && beta_mode &&
                           (im.cfg.p2.hierarchical_skill ||
                            im.cfg.p2.safe_fallback_guard) &&
                           static_cast<std::size_t>(p.model_index) <
                                   im.global_counts.size()) {
                    im.global_counts[static_cast<std::size_t>(p.model_index)] += 1u;
                }
                if (im.cfg.p2.enabled && im.cfg.p2.safe_fallback_guard &&
                    static_cast<std::size_t>(p.model_index) < im.fallback_skill.size()) {
                    const std::size_t mi = static_cast<std::size_t>(p.model_index);
                    double fa = im.cfg.p2.guard_skill_alpha;
                    if (im.cfg.p2.skill_alpha_error_boost > 0.0 &&
                        im.has_window_error && im.last_window_error > im.cfg.target_error) {
                        const double excess =
                                (im.last_window_error - im.cfg.target_error) /
                                std::max(0.02, im.cfg.target_error);
                        fa *= (1.0 + im.cfg.p2.skill_alpha_error_boost * excess);
                    }
                    fa = clampd(fa, 0.0, 1.0);
                    double & fs = im.fallback_skill[mi];
                    fs = clampd(fs + fa * ((outcome.correct ? 1.0 : 0.0) - fs), 0.0, 1.0);
                    if (im.fallback_counts[mi] < 1000000u) im.fallback_counts[mi]++;
                }
                if (im.cfg.mode == Mode::Homeostatic || im.cfg.mode == Mode::UniformBudget) {
                    calibration::Sample sample;
                    sample.score = clampd(p.raw_pred, 0.0, 1.0);
                    sample.correct = outcome.correct ? 1u : 0u;
                    im.calib_history.push_back(sample);
                    if (im.calib_history.size() > im.cfg.calibration_window) {
                        im.calib_history.erase(im.calib_history.begin());
                    }
                }
            }
        }
        im.win_answered++;
        if (outcome.correct) {
            im.stats.correct++;
            im.win_correct++;
        } else {
            im.stats.answered_incorrect++;
        }
    }

    if (im.win_requests >= im.cfg.window) {
        im.stats.windows++;
        const bool warmup = im.stats.windows <= im.cfg.warmup_windows;
        if (warmup) im.stats.warmup_windows_seen++;
        const double error = (im.win_answered > 0)
                ? 1.0 - static_cast<double>(im.win_correct) /
                          static_cast<double>(im.win_answered)
                : 1.0;
        if (im.cfg.p2.enabled && im.cfg.p2.change_detection &&
            im.has_window_error && error > im.cfg.p2.change_error_level &&
            error > im.last_window_error + im.cfg.p2.change_error_jump) {
            im.burst_windows_left = im.cfg.p2.change_burst_windows;
            // Reset UCB visit counts on detected regime change so stale
            // exploration priors do not suppress re-sampling; skill estimates
            // are kept and updated with error-boosted alpha.
            for (auto & row : im.counts) {
                for (uint32_t & v : row) v = 0u;
            }
            for (uint32_t & v : im.family_counts) v = 0u;
        } else if (im.burst_windows_left > 0u) {
            im.burst_windows_left--;
        }
        if (im.cfg.p2.enabled && im.cfg.p2.regime_detect) {
            if (im.has_window_error) {
                const bool jump = error > im.cfg.p2.regime_error_level &&
                                  error > im.last_window_error +
                                                  im.cfg.p2.regime_error_jump;
                const bool high = error > im.cfg.p2.regime_error_level;
                if (jump) {
                    im.regime_bad_windows = im.cfg.p2.regime_confirm_windows;
                } else if (high) {
                    im.regime_bad_windows++;
                } else {
                    im.regime_bad_windows = 0u;
                }
                if (im.regime_bad_windows >= im.cfg.p2.regime_confirm_windows) {
                    im.regime_bad_windows = 0u;
                    im.stats.regime_events++;
                    if (im.cfg.p2.change_burst_windows > im.burst_windows_left) {
                        im.burst_windows_left = im.cfg.p2.change_burst_windows;
                    }
                    if (im.cfg.p2.regime_reset_counts) {
                        for (auto & row : im.counts) {
                            for (uint32_t & v : row) v = 0u;
                        }
                        for (uint32_t & v : im.family_counts) v = 0u;
                        if (im.cfg.p2.beta_competence) {
                            // Forget most stale evidence while retaining a
                            // small weighted posterior (fast shift adaptation).
                            for (auto & row : im.beta_succ) {
                                for (double & v : row) v *= 0.10;
                            }
                            for (auto & row : im.beta_cnt) {
                                for (double & v : row) v *= 0.10;
                            }
                            for (double & v : im.beta_g_succ) v *= 0.10;
                            for (double & v : im.beta_g_cnt) v *= 0.10;
                        }
                    }
                    if (im.cfg.p2.regime_revert_resident) {
                        im.stats.resident_model = -1;
                    }
                }
            } else {
                im.regime_bad_windows = 0u;
            }
        }
        im.last_window_error = error;
        im.has_window_error = true;
        bool updated = false;
        if (!warmup && im.cfg.mode == Mode::Homeostatic) {
            const double e = error - im.cfg.target_error;
            if (im.cfg.p2.enabled && im.cfg.p2.pi_stable) {
                if ((im.cfg.p2.scale_cooldown_windows > 0u ||
                     im.cfg.p2.scale_flip_cooldown_windows > 0u) &&
                    im.scale_cooldown_left > 0u) {
                    im.stats.window_holds++;
                    im.stats.eval_scale_cooldown_holds++;
                    im.scale_pending_dir = 0;
                    im.scale_pending_count = 0;
                    im.scale_cooldown_left--;
                } else {
                int dir = 0;
                if (e > im.cfg.p2.scale_up_deadband) dir = 1;
                else if (e < -im.cfg.p2.scale_down_deadband) dir = -1;
                if (dir == 0) {
                    im.stats.window_holds++;
                    im.stats.eval_scale_band_holds++;
                    im.scale_pending_dir = 0;
                    im.scale_pending_count = 0;
                    if (im.scale_cooldown_left > 0u) im.scale_cooldown_left--;
                } else {
                    if (dir == im.scale_pending_dir) {
                        im.scale_pending_count++;
                    } else {
                        im.scale_pending_dir = dir;
                        im.scale_pending_count = 1;
                    }
                    if (im.scale_pending_count < im.cfg.p2.scale_confirm_windows) {
                        im.stats.window_holds++;
                        im.stats.eval_scale_confirm_holds++;
                        if (im.scale_cooldown_left > 0u) im.scale_cooldown_left--;
                    } else {
                        const bool thermal_hot = im.win_temp_seen &&
                                im.win_temp_max >= im.cfg.p2.thermal_soft_temp + 8.0;
                        const bool thermal_latched =
                                im.cfg.p2.thermal_hysteresis && im.thermal_latched;
                        const bool thermal_guard_block =
                                im.cfg.p2.thermal_aware && im.cfg.p2.thermal_scale_guard &&
                                dir > 0 &&
                                (im.win_throttled > 0u || thermal_hot || thermal_latched);
                        if (thermal_guard_block) {
                            im.stats.window_holds++;
                            im.stats.eval_scale_thermal_holds++;
                        } else {
                            const bool sat_up = dir > 0 &&
                                    im.eval_scale >= im.cfg.eval_scale_max - 1e-12;
                            const bool sat_dn = dir < 0 &&
                                    im.eval_scale <= im.cfg.eval_scale_min + 1e-12;
                            double integ_new = im.integral;
                            if (!sat_up && !sat_dn) {
                                integ_new = im.integral * (1.0 - im.cfg.p2.integral_leak) + e;
                                integ_new = clampd(integ_new, -3.0, 3.0);
                            }
                            const double desired =
                                    1.0 + im.cfg.kp * e + im.cfg.ki * integ_new;
                            const double delta = clampd(desired - im.eval_scale,
                                                        -im.cfg.slew_max, im.cfg.slew_max);
                            const double unsat = im.eval_scale + delta;
                            const double next = clampd(unsat, im.cfg.eval_scale_min,
                                                       im.cfg.eval_scale_max);
                            if (std::fabs(unsat - next) > 1e-12 && im.cfg.ki > 1e-9) {
                                integ_new = clampd(
                                        integ_new - im.cfg.p2.antiwindup_backcalc *
                                                            (unsat - next) / im.cfg.ki,
                                        -3.0, 3.0);
                            }
                            im.integral = integ_new;
                            if (std::fabs(next - im.eval_scale) > 1e-12) {
                                const int old_dir = im.last_scale_dir;
                                const int applied = next > im.eval_scale ? 1 : -1;
                                if (old_dir != 0 &&
                                    applied != old_dir) {
                                    im.stats.eval_scale_sign_flips++;
                                }
                                im.last_scale_dir = applied;
                                if (applied > 0) im.stats.eval_scale_updates_up++;
                                else im.stats.eval_scale_updates_down++;
                                im.eval_scale = next;
                                im.stats.window_updates++;
                                updated = true;
                                uint32_t cool = im.cfg.p2.scale_cooldown_windows;
                                if (old_dir != 0 && applied != old_dir) {
                                    cool = std::max(cool,
                                            im.cfg.p2.scale_flip_cooldown_windows);
                                }
                                im.scale_cooldown_left = cool;
                            } else {
                                im.stats.window_holds++;
                            }
                            im.scale_pending_dir = 0;
                            im.scale_pending_count = 0;
                        }
                    }
                }
                }
            } else if (std::fabs(e) <= im.cfg.deadband) {
                im.stats.window_holds++;
            } else {
                im.integral = clampd(im.integral + e, -3.0, 3.0);
                const double desired = 1.0 + im.cfg.kp * e + im.cfg.ki * im.integral;
                const double delta = clampd(desired - im.eval_scale, -im.cfg.slew_max,
                                            im.cfg.slew_max);
                const double next = clampd(im.eval_scale + delta, im.cfg.eval_scale_min,
                                           im.cfg.eval_scale_max);
                if (std::fabs(next - im.eval_scale) > 1e-12) {
                    im.eval_scale = next;
                    im.stats.window_updates++;
                    updated = true;
                } else {
                    im.stats.window_holds++;
                }
            }
        }
        (void)updated;
        if ((im.cfg.mode == Mode::Homeostatic || im.cfg.mode == Mode::UniformBudget) &&
            im.calib_history.size() >= 8u) {
            calibration::FitOptions opt;
            opt.kind = calibration::CalibratorKind::Temperature;
            opt.holdout_fraction = 0.25;
            opt.split_seed = im.cfg.calibration_split_seed + im.stats.windows;
            opt.bins = im.cfg.calibration_bins;
            const calibration::FitReport fr = calibration::fit_binary(im.calib_history, opt);
            if (fr.status == calibration::Status::Ok) {
                im.calib = fr.params;
                im.has_calib = true;
                im.stats.calibration_fits++;
                im.stats.last_calibration_reason = "OK";
            } else {
                im.stats.calibration_failures++;
                const std::string r = fr.reason.empty() ? "fit-failed" : fr.reason;
                im.stats.last_calibration_reason = calibration::status_token(fr.status, r);
            }
        }
        im.stats.eval_scale = im.eval_scale;
        im.stats.integral = im.integral;
        im.stats.last_scale_direction = im.last_scale_dir;
        im.stats.eval_scale_history.push_back(im.eval_scale);
        im.win_requests = im.win_answered = im.win_correct = im.win_refused = 0;
        im.win_throttled = 0;
        im.win_temp_max = 0.0;
        im.win_temp_seen = false;
    }
    im.stats.eval_scale = im.eval_scale;
    im.stats.integral = im.integral;
    seal_stats(im.stats);
    if (reason) *reason = "OK";
    return Status::Ok;
}

Status HomeostaticArchController::reset(std::string * reason) {
    if (!impl_->configured) {
        if (reason) *reason = "RED:not-configured";
        return Status::InvalidRequest;
    }
    impl_->reset_state();
    if (reason) *reason = "OK";
    return Status::Ok;
}

} // namespace homeo
} // namespace cyber_llama
