#include "cyber_llama/autotuner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <sstream>

namespace cyber_llama {
namespace autotune {

namespace {

constexpr uint64_t kMiB = 1024ULL * 1024ULL;

bool finite_d(double v) noexcept {
    return std::isfinite(v);
}

uint32_t clamp_u32(uint32_t v, uint32_t lo, uint32_t hi) noexcept {
    if (hi < lo) return lo;
    return std::max(lo, std::min(v, hi));
}

double clamp_d(double v, double lo, double hi) noexcept {
    return std::max(lo, std::min(v, hi));
}

uint64_t kv_bytes_per_token(KvCodec codec) noexcept {
    switch (codec) {
        case KvCodec::LosslessCkv2: return 512ULL;
        case KvCodec::MpsLowRank:   return 256ULL;
    }
    return 512ULL;
}

bool codec_allowed(KvCodec codec, KvCodec max_codec) noexcept {
    if (max_codec == KvCodec::LosslessCkv2) return codec == KvCodec::LosslessCkv2;
    return codec == KvCodec::LosslessCkv2 || codec == KvCodec::MpsLowRank;
}

std::string format_params(const TunerParams & p) {
    std::ostringstream os;
    os << "slots=" << p.max_slots
       << ";parallel=" << p.max_parallel
       << ";ctx=" << p.context_tokens
       << ";loops=" << p.loop_passes
       << ";codec=" << static_cast<uint32_t>(p.kv_codec)
       << ";threads=" << p.threads
       << ";ccx=" << p.ccx_hint
       << ";hop=" << p.hop_budget;
    return os.str();
}

bool validate_config(const TunerConfig & c, const char ** reason) noexcept {
    const SafeBounds & b = c.bounds;
    if (b.min_slots < 1 || b.min_slots > b.max_slots) { *reason = "INVALID:safe-bounds-slots"; return false; }
    if (b.min_parallel < 1 || b.min_parallel > b.max_parallel) { *reason = "INVALID:safe-bounds-parallel"; return false; }
    if (b.min_context_tokens < 1 || b.min_context_tokens > b.max_context_tokens) { *reason = "INVALID:safe-bounds-context"; return false; }
    if (b.min_loop_passes < 1 || b.min_loop_passes > b.max_loop_passes) { *reason = "INVALID:safe-bounds-loops"; return false; }
    if (b.min_hop_budget > b.max_hop_budget) { *reason = "INVALID:safe-bounds-hop"; return false; }
    if (b.min_threads < 1 || b.min_threads > b.max_threads) { *reason = "INVALID:safe-bounds-threads"; return false; }
    if (b.max_ccx_hints < 1) { *reason = "INVALID:safe-bounds-ccx"; return false; }
    if (b.min_vram_headroom_bytes == 0 || b.min_ram_headroom_bytes == 0) { *reason = "INVALID:safe-bounds-headroom"; return false; }
    if (!finite_d(b.max_kv_ratio) || b.max_kv_ratio <= 0.0 || b.max_kv_ratio > 2.0) { *reason = "INVALID:safe-bounds-kv-ratio"; return false; }
    if (!finite_d(b.max_p95_latency_ms) || b.max_p95_latency_ms <= 0.0) { *reason = "INVALID:safe-bounds-latency"; return false; }
    if (c.min_samples < 1) { *reason = "INVALID:min-samples"; return false; }
    if (!finite_d(c.exploration_c) || c.exploration_c < 0.0) { *reason = "INVALID:exploration-c"; return false; }
    if (!finite_d(c.exploration_decay) || c.exploration_decay < 0.0) { *reason = "INVALID:exploration-decay"; return false; }
    if (!finite_d(c.reward_decay) || c.reward_decay <= 0.0 || c.reward_decay >= 1.0) { *reason = "INVALID:reward-decay"; return false; }
    if (!finite_d(c.hysteresis_margin) || c.hysteresis_margin < 0.0) { *reason = "INVALID:hysteresis"; return false; }
    if (!finite_d(c.epsilon0) || c.epsilon0 < 0.0 || c.epsilon0 > 1.0) { *reason = "INVALID:epsilon"; return false; }
    if (!finite_d(c.epsilon_decay) || c.epsilon_decay < 0.0) { *reason = "INVALID:epsilon-decay"; return false; }
    if (!finite_d(c.e_safe_factor) || c.e_safe_factor < 1.0) { *reason = "INVALID:e-safe-factor"; return false; }
    if (!finite_d(c.e_breach_factor) || c.e_breach_factor <= 0.0 || c.e_breach_factor >= 1.0) { *reason = "INVALID:e-breach-factor"; return false; }
    if (!finite_d(c.e_fallback_threshold) || c.e_fallback_threshold <= 0.0) { *reason = "INVALID:e-threshold"; return false; }
    if (c.seed == 0) { *reason = "INVALID:seed-zero"; return false; }
    return true;
}

} // namespace

const char * kv_codec_name(KvCodec codec) noexcept {
    switch (codec) {
        case KvCodec::LosslessCkv2: return "ckv2-lossless";
        case KvCodec::MpsLowRank:   return "mps-low-rank";
    }
    return "unknown";
}

bool operator==(const TunerParams & a, const TunerParams & b) noexcept {
    return a.max_slots == b.max_slots &&
           a.max_parallel == b.max_parallel &&
           a.context_tokens == b.context_tokens &&
           a.loop_passes == b.loop_passes &&
           a.kv_codec == b.kv_codec &&
           a.threads == b.threads &&
           a.ccx_hint == b.ccx_hint &&
           a.hop_budget == b.hop_budget;
}

const char * autotune_status_reason(AutotuneStatus status) noexcept {
    switch (status) {
        case AutotuneStatus::Ok:                 return "OK";
        case AutotuneStatus::FallbackSafety:     return "FALLBACK:safety-breach";
        case AutotuneStatus::NoDataMissing:      return "NODATA:missing-telemetry";
        case AutotuneStatus::NoDataNonFinite:    return "NODATA:nonfinite-telemetry";
        case AutotuneStatus::NoDataInsufficient: return "NODATA:insufficient-telemetry";
        case AutotuneStatus::NoDataTainted:      return "NODATA:nodata-tainted";
        case AutotuneStatus::NoDataUnsafe:       return "NODATA:unsafe-telemetry";
        case AutotuneStatus::NoDataNoSafeArm:    return "NODATA:no-safe-candidate";
        case AutotuneStatus::InvalidConfig:      return "NODATA:invalid-config";
    }
    return "NODATA:unknown";
}

const char * autotune_execution_class() noexcept {
    const char * result = "classical-cpu-deterministic";
    return result;
}

ResourceEstimate estimate_resources(const TunerParams & p) noexcept {
    // Conservative deterministic capacity model: per-session KV footprint plus
    // bounded per-slot/parallel working memory. Not a live measurement.
    const uint64_t slots = static_cast<uint64_t>(p.max_slots);
    const uint64_t parallel = static_cast<uint64_t>(p.max_parallel);
    const uint64_t ctx = static_cast<uint64_t>(p.context_tokens);
    const uint64_t kv = ctx * kv_bytes_per_token(p.kv_codec) * parallel;
    ResourceEstimate e;
    e.vram_bytes = parallel * 48ULL * kMiB + slots * 4ULL * kMiB + kv;
    e.ram_bytes  = slots * 8ULL * kMiB + parallel * 24ULL * kMiB +
                   ctx * 64ULL * parallel;
    return e;
}

bool params_within_bounds(const TunerParams & p, const SafeBounds & b) noexcept {
    if (p.max_slots < b.min_slots || p.max_slots > b.max_slots) return false;
    if (p.max_parallel < b.min_parallel || p.max_parallel > b.max_parallel) return false;
    if (p.max_parallel > p.max_slots) return false;
    if (p.context_tokens < b.min_context_tokens || p.context_tokens > b.max_context_tokens) return false;
    if (p.loop_passes < b.min_loop_passes || p.loop_passes > b.max_loop_passes) return false;
    if (p.hop_budget < b.min_hop_budget || p.hop_budget > b.max_hop_budget) return false;
    if (p.threads < b.min_threads || p.threads > b.max_threads) return false;
    if (p.ccx_hint >= b.max_ccx_hints) return false;
    if (!codec_allowed(p.kv_codec, b.max_kv_codec)) return false;
    return true;
}

bool params_safe_for_telemetry(
        const TunerParams & params,
        const Telemetry & telemetry,
        const SafeBounds & bounds) noexcept {
    if (!params_within_bounds(params, bounds)) return false;
    const ResourceEstimate est = estimate_resources(params);
    if (est.vram_bytes > telemetry.vram_headroom_bytes) return false;
    if (telemetry.vram_headroom_bytes - est.vram_bytes < bounds.min_vram_headroom_bytes) return false;
    if (est.ram_bytes > telemetry.ram_headroom_bytes) return false;
    if (telemetry.ram_headroom_bytes - est.ram_bytes < bounds.min_ram_headroom_bytes) return false;
    return true;
}

double telemetry_score(const Telemetry & t) noexcept {

    const double latency_factor = 1.0 / (1.0 + t.latency_p95_ms / 1000.0);
    const double queue_factor = 1.0 / (1.0 + 0.02 * static_cast<double>(t.queue_depth));
    const double error_factor = 1.0 / (1.0 + 2.0 * static_cast<double>(t.error_count) +
                                             4.0 * static_cast<double>(t.safety_violations));
    const double kv_factor = 1.0 - 0.25 * clamp_d(t.kv_ratio, 0.0, 1.0);
    const double throughput_product = latency_factor * queue_factor * error_factor * kv_factor;
    double r = t.tokens_per_sec * throughput_product;
    if (!finite_d(r) || r < 0.0) r = 0.0;
    return clamp_d(r, 0.0, 1.0e6);
}

TelemetryValidation validate_telemetry(
        const Telemetry & t,
        const TunerConfig & cfg) noexcept {
    if (!t.present || t.sample_count == 0) {
        return {AutotuneStatus::NoDataMissing, autotune_status_reason(AutotuneStatus::NoDataMissing), false};
    }
    if (!finite_d(t.latency_p50_ms) || !finite_d(t.latency_p95_ms) ||
        !finite_d(t.tokens_per_sec) || !finite_d(t.kv_ratio)) {
        return {AutotuneStatus::NoDataNonFinite, autotune_status_reason(AutotuneStatus::NoDataNonFinite), false};
    }
    if (t.latency_p50_ms < 0.0 || t.latency_p95_ms < 0.0 ||
        t.latency_p95_ms + 1e-9 < t.latency_p50_ms ||
        t.tokens_per_sec < 0.0 || t.tokens_per_sec > 1.0e9 ||
        t.kv_ratio < 0.0 || t.kv_ratio > 4.0 ||
        t.loop_depth > 1024 || t.hop_depth > 1024 ||
        t.queue_depth > 1000000u) {
        return {AutotuneStatus::NoDataUnsafe, autotune_status_reason(AutotuneStatus::NoDataUnsafe), false};
    }
    if (t.sample_count < cfg.min_samples) {
        return {AutotuneStatus::NoDataInsufficient, autotune_status_reason(AutotuneStatus::NoDataInsufficient), false};
    }
    if (t.nodata_count > cfg.max_nodata_count) {
        return {AutotuneStatus::NoDataTainted, autotune_status_reason(AutotuneStatus::NoDataTainted), false};
    }
    return {AutotuneStatus::Ok, "OK", true};
}

std::string OnlineAutotuner::canonical_digest_hex(const std::string & canonical_bytes) {
    // FNV-1a 64: simple canonical integrity digest, not cryptographic.
    uint64_t h = 0xcbf29ce484222325ULL;
    for (unsigned char c : canonical_bytes) {
        h ^= static_cast<uint64_t>(c);
        h *= 0x100000001b3ULL;
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "fnv1a64:%016llx",
                  static_cast<unsigned long long>(h));
    return std::string(buf);
}

std::string OnlineAutotuner::params_digest(const TunerParams & params) {
    return canonical_digest_hex("params|" + format_params(params));
}

OnlineAutotuner::OnlineAutotuner(TunerConfig cfg) : cfg_(cfg) {
    config_valid_ = validate_config(cfg_, &config_error_);
    if (!config_valid_) config_error_ = autotune_status_reason(AutotuneStatus::InvalidConfig);
    build_candidates();
    arms_.assign(candidates_.size(), ArmState{});
    rng_state_ = cfg_.seed ? cfg_.seed : 0x9E3779B97F4A7C15ULL;
}

void OnlineAutotuner::build_candidates() {
    const SafeBounds & b = cfg_.bounds;
    // Conservative first; the remaining entries span the safe box corners.
    const std::vector<TunerParams> templates = {
        {2, 1, 2048,  1, KvCodec::LosslessCkv2, 4,  0, 1},
        {4, 2, 4096,  2, KvCodec::LosslessCkv2, 8,  0, 2},
        {4, 2, 8192,  2, KvCodec::LosslessCkv2, 12, 0, 2},
        {6, 2, 8192,  2, KvCodec::LosslessCkv2, 12, 1, 2},
        {8, 4, 8192,  2, KvCodec::LosslessCkv2, 16, 1, 2},
        {8, 4, 16384, 2, KvCodec::LosslessCkv2, 16, 1, 3},
        {8, 4, 16384, 3, KvCodec::LosslessCkv2, 24, 2, 4},
        {8, 4, 16384, 2, KvCodec::MpsLowRank,   24, 1, 2},
        {8, 8, 16384, 2, KvCodec::MpsLowRank,   32, 2, 2},
        {4, 2, 8192,  4, KvCodec::MpsLowRank,   8,  0, 4},
        {4, 2, 4096,  3, KvCodec::MpsLowRank,   8,  0, 3},
        {8, 2, 32768, 1, KvCodec::MpsLowRank,   16, 3, 1},
        {1, 1, 512,   1, KvCodec::LosslessCkv2, 1,  0, 0},
    };
    candidates_.clear();
    for (const TunerParams & t : templates) {
        TunerParams p = t;
        p.max_slots = clamp_u32(p.max_slots, b.min_slots, b.max_slots);
        const uint32_t par_hi = std::min(b.max_parallel, p.max_slots);
        p.max_parallel = clamp_u32(p.max_parallel, b.min_parallel, std::max(b.min_parallel, par_hi));
        if (p.max_parallel > p.max_slots) p.max_parallel = p.max_slots;
        p.context_tokens = clamp_u32(p.context_tokens, b.min_context_tokens, b.max_context_tokens);
        p.loop_passes = clamp_u32(p.loop_passes, b.min_loop_passes, b.max_loop_passes);
        p.hop_budget = clamp_u32(p.hop_budget, b.min_hop_budget, b.max_hop_budget);
        p.threads = clamp_u32(p.threads, b.min_threads, b.max_threads);
        p.ccx_hint = clamp_u32(p.ccx_hint, 0u, b.max_ccx_hints - 1u);
        if (!codec_allowed(p.kv_codec, b.max_kv_codec)) p.kv_codec = KvCodec::LosslessCkv2;
        if (!params_within_bounds(p, b)) continue;
        bool dup = false;
        for (const TunerParams & ex : candidates_) {
            if (ex == p) { dup = true; break; }
        }
        if (!dup) candidates_.push_back(p);
    }
    if (candidates_.empty()) {
        candidates_.push_back(TunerParams{1, 1, b.min_context_tokens, 1,
                                          KvCodec::LosslessCkv2, b.min_threads, 0, 0});
    }
    conservative_arm_ = 0;
}

bool OnlineAutotuner::telemetry_safety_breach(const Telemetry & t) const noexcept {
    const SafeBounds & b = cfg_.bounds;
    if (t.safety_violations > 0) return true;
    if (t.error_count > b.max_errors) return true;
    if (t.latency_p95_ms > b.max_p95_latency_ms) return true;
    if (t.queue_depth > b.max_queue_depth) return true;
    if (t.kv_ratio > b.max_kv_ratio) return true;
    if (t.vram_headroom_bytes < b.min_vram_headroom_bytes) return true;
    if (t.ram_headroom_bytes < b.min_ram_headroom_bytes) return true;
    return false;
}

double OnlineAutotuner::reward_of(const Telemetry & t) const noexcept {
    return telemetry_score(t);
}

double OnlineAutotuner::epsilon_at(uint64_t step) const noexcept {
    if (cfg_.epsilon0 <= 0.0) return 0.0;
    const double eps = cfg_.epsilon0 / (1.0 + cfg_.epsilon_decay * static_cast<double>(step));
    return clamp_d(eps, 0.0, 1.0);
}

uint64_t OnlineAutotuner::next_random() {
    uint64_t x = rng_state_;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state_ = x;
    return x * 2685821657736338717ULL;
}

double OnlineAutotuner::ucb_score(uint32_t arm, uint64_t step) const noexcept {
    const ArmState & s = arms_[arm];
    const double logt = std::log(static_cast<double>(step) + 2.0);
    const double scale = std::max(1.0, reward_scale_);
    if (s.pulls == 0) {
        // Optimistic un-pulled arms: try every safe arm once before exploiting.
        return scale * (1.0 + cfg_.exploration_c * std::sqrt(logt));
    }
    const double n = static_cast<double>(s.pulls);
    const double decay = 1.0 / (1.0 + cfg_.exploration_decay * static_cast<double>(step));
    return s.mean_reward +
           cfg_.exploration_c * scale * decay * std::sqrt(logt / (n + 1.0));
}

Decision OnlineAutotuner::make_decision(
        AutotuneStatus status,
        bool allowed,
        bool accepted,
        bool fallback,
        const char * reason,
        uint32_t arm,
        const Telemetry & telemetry) {
    Decision d;
    if (candidates_.empty()) {
        candidates_.push_back(TunerParams{});
        conservative_arm_ = 0;
    }
    const uint32_t safe_arm = arm < candidates_.size() ? arm : conservative_arm_;
    d.status = status;
    d.allowed = allowed;
    d.accepted_telemetry = accepted;
    d.used_fallback = fallback;
    d.reason = reason;
    d.arm = safe_arm;
    d.params = candidates_[safe_arm];
    d.step = step_;
    d.execution_class = autotune_execution_class();
    d.config_digest = params_digest(d.params);

    std::ostringstream os;
    os << "receipt|v=1|exec=" << d.execution_class
       << "|step=" << d.step
       << "|status=" << static_cast<int32_t>(d.status)
       << "|allowed=" << (d.allowed ? 1 : 0)
       << "|fallback=" << (d.used_fallback ? 1 : 0)
       << "|arm=" << d.arm
       << "|cfg=" << d.config_digest
       << "|reason=" << d.reason;
    os.setf(std::ios::fixed);
    os.precision(6);
    os << "|samples=" << telemetry.sample_count
       << "|p50=" << telemetry.latency_p50_ms
       << "|p95=" << telemetry.latency_p95_ms
       << "|tps=" << telemetry.tokens_per_sec
       << "|vram=" << telemetry.vram_headroom_bytes
       << "|ram=" << telemetry.ram_headroom_bytes
       << "|kv=" << telemetry.kv_ratio
       << "|loop=" << telemetry.loop_depth
       << "|hop=" << telemetry.hop_depth
       << "|queue=" << telemetry.queue_depth
       << "|err=" << telemetry.error_count
       << "|nodata=" << telemetry.nodata_count
       << "|sv=" << telemetry.safety_violations;
    d.receipt_digest = canonical_digest_hex(os.str());
    return d;
}

Decision OnlineAutotuner::decide(const Telemetry & telemetry) {
    if (!config_valid_) {
        return make_decision(AutotuneStatus::InvalidConfig, false, false, false,
                             config_error_, conservative_arm_, telemetry);
    }
    const TelemetryValidation tv = validate_telemetry(telemetry, cfg_);
    if (!tv.ok) {
        ++rejected_;
        return make_decision(tv.status, false, false, true, tv.reason,
                             conservative_arm_, telemetry);
    }

    ++accepted_;
    ++step_;
    const bool breach = telemetry_safety_breach(telemetry);

    // Update the arm that produced this telemetry before selecting the next.
    if (has_active_ && active_arm_ < arms_.size()) {
        ArmState & s = arms_[active_arm_];
        const double r = reward_of(telemetry);
        if (r > reward_scale_) reward_scale_ = r;
        if (s.pulls == 0) {
            s.mean_reward = r;
        } else {
            s.mean_reward = cfg_.reward_decay * s.mean_reward +
                            (1.0 - cfg_.reward_decay) * r;
        }
        ++s.pulls;
        s.last_pull_step = step_;
        if (breach) {
            s.e_value = std::max(1.0e-9, s.e_value * cfg_.e_breach_factor);
            ++s.safety_breaches;
        } else {
            s.e_value = std::min(64.0, s.e_value * cfg_.e_safe_factor);
        }
    }

    auto arm_eligible = [&](uint32_t arm) -> bool {
        if (arm >= candidates_.size()) return false;
        if (!params_safe_for_telemetry(candidates_[arm], telemetry, cfg_.bounds)) return false;
        // The conservative arm is the designated fallback and remains eligible
        // once resource-safe; other arms must pass the e-process gate.
        if (arm == conservative_arm_) return true;
        if (arms_[arm].e_value < cfg_.e_fallback_threshold) return false;
        return true;
    };
    auto conservative_safe = [&]() -> bool {
        return params_safe_for_telemetry(candidates_[conservative_arm_], telemetry, cfg_.bounds);
    };

    // Hard safety breach -> conservative fallback + cooldown.
    if (breach) {
        ++safety_fallbacks_;
        cooldown_remaining_ = cfg_.safety_cooldown;
        active_arm_ = conservative_arm_;
        has_active_ = true;
        last_switch_step_ = step_;
        if (!conservative_safe()) {
            return make_decision(AutotuneStatus::NoDataNoSafeArm, false, true, true,
                                 autotune_status_reason(AutotuneStatus::NoDataNoSafeArm),
                                 conservative_arm_, telemetry);
        }
        return make_decision(AutotuneStatus::FallbackSafety, true, true, true,
                             autotune_status_reason(AutotuneStatus::FallbackSafety),
                             conservative_arm_, telemetry);
    }

    // Cooldown keeps the conservative fallback before e-process collapse is
    // re-evaluated, allowing safe observations to recover evidence.
    if (cooldown_remaining_ > 0) {
        --cooldown_remaining_;
        active_arm_ = conservative_arm_;
        has_active_ = true;
        if (!conservative_safe()) {
            return make_decision(AutotuneStatus::NoDataNoSafeArm, false, true, true,
                                 autotune_status_reason(AutotuneStatus::NoDataNoSafeArm),
                                 conservative_arm_, telemetry);
        }
        return make_decision(AutotuneStatus::Ok, true, true, true,
                             "OK:safety-cooldown", conservative_arm_, telemetry);
    }

    // e-process collapse on the active non-fallback arm -> conservative fallback.
    if (has_active_ && active_arm_ != conservative_arm_ &&
        active_arm_ < arms_.size() &&
        arms_[active_arm_].e_value < cfg_.e_fallback_threshold) {
        ++safety_fallbacks_;
        cooldown_remaining_ = cfg_.safety_cooldown;
        active_arm_ = conservative_arm_;
        has_active_ = true;
        last_switch_step_ = step_;
        if (!conservative_safe()) {
            return make_decision(AutotuneStatus::NoDataNoSafeArm, false, true, true,
                                 autotune_status_reason(AutotuneStatus::NoDataNoSafeArm),
                                 conservative_arm_, telemetry);
        }
        return make_decision(AutotuneStatus::FallbackSafety, true, true, true,
                             autotune_status_reason(AutotuneStatus::FallbackSafety),
                             conservative_arm_, telemetry);
    }

    if (!has_active_) {
        uint32_t pick = conservative_arm_;
        if (!arm_eligible(pick)) {
            pick = candidates_.size();
            for (uint32_t a = 0; a < candidates_.size(); ++a) {
                if (arm_eligible(a)) { pick = a; break; }
            }
            if (pick == candidates_.size()) {
                return make_decision(AutotuneStatus::NoDataNoSafeArm, false, true, true,
                                     autotune_status_reason(AutotuneStatus::NoDataNoSafeArm),
                                     conservative_arm_, telemetry);
            }
        }
        active_arm_ = pick;
        has_active_ = true;
        last_switch_step_ = step_;
        return make_decision(AutotuneStatus::Ok, true, true, pick == conservative_arm_,
                             "OK:initial-conservative", active_arm_, telemetry);
    }

    std::vector<uint32_t> eligible;
    eligible.reserve(candidates_.size());
    for (uint32_t a = 0; a < candidates_.size(); ++a) {
        if (arm_eligible(a)) eligible.push_back(a);
    }
    if (eligible.empty()) {
        return make_decision(AutotuneStatus::NoDataNoSafeArm, false, true, true,
                             autotune_status_reason(AutotuneStatus::NoDataNoSafeArm),
                             conservative_arm_, telemetry);
    }

    const bool current_ok = arm_eligible(active_arm_);
    uint32_t chosen = current_ok ? active_arm_ : eligible.front();
    const char * reason = "OK:ucb";
    bool changed = false;

    // Decaying deterministic epsilon exploration (still safety-filtered).
    const double u = static_cast<double>(next_random() >> 11) / 9007199254740992.0;
    if (eligible.size() > 1 && u < epsilon_at(step_)) {
        const uint32_t idx = static_cast<uint32_t>(next_random() % eligible.size());
        chosen = eligible[idx];
        reason = "OK:epsilon-explore";
        changed = (chosen != active_arm_);
    } else {
        uint32_t best = eligible.front();
        double best_score = ucb_score(best, step_);
        for (size_t i = 1; i < eligible.size(); ++i) {
            const uint32_t a = eligible[i];
            const double sc = ucb_score(a, step_);
            if (sc > best_score + 1.0e-12) {
                best = a;
                best_score = sc;
            }
        }
        chosen = best;
        if (current_ok && best != active_arm_) {
            const double cur_score = ucb_score(active_arm_, step_);
            const double margin = cfg_.hysteresis_margin * (1.0 + std::fabs(cur_score));
            const bool in_dwell = (step_ - last_switch_step_) < cfg_.dwell_steps;
            if (in_dwell || best_score <= cur_score + margin) {
                chosen = active_arm_;
                reason = "OK:hysteresis-hold";
            } else {
                reason = "OK:ucb-switch";
                changed = true;
            }
        } else if (!current_ok) {
            reason = "OK:ucb-recover";
            changed = (chosen != active_arm_);
        }
    }

    if (changed) last_switch_step_ = step_;
    active_arm_ = chosen;
    return make_decision(AutotuneStatus::Ok, true, true, false, reason,
                         active_arm_, telemetry);
}

std::vector<ArmSnapshot> OnlineAutotuner::snapshot() const {
    std::vector<ArmSnapshot> out;
    out.reserve(candidates_.size());
    for (uint32_t a = 0; a < candidates_.size(); ++a) {
        ArmSnapshot s;
        s.arm = a;
        s.params = candidates_[a];
        s.pulls = arms_[a].pulls;
        s.mean_reward = arms_[a].mean_reward;
        s.e_value = arms_[a].e_value;
        s.safety_breaches = arms_[a].safety_breaches;
        s.quarantined = arms_[a].e_value < cfg_.e_fallback_threshold;
        out.push_back(s);
    }
    return out;
}

StaticControlBaseline::StaticControlBaseline(TunerParams fixed) : fixed_(fixed) {}

Decision StaticControlBaseline::decide(const Telemetry & telemetry, const TunerConfig & cfg) const {
    Decision d;
    d.execution_class = autotune_execution_class();
    d.params = fixed_;
    d.arm = 0;
    d.config_digest = OnlineAutotuner::params_digest(fixed_);
    const TelemetryValidation tv = validate_telemetry(telemetry, cfg);
    if (!tv.ok) {
        d.status = tv.status;
        d.allowed = false;
        d.accepted_telemetry = false;
        d.used_fallback = false;
        d.reason = tv.reason;
    } else {
        d.status = AutotuneStatus::Ok;
        d.allowed = true;
        d.accepted_telemetry = true;
        d.used_fallback = false;
        d.reason = "OK:static-control";
    }
    std::ostringstream os;
    os << "static-receipt|v=1|status=" << static_cast<int32_t>(d.status)
       << "|allowed=" << (d.allowed ? 1 : 0)
       << "|cfg=" << d.config_digest
       << "|samples=" << telemetry.sample_count
       << "|reason=" << d.reason;
    d.receipt_digest = OnlineAutotuner::canonical_digest_hex(os.str());
    return d;
}

} // namespace autotune
} // namespace cyber_llama
