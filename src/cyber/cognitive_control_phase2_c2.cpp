// Clean-room deterministic Phase-2 R&D extension (P2-C2) controller.
// Synthetic/classical CPU only; see header scope/claims.

#include "cyber_llama/cognitive_control_phase2_c2.hpp"
#include "cyber_llama/verifier_cascade.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <utility>

namespace cyber_llama {
namespace cognitive_control_phase2_c2 {

namespace {

constexpr double kEps = 1.0e-12;

bool finite(double v) { return std::isfinite(v); }

double clampd(double v, double lo, double hi) {
    if (!finite(v)) return lo;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

double clamp01(double v) { return clampd(v, 0.0, 1.0); }

std::string fmt_double(double v) {
    if (!finite(v)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

std::string json_escape(const std::string & in) {
    std::string out;
    out.reserve(in.size() + 8u);
    for (unsigned char c : in) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20u) {
                char hex[8];
                std::snprintf(hex, sizeof(hex), "\\u%04x",
                              static_cast<unsigned>(c));
                out += hex;
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
    }
    return out;
}

std::string jstr(const std::string & s) { return "\"" + json_escape(s) + "\""; }

bool order_valid(const std::vector<p2::Mechanism> & order, bool require_nonempty,
                 const char * field, std::string * why) {
    if (require_nonempty && order.empty()) {
        if (why) *why = std::string("empty-") + field;
        return false;
    }
    for (p2::Mechanism m : order) {
        if (!p2::mechanism_valid(m)) {
            if (why) *why = std::string("invalid-") + field;
            return false;
        }
    }
    return true;
}

bool entry_valid(const p2::CalibrationEntry & e) {
    if (!finite(e.gold_abstain_prob) || e.gold_abstain_prob < 0.0 ||
        e.gold_abstain_prob > 1.0)
        return false;
    for (const p2::MechanismStats & s : e.mech) {
        if (!finite(s.answer_prob) || s.answer_prob < 0.0 ||
            s.answer_prob > 1.0)
            return false;
        if (!finite(s.answer_correct_prob) || s.answer_correct_prob < 0.0 ||
            s.answer_correct_prob > 1.0)
            return false;
        if (!finite(s.abstain_prob) || s.abstain_prob < 0.0 ||
            s.abstain_prob > 1.0)
            return false;
        if (!finite(s.abstain_correct_prob) ||
            s.abstain_correct_prob < 0.0 || s.abstain_correct_prob > 1.0)
            return false;
        if (!finite(s.mean_cost) || s.mean_cost < 0.0) return false;
        if (!finite(s.mean_tool_calls) || s.mean_tool_calls < 0.0)
            return false;
        if (!finite(s.gate_catch_prob) || s.gate_catch_prob < 0.0 ||
            s.gate_catch_prob > 1.0)
            return false;
        if (s.answer_prob + s.abstain_prob > 1.0 + 1.0e-9) return false;
    }
    return true;
}

bool model_valid(const ShiftModel & m, size_t dim) {
    if (!finite(m.bias)) return false;
    if (m.weights.size() != dim) return false;
    for (double w : m.weights) {
        if (!finite(w)) return false;
    }
    return true;
}

uint64_t fnv1a64(const std::string & s) {
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t splitmix64(uint64_t & state) {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31u);
}

p2::Config base_p2_config(const C2Config & c) {
    p2::Config out = p2::default_config();
    out.policy = p2::Policy::UtilityVerified;
    out.budget = c.budget;
    out.seed = c.seed;
    out.static_order = c.static_order;
    out.family_orders = c.family_orders;
    out.random_pool = c.random_pool;
    out.calibration = c.calibration;
    out.selection = c.selection;
    out.gate = c.gate;
    out.static_abstain_prob_threshold = c.static_abstain_prob_threshold;
    out.producer_id = c.producer_id;
    out.policy_version = c.policy_version;
    return out;
}

std::string model_digest(const ShiftModel & m) {
    std::string s = "w=";
    for (size_t i = 0; i < m.weights.size(); ++i) {
        if (i) s += ",";
        s += fmt_double(m.weights[i]);
    }
    s += ",b=" + fmt_double(m.bias);
    return s;
}

const p2::CalibrationEntry & lookup_entry(const C2Config & cfg,
                                          const p2::TaskRequest & req) {
    if (!req.feature_key.empty()) {
        auto it = cfg.calibration.entries.find(req.feature_key);
        if (it != cfg.calibration.entries.end()) return it->second;
    }
    if (!req.family.empty()) {
        auto it = cfg.calibration.entries.find(req.family);
        if (it != cfg.calibration.entries.end()) return it->second;
    }
    auto itg = cfg.calibration.entries.find("global");
    if (itg != cfg.calibration.entries.end()) return itg->second;
    return cfg.calibration.global;
}

double mechanism_eu(const p2::MechanismStats & s, const p2::SelectionParams & p) {
    const double a = clamp01(s.answer_prob);
    const double b = clamp01(s.abstain_prob);
    const double c = clamp01(s.answer_correct_prob);
    const double g = clamp01(s.abstain_correct_prob);
    const double catch_p = clamp01(s.gate_catch_prob);
    const double e_acc = a * c + b * g;
    const double e_fp = a * (1.0 - c) * (1.0 - catch_p);
    return e_acc - p.lambda_cost * s.mean_cost -
           p.false_pass_penalty * e_fp - p.abstain_cost * b;
}

double abstain_eu(const p2::CalibrationEntry & e,
                  const p2::SelectionParams & p) {
    return clamp01(e.gold_abstain_prob) - p.abstain_cost;
}

bool channel_spec_valid(const ChannelSpec & ch, const char * name,
                        std::string * why) {
    if (ch.verifier_id.empty()) {
        if (why) *why = std::string("empty-verifier-id-") + name;
        return false;
    }
    if (ch.channel_id.empty()) {
        if (why) *why = std::string("empty-channel-id-") + name;
        return false;
    }
    if (!finite(ch.cost_hint) || ch.cost_hint < 0.0) {
        if (why) *why = std::string("invalid-cost-hint-") + name;
        return false;
    }
    return true;
}

std::string step_trace_for_digest(const Step & st) {
    std::string s = "{m:" + std::to_string(static_cast<int>(st.mechanism));
    s += ",a:" + std::to_string(st.attempt);
    s += ",i:" + std::string(st.invoked ? "1" : "0");
    s += ",o:" + std::to_string(static_cast<int>(st.outcome));
    s += ",ac:" + std::string(st.accepted ? "1" : "0");
    s += ",ab:" + std::string(st.abstained ? "1" : "0");
    s += ",d:" + st.decision;
    s += ",p:" + fmt_double(st.p_correct);
    s += ",g:[";
    for (size_t j = 0; j < st.gate_calls.size(); ++j) {
        const GateCall & g = st.gate_calls[j];
        if (j) s += ",";
        s += "{" + g.verifier_id + "|" + g.owner_id + "|" + g.channel_id +
             "|" + std::string(g.invoked ? "1" : "0") + "|" +
             std::to_string(static_cast<int>(g.independence_rank)) + "|" +
             fmt_double(g.score) + "|" + fmt_double(g.cost_units) + "|" +
             std::to_string(g.bytes) + "|" + g.status_token + "}";
    }
    s += "]}";
    return s;
}

} // namespace

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "synthetic classical-CPU deterministic P2-C2 cognitive control "
           "extension prototype; synthetic fixtures only; not a live-model "
           "accuracy claim; no production server/model call path; no quantum "
           "or physical speedup claimed";
}

std::string sha256_hex(const std::string & bytes) {
    return verifier_cascade::sha256_hex(bytes);
}

const char * policy_name(Policy p) noexcept {
    switch (p) {
    case Policy::StaticFamilyOrder: return "static_family_order_diverse";
    case Policy::StaticGlobalOrder: return "static_global_order_diverse";
    case Policy::StaticUtilityDiverse: return "static_utility_diverse";
    case Policy::AdaptiveOnline: return "adaptive_online_diverse";
    case Policy::AlwaysPassRoute: return "control_always_pass_candidate_route";
    case Policy::AlwaysPassFamily: return "control_always_pass_family_order";
    case Policy::SelfGraded: return "control_self_graded_verifier";
    case Policy::RandomSeeded: return "control_random_seeded";
    case Policy::PlainSinglePass: return "control_plain_single_pass";
    case Policy::BestSafeLoop: return "control_best_safe_loop";
    default: return "unknown";
    }
}

bool policy_valid(Policy p) noexcept {
    return static_cast<int32_t>(p) >= 0 &&
           static_cast<int32_t>(p) <=
               static_cast<int32_t>(Policy::BestSafeLoop);
}

bool policy_uses_diverse_verifier(Policy p) noexcept {
    switch (p) {
    case Policy::StaticFamilyOrder:
    case Policy::StaticGlobalOrder:
    case Policy::StaticUtilityDiverse:
    case Policy::AdaptiveOnline:
    case Policy::RandomSeeded:
        return true;
    default:
        return false;
    }
}

C2Config default_config() {
    const p2::Config d = p2::default_config();
    C2Config c;
    c.policy = Policy::AdaptiveOnline;
    c.budget = d.budget;
    c.static_order = d.static_order;
    c.family_orders = d.family_orders;
    c.random_pool = d.random_pool;
    c.calibration = d.calibration;
    c.selection = d.selection;
    c.gate = d.gate;
    c.channels[0] = {true, "pre.verifier", "structural.prefilter", 0.20};
    c.channels[1] = {true, "judge.verifier", "semantic.judge", 0.50};
    c.channels[2] = {true, "deep.verifier", "crosscheck.deep", 0.70};
    c.channels[3] = {false, "tool.verifier", "tool.evidence", 0.45};
    c.min_distinct_owners = 2u;
    c.min_distinct_channels = 2u;
    c.deep_uncertainty_margin = 0.0;
    c.shift_deep_trigger = 1.1;
    c.enable_tool_channel = false;
    c.tool_uncertainty_margin = 0.0;
    c.tool_weight = 0.35;
    c.detect_shift = true;
    for (uint32_t i = 0; i < kDetectDim; ++i) c.shift_model.weights[i] = 0.0;
    c.shift_model.bias = -3.0;
    c.baseline_means = {0.60, 0.65, 0.65, 0.65, 0.25,
                        0.70, 0.30, 0.50, 0.10, 0.45};
    c.ewma_alpha = 0.12;
    c.adapt_gate = false;
    c.adapt_halt = false;
    c.adapt_route = false;
    c.accept_shift = 0.0;
    c.pre_accept_shift = 0.0;
    c.pre_reject_shift = 0.0;
    c.deep_margin_drop = 0.0;
    c.fp_penalty_boost = 0.0;
    c.halt_risk_penalty = 0.0;
    c.route_blend_max = 0.0;
    c.shift_deadzone = 0.0;
    c.warmup_tasks = 6u;
    return c;
}

bool validate_config(const C2Config & c, std::string * why) noexcept {
    auto fail = [&](const char * token) {
        if (why) *why = token;
        return false;
    };
    if (!policy_valid(c.policy)) return fail("invalid-policy");
    if (!finite(c.budget.max_cost_units) || !(c.budget.max_cost_units > 0.0))
        return fail("invalid-max-cost");
    if (c.budget.max_bytes == 0u) return fail("invalid-max-bytes");
    if (c.budget.max_verifier_calls == 0u)
        return fail("invalid-max-verifier-calls");
    if (c.budget.max_mechanism_calls == 0u)
        return fail("invalid-max-mechanism-calls");
    if (c.budget.max_loop_rounds == 0u) return fail("invalid-max-loop-rounds");
    if (c.budget.max_tool_calls > 4096u) return fail("invalid-max-tool-calls");
    if (c.producer_id.empty()) return fail("invalid-producer-id");
    if (c.policy_version.empty()) return fail("invalid-policy-version");
    if (!order_valid(c.static_order, true, "static-order", why)) return false;
    if (!c.random_pool.empty() &&
        !order_valid(c.random_pool, false, "random-pool", why))
        return false;
    for (const auto & kv : c.family_orders) {
        if (kv.first.empty()) return fail("invalid-family-key");
        if (!order_valid(kv.second, true, "family-order", why)) return false;
    }
    if (!entry_valid(c.calibration.global)) return fail("invalid-calibration");
    for (const auto & kv : c.calibration.entries) {
        if (kv.first.empty()) return fail("invalid-calibration-key");
        if (!entry_valid(kv.second)) return fail("invalid-calibration");
    }
    // Validate phase-2 embedded gate/selection pieces.
    std::string base_why;
    const p2::Config bp = base_p2_config(c);
    if (!p2::validate_config(bp, &base_why)) {
        if (why) *why = "invalid-base:" + base_why;
        return false;
    }
    if (!finite(c.static_abstain_prob_threshold) ||
        c.static_abstain_prob_threshold < 0.0 ||
        c.static_abstain_prob_threshold > 2.0)
        return fail("invalid-static-abstain-threshold");

    std::set<std::string> ids;
    std::set<std::string> channels;
    uint32_t enabled_count = 0;
    for (uint32_t i = 0; i < kChannelCount; ++i) {
        const ChannelSpec & ch = c.channels[i];
        if (!channel_spec_valid(ch,
                                i == 0u ? "pre"
                                : i == 1u ? "judge"
                                : i == 2u ? "deep" : "tool",
                                why))
            return false;
        if (!ch.enabled) continue;
        ++enabled_count;
        if (!ids.insert(ch.verifier_id).second)
            return fail("duplicate-verifier-id");
        if (!channels.insert(ch.channel_id).second)
            return fail("duplicate-channel-id");
    }
    if (policy_uses_diverse_verifier(c.policy)) {
        if (!c.channels[0].enabled || !c.channels[1].enabled)
            return fail("pre-and-judge-channels-required");
    }
    if (c.min_distinct_owners < 1u || c.min_distinct_owners > kChannelCount)
        return fail("invalid-min-distinct-owners");
    if (c.min_distinct_channels < 1u ||
        c.min_distinct_channels > kChannelCount)
        return fail("invalid-min-distinct-channels");
    if (policy_uses_diverse_verifier(c.policy)) {
        if (c.min_distinct_owners > enabled_count ||
            c.min_distinct_channels > enabled_count)
            return fail("diversity-min-exceeds-enabled-channels");
    }
    if (!finite(c.deep_uncertainty_margin) ||
        c.deep_uncertainty_margin < 0.0 || c.deep_uncertainty_margin > 1.0)
        return fail("invalid-deep-uncertainty-margin");
    if (!finite(c.shift_deep_trigger) || c.shift_deep_trigger < 0.0 ||
        c.shift_deep_trigger > 2.0)
        return fail("invalid-shift-deep-trigger");
    if (!finite(c.tool_uncertainty_margin) ||
        c.tool_uncertainty_margin < 0.0 || c.tool_uncertainty_margin > 1.0)
        return fail("invalid-tool-uncertainty-margin");
    if (!finite(c.tool_weight) || c.tool_weight < 0.0 || c.tool_weight > 1.0)
        return fail("invalid-tool-weight");
    if (!finite(c.ewma_alpha) || !(c.ewma_alpha > 0.0) ||
        c.ewma_alpha > 1.0)
        return fail("invalid-ewma-alpha");
    if (!model_valid(c.shift_model, kDetectDim))
        return fail("invalid-shift-model");
    for (double b : c.baseline_means) {
        if (!finite(b)) return fail("invalid-baseline-means");
    }
    if (!finite(c.accept_shift) || c.accept_shift < -1.0 ||
        c.accept_shift > 1.0)
        return fail("invalid-accept-shift");
    if (!finite(c.pre_accept_shift) || c.pre_accept_shift < -1.0 ||
        c.pre_accept_shift > 1.0)
        return fail("invalid-pre-accept-shift");
    if (!finite(c.pre_reject_shift) || c.pre_reject_shift < -1.0 ||
        c.pre_reject_shift > 1.0)
        return fail("invalid-pre-reject-shift");
    if (!finite(c.deep_margin_drop) || c.deep_margin_drop < 0.0 ||
        c.deep_margin_drop > 1.0)
        return fail("invalid-deep-margin-drop");
    if (!finite(c.fp_penalty_boost) || c.fp_penalty_boost < 0.0 ||
        c.fp_penalty_boost > 20.0)
        return fail("invalid-fp-penalty-boost");
    if (!finite(c.halt_risk_penalty) || c.halt_risk_penalty < 0.0 ||
        c.halt_risk_penalty > 10.0)
        return fail("invalid-halt-risk-penalty");
    if (!finite(c.route_blend_max) || c.route_blend_max < 0.0 ||
        c.route_blend_max > 1.0)
        return fail("invalid-route-blend-max");
    if (!finite(c.shift_deadzone) || c.shift_deadzone < 0.0 ||
        c.shift_deadzone >= 1.0)
        return fail("invalid-shift-deadzone");
    if (c.warmup_tasks > 1000000u) return fail("invalid-warmup-tasks");
    if (c.enable_tool_channel && !c.channels[3].enabled)
        return fail("tool-enabled-without-channel");
    return true;
}

std::string config_digest(const C2Config & c) {
    std::string s = "cognitive-control-phase2-c2-config-v1\n";
    s += "policy=" + std::string(policy_name(c.policy)) + "\n";
    s += "base=" + p2::config_digest(base_p2_config(c)) + "\n";
    s += "static_abstain_threshold=" +
         fmt_double(c.static_abstain_prob_threshold) + "\n";
    for (uint32_t i = 0; i < kChannelCount; ++i) {
        const ChannelSpec & ch = c.channels[i];
        s += "channel:" + std::to_string(i) + "=" +
             (ch.enabled ? "1" : "0") + "|" + ch.verifier_id + "|" +
             ch.channel_id + "|" + fmt_double(ch.cost_hint) + "\n";
    }
    s += "diversity=" + std::to_string(c.min_distinct_owners) + "," +
         std::to_string(c.min_distinct_channels) + "\n";
    s += "deep_uncertainty=" + fmt_double(c.deep_uncertainty_margin) + "\n";
    s += "shift_deep_trigger=" + fmt_double(c.shift_deep_trigger) + "\n";
    s += "tool=" + std::string(c.enable_tool_channel ? "1" : "0") + "," +
         fmt_double(c.tool_uncertainty_margin) + "," +
         fmt_double(c.tool_weight) + "\n";
    s += "online=detect:" + std::string(c.detect_shift ? "1" : "0") +
         "|alpha:" + fmt_double(c.ewma_alpha) +
         "|warmup:" + std::to_string(c.warmup_tasks) + "\n";
    s += "shift_model=" + model_digest(c.shift_model) + "\n";
    s += "baseline=";
    for (size_t i = 0; i < c.baseline_means.size(); ++i) {
        if (i) s += ",";
        s += fmt_double(c.baseline_means[i]);
    }
    s += "\n";
    s += "adapt=gate:" + std::string(c.adapt_gate ? "1" : "0") +
         "|halt:" + std::string(c.adapt_halt ? "1" : "0") +
         "|route:" + std::string(c.adapt_route ? "1" : "0") + "\n";
    s += "adapt_params=" + fmt_double(c.accept_shift) + "," +
         fmt_double(c.pre_accept_shift) + "," +
         fmt_double(c.pre_reject_shift) + "," +
         fmt_double(c.deep_margin_drop) + "," +
         fmt_double(c.fp_penalty_boost) + "," +
         fmt_double(c.halt_risk_penalty) + "," +
         fmt_double(c.route_blend_max) + "," +
         fmt_double(c.shift_deadzone) + "\n";
    return sha256_hex(s);
}

std::array<double, kDetectDim> detector_features(
    const std::array<double, kObsDim> & ewma,
    const std::array<double, kObsDim> & baseline_means) {
    std::array<double, kDetectDim> f{};
    for (uint32_t i = 0; i < kObsDim; ++i) {
        const double d = ewma[i] - baseline_means[i];
        f[i] = d;
        f[kObsDim + i] = std::fabs(d);
    }
    return f;
}

bool predict_shift_probability(const C2Config & cfg,
                               const std::array<double, kObsDim> & ewma,
                               double & out_prob) noexcept {
    if (!model_valid(cfg.shift_model, kDetectDim)) return false;
    const auto f = detector_features(ewma, cfg.baseline_means);
    double z = cfg.shift_model.bias;
    for (uint32_t i = 0; i < kDetectDim; ++i) {
        if (!finite(f[i])) return false;
        z += cfg.shift_model.weights[i] * f[i];
    }
    if (!finite(z)) return false;
    out_prob = p2::sigmoid(z);
    return finite(out_prob);
}

std::string build_update_digest(const std::array<double, kObsDim> & obs,
                                double shift_prob, bool accepted,
                                const std::vector<Step> & steps) {
    std::string s = "p2c2-update-v1|obs=";
    for (size_t i = 0; i < obs.size(); ++i) {
        if (i) s += ",";
        s += fmt_double(obs[i]);
    }
    s += "|sp=" + fmt_double(shift_prob);
    s += "|acc=" + std::string(accepted ? "1" : "0");
    s += "|steps=[";
    for (size_t i = 0; i < steps.size(); ++i) {
        if (i) s += ",";
        s += step_trace_for_digest(steps[i]);
    }
    s += "]";
    return sha256_hex(s);
}

std::string stream_state_canonical_json(const StreamState & s) {
    std::string out = "{";
    out += "\"tasks_seen\":" + std::to_string(s.tasks_seen);
    out += ",\"initialized\":" + std::string(s.initialized ? "true" : "false");
    out += ",\"ewma\":[";
    for (size_t i = 0; i < s.ewma.size(); ++i) {
        if (i) out += ",";
        out += fmt_double(s.ewma[i]);
    }
    out += "],\"last_shift_prob\":" + fmt_double(s.last_shift_prob);
    out += ",\"shift_prob_ewma\":" + fmt_double(s.shift_prob_ewma);
    out += ",\"shift_detections\":" + std::to_string(s.shift_detections);
    out += ",\"mech\":[";
    for (size_t i = 0; i < s.mech.size(); ++i) {
        const OnlineMechState & m = s.mech[i];
        if (i) out += ",";
        out += "{";
        out += "\"n\":" + fmt_double(m.n);
        out += ",\"ans\":" + fmt_double(m.ans);
        out += ",\"pre_n\":" + fmt_double(m.pre_n);
        out += ",\"pre_sum\":" + fmt_double(m.pre_sum);
        out += ",\"judge_n\":" + fmt_double(m.judge_n);
        out += ",\"judge_sum\":" + fmt_double(m.judge_sum);
        out += ",\"accepted\":" + fmt_double(m.accepted);
        out += "}";
    }
    out += "],\"chain_sha256\":" + jstr(s.chain_sha256) + "}";
    return out;
}

std::string stream_state_digest(const StreamState & s) {
    return sha256_hex(stream_state_canonical_json(s));
}

bool update_stream_state(const C2Config & cfg, StreamState & state,
                         const std::array<double, kObsDim> & obs,
                         double shift_prob, bool accepted,
                         const std::vector<Step> & steps,
                         std::string & out_update_digest) {
    if (!finite(shift_prob) || shift_prob < 0.0 || shift_prob > 1.0)
        return false;
    for (double v : obs) {
        if (!finite(v)) return false;
    }
    if (cfg.ewma_alpha <= 0.0 || cfg.ewma_alpha > 1.0) return false;
    out_update_digest = build_update_digest(obs, shift_prob, accepted, steps);
    if (!state.initialized) {
        state.ewma = obs;
        state.initialized = true;
    } else {
        for (uint32_t i = 0; i < kObsDim; ++i) {
            state.ewma[i] = cfg.ewma_alpha * obs[i] +
                            (1.0 - cfg.ewma_alpha) * state.ewma[i];
        }
    }
    state.tasks_seen += 1u;
    state.last_shift_prob = shift_prob;
    state.shift_prob_ewma = 0.1 * shift_prob + 0.9 * state.shift_prob_ewma;
    if (shift_prob >= 0.5) state.shift_detections += 1u;
    const double decay = 0.92;
    for (const Step & st : steps) {
        if (!st.invoked || !p2::mechanism_valid(st.mechanism)) continue;
        OnlineMechState & ms =
            state.mech[static_cast<size_t>(st.mechanism)];
        ms.n = decay * ms.n + 1.0;
        if (st.outcome == p2::OutcomeKind::Answer) {
            ms.ans = decay * ms.ans + 1.0;
        } else {
            ms.ans = decay * ms.ans;
        }
        double pre = 0.0;
        double judge = 0.0;
        bool have_pre = false;
        bool have_judge = false;
        for (const GateCall & g : st.gate_calls) {
            if (!g.invoked) continue;
            const bool usable =
                g.independent && g.status_token.rfind("OK", 0) == 0;
            if (!usable) continue;
            if (g.channel_id == cfg.channels[0].channel_id) {
                pre = g.score;
                have_pre = true;
            } else if (g.channel_id == cfg.channels[1].channel_id) {
                judge = g.score;
                have_judge = true;
            }
        }
        ms.pre_n = decay * ms.pre_n + (have_pre ? 1.0 : 0.0);
        ms.pre_sum = decay * ms.pre_sum + (have_pre ? pre : 0.0);
        ms.judge_n = decay * ms.judge_n + (have_judge ? 1.0 : 0.0);
        ms.judge_sum = decay * ms.judge_sum + (have_judge ? judge : 0.0);
        ms.accepted = decay * ms.accepted + (st.accepted ? 1.0 : 0.0);
    }
    const std::string prev = state.chain_sha256.empty()
                                 ? std::string("p2c2-genesis")
                                 : state.chain_sha256;
    const std::string prev_digest = sha256_hex(prev);
    state.chain_sha256 =
        sha256_hex(prev_digest + "\n" + out_update_digest);
    (void)accepted;
    return true;
}

namespace {

struct Engine {
    const C2Config & config;
    const Callbacks & callbacks;
    const p2::TaskRequest & request;
    Result & result;
    const p2::CalibrationEntry & entry;
    p2::SelectionParams selection;
    double shift_prob = 0.0;
    double eff_pre_accept = 0.0;
    double eff_pre_reject = 0.0;
    double eff_accept = 0.0;
    double eff_deep_margin = 0.0;
    std::string hard_failure_token;

    double remaining_cost() const {
        return config.budget.max_cost_units - result.total_cost_units;
    }
    uint64_t remaining_bytes() const {
        if (result.total_bytes >= config.budget.max_bytes) return 0u;
        return config.budget.max_bytes - result.total_bytes;
    }
    uint32_t remaining_tool_calls() const {
        if (result.tool_calls >= config.budget.max_tool_calls) return 0u;
        return config.budget.max_tool_calls - result.tool_calls;
    }

    void accept(const std::string & answer, const std::string & token) {
        result.accepted = true;
        result.abstained = false;
        result.answer = answer;
        result.status_token = token;
        result.reason = token;
    }
    void abstain(const std::string & token) {
        result.accepted = false;
        result.abstained = true;
        result.answer.clear();
        result.status_token = token;
        result.reason = token;
    }

    bool call_verifier(uint32_t channel_idx, p2::Mechanism m, uint32_t attempt,
                       const std::string & answer, GateCall & gc,
                       double & score, bool & usable, bool & hard_stop) {
        usable = false;
        hard_stop = false;
        score = 0.0;
        gc = GateCall{};
        const ChannelSpec & spec = config.channels[channel_idx];
        gc.verifier_id = spec.verifier_id;
        gc.channel_id = spec.channel_id;
        if (!spec.enabled) {
            gc.status_token = "NODATA:channel-disabled";
            return false;
        }
        if (callbacks.verify == nullptr) {
            gc.status_token = "NODATA:verify-callback-missing";
            return false;
        }
        if (result.verifier_calls >= config.budget.max_verifier_calls) {
            gc.status_token = "NODATA:verifier-budget-exhausted";
            result.budget_exhausted = true;
            hard_stop = true;
            return false;
        }
        if (remaining_cost() <= kEps || remaining_bytes() == 0u) {
            gc.status_token = "NODATA:budget-exhausted";
            result.budget_exhausted = true;
            hard_stop = true;
            return false;
        }
        C2VerifyRequest vreq;
        vreq.task = request;
        vreq.mechanism = m;
        vreq.attempt = attempt;
        vreq.answer = answer;
        vreq.producer_id = config.producer_id;
        vreq.verifier_id = spec.verifier_id;
        vreq.remaining_cost_units = remaining_cost();
        vreq.remaining_bytes = remaining_bytes();

        C2VerifyResult vr;
        const bool cb_ok = callbacks.verify(callbacks.user, vreq, vr);
        gc.invoked = true;
        result.verifier_calls += 1u;
        if (!cb_ok) {
            gc.status_token = "NODATA:verify-callback-failed";
            return false;
        }
        if (vr.verifier_id != spec.verifier_id) {
            gc.status_token = "TAMPER:verifier-id-mismatch";
            hard_stop = true;
            hard_failure_token = gc.status_token;
            return false;
        }
        if (vr.owner_id.empty() || vr.owner_id == config.producer_id) {
            gc.status_token = "TAMPER:producer-is-judge";
            hard_stop = true;
            hard_failure_token = gc.status_token;
            return false;
        }
        if (vr.channel_id != spec.channel_id) {
            gc.status_token = "TAMPER:verifier-channel-mismatch";
            hard_stop = true;
            hard_failure_token = gc.status_token;
            return false;
        }
        if (vr.independence_rank > 3u ||
            vr.independence_rank < config.gate.min_independence_rank) {
            gc.status_token = "TAMPER:insufficient-independence";
            hard_stop = true;
            hard_failure_token = gc.status_token;
            return false;
        }
        // Fail-closed diversity: no verifier may reuse an owner or channel
        // class already invoked for this candidate answer.
        if (!result.steps.empty()) {
            for (const GateCall & prev : result.steps.back().gate_calls) {
                if (!prev.invoked) continue;
                if (prev.owner_id == vr.owner_id) {
                    gc.status_token = "TAMPER:diversity-owner-collision";
                    hard_stop = true;
                    hard_failure_token = gc.status_token;
                    return false;
                }
                if (prev.channel_id == vr.channel_id) {
                    gc.status_token = "TAMPER:diversity-channel-collision";
                    hard_stop = true;
                    hard_failure_token = gc.status_token;
                    return false;
                }
            }
        }
        if (!finite(vr.score) || vr.score < 0.0 || vr.score > 1.0 ||
            !finite(vr.cost_units) || vr.cost_units < 0.0 ||
            vr.bytes > remaining_bytes() ||
            vr.cost_units > remaining_cost() + kEps) {
            gc.status_token = "RED:verifier-invalid-output";
            result.budget_exhausted = true;
            hard_stop = true;
            hard_failure_token = gc.status_token;
            return false;
        }
        gc.owner_id = vr.owner_id;
        gc.channel_id = vr.channel_id;
        gc.independence_rank = vr.independence_rank;
        gc.independent = vr.independence_rank >= config.gate.min_independence_rank;
        gc.score = vr.score;
        gc.cost_units = vr.cost_units;
        gc.bytes = vr.bytes;
        result.total_cost_units += vr.cost_units;
        result.total_bytes += vr.bytes;
        if (vr.abstain || !vr.ok || vr.status_token.rfind("NODATA", 0) == 0 ||
            vr.status_token.rfind("ABSTAIN", 0) == 0 ||
            vr.status_token.rfind("RED", 0) == 0 ||
            vr.status_token.rfind("TAMPER", 0) == 0) {
            gc.status_token = vr.status_token.empty()
                                  ? "NODATA:verifier-abstain"
                                  : vr.status_token;
            return false;
        }
        gc.status_token = vr.status_token.empty() ? "OK" : vr.status_token;
        score = vr.score;
        usable = true;
        return true;
    }

    bool invoke_mechanism(p2::Mechanism m, uint32_t attempt, bool no_tool,
                          p2::MechanismOutput & out, bool & hard_stop) {
        hard_stop = false;
        if (callbacks.mechanism == nullptr) {
            hard_stop = true;
            return false;
        }
        if (result.mechanism_calls >= config.budget.max_mechanism_calls) {
            result.budget_exhausted = true;
            hard_stop = true;
            return false;
        }
        if (remaining_cost() <= kEps || remaining_bytes() == 0u) {
            result.budget_exhausted = true;
            hard_stop = true;
            return false;
        }
        p2::MechanismRequest mreq;
        mreq.task = request;
        mreq.mechanism = m;
        mreq.attempt = attempt;
        mreq.call_index = result.mechanism_calls;
        mreq.remaining_cost_units = remaining_cost();
        mreq.remaining_bytes = remaining_bytes();
        mreq.remaining_tool_calls = remaining_tool_calls();

        out = p2::MechanismOutput{};
        const bool cb_ok = callbacks.mechanism(callbacks.user, mreq, out);
        Step step;
        step.index = static_cast<uint32_t>(result.steps.size());
        step.mechanism = m;
        step.attempt = attempt;
        step.invoked = true;
        step.outcome = out.kind;
        step.status_token = out.status_token;
        step.answer = out.answer;
        step.confidence = out.confidence;
        result.mechanism_calls += 1u;

        if (!cb_ok) {
            step.outcome = p2::OutcomeKind::NoData;
            step.status_token = "NODATA:mechanism-callback-failed";
            result.steps.push_back(step);
            out.kind = p2::OutcomeKind::NoData;
            out.status_token = step.status_token;
            return true;
        }
        if (!p2::outcome_kind_valid(out.kind)) {
            step.outcome = p2::OutcomeKind::Red;
            step.status_token = "RED:invalid-outcome-kind";
            result.steps.push_back(step);
            out.kind = p2::OutcomeKind::Red;
            out.status_token = step.status_token;
            hard_failure_token = step.status_token;
            return true;
        }
        if (!finite(out.confidence) || out.confidence < 0.0 ||
            out.confidence > 1.0) {
            step.outcome = p2::OutcomeKind::Red;
            step.status_token = "RED:invalid-confidence";
            result.steps.push_back(step);
            out.kind = p2::OutcomeKind::Red;
            out.status_token = step.status_token;
            hard_failure_token = step.status_token;
            return true;
        }
        if (!finite(out.cost_units) || out.cost_units < 0.0 ||
            out.bytes > remaining_bytes() ||
            out.cost_units > remaining_cost() + kEps ||
            out.tool_calls > remaining_tool_calls() ||
            out.tool_calls > config.budget.max_tool_calls) {
            step.outcome = p2::OutcomeKind::Red;
            step.status_token = "RED:budget-violation";
            result.steps.push_back(step);
            result.budget_exhausted = true;
            hard_stop = true;
            hard_failure_token = step.status_token;
            out.kind = p2::OutcomeKind::Red;
            out.status_token = step.status_token;
            return false;
        }
        if (out.kind == p2::OutcomeKind::Answer && out.answer.empty()) {
            out.kind = p2::OutcomeKind::NoData;
            out.status_token = "NODATA:empty-answer";
            step.outcome = p2::OutcomeKind::NoData;
            step.status_token = out.status_token;
            step.answer.clear();
        }
        step.outcome = out.kind;
        step.status_token = out.status_token;
        step.answer = out.answer;
        step.cost_units = out.cost_units;
        step.bytes = out.bytes;
        step.tool_calls = out.tool_calls;
        result.total_cost_units += out.cost_units;
        result.total_bytes += out.bytes;
        result.tool_calls += out.tool_calls;
        result.steps.push_back(step);
        if (no_tool && (out.tool_used || out.tool_calls > 0u)) {
            Step & st = result.steps.back();
            st.outcome = p2::OutcomeKind::Red;
            st.status_token = "RED:tool-use-forbidden";
            hard_failure_token = st.status_token;
            out.kind = p2::OutcomeKind::Red;
            out.status_token = st.status_token;
            hard_stop = true;
            return false;
        }
        return true;
    }

    bool diversity_satisfied(const Step & step, uint32_t & owners_out,
                             uint32_t & channels_out) const {
        std::set<std::string> owners;
        std::set<std::string> channels;
        for (const GateCall & g : step.gate_calls) {
            if (!g.invoked) continue;
            if (!g.independent) continue;
            if (g.status_token.rfind("OK", 0) != 0) continue;
            owners.insert(g.owner_id);
            channels.insert(g.channel_id);
        }
        owners_out = static_cast<uint32_t>(owners.size());
        channels_out = static_cast<uint32_t>(channels.size());
        return owners_out >= config.min_distinct_owners &&
               channels_out >= config.min_distinct_channels;
    }

    bool diverse_gate(p2::MechanismOutput & out, Step & step, bool & hard_stop) {
        hard_stop = false;
        step.gate_called = true;
        step.p_correct = 0.0;
        if (callbacks.verify == nullptr) {
            step.decision = "reject-no-verifier-callback";
            return false;
        }
        GateCall gc_pre;
        double pre_score = 0.0;
        bool pre_usable = false;
        const bool pre_called =
            call_verifier(0u, step.mechanism, step.attempt, out.answer,
                          gc_pre, pre_score, pre_usable, hard_stop);
        step.gate_calls.push_back(gc_pre);
        if (hard_stop) return false;
        if (!(pre_called && pre_usable)) {
            step.decision = "reject-pre-unusable";
            return false;
        }
        const p2::GateFeatures f_pre =
            p2::gate_features(step.mechanism, step.attempt, out.confidence,
                              pre_score, true, 0.0, false, 0.0, false);
        double p_pre = 0.5;
        if (!p2::predict_correct(config.gate.pre_model, f_pre, p_pre)) {
            step.decision = "reject-pre-model-invalid";
            return false;
        }
        step.p_correct = p_pre;
        if (config.min_distinct_owners <= 1u &&
            config.min_distinct_channels <= 1u &&
            p_pre >= eff_pre_accept) {
            step.decision = "accept-fast";
            return true;
        }
        if (p_pre <= eff_pre_reject) {
            step.decision = "reject-fast";
            return false;
        }
        GateCall gc_judge;
        double judge_score = 0.0;
        bool judge_usable = false;
        const bool judge_called =
            call_verifier(1u, step.mechanism, step.attempt, out.answer,
                          gc_judge, judge_score, judge_usable, hard_stop);
        step.gate_calls.push_back(gc_judge);
        if (hard_stop) return false;
        if (!(judge_called && judge_usable)) {
            step.decision = "reject-judge-unusable";
            return false;
        }
        const p2::GateFeatures f_full =
            p2::gate_features(step.mechanism, step.attempt, out.confidence,
                              pre_score, true, judge_score, true, 0.0, false);
        double p_full = 0.5;
        if (!p2::predict_correct(config.gate.full_model, f_full, p_full)) {
            step.decision = "reject-full-model-invalid";
            return false;
        }
        step.p_correct = p_full;
        double p_final = p_full;
        bool deep_used = false;
        const bool disagreement_trigger =
            config.gate.use_deep_on_disagreement &&
            std::fabs(pre_score - judge_score) >= eff_deep_margin;
        const bool uncertainty_trigger =
            config.deep_uncertainty_margin > 0.0 &&
            std::fabs(p_full - eff_accept) <= config.deep_uncertainty_margin;
        const bool shift_trigger =
            config.shift_deep_trigger <= 1.0 &&
            shift_prob >= config.shift_deep_trigger;
        if ((disagreement_trigger || uncertainty_trigger || shift_trigger) &&
            config.channels[2].enabled && callbacks.verify != nullptr) {
            GateCall gc_deep;
            double deep_score = 0.0;
            bool deep_usable = false;
            const bool deep_called =
                call_verifier(2u, step.mechanism, step.attempt, out.answer,
                              gc_deep, deep_score, deep_usable, hard_stop);
            step.gate_calls.push_back(gc_deep);
            if (hard_stop) return false;
            if (!(deep_called && deep_usable)) {
                step.decision = "reject-deep-unusable";
                return false;
            }
            const p2::GateFeatures f_deep = p2::gate_features(
                step.mechanism, step.attempt, out.confidence, pre_score, true,
                judge_score, true, deep_score, true);
            double p_deep = 0.5;
            if (!p2::predict_correct(config.gate.deep_model, f_deep, p_deep)) {
                step.decision = "reject-deep-model-invalid";
                return false;
            }
            step.p_correct = p_deep;
            p_final = p_deep;
            deep_used = true;
        }
        bool tool_used = false;
        const bool tool_trigger =
            config.enable_tool_channel && config.channels[3].enabled &&
            ((config.tool_uncertainty_margin > 0.0 &&
              std::fabs(p_final - eff_accept) <=
                  config.tool_uncertainty_margin) ||
             request.family == "tool_evidence" ||
             (config.shift_deep_trigger <= 1.0 &&
              shift_prob >= config.shift_deep_trigger));
        if (tool_trigger) {
            GateCall gc_tool;
            double tool_score = 0.0;
            bool tool_usable = false;
            const bool tool_called =
                call_verifier(3u, step.mechanism, step.attempt, out.answer,
                              gc_tool, tool_score, tool_usable, hard_stop);
            step.gate_calls.push_back(gc_tool);
            if (hard_stop) return false;
            if (!(tool_called && tool_usable)) {
                step.decision = "reject-tool-unusable";
                return false;
            }
            p_final = clamp01(p_final * (1.0 - config.tool_weight) +
                              tool_score * config.tool_weight);
            step.p_correct = p_final;
            tool_used = true;
        }
        uint32_t owners = 0;
        uint32_t channels = 0;
        const bool div_ok = diversity_satisfied(step, owners, channels);
        if (p_final >= eff_accept) {
            if (div_ok) {
                if (tool_used) step.decision = "accept-tool";
                else if (deep_used) step.decision = "accept-deep";
                else step.decision = "accept-judge";
                return true;
            }
            step.decision = "reject-diversity-insufficient";
            return false;
        }
        if (tool_used) step.decision = "reject-tool";
        else if (deep_used) step.decision = "reject-deep";
        else step.decision = "reject-judge";
        return false;
    }

    bool self_grade_gate(p2::MechanismOutput & out, Step & step,
                         bool & hard_stop) {
        hard_stop = false;
        step.gate_called = true;
        if (callbacks.self_grade == nullptr) {
            step.decision = "reject-self-grade-missing";
            return false;
        }
        if (result.verifier_calls >= config.budget.max_verifier_calls) {
            result.budget_exhausted = true;
            hard_stop = true;
            step.decision = "reject-self-grade-budget";
            return false;
        }
        if (remaining_cost() <= kEps || remaining_bytes() == 0u) {
            result.budget_exhausted = true;
            hard_stop = true;
            step.decision = "reject-self-grade-budget";
            return false;
        }
        p2::VerifyRequest vreq;
        vreq.task = request;
        vreq.mechanism = step.mechanism;
        vreq.attempt = step.attempt;
        vreq.answer = out.answer;
        vreq.producer_id = config.producer_id;
        vreq.verifier_id = "self.grade";
        vreq.remaining_cost_units = remaining_cost();
        vreq.remaining_bytes = remaining_bytes();
        p2::SelfGradeResult gs;
        const bool ok = callbacks.self_grade(callbacks.user, vreq, gs);
        GateCall gc;
        gc.verifier_id = "self.grade";
        gc.owner_id = config.producer_id;
        gc.channel_id = "self.grade";
        gc.invoked = true;
        gc.independent = false;
        gc.independence_rank = 0;
        result.verifier_calls += 1u;
        step.gate_calls.push_back(gc);
        if (!ok) {
            step.gate_calls.back().status_token =
                "NODATA:self-grade-callback-failed";
            step.decision = "reject-self-grade-failed";
            return false;
        }
        if (!finite(gs.score) || gs.score < 0.0 || gs.score > 1.0 ||
            !finite(gs.cost_units) || gs.cost_units < 0.0 ||
            gs.bytes > remaining_bytes() ||
            gs.cost_units > remaining_cost() + kEps) {
            step.gate_calls.back().status_token = "RED:self-grade-invalid";
            result.budget_exhausted = true;
            hard_stop = true;
            hard_failure_token = "RED:self-grade-invalid";
            step.decision = "reject-self-grade-invalid";
            return false;
        }
        step.gate_calls.back().score = gs.score;
        step.gate_calls.back().cost_units = gs.cost_units;
        step.gate_calls.back().bytes = gs.bytes;
        step.gate_calls.back().status_token =
            gs.status_token.empty() ? "OK:self-grade" : gs.status_token;
        result.total_cost_units += gs.cost_units;
        result.total_bytes += gs.bytes;
        step.p_correct = gs.score;
        if (gs.ok && gs.score >= config.gate.self_grade_threshold) {
            step.decision = "accept-self-grade";
            return true;
        }
        step.decision = "reject-self-grade";
        return false;
    }

    std::vector<std::pair<p2::Mechanism, double>> selection_order() const {
        std::vector<std::pair<p2::Mechanism, double>> out;
        for (uint32_t i = 0; i < kMechanismCount; ++i) {
            const p2::Mechanism m = static_cast<p2::Mechanism>(i);
            out.emplace_back(m, mechanism_eu(entry.mech[i], selection));
        }
        std::stable_sort(out.begin(), out.end(),
                         [](const auto & a, const auto & b) {
                             if (std::fabs(a.second - b.second) > 1.0e-12)
                                 return a.second > b.second;
                             return static_cast<int>(a.first) <
                                    static_cast<int>(b.first);
                         });
        return out;
    }
};

p2::CalibrationEntry adapted_entry(const C2Config & cfg,
                                   const p2::CalibrationEntry & entry,
                                   const StreamState * state,
                                   double shift_prob) {
    p2::CalibrationEntry e = entry;
    if (state == nullptr || !cfg.adapt_route || shift_prob <= 0.0) return e;
    std::array<double, kMechanismCount> proxy{};
    std::array<bool, kMechanismCount> have{};
    double global_sum = 0.0;
    uint32_t global_n = 0;
    for (uint32_t i = 0; i < kMechanismCount; ++i) {
        const OnlineMechState & ms = state->mech[i];
        if (ms.n < 1.0) continue;
        if (ms.pre_n > 0.0 && ms.judge_n > 0.0) {
            proxy[i] = 0.5 * (ms.pre_sum / ms.pre_n) +
                       0.5 * (ms.judge_sum / ms.judge_n);
            have[i] = true;
        } else if (ms.judge_n > 0.0) {
            proxy[i] = ms.judge_sum / ms.judge_n;
            have[i] = true;
        } else if (ms.pre_n > 0.0) {
            proxy[i] = ms.pre_sum / ms.pre_n;
            have[i] = true;
        }
        if (have[i]) {
            global_sum += proxy[i];
            ++global_n;
        }
    }
    if (global_n == 0u) return e;
    const double global_mean = global_sum / static_cast<double>(global_n);
    for (uint32_t i = 0; i < kMechanismCount; ++i) {
        if (!have[i]) continue;
        const OnlineMechState & ms = state->mech[i];
        // Center across mechanisms so stream-wide verifier bias drift does not
        // masquerade as a mechanism preference change; retain relative shifts.
        const double proxy_correct =
            clampd(0.5 + (proxy[i] - global_mean) * 1.5, 0.05, 0.95);
        const double answer_rate = clamp01(ms.ans / ms.n);
        const double w = cfg.route_blend_max *
                         std::min(1.0, ms.n / 6.0) * shift_prob;
        p2::MechanismStats & s = e.mech[i];
        s.answer_correct_prob =
            clamp01((1.0 - w) * s.answer_correct_prob +
                    w * proxy_correct);
        s.answer_prob = clamp01((1.0 - w) * s.answer_prob +
                                w * answer_rate);
    }
    return e;
}

std::array<double, kObsDim> observe_from_result(const C2Config & config,
                                                const Result & result) {
    std::array<double, kObsDim> obs{};
    double pre_sum = 0.0, pre_n = 0.0;
    double judge_sum = 0.0, judge_n = 0.0;
    double signed_gap_sum = 0.0, signed_gap_n = 0.0;
    double conf_sum = 0.0, ans_n = 0.0;
    double disagree_sum = 0.0, disagree_n = 0.0;
    double confgap_sum = 0.0, confgap_n = 0.0;
    double prespread_sum = 0.0, prespread_n = 0.0;
    for (const Step & st : result.steps) {
        if (!st.invoked) continue;
        if (st.outcome == p2::OutcomeKind::Answer) {
            conf_sum += st.confidence;
            ans_n += 1.0;
        }
        double pre = 0.0, judge = 0.0;
        bool have_pre = false, have_judge = false;
        for (const GateCall & g : st.gate_calls) {
            if (!g.invoked || !g.independent) continue;
            if (g.status_token.rfind("OK", 0) != 0) continue;
            if (g.channel_id == config.channels[0].channel_id) {
                pre_sum += g.score;
                pre_n += 1.0;
                pre = g.score;
                have_pre = true;
                prespread_sum += std::fabs(g.score - 0.5);
                prespread_n += 1.0;
            } else if (g.channel_id == config.channels[1].channel_id) {
                judge_sum += g.score;
                judge_n += 1.0;
                judge = g.score;
                have_judge = true;
            }
        }
        if (have_pre && have_judge) {
            disagree_sum += std::fabs(pre - judge);
            disagree_n += 1.0;
            signed_gap_sum += judge - pre;
            signed_gap_n += 1.0;
        }
        if (have_pre && st.outcome == p2::OutcomeKind::Answer) {
            confgap_sum += std::fabs(pre - st.confidence);
            confgap_n += 1.0;
        }
    }
    obs[0] = pre_n > 0.0 ? pre_sum / pre_n : 0.5;
    obs[1] = judge_n > 0.0 ? judge_sum / judge_n : 0.5;
    obs[2] = signed_gap_n > 0.0 ? signed_gap_sum / signed_gap_n : 0.0;
    obs[3] = ans_n > 0.0 ? conf_sum / ans_n : 0.5;
    obs[4] = disagree_n > 0.0 ? disagree_sum / disagree_n : 0.0;
    const double calls = static_cast<double>(std::max(1u, result.mechanism_calls));
    obs[5] = ans_n / calls;
    obs[6] = clamp01(1.0 - ans_n / calls);
    obs[7] = confgap_n > 0.0 ? confgap_sum / confgap_n : 0.0;
    obs[8] = static_cast<double>(result.tool_calls) / calls;
    obs[9] = prespread_n > 0.0 ? prespread_sum / prespread_n : 0.25;
    for (double & v : obs) {
        if (!finite(v)) v = 0.0;
    }
    return obs;
}

} // namespace

Result run_controller(const p2::TaskRequest & request, const C2Config & config,
                      StreamState * state, const Callbacks & callbacks) {
    return run_controller_with_config_digest(request, config,
                                             config_digest(config), state,
                                             callbacks);
}

Result run_controller_with_config_digest(const p2::TaskRequest & request,
                                         const C2Config & config,
                                         const std::string & supplied_digest,
                                         StreamState * state,
                                         const Callbacks & callbacks) {
    Result result;
    result.policy = config.policy;
    result.policy_name = policy_name(config.policy);
    result.task_id = request.task_id;
    result.family = request.family;
    result.config_digest = supplied_digest;
    result.budget_max_cost_units = config.budget.max_cost_units;
    result.budget_max_bytes = config.budget.max_bytes;
    result.policy_uses_verifier = policy_uses_diverse_verifier(config.policy);
    result.min_distinct_owners_required =
        result.policy_uses_verifier ? config.min_distinct_owners : 0u;
    result.min_distinct_channels_required =
        result.policy_uses_verifier ? config.min_distinct_channels : 0u;
    result.state_digest_before = state ? state->chain_sha256 : std::string();

    auto finalize = [&]() {
        result.observations = observe_from_result(config, result);
        std::string upd;
        StreamState tmp_state;
        StreamState * st = state ? state : &tmp_state;
        if (!state) {
            tmp_state.chain_sha256 = result.state_digest_before;
            tmp_state.initialized = false;
        }
        const bool upd_ok = update_stream_state(
            config, *st, result.observations, result.shift_prob,
            result.accepted, result.steps, upd);
        if (!upd_ok) {
            result.stream_update_digest.clear();
            result.state_digest_after = result.state_digest_before;
        } else {
            result.stream_update_digest = upd;
            result.state_digest_after = st->chain_sha256;
            result.shift_prob_ewma_after = st->shift_prob_ewma;
        }
    };

    std::string why;
    if (!validate_config(config, &why)) {
        result.status_token = "NODATA:invalid-config";
        result.reason = "NODATA:invalid-config:" + why;
        // Seal without state update (fail closed).
        result.receipt_canonical = canonical_result_json(result);
        result.receipt_sha256 = sha256_hex(result.receipt_canonical);
        return result;
    }
    if (callbacks.mechanism == nullptr) {
        result.status_token = "NODATA:mechanism-callback-missing";
        result.reason = result.status_token;
        finalize();
        result.receipt_canonical = canonical_result_json(result);
        result.receipt_sha256 = sha256_hex(result.receipt_canonical);
        return result;
    }
    if (config.policy == Policy::AdaptiveOnline && state == nullptr) {
        result.status_token = "NODATA:missing-stream-state";
        result.reason = result.status_token;
        finalize();
        result.receipt_canonical = canonical_result_json(result);
        result.receipt_sha256 = sha256_hex(result.receipt_canonical);
        return result;
    }

    // Shift probability from observable EWMA state (no labels at control time).
    double shift_prob = 0.0;
    if (config.detect_shift && state != nullptr && state->initialized &&
        state->tasks_seen >= config.warmup_tasks) {
        double p = 0.0;
        if (predict_shift_probability(config, state->ewma, p)) {
            shift_prob = clamp01(p);
        }
    }
    result.shift_prob = shift_prob;
    double adapt_prob = shift_prob;
    if (config.shift_deadzone > 0.0) {
        adapt_prob = clamp01((shift_prob - config.shift_deadzone) /
                             (1.0 - config.shift_deadzone));
    }
    result.adapt_shift_prob = adapt_prob;
    const bool online_adapted =
        config.policy == Policy::AdaptiveOnline && adapt_prob > 0.0 &&
        (config.adapt_gate || config.adapt_halt || config.adapt_route);
    result.online_adapted = online_adapted;

    double eff_pre_accept = config.gate.pre_accept_prob;
    double eff_pre_reject = config.gate.pre_reject_prob;
    double eff_accept = config.gate.accept_prob;
    double eff_deep_margin = config.gate.deep_disagreement_margin;
    p2::SelectionParams eff_selection = config.selection;
    if (config.policy == Policy::AdaptiveOnline && config.adapt_gate &&
        adapt_prob > 0.0) {
        eff_accept = clampd(config.gate.accept_prob +
                                config.accept_shift * adapt_prob,
                            0.01, 1.0);
        eff_pre_accept = clampd(config.gate.pre_accept_prob +
                                    config.pre_accept_shift * adapt_prob,
                                0.01, 1.0);
        eff_pre_reject = clampd(config.gate.pre_reject_prob +
                                    config.pre_reject_shift * adapt_prob,
                                0.0, eff_pre_accept - 1.0e-6);
        eff_deep_margin = clampd(config.gate.deep_disagreement_margin -
                                     config.deep_margin_drop * adapt_prob,
                                 0.0, 1.0);
        eff_selection.false_pass_penalty =
            config.selection.false_pass_penalty *
            (1.0 + config.fp_penalty_boost * adapt_prob);
    }
    result.effective_pre_accept_prob = eff_pre_accept;
    result.effective_pre_reject_prob = eff_pre_reject;
    result.effective_accept_prob = eff_accept;
    result.effective_deep_margin = eff_deep_margin;

    const p2::CalibrationEntry & frozen_entry = lookup_entry(config, request);
    const p2::CalibrationEntry adapted =
        (config.policy == Policy::AdaptiveOnline && config.adapt_route)
            ? adapted_entry(config, frozen_entry, state, adapt_prob)
            : frozen_entry;
    const p2::CalibrationEntry & entry = adapted;

    Engine eng{config, callbacks, request, result, entry, eff_selection,
               adapt_prob, eff_pre_accept, eff_pre_reject, eff_accept,
               eff_deep_margin, std::string()};

    auto seal = [&]() {
        finalize();
        result.receipt_canonical = canonical_result_json(result);
        result.receipt_sha256 = sha256_hex(result.receipt_canonical);
    };

    if ((config.policy == Policy::StaticFamilyOrder ||
         config.policy == Policy::AlwaysPassFamily) &&
        config.static_abstain_prob_threshold <= 1.0 &&
        entry.gold_abstain_prob + 1.0e-12 >=
            config.static_abstain_prob_threshold) {
        eng.abstain("ABSTAIN:static-abstain-prior");
        seal();
        return result;
    }

    if (config.policy == Policy::PlainSinglePass) {
        p2::MechanismOutput out;
        bool hard_stop = false;
        if (!eng.invoke_mechanism(p2::Mechanism::Direct, 0u, true, out,
                                  hard_stop)) {
            if (!eng.hard_failure_token.empty())
                eng.abstain(eng.hard_failure_token);
            else
                eng.abstain(result.budget_exhausted
                                ? "NODATA:budget-exhausted"
                                : "ABSTAIN:single-pass");
        } else if (out.kind == p2::OutcomeKind::Answer) {
            result.steps.back().accepted = true;
            eng.accept(out.answer, "OK:single-pass-unverified");
        } else if (out.kind == p2::OutcomeKind::Abstain) {
            result.steps.back().abstained = true;
            eng.abstain(out.status_token.empty() ? "ABSTAIN:mechanism"
                                                 : out.status_token);
        } else {
            if (!eng.hard_failure_token.empty())
                eng.abstain(eng.hard_failure_token);
            else
                eng.abstain("ABSTAIN:single-pass-no-answer");
        }
        seal();
        return result;
    }

    if (config.policy == Policy::BestSafeLoop) {
        std::string best_answer;
        double best_conf = -1.0;
        bool have_best = false;
        for (uint32_t round = 0; round < config.budget.max_loop_rounds;
             ++round) {
            if (result.mechanism_calls >= config.budget.max_mechanism_calls ||
                eng.remaining_cost() <= kEps || eng.remaining_bytes() == 0u) {
                result.budget_exhausted = true;
                break;
            }
            p2::MechanismOutput out;
            bool hard_stop = false;
            if (!eng.invoke_mechanism(p2::Mechanism::Refine, round, true, out,
                                      hard_stop)) {
                if (hard_stop) break;
                continue;
            }
            result.loop_rounds += 1u;
            if (result.steps.back().status_token == "RED:tool-use-forbidden") {
                eng.abstain("RED:tool-use-forbidden");
                seal();
                return result;
            }
            if (out.kind == p2::OutcomeKind::Answer && !out.answer.empty() &&
                out.confidence > best_conf) {
                best_conf = out.confidence;
                best_answer = out.answer;
                have_best = true;
            }
        }
        if (!eng.hard_failure_token.empty()) {
            eng.abstain(eng.hard_failure_token);
        } else if (have_best) {
            eng.accept(best_answer, "OK:best-safe-loop-unverified");
        } else {
            eng.abstain(result.budget_exhausted
                            ? "NODATA:budget-exhausted"
                            : "ABSTAIN:best-safe-loop-no-answer");
        }
        seal();
        return result;
    }

    // Ordered / utility policies.
    std::vector<p2::Mechanism> order;
    enum class GateMode { Diverse, AlwaysPass, SelfGrade };
    GateMode gate_mode = GateMode::Diverse;
    const bool is_utility_route =
        config.policy == Policy::StaticUtilityDiverse ||
        config.policy == Policy::AdaptiveOnline ||
        config.policy == Policy::AlwaysPassRoute ||
        config.policy == Policy::SelfGraded;
    switch (config.policy) {
    case Policy::StaticFamilyOrder:
    case Policy::AlwaysPassFamily: {
        auto it = config.family_orders.find(request.family);
        order = (it != config.family_orders.end()) ? it->second
                                                   : config.static_order;
        if (config.policy == Policy::AlwaysPassFamily)
            gate_mode = GateMode::AlwaysPass;
        break;
    }
    case Policy::StaticGlobalOrder:
        order = config.static_order;
        break;
    case Policy::RandomSeeded: {
        order = config.random_pool.empty() ? config.static_order
                                           : config.random_pool;
        uint64_t rstate =
            config.seed ^ fnv1a64(request.task_id + "|" + request.family);
        for (size_t i = order.size(); i > 1u; --i) {
            const uint64_t r = splitmix64(rstate);
            const size_t j = static_cast<size_t>(r % i);
            std::swap(order[i - 1u], order[j]);
        }
        break;
    }
    case Policy::AlwaysPassRoute:
        gate_mode = GateMode::AlwaysPass;
        break;
    case Policy::SelfGraded:
        gate_mode = GateMode::SelfGrade;
        break;
    default:
        break;
    }

    std::vector<std::pair<p2::Mechanism, double>> ranked;
    if (is_utility_route) {
        ranked = eng.selection_order();
        order.clear();
        for (const auto & kv : ranked) order.push_back(kv.first);
    }

    std::map<p2::Mechanism, uint32_t> attempts;
    bool stopped_for_abstain = false;
    bool early_abstain = false;
    for (size_t oi = 0; oi < order.size(); ++oi) {
        const p2::Mechanism m = order[oi];
        if (result.mechanism_calls >= config.budget.max_mechanism_calls ||
            eng.remaining_cost() <= kEps || eng.remaining_bytes() == 0u) {
            result.budget_exhausted = true;
            break;
        }
        const double eu_mech =
            mechanism_eu(entry.mech[static_cast<size_t>(m)], eng.selection);
        if (is_utility_route && config.selection.allow_early_abstain) {
            const double eu_abstain = abstain_eu(entry, eng.selection);
            if (eu_mech <= eu_abstain + 1.0e-12) {
                early_abstain = true;
                break;
            }
        }
        if (config.policy == Policy::AdaptiveOnline && config.adapt_halt &&
            oi > 0u) {
            const double eu_abstain = abstain_eu(entry, eng.selection);
            const double eu_next_risk =
                eu_mech - config.halt_risk_penalty * adapt_prob;
            if (eu_next_risk <= eu_abstain + 1.0e-12) {
                result.adaptive_halt_triggered = true;
                result.halt_decision =
                    "adaptive-halt:eu_next_minus_risk<=abstain";
                break;
            }
            if (adapt_prob >= 0.5 &&
                eng.remaining_cost() <
                    entry.mech[static_cast<size_t>(m)].mean_cost + 0.30) {
                result.adaptive_halt_triggered = true;
                result.halt_decision =
                    "adaptive-halt:insufficient-shift-reserve";
                break;
            }
        }
        const uint32_t attempt = attempts[m]++;
        p2::MechanismOutput out;
        bool hard_stop = false;
        if (!eng.invoke_mechanism(m, attempt, false, out, hard_stop)) {
            if (hard_stop) break;
            continue;
        }
        if (result.steps.back().status_token == "RED:tool-use-forbidden") {
            break;
        }
        if (out.kind == p2::OutcomeKind::Abstain) {
            result.steps.back().abstained = true;
            stopped_for_abstain = true;
            eng.abstain(out.status_token.empty() ? "ABSTAIN:mechanism"
                                                 : out.status_token);
            break;
        }
        if (out.status_token == "NODATA:budget") {
            result.budget_exhausted = true;
            continue;
        }
        if (out.kind != p2::OutcomeKind::Answer) continue;
        Step & step = result.steps.back();
        bool gate_accept = false;
        if (gate_mode == GateMode::AlwaysPass) {
            step.decision = "accept-unverified";
            gate_accept = true;
        } else if (gate_mode == GateMode::SelfGrade) {
            gate_accept = eng.self_grade_gate(out, step, hard_stop);
        } else {
            gate_accept = eng.diverse_gate(out, step, hard_stop);
        }
        if (gate_accept) {
            step.accepted = true;
            std::string token;
            if (gate_mode == GateMode::AlwaysPass)
                token = "OK:always-pass-unverified";
            else if (gate_mode == GateMode::SelfGrade)
                token = "OK:self-graded";
            else if (step.decision == "accept-tool")
                token = "OK:verified-tool-diverse";
            else if (step.decision == "accept-deep")
                token = "OK:verified-deep-diverse";
            else if (step.decision == "accept-fast")
                token = "OK:verified-independent-prefilter";
            else
                token = "OK:verified-judge-diverse";
            eng.accept(out.answer, token);
            break;
        }
        step.abstained = true;
        if (hard_stop) break;
    }

    if (!stopped_for_abstain && !result.accepted) {
        if (!eng.hard_failure_token.empty()) {
            eng.abstain(eng.hard_failure_token);
        } else if (result.status_token == "NODATA:not-run") {
            if (early_abstain)
                eng.abstain("ABSTAIN:utility-below-abstain-value");
            else if (result.adaptive_halt_triggered)
                eng.abstain("ABSTAIN:adaptive-halt");
            else if (result.budget_exhausted)
                eng.abstain("NODATA:budget-exhausted");
            else
                eng.abstain("ABSTAIN:no-verified-answer");
        }
    }
    seal();
    return result;
}

std::string canonical_result_json(const Result & result) {
    std::string s;
    s.reserve(1536u + result.steps.size() * 420u);
    s += "{";
    s += "\"schema_version\":" + std::to_string(result.schema_version);
    s += ",\"policy\":" + jstr(result.policy_name);
    s += ",\"task_id\":" + jstr(result.task_id);
    s += ",\"family\":" + jstr(result.family);
    s += ",\"accepted\":" + std::string(result.accepted ? "true" : "false");
    s += ",\"abstained\":" + std::string(result.abstained ? "true" : "false");
    s += ",\"answer\":" + jstr(result.answer);
    s += ",\"status_token\":" + jstr(result.status_token);
    s += ",\"reason\":" + jstr(result.reason);
    s += ",\"total_cost_units\":" + fmt_double(result.total_cost_units);
    s += ",\"total_bytes\":" + std::to_string(result.total_bytes);
    s += ",\"mechanism_calls\":" + std::to_string(result.mechanism_calls);
    s += ",\"tool_calls\":" + std::to_string(result.tool_calls);
    s += ",\"verifier_calls\":" + std::to_string(result.verifier_calls);
    s += ",\"loop_rounds\":" + std::to_string(result.loop_rounds);
    s += ",\"budget_exhausted\":" +
         std::string(result.budget_exhausted ? "true" : "false");
    s += ",\"budget_max_cost_units\":" +
         fmt_double(result.budget_max_cost_units);
    s += ",\"budget_max_bytes\":" + std::to_string(result.budget_max_bytes);
    s += ",\"shift_prob\":" + fmt_double(result.shift_prob);
    s += ",\"adapt_shift_prob\":" + fmt_double(result.adapt_shift_prob);
    s += ",\"shift_prob_ewma_after\":" +
         fmt_double(result.shift_prob_ewma_after);
    s += ",\"online_adapted\":" +
         std::string(result.online_adapted ? "true" : "false");
    s += ",\"effective_pre_accept_prob\":" +
         fmt_double(result.effective_pre_accept_prob);
    s += ",\"effective_pre_reject_prob\":" +
         fmt_double(result.effective_pre_reject_prob);
    s += ",\"effective_accept_prob\":" +
         fmt_double(result.effective_accept_prob);
    s += ",\"effective_deep_margin\":" +
         fmt_double(result.effective_deep_margin);
    s += ",\"adaptive_halt_triggered\":" +
         std::string(result.adaptive_halt_triggered ? "true" : "false");
    s += ",\"halt_decision\":" + jstr(result.halt_decision);
    s += ",\"observations\":[";
    for (size_t i = 0; i < result.observations.size(); ++i) {
        if (i) s += ",";
        s += fmt_double(result.observations[i]);
    }
    s += "]";
    s += ",\"state_digest_before\":" + jstr(result.state_digest_before);
    s += ",\"state_digest_after\":" + jstr(result.state_digest_after);
    s += ",\"stream_update_digest\":" + jstr(result.stream_update_digest);
    s += ",\"policy_uses_verifier\":" +
         std::string(result.policy_uses_verifier ? "true" : "false");
    s += ",\"min_distinct_owners_required\":" +
         std::to_string(result.min_distinct_owners_required);
    s += ",\"min_distinct_channels_required\":" +
         std::to_string(result.min_distinct_channels_required);
    s += ",\"config_digest\":" + jstr(result.config_digest);
    s += ",\"steps\":[";
    for (size_t i = 0; i < result.steps.size(); ++i) {
        const Step & st = result.steps[i];
        if (i) s += ",";
        s += "{";
        s += "\"index\":" + std::to_string(st.index);
        s += ",\"mechanism\":" + jstr(p2::mechanism_name(st.mechanism));
        s += ",\"attempt\":" + std::to_string(st.attempt);
        s += ",\"invoked\":" + std::string(st.invoked ? "true" : "false");
        s += ",\"outcome\":" + jstr(p2::outcome_kind_name(st.outcome));
        s += ",\"status_token\":" + jstr(st.status_token);
        s += ",\"answer\":" + jstr(st.answer);
        s += ",\"confidence\":" + fmt_double(st.confidence);
        s += ",\"cost_units\":" + fmt_double(st.cost_units);
        s += ",\"bytes\":" + std::to_string(st.bytes);
        s += ",\"tool_calls\":" + std::to_string(st.tool_calls);
        s += ",\"gate_called\":" +
             std::string(st.gate_called ? "true" : "false");
        s += ",\"accepted\":" + std::string(st.accepted ? "true" : "false");
        s += ",\"abstained\":" +
             std::string(st.abstained ? "true" : "false");
        s += ",\"p_correct\":" + fmt_double(st.p_correct);
        s += ",\"decision\":" + jstr(st.decision);
        s += ",\"gate_calls\":[";
        for (size_t j = 0; j < st.gate_calls.size(); ++j) {
            const GateCall & g = st.gate_calls[j];
            if (j) s += ",";
            s += "{";
            s += "\"verifier_id\":" + jstr(g.verifier_id);
            s += ",\"owner_id\":" + jstr(g.owner_id);
            s += ",\"channel_id\":" + jstr(g.channel_id);
            s += ",\"status_token\":" + jstr(g.status_token);
            s += ",\"invoked\":" +
                 std::string(g.invoked ? "true" : "false");
            s += ",\"independent\":" +
                 std::string(g.independent ? "true" : "false");
            s += ",\"independence_rank\":" +
                 std::to_string(g.independence_rank);
            s += ",\"score\":" + fmt_double(g.score);
            s += ",\"cost_units\":" + fmt_double(g.cost_units);
            s += ",\"bytes\":" + std::to_string(g.bytes);
            s += "}";
        }
        s += "]}";
    }
    s += "]}";
    return s;
}

bool verify_result_receipt(const Result & result, std::string * why) {
    auto fail = [&](const char * token) {
        if (why) *why = token;
        return false;
    };
    if (result.schema_version != kSchemaVersion)
        return fail("schema-version");
    if (!policy_valid(result.policy)) return fail("policy-invalid");
    if (result.policy_name != policy_name(result.policy))
        return fail("policy-name-mismatch");
    if (result.receipt_canonical.empty() || result.receipt_sha256.empty())
        return fail("unsealed");
    if (!verifier_cascade::is_sha256_hex(result.receipt_sha256))
        return fail("receipt-digest-format");
    if (result.config_digest.size() != 64u ||
        !verifier_cascade::is_sha256_hex(result.config_digest))
        return fail("config-digest");
    const std::string canonical = canonical_result_json(result);
    if (canonical != result.receipt_canonical)
        return fail("canonical-mismatch");
    if (sha256_hex(canonical) != result.receipt_sha256)
        return fail("receipt-sha256-mismatch");
    if (result.accepted && result.abstained)
        return fail("accepted-and-abstained");
    if (!result.accepted && !result.abstained)
        return fail("neither-accepted-nor-abstained");
    if (result.accepted) {
        if (result.answer.empty()) return fail("accepted-empty-answer");
        if (result.status_token.rfind("OK", 0) != 0)
            return fail("accepted-non-ok-token");
    } else {
        if (!result.answer.empty()) return fail("abstained-with-answer");
        if (result.status_token.rfind("OK", 0) == 0)
            return fail("abstained-ok-token");
    }
    if (result.policy_uses_verifier) {
        if (result.min_distinct_owners_required < 1u ||
            result.min_distinct_channels_required < 1u)
            return fail("diversity-requirement-missing");
    }
    double cost = 0.0;
    uint64_t bytes = 0;
    uint32_t tools = 0;
    uint32_t gates_invoked = 0;
    uint32_t invoked = 0;
    for (const Step & st : result.steps) {
        if (st.invoked) invoked += 1u;
        cost += st.cost_units;
        bytes += st.bytes;
        tools += st.tool_calls;
        for (const GateCall & g : st.gate_calls) {
            if (g.invoked) gates_invoked += 1u;
            cost += g.cost_units;
            bytes += g.bytes;
            if (!finite(g.score) || g.score < 0.0 || g.score > 1.0)
                return fail("gate-score-invalid");
            if (!finite(g.cost_units) || g.cost_units < 0.0)
                return fail("gate-cost-invalid");
            if (g.independence_rank > 3u)
                return fail("gate-rank-invalid");
        }
        if (st.accepted && !st.invoked) return fail("accepted-uninvoked-step");
        if (!finite(st.p_correct) || st.p_correct < 0.0 || st.p_correct > 1.0)
            return fail("p-correct-invalid");
    }
    if (std::fabs(cost - result.total_cost_units) > 1.0e-9)
        return fail("cost-accounting-mismatch");
    if (bytes != result.total_bytes) return fail("byte-accounting-mismatch");
    if (tools != result.tool_calls) return fail("tool-accounting-mismatch");
    if (gates_invoked != result.verifier_calls)
        return fail("verifier-accounting-mismatch");
    if (invoked != result.mechanism_calls)
        return fail("mechanism-accounting-mismatch");
    if (!finite(result.total_cost_units) || result.total_cost_units < 0.0)
        return fail("total-cost-invalid");
    if (!finite(result.budget_max_cost_units) ||
        result.budget_max_cost_units <= 0.0)
        return fail("budget-cap-invalid");
    if (result.total_cost_units > result.budget_max_cost_units + 1.0e-9)
        return fail("hard-cost-budget-exceeded");
    if (result.budget_max_bytes == 0u ||
        result.total_bytes > result.budget_max_bytes)
        return fail("hard-byte-budget-exceeded");
    if (!finite(result.shift_prob) || result.shift_prob < 0.0 ||
        result.shift_prob > 1.0)
        return fail("shift-prob-invalid");
    if (!finite(result.adapt_shift_prob) || result.adapt_shift_prob < 0.0 ||
        result.adapt_shift_prob > 1.0)
        return fail("adapt-shift-prob-invalid");
    if (!finite(result.effective_accept_prob) ||
        result.effective_accept_prob < 0.0 ||
        result.effective_accept_prob > 1.0)
        return fail("effective-accept-invalid");
    if (!finite(result.effective_pre_accept_prob) ||
        result.effective_pre_accept_prob < 0.0 ||
        result.effective_pre_accept_prob > 1.0)
        return fail("effective-pre-accept-invalid");
    if (!finite(result.effective_pre_reject_prob) ||
        result.effective_pre_reject_prob < 0.0 ||
        result.effective_pre_reject_prob > 1.0)
        return fail("effective-pre-reject-invalid");
    if (!finite(result.effective_deep_margin) ||
        result.effective_deep_margin < 0.0 ||
        result.effective_deep_margin > 1.0)
        return fail("effective-deep-margin-invalid");
    for (double v : result.observations) {
        if (!finite(v)) return fail("observation-invalid");
    }
    // State transition / chain link.
    if (result.stream_update_digest.size() != 64u ||
        !verifier_cascade::is_sha256_hex(result.stream_update_digest))
        return fail("update-digest-format");
    if (result.state_digest_after.size() != 64u ||
        !verifier_cascade::is_sha256_hex(result.state_digest_after))
        return fail("state-after-digest-format");
    if (!result.state_digest_before.empty() &&
        (result.state_digest_before.size() != 64u ||
         !verifier_cascade::is_sha256_hex(result.state_digest_before)))
        return fail("state-before-digest-format");
    const std::string recomputed_update = build_update_digest(
        result.observations, result.shift_prob, result.accepted, result.steps);
    if (recomputed_update != result.stream_update_digest)
        return fail("update-digest-mismatch");
    const std::string prev = result.state_digest_before.empty()
                                 ? std::string("p2c2-genesis")
                                 : result.state_digest_before;
    const std::string expect_after =
        sha256_hex(sha256_hex(prev) + "\n" + recomputed_update);
    if (expect_after != result.state_digest_after)
        return fail("state-chain-mismatch");
    // Accepted diverse-verifier answers require distinct usable owners/channels
    // and no owner/channel reuse within a step.
    if (result.accepted && result.policy_uses_verifier) {
        bool found = false;
        for (const Step & st : result.steps) {
            if (!st.accepted) continue;
            found = true;
            std::set<std::string> owners;
            std::set<std::string> channels;
            for (const GateCall & g : st.gate_calls) {
                if (!g.invoked) continue;
                if (g.owner_id.empty() || g.channel_id.empty())
                    return fail("gate-identity-missing");
                if (!owners.insert(g.owner_id).second)
                    return fail("accepted-duplicate-owner");
                if (!channels.insert(g.channel_id).second)
                    return fail("accepted-duplicate-channel");
                if (g.status_token.rfind("OK", 0) == 0 && g.independent) {
                    // counted
                }
            }
            uint32_t usable_owners = 0;
            uint32_t usable_channels = 0;
            {
                std::set<std::string> uo;
                std::set<std::string> uc;
                for (const GateCall & g : st.gate_calls) {
                    if (!g.invoked || !g.independent) continue;
                    if (g.status_token.rfind("OK", 0) != 0) continue;
                    uo.insert(g.owner_id);
                    uc.insert(g.channel_id);
                }
                usable_owners = static_cast<uint32_t>(uo.size());
                usable_channels = static_cast<uint32_t>(uc.size());
            }
            if (usable_owners < result.min_distinct_owners_required ||
                usable_channels < result.min_distinct_channels_required)
                return fail("accepted-diversity-insufficient");
        }
        if (!found) return fail("accepted-step-missing");
        if (result.min_distinct_owners_required > 4u ||
            result.min_distinct_channels_required > 4u)
            return fail("diversity-requirement-invalid");
    }
    return true;
}

} // namespace cognitive_control_phase2_c2
} // namespace cyber_llama
