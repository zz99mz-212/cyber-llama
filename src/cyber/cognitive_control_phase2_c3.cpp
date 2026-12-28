// P2-C3 Phase-2/3 R&D extension implementation. Clean-room deterministic
// classical CPU; composes P2-C2 unmodified.
#include "cyber_llama/cognitive_control_phase2_c3.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <set>
#include <utility>

namespace cyber_llama {
namespace cognitive_control_phase2_c3 {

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
double sigmoid(double z) {
    if (z >= 0.0) {
        const double e = std::exp(-z);
        return 1.0 / (1.0 + e);
    }
    const double e = std::exp(z);
    return e / (1.0 + e);
}
double logit(double p) {
    const double q = clampd(p, 1.0e-6, 1.0 - 1.0e-6);
    return std::log(q / (1.0 - q));
}
bool model_finite(const C3Config & c) {
    if (!finite(c.det_bias) || !finite(c.det_prob_scale)) return false;
    for (double w : c.det_weights)
        if (!finite(w)) return false;
    for (double v : c.baseline_means)
        if (!finite(v)) return false;
    for (double v : c.baseline_std)
        if (!finite(v) || !(v > 0.0)) return false;
    return true;
}
const p2::CalibrationEntry * lookup_entry(const p2::MechanismCalibration & cal,
                                          const std::string & family) {
    auto it = cal.entries.find(family);
    if (it != cal.entries.end()) return &it->second;
    it = cal.entries.find("global");
    if (it != cal.entries.end()) return &it->second;
    return &cal.global;
}
int channel_index_for_verifier(const c2::C2Config & base,
                               const std::string & verifier_id) {
    for (uint32_t i = 0; i < kChannelCount; ++i) {
        if (base.channels[i].verifier_id == verifier_id)
            return static_cast<int>(i);
    }
    return -1;
}
int channel_index_for_channel_id(const c2::C2Config & base,
                                 const std::string & channel_id) {
    for (uint32_t i = 0; i < kChannelCount; ++i) {
        if (base.channels[i].channel_id == channel_id)
            return static_cast<int>(i);
    }
    return -1;
}

struct RawVerifyCall {
    std::string verifier_id;
    double raw_score = 0.0;
};

struct VerifyCtx {
    const C3Config * cfg = nullptr;
    const std::array<double, kChannelCount> * offsets = nullptr;
    c2::Callbacks orig;
    std::vector<RawVerifyCall> raw_calls;
};

bool c3_mechanism_cb(void * user, const p2::MechanismRequest & in,
                     p2::MechanismOutput & out) {
    auto * ctx = static_cast<VerifyCtx *>(user);
    if (ctx == nullptr || ctx->orig.mechanism == nullptr) return false;
    return ctx->orig.mechanism(ctx->orig.user, in, out);
}

bool c3_self_grade_cb(void * user, const p2::VerifyRequest & in,
                      p2::SelfGradeResult & out) {
    auto * ctx = static_cast<VerifyCtx *>(user);
    if (ctx == nullptr || ctx->orig.self_grade == nullptr) return false;
    return ctx->orig.self_grade(ctx->orig.user, in, out);
}

bool c3_verify_cb(void * user, const c2::C2VerifyRequest & in,
                  c2::C2VerifyResult & out) {
    auto * ctx = static_cast<VerifyCtx *>(user);
    if (ctx == nullptr || ctx->cfg == nullptr || ctx->orig.verify == nullptr)
        return false;
    c2::C2VerifyResult tmp;
    const bool ok = ctx->orig.verify(ctx->orig.user, in, tmp);
    RawVerifyCall rc;
    rc.verifier_id = in.verifier_id;
    rc.raw_score = ok ? tmp.score : 0.0;
    ctx->raw_calls.push_back(rc);
    if (!ok) return false;
    out = tmp;
    if (ctx->cfg->feedback_enabled &&
        ctx->cfg->channel_calibration_enabled && ctx->offsets != nullptr) {
        const int ci =
            channel_index_for_verifier(ctx->cfg->base, in.verifier_id);
        if (ci >= 0) {
            out.score = clamp01(out.score + (*ctx->offsets)[ci]);
        }
    }
    return true;
}

std::array<double, kObsDim> raw_observations_from_inner(
    const c2::C2Config & base, const c2::Result & inner,
    const std::vector<std::vector<double>> & raw_scores) {
    std::array<double, kObsDim> obs{};
    double pre_sum = 0.0, pre_n = 0.0;
    double judge_sum = 0.0, judge_n = 0.0;
    double signed_gap_sum = 0.0, signed_gap_n = 0.0;
    double conf_sum = 0.0, ans_n = 0.0;
    double disagree_sum = 0.0, disagree_n = 0.0;
    double confgap_sum = 0.0, confgap_n = 0.0;
    double prespread_sum = 0.0, prespread_n = 0.0;
    for (size_t si = 0; si < inner.steps.size(); ++si) {
        const c2::Step & st = inner.steps[si];
        if (!st.invoked) continue;
        if (st.outcome == p2::OutcomeKind::Answer) {
            conf_sum += st.confidence;
            ans_n += 1.0;
        }
        double pre = 0.0, judge = 0.0;
        bool have_pre = false, have_judge = false;
        for (size_t gi = 0; gi < st.gate_calls.size(); ++gi) {
            const c2::GateCall & g = st.gate_calls[gi];
            if (!g.invoked || !g.independent) continue;
            if (g.status_token.rfind("OK", 0) != 0) continue;
            double score = g.score;
            if (si < raw_scores.size() && gi < raw_scores[si].size())
                score = raw_scores[si][gi];
            if (g.channel_id == base.channels[0].channel_id) {
                pre_sum += score;
                pre_n += 1.0;
                pre = score;
                have_pre = true;
                prespread_sum += std::fabs(score - 0.5);
                prespread_n += 1.0;
            } else if (g.channel_id == base.channels[1].channel_id) {
                judge_sum += score;
                judge_n += 1.0;
                judge = score;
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
    const double calls =
        static_cast<double>(std::max(1u, inner.mechanism_calls));
    obs[5] = ans_n / calls;
    obs[6] = clamp01(1.0 - ans_n / calls);
    obs[7] = confgap_n > 0.0 ? confgap_sum / confgap_n : 0.0;
    obs[8] = static_cast<double>(inner.tool_calls) / calls;
    obs[9] = prespread_n > 0.0 ? prespread_sum / prespread_n : 0.25;
    for (double & v : obs) {
        if (!finite(v)) v = 0.0;
    }
    return obs;
}

c2::Result make_fail_inner(const c2::C2Config & base,
                           const p2::TaskRequest & request,
                           const std::string & token,
                           const std::string & digest) {
    c2::Result inner;
    inner.policy = base.policy;
    inner.policy_name = c2::policy_name(base.policy);
    inner.task_id = request.task_id;
    inner.family = request.family;
    inner.accepted = false;
    inner.abstained = true;
    inner.status_token = token;
    inner.reason = token;
    inner.budget_max_cost_units = base.budget.max_cost_units;
    inner.budget_max_bytes = base.budget.max_bytes;
    inner.policy_uses_verifier = c2::policy_uses_diverse_verifier(base.policy);
    inner.min_distinct_owners_required =
        inner.policy_uses_verifier ? base.min_distinct_owners : 0u;
    inner.min_distinct_channels_required =
        inner.policy_uses_verifier ? base.min_distinct_channels : 0u;
    inner.config_digest = digest;
    inner.stream_update_digest = c2::build_update_digest(
        inner.observations, inner.shift_prob, inner.accepted, inner.steps);
    const std::string prev = "p2c2-genesis";
    inner.state_digest_after =
        sha256_hex(sha256_hex(prev) + "\n" + inner.stream_update_digest);
    inner.receipt_canonical = c2::canonical_result_json(inner);
    inner.receipt_sha256 = sha256_hex(inner.receipt_canonical);
    return inner;
}

} // namespace

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }
const char * scope_note() noexcept {
    return "synthetic/owned-corpus classical-CPU deterministic P2-C3 cognitive "
           "control prototype with online change detection, delayed feedback "
           "calibration and per-tier budgets; not a live-model accuracy claim; "
           "no production server/model call path; no quantum or physical "
           "speedup claimed";
}
std::string sha256_hex(const std::string & bytes) { return c2::sha256_hex(bytes); }

C3Config default_config() {
    C3Config c;
    c.base = c2::default_config();
    c.detector_enabled = true;
    c.detector_warmup = 4u;
    c.slow_alpha = 0.08;
    c.fast_alpha = 0.25;
    c.cusum_k = 0.5;
    c.ph_delta = 0.25;
    c.baseline_means = {0.55, 0.58, 0.03, 0.60, 0.25,
                        0.65, 0.35, 0.40, 0.08, 0.35};
    for (double & v : c.baseline_std) v = 0.25;
    for (double & w : c.det_weights) w = 0.0;
    c.det_bias = -4.0;
    c.det_prob_scale = 1.0;
    c.feedback_enabled = false;
    c.channel_calibration_enabled = false;
    c.channel_ref_correct = {0.68, 0.78, 0.82, 0.80};
    c.channel_ref_wrong = {0.32, 0.22, 0.18, 0.20};
    c.cal_decay = 0.97;
    c.cal_shrink = 4.0;
    c.cal_min_labels = 4.0;
    c.cal_max_offset = 0.30;
    c.safety_guard_enabled = false;
    c.safety_fp_target = 0.06;
    c.safety_gain = 0.50;
    c.safety_min_labels = 8.0;
    c.safety_max_delta = 0.25;
    c.safety_decay = 0.98;
    c.route_feedback_enabled = false;
    c.route_residual_gain = 1.0;
    c.route_residual_shrink = 6.0;
    c.route_decay = 0.97;
    c.route_max_delta = 0.25;
    c.active_audit_enabled = false;
    c.audit_max_per_task = 1u;
    return c;
}

bool validate_config(const C3Config & c, std::string * why) noexcept {
    auto fail = [&](const char * token) {
        if (why) *why = token;
        return false;
    };
    std::string base_why;
    if (!c2::validate_config(c.base, &base_why)) {
        if (why) *why = "invalid-base:" + base_why;
        return false;
    }
    if (!finite(c.slow_alpha) || !(c.slow_alpha > 0.0) || c.slow_alpha > 1.0)
        return fail("invalid-slow-alpha");
    if (!finite(c.fast_alpha) || !(c.fast_alpha > 0.0) || c.fast_alpha > 1.0)
        return fail("invalid-fast-alpha");
    if (!finite(c.cusum_k) || c.cusum_k < 0.0 || c.cusum_k > 10.0)
        return fail("invalid-cusum-k");
    if (!finite(c.ph_delta) || c.ph_delta < 0.0 || c.ph_delta > 10.0)
        return fail("invalid-ph-delta");
    if (c.detector_warmup > 1000000u) return fail("invalid-detector-warmup");
    if (!model_finite(c)) return fail("invalid-detector-model");
    if (!(c.det_prob_scale > 0.0) || c.det_prob_scale > 4.0)
        return fail("invalid-det-prob-scale");
    for (uint32_t i = 0; i < kChannelCount; ++i) {
        if (!finite(c.channel_ref_correct[i]) ||
            c.channel_ref_correct[i] < 0.0 || c.channel_ref_correct[i] > 1.0)
            return fail("invalid-channel-ref-correct");
        if (!finite(c.channel_ref_wrong[i]) ||
            c.channel_ref_wrong[i] < 0.0 || c.channel_ref_wrong[i] > 1.0)
            return fail("invalid-channel-ref-wrong");
    }
    if (!finite(c.cal_decay) || c.cal_decay <= 0.0 || c.cal_decay > 1.0)
        return fail("invalid-cal-decay");
    if (!finite(c.cal_shrink) || c.cal_shrink < 0.0)
        return fail("invalid-cal-shrink");
    if (!finite(c.cal_min_labels) || c.cal_min_labels < 0.0)
        return fail("invalid-cal-min-labels");
    if (!finite(c.cal_max_offset) || c.cal_max_offset < 0.0 ||
        c.cal_max_offset > 1.0)
        return fail("invalid-cal-max-offset");
    if (!finite(c.safety_fp_target) || c.safety_fp_target < 0.0 ||
        c.safety_fp_target > 1.0)
        return fail("invalid-safety-fp-target");
    if (!finite(c.safety_gain) || c.safety_gain < 0.0 || c.safety_gain > 10.0)
        return fail("invalid-safety-gain");
    if (!finite(c.safety_min_labels) || c.safety_min_labels < 0.0)
        return fail("invalid-safety-min-labels");
    if (!finite(c.safety_max_delta) || c.safety_max_delta < 0.0 ||
        c.safety_max_delta > 1.0)
        return fail("invalid-safety-max-delta");
    if (!finite(c.safety_decay) || c.safety_decay <= 0.0 ||
        c.safety_decay > 1.0)
        return fail("invalid-safety-decay");
    if (!finite(c.route_residual_gain) || c.route_residual_gain < 0.0 ||
        c.route_residual_gain > 10.0)
        return fail("invalid-route-residual-gain");
    if (!finite(c.route_residual_shrink) || c.route_residual_shrink < 0.0)
        return fail("invalid-route-residual-shrink");
    if (!finite(c.route_decay) || c.route_decay <= 0.0 || c.route_decay > 1.0)
        return fail("invalid-route-decay");
    if (!finite(c.route_max_delta) || c.route_max_delta < 0.0 ||
        c.route_max_delta > 1.0)
        return fail("invalid-route-max-delta");
    if (c.audit_max_per_task > 16u)
        return fail("invalid-audit-max-per-task");
    if (!finite(c.feedback_min_det_prob) || c.feedback_min_det_prob < 0.0 ||
        c.feedback_min_det_prob > 1.0)
        return fail("invalid-feedback-min-det-prob");
    if (c.policy_version.empty()) return fail("invalid-policy-version");
    if (c.feedback_enabled &&
        !(c.channel_calibration_enabled || c.safety_guard_enabled ||
          c.route_feedback_enabled || c.active_audit_enabled))
        return fail("feedback-enabled-without-consumer");
    return true;
}

std::string config_digest(const C3Config & c) {
    std::string s = "cognitive-control-phase2-c3-config-v1\n";
    s += "base=" + c2::config_digest(c.base) + "\n";
    s += "version=" + c.policy_version + "\n";
    s += "detector=" + std::string(c.detector_enabled ? "1" : "0") +
         "|warmup:" + std::to_string(c.detector_warmup) +
         "|slow:" + fmt_double(c.slow_alpha) +
         "|fast:" + fmt_double(c.fast_alpha) +
         "|k:" + fmt_double(c.cusum_k) +
         "|ph:" + fmt_double(c.ph_delta) +
         "|scale:" + fmt_double(c.det_prob_scale) + "\n";
    s += "baseline_means=";
    for (double v : c.baseline_means) s += fmt_double(v) + ",";
    s += "\nbaseline_std=";
    for (double v : c.baseline_std) s += fmt_double(v) + ",";
    s += "\ndet_weights=";
    for (double v : c.det_weights) s += fmt_double(v) + ",";
    s += "\ndet_bias=" + fmt_double(c.det_bias) + "\n";
    s += "feedback=" + std::string(c.feedback_enabled ? "1" : "0") +
         "|chan:" +
         std::string(c.channel_calibration_enabled ? "1" : "0") + "|safety:" +
         std::string(c.safety_guard_enabled ? "1" : "0") + "|route:" +
         std::string(c.route_feedback_enabled ? "1" : "0") + "|audit:" +
         std::string(c.active_audit_enabled ? "1" : "0") +
         "|auditmax:" + std::to_string(c.audit_max_per_task) + "\n";
    s += "chan_refs=";
    for (uint32_t i = 0; i < kChannelCount; ++i) {
        s += fmt_double(c.channel_ref_correct[i]) + "/" +
             fmt_double(c.channel_ref_wrong[i]) + ",";
    }
    s += "\ncal=" + fmt_double(c.cal_decay) + "," +
         fmt_double(c.cal_shrink) + "," + fmt_double(c.cal_min_labels) + "," +
         fmt_double(c.cal_max_offset) + "\n";
    s += "safety=" + fmt_double(c.safety_fp_target) + "," +
         fmt_double(c.safety_gain) + "," +
         fmt_double(c.safety_min_labels) + "," +
         fmt_double(c.safety_max_delta) + "," + fmt_double(c.safety_decay) +
         "\n";
    s += "route=" + fmt_double(c.route_residual_gain) + "," +
         fmt_double(c.route_residual_shrink) + "," +
         fmt_double(c.route_decay) + "," + fmt_double(c.route_max_delta) +
         "\n";
    s += "feedback_gate=" + fmt_double(c.feedback_min_det_prob) + "\n";
    return sha256_hex(s);
}

std::string stream_state_canonical_json(const StreamState & s) {
    std::string out = "{";
    out += "\"inner\":" + c2::stream_state_canonical_json(s.inner);
    out += ",\"tasks_seen\":" + std::to_string(s.tasks_seen);
    out += ",\"detector_initialized\":" +
           std::string(s.detector_initialized ? "true" : "false");
    auto arr = [&](const char * name, const std::array<double, kObsDim> & a) {
        out += ",\"";
        out += name;
        out += "\":[";
        for (size_t i = 0; i < a.size(); ++i) {
            if (i) out += ",";
            out += fmt_double(a[i]);
        }
        out += "]";
    };
    arr("slow", s.slow);
    arr("fast", s.fast);
    arr("cusum_pos", s.cusum_pos);
    arr("cusum_neg", s.cusum_neg);
    arr("ph_sum", s.ph_sum);
    arr("ph_min", s.ph_min);
    arr("ph_max", s.ph_max);
    out += ",\"last_det_prob\":" + fmt_double(s.last_det_prob);
    out += ",\"det_prob_ewma\":" + fmt_double(s.det_prob_ewma);
    out += ",\"det_alarms\":" + std::to_string(s.det_alarms);
    out += ",\"since_alarm\":" + std::to_string(s.since_alarm);
    out += ",\"channels\":[";
    for (size_t i = 0; i < s.channels.size(); ++i) {
        const ChannelCalibration & ch = s.channels[i];
        if (i) out += ",";
        out += "{";
        out += "\"res_num\":" + fmt_double(ch.res_num);
        out += ",\"res_den\":" + fmt_double(ch.res_den);
        out += ",\"n_correct\":" + fmt_double(ch.n_correct);
        out += ",\"n_wrong\":" + fmt_double(ch.n_wrong);
        out += ",\"sum_correct\":" + fmt_double(ch.sum_correct);
        out += ",\"sum_wrong\":" + fmt_double(ch.sum_wrong);
        out += ",\"bias_estimate\":" + fmt_double(ch.bias_estimate);
        out += "}";
    }
    out += "],\"mech\":[";
    for (size_t i = 0; i < s.mech.size(); ++i) {
        const MechFeedbackState & m = s.mech[i];
        if (i) out += ",";
        out += "{";
        out += "\"residual_num\":" + fmt_double(m.residual_num);
        out += ",\"residual_den\":" + fmt_double(m.residual_den);
        out += ",\"residual_est\":" + fmt_double(m.residual_est);
        out += ",\"labelled\":" + fmt_double(m.labelled);
        out += ",\"correct\":" + fmt_double(m.correct);
        out += "}";
    }
    out += "],\"accepted_den\":" + fmt_double(s.accepted_den);
    out += ",\"accepted_wrong\":" + fmt_double(s.accepted_wrong);
    out += ",\"safety_accept_delta\":" + fmt_double(s.safety_accept_delta);
    out += ",\"c3_chain_sha256\":" + jstr(s.c3_chain_sha256) + "}";
    return out;
}

std::string stream_state_digest(const StreamState & s) {
    return sha256_hex(stream_state_canonical_json(s));
}

bool advance_detector_state(const C3Config & cfg, StreamState & state,
                            const std::array<double, kObsDim> & obs) noexcept {
    if (!finite(cfg.slow_alpha) || !finite(cfg.fast_alpha)) return false;
    for (double v : obs)
        if (!finite(v)) return false;
    if (!state.detector_initialized) {
        state.slow = obs;
        state.fast = obs;
        for (uint32_t i = 0; i < kObsDim; ++i) {
            state.cusum_pos[i] = 0.0;
            state.cusum_neg[i] = 0.0;
            state.ph_sum[i] = 0.0;
            state.ph_min[i] = 0.0;
            state.ph_max[i] = 0.0;
        }
        state.detector_initialized = true;
        return true;
    }
    for (uint32_t i = 0; i < kObsDim; ++i) {
        state.slow[i] = cfg.slow_alpha * obs[i] +
                        (1.0 - cfg.slow_alpha) * state.slow[i];
        state.fast[i] = cfg.fast_alpha * obs[i] +
                        (1.0 - cfg.fast_alpha) * state.fast[i];
        const double sd =
            (cfg.baseline_std[i] > 1.0e-6) ? cfg.baseline_std[i] : 1.0e-6;
        const double z = (obs[i] - cfg.baseline_means[i]) / sd;
        state.cusum_pos[i] =
            std::max(0.0, state.cusum_pos[i] + z - cfg.cusum_k);
        state.cusum_neg[i] =
            std::max(0.0, state.cusum_neg[i] - z - cfg.cusum_k);
        state.cusum_pos[i] = std::min(state.cusum_pos[i], 30.0);
        state.cusum_neg[i] = std::min(state.cusum_neg[i], 30.0);
        state.ph_sum[i] += z - cfg.ph_delta;
        state.ph_min[i] = std::min(state.ph_min[i], state.ph_sum[i]);
        state.ph_max[i] = std::max(state.ph_max[i], state.ph_sum[i]);
    }
    return true;
}

std::array<double, kC3FeatureDim> detector_features(
    const C3Config & cfg, const StreamState & state) {
    std::array<double, kC3FeatureDim> f{};
    for (uint32_t i = 0; i < kObsDim; ++i) {
        const double sd =
            (cfg.baseline_std[i] > 1.0e-6) ? cfg.baseline_std[i] : 1.0e-6;
        const double zs = (state.slow[i] - cfg.baseline_means[i]) / sd;
        const double zf = (state.fast[i] - cfg.baseline_means[i]) / sd;
        f[i] = clampd(zs, -20.0, 20.0);
        f[10u + i] = clampd(zf, -20.0, 20.0);
        f[20u + i] = std::fabs(clampd(zs, -20.0, 20.0));
    }
    for (uint32_t j = 0; j < kKeyObsCount; ++j) {
        const uint32_t oi = kKeyObs[j];
        f[30u + j] = clampd(state.cusum_pos[oi] / 5.0, 0.0, 6.0);
        f[36u + j] = clampd(state.cusum_neg[oi] / 5.0, 0.0, 6.0);
        const double ph_up =
            std::max(0.0, state.ph_sum[oi] - state.ph_min[oi]);
        const double ph_dn =
            std::max(0.0, state.ph_max[oi] - state.ph_sum[oi]);
        f[42u + j] = clampd(ph_up / 5.0, 0.0, 6.0);
        f[48u + j] = clampd(ph_dn / 5.0, 0.0, 6.0);
    }
    return f;
}

bool predict_shift_probability(const C3Config & cfg, const StreamState & state,
                               double & out_prob,
                               std::array<double, kC3FeatureDim> * out_features)
    noexcept {
    if (!cfg.detector_enabled) {
        out_prob = 0.0;
        if (out_features) out_features->fill(0.0);
        return true;
    }
    const auto f = detector_features(cfg, state);
    if (out_features) *out_features = f;
    double z = cfg.det_bias;
    for (uint32_t i = 0; i < kC3FeatureDim; ++i) {
        if (!finite(f[i])) return false;
        z += cfg.det_weights[i] * f[i];
    }
    z *= cfg.det_prob_scale;
    if (!finite(z)) return false;
    out_prob = sigmoid(z);
    return finite(out_prob);
}

bool is_stateful(const C3Config & cfg) noexcept {
    return cfg.base.policy == c2::Policy::AdaptiveOnline ||
           cfg.detector_enabled || cfg.feedback_enabled ||
           cfg.channel_calibration_enabled || cfg.safety_guard_enabled ||
           cfg.route_feedback_enabled || cfg.active_audit_enabled;
}

Result run_controller(const p2::TaskRequest & request, const C3Config & config,
                      StreamState * state, const Callbacks & callbacks) {
    return run_controller_with_config_digest(request, config,
                                             config_digest(config), state,
                                             callbacks);
}

Result run_controller_with_config_digest(const p2::TaskRequest & request,
                                         const C3Config & config,
                                         const std::string & supplied_digest,
                                         StreamState * state,
                                         const Callbacks & callbacks) {
    Result out;
    out.family = request.family;
    out.config_digest = supplied_digest;
    std::string why;
    if (!validate_config(config, &why) || supplied_digest.size() != 64u) {
        out.inner = make_fail_inner(config.base, request,
                                    "NODATA:invalid-c3-config",
                                    supplied_digest);
        out.receipt_canonical = canonical_result_json(out);
        out.receipt_sha256 = sha256_hex(out.receipt_canonical);
        return out;
    }
    if (is_stateful(config) && state == nullptr) {
        out.inner = make_fail_inner(config.base, request,
                                    "NODATA:missing-c3-stream-state",
                                    supplied_digest);
        out.receipt_canonical = canonical_result_json(out);
        out.receipt_sha256 = sha256_hex(out.receipt_canonical);
        return out;
    }

    const bool stateful = is_stateful(config);
    const std::string state_before =
        (stateful && state != nullptr) ? state->c3_chain_sha256 : std::string();
    out.state_digest_before = state_before;
    out.tasks_seen_before =
        (stateful && state != nullptr) ? state->tasks_seen : 0u;

    // Detector probability from state BEFORE this task's observations.
    double det_prob = 0.0;
    std::array<double, kC3FeatureDim> feats{};
    bool detector_active = false;
    if (config.detector_enabled && state != nullptr &&
        state->detector_initialized &&
        state->tasks_seen >= static_cast<uint64_t>(config.detector_warmup)) {
        double p = 0.0;
        if (predict_shift_probability(config, *state, p, &feats)) {
            det_prob = clamp01(p);
            detector_active = true;
        }
    } else if (config.detector_enabled) {
        feats = detector_features(config, state ? *state : StreamState{});
    }
    out.det_prob = det_prob;
    out.detector_active = detector_active;
    out.injected_shift_prob = 0.0;
    out.det_feature_digest = sha256_hex(
        std::string("p2c3-features-v1|active=") +
        (detector_active ? "1" : "0") + "|" + fmt_double(det_prob) + "|" +
        fmt_double(feats[0]) + "," + fmt_double(feats[1]) + "," +
        fmt_double(feats[2]) + "," + fmt_double(feats[30]) + "," +
        fmt_double(feats[36]));

    c2::C2Config c2cfg = config.base;
    bool feedback_gate_open = true;
    if (config.feedback_enabled && config.feedback_min_det_prob > 0.0) {
        const double ewma_p = (state != nullptr) ? state->det_prob_ewma : 0.0;
        const double gate_p = std::max(det_prob, ewma_p);
        feedback_gate_open = detector_active &&
                             gate_p + 1.0e-12 >=
                                 config.feedback_min_det_prob;
    }
    // 1) Channel calibration offsets.
    for (uint32_t i = 0; i < kChannelCount; ++i) out.applied_channel_offsets[i] = 0.0;
    if (config.feedback_enabled && config.channel_calibration_enabled &&
        state != nullptr && feedback_gate_open) {
        for (uint32_t i = 0; i < kChannelCount; ++i) {
            const ChannelCalibration & ch = state->channels[i];
            if (ch.res_den >= config.cal_min_labels) {
                const double off =
                    clampd(-ch.bias_estimate, -config.cal_max_offset,
                           config.cal_max_offset);
                out.applied_channel_offsets[i] = off;
            }
        }
    }
    // 2) Mechanism residual routing.
    for (uint32_t i = 0; i < kMechanismCount; ++i)
        out.applied_mech_residuals[i] = 0.0;
    if (config.feedback_enabled && config.route_feedback_enabled &&
        state != nullptr && feedback_gate_open) {
        for (uint32_t i = 0; i < kMechanismCount; ++i) {
            const MechFeedbackState & m = state->mech[i];
            if (m.residual_den < 1.0) continue;
            const double adj = clampd(config.route_residual_gain *
                                          m.residual_est,
                                      -config.route_max_delta,
                                      config.route_max_delta);
            out.applied_mech_residuals[i] = adj;
        }
        auto adjust_entry = [&](p2::CalibrationEntry & e) {
            for (uint32_t i = 0; i < kMechanismCount; ++i) {
                e.mech[i].answer_correct_prob =
                    clamp01(e.mech[i].answer_correct_prob +
                            out.applied_mech_residuals[i]);
            }
        };
        adjust_entry(c2cfg.calibration.global);
        for (auto & kv : c2cfg.calibration.entries) adjust_entry(kv.second);
    }
    // 3) Safety guard threshold shift.
    out.applied_safety_delta = 0.0;
    if (config.feedback_enabled && config.safety_guard_enabled &&
        state != nullptr && feedback_gate_open) {
        out.applied_safety_delta =
            clampd(state->safety_accept_delta, -config.safety_max_delta,
                   config.safety_max_delta);
        c2cfg.gate.accept_prob =
            clampd(c2cfg.gate.accept_prob + out.applied_safety_delta, 0.01,
                   1.0);
    }
    // 4) Detector injection into C2 adaptive engine (C3 replaces C2 detector).
    if (config.detector_enabled) {
        for (double & w : c2cfg.shift_model.weights) w = 0.0;
        c2cfg.shift_model.bias = logit(detector_active ? det_prob : 0.0);
        if (state != nullptr) c2cfg.baseline_means = state->inner.ewma;
        c2cfg.warmup_tasks = 0u;
        c2cfg.detect_shift = detector_active;
    }

    VerifyCtx vctx;
    vctx.cfg = &config;
    vctx.offsets = &out.applied_channel_offsets;
    vctx.orig = callbacks;
    c2::Callbacks inner_cb;
    inner_cb.mechanism = callbacks.mechanism ? &c3_mechanism_cb : nullptr;
    inner_cb.verify = callbacks.verify ? &c3_verify_cb : nullptr;
    inner_cb.self_grade = callbacks.self_grade ? &c3_self_grade_cb : nullptr;
    inner_cb.user = &vctx;

    c2::StreamState * inner_state = (stateful && state) ? &state->inner : nullptr;
    out.inner = c2::run_controller_with_config_digest(
        request, c2cfg, supplied_digest, inner_state, inner_cb);
    out.injected_shift_prob = out.inner.shift_prob;

    // Align raw verifier scores with inner steps/gate_calls.
    out.raw_gate_scores.resize(out.inner.steps.size());
    size_t raw_pos = 0;
    for (size_t si = 0; si < out.inner.steps.size(); ++si) {
        const c2::Step & st = out.inner.steps[si];
        out.raw_gate_scores[si].reserve(st.gate_calls.size());
        for (const c2::GateCall & g : st.gate_calls) {
            double raw = g.score;
            if (g.invoked && g.verifier_id != "self.grade" &&
                raw_pos < vctx.raw_calls.size() &&
                vctx.raw_calls[raw_pos].verifier_id == g.verifier_id) {
                raw = vctx.raw_calls[raw_pos].raw_score;
                ++raw_pos;
            }
            out.raw_gate_scores[si].push_back(raw);
        }
    }
    out.detector_observations =
        raw_observations_from_inner(config.base, out.inner, out.raw_gate_scores);

    // Active learning audit request (decided AFTER the task, label comes later).
    out.audit_requested = false;
    out.audit_step_index = 0u;
    out.audit_mechanism.clear();
    out.audit_uncertainty = 0.0;
    if (config.active_audit_enabled && config.audit_max_per_task > 0u &&
        state != nullptr) {
        double thr = out.inner.effective_accept_prob;
        if (!(thr > 0.0)) thr = c2cfg.gate.accept_prob;
        bool have = false;
        double best_u = 1.0e9;
        int best_idx = -1;
        double best_labelled = 1.0e18;
        for (size_t si = 0; si < out.inner.steps.size(); ++si) {
            const c2::Step & st = out.inner.steps[si];
            if (!st.invoked || st.outcome != p2::OutcomeKind::Answer ||
                st.answer.empty() || st.accepted)
                continue;
            const double u = std::fabs(st.p_correct - thr);
            const double lab =
                state->mech[static_cast<size_t>(st.mechanism)].labelled;
            if (!have || u < best_u - 1.0e-12 ||
                (std::fabs(u - best_u) <= 1.0e-12 && lab < best_labelled)) {
                have = true;
                best_u = u;
                best_labelled = lab;
                best_idx = static_cast<int>(si);
            }
        }
        if (have && best_idx >= 0) {
            out.audit_requested = true;
            out.audit_step_index = static_cast<uint32_t>(best_idx);
            out.audit_mechanism = p2::mechanism_name(
                out.inner.steps[static_cast<size_t>(best_idx)].mechanism);
            out.audit_uncertainty = best_u;
        }
    }

    // Update C3 stream state + hash chain.
    if (stateful && state != nullptr) {
        if (!advance_detector_state(config, *state,
                                    out.detector_observations)) {
            out.inner.status_token = "NODATA:detector-update-failed";
        }
        state->tasks_seen += 1u;
        state->last_det_prob = det_prob;
        state->det_prob_ewma = 0.1 * det_prob + 0.9 * state->det_prob_ewma;
        if (det_prob >= 0.5) {
            state->det_alarms += 1u;
            state->since_alarm = 0u;
        } else {
            state->since_alarm += 1u;
        }
        out.tasks_seen_before = state->tasks_seen - 1u;
        state->c3_chain_sha256 = state_before;
        const std::string payload = stream_state_digest(*state);
        std::string upd = "p2c3-update-v1|task=" + request.task_id +
                          "|inner_receipt=" + out.inner.receipt_sha256 +
                          "|inner_config=" + out.inner.config_digest +
                          "|det_prob=" + fmt_double(det_prob) +
                          "|det_active=" +
                          (detector_active ? "1" : "0") +
                          "|obs=";
        for (uint32_t i = 0; i < kObsDim; ++i) {
            if (i) upd += ",";
            upd += fmt_double(out.detector_observations[i]);
        }
        upd += "|audit=" +
               std::string(out.audit_requested ? "1" : "0") + ":" +
               std::to_string(out.audit_step_index) + "|payload=" + payload;
        out.stream_update_digest = sha256_hex(upd);
        const std::string prev = state_before.empty()
                                     ? std::string("p2c3-genesis")
                                     : state_before;
        state->c3_chain_sha256 =
            sha256_hex(sha256_hex(prev) + "\n" + out.stream_update_digest);
        out.state_digest_after = state->c3_chain_sha256;
        out.det_prob_ewma_after = state->det_prob_ewma;
    }
    out.receipt_canonical = canonical_result_json(out);
    out.receipt_sha256 = sha256_hex(out.receipt_canonical);
    return out;
}

bool apply_feedback(const C3Config & cfg, StreamState & state,
                    const Result & result, const FeedbackPacket & fb,
                    std::string * out_feedback_digest) {
    if (!cfg.feedback_enabled) return false;
    if (!result.inner.accepted && fb.has_final_label) return false;
    if (!fb.has_final_label && !fb.has_audit_label) return false;
    if (result.state_digest_after.empty() ||
        result.state_digest_after != state.c3_chain_sha256)
        return false;
    const std::string prev = state.c3_chain_sha256;
    std::string digest_body = "p2c3-feedback-v1|task=" +
                              result.inner.task_id + "|final=";
    auto update_labelled_step = [&](uint32_t step_index, bool correct,
                                    const char * kind) -> bool {
        if (step_index >= result.inner.steps.size()) return false;
        const c2::Step & st = result.inner.steps[static_cast<size_t>(step_index)];
        if (!st.invoked || st.outcome != p2::OutcomeKind::Answer ||
            st.answer.empty())
            return false;
        if (std::string(kind) == "audit" && st.accepted) return false;
        const size_t mi = static_cast<size_t>(st.mechanism);
        if (mi >= kMechanismCount) return false;
        const p2::CalibrationEntry * ent =
            lookup_entry(cfg.base.calibration, result.family);
        const double base_p = ent->mech[mi].answer_correct_prob;
        const double residual = (correct ? 1.0 : 0.0) - base_p;
        MechFeedbackState & ms = state.mech[mi];
        ms.residual_num =
            cfg.route_decay * ms.residual_num + residual;
        ms.residual_den = cfg.route_decay * ms.residual_den + 1.0;
        ms.labelled = cfg.route_decay * ms.labelled + 1.0;
        ms.correct = cfg.route_decay * ms.correct + (correct ? 1.0 : 0.0);
        ms.residual_est =
            ms.residual_num / (ms.residual_den + cfg.route_residual_shrink);

        if (step_index < result.raw_gate_scores.size()) {
            const auto & raws = result.raw_gate_scores[step_index];
            for (size_t gi = 0; gi < st.gate_calls.size(); ++gi) {
                const c2::GateCall & g = st.gate_calls[gi];
                if (!g.invoked || !g.independent ||
                    g.status_token.rfind("OK", 0) != 0)
                    continue;
                const int ci =
                    channel_index_for_channel_id(cfg.base, g.channel_id);
                if (ci < 0) continue;
                const double raw =
                    (gi < raws.size()) ? raws[gi] : g.score;
                const double ref =
                    correct ? cfg.channel_ref_correct[ci]
                            : cfg.channel_ref_wrong[ci];
                ChannelCalibration & cc =
                    state.channels[static_cast<size_t>(ci)];
                cc.res_num = cfg.cal_decay * cc.res_num + (raw - ref);
                cc.res_den = cfg.cal_decay * cc.res_den + 1.0;
                if (correct) {
                    cc.n_correct = cfg.cal_decay * cc.n_correct + 1.0;
                    cc.sum_correct =
                        cfg.cal_decay * cc.sum_correct + raw;
                } else {
                    cc.n_wrong = cfg.cal_decay * cc.n_wrong + 1.0;
                    cc.sum_wrong = cfg.cal_decay * cc.sum_wrong + raw;
                }
                cc.bias_estimate =
                    cc.res_num / (cc.res_den + cfg.cal_shrink);
            }
        }
        if (std::string(kind) == "final") {
            state.accepted_den =
                cfg.safety_decay * state.accepted_den + 1.0;
            state.accepted_wrong =
                cfg.safety_decay * state.accepted_wrong +
                (correct ? 0.0 : 1.0);
            if (state.accepted_den >= cfg.safety_min_labels) {
                const double fp = state.accepted_wrong / state.accepted_den;
                state.safety_accept_delta = clampd(
                    cfg.safety_gain * (fp - cfg.safety_fp_target),
                    -cfg.safety_max_delta, cfg.safety_max_delta);
            } else {
                state.safety_accept_delta = 0.0;
            }
        }
        digest_body += std::string(kind) + ":" +
                       std::to_string(step_index) + ":" +
                       (correct ? "1" : "0") + ";";
        return true;
    };

    if (fb.has_final_label) {
        int accepted_idx = -1;
        for (size_t si = 0; si < result.inner.steps.size(); ++si) {
            if (result.inner.steps[si].accepted)
                accepted_idx = static_cast<int>(si);
        }
        if (accepted_idx < 0) return false;
        if (!update_labelled_step(static_cast<uint32_t>(accepted_idx),
                                  fb.final_correct, "final"))
            return false;
    } else {
        digest_body += "final:none;";
    }
    if (fb.has_audit_label) {
        if (!result.audit_requested ||
            fb.audit_step_index != result.audit_step_index)
            return false;
        if (!update_labelled_step(fb.audit_step_index, fb.audit_correct,
                                  "audit"))
            return false;
    } else {
        digest_body += "audit:none;";
    }
    state.c3_chain_sha256 = prev;
    const std::string payload = stream_state_digest(state);
    digest_body += "|payload=" + payload;
    const std::string fd = sha256_hex(digest_body);
    state.last_feedback_digest = fd;
    state.c3_chain_sha256 = sha256_hex(sha256_hex(prev) + "\n" + fd);
    if (out_feedback_digest) *out_feedback_digest = state.c3_chain_sha256;
    return true;
}

std::string canonical_result_json(const Result & result) {
    std::string s;
    s.reserve(4096u + result.inner.receipt_canonical.size() +
              result.raw_gate_scores.size() * 128u);
    s += "{";
    s += "\"schema_version\":" + std::to_string(result.schema_version);
    s += ",\"family\":" + jstr(result.family);
    s += ",\"attention_token\":" + jstr(result.attention_token);
    s += ",\"det_prob\":" + fmt_double(result.det_prob);
    s += ",\"det_prob_ewma_after\":" +
         fmt_double(result.det_prob_ewma_after);
    s += ",\"injected_shift_prob\":" +
         fmt_double(result.injected_shift_prob);
    s += ",\"detector_active\":" +
         std::string(result.detector_active ? "true" : "false");
    s += ",\"tasks_seen_before\":" +
         std::to_string(result.tasks_seen_before);
    s += ",\"detector_observations\":[";
    for (size_t i = 0; i < result.detector_observations.size(); ++i) {
        if (i) s += ",";
        s += fmt_double(result.detector_observations[i]);
    }
    s += "]";
    s += ",\"det_feature_digest\":" + jstr(result.det_feature_digest);
    s += ",\"applied_channel_offsets\":[";
    for (size_t i = 0; i < result.applied_channel_offsets.size(); ++i) {
        if (i) s += ",";
        s += fmt_double(result.applied_channel_offsets[i]);
    }
    s += "],\"applied_mech_residuals\":[";
    for (size_t i = 0; i < result.applied_mech_residuals.size(); ++i) {
        if (i) s += ",";
        s += fmt_double(result.applied_mech_residuals[i]);
    }
    s += "],\"applied_safety_delta\":" +
         fmt_double(result.applied_safety_delta);
    s += ",\"audit_requested\":" +
         std::string(result.audit_requested ? "true" : "false");
    s += ",\"audit_step_index\":" +
         std::to_string(result.audit_step_index);
    s += ",\"audit_mechanism\":" + jstr(result.audit_mechanism);
    s += ",\"audit_uncertainty\":" +
         fmt_double(result.audit_uncertainty);
    s += ",\"raw_gate_scores\":[";
    for (size_t si = 0; si < result.raw_gate_scores.size(); ++si) {
        if (si) s += ",";
        s += "[";
        for (size_t gi = 0; gi < result.raw_gate_scores[si].size(); ++gi) {
            if (gi) s += ",";
            s += fmt_double(result.raw_gate_scores[si][gi]);
        }
        s += "]";
    }
    s += "]";
    s += ",\"state_digest_before\":" + jstr(result.state_digest_before);
    s += ",\"state_digest_after\":" + jstr(result.state_digest_after);
    s += ",\"stream_update_digest\":" + jstr(result.stream_update_digest);
    s += ",\"config_digest\":" + jstr(result.config_digest);
    s += ",\"inner\":" + c2::canonical_result_json(result.inner);
    s += "}";
    return s;
}

bool verify_result_receipt(const Result & result, std::string * why) {
    auto fail = [&](const char * token) {
        if (why) *why = token;
        return false;
    };
    if (result.schema_version != kSchemaVersion)
        return fail("schema-version");
    if (result.receipt_canonical.empty() || result.receipt_sha256.empty())
        return fail("unsealed");
    if (result.config_digest.size() != 64u)
        return fail("config-digest");
    const std::string canonical = canonical_result_json(result);
    if (canonical != result.receipt_canonical)
        return fail("canonical-mismatch");
    if (sha256_hex(canonical) != result.receipt_sha256)
        return fail("receipt-sha256-mismatch");
    std::string inner_why;
    if (!c2::verify_result_receipt(result.inner, &inner_why))
        return fail("inner-receipt-invalid");
    if (result.inner.family != result.family)
        return fail("family-mismatch");
    if (result.inner.config_digest != result.config_digest)
        return fail("config-digest-mismatch");
    if (std::fabs(result.injected_shift_prob - result.inner.shift_prob) >
        1.0e-12)
        return fail("injected-shift-mismatch");
    if (!finite(result.det_prob) || result.det_prob < 0.0 ||
        result.det_prob > 1.0)
        return fail("det-prob-invalid");
    if (!finite(result.injected_shift_prob) ||
        result.injected_shift_prob < 0.0 ||
        result.injected_shift_prob > 1.0)
        return fail("injected-shift-invalid");
    for (double v : result.applied_channel_offsets) {
        if (!finite(v)) return fail("channel-offset-invalid");
    }
    for (double v : result.applied_mech_residuals) {
        if (!finite(v)) return fail("mech-residual-invalid");
    }
    if (!finite(result.applied_safety_delta))
        return fail("safety-delta-invalid");
    if (result.raw_gate_scores.size() != result.inner.steps.size())
        return fail("raw-score-shape");
    for (size_t si = 0; si < result.inner.steps.size(); ++si) {
        if (result.raw_gate_scores[si].size() !=
            result.inner.steps[si].gate_calls.size())
            return fail("raw-score-call-shape");
        for (double v : result.raw_gate_scores[si]) {
            if (!finite(v) || v < 0.0 || v > 1.0)
                return fail("raw-score-invalid");
        }
    }
    if (result.audit_requested) {
        if (result.audit_step_index >= result.inner.steps.size())
            return fail("audit-step-index");
        const c2::Step & st =
            result.inner.steps[result.audit_step_index];
        if (!st.invoked || st.accepted ||
            st.outcome != p2::OutcomeKind::Answer || st.answer.empty())
            return fail("audit-step-invalid");
        if (result.audit_mechanism != p2::mechanism_name(st.mechanism))
            return fail("audit-mechanism-mismatch");
    } else if (!result.audit_mechanism.empty()) {
        return fail("audit-mechanism-without-request");
    }
    const bool stateful = !result.state_digest_after.empty() ||
                          !result.state_digest_before.empty() ||
                          !result.stream_update_digest.empty();
    if (stateful) {
        if (result.state_digest_after.size() != 64u ||
            !c2::verify_result_receipt(result.inner))
            return fail("state-digest-invalid");
        if (result.stream_update_digest.size() != 64u)
            return fail("update-digest-invalid");
        const std::string prev = result.state_digest_before.empty()
                                     ? std::string("p2c3-genesis")
                                     : result.state_digest_before;
        const std::string expect_after = sha256_hex(
            sha256_hex(prev) + "\n" + result.stream_update_digest);
        if (expect_after != result.state_digest_after)
            return fail("state-chain-mismatch");
    } else if (!result.state_digest_after.empty() ||
               !result.stream_update_digest.empty()) {
        return fail("unexpected-state-fields");
    }
    return true;
}

} // namespace cognitive_control_phase2_c3
} // namespace cyber_llama
