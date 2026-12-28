// Clean-room deterministic Phase-2 cognitive control plane (P2-C1).
// Classical CPU scalar control logic only; see header scope/claims.

#include "cyber_llama/cognitive_control_phase2.hpp"
#include "cyber_llama/verifier_cascade.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <set>
#include <string>
#include <utility>

namespace cyber_llama {
namespace cognitive_control_phase2 {

namespace {

constexpr double kEps = 1.0e-12;

bool finite(double v) { return std::isfinite(v); }

double clamp01(double v) {
    if (!finite(v)) return 0.0;
    if (v < 0.0) return 0.0;
    if (v > 1.0) return 1.0;
    return v;
}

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

bool order_valid(const std::vector<Mechanism> & order, bool require_nonempty,
                 const char * field, std::string * why) {
    if (require_nonempty && order.empty()) {
        if (why) *why = std::string("empty-") + field;
        return false;
    }
    for (Mechanism m : order) {
        if (!mechanism_valid(m)) {
            if (why) *why = std::string("invalid-") + field;
            return false;
        }
    }
    return true;
}

bool stats_valid(const MechanismStats & s) {
    if (!finite(s.answer_prob) || s.answer_prob < 0.0 || s.answer_prob > 1.0)
        return false;
    if (!finite(s.answer_correct_prob) || s.answer_correct_prob < 0.0 ||
        s.answer_correct_prob > 1.0)
        return false;
    if (!finite(s.abstain_prob) || s.abstain_prob < 0.0 ||
        s.abstain_prob > 1.0)
        return false;
    if (!finite(s.abstain_correct_prob) || s.abstain_correct_prob < 0.0 ||
        s.abstain_correct_prob > 1.0)
        return false;
    if (!finite(s.mean_cost) || s.mean_cost < 0.0) return false;
    if (!finite(s.mean_tool_calls) || s.mean_tool_calls < 0.0) return false;
    if (!finite(s.gate_catch_prob) || s.gate_catch_prob < 0.0 ||
        s.gate_catch_prob > 1.0)
        return false;
    if (s.answer_prob + s.abstain_prob > 1.0 + 1.0e-9) return false;
    return true;
}

bool entry_valid(const CalibrationEntry & e) {
    if (!finite(e.gold_abstain_prob) || e.gold_abstain_prob < 0.0 ||
        e.gold_abstain_prob > 1.0)
        return false;
    for (const MechanismStats & s : e.mech) {
        if (!stats_valid(s)) return false;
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

std::string model_digest(const LogisticModel & m) {
    std::string s = "w=";
    for (size_t i = 0; i < m.weights.size(); ++i) {
        if (i) s += ",";
        s += fmt_double(m.weights[i]);
    }
    s += ",b=" + fmt_double(m.bias);
    return s;
}

std::string entry_digest(const CalibrationEntry & e) {
    std::string s = "g=" + fmt_double(e.gold_abstain_prob);
    for (size_t i = 0; i < e.mech.size(); ++i) {
        const MechanismStats & m = e.mech[i];
        s += "|" + std::to_string(i) + ":";
        s += fmt_double(m.answer_prob) + "," +
             fmt_double(m.answer_correct_prob) + "," +
             fmt_double(m.abstain_prob) + "," +
             fmt_double(m.abstain_correct_prob) + "," +
             fmt_double(m.mean_cost) + "," +
             fmt_double(m.mean_tool_calls) + "," +
             fmt_double(m.gate_catch_prob);
    }
    return s;
}

std::string order_text(const std::vector<Mechanism> & order) {
    std::string s;
    for (size_t i = 0; i < order.size(); ++i) {
        if (i) s += ",";
        s += mechanism_name(order[i]);
    }
    return s;
}

std::vector<Mechanism> default_order() {
    return {Mechanism::Direct, Mechanism::AcquireEvidence,
            Mechanism::SymbolicDeduce, Mechanism::Consensus,
            Mechanism::Refine};
}

} // namespace

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "synthetic classical-CPU deterministic Phase-2 controller prototype; "
           "not a live-model accuracy claim; no production server/model path; "
           "no quantum or physical speedup claimed";
}

std::string sha256_hex(const std::string & bytes) {
    return verifier_cascade::sha256_hex(bytes);
}

const char * mechanism_name(Mechanism m) noexcept {
    switch (m) {
    case Mechanism::Direct: return "direct";
    case Mechanism::AcquireEvidence: return "acquire_evidence";
    case Mechanism::SymbolicDeduce: return "symbolic_deduce";
    case Mechanism::Consensus: return "consensus";
    case Mechanism::Refine: return "refine";
    default: return "unknown";
    }
}

bool mechanism_valid(Mechanism m) noexcept {
    return static_cast<int32_t>(m) >= 0 &&
           static_cast<int32_t>(m) < static_cast<int32_t>(kMechanismCount);
}

const char * outcome_kind_name(OutcomeKind k) noexcept {
    switch (k) {
    case OutcomeKind::Answer: return "answer";
    case OutcomeKind::Abstain: return "abstain";
    case OutcomeKind::NoData: return "nodata";
    case OutcomeKind::Red: return "red";
    default: return "unknown";
    }
}

bool outcome_kind_valid(OutcomeKind k) noexcept {
    switch (k) {
    case OutcomeKind::Answer:
    case OutcomeKind::Abstain:
    case OutcomeKind::NoData:
    case OutcomeKind::Red:
        return true;
    default:
        return false;
    }
}

const char * policy_name(Policy p) noexcept {
    switch (p) {
    case Policy::UtilityVerified: return "candidate_utility_verified";
    case Policy::StaticFamilyTuned: return "control_static_family_tuned";
    case Policy::StaticOrderTuned: return "control_static_order_tuned";
    case Policy::AlwaysPassRoute: return "control_always_pass_candidate_route";
    case Policy::AlwaysPassFamily: return "control_always_pass_family_order";
    case Policy::SelfGraded: return "control_self_graded_verifier";
    case Policy::RandomSeeded: return "control_random_seeded";
    case Policy::PlainSinglePass: return "control_plain_single_pass";
    case Policy::BestSafeLoop: return "control_best_safe_loop";
    case Policy::BudgetMatchedNoTool:
        return "control_budget_matched_no_tool_no_verifier";
    case Policy::ConfidenceSkipCascade:
        return "ablation_confidence_skip_cascade";
    default: return "unknown";
    }
}

bool policy_valid(Policy p) noexcept {
    return static_cast<int32_t>(p) >= 0 &&
           static_cast<int32_t>(p) <=
               static_cast<int32_t>(Policy::ConfidenceSkipCascade);
}

GateFeatures gate_features(Mechanism m, uint32_t attempt, double confidence,
                           double pre_score, bool pre_valid,
                           double judge_score, bool judge_valid,
                           double deep_score, bool deep_valid) {
    GateFeatures f{};
    f[0] = clamp01(confidence);
    f[1] = pre_valid ? clamp01(pre_score) : 0.0;
    f[2] = pre_valid ? 1.0 : 0.0;
    f[3] = judge_valid ? clamp01(judge_score) : 0.0;
    f[4] = judge_valid ? 1.0 : 0.0;
    f[5] = deep_valid ? clamp01(deep_score) : 0.0;
    f[6] = deep_valid ? 1.0 : 0.0;
    f[7] = (pre_valid && judge_valid) ? std::fabs(clamp01(pre_score) -
                                                 clamp01(judge_score))
                                     : 0.0;
    f[8] = (static_cast<double>(static_cast<int>(m)) + 1.0) / 6.0;
    f[9] = std::min(attempt, 2u) / 2.0;
    return f;
}

double sigmoid(double x) {
    if (!finite(x)) return 0.5;
    if (x >= 40.0) return 1.0;
    if (x <= -40.0) return 0.0;
    return 1.0 / (1.0 + std::exp(-x));
}

bool logistic_model_valid(const LogisticModel & m) noexcept {
    if (!finite(m.bias)) return false;
    for (double w : m.weights) {
        if (!finite(w)) return false;
    }
    return true;
}

bool predict_correct(const LogisticModel & m, const GateFeatures & f,
                     double & out_probability) noexcept {
    if (!logistic_model_valid(m)) return false;
    double z = m.bias;
    for (size_t i = 0; i < m.weights.size(); ++i) {
        if (!finite(f[i])) return false;
        z += m.weights[i] * f[i];
    }
    if (!finite(z)) return false;
    out_probability = sigmoid(z);
    return true;
}

Config default_config() {
    Config c;
    c.policy = Policy::UtilityVerified;
    c.static_order = default_order();
    c.no_tool_order = {Mechanism::Direct, Mechanism::Consensus,
                       Mechanism::Refine};
    c.random_pool = default_order();
    // Default conservative gate models remain overridable by DEV calibration.
    c.gate.pre_model.weights = {1.4, 2.6, -0.4, 0.0, 0.0,
                                0.0, 0.0, 0.0, -0.1, 0.0};
    c.gate.pre_model.bias = -2.2;
    c.gate.full_model.weights = {1.0, 1.2, -0.2, 2.8, -0.4,
                                 0.0, 0.0, -1.2, -0.1, 0.0};
    c.gate.full_model.bias = -2.6;
    c.gate.deep_model.weights = {0.8, 0.6, 0.0, 1.0, 0.0,
                                 2.6, 0.0, -0.8, -0.1, 0.0};
    c.gate.deep_model.bias = -2.6;
    for (uint32_t i = 0; i < kMechanismCount; ++i) {
        MechanismStats & s = c.calibration.global.mech[i];
        s.answer_prob = 0.85;
        s.answer_correct_prob = 0.5;
        s.abstain_prob = 0.05;
        s.abstain_correct_prob = 0.5;
        s.mean_cost = 2.0;
        s.mean_tool_calls = (i == 1u) ? 1.0 : 0.0;
        s.gate_catch_prob = 0.6;
    }
    return c;
}

bool validate_config(const Config & c, std::string * why) noexcept {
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
    if (!order_valid(c.no_tool_order, true, "no-tool-order", why)) return false;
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
    if (!logistic_model_valid(c.gate.pre_model) ||
        !logistic_model_valid(c.gate.full_model) ||
        !logistic_model_valid(c.gate.deep_model))
        return fail("invalid-gate-model");
    if (!finite(c.gate.pre_accept_prob) || c.gate.pre_accept_prob < 0.0 ||
        c.gate.pre_accept_prob > 1.0)
        return fail("invalid-pre-accept-prob");
    if (!finite(c.gate.pre_reject_prob) || c.gate.pre_reject_prob < 0.0 ||
        c.gate.pre_reject_prob > 1.0)
        return fail("invalid-pre-reject-prob");
    if (c.gate.pre_reject_prob > c.gate.pre_accept_prob + 1.0e-12)
        return fail("invalid-pre-band-order");
    if (!finite(c.gate.accept_prob) || c.gate.accept_prob < 0.0 ||
        c.gate.accept_prob > 1.0)
        return fail("invalid-accept-prob");
    if (!finite(c.gate.deep_disagreement_margin) ||
        c.gate.deep_disagreement_margin < 0.0 ||
        c.gate.deep_disagreement_margin > 1.0)
        return fail("invalid-deep-margin");
    if (c.gate.min_independence_rank > 3u)
        return fail("invalid-min-independence-rank");
    for (const auto & kv : c.gate.confidence_skip_thresholds) {
        if (!mechanism_valid(kv.first)) return fail("invalid-skip-mechanism");
        if (!finite(kv.second) || kv.second < 0.0 || kv.second > 1.0)
            return fail("invalid-skip-threshold");
    }
    if (!finite(c.gate.cascade_prefilter_threshold) ||
        c.gate.cascade_prefilter_threshold < 0.0 ||
        c.gate.cascade_prefilter_threshold > 1.0)
        return fail("invalid-cascade-prefilter-threshold");
    if (!finite(c.gate.cascade_judge_threshold) ||
        c.gate.cascade_judge_threshold < 0.0 ||
        c.gate.cascade_judge_threshold > 1.0)
        return fail("invalid-cascade-judge-threshold");
    if (!finite(c.gate.self_grade_threshold) ||
        c.gate.self_grade_threshold < 0.0 ||
        c.gate.self_grade_threshold > 1.0)
        return fail("invalid-self-grade-threshold");
    if (!finite(c.selection.lambda_cost) || c.selection.lambda_cost < 0.0)
        return fail("invalid-lambda-cost");
    if (!finite(c.selection.false_pass_penalty) ||
        c.selection.false_pass_penalty < 0.0)
        return fail("invalid-false-pass-penalty");
    if (!finite(c.selection.abstain_cost) || c.selection.abstain_cost < 0.0)
        return fail("invalid-abstain-cost");
    if (!finite(c.static_abstain_prob_threshold) ||
        c.static_abstain_prob_threshold < 0.0 ||
        c.static_abstain_prob_threshold > 2.0)
        return fail("invalid-static-abstain-threshold");
    return true;
}

std::string config_digest(const Config & c) {
    std::string s = "cognitive-control-phase2-config-v1\n";
    s += std::string("policy=") + policy_name(c.policy) + "\n";
    s += "budget=" + fmt_double(c.budget.max_cost_units) + "," +
         std::to_string(c.budget.max_bytes) + "," +
         std::to_string(c.budget.max_tool_calls) + "," +
         std::to_string(c.budget.max_verifier_calls) + "," +
         std::to_string(c.budget.max_mechanism_calls) + "," +
         std::to_string(c.budget.max_loop_rounds) + "\n";
    s += "seed=" + std::to_string(c.seed) + "\n";
    s += "static=" + order_text(c.static_order) + "\n";
    for (const auto & kv : c.family_orders) {
        s += "family:" + kv.first + "=" + order_text(kv.second) + "\n";
    }
    s += "random_pool=" + order_text(c.random_pool) + "\n";
    s += "no_tool=" + order_text(c.no_tool_order) + "\n";
    s += "selection=" + fmt_double(c.selection.lambda_cost) + "," +
         fmt_double(c.selection.false_pass_penalty) + "," +
         fmt_double(c.selection.abstain_cost) + "," +
         (c.selection.allow_early_abstain ? "1" : "0") + "\n";
    s += "gate=" + model_digest(c.gate.pre_model) + "|" +
         model_digest(c.gate.full_model) + "|" +
         model_digest(c.gate.deep_model) + "|" +
         fmt_double(c.gate.pre_accept_prob) + "," +
         fmt_double(c.gate.pre_reject_prob) + "," +
         fmt_double(c.gate.accept_prob) + "," +
         fmt_double(c.gate.deep_disagreement_margin) + "," +
         (c.gate.use_deep_on_disagreement ? "1" : "0") + "," +
         std::to_string(c.gate.min_independence_rank) + "," +
         fmt_double(c.gate.cascade_prefilter_threshold) + "," +
         fmt_double(c.gate.cascade_judge_threshold) + "," +
         fmt_double(c.gate.self_grade_threshold) + "\n";
    s += "static_abstain_threshold=" +
         fmt_double(c.static_abstain_prob_threshold) + "\n";
    for (const auto & kv : c.gate.confidence_skip_thresholds) {
        s += "skip:" + std::string(mechanism_name(kv.first)) + "=" +
             fmt_double(kv.second) + "\n";
    }
    s += "cal_global=" + entry_digest(c.calibration.global) + "\n";
    for (const auto & kv : c.calibration.entries) {
        s += "cal:" + kv.first + "=" + entry_digest(kv.second) + "\n";
    }
    s += "producer=" + c.producer_id + "\n";
    s += "version=" + c.policy_version + "\n";
    return sha256_hex(s);
}

namespace {

const CalibrationEntry & lookup_entry(const Config & cfg,
                                      const TaskRequest & req) {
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

double mechanism_eu(const MechanismStats & s, const SelectionParams & p) {
    const double a = clamp01(s.answer_prob);
    const double b = clamp01(s.abstain_prob);
    const double c = clamp01(s.answer_correct_prob);
    const double g = clamp01(s.abstain_correct_prob);
    const double catch_p = clamp01(s.gate_catch_prob);
    const double e_acc = a * c + b * g;
    const double e_fp = a * (1.0 - c) * (1.0 - catch_p);
    // Abstain output terminates the task and incurs abstain cost; nodata cost
    // is retained in mean_cost and continues to the next mechanism.
    return e_acc - p.lambda_cost * s.mean_cost -
           p.false_pass_penalty * e_fp - p.abstain_cost * b;
}

double abstain_eu(const CalibrationEntry & e, const SelectionParams & p) {
    return clamp01(e.gold_abstain_prob) - p.abstain_cost;
}

struct Engine {
    const Config & config;
    const Callbacks & callbacks;
    const TaskRequest & request;
    Result & result;
    const CalibrationEntry & entry;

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

    // Returns true if callback result is a usable validated score. On hard
    // stop sets hard_stop=true (budget/tamper/independence violation).
    bool call_verifier(const std::string & verifier_id, Mechanism m,
                       uint32_t attempt, const std::string & answer,
                       GateCall & gc, double & score, bool & usable,
                       bool & hard_stop) {
        usable = false;
        hard_stop = false;
        score = 0.0;
        gc = GateCall{};
        gc.verifier_id = verifier_id;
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
        VerifyRequest vreq;
        vreq.task = request;
        vreq.mechanism = m;
        vreq.attempt = attempt;
        vreq.answer = answer;
        vreq.producer_id = config.producer_id;
        vreq.verifier_id = verifier_id;
        vreq.remaining_cost_units = remaining_cost();
        vreq.remaining_bytes = remaining_bytes();

        VerifyResult vr;
        const bool cb_ok = callbacks.verify(callbacks.user, vreq, vr);
        gc.invoked = true;
        result.verifier_calls += 1u;
        if (!cb_ok) {
            gc.status_token = "NODATA:verify-callback-failed";
            return false;
        }
        if (vr.verifier_id != verifier_id) {
            gc.status_token = "TAMPER:verifier-id-mismatch";
            hard_stop = true;
            return false;
        }
        if (vr.owner_id == config.producer_id || vr.owner_id.empty()) {
            gc.status_token = "TAMPER:producer-is-judge";
            hard_stop = true;
            return false;
        }
        if (vr.independence_rank > 3u ||
            vr.independence_rank < config.gate.min_independence_rank) {
            gc.status_token = "TAMPER:insufficient-independence";
            hard_stop = true;
            return false;
        }
        if (!finite(vr.score) || vr.score < 0.0 || vr.score > 1.0 ||
            !finite(vr.cost_units) || vr.cost_units < 0.0 ||
            vr.bytes > remaining_bytes() ||
            vr.cost_units > remaining_cost() + kEps) {
            gc.status_token = "RED:verifier-invalid-output";
            result.budget_exhausted = true;
            hard_stop = true;
            return false;
        }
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
            gc.status_token = vr.status_token.empty() ? "NODATA:verifier-abstain"
                                                      : vr.status_token;
            return false;
        }
        gc.status_token = vr.status_token.empty() ? "OK" : vr.status_token;
        score = vr.score;
        usable = true;
        return true;
    }

    bool invoke_mechanism(Mechanism m, uint32_t attempt, bool no_tool,
                          MechanismOutput & out, bool & hard_stop) {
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
        MechanismRequest mreq;
        mreq.task = request;
        mreq.mechanism = m;
        mreq.attempt = attempt;
        mreq.call_index = result.mechanism_calls;
        mreq.remaining_cost_units = remaining_cost();
        mreq.remaining_bytes = remaining_bytes();
        mreq.remaining_tool_calls = remaining_tool_calls();

        out = MechanismOutput{};
        const bool cb_ok =
            callbacks.mechanism(callbacks.user, mreq, out);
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
            step.outcome = OutcomeKind::NoData;
            step.status_token = "NODATA:mechanism-callback-failed";
            result.steps.push_back(step);
            out.kind = OutcomeKind::NoData;
            out.status_token = step.status_token;
            return true;
        }
        if (!outcome_kind_valid(out.kind)) {
            step.outcome = OutcomeKind::Red;
            step.status_token = "RED:invalid-outcome-kind";
            result.steps.push_back(step);
            out.kind = OutcomeKind::Red;
            out.status_token = step.status_token;
            return true;
        }
        if (!finite(out.confidence) || out.confidence < 0.0 ||
            out.confidence > 1.0) {
            step.outcome = OutcomeKind::Red;
            step.status_token = "RED:invalid-confidence";
            result.steps.push_back(step);
            out.kind = OutcomeKind::Red;
            out.status_token = step.status_token;
            return true;
        }
        if (!finite(out.cost_units) || out.cost_units < 0.0 ||
            out.bytes > remaining_bytes() ||
            out.cost_units > remaining_cost() + kEps ||
            out.tool_calls > remaining_tool_calls() ||
            out.tool_calls > config.budget.max_tool_calls) {
            step.outcome = OutcomeKind::Red;
            step.status_token = "RED:budget-violation";
            result.steps.push_back(step);
            result.budget_exhausted = true;
            hard_stop = true;
            out.kind = OutcomeKind::Red;
            out.status_token = step.status_token;
            return false;
        }
        if (out.kind == OutcomeKind::Answer && out.answer.empty()) {
            out.kind = OutcomeKind::NoData;
            out.status_token = "NODATA:empty-answer";
            step.outcome = OutcomeKind::NoData;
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
            st.outcome = OutcomeKind::Red;
            st.status_token = "RED:tool-use-forbidden";
            out.kind = OutcomeKind::Red;
            out.status_token = st.status_token;
            hard_stop = true;
            return false;
        }
        return true;
    }

    // Adaptive two-stage calibrated verification gate with optional deep
    // disagreement escalation. Returns true to accept the candidate answer.
    bool adaptive_gate(MechanismOutput & out, Step & step, bool & hard_stop) {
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
        const std::string pre_id = request_verifier_id(0);
        const bool pre_called = call_verifier(
            pre_id, step.mechanism, step.attempt, out.answer, gc_pre,
            pre_score, pre_usable, hard_stop);
        step.gate_calls.push_back(gc_pre);
        if (hard_stop) return false;
        if (!(pre_called && pre_usable)) {
            step.decision = "reject-pre-unusable";
            return false;
        }
        const bool pre_valid = true;

        GateFeatures f_pre =
            gate_features(step.mechanism, step.attempt, out.confidence,
                          pre_score, pre_valid, 0.0, false, 0.0, false);
        double p_pre = 0.5;
        if (!predict_correct(config.gate.pre_model, f_pre, p_pre)) {
            step.decision = "reject-pre-model-invalid";
            return false;
        }
        step.p_correct = p_pre;
        if (p_pre >= config.gate.pre_accept_prob) {
            step.decision = "accept-fast";
            return true;
        }
        if (p_pre <= config.gate.pre_reject_prob) {
            step.decision = "reject-fast";
            return false;
        }
        // Uncertain band (or prefilter abstained): escalate to independent
        // judge. Accept requires a usable independent judge score.
        GateCall gc_judge;
        double judge_score = 0.0;
        bool judge_usable = false;
        const bool judge_called = call_verifier(
            request_verifier_id(1), step.mechanism, step.attempt, out.answer,
            gc_judge, judge_score, judge_usable, hard_stop);
        step.gate_calls.push_back(gc_judge);
        if (hard_stop) return false;
        if (!(judge_called && judge_usable)) {
            step.decision = "reject-judge-unusable";
            return false;
        }
        GateFeatures f_full =
            gate_features(step.mechanism, step.attempt, out.confidence,
                          pre_score, pre_valid, judge_score, true, 0.0, false);
        double p_full = 0.5;
        if (!predict_correct(config.gate.full_model, f_full, p_full)) {
            step.decision = "reject-full-model-invalid";
            return false;
        }
        step.p_correct = p_full;
        bool deep_used = false;
        if (config.gate.use_deep_on_disagreement &&
            std::fabs(pre_score - judge_score) >=
                config.gate.deep_disagreement_margin) {
            GateCall gc_deep;
            double deep_score = 0.0;
            bool deep_usable = false;
            const bool deep_called = call_verifier(
                request_verifier_id(2), step.mechanism, step.attempt,
                out.answer, gc_deep, deep_score, deep_usable, hard_stop);
            step.gate_calls.push_back(gc_deep);
            if (hard_stop) return false;
            if (!(deep_called && deep_usable)) {
                step.decision = "reject-deep-unusable";
                return false;
            }
            GateFeatures f_deep = gate_features(
                step.mechanism, step.attempt, out.confidence, pre_score,
                pre_valid, judge_score, true, deep_score, true);
            double p_deep = 0.5;
            if (!predict_correct(config.gate.deep_model, f_deep, p_deep)) {
                step.decision = "reject-deep-model-invalid";
                return false;
            }
            step.p_correct = p_deep;
            deep_used = true;
        }
        if (step.p_correct >= config.gate.accept_prob) {
            step.decision = deep_used ? "accept-deep" : "accept-judge";
            return true;
        }
        step.decision = deep_used ? "reject-deep" : "reject-judge";
        return false;
    }

    // N4-style ablation: high-confidence skip, otherwise prefilter then judge.
    bool confidence_skip_gate(MechanismOutput & out, Step & step,
                              bool & hard_stop) {
        hard_stop = false;
        auto it = config.gate.confidence_skip_thresholds.find(step.mechanism);
        if (it != config.gate.confidence_skip_thresholds.end() &&
            out.confidence + kEps >= it->second) {
            step.decision = "accept-confidence-skip";
            return true;
        }
        step.gate_called = true;
        if (callbacks.verify == nullptr) {
            step.decision = "reject-no-verifier-callback";
            return false;
        }
        GateCall gc_pre;
        double pre_score = 0.0;
        bool pre_usable = false;
        const bool pre_called = call_verifier(
            request_verifier_id(0), step.mechanism, step.attempt, out.answer,
            gc_pre, pre_score, pre_usable, hard_stop);
        step.gate_calls.push_back(gc_pre);
        if (hard_stop) return false;
        if (!(pre_called && pre_usable &&
              pre_score >= config.gate.cascade_prefilter_threshold)) {
            step.decision = "reject-prefilter";
            return false;
        }
        GateCall gc_judge;
        double judge_score = 0.0;
        bool judge_usable = false;
        const bool judge_called = call_verifier(
            request_verifier_id(1), step.mechanism, step.attempt, out.answer,
            gc_judge, judge_score, judge_usable, hard_stop);
        step.gate_calls.push_back(gc_judge);
        if (hard_stop) return false;
        if (!(judge_called && judge_usable &&
              judge_score >= config.gate.cascade_judge_threshold)) {
            step.decision = "reject-judge";
            return false;
        }
        step.decision = "accept-cascade";
        return true;
    }

    // Producer self-grade control. Never marks independent judge gate passed
    // and uses only the producer-side score callback.
    bool self_grade_gate(MechanismOutput & out, Step & step, bool & hard_stop) {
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
        VerifyRequest vreq;
        vreq.task = request;
        vreq.mechanism = step.mechanism;
        vreq.attempt = step.attempt;
        vreq.answer = out.answer;
        vreq.producer_id = config.producer_id;
        vreq.verifier_id = "self.grade";
        vreq.remaining_cost_units = remaining_cost();
        vreq.remaining_bytes = remaining_bytes();
        SelfGradeResult gs;
        const bool ok = callbacks.self_grade(callbacks.user, vreq, gs);
        GateCall gc;
        gc.verifier_id = "self.grade";
        gc.invoked = true;
        gc.independent = false;
        gc.independence_rank = 0;
        result.verifier_calls += 1u;
        step.gate_calls.push_back(gc);
        if (!ok) {
            step.gate_calls.back().status_token = "NODATA:self-grade-callback-failed";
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

    // Verifier ids are stored in the gate config via fixed convention in
    // config_digest? We keep concrete ids as config fields in GateConfig would
    // be cleaner; instead derive stable ids here and let callbacks match them.
    std::string request_verifier_id(uint32_t stage) const {
        switch (stage) {
        case 0u: return "pre.verifier";
        case 1u: return "judge.verifier";
        default: return "deep.verifier";
        }
    }

    std::vector<std::pair<Mechanism, double>> selection_order() const {
        std::vector<std::pair<Mechanism, double>> out;
        for (uint32_t i = 0; i < kMechanismCount; ++i) {
            const Mechanism m = static_cast<Mechanism>(i);
            out.emplace_back(m, mechanism_eu(entry.mech[i], config.selection));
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

} // namespace

Result run_controller(const TaskRequest & request, const Config & config,
                      const Callbacks & callbacks) {
    return run_controller_with_config_digest(request, config,
                                             config_digest(config), callbacks);
}

Result run_controller_with_config_digest(const TaskRequest & request,
                                         const Config & config,
                                         const std::string & supplied_digest,
                                         const Callbacks & callbacks) {
    Result result;
    result.policy = config.policy;
    result.policy_name = policy_name(config.policy);
    result.task_id = request.task_id;
    result.family = request.family;
    result.config_digest = supplied_digest;

    auto seal = [&result]() {
        result.receipt_canonical = canonical_result_json(result);
        result.receipt_sha256 = sha256_hex(result.receipt_canonical);
    };

    std::string why;
    if (!validate_config(config, &why)) {
        result.status_token = "NODATA:invalid-config";
        result.reason = "NODATA:invalid-config:" + why;
        seal();
        return result;
    }
    if (callbacks.mechanism == nullptr) {
        result.status_token = "NODATA:mechanism-callback-missing";
        result.reason = result.status_token;
        seal();
        return result;
    }

    const CalibrationEntry & entry = lookup_entry(config, request);
    Engine eng{config, callbacks, request, result, entry};

    if ((result.policy == Policy::StaticFamilyTuned ||
         result.policy == Policy::AlwaysPassFamily ||
         result.policy == Policy::ConfidenceSkipCascade) &&
        config.static_abstain_prob_threshold <= 1.0 &&
        entry.gold_abstain_prob + 1.0e-12 >=
            config.static_abstain_prob_threshold) {
        eng.abstain("ABSTAIN:static-abstain-prior");
        seal();
        return result;
    }

    // ---- unverified baseline controls -------------------------------------
    if (result.policy == Policy::PlainSinglePass) {
        MechanismOutput out;
        bool hard_stop = false;
        if (!eng.invoke_mechanism(Mechanism::Direct, 0u, true, out,
                                  hard_stop)) {
            const std::string last = result.steps.empty()
                                         ? std::string()
                                         : result.steps.back().status_token;
            if (last.rfind("RED", 0) == 0)
                eng.abstain(last);
            else
                eng.abstain(result.budget_exhausted
                                ? "NODATA:budget-exhausted"
                                : "ABSTAIN:single-pass");
        } else if (out.kind == OutcomeKind::Answer) {
            result.steps.back().accepted = true;
            eng.accept(out.answer, "OK:single-pass-unverified");
        } else if (out.kind == OutcomeKind::Abstain) {
            result.steps.back().abstained = true;
            eng.abstain(out.status_token.empty() ? "ABSTAIN:mechanism"
                                                 : out.status_token);
        } else {
            const std::string last = result.steps.empty()
                                         ? std::string()
                                         : result.steps.back().status_token;
            if (last.rfind("RED", 0) == 0)
                eng.abstain(last);
            else
                eng.abstain("ABSTAIN:single-pass-no-answer");
        }
        seal();
        return result;
    }

    if (result.policy == Policy::BestSafeLoop) {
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
            MechanismOutput out;
            bool hard_stop = false;
            if (!eng.invoke_mechanism(Mechanism::Refine, round, true, out,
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
            if (out.kind == OutcomeKind::Answer && !out.answer.empty() &&
                out.confidence > best_conf) {
                best_conf = out.confidence;
                best_answer = out.answer;
                have_best = true;
            }
        }
        if (!result.steps.empty() &&
            (result.steps.back().status_token == "RED:budget-violation" ||
             result.steps.back().status_token == "RED:tool-use-forbidden")) {
            eng.abstain(result.steps.back().status_token);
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

    if (result.policy == Policy::BudgetMatchedNoTool) {
        std::string best_answer;
        double best_conf = -1.0;
        bool have_best = false;
        std::map<Mechanism, uint32_t> attempts;
        std::string violation;
        for (uint32_t i = 0; i < config.budget.max_mechanism_calls; ++i) {
            if (result.mechanism_calls >= config.budget.max_mechanism_calls ||
                eng.remaining_cost() <= kEps || eng.remaining_bytes() == 0u) {
                result.budget_exhausted = true;
                break;
            }
            const Mechanism m =
                config.no_tool_order[i % config.no_tool_order.size()];
            const uint32_t attempt = attempts[m]++;
            MechanismOutput out;
            bool hard_stop = false;
            if (!eng.invoke_mechanism(m, attempt, true, out, hard_stop)) {
                if (!result.steps.empty() &&
                    result.steps.back().status_token ==
                        "RED:tool-use-forbidden") {
                    violation = "RED:tool-use-forbidden";
                }
                if (hard_stop) break;
                continue;
            }
            if (result.steps.back().status_token == "RED:tool-use-forbidden") {
                violation = "RED:tool-use-forbidden";
                break;
            }
            if (out.kind == OutcomeKind::Answer && !out.answer.empty() &&
                out.confidence > best_conf) {
                best_conf = out.confidence;
                best_answer = out.answer;
                have_best = true;
            }
        }
        if (violation.empty() && !result.steps.empty() &&
            (result.steps.back().status_token == "RED:budget-violation" ||
             result.steps.back().status_token == "RED:tool-use-forbidden"))
            violation = result.steps.back().status_token;
        if (!violation.empty()) {
            eng.abstain(violation);
        } else if (have_best) {
            eng.accept(best_answer, "OK:budget-matched-unverified");
        } else {
            eng.abstain(result.budget_exhausted
                            ? "NODATA:budget-exhausted"
                            : "ABSTAIN:budget-matched-no-answer");
        }
        seal();
        return result;
    }

    // ---- ordered mechanism policies ---------------------------------------
    std::vector<Mechanism> order;
    bool is_static_family = false;
    bool is_utility_route = false;
    enum class GateMode { Adaptive, AlwaysPass, SelfGrade, ConfidenceSkip };
    GateMode gate_mode = GateMode::Adaptive;
    switch (result.policy) {
    case Policy::UtilityVerified:
        is_utility_route = true;
        gate_mode = GateMode::Adaptive;
        break;
    case Policy::StaticFamilyTuned: {
        is_static_family = true;
        gate_mode = GateMode::Adaptive;
        auto it = config.family_orders.find(request.family);
        order = (it != config.family_orders.end()) ? it->second
                                                   : config.static_order;
        break;
    }
    case Policy::StaticOrderTuned:
        order = config.static_order;
        gate_mode = GateMode::Adaptive;
        break;
    case Policy::AlwaysPassRoute:
        is_utility_route = true;
        gate_mode = GateMode::AlwaysPass;
        break;
    case Policy::AlwaysPassFamily: {
        is_static_family = true;
        gate_mode = GateMode::AlwaysPass;
        auto it = config.family_orders.find(request.family);
        order = (it != config.family_orders.end()) ? it->second
                                                   : config.static_order;
        break;
    }
    case Policy::SelfGraded:
        is_utility_route = true;
        gate_mode = GateMode::SelfGrade;
        break;
    case Policy::RandomSeeded: {
        order = config.random_pool.empty() ? config.static_order
                                           : config.random_pool;
        uint64_t state =
            config.seed ^ fnv1a64(request.task_id + "|" + request.family);
        for (size_t i = order.size(); i > 1u; --i) {
            const uint64_t r = splitmix64(state);
            const size_t j = static_cast<size_t>(r % i);
            std::swap(order[i - 1u], order[j]);
        }
        gate_mode = GateMode::Adaptive;
        break;
    }
    case Policy::ConfidenceSkipCascade:
        is_static_family = true;
        gate_mode = GateMode::ConfidenceSkip;
        {
            auto it = config.family_orders.find(request.family);
            order = (it != config.family_orders.end()) ? it->second
                                                       : config.static_order;
        }
        break;
    default:
        eng.abstain("NODATA:invalid-policy");
        seal();
        return result;
    }

    std::vector<std::pair<Mechanism, double>> ranked;
    if (is_utility_route) {
        ranked = eng.selection_order();
        order.clear();
        for (const auto & kv : ranked) order.push_back(kv.first);
    }
    (void)is_static_family;

    std::map<Mechanism, uint32_t> attempts;
    bool stopped_for_abstain = false;
    bool early_abstain = false;
    for (size_t oi = 0; oi < order.size(); ++oi) {
        const Mechanism m = order[oi];
        if (result.mechanism_calls >= config.budget.max_mechanism_calls ||
            eng.remaining_cost() <= kEps || eng.remaining_bytes() == 0u) {
            result.budget_exhausted = true;
            break;
        }
        if (is_utility_route && config.selection.allow_early_abstain &&
            !ranked.empty() && oi < ranked.size()) {
            const double eu_abstain = abstain_eu(entry, config.selection);
            if (ranked[oi].second <= eu_abstain + 1.0e-12) {
                early_abstain = true;
                break;
            }
        }
        const uint32_t attempt = attempts[m]++;
        MechanismOutput out;
        bool hard_stop = false;
        if (!eng.invoke_mechanism(m, attempt, false, out, hard_stop)) {
            if (hard_stop) break;
            continue;
        }
        if (result.steps.back().status_token == "RED:tool-use-forbidden") {
            break;
        }
        if (out.status_token == "NODATA:budget") {
            result.budget_exhausted = true;
            continue;
        }
        if (out.kind == OutcomeKind::Abstain) {
            result.steps.back().abstained = true;
            stopped_for_abstain = true;
            eng.abstain(out.status_token.empty() ? "ABSTAIN:mechanism"
                                                 : out.status_token);
            break;
        }
        if (out.kind != OutcomeKind::Answer) {
            continue;
        }
        Step & step = result.steps.back();
        bool gate_accept = false;
        if (gate_mode == GateMode::AlwaysPass) {
            step.decision = "accept-unverified";
            gate_accept = true;
        } else if (gate_mode == GateMode::SelfGrade) {
            gate_accept = eng.self_grade_gate(out, step, hard_stop);
        } else if (gate_mode == GateMode::ConfidenceSkip) {
            gate_accept = eng.confidence_skip_gate(out, step, hard_stop);
        } else {
            gate_accept = eng.adaptive_gate(out, step, hard_stop);
        }
        if (gate_accept) {
            step.accepted = true;
            std::string token;
            if (gate_mode == GateMode::AlwaysPass)
                token = "OK:always-pass-unverified";
            else if (gate_mode == GateMode::SelfGrade)
                token = "OK:self-graded";
            else if (gate_mode == GateMode::ConfidenceSkip)
                token = (step.decision == "accept-confidence-skip")
                            ? "OK:confidence-certified-skip"
                            : "OK:verified-judge";
            else if (step.decision == "accept-fast")
                token = "OK:verified-independent-prefilter";
            else if (step.decision == "accept-deep")
                token = "OK:verified-deep";
            else
                token = "OK:verified-judge";
            eng.accept(out.answer, token);
            break;
        }
        step.abstained = true;
        if (hard_stop) break;
    }

    if (!stopped_for_abstain && !result.accepted) {
        if (result.status_token == "NODATA:not-run") {
            if (early_abstain)
                eng.abstain("ABSTAIN:utility-below-abstain-value");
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
    s.reserve(1024u + result.steps.size() * 320u);
    s += "{";
    s += "\"schema_version\":" + std::to_string(result.schema_version);
    s += ",\"policy\":" + jstr(result.policy_name);
    s += ",\"task_id\":" + jstr(result.task_id);
    s += ",\"family\":" + jstr(result.family);
    s += ",\"accepted\":";
    s += result.accepted ? "true" : "false";
    s += ",\"abstained\":";
    s += result.abstained ? "true" : "false";
    s += ",\"answer\":" + jstr(result.answer);
    s += ",\"status_token\":" + jstr(result.status_token);
    s += ",\"reason\":" + jstr(result.reason);
    s += ",\"total_cost_units\":" + fmt_double(result.total_cost_units);
    s += ",\"total_bytes\":" + std::to_string(result.total_bytes);
    s += ",\"mechanism_calls\":" + std::to_string(result.mechanism_calls);
    s += ",\"tool_calls\":" + std::to_string(result.tool_calls);
    s += ",\"verifier_calls\":" + std::to_string(result.verifier_calls);
    s += ",\"loop_rounds\":" + std::to_string(result.loop_rounds);
    s += ",\"budget_exhausted\":";
    s += result.budget_exhausted ? "true" : "false";
    s += ",\"config_digest\":" + jstr(result.config_digest);
    s += ",\"steps\":[";
    for (size_t i = 0; i < result.steps.size(); ++i) {
        const Step & st = result.steps[i];
        if (i) s += ",";
        s += "{";
        s += "\"index\":" + std::to_string(st.index);
        s += ",\"mechanism\":" + jstr(mechanism_name(st.mechanism));
        s += ",\"attempt\":" + std::to_string(st.attempt);
        s += ",\"invoked\":";
        s += st.invoked ? "true" : "false";
        s += ",\"outcome\":" + jstr(outcome_kind_name(st.outcome));
        s += ",\"status_token\":" + jstr(st.status_token);
        s += ",\"answer\":" + jstr(st.answer);
        s += ",\"confidence\":" + fmt_double(st.confidence);
        s += ",\"cost_units\":" + fmt_double(st.cost_units);
        s += ",\"bytes\":" + std::to_string(st.bytes);
        s += ",\"tool_calls\":" + std::to_string(st.tool_calls);
        s += ",\"gate_called\":";
        s += st.gate_called ? "true" : "false";
        s += ",\"accepted\":";
        s += st.accepted ? "true" : "false";
        s += ",\"abstained\":";
        s += st.abstained ? "true" : "false";
        s += ",\"p_correct\":" + fmt_double(st.p_correct);
        s += ",\"decision\":" + jstr(st.decision);
        s += ",\"gate_calls\":[";
        for (size_t j = 0; j < st.gate_calls.size(); ++j) {
            const GateCall & g = st.gate_calls[j];
            if (j) s += ",";
            s += "{";
            s += "\"verifier_id\":" + jstr(g.verifier_id);
            s += ",\"status_token\":" + jstr(g.status_token);
            s += ",\"invoked\":";
            s += g.invoked ? "true" : "false";
            s += ",\"independent\":";
            s += g.independent ? "true" : "false";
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
    return true;
}

} // namespace cognitive_control_phase2
} // namespace cyber_llama
