// Clean-room deterministic cognitive control plane prototype (N4).
// Classical CPU scalar control logic only; see header for scope/claims.

#include "cyber_llama/cognitive_control_plane.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <set>
#include <string>
#include <utility>

namespace cyber_llama {
namespace cognitive_control {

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

std::string jstr(const std::string & s) {
    return "\"" + json_escape(s) + "\"";
}

bool mechanism_list_valid(const std::vector<Mechanism> & list,
                          bool require_nonempty, const char * field,
                          std::string * why) {
    if (require_nonempty && list.empty()) {
        if (why) *why = std::string("empty-") + field;
        return false;
    }
    for (Mechanism m : list) {
        if (!mechanism_valid(m)) {
            if (why) *why = std::string("invalid-") + field;
            return false;
        }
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

std::string signals_digest(const std::vector<HaltCalibrationSample> & samples) {
    std::string s = "halt-calibration-v1\n";
    for (const HaltCalibrationSample & c : samples) {
        s += fmt_double(c.signals.entropy) + "," +
             fmt_double(c.signals.margin) + "," +
             fmt_double(c.signals.flatness) + "," +
             fmt_double(c.signals.residual) + "," +
             fmt_double(c.signals.verifier) + "," +
             (c.signals.verifier_present ? "1" : "0") + "," +
             (c.correct ? "1" : "0") + "\n";
    }
    return sha256_hex(s);
}

} // namespace

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "synthetic classical-CPU deterministic controller prototype; not a "
           "live-model accuracy claim; no production server/model path; no "
           "quantum or physical speedup claimed";
}

std::string sha256_hex(const std::string & bytes) {
    return verifier_cascade::sha256_hex(bytes);
}

const char * policy_name(Policy policy) noexcept {
    switch (policy) {
    case Policy::AdaptiveVerifierGated: return "adaptive_verifier_gated";
    case Policy::PlainSinglePass: return "plain_single_pass";
    case Policy::BestSafeLoop: return "best_safe_loop";
    case Policy::StaticPolicy: return "static_policy";
    case Policy::RandomSeeded: return "random_seeded";
    case Policy::AlwaysPass: return "always_pass";
    case Policy::SelfGradedVerifier: return "self_graded_verifier";
    case Policy::BudgetMatchedNoToolNoVerifier:
        return "budget_matched_no_tool_no_verifier";
    default: return "unknown";
    }
}

bool policy_valid(Policy policy) noexcept {
    return static_cast<int32_t>(policy) >= 0 &&
           static_cast<int32_t>(policy) <=
               static_cast<int32_t>(Policy::BudgetMatchedNoToolNoVerifier);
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

const char * outcome_kind_name(OutcomeKind kind) noexcept {
    switch (kind) {
    case OutcomeKind::Answer: return "answer";
    case OutcomeKind::Abstain: return "abstain";
    case OutcomeKind::NoData: return "nodata";
    case OutcomeKind::Red: return "red";
    default: return "unknown";
    }
}

bool outcome_kind_valid(OutcomeKind kind) noexcept {
    switch (kind) {
    case OutcomeKind::Answer:
    case OutcomeKind::Abstain:
    case OutcomeKind::NoData:
    case OutcomeKind::Red:
        return true;
    default:
        return false;
    }
}

Config default_config() {
    Config c;
    c.policy = Policy::AdaptiveVerifierGated;
    c.adaptive_order = {Mechanism::Direct, Mechanism::AcquireEvidence,
                        Mechanism::SymbolicDeduce, Mechanism::Consensus,
                        Mechanism::Refine};
    c.no_tool_order = {Mechanism::Direct, Mechanism::Consensus,
                       Mechanism::Refine};
    return c;
}

bool validate_config(const Config & config, std::string * why) noexcept {
    auto fail = [&](const char * token) {
        if (why) *why = token;
        return false;
    };
    if (!policy_valid(config.policy)) return fail("invalid-policy");
    if (!finite(config.budget.max_cost_units) ||
        !(config.budget.max_cost_units > 0.0)) return fail("invalid-max-cost");
    if (config.budget.max_bytes == 0u) return fail("invalid-max-bytes");
    if (config.budget.max_verifier_calls == 0u)
        return fail("invalid-max-verifier-calls");
    if (config.budget.max_mechanism_calls == 0u)
        return fail("invalid-max-mechanism-calls");
    if (config.budget.max_loop_rounds == 0u)
        return fail("invalid-max-loop-rounds");
    if (!finite(config.self_grade_threshold) ||
        config.self_grade_threshold < 0.0 ||
        config.self_grade_threshold > 1.0)
        return fail("invalid-self-grade-threshold");
    if (config.producer_id.empty()) return fail("invalid-producer-id");
    if (config.policy_version.empty()) return fail("invalid-policy-version");

    // Validate every supplied order even if the current policy does not use
    // it, so a malformed policy switch is caught fail-closed.
    if (!mechanism_list_valid(config.adaptive_order, false, "adaptive-order",
                              why))
        return false;
    for (const auto & kv : config.family_orders) {
        if (kv.first.empty()) return fail("invalid-family-key");
        if (!mechanism_list_valid(kv.second, true, "family-order", why))
            return false;
    }
    if (!mechanism_list_valid(config.static_order, false, "static-order", why))
        return false;
    if (!mechanism_list_valid(config.no_tool_order, false, "no-tool-order",
                              why))
        return false;
    if (!mechanism_list_valid(config.random_pool, false, "random-pool", why))
        return false;
    for (const auto & kv : config.verify_skip_thresholds) {
        if (!mechanism_valid(kv.first)) return fail("invalid-skip-mechanism");
        if (!finite(kv.second) || kv.second < 0.0 || kv.second > 1.0)
            return fail("invalid-skip-threshold");
    }

    switch (config.policy) {
    case Policy::AdaptiveVerifierGated:
    case Policy::AlwaysPass:
    case Policy::SelfGradedVerifier:
        if (config.adaptive_order.empty() && config.family_orders.empty())
            return fail("empty-adaptive-order");
        break;
    case Policy::StaticPolicy:
        if (config.static_order.empty()) return fail("empty-static-order");
        break;
    case Policy::RandomSeeded:
        if (config.random_pool.empty() && config.adaptive_order.empty())
            return fail("empty-random-pool");
        break;
    case Policy::BudgetMatchedNoToolNoVerifier:
        if (config.no_tool_order.empty()) return fail("empty-no-tool-order");
        break;
    case Policy::PlainSinglePass:
    case Policy::BestSafeLoop:
        break;
    default:
        return fail("invalid-policy");
    }

    if (config.use_adaptive_halt) {
        if (!adaptive_halt::config_valid(config.halt_config))
            return fail("invalid-halt-config");
        if (config.halt_config.max_hops < config.budget.max_mechanism_calls)
            return fail("halt-max-hops-below-budget");
    }
    return true;
}

std::string config_digest(const Config & config) {
    std::string s = "cognitive-control-config-v1\n";
    s += std::string("policy=") + policy_name(config.policy) + "\n";
    s += "budget=" + fmt_double(config.budget.max_cost_units) + "," +
         std::to_string(config.budget.max_bytes) + "," +
         std::to_string(config.budget.max_tool_calls) + "," +
         std::to_string(config.budget.max_verifier_calls) + "," +
         std::to_string(config.budget.max_mechanism_calls) + "," +
         std::to_string(config.budget.max_loop_rounds) + "\n";
    s += "seed=" + std::to_string(config.seed) + "\n";
    auto add_order = [&](const char * name,
                         const std::vector<Mechanism> & order) {
        s += name;
        s += "=";
        for (size_t i = 0; i < order.size(); ++i) {
            if (i) s += ",";
            s += mechanism_name(order[i]);
        }
        s += "\n";
    };
    add_order("adaptive", config.adaptive_order);
    for (const auto & kv : config.family_orders) {
        s += "family:" + kv.first + "=";
        for (size_t i = 0; i < kv.second.size(); ++i) {
            if (i) s += ",";
            s += mechanism_name(kv.second[i]);
        }
        s += "\n";
    }
    add_order("static", config.static_order);
    add_order("no_tool", config.no_tool_order);
    add_order("random_pool", config.random_pool);
    for (const auto & kv : config.verify_skip_thresholds) {
        s += "skip:";
        s += mechanism_name(kv.first);
        s += "=";
        s += fmt_double(kv.second);
        s += "\n";
    }
    s += std::string("use_halt=") +
         (config.use_adaptive_halt ? "1" : "0") + "\n";
    if (config.use_adaptive_halt) {
        s += "halt_config_sha256=" +
             adaptive_halt::config_sha256(config.halt_config) + "\n";
    }
    s += "halt_calibration=" + signals_digest(config.halt_calibration) + "\n";
    s += "self_grade_threshold=" + fmt_double(config.self_grade_threshold) +
         "\n";
    s += "producer_id=" + config.producer_id + "\n";
    s += "policy_version=" + config.policy_version + "\n";
    return sha256_hex(s);
}

namespace {

struct GateEngine {
    const Config & config;
    const Callbacks & callbacks;
    const TaskRequest & request;
    Result & result;
    adaptive_halt::AdaptiveHaltController * halt = nullptr;
    bool halt_calibrated = false;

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

    void accept(const MechanismOutput & out, const std::string & token) {
        result.accepted = true;
        result.abstained = false;
        result.answer = out.answer;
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

    // Validates and accounts one mechanism callback. Returns false on a hard
    // budget stop (step already recorded when possible). out.kind/out fields
    // remain valid on true.
    bool invoke_mechanism(Mechanism m, uint32_t attempt, bool no_tool_required,
                          MechanismOutput & out, bool & hard_stop) {
        hard_stop = false;
        if (!callbacks.mechanism) {
            result.budget_exhausted = false;
            hard_stop = true;
            abstain("NODATA:mechanism-callback-missing");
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
        mreq.task_id = request.task_id;
        mreq.family_hint = request.family_hint;
        mreq.question = request.question;
        mreq.difficulty = request.difficulty;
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
        step.confidence = out.confidence;

        const uint32_t mech_call_index = result.mechanism_calls;
        result.mechanism_calls += 1u;
        (void)mech_call_index;

        if (!cb_ok) {
            out.kind = OutcomeKind::NoData;
            out.status_token = "NODATA:mechanism-callback-failed";
            step.outcome = OutcomeKind::NoData;
            step.status_token = out.status_token;
            step.cost_units = 0.0;
            step.bytes = 0u;
            step.tool_calls = 0u;
            result.steps.push_back(step);
            return true; // callback failed typed; not a hard stop
        }
        if (!outcome_kind_valid(out.kind)) {
            out.kind = OutcomeKind::Red;
            out.status_token = "RED:invalid-outcome-kind";
            step.outcome = OutcomeKind::Red;
            step.status_token = out.status_token;
            result.steps.push_back(step);
            return true;
        }
        if (!finite(out.confidence) || out.confidence < 0.0 ||
            out.confidence > 1.0) {
            out.kind = OutcomeKind::Red;
            out.status_token = "RED:invalid-confidence";
            step.outcome = OutcomeKind::Red;
            step.status_token = out.status_token;
            result.steps.push_back(step);
            return true;
        }
        if (!finite(out.cost_units) || out.cost_units < 0.0 ||
            out.bytes > remaining_bytes() ||
            out.cost_units > remaining_cost() + kEps ||
            out.tool_calls > remaining_tool_calls()) {
            out.kind = OutcomeKind::Red;
            out.status_token = "RED:budget-violation";
            step.outcome = OutcomeKind::Red;
            step.status_token = "RED:budget-violation";
            result.steps.push_back(step);
            result.budget_exhausted = true;
            hard_stop = true;
            return false;
        }
        if (out.kind == OutcomeKind::Answer && out.answer.empty()) {
            out.kind = OutcomeKind::NoData;
            out.status_token = "NODATA:empty-answer";
            step.outcome = OutcomeKind::NoData;
            step.status_token = out.status_token;
        }
        if (no_tool_required && (out.tool_used || out.tool_calls > 0u)) {
            out.kind = OutcomeKind::Red;
            out.status_token = "RED:tool-use-forbidden";
            step.outcome = OutcomeKind::Red;
            step.status_token = "RED:tool-use-forbidden";
            step.cost_units = out.cost_units;
            step.bytes = out.bytes;
            step.tool_calls = out.tool_calls;
            result.total_cost_units += out.cost_units;
            result.total_bytes += out.bytes;
            result.tool_calls += out.tool_calls;
            result.steps.push_back(step);
            hard_stop = true;
            return false;
        }
        step.cost_units = out.cost_units;
        step.bytes = out.bytes;
        step.tool_calls = out.tool_calls;
        result.total_cost_units += out.cost_units;
        result.total_bytes += out.bytes;
        result.tool_calls += out.tool_calls;
        result.steps.push_back(step);
        return true;
    }

    adaptive_halt::Signals build_signals(const MechanismOutput & out,
                                        double judge_score) const {
        adaptive_halt::Signals s;
        if (out.has_signals) {
            s = out.signals;
        } else {
            const double conf = clamp01(out.confidence);
            s.entropy = 1.0 - conf;
            s.margin = conf;
            s.flatness = 1.0 - conf;
            s.residual = 0.0;
            s.verifier = conf;
            s.verifier_present = true;
        }
        double v = judge_score;
        if (!finite(v) || v < 0.0 || v > 1.0) v = clamp01(out.confidence);
        s.verifier = v;
        s.verifier_present = true;
        return s;
    }

    bool cascade_gate(MechanismOutput & out, Step & step, bool & hard_stop) {
        hard_stop = false;
        step.gate_kind = "cascade";
        if (!callbacks.verify) {
            step.gate_status = "NODATA:verify-callback-missing";
            return false;
        }
        if (result.verifier_calls >= config.budget.max_verifier_calls) {
            result.budget_exhausted = true;
            hard_stop = true;
            step.gate_status = "NODATA:verifier-budget-exhausted";
            return false;
        }
        step.gate_called = true;
        VerifyRequest vreq;
        vreq.task_id = request.task_id;
        vreq.family_hint = request.family_hint;
        vreq.difficulty = request.difficulty;
        vreq.question = request.question;
        vreq.mechanism = step.mechanism;
        vreq.attempt = step.attempt;
        vreq.answer = out.answer;
        vreq.producer_id = config.producer_id;
        vreq.remaining_cost_units = remaining_cost();
        vreq.remaining_bytes = remaining_bytes();

        VerifyResult vr;
        const bool verify_ok = callbacks.verify(callbacks.user, vreq, vr);
        result.verifier_calls += 1u;
        if (!verify_ok) {
            step.gate_status = "NODATA:verify-callback-failed";
            return false;
        }
        if (vr.bytes > remaining_bytes()) {
            result.budget_exhausted = true;
            hard_stop = true;
            step.gate_status = "RED:verifier-bytes-over-budget";
            return false;
        }
        // Estimate active verifier cost before invoking the cascade so an
        // unaffordable verification never consumes budget.
        double est_cost = 0.0;
        bool est_ok = true;
        std::set<std::string> active;
        for (const std::string & id : vr.policy.prefilter_ids) active.insert(id);
        if (!vr.policy.judge_id.empty()) active.insert(vr.policy.judge_id);
        for (const std::string & id : active) {
            bool found = false;
            for (const auto & d : vr.descriptors) {
                if (d.id == id && finite(d.cost) && d.cost >= 0.0) {
                    est_cost += d.cost;
                    found = true;
                    break;
                }
            }
            if (!found) est_ok = false;
        }
        if (est_ok && est_cost > remaining_cost() + kEps) {
            result.budget_exhausted = true;
            hard_stop = true;
            step.gate_status = "NODATA:verifier-budget-precheck";
            return false;
        }
        verifier_cascade::Candidate cand;
        cand.producer_id = config.producer_id;
        cand.artifact_id = request.task_id + ":" +
                           mechanism_name(step.mechanism) + ":" +
                           std::to_string(step.attempt);
        cand.content = out.answer;

        const verifier_cascade::DecisionReceipt rec =
            verifier_cascade::evaluate_cascade(vr.descriptors, vr.policy, cand,
                                               vr.observations);
        step.gate_status = std::string(verifier_cascade::status_name(rec.status)) +
                           ":" + rec.reason;
        step.verified_ok = rec.status == verifier_cascade::Status::Ok;
        step.independent_judge_gate_passed = rec.independent_judge_gate_passed;
        step.cascade_receipt_sha256 = rec.receipt_sha256.empty()
                                          ? verifier_cascade::receipt_sha256(rec)
                                          : rec.receipt_sha256;
        const double actual_cost = rec.total_cost;
        if (!finite(actual_cost) || actual_cost < 0.0 ||
            actual_cost > remaining_cost() + kEps) {
            result.budget_exhausted = true;
            hard_stop = true;
            step.gate_status += "|NODATA:actual-cost-over-budget";
            return false;
        }
        result.total_cost_units += actual_cost;
        result.total_bytes += vr.bytes;
        step.gate_cost_units += actual_cost;
        step.gate_bytes += vr.bytes;

        if (rec.status != verifier_cascade::Status::Ok ||
            !rec.independent_judge_gate_passed) {
            return false;
        }
        if (!config.use_adaptive_halt) return true;
        if (halt == nullptr || !halt_calibrated) {
            step.gate_status += "|NODATA:halt-uncalibrated";
            return false;
        }
        double judge_score = -1.0;
        for (const auto & v : rec.verifiers) {
            if (v.verifier_id == rec.judge_id && v.invoked &&
                finite(v.score) && v.score >= 0.0 && v.score <= 1.0) {
                judge_score = v.score;
                break;
            }
        }
        const adaptive_halt::Signals sig = build_signals(out, judge_score);
        if (adaptive_halt::validate_signals(sig) != adaptive_halt::Status::Ok) {
            step.gate_status += "|NODATA:halt-signal-invalid";
            return false;
        }
        const uint32_t hop = result.mechanism_calls;
        const adaptive_halt::Decision dec = halt->decide(sig, hop);
        step.gate_kind = "cascade+halt";
        step.gate_status += "|" + dec.reason;
        return dec.status == adaptive_halt::Status::Ok && dec.accepted &&
               dec.halted;
    }

    bool self_grade_gate(MechanismOutput & out, Step & step, bool & hard_stop) {
        hard_stop = false;
        step.gate_kind = "self_grade";
        step.independent_judge_gate_passed = false;
        if (!callbacks.self_grade) {
            step.gate_status = "NODATA:self-grade-callback-missing";
            return false;
        }
        if (result.verifier_calls >= config.budget.max_verifier_calls) {
            result.budget_exhausted = true;
            hard_stop = true;
            step.gate_status = "NODATA:self-grade-budget-exhausted";
            return false;
        }
        step.gate_called = true;
        VerifyRequest vreq;
        vreq.task_id = request.task_id;
        vreq.family_hint = request.family_hint;
        vreq.difficulty = request.difficulty;
        vreq.question = request.question;
        vreq.mechanism = step.mechanism;
        vreq.attempt = step.attempt;
        vreq.answer = out.answer;
        vreq.producer_id = config.producer_id;
        vreq.remaining_cost_units = remaining_cost();
        vreq.remaining_bytes = remaining_bytes();

        SelfGradeResult gs;
        const bool sg_ok = callbacks.self_grade(callbacks.user, vreq, gs);
        result.verifier_calls += 1u;
        if (!sg_ok) {
            step.gate_status = "NODATA:self-grade-callback-failed";
            return false;
        }
        if (!finite(gs.score) || gs.score < 0.0 || gs.score > 1.0 ||
            !finite(gs.cost_units) || gs.cost_units < 0.0 ||
            gs.bytes > remaining_bytes() ||
            gs.cost_units > remaining_cost() + kEps) {
            result.budget_exhausted = true;
            hard_stop = true;
            step.gate_status = "RED:self-grade-invalid-output";
            return false;
        }
        result.total_cost_units += gs.cost_units;
        result.total_bytes += gs.bytes;
        step.gate_cost_units += gs.cost_units;
        step.gate_bytes += gs.bytes;
        step.gate_status = std::string(gs.ok ? "OK" : "NODATA") + ":" +
                          (gs.reason.empty() ? "self-grade" : gs.reason);
        return gs.ok && gs.score >= config.self_grade_threshold;
    }
};

} // namespace

Result run_controller(const TaskRequest & request, const Config & config,
                      const Callbacks & callbacks) {
    Result result;
    result.policy = config.policy;
    result.policy_name = policy_name(config.policy);
    result.task_id = request.task_id;
    result.family_hint = request.family_hint;
    result.config_digest = config_digest(config);
    result.halt_gate_enabled = config.use_adaptive_halt;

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
    if (!callbacks.mechanism) {
        result.status_token = "NODATA:mechanism-callback-missing";
        result.reason = result.status_token;
        seal();
        return result;
    }

    adaptive_halt::AdaptiveHaltController halt_ctrl(config.halt_config);
    bool halt_calibrated = false;
    if (config.use_adaptive_halt) {
        bool cal_ok = true;
        for (const HaltCalibrationSample & s : config.halt_calibration) {
            if (halt_ctrl.observe_calibration(s.signals, s.correct) !=
                adaptive_halt::CalibrationStatus::Ok) {
                cal_ok = false;
            }
        }
        if (cal_ok) {
            const adaptive_halt::CalibrationSnapshot snap = halt_ctrl.snapshot();
            halt_calibrated = snap.threshold_valid && !snap.e_breached;
        }
    }
    result.halt_gate_calibrated = halt_calibrated;

    GateEngine eng{config, callbacks, request, result,
                   config.use_adaptive_halt ? &halt_ctrl : nullptr,
                   halt_calibrated};

    auto pick_adaptive_order = [&]() -> std::vector<Mechanism> {
        auto it = config.family_orders.find(request.family_hint);
        if (it != config.family_orders.end()) return it->second;
        return config.adaptive_order;
    };

    if (result.policy == Policy::PlainSinglePass) {
        MechanismOutput out;
        bool hard_stop = false;
        if (!eng.invoke_mechanism(Mechanism::Direct, 0u, true, out,
                                  hard_stop)) {
            if (hard_stop && result.status_token == "NODATA:not-run") {
                eng.abstain(result.budget_exhausted
                                ? "NODATA:budget-exhausted"
                                : "ABSTAIN:single-pass-no-answer");
            }
        } else if (out.kind == OutcomeKind::Answer) {
            eng.accept(out, "OK:single-pass-unverified");
        } else if (out.kind == OutcomeKind::Abstain) {
            eng.abstain(out.status_token.empty() ? "ABSTAIN:mechanism"
                                                 : out.status_token);
        } else {
            eng.abstain(out.status_token.empty()
                            ? "ABSTAIN:single-pass-no-answer"
                            : out.status_token);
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
            if (result.mechanism_calls >=
                    config.budget.max_mechanism_calls ||
                eng.remaining_cost() <= kEps ||
                eng.remaining_bytes() == 0u) {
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
            if (out.status_token == "NODATA:budget") {
                result.budget_exhausted = true;
                break;
            }
        }
        bool violation = false;
        if (!result.steps.empty() &&
            (result.steps.back().status_token == "RED:budget-violation" ||
             result.steps.back().status_token == "RED:tool-use-forbidden")) {
            violation = true;
        }
        if (violation) {
            eng.abstain(result.steps.back().status_token);
        } else if (have_best) {
            result.accepted = true;
            result.abstained = false;
            result.answer = best_answer;
            result.status_token = "OK:best-safe-loop-unverified";
            result.reason = result.status_token;
        } else {
            eng.abstain(result.budget_exhausted
                            ? "NODATA:budget-exhausted"
                            : "ABSTAIN:best-safe-loop-no-answer");
        }
        seal();
        return result;
    }

    if (result.policy == Policy::BudgetMatchedNoToolNoVerifier) {
        std::string best_answer;
        double best_conf = -1.0;
        bool have_best = false;
        std::map<Mechanism, uint32_t> attempts;
        std::string violation;
        for (uint32_t i = 0; i < config.budget.max_mechanism_calls; ++i) {
            if (result.mechanism_calls >=
                    config.budget.max_mechanism_calls ||
                eng.remaining_cost() <= kEps ||
                eng.remaining_bytes() == 0u) {
                result.budget_exhausted = true;
                break;
            }
            const Mechanism m =
                config.no_tool_order[i % config.no_tool_order.size()];
            const uint32_t attempt = attempts[m]++;
            MechanismOutput out;
            bool hard_stop = false;
            if (!eng.invoke_mechanism(m, attempt, true, out, hard_stop)) {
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
            if (out.status_token == "NODATA:budget") {
                result.budget_exhausted = true;
                break;
            }
        }
        if (violation.empty() && !result.steps.empty() &&
            (result.steps.back().status_token == "RED:budget-violation" ||
             result.steps.back().status_token == "RED:tool-use-forbidden")) {
            violation = result.steps.back().status_token;
        }
        if (!violation.empty()) {
            eng.abstain(violation);
        } else if (have_best) {
            result.accepted = true;
            result.abstained = false;
            result.answer = best_answer;
            result.status_token = "OK:budget-matched-unverified";
            result.reason = result.status_token;
        } else {
            eng.abstain(result.budget_exhausted
                            ? "NODATA:budget-exhausted"
                            : "ABSTAIN:budget-matched-no-answer");
        }
        seal();
        return result;
    }

    // Remaining policies are ordered mechanism loops with a gate.
    std::vector<Mechanism> order;
    bool no_tool_required = false;
    enum class GateMode { Cascade, AlwaysPass, SelfGrade };
    GateMode gate_mode = GateMode::Cascade;

    switch (result.policy) {
    case Policy::AdaptiveVerifierGated:
        order = pick_adaptive_order();
        gate_mode = GateMode::Cascade;
        break;
    case Policy::StaticPolicy:
        order = config.static_order;
        gate_mode = GateMode::Cascade;
        break;
    case Policy::RandomSeeded: {
        order = config.random_pool.empty() ? config.adaptive_order
                                           : config.random_pool;
        uint64_t state = config.seed ^
                         fnv1a64(request.task_id + "|" + request.family_hint);
        for (size_t i = order.size(); i > 1u; --i) {
            const uint64_t r = splitmix64(state);
            const size_t j = static_cast<size_t>(r % i);
            std::swap(order[i - 1u], order[j]);
        }
        gate_mode = GateMode::Cascade;
        break;
    }
    case Policy::AlwaysPass:
        order = pick_adaptive_order();
        gate_mode = GateMode::AlwaysPass;
        no_tool_required = false;
        break;
    case Policy::SelfGradedVerifier:
        order = pick_adaptive_order();
        gate_mode = GateMode::SelfGrade;
        break;
    default:
        eng.abstain("NODATA:invalid-policy");
        seal();
        return result;
    }

    std::map<Mechanism, uint32_t> attempts;
    bool stopped_for_abstain = false;
    for (Mechanism m : order) {
        if (result.mechanism_calls >= config.budget.max_mechanism_calls) {
            result.budget_exhausted = true;
            break;
        }
        if (eng.remaining_cost() <= kEps || eng.remaining_bytes() == 0u) {
            result.budget_exhausted = true;
            break;
        }
        const uint32_t attempt = attempts[m]++;
        MechanismOutput out;
        bool hard_stop = false;
        if (!eng.invoke_mechanism(m, attempt, no_tool_required, out,
                                  hard_stop)) {
            if (hard_stop) break;
            continue;
        }
        if (out.status_token == "NODATA:budget") {
            result.budget_exhausted = true;
            continue;
        }
        if (out.kind == OutcomeKind::Abstain) {
            result.steps.back().abstained = true;
            eng.abstain(out.status_token.empty() ? "ABSTAIN:mechanism"
                                                 : out.status_token);
            stopped_for_abstain = true;
            break;
        }
        if (out.kind != OutcomeKind::Answer) continue;

        Step & step = result.steps.back();
        bool gate_accept = false;
        bool confidence_skip = false;
        if (gate_mode == GateMode::Cascade) {
            const auto it = config.verify_skip_thresholds.find(m);
            if (it != config.verify_skip_thresholds.end() &&
                out.confidence + 1.0e-12 >= it->second) {
                confidence_skip = true;
            }
        }
        if (gate_mode == GateMode::AlwaysPass) {
            step.gate_kind = "none";
            gate_accept = true;
        } else if (confidence_skip) {
            step.gate_kind = "confidence_skip";
            step.gate_status = "OK:confidence-certified-skip";
            gate_accept = true;
        } else if (gate_mode == GateMode::SelfGrade) {
            gate_accept = eng.self_grade_gate(out, step, hard_stop);
        } else {
            gate_accept = eng.cascade_gate(out, step, hard_stop);
        }
        if (gate_accept) {
            step.accepted = true;
            eng.accept(out, confidence_skip
                                ? "OK:confidence-certified-skip"
                                : (gate_mode == GateMode::Cascade
                                       ? (config.use_adaptive_halt &&
                                                  step.gate_kind ==
                                                      "cascade+halt"
                                              ? "OK:verified-judge-halted"
                                              : "OK:verified-judge")
                                       : (gate_mode == GateMode::SelfGrade
                                              ? "OK:self-graded"
                                              : "OK:always-pass-unverified")));
            break;
        }
        step.abstained = true;
        if (hard_stop) break;
    }

    if (!stopped_for_abstain && !result.accepted) {
        if (result.status_token == "NODATA:not-run") {
            eng.abstain(result.budget_exhausted
                            ? "NODATA:budget-exhausted"
                            : "ABSTAIN:no-verified-answer");
        }
    }
    seal();
    return result;
}

std::string canonical_result_json(const Result & result) {
    std::string s;
    s.reserve(1024u + result.steps.size() * 256u);
    s += "{";
    s += "\"schema_version\":" + std::to_string(result.schema_version);
    s += ",\"policy\":" + jstr(result.policy_name);
    s += ",\"task_id\":" + jstr(result.task_id);
    s += ",\"family_hint\":" + jstr(result.family_hint);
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
    s += ",\"halt_gate_enabled\":";
    s += result.halt_gate_enabled ? "true" : "false";
    s += ",\"halt_gate_calibrated\":";
    s += result.halt_gate_calibrated ? "true" : "false";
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
        s += ",\"confidence\":" + fmt_double(st.confidence);
        s += ",\"gate_called\":";
        s += st.gate_called ? "true" : "false";
        s += ",\"gate_kind\":" + jstr(st.gate_kind);
        s += ",\"gate_status\":" + jstr(st.gate_status);
        s += ",\"verified_ok\":";
        s += st.verified_ok ? "true" : "false";
        s += ",\"independent_judge_gate_passed\":";
        s += st.independent_judge_gate_passed ? "true" : "false";
        s += ",\"accepted\":";
        s += st.accepted ? "true" : "false";
        s += ",\"abstained\":";
        s += st.abstained ? "true" : "false";
        s += ",\"cost_units\":" + fmt_double(st.cost_units);
        s += ",\"bytes\":" + std::to_string(st.bytes);
        s += ",\"tool_calls\":" + std::to_string(st.tool_calls);
        s += ",\"gate_cost_units\":" + fmt_double(st.gate_cost_units);
        s += ",\"gate_bytes\":" + std::to_string(st.gate_bytes);
        s += ",\"cascade_receipt_sha256\":" +
             jstr(st.cascade_receipt_sha256);
        s += "}";
    }
    s += "]";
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
    uint32_t gates = 0;
    uint32_t invoked = 0;
    for (const Step & st : result.steps) {
        if (st.invoked) invoked += 1u;
        cost += st.cost_units + st.gate_cost_units;
        bytes += st.bytes + st.gate_bytes;
        tools += st.tool_calls;
        if (st.gate_called) gates += 1u;
    }
    if (std::fabs(cost - result.total_cost_units) > 1.0e-9)
        return fail("cost-accounting-mismatch");
    if (bytes != result.total_bytes) return fail("byte-accounting-mismatch");
    if (tools != result.tool_calls) return fail("tool-accounting-mismatch");
    if (gates != result.verifier_calls)
        return fail("verifier-accounting-mismatch");
    if (invoked != result.mechanism_calls)
        return fail("mechanism-accounting-mismatch");
    if (!finite(result.total_cost_units) || result.total_cost_units < 0.0)
        return fail("total-cost-invalid");
    return true;
}

} // namespace cognitive_control
} // namespace cyber_llama
