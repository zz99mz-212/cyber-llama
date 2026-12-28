// Clean-room synthetic end-to-end orchestrator prototype (R131).
// Classical CPU only: deterministic scalar logic, no real weights, no
// quantum/plasma/physical-spacetime claims.

#include "cyber_llama/nextgen_orchestrator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace nextgen {

namespace {

constexpr double kPi = 3.14159265358979323846;

double clamp01(double v) {
    if (!(v > 0.0)) {
        return 0.0;
    }
    if (v > 1.0) {
        return 1.0;
    }
    return v;
}

std::string json_escape(const std::string & in) {
    std::string out;
    out.reserve(in.size() + 8u);
    static const char * kHex = "0123456789abcdef";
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
                    out += "\\u00";
                    out.push_back(kHex[(c >> 4) & 0xFu]);
                    out.push_back(kHex[c & 0xFu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string jstr(const std::string & s) {
    return std::string("\"") + json_escape(s) + "\"";
}

const char * jbool(bool v) {
    return v ? "true" : "false";
}

std::string jnum(double v) {
    if (!std::isfinite(v)) {
        return "0";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

std::string jint(int64_t v) {
    return std::to_string(v);
}

std::string jarr_str(const std::vector<std::string> & v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i != 0u) {
            out.push_back(',');
        }
        out += jstr(v[i]);
    }
    out.push_back(']');
    return out;
}

std::string jarr_double(const std::vector<double> & v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i != 0u) {
            out.push_back(',');
        }
        out += jnum(v[i]);
    }
    out.push_back(']');
    return out;
}

int hex_value(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return 0;
}

uint32_t digest_byte(const std::string & hex, size_t index) {
    if (hex.empty()) {
        return 0u;
    }
    const size_t i = (index * 2u) % hex.size();
    const int hi = hex_value(hex[i]);
    const int lo = hex_value(hex[(i + 1u) % hex.size()]);
    return static_cast<uint32_t>((hi << 4) | lo);
}

uint64_t digest_u64(const std::string & hex) {
    uint64_t out = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < 8u; ++i) {
        out ^= static_cast<uint64_t>(digest_byte(hex, i)) << (i * 8u);
        out *= 0x100000001B3ULL;
    }
    return out == 0u ? 0x9E3779B97F4A7C15ULL : out;
}

std::string first_typed_reason(const std::vector<std::string> & lines) {
    for (const std::string & line : lines) {
        if (line.compare(0, 7u, "NODATA:") == 0 ||
            line.compare(0, 4u, "RED:") == 0) {
            return line;
        }
    }
    return std::string();
}

steer::SteeringPlan make_synthetic_steering_plan(const std::string & seed) {
    steer::SteeringPlan plan;
    plan.relax.rows = 4u;
    plan.relax.cols = 4u;
    plan.relax.coupling = 0.3f;
    plan.relax.step = 0.2f;
    plan.relax.max_iters = 64u;
    plan.relax.max_norm_ratio = 2.0;

    plan.steering.resize(16u);
    plan.evidence.resize(16u);
    for (size_t i = 0; i < 16u; ++i) {
        const double u = static_cast<double>(digest_byte(seed, 32u + i)) / 255.0;
        const double e = static_cast<double>(digest_byte(seed, 48u + i)) / 255.0;
        plan.steering[i] = static_cast<float>(1.5 * (2.0 * u - 1.0) +
                                              0.1 * std::sin(0.2 * static_cast<double>(i)));
        plan.evidence[i] = static_cast<float>(std::sin(0.3 * static_cast<double>(i)) +
                                              0.2 * (2.0 * e - 1.0));
    }

    plan.spectral.resize(64u);
    uint64_t state = digest_u64(seed);
    for (size_t i = 0; i < plan.spectral.size(); ++i) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        const double u = static_cast<double>(state >> 11) *
                         (1.0 / 9007199254740992.0);
        plan.spectral[i] = static_cast<float>(2.0 * u - 1.0);
    }

    float aa[4];
    float ab[4];
    float ac[4];
    float ad[4];
    for (int i = 0; i < 4; ++i) {
        const double ua = static_cast<double>(digest_byte(seed, 2u + static_cast<size_t>(i))) / 255.0;
        const double ub = static_cast<double>(digest_byte(seed, 8u + static_cast<size_t>(i))) / 255.0;
        const double uc = static_cast<double>(digest_byte(seed, 14u + static_cast<size_t>(i))) / 255.0;
        const double ud = static_cast<double>(digest_byte(seed, 20u + static_cast<size_t>(i))) / 255.0;
        aa[i] = static_cast<float>(-kPi + 2.0 * kPi * ua);
        ab[i] = static_cast<float>(-kPi + 2.0 * kPi * ub);
        ac[i] = static_cast<float>(-kPi + 2.0 * kPi * uc);
        ad[i] = static_cast<float>(-kPi + 2.0 * kPi * ud);
    }
    const physics::Ghrr4x4 A = physics::ghrr_from_angles(aa, 0.85f);
    const physics::Ghrr4x4 B = physics::ghrr_from_angles(ab, 0.75f);
    const physics::Ghrr4x4 C = physics::ghrr_from_angles(ac, 0.65f);
    plan.claim_ab = A;
    plan.evidence_bc = B;
    plan.claim_cd = C;
    plan.evidence_da =
        physics::ghrr_bind(physics::ghrr_bind(A, B), physics::ghrr_dagger(C));

    const physics::Ghrr4x4 value = physics::ghrr_from_angles(ad, 0.5f);
    const uint64_t provenance = digest_u64(seed);
    if (steer::bind_evidence(provenance, value, &plan.record) == steer::Status::Ok) {
        plan.expected = value;
        plan.check_record = true;
    }
    return plan;
}

} // namespace

const char * execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * scope_note() noexcept {
    return "synthetic-clean-room-cpu-only-no-physical-claims";
}

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "Ok";
        case Status::InvalidRequest: return "InvalidRequest";
        case Status::PlanRejected: return "PlanRejected";
        case Status::MultiHopFailed: return "MultiHopFailed";
        case Status::HaltRejected: return "HaltRejected";
        case Status::EvidenceRejected: return "EvidenceRejected";
        case Status::ReasonerRejected: return "ReasonerRejected";
        case Status::PhysicsRejected: return "PhysicsRejected";
        case Status::ResourceRejected: return "ResourceRejected";
        case Status::QuietHoursRefused: return "QuietHoursRefused";
        case Status::IntegrityFailed: return "IntegrityFailed";
    }
    return "Unknown";
}

const char * status_token(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "OK";
        case Status::InvalidRequest: return "NODATA:invalid-request";
        case Status::PlanRejected: return "RED:plan-rejected";
        case Status::MultiHopFailed: return "NODATA:multi-hop-failed";
        case Status::HaltRejected: return "NODATA:halt-rejected";
        case Status::EvidenceRejected: return "NODATA:evidence-rejected";
        case Status::ReasonerRejected: return "NODATA:reasoner-rejected";
        case Status::PhysicsRejected: return "NODATA:physics-rejected";
        case Status::ResourceRejected: return "NODATA:resource-rejected";
        case Status::QuietHoursRefused: return "NODATA:quiet-hours-active";
        case Status::IntegrityFailed: return "RED:integrity-failed";
    }
    return "NODATA:unknown";
}

const char * stage_name(PipelineStage stage) noexcept {
    switch (stage) {
        case PipelineStage::None: return "none";
        case PipelineStage::HopPlan: return "hop_compiler";
        case PipelineStage::MultiHop: return "multi_hop";
        case PipelineStage::AdaptiveHalt: return "adaptive_halt";
        case PipelineStage::Knowledge: return "knowledge_router";
        case PipelineStage::Reasoner: return "native_reasoner";
        case PipelineStage::Physics: return "physics_steer";
        case PipelineStage::Resource: return "autotuner";
        case PipelineStage::Finalize: return "finalize";
    }
    return "unknown";
}

const char * control_mode_name(ControlMode mode) noexcept {
    switch (mode) {
        case ControlMode::None: return "none";
        case ControlMode::SingleHop: return "single-hop";
        case ControlMode::NoRouter: return "no-router";
        case ControlMode::StaticAutotuner: return "static-autotuner";
    }
    return "unknown";
}

std::vector<double> synthetic_toy_transform(const std::vector<double> & in) {
    std::vector<double> out;
    const size_t d = in.size();
    if (d == 0u) {
        return out;
    }
    out.resize(d);
    for (size_t i = 0; i < d; ++i) {
        const double v = 0.5 * in[i] +
                         0.3 * in[(i + 1u) % d] +
                         0.1 * in[(i + 2u) % d];
        out[i] = std::tanh(v);
    }
    return out;
}

std::vector<double> synthetic_latent_target(const std::vector<double> & initial,
                                            uint32_t hops) {
    std::vector<double> cur = initial;
    for (uint32_t h = 0; h < hops; ++h) {
        cur = synthetic_toy_transform(cur);
    }
    return cur;
}

std::string sha256_hex(const std::string & text) {
    return multi_hop::sha256_hex(text);
}

std::string canonical_json_for(const OrchestratorReceipt & r) {
    std::string o;
    o.reserve(4096u);
    o += "{";
    o += "\"schema\":\"cyber_llama.nextgen_orchestrator.v1\"";
    o += ",\"synthetic\":";
    o += jbool(r.synthetic);
    o += ",\"execution_class\":";
    o += jstr(execution_class());
    o += ",\"scope\":";
    o += jstr(scope_note());
    o += ",\"status\":";
    o += jint(static_cast<int32_t>(r.status));
    o += ",\"status_name\":";
    o += jstr(status_name(r.status));
    o += ",\"reason\":";
    o += jstr(r.reason);
    o += ",\"failed_stage\":";
    o += jstr(stage_name(r.failed_stage));
    o += ",\"stages\":";
    o += jarr_str(r.stages);
    o += ",\"control_mode\":";
    o += jstr(r.control_mode);

    o += ",\"plan_status\":";
    o += jint(static_cast<int32_t>(r.plan_status));
    o += ",\"plan_reason\":";
    o += jstr(r.plan_reason);
    o += ",\"plan_digest\":";
    o += jstr(r.plan_digest);
    o += ",\"planned_hops\":";
    o += jint(static_cast<int64_t>(r.planned_hops));

    o += ",\"multi_hop_status\":";
    o += jint(static_cast<int32_t>(r.multi_hop_status));
    o += ",\"hops_executed\":";
    o += jint(static_cast<int64_t>(r.hops_executed));
    o += ",\"halted_early\":";
    o += jbool(r.halted_early);
    o += ",\"multi_hop_receipt_sha256\":";
    o += jstr(r.multi_hop_receipt_sha256);
    o += ",\"multi_hop_telemetry_sha256\":";
    o += jstr(r.multi_hop_telemetry_sha256);
    o += ",\"final_latent\":";
    o += jarr_double(r.final_latent);
    o += ",\"has_target_latent\":";
    o += jbool(r.has_target_latent);
    o += ",\"target_latent_l2_error\":";
    o += jnum(r.target_latent_l2_error);

    o += ",\"halt_status\":";
    o += jint(static_cast<int32_t>(r.halt_status));
    o += ",\"halt_kind\":";
    o += jstr(adaptive_halt::decision_kind_name(r.halt_kind));
    o += ",\"halt_reason\":";
    o += jstr(r.halt_reason);
    o += ",\"halt_decision_sha256\":";
    o += jstr(r.halt_decision_sha256);
    o += ",\"halt_has_confidence\":";
    o += jbool(r.halt_has_confidence);
    o += ",\"halt_confidence\":";
    o += jnum(r.halt_confidence);

    o += ",\"query_digest\":";
    o += jstr(r.query_digest);
    o += ",\"routing_digest\":";
    o += jstr(r.routing_digest);
    o += ",\"grounded\":";
    o += jbool(r.grounded);
    o += ",\"answer_overall\":";
    o += jstr(r.answer_overall);
    o += ",\"answer_digest\":";
    o += jstr(r.answer_digest);
    o += ",\"grounded_answer_text\":";
    o += jstr(r.grounded_answer_text);
    o += ",\"citations\":";
    o += jarr_str(r.citations);
    o += ",\"nodata\":";
    o += jarr_str(r.nodata);
    o += ",\"conflicts\":";
    o += jarr_str(r.conflicts);

    o += ",\"reasoner_enabled\":";
    o += jbool(r.reasoner_enabled);
    o += ",\"reasoner_status\":";
    o += jint(r.reasoner_status);
    o += ",\"reasoner_reason\":";
    o += jstr(r.reasoner_reason);
    o += ",\"reasoner_trace_digest\":";
    o += jstr(r.reasoner_trace_digest);
    o += ",\"reasoner_verified\":";
    o += jbool(r.reasoner_verified);
    o += ",\"reasoner_epistemic\":";
    o += jstr(r.reasoner_epistemic);
    o += ",\"reasoner_answer_text\":";
    o += jstr(r.reasoner_answer_text);

    o += ",\"physics_status\":";
    o += jint(r.physics_status);
    o += ",\"physics_tag\":";
    o += jstr(r.physics_tag);
    o += ",\"physics_evidence_status\":";
    o += jint(r.physics_evidence_status);
    o += ",\"physics_plaquette_defect\":";
    o += jnum(r.physics_plaquette_defect);
    o += ",\"physics_spectral_flatness\":";
    o += jnum(r.physics_spectral_flatness);
    o += ",\"physics_consistent\":";
    o += jbool(r.physics_consistent);
    o += ",\"physics_relaxed\":";
    o += jbool(r.physics_relaxed);

    o += ",\"autotune_status\":";
    o += jint(r.autotune_status);
    o += ",\"autotune_reason\":";
    o += jstr(r.autotune_reason);
    o += ",\"autotune_allowed\":";
    o += jbool(r.autotune_allowed);
    o += ",\"autotune_used_fallback\":";
    o += jbool(r.autotune_used_fallback);
    o += ",\"autotune_static_control\":";
    o += jbool(r.autotune_static_control);
    o += ",\"autotune_arm\":";
    o += jint(static_cast<int64_t>(r.autotune_arm));
    o += ",\"autotune_params_digest\":";
    o += jstr(r.autotune_params_digest);
    o += ",\"autotune_receipt_digest\":";
    o += jstr(r.autotune_receipt_digest);
    o += ",\"autotune_execution_class\":";
    o += jstr(r.autotune_execution_class);

    o += ",\"final_answer\":";
    o += jstr(r.final_answer);
    o += "}";
    return o;
}

bool verify_receipt(const OrchestratorReceipt & receipt) {
    const std::string expected = canonical_json_for(receipt);
    return receipt.canonical_json == expected &&
           receipt.receipt_sha256 == sha256_hex(expected);
}

OrchestratorReceipt run_orchestrator(const OrchestratorRequest & request) {
    OrchestratorReceipt r;
    r.control_mode = control_mode_name(request.control);

    auto finish = [&r]() -> OrchestratorReceipt {
        r.canonical_json = canonical_json_for(r);
        r.receipt_sha256 = sha256_hex(r.canonical_json);
        return r;
    };
    auto fail = [&r, &finish](Status status, PipelineStage stage,
                              const std::string & reason) -> OrchestratorReceipt {
        r.status = status;
        r.failed_stage = stage;
        r.reason = reason.empty() ? std::string(status_token(status)) : reason;
        r.final_answer.clear();
        return finish();
    };
    auto enter = [&r](PipelineStage stage) {
        r.stages.push_back(stage_name(stage));
    };

    // ---- 1. descriptor -> hop_compiler plan --------------------------------
    enter(PipelineStage::HopPlan);
    hop_compiler::CompileRequest creq = request.compile_request;
    if (request.control == ControlMode::SingleHop) {
        creq.target_hops = 1u;
        creq.min_hops = 1u;
        creq.max_hops = 1u;
    }
    const hop_compiler::HopPlanReceipt plan =
        hop_compiler::compile_hop_plan(request.descriptor, creq);
    r.plan_status = plan.status;
    r.plan_reason = plan.reason;
    r.plan_digest = plan.digest;
    r.planned_hops = plan.hop_count;
    if (!plan.ok()) {
        return fail(Status::PlanRejected, PipelineStage::HopPlan, plan.reason);
    }
    if (!hop_compiler::verify_receipt(plan)) {
        return fail(Status::IntegrityFailed, PipelineStage::HopPlan,
                    "RED:plan-tamper");
    }

    // ---- 2. multi-hop toy executor -----------------------------------------
    enter(PipelineStage::MultiHop);
    if (request.initial_latent.empty()) {
        return fail(Status::InvalidRequest, PipelineStage::MultiHop,
                    "NODATA:missing-latent");
    }
    if (!request.target_latent.empty() &&
        request.target_latent.size() != request.initial_latent.size()) {
        return fail(Status::InvalidRequest, PipelineStage::MultiHop,
                    "NODATA:target-dim-mismatch");
    }
    multi_hop::MultiHopConfig mcfg;
    mcfg.guards = request.guards;
    mcfg.halt.max_hops = static_cast<int32_t>(plan.hop_count);
    uint32_t min_hops = std::min<uint32_t>(plan.halt.min_hops, plan.hop_count);
    if (min_hops < 1u) {
        min_hops = 1u;
    }
    mcfg.halt.min_hops = static_cast<int32_t>(min_hops);
    mcfg.halt.residual_threshold = plan.halt.residual_threshold;
    mcfg.halt.entropy_threshold = plan.halt.entropy_threshold;
    mcfg.halt.margin_threshold = plan.halt.margin_threshold;
    mcfg.halt.verifier_threshold = plan.halt.verifier_threshold;
    mcfg.kv_budget.base_kv_bytes = plan.kv.base_kv_bytes;
    mcfg.kv_budget.shared_kv_bytes = plan.kv.shared_kv_bytes;
    mcfg.kv_budget.gated_kv_bytes = plan.kv.gated_kv_bytes;
    mcfg.kv_max_ratio = plan.kv.max_ratio;
    mcfg.schedule.hops.clear();
    mcfg.schedule.hops.reserve(plan.hops.size());
    for (const hop_compiler::HopPlan & hp : plan.hops) {
        std::vector<multi_hop::LayerWindow> windows;
        windows.reserve(hp.windows.size());
        for (const hop_compiler::LayerWindow & lw : hp.windows) {
            multi_hop::LayerWindow out;
            out.first_layer = static_cast<int32_t>(lw.first_layer);
            out.last_layer_exclusive =
                static_cast<int32_t>(lw.last_layer_exclusive);
            out.shared_kv = lw.shared_kv;
            out.gated_kv = lw.gated_kv;
            windows.push_back(out);
        }
        mcfg.schedule.hops.push_back(std::move(windows));
    }

    std::function<std::vector<double>(const std::vector<double> &)> transform =
        request.toy_transform
            ? request.toy_transform
            : std::function<std::vector<double>(const std::vector<double> &)>(
                  &synthetic_toy_transform);
    multi_hop::HopExecutor executor = request.hop_executor;
    if (!executor) {
        const double reported = request.reported_contraction;
        executor = [transform, reported](
                       const multi_hop::LatentWorkspace & in,
                       const std::vector<multi_hop::LayerWindow> & windows,
                       int32_t /*hop_index*/,
                       multi_hop::LatentWorkspace & out,
                       double * out_contraction) -> multi_hop::Status {
            if (windows.empty()) {
                return multi_hop::Status::LayerWindowInvalid;
            }
            if (in.data.empty()) {
                return multi_hop::Status::InvalidArgument;
            }
            std::vector<double> next = transform(in.data);
            if (next.size() != in.data.size()) {
                return multi_hop::Status::ExecutorFailure;
            }
            out.data = std::move(next);
            if (out_contraction != nullptr) {
                *out_contraction = reported;
            }
            return multi_hop::Status::Ok;
        };
    }

    multi_hop::LatentWorkspace input;
    input.data = request.initial_latent;
    const multi_hop::MultiHopReceipt mrec =
        multi_hop::run_multi_hop(input, mcfg, executor, request.signal_evaluator);
    r.multi_hop_status = mrec.status;
    r.hops_executed = static_cast<uint32_t>(mrec.hops_executed);
    r.halted_early = mrec.halted_early;
    r.multi_hop_receipt_sha256 = mrec.receipt_sha256;
    r.multi_hop_telemetry_sha256 = mrec.telemetry_sha256;
    r.final_latent = mrec.final_state.data;
    if (!request.target_latent.empty() &&
        request.target_latent.size() == r.final_latent.size()) {
        long double acc = 0.0L;
        for (size_t i = 0; i < r.final_latent.size(); ++i) {
            const long double d = static_cast<long double>(r.final_latent[i]) -
                                  static_cast<long double>(request.target_latent[i]);
            acc += d * d;
        }
        r.has_target_latent = true;
        r.target_latent_l2_error = static_cast<double>(std::sqrt(acc));
    }
    if (mrec.status != multi_hop::Status::Ok) {
        std::string reason = multi_hop::status_reason(mrec.status);
        if (reason.empty() || reason == "OK") {
            reason = "NODATA:multi-hop-failed";
        }
        return fail(Status::MultiHopFailed, PipelineStage::MultiHop, reason);
    }
    if (r.hops_executed == 0u) {
        return fail(Status::MultiHopFailed, PipelineStage::MultiHop,
                    "NODATA:no-hops-executed");
    }

    // ---- 3. adaptive halt decision -----------------------------------------
    enter(PipelineStage::AdaptiveHalt);
    if (!adaptive_halt::config_valid(request.halt_config)) {
        return fail(Status::HaltRejected, PipelineStage::AdaptiveHalt,
                    adaptive_halt::config_error(request.halt_config));
    }
    adaptive_halt::AdaptiveHaltController controller(request.halt_config);
    for (const CalibrationObservation & obs : request.calibration_samples) {
        const adaptive_halt::CalibrationStatus cs =
            controller.observe_calibration(obs.signals, obs.correct);
        if (request.halt_config.mode == adaptive_halt::Mode::Calibrated &&
            cs != adaptive_halt::CalibrationStatus::Ok) {
            std::string reason = "NODATA:calibration-rejected";
            switch (cs) {
                case adaptive_halt::CalibrationStatus::NoDataNonFinite:
                    reason = "NODATA:calibration-non-finite";
                    break;
                case adaptive_halt::CalibrationStatus::NoDataOutOfRange:
                    reason = "NODATA:calibration-out-of-range";
                    break;
                case adaptive_halt::CalibrationStatus::NoDataVerifierAbsent:
                    reason = "NODATA:calibration-verifier-absent";
                    break;
                case adaptive_halt::CalibrationStatus::InvalidConfig:
                    reason = "NODATA:calibration-invalid-config";
                    break;
                default:
                    break;
            }
            return fail(Status::HaltRejected, PipelineStage::AdaptiveHalt, reason);
        }
    }

    adaptive_halt::Signals hs;
    if (request.use_halt_signals_override) {
        hs = request.halt_signals_override;
    } else {
        if (mrec.telemetry.empty()) {
            return fail(Status::HaltRejected, PipelineStage::AdaptiveHalt,
                        "NODATA:missing-hop-telemetry");
        }
        const multi_hop::HopTelemetry & last = mrec.telemetry.back();
        hs.entropy = clamp01(last.entropy);
        hs.margin = clamp01(last.margin);
        hs.flatness = 1.0 - clamp01(last.margin);
        hs.residual = last.residual > 0.0 ? last.residual : 0.0;
        hs.verifier = request.verifier_score;
        hs.verifier_present = request.verifier_present;
    }
    const adaptive_halt::Decision hd =
        controller.decide(hs, static_cast<uint32_t>(mrec.hops_executed));
    r.halt_status = hd.status;
    r.halt_kind = hd.kind;
    r.halt_reason = hd.reason;
    r.halt_decision_sha256 = hd.receipt_sha256;
    r.halt_has_confidence = hd.has_confidence;
    r.halt_confidence = std::isfinite(hd.confidence) ? hd.confidence : 0.0;
    if (!adaptive_halt::verify_decision_sha256(hd)) {
        return fail(Status::IntegrityFailed, PipelineStage::AdaptiveHalt,
                    "RED:halt-receipt-tamper");
    }
    if (hd.status != adaptive_halt::Status::Ok || !hd.accepted || !hd.halted ||
        hd.abstained || hd.kind != adaptive_halt::DecisionKind::Halt) {
        std::string reason = hd.reason;
        if (reason.empty() || reason == "OK") {
            reason = adaptive_halt::status_reason(hd.status);
        }
        if (reason.empty() || reason == "OK") {
            reason = "NODATA:halt-not-reached";
        }
        return fail(Status::HaltRejected, PipelineStage::AdaptiveHalt, reason);
    }

    // ---- 4. knowledge router evidence + grounding --------------------------
    enter(PipelineStage::Knowledge);
    if (request.control == ControlMode::NoRouter) {
        return fail(Status::EvidenceRejected, PipelineStage::Knowledge,
                    "NODATA:router-disabled-control");
    }
    const knowledge::RoutingResult routed =
        knowledge::route_knowledge(request.route_request);
    r.query_digest = routed.query.digest;
    r.routing_digest = routed.digest;
    r.nodata = routed.nodata;
    r.conflicts = routed.conflicts;
    if (!routed.conflicts.empty()) {
        return fail(Status::EvidenceRejected, PipelineStage::Knowledge,
                    "RED:evidence-conflict:" + routed.conflicts.front());
    }
    knowledge::AnswerRequest areq = request.answer_request;
    if (areq.question.empty()) {
        areq.question = request.route_request.query_text;
    }
    const knowledge::ComposedAnswer ans =
        knowledge::compose_grounded_answer(areq, routed, request.answer_policy);
    r.grounded = ans.grounded;
    r.answer_overall = knowledge::epistemic_class_name(ans.overall);
    r.answer_digest = ans.digest;
    r.grounded_answer_text = ans.text;
    r.citations = ans.citations;
    for (const std::string & line : ans.nodata) {
        r.nodata.push_back(line);
    }
    bool all_fact = ans.grounded && ans.overall == knowledge::EpistemicClass::Fact &&
                    !ans.claims.empty();
    for (const knowledge::ComposedClaim & claim : ans.claims) {
        if (claim.cls != knowledge::EpistemicClass::Fact) {
            all_fact = false;
        }
    }
    if (!all_fact) {
        std::string reason;
        if (routed.stats.accepted == 0u) {
            reason = first_typed_reason(routed.nodata);
        }
        if (reason.empty()) {
            reason = first_typed_reason(ans.nodata);
        }
        if (reason.empty()) {
            reason = first_typed_reason(routed.nodata);
        }
        if (reason.empty()) {
            reason = "NODATA:no-grounded-evidence";
        }
        return fail(Status::EvidenceRejected, PipelineStage::Knowledge, reason);
    }

    // ---- 5. optional native reasoner / hypothesis verification -------------
    if (request.enable_reasoner) {
        enter(PipelineStage::Reasoner);
        r.reasoner_enabled = true;
        const reasoner::ReasoningResult rr =
            reasoner::run_reasoner(request.reasoner_request);
        r.reasoner_status = static_cast<int32_t>(rr.status);
        r.reasoner_reason = rr.reason;
        r.reasoner_trace_digest = rr.trace_digest;
        r.reasoner_verified = rr.answer.verified;
        r.reasoner_epistemic =
            reasoner::epistemic_class_name(rr.answer.epistemic);
        r.reasoner_answer_text = rr.answer.text;
        const bool reasoner_ok =
            rr.status == reasoner::RunStatus::Ok && rr.answer.verified &&
            (rr.answer.epistemic == reasoner::EpistemicClass::Verified ||
             rr.answer.epistemic ==
                 reasoner::EpistemicClass::HypothesisVerified) &&
            rr.graph.verify_integrity();
        if (!reasoner_ok) {
            std::string reason = rr.reason;
            if (reason.empty() || reason == "OK") {
                reason = "NODATA:reasoner-rejected";
            }
            return fail(Status::ReasonerRejected, PipelineStage::Reasoner,
                        reason);
        }
    }

    // ---- 6. physics steering / consistency gate ----------------------------
    enter(PipelineStage::Physics);
    steer::SteeringPlan steer_plan =
        request.override_steering_plan
            ? request.steering_plan
            : make_synthetic_steering_plan(r.answer_digest);
    steer::PlanReport prep;
    const steer::Status ps = steer::evaluate_steering_plan(
        steer_plan, request.physics_config, &prep);
    r.physics_status = static_cast<int32_t>(ps);
    r.physics_tag = steer::status_tag(ps);
    r.physics_evidence_status = static_cast<int32_t>(prep.evidence_status);
    r.physics_plaquette_defect = prep.plaquette.contradiction_defect;
    r.physics_spectral_flatness = prep.spectral.flatness;
    r.physics_consistent = prep.plaquette.consistent;
    r.physics_relaxed = prep.relax.status == steer::Status::Ok;
    if (ps != steer::Status::Ok) {
        return fail(Status::PhysicsRejected, PipelineStage::Physics,
                    steer::status_tag(ps));
    }

    // ---- 7. autotuner resource decision + operator quiet hours -------------
    enter(PipelineStage::Resource);
    if (request.quiet_hours_active) {
        return fail(Status::QuietHoursRefused, PipelineStage::Resource,
                    "NODATA:quiet-hours-active");
    }
    if (request.control == ControlMode::StaticAutotuner) {
        r.autotune_static_control = true;
        autotune::StaticControlBaseline baseline(request.static_params);
        const autotune::Decision d =
            baseline.decide(request.telemetry, request.tuner_config);
        r.autotune_status = static_cast<int32_t>(d.status);
        r.autotune_reason = d.reason != nullptr ? d.reason
                                                : "NODATA:resource-rejected";
        r.autotune_allowed = d.allowed;
        r.autotune_used_fallback = d.used_fallback;
        r.autotune_arm = d.arm;
        r.autotune_params_digest =
            autotune::OnlineAutotuner::params_digest(d.params);
        r.autotune_receipt_digest = d.receipt_digest;
        r.autotune_execution_class =
            d.execution_class != nullptr ? d.execution_class
                                         : autotune::autotune_execution_class();
        if (!d.allowed) {
            return fail(Status::ResourceRejected, PipelineStage::Resource,
                        r.autotune_reason);
        }
    } else {
        autotune::OnlineAutotuner tuner(request.tuner_config);
        if (!tuner.config_valid()) {
            return fail(Status::ResourceRejected, PipelineStage::Resource,
                        tuner.config_error());
        }
        const autotune::Decision d = tuner.decide(request.telemetry);
        r.autotune_status = static_cast<int32_t>(d.status);
        r.autotune_reason = d.reason != nullptr ? d.reason
                                                : "NODATA:resource-rejected";
        r.autotune_allowed = d.allowed;
        r.autotune_used_fallback = d.used_fallback;
        r.autotune_arm = d.arm;
        r.autotune_params_digest =
            autotune::OnlineAutotuner::params_digest(d.params);
        r.autotune_receipt_digest = d.receipt_digest;
        r.autotune_execution_class =
            d.execution_class != nullptr ? d.execution_class
                                         : autotune::autotune_execution_class();
        if (!d.allowed) {
            return fail(Status::ResourceRejected, PipelineStage::Resource,
                        r.autotune_reason);
        }
    }

    // ---- 8. final answer + receipt -----------------------------------------
    enter(PipelineStage::Finalize);
    if (r.grounded_answer_text.empty()) {
        return fail(Status::InvalidRequest, PipelineStage::Finalize,
                    "NODATA:empty-final-answer");
    }
    r.status = Status::Ok;
    r.reason = "OK";
    r.failed_stage = PipelineStage::None;
    r.final_answer = r.grounded_answer_text;
    return finish();
}

} // namespace nextgen
} // namespace cyber_llama
