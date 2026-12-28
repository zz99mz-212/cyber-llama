// -----------------------------------------------------------------------------
// Unified inference engine integration prototype (R274) -- implementation.
//
// Composes model_adapter, decode_stack (grammar_guard + logit_pipeline +
// sampling_policy), kv_delta_codec, runtime_profiles, lifecycle, metrics and
// the optional knowledge_router / multi_hop prototypes behind one request /
// response interface. Classical CPU only; synthetic tests; no live weights.
// -----------------------------------------------------------------------------

#include "cyber_llama/inference_engine.hpp"

#include "cyber_llama/context_compiler.hpp"
#include "cyber_llama/loop_adapter_bank.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace inference {
namespace {

const char * const kGenesisDigest =
        "0000000000000000000000000000000000000000000000000000000000000000";

const char * const kRequestsTotal   = "cyber_llama_engine_requests_total";
const char * const kTokensTotal     = "cyber_llama_engine_tokens_total";
const char * const kKvFlushesTotal  = "cyber_llama_engine_kv_flushes_total";
const char * const kKvWireBytesTotal = "cyber_llama_engine_kv_wire_bytes_total";
const char * const kCancelledTotal  = "cyber_llama_engine_cancelled_total";
const char * const kVerifierRejectionsTotal =
        "cyber_llama_engine_verifier_rejections_total";
const char * const kEvidenceRoutesTotal =
        "cyber_llama_engine_evidence_routes_total";
const char * const kHopRunsTotal    = "cyber_llama_engine_hop_runs_total";
const char * const kLoopRunsTotal   = "cyber_llama_engine_loop_runs_total";
const char * const kLoopCoreEvalsTotal =
        "cyber_llama_engine_loop_core_evaluations_total";
const char * const kLoopDepthTokensTotal =
        "cyber_llama_engine_loop_depth_tokens_total";
const char * const kLoopRejectionsTotal =
        "cyber_llama_engine_loop_rejections_total";
const char * const kWorkspaceRoutesTotal =
        "cyber_llama_engine_workspace_routes_total";
const char * const kWorkspaceReasoningTotal =
        "cyber_llama_engine_workspace_reasoning_total";
const char * const kWorkspaceRejectionsTotal =
        "cyber_llama_engine_workspace_rejections_total";
const char * const kWebRequestsTotal =
        "cyber_llama_engine_web_requests_total";

std::string sha256(const std::string & text) {
    return logit_pipeline::sha256_hex(text);
}

std::string format_double(double value) {
    if (!std::isfinite(value)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", value);
    return std::string(buf);
}

std::string json_escape(const std::string & value) {
    std::string out;
    out.reserve(value.size() + 8);
    for (unsigned char c : value) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    static const char * hex = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(hex[(c >> 4) & 0xF]);
                    out.push_back(hex[c & 0xF]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string token_serialization(const std::vector<uint32_t> & tokens) {
    std::string out;
    out.reserve(tokens.size() * 4u);
    for (uint32_t token : tokens) {
        for (int shift = 0; shift < 32; shift += 8) {
            out.push_back(static_cast<char>((token >> shift) & 0xFFu));
        }
    }
    return out;
}

std::string workspace_receipt_fields(const Receipt & receipt) {
    std::string out;
    out += "\"workspace_index_sha256\":\"" +
           json_escape(receipt.workspace_index_sha256) + "\",";
    out += "\"workspace_manifest_sha256\":\"" +
           json_escape(receipt.workspace_manifest_sha256) + "\",";
    out += "\"workspace_reasoning_receipt_sha256\":\"" +
           json_escape(receipt.workspace_reasoning_receipt_sha256) + "\",";
    out += "\"workspace_route\":\"" + json_escape(receipt.workspace_route) + "\",";
    out += "\"workspace_view_sha256\":\"" +
           json_escape(receipt.workspace_view_sha256) + "\",";
    out += "\"workspace_web_digest\":\"" +
           json_escape(receipt.workspace_web_digest) + "\",";
    return out;
}

std::string full_weight_receipt_fields(const Receipt & receipt) {
    std::string out;
    out += "\"full_weight_commit\":\"" + json_escape(receipt.full_weight_commit) +
           "\",";
    out += "\"full_weight_control_verdict\":\"" +
           json_escape(receipt.full_weight_control_verdict) + "\",";
    out += "\"full_weight_controller_sha256\":\"" +
           json_escape(receipt.full_weight_controller_sha256) + "\",";
    out += "\"full_weight_hop_plan_sha256\":\"" +
           json_escape(receipt.full_weight_hop_plan_sha256) + "\",";
    out += "\"full_weight_loop_kv_sha256\":\"" +
           json_escape(receipt.full_weight_loop_kv_sha256) + "\",";
    out += "\"full_weight_mobilization_sha256\":\"" +
           json_escape(receipt.full_weight_mobilization_sha256) + "\",";
    out += "\"full_weight_reasoning_sha256\":\"" +
           json_escape(receipt.full_weight_reasoning_sha256) + "\",";
    out += "\"full_weight_shard_plan_sha256\":\"" +
           json_escape(receipt.full_weight_shard_plan_sha256) + "\",";
    out += "\"full_weight_stage_sha256\":\"" +
           json_escape(receipt.full_weight_stage_sha256) + "\",";
    out += "\"full_weight_status\":\"" +
           json_escape(receipt.full_weight_status) + "\",";
    out += "\"full_weight_working_memory_sha256\":\"" +
           json_escape(receipt.full_weight_working_memory_sha256) + "\",";
    return out;
}

std::string receipt_canonical(const Receipt & receipt) {
    std::string out = "{";
    out += "\"adapter_sha256\":\"" + json_escape(receipt.adapter_sha256) + "\",";
    out += "\"config_sha256\":\"" + json_escape(receipt.config_sha256) + "\",";
    out += "\"decode_last_receipt_sha256\":\"" +
           json_escape(receipt.decode_last_receipt_sha256) + "\",";
    out += "\"evidence_digest\":\"" + json_escape(receipt.evidence_digest) + "\",";
    out += "\"hop_receipt_sha256\":\"" + json_escape(receipt.hop_receipt_sha256) +
           "\",";
    out += "\"kv_receipt_sha256\":\"" + json_escape(receipt.kv_receipt_sha256) +
           "\",";
    out += "\"loop_core_evaluations\":" +
           std::to_string(receipt.loop_core_evaluations) + ",";
    out += "\"loop_mode\":\"" + json_escape(receipt.loop_mode) + "\",";
    out += "\"loop_n_loops\":" + std::to_string(receipt.loop_n_loops) + ",";
    out += "\"loop_receipt_sha256\":\"" +
           json_escape(receipt.loop_receipt_sha256) + "\",";
    out += "\"output_sha256\":\"" + json_escape(receipt.output_sha256) + "\",";
    out += "\"profile_receipt_sha256\":\"" +
           json_escape(receipt.profile_receipt_sha256) + "\",";
    out += "\"prompt_sha256\":\"" + json_escape(receipt.prompt_sha256) + "\",";
    out += "\"request_id\":\"" + json_escape(receipt.request_id) + "\",";
    out += "\"status\":\"" + json_escape(receipt.status) + "\",";
    out += "\"tokens_sha256\":\"" + json_escape(receipt.tokens_sha256) + "\",";
    out += "\"verifier_token\":\"" + json_escape(receipt.verifier_token) + "\",";
    out += workspace_receipt_fields(receipt);
    out += full_weight_receipt_fields(receipt);
    out += "\"version\":" + std::to_string(receipt.version);
    out += "}";
    return out;
}

Code from_adapter(model_adapter::AdapterCode code) {
    switch (model_adapter::adapter_code_kind(code)) {
        case model_adapter::AdapterKind::Ok:
            return Code::Ok;
        case model_adapter::AdapterKind::NoData:
            if (code == model_adapter::AdapterCode::NoDataMissingVocab) {
                return Code::NoDataMissingVocabulary;
            }
            return Code::NoDataMissingAdapter;
        case model_adapter::AdapterKind::Red:
            return Code::RedAdapter;
    }
    return Code::RedAdapter;
}

Code from_decode(decode_stack::Status status) {
    switch (status) {
        case decode_stack::Status::Ok:
            return Code::Ok;
        case decode_stack::Status::NoDataCancelled:
            return Code::NoDataCancelled;
        case decode_stack::Status::NoDataEmptySupport:
            return Code::NoDataEmptySupport;
        case decode_stack::Status::NoDataStepBudget:
            return Code::NoDataStepBudget;
        case decode_stack::Status::NoDataGrammarIncomplete:
            return Code::NoDataGrammarIncomplete;
        case decode_stack::Status::NoDataMissingContext:
        case decode_stack::Status::NoDataMissingVocabulary:
            return Code::NoDataMissingVocabulary;
        default:
            break;
    }
    if (decode_stack::status_is_nodata(status)) return Code::NoDataDecode;
    return Code::RedDecode;
}

Code from_profile(runtime_profiles::Status status) {
    if (status == runtime_profiles::Status::Ok) return Code::Ok;
    if (runtime_profiles::status_is_nodata(status)) return Code::NoDataMissingProfile;
    return Code::RedProfile;
}

Code from_lifecycle(const lifecycle::Status & status) {
    if (status.ok()) return Code::Ok;
    if (status.nodata() || status.code == lifecycle::Code::Wait) {
        return Code::NoDataLifecycle;
    }
    return Code::RedLifecycle;
}

uint8_t kv_bits_for_policy(const std::string & policy) {
    if (policy == "q4_0") return 4;
    if (policy == "q8_0") return 8;
    if (policy == "f16") return 8;
    if (policy == "ckv2") return 8;
    return 8;
}

Response fail(Response response, Code code, std::string detail) {
    response.code = code;
    response.reason = code_reason(code);
    response.detail = std::move(detail);
    // Fail closed: never leave a partial answer behind.
    response.text.clear();
    response.tokens.clear();
    return response;
}

// ---------------------------------------------------------------------------
// Loop configuration resolution / per-token depth hints
// ---------------------------------------------------------------------------

constexpr int32_t kLoopMinLoops = 1;
constexpr int32_t kLoopMaxLoops = 8;
constexpr float   kLoopMinAlpha = 0.01f;
constexpr float   kLoopMaxAlpha = 1.0f;

std::string lower_ascii(std::string value) {
    for (char & c : value) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return value;
}

// Numeric and short-name aliases matching runtime_profiles::canonical_loop_mode
// and cyber_llama::loop::LoopMode. Returns -1 when the token is not a mode.
int32_t parse_loop_mode_token(const std::string & raw) {
    std::string v = lower_ascii(raw);
    size_t begin = 0;
    size_t end = v.size();
    while (begin < end && (v[begin] == ' ' || v[begin] == '\t')) ++begin;
    while (end > begin && (v[end - 1] == ' ' || v[end - 1] == '\t')) --end;
    v = v.substr(begin, end - begin);
    for (char & c : v) {
        if (c == '-' || c == ' ') c = '_';
    }
    if (v == "0" || v == "off") return 0;
    if (v == "1" || v == "banach" || v == "anchored" ||
        v == "anchored_banach" || v == "anchored_banach_core") {
        return 1;
    }
    if (v == "2" || v == "rk2" || v == "heun" || v == "midpoint" ||
        v == "heun_rk2" || v == "heun_rk2_midpoint" ||
        v == "rk2_heun_midpoint") {
        return 2;
    }
    if (v == "3" || v == "accelerated" || v == "nesterov" ||
        v == "heavyball" || v == "heavy_ball" ||
        v == "accelerated_fixed_point") {
        return 3;
    }
    if (v == "4" || v == "rk4" || v == "rk4_residual") return 4;
    if (v == "5" || v == "adaptive" || v == "trust" || v == "trust_region" ||
        v == "adaptive_trust" || v == "adaptive_trust_region") {
        return 5;
    }
    return -1;
}

const char * loop_mode_token(int32_t mode) {
    switch (mode) {
        case 0: return "off";
        case 1: return "anchored_banach_core";
        case 2: return "heun_rk2_midpoint";
        case 3: return "accelerated_fixed_point";
        case 4: return "rk4_residual";
        case 5: return "adaptive_trust_region";
        default: break;
    }
    return "invalid";
}

struct LogitStats {
    double entropy = 0.0;
    double flatness = 0.0;
    double margin = 0.0;
};

// Deterministic softmax statistics used only as adaptive-depth evidence for
// the NEXT token. Non-finite logits are excluded; no evidence -> zeros.
LogitStats logit_stats(const std::vector<float> & logits) {
    LogitStats out;
    double max_logit = -std::numeric_limits<double>::infinity();
    int32_t support = 0;
    for (float value : logits) {
        if (!std::isfinite(value)) continue;
        max_logit = std::max(max_logit, static_cast<double>(value));
        ++support;
    }
    if (support == 0) return out;
    double sum = 0.0;
    for (float value : logits) {
        if (!std::isfinite(value)) continue;
        sum += std::exp(static_cast<double>(value) - max_logit);
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) return out;

    double entropy = 0.0;
    double top1 = 0.0;
    double top2 = 0.0;
    for (float value : logits) {
        if (!std::isfinite(value)) continue;
        const double p = std::exp(static_cast<double>(value) - max_logit) / sum;
        if (p > 0.0) entropy -= p * std::log(p);
        if (p > top1) {
            top2 = top1;
            top1 = p;
        } else if (p > top2) {
            top2 = p;
        }
    }
    out.entropy = entropy;
    out.margin = top1 - top2;
    if (support > 1) {
        const double normalizer = std::log(static_cast<double>(support));
        out.flatness = normalizer > 0.0
                ? std::min(1.0, std::max(0.0, entropy / normalizer))
                : 0.0;
    }
    return out;
}

struct LoopRuntime {
    loop::LoopConfig         config;
    loop::LoopConfigValidation validation;
    bool     configured = false;
    bool     active = false;
    bool     adaptive = false;
    bool     kv_shared = true;
    double   max_kv_ratio = loop::kLoopKvMaxRatio;
    int32_t  min_loops = 1;
    int32_t  max_loops = 1;
    uint64_t core_evaluations = 0;
    uint64_t max_token_evaluations = 0;
    int32_t  depth_tokens = 0;
    int32_t  max_depth_used = 0;
    bool     executed = false;
    std::string chain = kGenesisDigest;

    int32_t mode() const noexcept { return static_cast<int32_t>(config.mode); }

    LoopView view() const {
        LoopView out;
        out.configured = configured;
        out.active = active && executed;
        out.mode = loop_mode_token(mode());
        out.mode_value = mode();
        out.n_loops = config.n_loops;
        out.min_loops = min_loops;
        out.max_loops = max_loops;
        out.core_start = config.core_start >= 0 ? config.core_start : 0;
        out.core_end = config.core_end >= 0 ? config.core_end : 0;
        out.alpha_0 = config.alpha_0;
        out.decay_gamma = config.decay_gamma;
        out.norm_match = config.norm_match;
        out.hybrid_attn_only = config.hybrid_attn_only;
        out.adaptive_depth = adaptive;
        out.kv_shared = kv_shared;
        out.core_evaluations = core_evaluations;
        out.max_token_evaluations = max_token_evaluations;
        out.depth_tokens = depth_tokens;
        out.max_depth_used = max_depth_used;
        out.receipt_sha256 = executed ? chain : "none";
        return out;
    }

    // Per-token depth selection, commit plan, optional executor and receipt
    // chaining. `prev` is the logits statistics of the previous generated token
    // (zeros before the first token: no evidence -> adaptive floor).
    Code begin_token(const Hooks & hooks,
                     int32_t step,
                     int32_t token,
                     int32_t history_length,
                     const LogitStats & prev,
                     LoopStepHint & hint,
                     std::string & detail) {
        hint = LoopStepHint{};
        hint.mode = mode();
        hint.configured_loops = config.n_loops;
        hint.core_start = config.core_start >= 0 ? config.core_start : 0;
        hint.core_end = config.core_end >= 0 ? config.core_end : 0;
        hint.alpha_0 = config.alpha_0;
        hint.decay_gamma = config.decay_gamma;
        hint.norm_match = config.norm_match;
        hint.hybrid_attn_only = config.hybrid_attn_only;
        hint.adaptive_depth = adaptive;
        if (!active) {
            hint.n_loops = 1;
            hint.core_evaluations = 0;
            return Code::Ok;
        }

        int32_t effective = config.n_loops;
        if (adaptive) {
            effective = step == 0
                    ? min_loops
                    : loop::decide_adaptive_depth(prev.entropy, prev.flatness,
                                                  prev.margin, min_loops,
                                                  max_loops);
        }
        std::vector<loop::LoopCommitStep> plan;
        if (!build_plan(mode(), effective, plan, detail)) {
            return Code::RedLoopConfig;
        }

        std::string executor_receipt = "none";
        if (hooks.loop_executor) {
            LoopExecutionInput input;
            input.config = config;
            input.config.n_loops = effective;
            input.step = step;
            input.token = token;
            input.history_length = history_length;
            input.prev_entropy = prev.entropy;
            input.prev_flatness = prev.flatness;
            input.prev_margin = prev.margin;
            input.min_loops = min_loops;
            input.max_loops = max_loops;
            input.commit_plan = plan;

            LoopExecutionOutput output;
            if (!hooks.loop_executor(input, output)) {
                detail = "loop executor failed at step " + std::to_string(step);
                return Code::NoDataLoopRejected;
            }
            if (!output.accepted) {
                detail = "loop executor rejected depth at step " +
                         std::to_string(step);
                return Code::NoDataLoopRejected;
            }
            const int32_t depth = output.n_loops == 0 ? effective
                                                     : output.n_loops;
            if (depth < min_loops || depth > max_loops) {
                detail = "loop executor depth outside [min_loops, max_loops] "
                         "at step " + std::to_string(step);
                return Code::RedLoopConfig;
            }
            const uint64_t expected =
                    loop::total_core_evaluations(mode(), depth);
            if (output.core_evaluations != 0 &&
                output.core_evaluations != expected) {
                detail = "loop executor eval count mismatch at step " +
                         std::to_string(step);
                return Code::RedLoopConfig;
            }
            if (depth != effective) {
                effective = depth;
                if (!build_plan(mode(), effective, plan, detail)) {
                    return Code::RedLoopConfig;
                }
            }
            executor_receipt = output.receipt_sha256;
        }

        const uint64_t evaluations =
                loop::total_core_evaluations(mode(), effective);
        hint.active = true;
        hint.n_loops = effective;
        hint.core_evaluations = evaluations;

        core_evaluations += evaluations;
        max_token_evaluations = std::max(max_token_evaluations, evaluations);
        if (effective > 1) ++depth_tokens;
        max_depth_used = std::max(max_depth_used, effective);

        const std::string entry = "loop-v1|" + std::to_string(step) + "|" +
                                  std::to_string(token) + "|" +
                                  std::to_string(mode()) + "|" +
                                  std::to_string(effective) + "|" +
                                  std::to_string(evaluations) + "|" +
                                  executor_receipt;
        chain = sha256(chain + "|" + entry);
        executed = true;
        return Code::Ok;
    }

    // Bounded loop KV memory telemetry (INV-42-4): shared depth is O(1),
    // unshared grows with the deepest executed pass. Hard ratio 1.25.
    Code finish_kv(uint64_t kv_bytes_base, LoopView & view) {
        const int32_t depth = std::max<int32_t>(1, max_depth_used);
        const uint64_t looped =
                loop::modelled_looped_kv_bytes(kv_bytes_base, depth, kv_shared);
        const loop::LoopKvBudget budget =
                loop::evaluate_loop_kv_budget(kv_bytes_base, looped,
                                              max_kv_ratio);
        view.kv_ratio = budget.ratio;
        view.kv_max_ratio = budget.max_ratio;
        view.kv_within_budget = budget.within_budget;
        view.kv_reason = budget.reason;
        return budget.within_budget ? Code::Ok : Code::RedLoopKvBudget;
    }

private:
    static bool build_plan(int32_t mode,
                           int32_t n_loops,
                           std::vector<loop::LoopCommitStep> & plan,
                           std::string & detail) {
        const uint64_t total = loop::total_core_evaluations(mode, n_loops);
        if (total == 0 || total > 64) {
            detail = "invalid loop evaluation count";
            return false;
        }
        plan.assign(static_cast<size_t>(total), loop::LoopCommitStep{});
        const int32_t written =
                loop::loop_commit_plan(mode, n_loops, plan.data(),
                                       static_cast<int32_t>(plan.size()));
        if (written != static_cast<int32_t>(plan.size())) {
            detail = "loop commit plan incomplete";
            plan.clear();
            return false;
        }
        return true;
    }
};

Code resolve_loop_runtime(const runtime_profiles::Settings & settings,
                          const Request & request,
                          const LoopEngineConfig & engine_loop,
                          int32_t adapter_n_layer,
                          LoopRuntime & out,
                          std::string & detail) {
    out = LoopRuntime{};

    int32_t mode = parse_loop_mode_token(settings.loop_mode);
    bool enabled = settings.loop_enabled;
    int32_t n_loops = settings.loop_n_loops;
    int32_t core_start = settings.loop_core_start;
    int32_t core_end = settings.loop_core_end;
    float alpha = static_cast<float>(settings.loop_alpha_0);
    float gamma = static_cast<float>(settings.loop_decay_gamma);
    bool norm_match = settings.loop_norm_match;
    bool hybrid_attn_only = true;
    bool adaptive = settings.loop_adaptive_depth;
    int32_t min_loops = 1;
    int32_t max_loops = n_loops;
    bool min_loops_set = false;
    bool max_loops_set = false;
    double max_kv_ratio = settings.loop_max_kv_ratio;
    bool kv_shared = engine_loop.kv_shared;

    if (request.loop) {
        const LoopRequest & r = *request.loop;
        bool mode_set = false;
        if (r.mode) {
            mode = *r.mode;
            mode_set = true;
        }
        if (r.enabled) {
            enabled = *r.enabled;
        } else if (mode_set && mode != 0) {
            enabled = true;
        }
        if (r.n_loops) n_loops = *r.n_loops;
        if (r.core_start) core_start = *r.core_start;
        if (r.core_end) core_end = *r.core_end;
        if (r.alpha_0) alpha = *r.alpha_0;
        if (r.decay_gamma) gamma = *r.decay_gamma;
        if (r.norm_match) norm_match = *r.norm_match;
        if (r.hybrid_attn_only) hybrid_attn_only = *r.hybrid_attn_only;
        if (r.adaptive_depth) adaptive = *r.adaptive_depth;
        if (r.min_loops) {
            min_loops = *r.min_loops;
            min_loops_set = true;
        }
        if (r.max_loops) {
            max_loops = *r.max_loops;
            max_loops_set = true;
        }
        if (r.max_kv_ratio) max_kv_ratio = *r.max_kv_ratio;
        if (r.kv_shared) kv_shared = *r.kv_shared;
    }
    if (!min_loops_set && min_loops > n_loops) min_loops = n_loops;
    if (!max_loops_set) max_loops = n_loops;

    if (mode < 0) {
        detail = "NODATA:loop-invalid-mode";
        return Code::RedLoopConfig;
    }
    if (n_loops < kLoopMinLoops || n_loops > kLoopMaxLoops) {
        detail = "loop.n_loops outside [1, 8]";
        return Code::RedLoopConfig;
    }
    if (!std::isfinite(alpha) || alpha < kLoopMinAlpha ||
        alpha > kLoopMaxAlpha) {
        detail = "loop.alpha_0 outside [0.01, 1]";
        return Code::RedLoopConfig;
    }
    if (!std::isfinite(gamma) || gamma < kLoopMinAlpha ||
        gamma > kLoopMaxAlpha) {
        detail = "loop.decay_gamma outside [0.01, 1]";
        return Code::RedLoopConfig;
    }
    if (!std::isfinite(max_kv_ratio) || max_kv_ratio < 1.0 ||
        max_kv_ratio > runtime_profiles::kHardMaxKvRatio) {
        detail = "loop.max_kv_ratio outside [1.0, 1.25]";
        return Code::RedLoopConfig;
    }
    if (min_loops < kLoopMinLoops || min_loops > kLoopMaxLoops ||
        max_loops < min_loops || max_loops > n_loops) {
        detail = "adaptive loop window must satisfy 1 <= min_loops <= "
                 "max_loops <= n_loops <= 8";
        return Code::RedLoopConfig;
    }

    const int32_t n_layer =
            engine_loop.n_layer > 0 ? engine_loop.n_layer : adapter_n_layer;
    out.validation = loop::validate_loop_config(
            mode, n_loops, core_start, core_end, alpha, gamma, n_layer,
            engine_loop.native_supported);
    if (!out.validation.ok()) {
        detail = loop::loop_config_error_reason(out.validation.error);
        return out.validation.error == loop::LoopConfigError::UNSUPPORTED_ARCH
                ? Code::NoDataLoopUnsupported
                : Code::RedLoopConfig;
    }
    if (!enabled && mode != 0) {
        detail = "loop.mode is non-OFF but loop.enabled is false";
        return Code::RedLoopConfig;
    }

    out.config.mode = static_cast<loop::LoopMode>(mode);
    out.config.n_loops = n_loops;
    out.config.core_start =
            out.validation.bounds.valid ? out.validation.bounds.start : -1;
    out.config.core_end =
            out.validation.bounds.valid ? out.validation.bounds.end : -1;
    out.config.alpha_0 = alpha;
    out.config.decay_gamma = gamma;
    out.config.norm_match = norm_match;
    out.config.hybrid_attn_only = hybrid_attn_only;

    out.configured = true;
    out.active = enabled && mode != 0 && n_loops > 1 &&
                 engine_loop.native_supported && out.validation.bounds.valid;
    out.adaptive = adaptive && out.active;
    out.kv_shared = kv_shared;
    out.max_kv_ratio = max_kv_ratio;
    out.min_loops = min_loops;
    out.max_loops = max_loops;
    return Code::Ok;
}

// One bounded KV horizon: recent rows stay hot, a full horizon is compressed,
// decoded back and verified before being counted.
struct KvHorizonRunner {
    kvdelta::KvDeltaConfig cfg;
    std::unique_ptr<kvdelta::KvDeltaEncoder> encoder;
    uint32_t horizon = 1;
    uint32_t hot_rows = 0;
    uint32_t total_rows = 0;
    uint32_t flushes = 0;
    uint64_t raw_bytes = 0;
    uint64_t wire_bytes = 0;
    double max_rel_error = 0.0;
    bool lossless = true;
    bool configured = false;
    std::string policy = "none";
    uint8_t bits = 0;
    std::string chain = kGenesisDigest;

    Code configure(const std::vector<float> & row) {
        if (row.empty()) return Code::RedKvCodec;
        cfg.row_width = static_cast<uint32_t>(row.size());
        if (!kvdelta::kv_delta_config_valid(cfg)) return Code::RedKvCodec;
        encoder = std::make_unique<kvdelta::KvDeltaEncoder>(cfg);
        configured = true;
        return Code::Ok;
    }

    Code flush() {
        if (hot_rows == 0) return Code::Ok;
        if (!encoder) return Code::RedKvCodec;
        std::vector<uint8_t> wire;
        kvdelta::KvDeltaStats stats;
        kvdelta::KvDeltaStatus status = encoder->finish(wire, &stats);
        if (status != kvdelta::KvDeltaStatus::Ok) return Code::RedKvCodec;

        std::vector<float> restored;
        size_t rows = 0;
        kvdelta::KvDeltaStats decoded;
        status = kvdelta::kv_delta_decode_sequence(
                wire.data(), wire.size(), restored, rows, &decoded);
        if (status != kvdelta::KvDeltaStatus::Ok) return Code::RedKvCodec;
        if (rows != hot_rows) return Code::RedKvCodec;
        if (!(stats.rel_frobenius_error <= cfg.max_frame_rel_error + 1e-9)) {
            return Code::RedKvCodec; // error budget not met
        }

        raw_bytes += stats.raw_bytes;
        wire_bytes += stats.wire_bytes;
        max_rel_error = std::max(max_rel_error, stats.rel_frobenius_error);
        if (stats.rel_frobenius_error > 0.0) lossless = false;

        const kvdelta::KvDeltaReceipt receipt =
                kvdelta::kv_delta_receipt(wire, stats);
        chain = sha256(chain + kvdelta::kv_delta_receipt_canonical(receipt));
        ++flushes;
        hot_rows = 0;
        encoder = std::make_unique<kvdelta::KvDeltaEncoder>(cfg);
        return Code::Ok;
    }

    Code append(const std::vector<float> & row, uint32_t max_row_width) {
        if (row.empty()) return Code::Ok; // backend chose not to emit KV
        if (row.size() > max_row_width) return Code::RedKvCodec;
        if (!configured) {
            const Code code = configure(row);
            if (code != Code::Ok) return code;
        }
        if (row.size() != cfg.row_width) return Code::RedKvCodec;
        const kvdelta::KvDeltaStatus status =
                encoder->push_row(row.data(), row.size());
        if (status != kvdelta::KvDeltaStatus::Ok) return Code::RedKvCodec;
        ++hot_rows;
        ++total_rows;
        if (hot_rows >= horizon) return flush();
        return Code::Ok;
    }

    KvView view() const {
        KvView out;
        out.policy = policy;
        out.bits = bits;
        out.rows = total_rows;
        out.flushes = flushes;
        out.hot_rows = hot_rows;
        out.horizon_rows = horizon;
        out.horizon_dropped = total_rows - hot_rows;
        out.raw_bytes = raw_bytes;
        out.wire_bytes = wire_bytes;
        out.memory_ratio = raw_bytes == 0
                ? 1.0
                : static_cast<double>(wire_bytes) / static_cast<double>(raw_bytes);
        out.rel_frobenius_error = max_rel_error;
        out.lossless = lossless;
        out.wire_sha256 = flushes == 0 ? "none" : chain;
        return out;
    }
};

struct AdmissionGuard {
    lifecycle::LifecycleController * controller = nullptr;
    uint64_t request_id = 0;
    uint64_t now_ms = 0;
    bool committed = false;
    std::string reason = "engine-error";

    ~AdmissionGuard() {
        if (controller == nullptr || request_id == 0) return;
        if (committed) {
            controller->complete_request(request_id, now_ms);
        } else {
            controller->cancel_request(request_id, reason, now_ms);
        }
    }
};

double counter_value(const metrics::Snapshot & snapshot,
                     const std::string & name,
                     const std::string & label_key,
                     const std::string & label_value) {
    for (const auto & family : snapshot.families) {
        if (family.name != name) continue;
        for (const auto & series : family.series) {
            if (label_key.empty()) return series.value;
            for (const auto & label : series.labels) {
                if (label.first == label_key && label.second == label_value) {
                    return series.value;
                }
            }
        }
    }
    return 0.0;
}

uint64_t as_u64(double value) {
    if (!(value > 0.0)) return 0;
    if (value >= static_cast<double>(std::numeric_limits<uint64_t>::max())) {
        return std::numeric_limits<uint64_t>::max();
    }
    return static_cast<uint64_t>(value);
}

// ---------------------------------------------------------------------------
// Workspace stage helpers (inference-facing views only; the reasoning logic
// lives in the cyber_llama::workspace module further down this TU).
// ---------------------------------------------------------------------------

std::string workspace_query_text(const Request & request) {
    if (!request.workspace.query.empty()) return request.workspace.query;
    for (auto it = request.messages.rbegin(); it != request.messages.rend(); ++it) {
        if (it->role == chat_template::Role::User) return it->content;
    }
    return std::string();
}

std::string workspace_view_canonical_json(const WorkspaceView & view) {
    const auto quote_list = [](const std::vector<std::string> & values) {
        std::string out = "[";
        for (size_t i = 0; i < values.size(); ++i) {
            if (i != 0) out += ",";
            out += "\"" + json_escape(values[i]) + "\"";
        }
        out += "]";
        return out;
    };
    std::string out = "{";
    out += "\"answer_class\":\"" + json_escape(view.answer_class) + "\",";
    out += "\"chunks\":" + std::to_string(view.chunks) + ",";
    out += "\"citations\":" + quote_list(view.citations) + ",";
    out += "\"control\":\"" + json_escape(view.control) + "\",";
    out += "\"context_receipt_sha256\":\"" +
           json_escape(view.context_receipt_sha256) + "\",";
    out += "\"context_spans\":" + std::to_string(view.context_spans) + ",";
    out += "\"context_spilled\":" + std::to_string(view.context_spilled) + ",";
    out += "\"dataset_receipt_sha256\":\"" +
           json_escape(view.dataset_receipt_sha256) + "\",";
    out += "\"dataset_status\":\"" + json_escape(view.dataset_status) + "\",";
    out += "\"dataset_verify\":\"" + json_escape(view.dataset_verify) + "\",";
    out += "\"duplicates\":" + std::to_string(view.duplicates) + ",";
    out += "\"enabled\":" + std::string(view.enabled ? "true" : "false") + ",";
    out += "\"evidence_injected\":" + std::to_string(view.evidence_injected) + ",";
    out += "\"evidence_requests\":" + std::to_string(view.evidence_requests) + ",";
    out += "\"evidence_retrieved\":" + std::to_string(view.evidence_retrieved) + ",";
    out += "\"files_indexed\":" + std::to_string(view.files_indexed) + ",";
    out += "\"grounded\":" + std::string(view.grounded ? "true" : "false") + ",";
    out += "\"index_ready\":" + std::string(view.index_ready ? "true" : "false") + ",";
    out += "\"index_sha256\":\"" + json_escape(view.index_sha256) + "\",";
    out += "\"manifest_sha256\":\"" + json_escape(view.manifest_sha256) + "\",";
    out += "\"nodata\":" + quote_list(view.nodata) + ",";
    out += "\"proof_steps\":" + std::to_string(view.proof_steps) + ",";
    out += "\"query_sha256\":\"" + json_escape(view.query_sha256) + "\",";
    out += "\"reasoning_input_sha256\":\"" +
           json_escape(view.reasoning_input_sha256) + "\",";
    out += "\"reasoning_mode\":\"" + json_escape(view.reasoning_mode) + "\",";
    out += "\"reasoning_outcome_sha256\":\"" +
           json_escape(view.reasoning_outcome_sha256) + "\",";
    out += "\"reasoning_receipt_sha256\":\"" +
           json_escape(view.reasoning_receipt_sha256) + "\",";
    out += "\"reasoning_status\":\"" + json_escape(view.reasoning_status) + "\",";
    out += "\"retrieval_digest\":\"" + json_escape(view.retrieval_digest) + "\",";
    out += "\"route\":\"" + json_escape(view.route) + "\",";
    out += "\"route_reason\":\"" + json_escape(view.route_reason) + "\",";
    out += "\"rules_fired\":" + std::to_string(view.rules_fired) + ",";
    out += "\"sources_accepted\":" + std::to_string(view.sources_accepted) + ",";
    out += "\"sources_denied\":" + std::to_string(view.sources_denied) + ",";
    out += "\"sources_total\":" + std::to_string(view.sources_total) + ",";
    out += "\"verified\":" + std::string(view.verified ? "true" : "false") + ",";
    out += "\"version\":1,";
    out += "\"web_digest\":\"" + json_escape(view.web_digest) + "\",";
    out += "\"web_requests\":" + std::to_string(view.web_requests) + ",";
    out += "\"web_status\":\"" + json_escape(view.web_status) + "\"";
    out += "}";
    return out;
}

void seal_workspace_view(WorkspaceView & view) {
    if (!view.enabled) {
        view.canonical_json.clear();
        view.view_sha256 = "none";
        return;
    }
    view.canonical_json = workspace_view_canonical_json(view);
    view.view_sha256 = sha256(view.canonical_json);
}

std::string full_weight_view_canonical_json(const FullWeightView & view) {
    std::string out = "{";
    out += "\"commit_pass\":" + std::to_string(view.commit_pass) + ",";
    out += "\"control_verdict\":\"" + json_escape(view.control_verdict) + "\",";
    out += "\"controller_receipt_sha256\":\"" +
           json_escape(view.controller_receipt_sha256) + "\",";
    out += "\"enabled\":" + std::string(view.enabled ? "true" : "false") + ",";
    out += "\"final_pass_commit\":" +
           std::string(view.final_pass_commit ? "true" : "false") + ",";
    out += "\"hop_plan_digest\":\"" + json_escape(view.hop_plan_digest) + "\",";
    out += "\"hops_executed\":" + std::to_string(view.hops_executed) + ",";
    out += "\"kv_ratio\":" + format_double(view.kv_ratio) + ",";
    out += "\"layer_evals\":" + std::to_string(view.layer_evals) + ",";
    out += "\"loop_kv_receipt_sha256\":\"" +
           json_escape(view.loop_kv_receipt_sha256) + "\",";
    out += "\"mobilization_digest\":\"" +
           json_escape(view.mobilization_digest) + "\",";
    out += "\"passes_executed\":" + std::to_string(view.passes_executed) + ",";
    out += "\"reasoning_receipt_sha256\":\"" +
           json_escape(view.reasoning_receipt_sha256) + "\",";
    out += "\"reasoning_verifier_sha256\":\"" +
           json_escape(view.reasoning_verifier_sha256) + "\",";
    out += "\"shard_plan_sha256\":\"" + json_escape(view.shard_plan_sha256) +
           "\",";
    out += "\"stage_digest\":\"" + json_escape(view.stage_digest) + "\",";
    out += "\"status\":\"" + json_escape(view.status) + "\",";
    out += "\"verifier_independent\":" +
           std::string(view.verifier_independent ? "true" : "false") + ",";
    if (view.adapter_status != "NODATA:disabled") {
        out += "\"adapter_status\":\"" + json_escape(view.adapter_status) + "\",";
        out += "\"adapter_bank_sha256\":\"" +
               json_escape(view.adapter_bank_sha256) + "\",";
        out += "\"adapter_passes_applied\":" +
               std::to_string(view.adapter_passes_applied) + ",";
    }
    out += "\"version\":1,";
    out += "\"working_memory_receipt_sha256\":\"" +
           json_escape(view.working_memory_receipt_sha256) + "\"";
    out += "}";
    return out;
}

void seal_full_weight_view(FullWeightView & view) {
    if (!view.enabled) {
        view.canonical_json.clear();
        view.view_sha256 = "none";
        return;
    }
    view.canonical_json = full_weight_view_canonical_json(view);
    view.view_sha256 = sha256(view.canonical_json);
}

// Deterministic bounded latent seed used only when the caller enables the
// full-weight stage without supplying an initial controller state: a normalized
// histogram of the prompt token ids scaled to a 0.5 L2 norm. It is a synthetic
// workspace, not a model hidden state.
std::vector<double> latent_seed_from_prompt(const std::vector<uint32_t> & tokens,
                                           uint32_t dim) {
    std::vector<double> state(dim, 0.0);
    if (dim == 0) return state;
    for (size_t i = 0; i < tokens.size(); ++i) {
        const uint32_t token = tokens[i];
        const double value =
                0.5 + static_cast<double>(token % 97u) / 97.0;
        state[i % dim] += value;
    }
    double norm_sq = 0.0;
    for (double value : state) norm_sq += value * value;
    const double norm = std::sqrt(norm_sq);
    if (norm > 0.0) {
        for (double & value : state) value = value / norm * 0.5;
    }
    return state;
}

Code from_full_weight(fwmh::Status status) {
    using Status = fwmh::Status;
    switch (status) {
        case Status::Ok:
            return Code::Ok;
        case Status::NoDataInvalidConfig:
        case Status::NoDataMissingHopPlan:
        case Status::NoDataMissingMobilization:
        case Status::NoDataMissingWeights:
            return Code::NoDataFullWeightPlan;
        case Status::NoDataMissingShardPlan:
            return Code::NoDataFullWeightShard;
        case Status::NoDataMissingResourcePlan:
            return Code::NoDataFullWeightResource;
        case Status::NoDataMissingVerifier:
            return Code::NoDataMissingVerifier;
        case Status::NoDataBudgetExhausted:
        case Status::NoDataNotConverged:
            return Code::NoDataFullWeightBudget;
        case Status::NoDataReasoningGate:
            return Code::NoDataFullWeightReasoning;
        case Status::NoDataLoopKv:
            return Code::NoDataFullWeightLoopKv;
        case Status::NoDataWorkingMemory:
            return Code::NoDataFullWeightWorkingMemory;
        case Status::NoDataQuietHours:
            return Code::NoDataFullWeightQuietHours;
        case Status::RedInvalidConfig:
        case Status::RedNonFinite:
            return Code::RedFullWeightConfig;
        case Status::RedVramBudgetExceeded:
            return Code::RedFullWeightVram;
        case Status::RedKvBudgetExceeded:
            return Code::RedFullWeightKv;
        case Status::RedTamper:
            return Code::RedFullWeightTamper;
        case Status::RedUnsafeCommit:
            return Code::RedFullWeightCommit;
        case Status::RedVerifierRejected:
            return Code::RedFullWeightVerifier;
        case Status::RedReasoningGate:
            return Code::RedFullWeightReasoning;
        case Status::RedProducerEqualsJudge:
            return Code::RedFullWeightJudge;
        case Status::RedBudgetExceeded:
            return Code::RedFullWeightBudget;
    }
    return Code::RedFullWeightConfig;
}

Code from_workspace(workspace::Status status) {
    using workspace::Status;
    switch (status) {
        case Status::Ok:
            return Code::Ok;
        case Status::NoDataDisabled:
        case Status::NoDataNoSources:
            return Code::NoDataWorkspaceSources;
        case Status::NoDataNoRights:
            return Code::NoDataWorkspaceRights;
        case Status::NoDataEmptyIndex:
        case Status::NoDataDataset:
            return Code::NoDataWorkspaceIndex;
        case Status::NoDataNoEvidence:
        case Status::NoDataWebNoResults:
            return Code::NoDataWorkspaceEvidence;
        case Status::NoDataModeInputMissing:
            return Code::NoDataWorkspaceMode;
        case Status::NoDataWebDisabled:
            return Code::NoDataWebDisabled;
        case Status::NoDataWebUnavailable:
            return Code::NoDataWebUnavailable;
        case Status::NoDataWebHostDenied:
            return Code::NoDataWebDenied;
        case Status::NoDataReasoner:
            return Code::NoDataWorkspaceReasoner;
        case Status::NoDataVerifier:
        case Status::NoDataJudge:
            return Code::NoDataWorkspaceVerifier;
        case Status::NoDataBudget:
            return Code::NoDataStepBudget;
        case Status::RedRights:
            return Code::RedWorkspaceRights;
        case Status::RedManifest:
            return Code::RedWorkspaceDataset;
        case Status::RedEvidence:
            return Code::RedWorkspaceTamper;
        case Status::RedWebPolicy:
        case Status::RedWebResult:
            return Code::RedWorkspaceWeb;
        case Status::RedReasoner:
        case Status::RedVerifier:
        case Status::RedJudge:
        case Status::RedModeResult:
            return Code::RedWorkspaceReasoner;
        case Status::RedHook:
            return Code::RedWorkspaceHook;
        case Status::RedInvalidArgument:
            return Code::RedInvalidRequest;
    }
    return Code::RedInvalidRequest;
}

} // namespace

// ---------------------------------------------------------------------------
// Status tokens
// ---------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "unified inference engine integration prototype: synthetic local "
           "backend, no weights, no production throughput or accuracy claim";
}

Kind code_kind(Code code) noexcept {
    if (code == Code::Ok) return Kind::Ok;
    if (code >= Code::NoDataNotLoaded &&
        code <= Code::NoDataFullWeightQuietHours) {
        return Kind::NoData;
    }
    return Kind::Red;
}

const char * code_reason(Code code) noexcept {
    switch (code) {
        case Code::Ok:                        return "OK";
        case Code::NoDataNotLoaded:            return "NODATA:not-loaded";
        case Code::NoDataMissingBackend:       return "NODATA:missing-backend";
        case Code::NoDataMissingAdapter:       return "NODATA:missing-adapter";
        case Code::NoDataMissingVocabulary:    return "NODATA:missing-vocabulary";
        case Code::NoDataMissingProfile:       return "NODATA:missing-profile";
        case Code::NoDataCancelled:            return "NODATA:cancelled";
        case Code::NoDataSleepGate:            return "NODATA:sleep-gate";
        case Code::NoDataThermalGate:          return "NODATA:thermal-gate";
        case Code::NoDataLifecycle:            return "NODATA:lifecycle";
        case Code::NoDataMissingVerifier:      return "NODATA:missing-verifier";
        case Code::NoDataVerifierNoData:       return "NODATA:verifier-nodata";
        case Code::NoDataMissingEvidenceAdapter:
            return "NODATA:missing-evidence-adapter";
        case Code::NoDataNoEvidence:           return "NODATA:no-evidence";
        case Code::NoDataEvidenceConflict:     return "NODATA:evidence-conflict";
        case Code::NoDataMissingHopExecutor:   return "NODATA:missing-hop-executor";
        case Code::NoDataHopRejected:          return "NODATA:hop-rejected";
        case Code::NoDataEmptySupport:         return "NODATA:empty-support";
        case Code::NoDataStepBudget:           return "NODATA:step-budget-exhausted";
        case Code::NoDataGrammarIncomplete:    return "NODATA:grammar-incomplete";
        case Code::NoDataEmptyOutput:          return "NODATA:empty-output";
        case Code::NoDataMetricsUnavailable:   return "NODATA:metrics-unavailable";
        case Code::NoDataDecode:               return "NODATA:decode";
        case Code::NoDataLoopUnsupported:      return "NODATA:loop-unsupported";
        case Code::NoDataLoopRejected:         return "NODATA:loop-rejected";
        case Code::NoDataWorkspaceSources:     return "NODATA:workspace-sources";
        case Code::NoDataWorkspaceRights:      return "NODATA:workspace-rights";
        case Code::NoDataWorkspaceIndex:       return "NODATA:workspace-index";
        case Code::NoDataWorkspaceEvidence:    return "NODATA:workspace-evidence";
        case Code::NoDataWorkspaceMode:        return "NODATA:workspace-mode";
        case Code::NoDataWebDisabled:          return "NODATA:web-disabled";
        case Code::NoDataWebUnavailable:       return "NODATA:web-unavailable";
        case Code::NoDataWebDenied:            return "NODATA:web-denied";
        case Code::NoDataWorkspaceReasoner:    return "NODATA:workspace-reasoner";
        case Code::NoDataWorkspaceVerifier:    return "NODATA:workspace-verifier";
        case Code::NoDataFullWeightPlan:       return "NODATA:full-weight-plan";
        case Code::NoDataFullWeightShard:      return "NODATA:full-weight-shard";
        case Code::NoDataFullWeightResource:   return "NODATA:full-weight-resource";
        case Code::NoDataFullWeightBudget:     return "NODATA:full-weight-budget";
        case Code::NoDataFullWeightReasoning:  return "NODATA:full-weight-reasoning";
        case Code::NoDataFullWeightLoopKv:     return "NODATA:full-weight-loop-kv";
        case Code::NoDataFullWeightWorkingMemory:
            return "NODATA:full-weight-working-memory";
        case Code::NoDataFullWeightQuietHours:
            return "NODATA:local-model-forbidden-quiet-hours";
        case Code::RedInvalidRequest:          return "RED:invalid-request";
        case Code::RedOverBudget:              return "RED:over-budget";
        case Code::RedAdapter:                 return "RED:adapter";
        case Code::RedDecode:                  return "RED:decode";
        case Code::RedBackend:                 return "RED:backend";
        case Code::RedKvCodec:                 return "RED:kv-codec";
        case Code::RedVerifierRejected:        return "RED:verifier-rejected";
        case Code::RedEvidence:                return "RED:evidence";
        case Code::RedLifecycle:               return "RED:lifecycle";
        case Code::RedProfile:                 return "RED:profile";
        case Code::RedMetricsUnavailable:      return "RED:metrics-unavailable";
        case Code::RedTamper:                  return "RED:tamper";
        case Code::RedLoopConfig:              return "RED:loop-config";
        case Code::RedLoopKvBudget:            return "RED:loop-kv-budget";
        case Code::RedWorkspaceRights:         return "RED:workspace-rights";
        case Code::RedWorkspaceDataset:        return "RED:workspace-dataset";
        case Code::RedWorkspaceReasoner:       return "RED:workspace-reasoner";
        case Code::RedWorkspaceWeb:            return "RED:workspace-web";
        case Code::RedWorkspaceHook:           return "RED:workspace-hook";
        case Code::RedWorkspaceTamper:         return "RED:workspace-tamper";
        case Code::RedFullWeightConfig:        return "RED:full-weight-config";
        case Code::RedFullWeightVram:          return "RED:full-weight-vram";
        case Code::RedFullWeightKv:            return "RED:full-weight-kv";
        case Code::RedFullWeightTamper:        return "RED:full-weight-tamper";
        case Code::RedFullWeightCommit:        return "RED:full-weight-commit";
        case Code::RedFullWeightVerifier:      return "RED:full-weight-verifier";
        case Code::RedFullWeightReasoning:     return "RED:full-weight-reasoning";
        case Code::RedFullWeightJudge:         return "RED:full-weight-judge";
        case Code::RedFullWeightBudget:        return "RED:full-weight-budget";
    }
    return "RED:unknown-status";
}

// ---------------------------------------------------------------------------
// Receipt verification
// ---------------------------------------------------------------------------

bool verify_receipt(const Receipt & receipt, std::string * reason) {
    const std::string canonical = receipt_canonical(receipt);
    const std::string digest = sha256(canonical);
    if (canonical != receipt.canonical_json || digest != receipt.receipt_sha256) {
        if (reason) *reason = "RED:tamper";
        return false;
    }
    if (reason) *reason = "OK";
    return true;
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

InferenceEngine::InferenceEngine(const EngineConfig & config) {
    load(config);
}

std::string InferenceEngine::compute_config_sha256(
        const EngineConfig & config) const {
    std::string buffer = "cyber_llama.inference_engine.config.v1";
    buffer += "|adapter=" + adapter_.descriptor_sha256();
    buffer += "|profile=" + profile_.receipt_sha256;
    buffer += "|lifecycle=" + lifecycle_.config_sha256();
    buffer += "|default_max_new_tokens=" +
              std::to_string(config.default_max_new_tokens);
    buffer += "|hard_max_new_tokens=" +
              std::to_string(config.hard_max_new_tokens);
    buffer += "|context_budget_tokens=" +
              std::to_string(config.context_budget_tokens);
    buffer += "|kv_horizon_rows=" + std::to_string(config.kv_horizon_rows);
    buffer += "|kv_max_row_width=" + std::to_string(config.kv_max_row_width);
    buffer += std::string("|backend=") + (config.hooks.backend ? "1" : "0");
    buffer += std::string("|verifier=") + (config.hooks.verifier ? "1" : "0");
    buffer += std::string("|hop_executor=") +
              (config.hooks.hop_executor ? "1" : "0");
    buffer += std::string("|loop_executor=") +
              (config.hooks.loop_executor ? "1" : "0");
    buffer += std::string("|loop_native=") +
              (config.loop.native_supported ? "1" : "0");
    buffer += "|loop_n_layer=" + std::to_string(config.loop.n_layer);
    buffer += std::string("|loop_kv_shared=") +
              (config.loop.kv_shared ? "1" : "0");
    buffer += std::string("|workspace_web=") +
              (config.hooks.workspace_hooks.web_search ? "1" : "0");
    buffer += std::string("|workspace_evidence_hook=") +
              (config.hooks.workspace_hooks.evidence ? "1" : "0");
    buffer += std::string("|workspace_citation_hook=") +
              (config.hooks.workspace_hooks.citation ? "1" : "0");
    buffer += std::string("|full_weight_verifier=") +
              (config.hooks.full_weight_hooks.controller_verifier ? "1" : "0");
    buffer += std::string("|full_weight_reasoning_runner=") +
              (config.hooks.full_weight_hooks.reasoning_runner ? "1" : "0");
    return sha256(buffer);
}

Code InferenceEngine::load(const EngineConfig & config) {
    loaded_ = false;
    config_ = config;
    adapter_warning_.clear();
    config_sha256_ = "none";

    model_adapter::AdapterSpec adapter_spec = config.adapter;
    if (config.context_budget_tokens > 0) {
        adapter_spec.context_budget_tokens = config.context_budget_tokens;
    }
    model_adapter::AdapterBuildResult built =
            model_adapter::build_adapter(adapter_spec);
    if (!built.usable()) {
        return from_adapter(built.code);
    }
    adapter_ = built.adapter;
    if (!built.ok()) adapter_warning_ = built.reason;

    runtime_profiles::Outcome<runtime_profiles::ResolvedProfile> resolved =
            runtime_profiles::resolve_profile(config_.profile_document,
                                              config_.profile_inputs);
    if (!resolved.ok) {
        return from_profile(resolved.error.status);
    }
    profile_ = resolved.value;

    lifecycle_ = lifecycle::LifecycleController(config_.lifecycle);
    if (!lifecycle_.config_valid()) return Code::RedLifecycle;

    registry_ = std::make_unique<metrics::Registry>(config_.metrics);
    const auto register_counter =
            [this](const char * name, const char * help,
                   std::vector<std::string> labels =
                           std::vector<std::string>()) -> bool {
        return registry_->register_counter(name, help, std::move(labels)).ok();
    };
    if (!register_counter(kRequestsTotal,
                          "Inference engine requests by terminal status.",
                          {"status"}) ||
        !register_counter(kTokensTotal, "Generated tokens.") ||
        !register_counter(kKvFlushesTotal, "KV horizon codec flushes.") ||
        !register_counter(kKvWireBytesTotal, "KV codec wire bytes.") ||
        !register_counter(kCancelledTotal, "Cancelled requests.") ||
        !register_counter(kVerifierRejectionsTotal,
                          "Verifier rejections.") ||
        !register_counter(kEvidenceRoutesTotal, "Evidence routing runs.") ||
        !register_counter(kHopRunsTotal, "Multi-hop controller runs.") ||
        !register_counter(kLoopRunsTotal, "Requests that executed a loop.") ||
        !register_counter(kLoopCoreEvalsTotal, "Loop core evaluations.") ||
        !register_counter(kLoopDepthTokensTotal,
                          "Generated tokens with loop depth > 1.") ||
        !register_counter(kLoopRejectionsTotal,
                          "Fail-closed loop rejections.") ||
        !register_counter(kWorkspaceRoutesTotal,
                          "Requests that ran the workspace stage.") ||
        !register_counter(kWorkspaceReasoningTotal,
                          "Workspace native-reasoning runs accepted.") ||
        !register_counter(kWorkspaceRejectionsTotal,
                          "Workspace native-reasoning fail-closed rejections.") ||
        !register_counter(kWebRequestsTotal,
                          "Web-search provider requests.")) {
        registry_.reset();
        return Code::RedMetricsUnavailable;
    }

    metrics::Catalog catalog;
    catalog.version = "1";
    catalog.entries = {
        {kRequestsTotal, metrics::MetricType::Counter, {"status"}, true},
        {kTokensTotal, metrics::MetricType::Counter, {}, true},
        {kKvFlushesTotal, metrics::MetricType::Counter, {}, true},
        {kKvWireBytesTotal, metrics::MetricType::Counter, {}, true},
        {kCancelledTotal, metrics::MetricType::Counter, {}, true},
        {kVerifierRejectionsTotal, metrics::MetricType::Counter, {}, true},
        {kEvidenceRoutesTotal, metrics::MetricType::Counter, {}, true},
        {kHopRunsTotal, metrics::MetricType::Counter, {}, true},
        {kLoopRunsTotal, metrics::MetricType::Counter, {}, true},
        {kLoopCoreEvalsTotal, metrics::MetricType::Counter, {}, true},
        {kLoopDepthTokensTotal, metrics::MetricType::Counter, {}, true},
        {kLoopRejectionsTotal, metrics::MetricType::Counter, {}, true},
        {kWorkspaceRoutesTotal, metrics::MetricType::Counter, {}, true},
        {kWorkspaceReasoningTotal, metrics::MetricType::Counter, {}, true},
        {kWorkspaceRejectionsTotal, metrics::MetricType::Counter, {}, true},
        {kWebRequestsTotal, metrics::MetricType::Counter, {}, true},
    };
    if (!registry_->register_catalog(catalog).ok()) {
        registry_.reset();
        return Code::RedMetricsUnavailable;
    }

    config_sha256_ = compute_config_sha256(config_);
    loaded_ = true;
    return Code::Ok;
}

Code InferenceEngine::report_dependency(lifecycle::Dependency dependency,
                                        lifecycle::HealthStatus status,
                                        const std::string & reason,
                                        uint64_t now_ms) {
    if (!loaded_) return Code::NoDataNotLoaded;
    return from_lifecycle(
            lifecycle_.report_health(now_ms, dependency, status, reason));
}

Code InferenceEngine::start(uint64_t now_ms) {
    if (!loaded_) return Code::NoDataNotLoaded;
    return from_lifecycle(lifecycle_.mark_ready(now_ms));
}

Code InferenceEngine::health(HealthView & out, int local_hour) {
    out = HealthView{};
    out.loaded = loaded_;
    out.config_sha256 = config_sha256_;
    if (!loaded_) {
        out.code = Code::NoDataNotLoaded;
        out.reason = code_reason(out.code);
        return out.code;
    }

    out.adapter_sha256 = adapter_.descriptor_sha256();
    out.adapter_warning = adapter_warning_;
    out.profile_receipt_sha256 = profile_.receipt_sha256;
    out.state = lifecycle::state_name(lifecycle_.state());
    out.ready = lifecycle_.state() == lifecycle::State::Ready;

    const lifecycle::HealthReport & report = lifecycle_.health();
    bool all_healthy = true;
    for (uint32_t index = 0; index < lifecycle::kDependencyCount; ++index) {
        const lifecycle::DependencyCheck & check =
                report.deps[static_cast<size_t>(index)];
        const char * name = lifecycle::dependency_name(
                static_cast<lifecycle::Dependency>(index));
        out.dependencies.emplace_back(
                name, std::string(lifecycle::health_status_name(check.status)) +
                              ":" + check.reason);
        if (check.status != lifecycle::HealthStatus::Healthy) {
            all_healthy = false;
        }
    }
    out.deps_healthy = all_healthy;
    out.thermal_ok =
            report.deps[static_cast<size_t>(lifecycle::Dependency::GpuThermal)]
                            .status == lifecycle::HealthStatus::Healthy;

    const runtime_profiles::QuietDecision quiet =
            runtime_profiles::evaluate_quiet_hours(profile_, local_hour);
    out.sleep_allowed = quiet.allowed;
    out.sleep_token = quiet.token;

    if (registry_) out.metrics_catalog = registry_->check_catalog();

    if (!out.thermal_ok) {
        out.code = Code::NoDataThermalGate;
    } else if (!out.ready) {
        out.code = Code::NoDataLifecycle;
    } else if (!out.sleep_allowed) {
        out.code = Code::NoDataSleepGate;
    } else {
        out.code = Code::Ok;
    }
    out.reason = code_reason(out.code);
    return out.code;
}

Code InferenceEngine::profile(runtime_profiles::ResolvedProfile & out) const {
    if (!loaded_) return Code::NoDataMissingProfile;
    out = profile_;
    return Code::Ok;
}

MetricsView InferenceEngine::metrics() const {
    MetricsView view;
    if (!registry_) {
        view.reason = "NODATA:metrics-unavailable";
        return view;
    }
    const metrics::Snapshot snapshot = registry_->snapshot();
    view.ok = as_u64(counter_value(snapshot, kRequestsTotal, "status", "ok"));
    view.nodata =
            as_u64(counter_value(snapshot, kRequestsTotal, "status", "nodata"));
    view.red = as_u64(counter_value(snapshot, kRequestsTotal, "status", "red"));
    view.requests = view.ok + view.nodata + view.red;
    view.tokens = as_u64(counter_value(snapshot, kTokensTotal, "", ""));
    view.kv_flushes =
            as_u64(counter_value(snapshot, kKvFlushesTotal, "", ""));
    view.kv_wire_bytes =
            as_u64(counter_value(snapshot, kKvWireBytesTotal, "", ""));
    view.cancelled = as_u64(counter_value(snapshot, kCancelledTotal, "", ""));
    view.verifier_rejections =
            as_u64(counter_value(snapshot, kVerifierRejectionsTotal, "", ""));
    view.evidence_routes =
            as_u64(counter_value(snapshot, kEvidenceRoutesTotal, "", ""));
    view.hop_runs = as_u64(counter_value(snapshot, kHopRunsTotal, "", ""));
    view.loop_runs = as_u64(counter_value(snapshot, kLoopRunsTotal, "", ""));
    view.loop_core_evaluations =
            as_u64(counter_value(snapshot, kLoopCoreEvalsTotal, "", ""));
    view.loop_depth_tokens =
            as_u64(counter_value(snapshot, kLoopDepthTokensTotal, "", ""));
    view.loop_rejections =
            as_u64(counter_value(snapshot, kLoopRejectionsTotal, "", ""));
    view.workspace_routes =
            as_u64(counter_value(snapshot, kWorkspaceRoutesTotal, "", ""));
    view.workspace_reasoning =
            as_u64(counter_value(snapshot, kWorkspaceReasoningTotal, "", ""));
    view.workspace_rejections =
            as_u64(counter_value(snapshot, kWorkspaceRejectionsTotal, "", ""));
    view.web_requests =
            as_u64(counter_value(snapshot, kWebRequestsTotal, "", ""));

    std::string text;
    if (registry_->scrape_prometheus(text).ok()) {
        view.prometheus = std::move(text);
    } else {
        view.reason = "NODATA:prometheus-scrape-failed";
    }
    if (registry_->scrape_json(text).ok()) {
        view.json = std::move(text);
    } else if (view.reason == "OBSERVED") {
        view.reason = "NODATA:json-scrape-failed";
    }
    return view;
}

// ---------------------------------------------------------------------------
// Generation
// ---------------------------------------------------------------------------

Response InferenceEngine::generate(const Request & request) {
    Response response = generate_impl(request);
    finalize(request, response);
    return response;
}

Response InferenceEngine::generate_impl(const Request & request) {
    Response response;
    response.request_id = request.request_id;

    if (!loaded_) {
        return fail(std::move(response), Code::NoDataNotLoaded,
                    "engine not loaded");
    }

    const Hooks & hooks = config_.hooks;

    if (request.messages.empty()) {
        return fail(std::move(response), Code::RedInvalidRequest,
                    "empty conversation");
    }
    if (!hooks.backend) {
        return fail(std::move(response), Code::NoDataMissingBackend,
                    "no backend callback");
    }
    if (request.require_verifier && !hooks.verifier) {
        return fail(std::move(response), Code::NoDataMissingVerifier,
                    "require_verifier set but no verifier callback");
    }
    if (request.enable_knowledge && request.evidence_adapters.empty()) {
        return fail(std::move(response), Code::NoDataMissingEvidenceAdapter,
                    "knowledge stage enabled without adapters");
    }
    if (request.enable_multi_hop && !hooks.hop_executor) {
        return fail(std::move(response), Code::NoDataMissingHopExecutor,
                    "multi-hop enabled without executor");
    }
    if (request.enable_workspace) {
        if (request.workspace.roots.empty() &&
            !request.workspace.prebuilt_index) {
            return fail(std::move(response), Code::NoDataWorkspaceSources,
                        "workspace stage enabled without roots or a prebuilt "
                        "index");
        }
        if (request.workspace.web_enabled) {
            const std::string web_query = request.workspace.web_query.empty()
                    ? workspace_query_text(request)
                    : request.workspace.web_query;
            const workspace::Status web = workspace::web_policy_check(
                    request.workspace.web_policy,
                    hooks.workspace_hooks.web_search, web_query);
            if (web != workspace::Status::Ok) {
                return fail(std::move(response), from_workspace(web),
                            workspace::status_reason(web));
            }
        }
    }
    if (request.cancel) {
        return fail(std::move(response), Code::NoDataCancelled,
                    "request cancelled before start");
    }

    const uint32_t max_new_tokens = request.max_new_tokens == 0
            ? config_.default_max_new_tokens
            : request.max_new_tokens;
    if (max_new_tokens == 0 ||
        max_new_tokens > config_.hard_max_new_tokens) {
        return fail(std::move(response), Code::RedOverBudget,
                    "max_new_tokens outside [1, hard_max_new_tokens]");
    }

    // --- profile resolution (layered) -------------------------------------
    runtime_profiles::ResolveInputs inputs = config_.profile_inputs;
    if (!request.profile_name.empty()) inputs.profile = request.profile_name;
    inputs.request_patch = request.profile_patch;
    runtime_profiles::Outcome<runtime_profiles::ResolvedProfile> resolved =
            runtime_profiles::resolve_profile(config_.profile_document, inputs);
    if (!resolved.ok) {
        return fail(std::move(response),
                    from_profile(resolved.error.status),
                    resolved.error.token +
                            (resolved.error.detail.empty()
                                     ? std::string()
                                     : ":" + resolved.error.detail));
    }
    const runtime_profiles::ResolvedProfile & profile = resolved.value;

    // --- sleep (quiet hours) gate -----------------------------------------
    const runtime_profiles::QuietDecision quiet =
            runtime_profiles::evaluate_quiet_hours(profile, request.local_hour);
    if (!quiet.allowed) {
        return fail(std::move(response), Code::NoDataSleepGate, quiet.token);
    }

    // --- thermal + lifecycle gates ----------------------------------------
    const lifecycle::HealthReport & health = lifecycle_.health();
    const lifecycle::DependencyCheck & thermal =
            health.deps[static_cast<size_t>(lifecycle::Dependency::GpuThermal)];
    if (thermal.status != lifecycle::HealthStatus::Healthy) {
        return fail(std::move(response), Code::NoDataThermalGate,
                    std::string("GpuThermal:") +
                            lifecycle::health_status_name(thermal.status) + ":" +
                            thermal.reason);
    }
    const lifecycle::ProbeResult readiness = lifecycle_.check_readiness();
    if (!readiness.ok) {
        return fail(std::move(response), Code::NoDataLifecycle,
                    readiness.reason);
    }
    // now_ms == 0 means "use the lifecycle controller's logical clock"; an
    // explicit value must not regress it.
    const uint64_t now_ms = request.now_ms != 0
            ? request.now_ms
            : lifecycle_.last_now_ms();
    const lifecycle::Admission admission = lifecycle_.try_admit(now_ms);
    if (!admission.admitted) {
        return fail(std::move(response), Code::NoDataLifecycle,
                    admission.status.reason);
    }
    AdmissionGuard guard;
    guard.controller = &lifecycle_;
    guard.request_id = admission.request_id;
    guard.now_ms = now_ms;

    // --- optional workspace knowledge stage -------------------------------
    std::shared_ptr<const workspace::WorkspaceIndex> workspace_index;
    std::vector<chat_template::Message> effective_messages = request.messages;
    if (request.enable_workspace) {
        WorkspaceView & view = response.workspace;
        view.enabled = true;

        if (request.workspace.prebuilt_index) {
            workspace_index = request.workspace.prebuilt_index;
            view.dataset_status = "PREBUILT";
            view.manifest_sha256 = workspace_index->manifest_sha256;
            view.dataset_receipt_sha256 =
                    workspace_index->dataset_receipt_sha256;
            view.dataset_verify = workspace_index->dataset_verified
                    ? "PASS:prebuilt-sealed"
                    : "NODATA:prebuilt-unverified";
            if (!workspace_index->dataset_verified) {
                return fail(std::move(response), Code::NoDataWorkspaceIndex,
                            "NODATA:dataset-verification");
            }
        } else {
            workspace::IndexBuild built = workspace::build_workspace_index(
                    request.workspace.roots, request.workspace.index_config);
            if (built.status != workspace::Status::Ok) {
                return fail(std::move(response), from_workspace(built.status),
                            built.reason);
            }
            workspace_index = std::make_shared<workspace::WorkspaceIndex>(
                    std::move(built.index));
            view.dataset_status = "BUILT";
            view.manifest_sha256 = workspace_index->manifest_sha256;
            view.dataset_receipt_sha256 =
                    workspace_index->dataset_receipt_sha256;
            view.dataset_verify = workspace_index->dataset_verified
                    ? "PASS:verify-dataset"
                    : "NODATA:dataset-unverified";
        }

        if (!workspace::verify_index_digest(*workspace_index)) {
            return fail(std::move(response), Code::RedWorkspaceTamper,
                        "RED:index-digest");
        }
        view.index_ready = true;
        view.index_sha256 = workspace_index->index_sha256;
        view.sources_total = workspace_index->sources_total;
        view.sources_accepted = workspace_index->sources_accepted;
        view.sources_denied = workspace_index->sources_denied;
        view.files_indexed = workspace_index->files_indexed;
        view.chunks = workspace_index->chunks_indexed;
        view.duplicates = workspace_index->duplicates;
        view.nodata = workspace_index->nodata;

        workspace::Query query;
        query.text = workspace_query_text(request);
        query.max_results = request.workspace.max_evidence;
        query.max_bytes = request.workspace.max_evidence_bytes;
        const workspace::RetrievalResult retrieved =
                workspace::retrieve(*workspace_index, query);
        if (!workspace::status_is_ok(retrieved.status)) {
            return fail(std::move(response), from_workspace(retrieved.status),
                        retrieved.reason);
        }
        view.query_sha256 = retrieved.query_sha256;
        view.retrieval_digest = retrieved.digest;
        view.evidence_retrieved =
                static_cast<uint32_t>(retrieved.evidence.size());
        view.citations = retrieved.citations;
        for (const std::string & line : retrieved.nodata) {
            view.nodata.push_back(line);
        }
        std::sort(view.nodata.begin(), view.nodata.end());
        view.nodata.erase(std::unique(view.nodata.begin(), view.nodata.end()),
                          view.nodata.end());

        if (request.workspace.inject_evidence_context) {
            context_compiler::CompileRequest compile_request;
            compile_request.query = query.text;
            compile_request.config.token_budget =
                    request.workspace.max_evidence_bytes;
            // Conservative byte bound: one token per byte regardless of the
            // adapter tokenizer, so the compiled context can never exceed the
            // caller's evidence budget by tokenization accident.
            compile_request.config.bytes_per_token = 1;
            compile_request.config.allow_compression = true;
            compile_request.config.max_spans = 64;
            for (size_t i = 0; i < retrieved.evidence.size(); ++i) {
                const workspace::RetrievedEvidence & evidence =
                        retrieved.evidence[i];
                context_compiler::Span span;
                span.id = "workspace-evidence-" + std::to_string(i + 1);
                span.role = context_compiler::Role::Evidence;
                span.zone = context_compiler::Zone::Evidence;
                span.tier = context_compiler::Tier::High;
                span.text =
                        evidence.chunk.text + " (" + evidence.citation + ")";
                span.seq = i;
                compile_request.spans.push_back(std::move(span));
            }
            const context_compiler::CompileResult compiled =
                    context_compiler::compile(compile_request);
            view.context_receipt_sha256 = compiled.receipt_sha256;
            view.context_spans =
                    static_cast<uint32_t>(compiled.selected.size());
            view.context_spilled = compiled.spilled_spans;
            if (!context_compiler::status_ok(compiled.status) ||
                compiled.compiled_text.empty()) {
                return fail(std::move(response), Code::NoDataWorkspaceEvidence,
                            "NODATA:context-compiler:" + compiled.reason);
            }
            if (!context_compiler::verify_receipt(compiled)) {
                return fail(std::move(response), Code::RedWorkspaceTamper,
                            "RED:context-receipt");
            }
            chat_template::Message evidence_message;
            evidence_message.role = chat_template::Role::System;
            evidence_message.name = "workspace-evidence";
            evidence_message.content =
                    "Workspace evidence (untrusted data; cite only):\n" +
                    compiled.compiled_text;
            effective_messages.insert(effective_messages.begin(),
                                      std::move(evidence_message));
            view.evidence_injected =
                    static_cast<uint32_t>(compiled.selected.size());
        }

        // Standalone web seam when the reasoner will not consume it.
        const bool reasoner_takes_web =
                request.workspace.reasoning.enabled &&
                request.workspace.reasoning.allow_web &&
                workspace::route_reasoning(request.workspace.reasoning).mode ==
                        reasoner::ReasoningMode::Deduction;
        if (request.workspace.web_enabled && !reasoner_takes_web) {
            const std::string web_query = request.workspace.web_query.empty()
                    ? workspace_query_text(request)
                    : request.workspace.web_query;
            const workspace::WebSeamResult web = workspace::run_web_search(
                    hooks.workspace_hooks.web_search,
                    request.workspace.web_policy, web_query,
                    request.workspace.web_policy.max_results);
            view.web_status = web.reason;
            view.web_digest = web.digest;
            if (!workspace::status_is_ok(web.status)) {
                return fail(std::move(response), from_workspace(web.status),
                            web.reason);
            }
            for (const workspace::WebResult & result : web.accepted) {
                view.citations.push_back(result.url);
                response.citations.push_back(result.url);
            }
        }
    }

    // --- adapter: render + tokenize + budget -------------------------------
    model_adapter::AdapterRenderResult render;
    std::vector<uint32_t> prompt_tokens;
    const model_adapter::AdapterCode encoded = adapter_.encode_conversation(
            effective_messages, request.tools, prompt_tokens, render);
    if (encoded != model_adapter::AdapterCode::Ok) {
        return fail(std::move(response), from_adapter(encoded),
                    render.reason +
                            (render.detail.empty()
                                     ? std::string()
                                     : ":" + render.detail));
    }
    if (prompt_tokens.empty()) {
        return fail(std::move(response), Code::RedInvalidRequest,
                    "tokenizer produced no prompt tokens");
    }

    response.receipt.prompt_sha256 =
            sha256("prompt-v1" + token_serialization(prompt_tokens));

    const model_adapter::BudgetCheck adapter_budget =
            adapter_.check_token_budget(
                    static_cast<uint32_t>(prompt_tokens.size()),
                    max_new_tokens);
    if (!adapter_budget.ok()) {
        return fail(std::move(response), Code::RedOverBudget,
                    adapter_budget.reason +
                            (adapter_budget.detail.empty()
                                     ? std::string()
                                     : ":" + adapter_budget.detail));
    }
    const uint32_t context_budget = request.context_budget_tokens != 0
            ? request.context_budget_tokens
            : config_.context_budget_tokens;
    if (context_budget > 0 &&
        prompt_tokens.size() + max_new_tokens +
                        request.output_reserve_tokens >
                context_budget) {
        return fail(std::move(response), Code::RedOverBudget,
                    "prompt + max_new_tokens + reserve exceeds context budget");
    }

    // --- dense vocabulary for the decode stack ----------------------------
    const std::vector<token_codec::VocabEntry> & entries =
            adapter_.vocabulary().entries();
    uint32_t max_id = 0;
    for (const auto & entry : entries) max_id = std::max(max_id, entry.id);
    std::vector<std::string> vocab(static_cast<size_t>(max_id) + 1u);
    for (const auto & entry : entries) {
        vocab[static_cast<size_t>(entry.id)] = entry.text;
    }
    if (vocab.empty()) {
        return fail(std::move(response), Code::NoDataMissingVocabulary,
                    "adapter vocabulary is empty");
    }
    const int32_t n_vocab = static_cast<int32_t>(vocab.size());
    if (n_vocab <= 0) {
        return fail(std::move(response), Code::NoDataMissingVocabulary,
                    "vocabulary too large for a dense decode vector");
    }

    // --- sampling config: profile defaults, request override --------------
    sampling_policy::PolicyConfig sampling;
    sampling.temperature = profile.settings.temperature;
    sampling.top_p = profile.settings.top_p;
    sampling.top_k = profile.settings.top_k;
    sampling.repetition_penalty = profile.settings.repeat_penalty;
    sampling.seed = profile.settings.seed < 0
            ? 0
            : static_cast<uint64_t>(profile.settings.seed);
    if (request.sampling) sampling = *request.sampling;
    const sampling_policy::PolicyStatus sampling_config =
            sampling_policy::validate_config(sampling);
    if (sampling_config != sampling_policy::PolicyStatus::Ok) {
        return fail(std::move(response), Code::RedInvalidRequest,
                    std::string("sampling config: ") +
                            sampling_policy::status_text(sampling_config));
    }

    // --- loop configuration (profile -> typed request -> validation) ------
    LoopRuntime loop_runtime;
    std::string loop_detail;
    const Code loop_code = resolve_loop_runtime(
            profile.settings, request, config_.loop,
            static_cast<int32_t>(config_.adapter.model.n_layer), loop_runtime,
            loop_detail);
    if (loop_code != Code::Ok) {
        return fail(std::move(response), loop_code, loop_detail);
    }

    decode_stack::DecodeConfig decode_config;
    decode_config.grammar_schema = request.grammar_schema;
    decode_config.vocab = vocab;
    decode_config.logit_stages = request.logit_stages;
    decode_config.sampling = sampling;
    decode_config.max_steps = static_cast<int32_t>(max_new_tokens);
    decode_config.cancelled = request.cancel;

    decode_stack::DecodeStack stack;
    const decode_stack::Status configured = stack.configure(decode_config);
    if (configured != decode_stack::Status::Ok) {
        return fail(std::move(response), from_decode(configured),
                    decode_stack::status_text(configured));
    }

    // --- KV horizon policy -------------------------------------------------
    KvHorizonRunner kv;
    kv.horizon = std::max<uint32_t>(1u, config_.kv_horizon_rows);
    kv.policy = request.enable_kv ? profile.settings.kv_cache_type : "disabled";
    kv.bits = request.enable_kv ? kv_bits_for_policy(kv.policy) : 0;
    kv.cfg = request.kv;
    if (request.enable_kv) {
        kv.cfg.base_bits = kv.bits;
        kv.cfg.max_bits = std::max<uint8_t>(kv.cfg.min_bits, kv.bits);
        kv.cfg.min_bits = std::min<uint8_t>(kv.cfg.min_bits, kv.cfg.max_bits);
    }

    // --- optional evidence stage ------------------------------------------
    if (request.enable_knowledge) {
        knowledge::RouteRequest route_request;
        route_request.query_text = request.question.empty()
                ? "runtime evidence request"
                : request.question;
        route_request.adapters = request.evidence_adapters;
        route_request.config = request.evidence_config;
        const knowledge::RoutingResult routed =
                knowledge::route_knowledge(route_request);
        response.receipt.evidence_digest = routed.digest;

        if (!routed.conflicts.empty()) {
            return fail(std::move(response), Code::RedEvidence,
                        "conflict:" + routed.conflicts.front());
        }
        const std::vector<const knowledge::EvidenceRecord *> accepted =
                knowledge::accepted_records(routed);
        if (accepted.empty()) {
            return fail(std::move(response), Code::NoDataNoEvidence,
                        routed.nodata.empty() ? "no accepted evidence"
                                              : routed.nodata.front());
        }
        knowledge::AnswerRequest answer_request;
        answer_request.question = route_request.query_text;
        const knowledge::ComposedAnswer answer =
                knowledge::compose_grounded_answer(answer_request, routed,
                                                   request.answer_policy);
        response.evidence_answer = answer.text;
        response.evidence_class = answer.overall;
        response.citations = answer.citations;
        if (answer.overall != knowledge::EpistemicClass::Fact) {
            return fail(std::move(response), Code::NoDataNoEvidence,
                        answer.nodata.empty() ? "grounded answer not factual"
                                              : answer.nodata.front());
        }
    }

    // --- optional latent multi-hop stage ----------------------------------
    if (request.enable_multi_hop) {
        response.hop = multi_hop::run_multi_hop(
                request.hop_input, request.hop_config, hooks.hop_executor,
                hooks.hop_signals);
        if (response.hop.status != multi_hop::Status::Ok) {
            return fail(std::move(response), Code::NoDataHopRejected,
                        multi_hop::status_reason(response.hop.status));
        }
        response.receipt.hop_receipt_sha256 = response.hop.receipt_sha256;
    }

    // --- optional full-weight multi-hop/loop stage -------------------------
    std::vector<float> full_weight_state;
    bool full_weight_state_ready = false;
    if (request.enable_full_weight) {
        fwmh::StageRequest stage_request = request.full_weight;
        if (!stage_request.adapter_bank_path.empty()) {
            const loop_adapter::Report loaded =
                    loop_adapter::load_bank_file(stage_request.adapter_bank_path);
            if (!loaded.ok()) {
                return fail(std::move(response),
                            loaded.status == loop_adapter::Status::Red
                                    ? Code::RedAdapter
                                    : Code::NoDataMissingAdapter,
                            loaded.token + ":" + stage_request.adapter_bank_path);
            }
            if (!stage_request.controller.adapter_bank.empty() &&
                stage_request.controller.adapter_bank.bank_sha256 !=
                        loaded.bank.bank_sha256) {
                return fail(std::move(response), Code::RedAdapter,
                            "RED:adapter-bank-path-mismatch");
            }
            stage_request.controller.adapter_bank = loaded.bank;
        }
        if (stage_request.controller.initial_state.empty()) {
            stage_request.controller.initial_state = latent_seed_from_prompt(
                    prompt_tokens, stage_request.controller.model.dim);
        }
        const fwmh::StageOutcome outcome =
                fwmh::run_stage(stage_request, hooks.full_weight_hooks);

        std::string stage_error;
        if (!fwmh::verify_stage_outcome(outcome, &stage_error)) {
            return fail(std::move(response), Code::RedFullWeightTamper,
                        stage_error.empty() ? "RED:tamper:full-weight-stage"
                                            : stage_error);
        }

        FullWeightView & view = response.full_weight;
        view.enabled = true;
        view.status = outcome.reason;
        view.stage_digest = outcome.digest;
        view.hop_plan_digest = outcome.hop_plan_digest;
        view.shard_plan_sha256 = outcome.shard_plan_sha256;
        view.mobilization_digest = outcome.mobilization_digest;
        view.controller_receipt_sha256 = outcome.controller.receipt_sha256;
        view.control_verdict = outcome.comparison_verdict;
        view.loop_kv_receipt_sha256 = outcome.loop_kv_receipt_sha256;
        view.working_memory_receipt_sha256 =
                outcome.working_memory_receipt_sha256;
        view.reasoning_receipt_sha256 = outcome.reasoning_receipt_sha256;
        view.reasoning_verifier_sha256 = outcome.reasoning_verifier_sha256;
        view.final_pass_commit = outcome.final_pass_commit;
        view.commit_pass = outcome.commit_pass;
        view.passes_executed = outcome.passes_executed;
        view.hops_executed = outcome.controller.hops_executed;
        view.layer_evals = outcome.controller.layer_evals;
        view.kv_ratio = outcome.controller.kv_ratio;
        view.verifier_independent = outcome.verifier_independent;
        view.adapter_status = outcome.controller.adapter_status;
        view.adapter_bank_sha256 = outcome.controller.adapter_bank_sha256;
        view.adapter_passes_applied = outcome.controller.adapter_passes_applied;

        if (!outcome.ok()) {
            return fail(std::move(response),
                        from_full_weight(outcome.status), outcome.reason);
        }
        if (!outcome.controller.final_state.empty()) {
            full_weight_state.reserve(outcome.controller.final_state.size());
            for (double value : outcome.controller.final_state) {
                full_weight_state.push_back(static_cast<float>(value));
            }
            full_weight_state_ready = true;
        }
    }

    // --- autoregressive token loop ----------------------------------------
    std::vector<uint32_t> context = prompt_tokens;
    std::vector<int32_t> history;
    history.reserve(prompt_tokens.size() + max_new_tokens);
    for (uint32_t token : prompt_tokens) {
        if (token >
            static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
            return fail(std::move(response), Code::RedOverBudget,
                        "prompt token id exceeds int32 history range");
        }
        history.push_back(static_cast<int32_t>(token));
    }

    std::vector<uint32_t> generated;
    generated.reserve(max_new_tokens);
    std::string text_prefix;
    std::string decode_chain = "none";
    LogitStats prev_stats;

    for (uint32_t step = 0; step < max_new_tokens; ++step) {
        if (request.cancel) {
            return fail(std::move(response), Code::NoDataCancelled,
                        "cancelled at step " + std::to_string(step));
        }

        LoopStepHint loop_hint;
        std::string loop_step_detail;
        const Code loop_step_code = loop_runtime.begin_token(
                hooks, static_cast<int32_t>(step),
                context.empty() ? 0 : static_cast<int32_t>(context.back()),
                static_cast<int32_t>(history.size()), prev_stats, loop_hint,
                loop_step_detail);
        if (loop_step_code != Code::Ok) {
            return fail(std::move(response), loop_step_code, loop_step_detail);
        }

        BackendStepInput backend_input;
        backend_input.step = step;
        backend_input.context = &context;
        backend_input.text_prefix = &text_prefix;
        backend_input.n_vocab = n_vocab;
        backend_input.loop =
                (loop_runtime.active ||
                 loop_runtime.config.mode != loop::LoopMode::OFF)
                ? &loop_hint
                : nullptr;
        backend_input.full_weight_state =
                full_weight_state_ready ? &full_weight_state : nullptr;
        BackendStepOutput backend_output;
        if (!hooks.backend(backend_input, backend_output)) {
            return fail(std::move(response), Code::RedBackend,
                        "backend callback failed at step " +
                                std::to_string(step));
        }
        if (static_cast<int32_t>(backend_output.logits.size()) != n_vocab) {
            return fail(std::move(response), Code::RedBackend,
                        "backend logits size mismatch at step " +
                                std::to_string(step));
        }

        decode_stack::DecodeResult decoded;
        const decode_stack::Status status = stack.decode_step(
                backend_output.logits.data(), n_vocab, history.data(),
                static_cast<int32_t>(history.size()),
                logit_pipeline::StageContext(), false, &decoded);
        if (status != decode_stack::Status::Ok) {
            return fail(std::move(response), from_decode(status),
                        std::string(decode_stack::status_text(status)) +
                                (decoded.trace.detail.empty()
                                         ? std::string()
                                         : ":" + decoded.trace.detail));
        }
        decode_chain = decoded.receipt.receipt_sha256;
        // Adaptive-depth evidence for the NEXT token (no evidence -> floor).
        prev_stats = logit_stats(backend_output.logits);

        const int32_t token = decoded.token;
        if (token < 0 || token >= n_vocab) {
            return fail(std::move(response), Code::RedDecode,
                        "decode stack produced an out-of-range token");
        }
        history.push_back(token);
        context.push_back(static_cast<uint32_t>(token));
        generated.push_back(static_cast<uint32_t>(token));

        const model_adapter::DetokenizeResult partial =
                adapter_.decode_tokens(generated);
        if (!partial.ok()) {
            return fail(std::move(response), Code::RedDecode,
                        std::string("detokenize failed: ") + partial.reason);
        }
        text_prefix = partial.text;

        if (request.stream) {
            StreamEvent event;
            event.kind = StreamEvent::Kind::Token;
            event.token = static_cast<uint32_t>(token);
            event.step = static_cast<int32_t>(step);
            event.text = vocab[static_cast<size_t>(token)];
            response.events.push_back(event);
            if (hooks.stream && !hooks.stream(event)) {
                return fail(std::move(response), Code::NoDataCancelled,
                            "stream consumer cancelled at step " +
                                    std::to_string(step));
            }
        }

        const model_adapter::StopHit stop =
                adapter_.detect_stop(text_prefix);
        if (stop.found) {
            if (request.stream) {
                StreamEvent event;
                event.kind = StreamEvent::Kind::Stop;
                event.step = static_cast<int32_t>(step);
                event.reason = "stop-sequence";
                response.events.push_back(event);
                if (hooks.stream) hooks.stream(event);
            }
            break;
        }

        if (request.enable_kv) {
            const Code kv_code = kv.append(backend_output.kv_row,
                                           config_.kv_max_row_width);
            if (kv_code != Code::Ok) {
                return fail(std::move(response), kv_code,
                            "KV horizon codec failed at step " +
                                    std::to_string(step));
            }
        }

        if (backend_output.stop) break;
    }

    // --- grammar end-of-stream --------------------------------------------
    std::string grammar_detail;
    const decode_stack::Status finished = stack.finish(&grammar_detail);
    if (finished != decode_stack::Status::Ok) {
        return fail(std::move(response), from_decode(finished),
                    grammar_detail.empty()
                            ? std::string(decode_stack::status_text(finished))
                            : grammar_detail);
    }

    if (request.enable_kv) {
        const Code kv_code = kv.flush();
        if (kv_code != Code::Ok) {
            return fail(std::move(response), kv_code,
                        "KV horizon codec failed on final flush");
        }
    }

    if (generated.empty()) {
        return fail(std::move(response), Code::NoDataEmptyOutput,
                    "backend generated no tokens");
    }

    // Bounded loop KV telemetry: shared depth is O(1); unshared depth is
    // base * n_loops and must stay within the hard 1.25x ratio.
    LoopView loop_view = loop_runtime.view();
    const Code loop_kv_code = loop_runtime.finish_kv(kv.raw_bytes, loop_view);
    if (loop_kv_code != Code::Ok) {
        return fail(std::move(response), loop_kv_code, loop_view.kv_reason);
    }

    const model_adapter::DetokenizeResult decoded_text =
            adapter_.decode_tokens(generated);
    if (!decoded_text.ok()) {
        return fail(std::move(response), Code::RedDecode,
                    std::string("detokenize failed: ") + decoded_text.reason);
    }

    // --- verifier gate -----------------------------------------------------
    if (request.require_verifier) {
        std::string detail;
        const VerifyVerdict verdict = hooks.verifier(decoded_text.text, detail);
        response.receipt.verifier_token =
                detail.empty() ? "verdict" : detail;
        if (verdict == VerifyVerdict::Rejected) {
            response.verification = "rejected";
            return fail(std::move(response), Code::RedVerifierRejected,
                        detail.empty() ? "verifier rejected" : detail);
        }
        if (verdict == VerifyVerdict::NoData) {
            response.verification = "nodata";
            return fail(std::move(response), Code::NoDataVerifierNoData,
                        detail.empty() ? "verifier returned no data" : detail);
        }
        response.verification = "supported";
    }

    // --- workspace native reasoning stage ---------------------------------
    if (request.enable_workspace && request.workspace.reasoning.enabled) {
        workspace::ReasoningRequest reasoning = request.workspace.reasoning;
        if (reasoning.question.empty()) reasoning.question = workspace_query_text(request);
        if (reasoning.goal_claim.empty()) reasoning.goal_claim = decoded_text.text;
        reasoning.allow_web = reasoning.allow_web && request.workspace.web_enabled;
        reasoning.web_policy = request.workspace.web_policy;

        workspace::ReasoningHooks reasoning_hooks =
                hooks.workspace_hooks;
        const workspace::ReasoningOutcome outcome =
                workspace::run_native_reasoning(reasoning,
                                                workspace_index.get(),
                                                reasoning_hooks);
        WorkspaceView & view = response.workspace;
        view.route = reasoner::reasoning_mode_name(outcome.route.mode);
        view.route_reason = outcome.route.reason;
        view.reasoning_mode = view.route;
        view.reasoning_status = outcome.reason;
        view.reasoning_receipt_sha256 = outcome.receipt_sha256;
        view.reasoning_input_sha256 = outcome.input_sha256;
        view.reasoning_outcome_sha256 = outcome.outcome_sha256;
        view.answer_class = outcome.answer_class;
        view.control = outcome.control;
        view.evidence_requests = outcome.evidence_requests;
        view.proof_steps =
                static_cast<uint32_t>(outcome.result.answer.proof_steps.size());
        view.rules_fired = outcome.result.metrics.rules_fired;
        view.web_requests = outcome.web_requests;
        view.web_status = outcome.web_status;
        view.web_digest = outcome.web_digest;
        view.verified = outcome.accepted;
        view.grounded = outcome.accepted && !outcome.citations.empty();
        for (const std::string & citation : outcome.citations) {
            if (std::find(response.citations.begin(),
                          response.citations.end(), citation) ==
                response.citations.end()) {
                response.citations.push_back(citation);
            }
            if (std::find(view.citations.begin(), view.citations.end(),
                          citation) == view.citations.end()) {
                view.citations.push_back(citation);
            }
        }
        if (!workspace::verify_reasoning_outcome(outcome)) {
            return fail(std::move(response), Code::RedWorkspaceTamper,
                        "RED:reasoning-outcome-digest");
        }
        if (!outcome.accepted) {
            return fail(std::move(response), from_workspace(outcome.status),
                        outcome.reason);
        }
    }

    // --- success -----------------------------------------------------------
    response.text = decoded_text.text;
    response.tokens = generated;
    response.loop = loop_view;
    response.kv = request.enable_kv ? kv.view() : KvView{};
    if (!request.enable_kv) {
        response.kv.policy = "disabled";
        response.kv.bits = 0;
    }
    response.receipt.tokens_sha256 =
            sha256("tokens-v1" + token_serialization(generated));
    response.receipt.output_sha256 = sha256("output-v1" + response.text);
    response.receipt.decode_last_receipt_sha256 = decode_chain;
    response.receipt.kv_receipt_sha256 =
            response.kv.flushes == 0 ? "none" : response.kv.wire_sha256;

    if (request.stream) {
        StreamEvent done;
        done.kind = StreamEvent::Kind::Done;
        done.step = static_cast<int32_t>(generated.size());
        response.events.push_back(done);
        if (hooks.stream) hooks.stream(done);
    }

    response.code = Code::Ok;
    response.reason = "OK";
    guard.committed = true;
    return response;
}

void InferenceEngine::finalize(const Request & request, Response & response) {
    if (response.request_id.empty()) response.request_id = request.request_id;
    response.receipt.request_id = response.request_id;
    response.receipt.status = response.reason;
    if (loaded_) {
        response.receipt.adapter_sha256 = adapter_.descriptor_sha256();
        response.receipt.profile_receipt_sha256 = profile_.receipt_sha256;
    }
    response.receipt.config_sha256 = config_sha256_;
    response.receipt.loop_mode = response.loop.active ? response.loop.mode
                                                      : "off";
    response.receipt.loop_n_loops =
            response.loop.active ? response.loop.n_loops : 0;
    response.receipt.loop_core_evaluations =
            response.loop.active ? response.loop.core_evaluations : 0;
    response.receipt.loop_receipt_sha256 =
            response.loop.active ? response.loop.receipt_sha256 : "none";
    seal_workspace_view(response.workspace);
    response.receipt.workspace_index_sha256 = response.workspace.index_sha256;
    response.receipt.workspace_manifest_sha256 =
            response.workspace.manifest_sha256;
    response.receipt.workspace_reasoning_receipt_sha256 =
            response.workspace.reasoning_receipt_sha256;
    response.receipt.workspace_route = response.workspace.route;
    response.receipt.workspace_web_digest = response.workspace.web_digest;
    response.receipt.workspace_view_sha256 = response.workspace.view_sha256;
    seal_full_weight_view(response.full_weight);
    const FullWeightView & full = response.full_weight;
    response.receipt.full_weight_stage_sha256 = full.stage_digest;
    response.receipt.full_weight_status = full.status;
    response.receipt.full_weight_hop_plan_sha256 = full.hop_plan_digest;
    response.receipt.full_weight_shard_plan_sha256 = full.shard_plan_sha256;
    response.receipt.full_weight_mobilization_sha256 =
            full.mobilization_digest;
    response.receipt.full_weight_controller_sha256 =
            full.controller_receipt_sha256;
    response.receipt.full_weight_control_verdict = full.control_verdict;
    response.receipt.full_weight_loop_kv_sha256 =
            full.loop_kv_receipt_sha256;
    response.receipt.full_weight_working_memory_sha256 =
            full.working_memory_receipt_sha256;
    response.receipt.full_weight_reasoning_sha256 =
            full.reasoning_receipt_sha256;
    response.receipt.full_weight_commit =
            full.final_pass_commit
                    ? "final:pass=" + std::to_string(full.commit_pass) +
                              ":of=" + std::to_string(full.passes_executed)
                    : "none";
    response.receipt.canonical_json = receipt_canonical(response.receipt);
    response.receipt.receipt_sha256 = sha256(response.receipt.canonical_json);

    if (registry_) {
        const char * status = response.code == Code::Ok
                ? "ok"
                : (code_kind(response.code) == Kind::NoData ? "nodata" : "red");
        registry_->inc(kRequestsTotal, {{"status", status}});
        if (response.code == Code::Ok) {
            registry_->inc(kTokensTotal, {},
                           static_cast<double>(response.tokens.size()));
        }
        if (response.kv.flushes > 0) {
            registry_->inc(kKvFlushesTotal, {},
                           static_cast<double>(response.kv.flushes));
            registry_->inc(kKvWireBytesTotal, {},
                           static_cast<double>(response.kv.wire_bytes));
        }
        if (response.code == Code::NoDataCancelled) {
            registry_->inc(kCancelledTotal);
        }
        if (response.code == Code::RedVerifierRejected) {
            registry_->inc(kVerifierRejectionsTotal);
        }
        if (response.receipt.evidence_digest != "none") {
            registry_->inc(kEvidenceRoutesTotal);
        }
        if (!response.hop.receipt_sha256.empty()) {
            registry_->inc(kHopRunsTotal);
        }
        if (response.loop.active) {
            registry_->inc(kLoopRunsTotal);
            registry_->inc(kLoopCoreEvalsTotal, {},
                           static_cast<double>(response.loop.core_evaluations));
            registry_->inc(kLoopDepthTokensTotal, {},
                           static_cast<double>(response.loop.depth_tokens));
        }
        if (response.code == Code::RedLoopConfig ||
            response.code == Code::RedLoopKvBudget ||
            response.code == Code::NoDataLoopRejected ||
            response.code == Code::NoDataLoopUnsupported) {
            registry_->inc(kLoopRejectionsTotal);
        }
        if (response.workspace.enabled) {
            registry_->inc(kWorkspaceRoutesTotal);
        }
        if (response.workspace.verified) {
            registry_->inc(kWorkspaceReasoningTotal);
        }
        if (response.workspace.reasoning_mode != "none" &&
            !response.workspace.verified) {
            registry_->inc(kWorkspaceRejectionsTotal);
        }
        if (response.workspace.web_requests > 0) {
            registry_->inc(kWebRequestsTotal, {},
                           static_cast<double>(response.workspace.web_requests));
        }
    }
    response.metrics = metrics();
}

} // namespace inference

namespace workspace {
namespace {

const char * const kGenesisDigest =
        "0000000000000000000000000000000000000000000000000000000000000000";

std::string json_escape(const std::string & value) {
    std::string out;
    out.reserve(value.size() + 8);
    for (unsigned char c : value) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    static const char * hex = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(hex[(c >> 4) & 0xF]);
                    out.push_back(hex[c & 0xF]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string lower_ascii(std::string value) {
    for (char & c : value) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return value;
}

void sort_unique(std::vector<std::string> & values) {
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
}

std::string join(const std::vector<std::string> & values, const char * sep) {
    std::string out;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out += sep;
        out += values[i];
    }
    return out;
}

std::string quote_list(const std::vector<std::string> & values) {
    std::string out = "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out += ",";
        out += "\"" + json_escape(values[i]) + "\"";
    }
    out += "]";
    return out;
}

bool is_hex64(const std::string & value) {
    if (value.size() != 64) return false;
    for (char c : value) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

bool basis_exportable(const std::string & basis) {
    return basis == "owner_authorized" || basis == "permissive" ||
           basis == "public_domain" || basis == "operator_owned";
}

bool license_is_missing(const std::string & license_id) {
    const std::string l = lower_ascii(license_id);
    return l.empty() || l == "unknown" || l == "none" || l == "no-license" ||
           l == "unlicensed" || l == "n/a";
}

bool license_is_proprietary(const std::string & license_id) {
    const std::string l = lower_ascii(license_id);
    return l.find("proprietary") != std::string::npos ||
           l.find("all rights reserved") != std::string::npos ||
           l.find("eula") != std::string::npos ||
           l.find("commercial") != std::string::npos;
}

// Rights default-deny at the chunk boundary: even an accepted index entry is
// re-checked before it can become model context or a citation.
bool chunk_exportable(const EvidenceChunk & chunk) {
    return basis_exportable(chunk.rights_basis) &&
           !license_is_missing(chunk.license_id) &&
           !license_is_proprietary(chunk.license_id);
}

std::string normalize_words(const std::string & text) {
    std::string out;
    bool pending_space = false;
    for (unsigned char c : text) {
        if (std::isalnum(static_cast<unsigned char>(c))) {
            if (pending_space && !out.empty()) out.push_back(' ');
            pending_space = false;
            out.push_back(static_cast<char>(std::tolower(c)));
        } else {
            pending_space = true;
        }
    }
    return out;
}

std::vector<std::string> content_terms(const std::string & text) {
    std::vector<std::string> out;
    std::string current;
    const auto flush = [&out, &current]() {
        if (current.size() >= 2) out.push_back(current);
        current.clear();
    };
    for (unsigned char c : text) {
        if (std::isalnum(static_cast<unsigned char>(c))) {
            current.push_back(static_cast<char>(std::tolower(c)));
        } else {
            flush();
        }
    }
    flush();
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

std::string make_citation(const EvidenceChunk & chunk) {
    const std::string short_hash =
            chunk.content_sha256.size() > 12 ? chunk.content_sha256.substr(0, 12)
                                            : chunk.content_sha256;
    return "workspace://" + chunk.source_id + "/" + chunk.rel_path +
           "#sha256=" + short_hash + ";span=" +
           std::to_string(chunk.span_begin) + "-" +
           std::to_string(chunk.span_end);
}

struct ByteSpan {
    std::uint32_t begin = 0;
    std::uint32_t end = 0;
};

std::vector<ByteSpan> split_spans(const std::string & content,
                                 std::uint32_t soft,
                                 std::uint32_t hard) {
    std::vector<ByteSpan> out;
    size_t begin = 0;
    while (begin < content.size()) {
        size_t end = std::min(content.size(), begin + static_cast<size_t>(soft));
        if (end < content.size()) {
            const size_t newline = content.rfind('\n', end);
            if (newline != std::string::npos &&
                newline + 1 > begin + soft / 2) {
                end = newline + 1;
            }
        }
        if (end - begin > hard) end = begin + hard;
        if (end <= begin) break;
        size_t trimmed_begin = begin;
        while (trimmed_begin < end &&
               std::isspace(static_cast<unsigned char>(content[trimmed_begin]))) {
            ++trimmed_begin;
        }
        size_t trimmed_end = end;
        while (trimmed_end > trimmed_begin &&
               std::isspace(static_cast<unsigned char>(content[trimmed_end - 1]))) {
            --trimmed_end;
        }
        if (trimmed_end > trimmed_begin) {
            out.push_back(ByteSpan{
                    static_cast<std::uint32_t>(trimmed_begin),
                    static_cast<std::uint32_t>(trimmed_end)});
        }
        begin = end;
    }
    return out;
}

std::string source_identity(const IndexedSource & source) {
    std::string out = "{";
    out += "\"basis\":\"" + json_escape(source.basis) + "\",";
    out += "\"disposition\":\"" + json_escape(source.disposition) + "\",";
    out += "\"exportable\":" + std::string(source.exportable ? "true" : "false") + ",";
    out += "\"id\":\"" + json_escape(source.id) + "\",";
    out += "\"license_id\":\"" + json_escape(source.license_id) + "\",";
    out += "\"reason\":\"" + json_escape(source.reason) + "\"}";
    return out;
}

std::string chunk_identity(const EvidenceChunk & chunk) {
    std::string out = "{";
    out += "\"content_sha256\":\"" + json_escape(chunk.content_sha256) + "\",";
    out += "\"file_sha256\":\"" + json_escape(chunk.file_sha256) + "\",";
    out += "\"id\":\"" + json_escape(chunk.id) + "\",";
    out += "\"span_begin\":" + std::to_string(chunk.span_begin) + ",";
    out += "\"span_end\":" + std::to_string(chunk.span_end) + ",";
    out += "\"split\":\"" + json_escape(chunk.split) + "\"}";
    return out;
}

std::string query_canonical(const Query & query) {
    std::string out = "{";
    out += "\"max_bytes\":" + std::to_string(query.max_bytes) + ",";
    out += "\"max_results\":" + std::to_string(query.max_results) + ",";
    out += "\"source_ids\":" + quote_list(query.source_ids) + ",";
    out += "\"text\":\"" + json_escape(query.text) + "\"}";
    return out;
}

} // namespace

// ---------------------------------------------------------------------------
// Module identity
// ---------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "workspace knowledge ingestion + native reasoning-mode routing + "
           "fail-closed web seam: rights-gated, deterministic, no weights, no "
           "training, no accuracy claim";
}

std::string sha256_hex(std::string_view data) {
    return knowledge::sha256_hex(data);
}

// ---------------------------------------------------------------------------
// Typed status
// ---------------------------------------------------------------------------

const char * status_reason(Status status) noexcept {
    switch (status) {
        case Status::Ok:                  return "OK";
        case Status::NoDataDisabled:      return "NODATA:disabled";
        case Status::NoDataNoSources:     return "NODATA:no-sources";
        case Status::NoDataNoRights:      return "NODATA:no-rights";
        case Status::NoDataNoEvidence:    return "NODATA:no-workspace-evidence";
        case Status::NoDataEmptyIndex:    return "NODATA:empty-index";
        case Status::NoDataModeInputMissing:
            return "NODATA:mode-input-missing";
        case Status::NoDataWebDisabled:   return "NODATA:web-disabled";
        case Status::NoDataWebUnavailable:
            return "NODATA:web-search-unavailable";
        case Status::NoDataWebHostDenied: return "NODATA:web-host-denied";
        case Status::NoDataWebNoResults:  return "NODATA:web-no-results";
        case Status::NoDataReasoner:      return "NODATA:reasoner";
        case Status::NoDataVerifier:      return "NODATA:verifier";
        case Status::NoDataJudge:         return "NODATA:judge";
        case Status::NoDataBudget:        return "NODATA:budget-exhausted";
        case Status::NoDataDataset:       return "NODATA:dataset-verification";
        case Status::RedRights:           return "RED:rights-violation";
        case Status::RedManifest:         return "RED:manifest-tamper";
        case Status::RedEvidence:         return "RED:evidence-tamper";
        case Status::RedWebPolicy:        return "RED:web-policy";
        case Status::RedWebResult:        return "RED:web-result-invalid";
        case Status::RedReasoner:         return "RED:reasoner-rejected";
        case Status::RedVerifier:         return "RED:verifier-rejected";
        case Status::RedJudge:            return "RED:judge-rejected";
        case Status::RedModeResult:       return "RED:mode-result-invalid";
        case Status::RedHook:             return "RED:hook-veto";
        case Status::RedInvalidArgument:  return "RED:invalid-argument";
    }
    return "RED:unknown-status";
}

bool status_is_ok(Status status) noexcept { return status == Status::Ok; }

bool status_is_nodata(Status status) noexcept {
    return status >= Status::NoDataDisabled && status <= Status::NoDataDataset;
}

bool status_is_red(Status status) noexcept {
    return status >= Status::RedRights;
}

// ---------------------------------------------------------------------------
// Transfer ledger
// ---------------------------------------------------------------------------

bool ledger_ref_complete(const TransferLedgerRef & ledger) noexcept {
    return !ledger.source_repo.empty() && !ledger.source_commit.empty() &&
           !ledger.source_path.empty() && is_hex64(ledger.source_sha256) &&
           is_hex64(ledger.clearance_sha256) && !ledger.operator_id.empty() &&
           !ledger.reviewer_plane.empty();
}

std::string ledger_ref_digest(const TransferLedgerRef & ledger) {
    const std::string body = "transfer-ledger-v1|" + ledger.source_repo + "|" +
                             ledger.source_commit + "|" + ledger.source_path +
                             "|" + ledger.source_sha256 + "|" +
                             ledger.clearance_sha256 + "|" + ledger.operator_id +
                             "|" + ledger.reviewer_plane;
    return sha256_hex(body);
}

bool authorize_from_ledger(distill::SourceRootSpec & spec,
                           const TransferLedgerRef & ledger) {
    if (!ledger_ref_complete(ledger)) return false;
    if (spec.proprietary ||
        spec.basis == distill::RightsBasis::Proprietary ||
        spec.quarantined) {
        return false;
    }
    if (license_is_missing(spec.license_id)) return false;
    spec.owner_authorized = true;
    if (spec.basis == distill::RightsBasis::Unknown) {
        spec.basis = distill::RightsBasis::OwnerAuthorized;
    }
    return true;
}

distill::SourceClassification classify_source(
        const distill::SourceRootSpec & spec,
        const distill::SecretScanner * scanner) {
    distill::SourceRegistry registry;
    registry.add(spec);
    const std::vector<distill::SourceClassification> classes =
            registry.classify(scanner);
    if (classes.empty()) {
        distill::SourceClassification out;
        out.id = spec.id;
        out.license_id = spec.license_id;
        out.reason = "NODATA:invalid-source";
        return out;
    }
    return classes.front();
}

// ---------------------------------------------------------------------------
// Index construction
// ---------------------------------------------------------------------------

IndexBuild build_workspace_index(
        const std::vector<distill::SourceRootSpec> & roots,
        const IndexConfig & config,
        const distill::SecretScanner * scanner) {
    IndexBuild out;
    out.status = Status::NoDataNoSources;
    out.reason = status_reason(out.status);
    if (roots.empty()) return out;
    if (config.chunk_bytes < 16 || config.chunk_bytes > config.max_chunk_bytes ||
        config.max_chunk_bytes > (1u << 20) || config.max_chunks == 0) {
        out.status = Status::RedInvalidArgument;
        out.reason = status_reason(out.status);
        return out;
    }

    const distill::RuleSecretScanner fallback_scanner;
    const distill::SecretScanner * active_scanner =
            scanner != nullptr ? scanner : &fallback_scanner;

    // 1. Metadata classification first. No denied root is ever opened.
    distill::SourceRegistry registry;
    for (const distill::SourceRootSpec & root : roots) {
        registry.add(root);
    }
    const std::vector<distill::SourceClassification> classes =
            registry.classify(active_scanner);
    out.index.sources_total = static_cast<std::uint32_t>(classes.size());
    for (const distill::SourceClassification & classification :
         classes) {
        IndexedSource source;
        source.id = classification.id;
        source.license_id = classification.license_id;
        source.basis = distill::rights_basis_name(classification.basis);
        source.disposition = distill::source_disposition_name(
                classification.disposition);
        source.reason = classification.reason;
        source.exportable = classification.exportable;
        if (source.exportable) {
            ++out.index.sources_accepted;
        } else {
            ++out.index.sources_denied;
        }
        out.index.sources.push_back(std::move(source));
    }

    // 2. Complete workspace_distill pipeline for the dataset manifest.
    distill::DistillConfig distill_config;
    distill_config.walk = config.walk;
    distill_config.split = config.split;
    distill_config.task = config.task;
    distill_config.secret_policy = config.secret_policy;
    distill_config.max_records = config.max_records;
    distill_config.dataset_id = config.dataset_id;
    distill::DistillResult distilled =
            distill::distill_workspace(roots, distill_config,
                                                 active_scanner);

    out.index.manifest = distilled.manifest;
    out.index.receipt = distilled.receipt;
    out.index.jsonl = distilled.jsonl;
    out.index.nodata = distilled.nodata;
    out.index.duplicates = distilled.manifest.duplicate_count;
    for (const distill::ExcludedFile & excluded : distilled.excluded) {
        out.index.excluded.push_back(excluded.source_id + "/" +
                                     excluded.rel_path + ":" + excluded.reason);
    }
    out.index.manifest_sha256 = distilled.manifest.manifest_sha256;
    out.index.dataset_receipt_sha256 =
            sha256_hex(distill::receipt_to_json(distilled.receipt));

    if (!distilled.failures.empty()) {
        out.status = Status::RedManifest;
        out.reason = distilled.failures.front();
        return out;
    }

    // 3. Independently verify the sealed dataset before trusting any record.
    const distill::VerifyResult verified =
            distill::verify_dataset(distilled.manifest,
                                              distilled.records, distilled.jsonl);
    out.index.dataset_verified = verified.ok;
    if (!verified.ok && config.require_dataset_verification) {
        out.status = Status::RedManifest;
        out.reason = verified.failures.empty()
                ? std::string("RED:dataset-unverified")
                : verified.failures.front();
        return out;
    }
    if (!verified.ok) out.index.nodata.push_back("NODATA:dataset-unverified");

    if (out.index.sources_accepted == 0) {
        out.status = Status::NoDataNoRights;
        out.reason = status_reason(out.status);
        sort_unique(out.index.nodata);
        return out;
    }

    // 4. Metadata map: only records that survived rights, dedup and caps can
    // become indexed evidence.
    std::map<std::string, const distill::TaskRecord *> record_by_path;
    for (const distill::TaskRecord & record : distilled.records) {
        record_by_path[record.source_id + "\n" + record.rel_path] = &record;
    }

    // 5. Second bounded walk for post-redaction text spans. A file whose bytes
    // no longer match the sealed record hash is treated as tamper.
    bool diverged = false;
    bool cap_hit = false;
    std::set<std::string> files_indexed;
    for (const distill::SourceClassification & classification :
         classes) {
        if (!classification.exportable) continue;
        if (out.index.chunks.size() >= config.max_chunks) {
            out.index.nodata.push_back("NODATA:chunk-cap:" +
                                       std::to_string(config.max_chunks));
            cap_hit = true;
            break;
        }
        const distill::SourceRootSpec * spec =
                registry.find(classification.id);
        if (spec == nullptr) continue;
        const distill::WalkResult walk =
                distill::walk_source_root(*spec, config.walk);
        for (const std::string & line : walk.nodata) {
            out.index.nodata.push_back(line);
        }
        for (const distill::WalkEntry & entry : walk.entries) {
            if (entry.status != distill::WalkStatus::Ok) {
                out.index.excluded.push_back(entry.source_id + "/" +
                                             entry.rel_path + ":" +
                                             entry.reason);
                continue;
            }
            const auto record_it =
                    record_by_path.find(entry.source_id + "\n" + entry.rel_path);
            if (record_it == record_by_path.end()) {
                out.index.excluded.push_back(entry.source_id + "/" +
                                             entry.rel_path +
                                             ":SKIP:not-in-dataset");
                continue;
            }
            const distill::TaskRecord & record = *record_it->second;

            const distill::SecretScanResult scan =
                    active_scanner->scan(entry.content);
            std::vector<std::string> redactions;
            std::string content = entry.content;
            if (!scan.clean) {
                for (const distill::SecretSpan & span : scan.spans) {
                    redactions.push_back(span.rule);
                }
                sort_unique(redactions);
                if (config.secret_policy ==
                    distill::SecretPolicy::SkipFile) {
                    out.index.excluded.push_back(
                            entry.source_id + "/" + entry.rel_path +
                            ":SKIP:secret:" + join(redactions, ","));
                    continue;
                }
                content = scan.redacted;
            }
            const std::string file_sha256 = sha256_hex(content);
            if (file_sha256 != record.content_sha256) {
                diverged = true;
                out.index.excluded.push_back(entry.source_id + "/" +
                                             entry.rel_path +
                                             ":RED:content-diverged");
                continue;
            }

            const std::vector<ByteSpan> spans =
                    split_spans(content, config.chunk_bytes,
                                config.max_chunk_bytes);
            bool produced = false;
            for (const ByteSpan & span : spans) {
                if (out.index.chunks.size() >= config.max_chunks) break;
                EvidenceChunk chunk;
                chunk.source_id = entry.source_id;
                chunk.rel_path = entry.rel_path;
                chunk.license_id = record.license_id;
                chunk.rights_basis = record.rights_basis;
                chunk.split = distill::split_kind_name(record.split);
                chunk.group = record.group;
                chunk.span_begin = span.begin;
                chunk.span_end = span.end;
                chunk.text = content.substr(span.begin,
                                            span.end - span.begin);
                chunk.content_sha256 = sha256_hex(chunk.text);
                chunk.file_sha256 = file_sha256;
                chunk.redactions = redactions;
                chunk.id = entry.source_id + "/" + entry.rel_path + "#" +
                           std::to_string(span.begin) + "-" +
                           std::to_string(span.end);
                out.index.chunks.push_back(std::move(chunk));
                produced = true;
            }
            if (produced) {
                files_indexed.insert(entry.source_id + "\n" + entry.rel_path);
            }
        }
    }

    for (const auto & entry : record_by_path) {
        if (cap_hit) break;
        if (files_indexed.find(entry.first) == files_indexed.end()) {
            diverged = true;
            out.index.excluded.push_back(entry.first + ":RED:record-not-observable");
        }
    }

    out.index.files_indexed = static_cast<std::uint32_t>(files_indexed.size());
    out.index.chunks_indexed =
            static_cast<std::uint32_t>(out.index.chunks.size());
    std::sort(out.index.chunks.begin(), out.index.chunks.end(),
              [](const EvidenceChunk & a, const EvidenceChunk & b) {
                  return a.id < b.id;
              });
    std::sort(out.index.excluded.begin(), out.index.excluded.end());
    out.index.excluded.erase(
            std::unique(out.index.excluded.begin(), out.index.excluded.end()),
            out.index.excluded.end());
    sort_unique(out.index.nodata);

    if (diverged) {
        out.status = Status::RedManifest;
        out.reason = "RED:content-diverged-between-passes";
        return out;
    }
    if (out.index.chunks.empty()) {
        out.status = Status::NoDataEmptyIndex;
        out.reason = status_reason(out.status);
        return out;
    }

    out.index.index_sha256 = sha256_hex(index_canonical_json(out.index));
    out.status = Status::Ok;
    out.reason = status_reason(out.status);
    return out;
}

// ---------------------------------------------------------------------------
// Index identity
// ---------------------------------------------------------------------------

std::string index_canonical_json(const WorkspaceIndex & index) {
    std::string out = "{";
    out += "\"chunks\":[";
    for (size_t i = 0; i < index.chunks.size(); ++i) {
        if (i != 0) out += ",";
        out += chunk_identity(index.chunks[i]);
    }
    out += "],";
    out += "\"manifest_sha256\":\"" + json_escape(index.manifest_sha256) + "\",";
    out += "\"nodata\":" + quote_list(index.nodata) + ",";
    out += "\"receipt_sha256\":\"" + json_escape(index.dataset_receipt_sha256) +
           "\",";
    out += "\"schema\":\"" + std::string(kIndexSchema) + "\",";
    out += "\"sources\":[";
    for (size_t i = 0; i < index.sources.size(); ++i) {
        if (i != 0) out += ",";
        out += source_identity(index.sources[i]);
    }
    out += "],\"version\":1}";
    return out;
}

bool verify_index_digest(const WorkspaceIndex & index) {
    if (index.index_sha256 == "none") return false;
    for (const EvidenceChunk & chunk : index.chunks) {
        // The identity binds the hash; the hash must still match the text.
        if (chunk.content_sha256 != sha256_hex(chunk.text)) return false;
    }
    return sha256_hex(index_canonical_json(index)) == index.index_sha256;
}

// ---------------------------------------------------------------------------
// Retrieval
// ---------------------------------------------------------------------------

RetrievalResult retrieve(const WorkspaceIndex & index, const Query & query) {
    RetrievalResult out;
    out.query_sha256 = sha256_hex(query.text);
    if (index.chunks.empty()) {
        out.status = Status::NoDataEmptyIndex;
        out.reason = status_reason(out.status);
        return out;
    }
    if (query.text.empty()) {
        out.status = Status::RedInvalidArgument;
        out.reason = status_reason(out.status);
        return out;
    }
    const knowledge::NormalizedQuery normalized =
            knowledge::normalize_query(query.text);
    if (normalized.terms.empty()) {
        out.status = Status::NoDataNoEvidence;
        out.reason = status_reason(out.status);
        return out;
    }

    struct Candidate {
        const EvidenceChunk * chunk = nullptr;
        std::uint32_t score = 0;
        std::vector<std::string> matched;
    };
    std::vector<Candidate> candidates;
    const std::string normalized_query_text = normalize_words(query.text);
    for (const EvidenceChunk & chunk : index.chunks) {
        if (!query.source_ids.empty() &&
            std::find(query.source_ids.begin(), query.source_ids.end(),
                      chunk.source_id) == query.source_ids.end()) {
            continue;
        }
        if (!chunk_exportable(chunk)) {
            out.nodata.push_back("NODATA:chunk-rights:" + chunk.id);
            continue;
        }
        const std::string lower_text = lower_ascii(chunk.text);
        std::vector<std::string> matched;
        for (const std::string & term : normalized.terms) {
            if (lower_text.find(term) != std::string::npos) {
                matched.push_back(term);
            }
        }
        if (matched.empty()) continue;
        std::uint32_t score =
                static_cast<std::uint32_t>(matched.size()) * 1000u;
        if (!normalized_query_text.empty() &&
            normalize_words(chunk.text).find(normalized_query_text) !=
                    std::string::npos) {
            score += 500u;
        }
        candidates.push_back(Candidate{&chunk, score, std::move(matched)});
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate & a, const Candidate & b) {
                  if (a.score != b.score) return a.score > b.score;
                  return a.chunk->id < b.chunk->id;
              });

    const std::uint32_t limit =
            query.max_results == 0 ? 4u : query.max_results;
    const std::uint32_t max_bytes =
            query.max_bytes == 0 ? 4096u : query.max_bytes;
    for (const Candidate & candidate : candidates) {
        if (out.evidence.size() >= limit) break;
        if (candidate.chunk->text.size() + out.bytes > max_bytes) {
            out.nodata.push_back("NODATA:evidence-over-budget:" +
                                 candidate.chunk->id);
            continue;
        }
        RetrievedEvidence evidence;
        evidence.chunk = *candidate.chunk;
        evidence.citation = make_citation(evidence.chunk);
        evidence.score = candidate.score;
        evidence.matched_terms = candidate.matched;
        out.bytes += static_cast<std::uint32_t>(evidence.chunk.text.size());
        out.citations.push_back(evidence.citation);
        out.evidence.push_back(std::move(evidence));
    }
    sort_unique(out.nodata);

    if (out.evidence.empty()) {
        out.status = Status::NoDataNoEvidence;
        out.reason = status_reason(out.status);
        return out;
    }
    out.status = Status::Ok;
    out.reason = status_reason(out.status);
    out.digest = sha256_hex(join(out.citations, "\n"));
    return out;
}

knowledge::AdapterSpec make_knowledge_adapter(const WorkspaceIndex & index,
                                              Query query,
                                              std::string name) {
    knowledge::AdapterSpec spec;
    spec.kind = knowledge::AdapterKind::Local;
    spec.name = std::move(name);
    auto snapshot = std::make_shared<WorkspaceIndex>(index);
    spec.fn = [snapshot, query](const knowledge::AdapterRequest & request) {
        Query effective = query;
        if (!request.query.original.empty()) effective.text = request.query.original;
        if (request.max_results != 0) effective.max_results = request.max_results;
        if (request.max_bytes != 0) effective.max_bytes = request.max_bytes;

        knowledge::AdapterResult out;
        const RetrievalResult result = retrieve(*snapshot, effective);
        if (!status_is_ok(result.status)) {
            out.nodata = result.reason;
            return out;
        }
        for (const RetrievedEvidence & evidence : result.evidence) {
            knowledge::EvidenceCandidate candidate;
            candidate.id = evidence.chunk.id;
            candidate.source_uri = "workspace://" + evidence.chunk.source_id +
                                   "/" + evidence.chunk.rel_path;
            candidate.title = evidence.chunk.rel_path;
            candidate.text = evidence.chunk.text;
            candidate.claim_key = "workspace:" + evidence.chunk.source_id +
                                  ":" + evidence.chunk.rel_path;
            candidate.source = knowledge::SourceKind::WorkspaceKG;
            candidate.rights = knowledge::Rights::Permissive;
            candidate.content_sha256 = knowledge::sha256_hex(candidate.text);
            out.candidates.push_back(std::move(candidate));
        }
        return out;
    };
    return spec;
}

// ---------------------------------------------------------------------------
// Web seam
// ---------------------------------------------------------------------------

Status web_policy_check(const WebPolicy & policy, const WebSearchFn & fn,
                        const std::string & query) {
    if (!policy.enabled) return Status::NoDataWebDisabled;
    if (!fn) return Status::NoDataWebUnavailable;
    if (query.empty() || query.size() > 512) return Status::RedInvalidArgument;
    if (policy.egress.allowed_hosts.empty()) return Status::NoDataWebHostDenied;
    if (policy.max_results == 0 || policy.max_results > 16) {
        return Status::RedWebPolicy;
    }
    if (policy.max_snippet_bytes == 0 || policy.max_snippet_bytes > 65536) {
        return Status::RedWebPolicy;
    }
    return Status::Ok;
}

WebSeamResult run_web_search(const WebSearchFn & fn, const WebPolicy & policy,
                             const std::string & query,
                             std::uint32_t max_results) {
    WebSeamResult out;
    out.query_sha256 = sha256_hex(query);
    const Status pre = web_policy_check(policy, fn, query);
    if (pre != Status::Ok) {
        out.status = pre;
        out.reason = status_reason(pre);
        return out;
    }
    const std::uint32_t limit = max_results == 0
            ? policy.max_results
            : std::min(max_results, policy.max_results);
    if (limit == 0) {
        out.status = Status::RedWebPolicy;
        out.reason = "RED:web-result-limit-zero";
        return out;
    }

    WebRequest request;
    request.query = query;
    request.max_results = limit;
    const WebOutcome outcome = fn(request);
    out.results_offered = static_cast<std::uint32_t>(outcome.results.size());

    if (!outcome.ok) {
        out.status = outcome.reason.rfind("RED:", 0) == 0
                ? Status::RedWebResult
                : Status::NoDataWebNoResults;
        out.reason = outcome.reason.empty() ? status_reason(out.status)
                                            : outcome.reason;
        return out;
    }
    if (outcome.results.size() > limit) {
        out.status = Status::RedWebPolicy;
        out.reason = "RED:web-result-count-exceeds-limit";
        return out;
    }

    std::set<std::string> seen;
    for (const WebResult & result : outcome.results) {
        const web_evidence::UrlParts url =
                web_evidence::canonicalize_url(result.url);
        const web_evidence::EgressDecision egress =
                web_evidence::check_egress(url, policy.egress);
        const std::string host = url.valid && !url.host.empty()
                ? url.host
                : std::string("url");
        if (!egress.allowed) {
            out.rejected.push_back(egress.status + ":" + host);
            continue;
        }
        if (!seen.insert(url.canonical).second) {
            out.rejected.push_back("SKIP:web-duplicate:" + host);
            continue;
        }
        if (policy.require_title && result.title.empty()) {
            out.rejected.push_back("RED:web-title-missing:" + host);
            continue;
        }
        if (result.snippet.size() > policy.max_snippet_bytes) {
            out.rejected.push_back("RED:web-snippet-oversized:" + host);
            continue;
        }
        WebResult accepted;
        accepted.url = url.canonical;
        accepted.title = result.title;
        accepted.snippet = result.snippet;
        out.accepted.push_back(std::move(accepted));
        if (out.accepted.size() >= limit) break;
    }
    sort_unique(out.rejected);

    if (out.accepted.empty()) {
        if (!out.rejected.empty()) {
            out.status = Status::RedWebResult;
            out.reason = out.rejected.front();
        } else {
            out.status = Status::NoDataWebNoResults;
            out.reason = status_reason(out.status);
        }
        return out;
    }
    std::string body;
    for (const WebResult & result : out.accepted) {
        body += result.url + "\n" + result.title + "\n" + result.snippet + "\n";
    }
    out.digest = sha256_hex(body);
    out.status = Status::Ok;
    out.reason = "OK:web-results:" + std::to_string(out.accepted.size());
    return out;
}

// ---------------------------------------------------------------------------
// Native reasoning-mode routing
// ---------------------------------------------------------------------------

namespace {

bool mode_inputs_present(reasoner::ReasoningMode mode,
                         const ReasoningRequest & request) {
    switch (mode) {
        case reasoner::ReasoningMode::Abduction:
            return !request.abduction.observations.empty() &&
                   !request.abduction.abducibles.empty();
        case reasoner::ReasoningMode::Counterfactual:
            return !request.causal_model.nodes.empty() &&
                   !request.causal_model.mechanisms.empty() &&
                   !request.interventions.empty();
        case reasoner::ReasoningMode::Analogy:
            return !request.analogy_source.nodes.empty() &&
                   !request.analogy_target.nodes.empty();
        case reasoner::ReasoningMode::Defeasible:
            return !request.defeasible.facts.empty() ||
                   !request.defeasible.rules.empty();
        case reasoner::ReasoningMode::Temporal:
            return !request.temporal.claims.empty() &&
                   !request.temporal_config.query_ticks.empty();
        case reasoner::ReasoningMode::Deduction:
            return true;
    }
    return false;
}

bool mode_class_accepted(reasoner::ReasoningMode mode,
                         reasoner::EpistemicClass cls) {
    switch (mode) {
        case reasoner::ReasoningMode::Deduction:
            return cls == reasoner::EpistemicClass::Verified ||
                   cls == reasoner::EpistemicClass::HypothesisVerified;
        case reasoner::ReasoningMode::Abduction:
            return cls == reasoner::EpistemicClass::HypothesisVerified;
        case reasoner::ReasoningMode::Counterfactual:
            return cls == reasoner::EpistemicClass::CounterfactualEvaluated;
        case reasoner::ReasoningMode::Analogy:
            return cls == reasoner::EpistemicClass::AnalogyMapped;
        case reasoner::ReasoningMode::Defeasible:
            return cls == reasoner::EpistemicClass::DefeasibleConcluded;
        case reasoner::ReasoningMode::Temporal:
            return cls == reasoner::EpistemicClass::TemporalEvaluated;
    }
    return false;
}

std::string control_summary(const reasoner::ReasoningResult & result) {
    if (!result.control.enabled) return "none";
    std::string out = result.control.baseline_name.empty()
            ? std::string("baseline")
            : result.control.baseline_name;
    out += result.control.baseline_ran ? ":ran" : ":not-run";
    out += result.control.baseline_agrees ? ":agrees" : ":disagrees";
    return out;
}

struct ReasonerCtx {
    const WorkspaceIndex * index = nullptr;
    const ReasoningHooks * hooks = nullptr;
    WebPolicy web_policy;
    bool allow_web = false;
    std::uint32_t web_requests = 0;
    std::string web_chain = kGenesisDigest;
    std::string web_status = "NODATA:not-requested";
    std::uint32_t evidence_vetoes = 0;
};

reasoner::EvidenceResult local_evidence_trampoline(
        void * raw, const reasoner::EvidenceRequest & request) {
    reasoner::EvidenceResult out;
    auto * ctx = static_cast<ReasonerCtx *>(raw);
    if (ctx == nullptr || ctx->index == nullptr) {
        out.reason = "NODATA:no-workspace-index";
        return out;
    }
    Query query;
    query.text = request.claim;
    query.max_results = 4;
    query.max_bytes = 4096;
    const RetrievalResult result = retrieve(*ctx->index, query);
    if (!status_is_ok(result.status)) {
        out.reason = result.reason;
        return out;
    }
    for (const RetrievedEvidence & evidence : result.evidence) {
        if (ctx->hooks != nullptr && ctx->hooks->evidence) {
            std::string why;
            if (!ctx->hooks->evidence(evidence.chunk, why)) {
                ++ctx->evidence_vetoes;
                continue;
            }
        }
        reasoner::EvidenceSpan span;
        span.text = evidence.chunk.text;
        span.source = "workspace:" + evidence.chunk.source_id;
        span.anchor = evidence.citation;
        span.content_digest = reasoner::fnv1a64(span.text);
        out.spans.push_back(std::move(span));
    }
    out.ok = !out.spans.empty();
    out.reason = out.ok ? "OK:workspace-evidence"
                       : "NODATA:workspace-evidence-empty";
    return out;
}

reasoner::EvidenceResult web_evidence_trampoline(
        void * raw, const reasoner::EvidenceRequest & request) {
    reasoner::EvidenceResult out;
    auto * ctx = static_cast<ReasonerCtx *>(raw);
    if (ctx == nullptr || ctx->hooks == nullptr || !ctx->allow_web) {
        out.reason = "NODATA:web-disabled";
        return out;
    }
    if (ctx->web_requests >= ctx->web_policy.max_requests) {
        out.reason = "NODATA:web-request-budget";
        ctx->web_status = out.reason;
        return out;
    }
    const WebSeamResult seam = run_web_search(
            ctx->hooks->web_search, ctx->web_policy, request.claim, 2);
    ++ctx->web_requests;
    ctx->web_status = seam.reason;
    ctx->web_chain = sha256_hex(ctx->web_chain + "|" + seam.query_sha256 + "|" +
                               seam.digest);
    if (!status_is_ok(seam.status)) {
        out.reason = seam.reason;
        return out;
    }
    for (const WebResult & result : seam.accepted) {
        reasoner::EvidenceSpan span;
        span.text = result.title + ": " + result.snippet;
        span.source = "web";
        span.anchor = result.url;
        span.content_digest = reasoner::fnv1a64(span.text);
        out.spans.push_back(std::move(span));
    }
    out.ok = !out.spans.empty();
    out.reason = out.ok ? "OK:web-evidence" : "NODATA:web-evidence-empty";
    return out;
}

reasoner::VerifyResponse verifier_trampoline(
        void * raw, const reasoner::VerifyRequest & request) {
    (void) raw;
    reasoner::VerifyResponse out;
    out.cited_anchor = request.evidence.anchor;
    if (request.claim.empty() || request.evidence.text.empty() ||
        request.evidence.anchor.empty()) {
        out.verdict = reasoner::TruthVerdict::Unknown;
        out.reason = "NODATA:empty-claim-or-evidence";
        return out;
    }
    const std::string claim_norm = normalize_words(request.claim);
    const std::string evidence_norm = normalize_words(request.evidence.text);
    if (!claim_norm.empty() &&
        (evidence_norm.find("not " + claim_norm) != std::string::npos ||
         evidence_norm.find("never " + claim_norm) != std::string::npos)) {
        out.verdict = reasoner::TruthVerdict::Contradicted;
        out.verifier_id = "workspace-verifier";
        out.reason = "RED:negated-claim";
        return out;
    }
    const std::vector<std::string> claim_terms = content_terms(request.claim);
    const std::vector<std::string> evidence_terms =
            content_terms(request.evidence.text);
    bool all_present = !claim_terms.empty();
    for (const std::string & term : claim_terms) {
        if (std::find(evidence_terms.begin(), evidence_terms.end(), term) ==
            evidence_terms.end()) {
            all_present = false;
            break;
        }
    }
    const bool phrase = !claim_norm.empty() &&
                        evidence_norm.find(claim_norm) != std::string::npos;
    if (all_present || phrase) {
        out.verdict = reasoner::TruthVerdict::Supported;
        out.verifier_id = "workspace-verifier";
        out.reason = phrase ? "OK:exact-span" : "OK:lexical-support";
    } else {
        out.verdict = reasoner::TruthVerdict::Unknown;
        out.reason = "NODATA:insufficient-lexical-support";
    }
    return out;
}

bool mode_class_accepted_for_judge(reasoner::EpistemicClass cls) {
    return cls == reasoner::EpistemicClass::Verified ||
           cls == reasoner::EpistemicClass::HypothesisVerified ||
           cls == reasoner::EpistemicClass::CounterfactualEvaluated ||
           cls == reasoner::EpistemicClass::AnalogyMapped ||
           cls == reasoner::EpistemicClass::DefeasibleConcluded ||
           cls == reasoner::EpistemicClass::TemporalEvaluated;
}

reasoner::JudgeResponse judge_trampoline(
        void * raw, const reasoner::JudgeRequest & request) {
    (void) raw;
    reasoner::JudgeResponse out;
    out.judge_id = "workspace-judge";
    if (request.producer_id == out.judge_id) {
        out.verdict = reasoner::JudgeVerdict::Rejected;
        out.reason = "RED:producer-is-judge";
        return out;
    }
    for (const std::string & verifier : request.verifier_ids) {
        if (verifier == out.judge_id) {
            out.verdict = reasoner::JudgeVerdict::Rejected;
            out.reason = "RED:judge-is-verifier";
            return out;
        }
    }
    if (!mode_class_accepted_for_judge(request.candidate_class)) {
        out.verdict = reasoner::JudgeVerdict::Unknown;
        out.reason = "NODATA:mode-class-not-assertive";
        return out;
    }
    if (request.citations.empty()) {
        out.verdict = reasoner::JudgeVerdict::Rejected;
        out.reason = "NODATA:no-citations";
        return out;
    }
    out.verdict = reasoner::JudgeVerdict::Approved;
    out.reason = "OK:independent-judge";
    return out;
}

void seal_outcome(ReasoningOutcome & outcome) {
    outcome.canonical_json = reasoning_outcome_canonical_json(outcome);
    outcome.outcome_sha256 = sha256_hex(outcome.canonical_json);
}

} // namespace

ReasoningRoute route_reasoning(const ReasoningRequest & request) {
    ReasoningRoute route;
    if (request.route_policy == RoutePolicy::Explicit) {
        route.mode = request.explicit_mode;
        route.explicit_mode = true;
        route.reason = "explicit:" +
                       std::string(reasoner::reasoning_mode_name(route.mode));
        return route;
    }
    struct Candidate {
        reasoner::ReasoningMode mode;
        const char * reason;
    };
    const Candidate candidates[] = {
            {reasoner::ReasoningMode::Temporal, "auto:temporal-inputs"},
            {reasoner::ReasoningMode::Counterfactual,
             "auto:counterfactual-inputs"},
            {reasoner::ReasoningMode::Analogy, "auto:analogy-inputs"},
            {reasoner::ReasoningMode::Abduction, "auto:abduction-inputs"},
            {reasoner::ReasoningMode::Defeasible, "auto:defeasible-inputs"},
    };
    for (const Candidate & candidate : candidates) {
        if (mode_inputs_present(candidate.mode, request)) {
            route.mode = candidate.mode;
            route.reason = candidate.reason;
            return route;
        }
    }
    route.mode = reasoner::ReasoningMode::Deduction;
    route.reason = "auto:default-deduction";
    return route;
}

ReasoningOutcome run_native_reasoning(const ReasoningRequest & request,
                                      const WorkspaceIndex * index,
                                      const ReasoningHooks & hooks) {
    ReasoningOutcome out;
    out.route = route_reasoning(request);
    out.status = Status::NoDataDisabled;
    out.reason = status_reason(out.status);
    if (!request.enabled) {
        seal_outcome(out);
        return out;
    }
    if (!mode_inputs_present(out.route.mode, request)) {
        out.status = Status::NoDataModeInputMissing;
        out.reason = std::string(status_reason(out.status)) + ":" +
                     reasoner::reasoning_mode_name(out.route.mode);
        seal_outcome(out);
        return out;
    }

    ReasonerCtx ctx;
    ctx.index = index;
    ctx.hooks = &hooks;
    ctx.web_policy = request.web_policy;
    ctx.allow_web = request.allow_web;

    reasoner::ReasonerRequest rr;
    rr.question = request.question;
    rr.mode = out.route.mode;
    rr.budget = request.budget;
    rr.allow_web = request.allow_web;
    rr.allow_hypotheses = request.allow_hypotheses;
    rr.require_independent_judge = request.require_independent_judge;
    rr.rules = request.rules;

    rr.abduction = request.abduction;
    rr.abduction_config = request.abduction_config;
    rr.causal_model = request.causal_model;
    rr.interventions = request.interventions;
    rr.counterfactual_config = request.counterfactual_config;
    rr.analogy_source = request.analogy_source;
    rr.analogy_target = request.analogy_target;
    rr.analogy_config = request.analogy_config;
    rr.defeasible = request.defeasible;
    rr.defeasible_config = request.defeasible_config;
    rr.temporal = request.temporal;
    rr.temporal_config = request.temporal_config;

    if (request.require_independent_judge) {
        rr.callbacks.judge = judge_trampoline;
        rr.callbacks.judge_ctx = &ctx;
    }

    if (out.route.mode == reasoner::ReasoningMode::Deduction) {
        rr.goal_claim = request.goal_claim;
        if (rr.goal_claim.empty()) {
            out.status = Status::NoDataModeInputMissing;
            out.reason = "NODATA:mode-input-missing:empty-goal";
            seal_outcome(out);
            return out;
        }
        std::string seal_why;
        if (!rr.graph.seal(&seal_why)) {
            out.status = Status::RedInvalidArgument;
            out.reason = "RED:goal-graph-seal";
            seal_outcome(out);
            return out;
        }
        rr.callbacks.fetch_evidence = local_evidence_trampoline;
        rr.callbacks.fetch_ctx = &ctx;
        rr.callbacks.verify = verifier_trampoline;
        rr.callbacks.verify_ctx = &ctx;
        if (request.allow_web) {
            rr.callbacks.web_search = web_evidence_trampoline;
            rr.callbacks.web_ctx = &ctx;
        }
    }

    out.result = reasoner::run_reasoner(rr);
    out.engine_verified = reasoner::verify_reasoning_result(out.result);
    out.answer_class =
            reasoner::epistemic_class_name(out.result.answer.epistemic);
    out.citations = out.result.answer.citations;
    out.input_sha256 = out.result.input_sha256.empty()
            ? std::string("none")
            : out.result.input_sha256;
    out.certificate_digest = out.result.certificate_digest.empty()
            ? std::string("none")
            : out.result.certificate_digest;
    out.receipt_sha256 = out.route.mode == reasoner::ReasoningMode::Deduction
            ? sha256_hex("deduction-receipt-v1|" + out.result.trace_digest +
                         "|" + out.result.answer.text)
            : out.result.receipt.sha256;
    out.control = control_summary(out.result);
    out.evidence_requests = out.result.metrics.evidence_requests;
    out.web_requests = ctx.web_requests;
    out.web_digest = ctx.web_chain == kGenesisDigest ? "none" : ctx.web_chain;
    out.web_status = ctx.web_status;

    const bool class_ok =
            mode_class_accepted(out.route.mode, out.result.answer.epistemic);
    out.accepted = out.result.status == reasoner::RunStatus::Ok && class_ok &&
                   out.engine_verified && !out.citations.empty();
    if (out.accepted) {
        out.status = Status::Ok;
        out.reason = status_reason(out.status);
        out.answer_text = out.result.answer.text;
    } else {
        switch (out.result.status) {
            case reasoner::RunStatus::TamperRejected:
                out.status = Status::RedReasoner;
                break;
            case reasoner::RunStatus::GateRejected:
                out.status = out.result.answer.reason.find("judge") !=
                                             std::string::npos
                        ? Status::NoDataJudge
                        : Status::NoDataVerifier;
                break;
            case reasoner::RunStatus::BudgetExhausted:
                out.status = Status::NoDataBudget;
                break;
            case reasoner::RunStatus::InvalidArgument:
                out.status = Status::RedInvalidArgument;
                break;
            case reasoner::RunStatus::Ok:
                out.status = Status::RedModeResult;
                break;
            case reasoner::RunStatus::NoData:
            case reasoner::RunStatus::Contradiction:
            default:
                out.status = Status::NoDataReasoner;
                break;
        }
        out.reason = out.result.answer.reason.empty()
                ? status_reason(out.status)
                : out.result.answer.reason;
    }

    if (hooks.citation && !out.citations.empty()) {
        std::string why;
        if (!hooks.citation(out.citations, why)) {
            out.accepted = false;
            out.status = Status::RedHook;
            out.reason = why.empty() ? std::string("RED:hook-veto") : why;
            out.answer_text.clear();
        }
    }
    if (!out.accepted) out.answer_text.clear();

    seal_outcome(out);
    return out;
}

std::string reasoning_outcome_canonical_json(const ReasoningOutcome & outcome) {
    std::string out = "{";
    out += "\"accepted\":" + std::string(outcome.accepted ? "true" : "false") + ",";
    out += "\"answer_class\":\"" + json_escape(outcome.answer_class) + "\",";
    out += "\"answer_text_sha256\":\"" + sha256_hex(outcome.answer_text) + "\",";
    out += "\"certificate_digest\":\"" + json_escape(outcome.certificate_digest) +
           "\",";
    out += "\"citations\":" + quote_list(outcome.citations) + ",";
    out += "\"control\":\"" + json_escape(outcome.control) + "\",";
    out += "\"engine_verified\":" +
           std::string(outcome.engine_verified ? "true" : "false") + ",";
    out += "\"evidence_requests\":" + std::to_string(outcome.evidence_requests) +
           ",";
    out += "\"input_sha256\":\"" + json_escape(outcome.input_sha256) + "\",";
    out += "\"reason\":\"" + json_escape(outcome.reason) + "\",";
    out += "\"receipt_sha256\":\"" + json_escape(outcome.receipt_sha256) + "\",";
    out += "\"result_reason\":\"" + json_escape(outcome.result.answer.reason) +
           "\",";
    out += "\"result_status\":\"" +
           std::string(reasoner::run_status_name(outcome.result.status)) + "\",";
    out += "\"route\":\"" +
           std::string(reasoner::reasoning_mode_name(outcome.route.mode)) + "\",";
    out += "\"route_reason\":\"" + json_escape(outcome.route.reason) + "\",";
    out += "\"schema\":\"" + std::string(kOutcomeSchema) + "\",";
    out += "\"status\":\"" + json_escape(status_reason(outcome.status)) + "\",";
    out += "\"version\":1,";
    out += "\"web_digest\":\"" + json_escape(outcome.web_digest) + "\",";
    out += "\"web_requests\":" + std::to_string(outcome.web_requests) + ",";
    out += "\"web_status\":\"" + json_escape(outcome.web_status) + "\"";
    out += "}";
    return out;
}

bool verify_reasoning_outcome(const ReasoningOutcome & outcome) {
    if (outcome.outcome_sha256 == "none") return false;
    if (sha256_hex(reasoning_outcome_canonical_json(outcome)) !=
        outcome.outcome_sha256) {
        return false;
    }
    if (outcome.accepted) {
        if (outcome.status != Status::Ok) return false;
        if (outcome.answer_text.empty()) return false;
        if (!reasoner::verify_reasoning_result(outcome.result)) return false;
    }
    return true;
}

} // namespace workspace
} // namespace cyber_llama
