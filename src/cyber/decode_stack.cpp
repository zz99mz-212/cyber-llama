// Clean-room deterministic per-token decoding-stack coordinator (R183).
// Classical CPU numerical prototype only; no quantum algorithm or claim.
// See include/cyber_llama/decode_stack.hpp for the contract.

#include "cyber_llama/decode_stack.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace decode_stack {

namespace {

const float kNegInfF = -std::numeric_limits<float>::infinity();

bool is_neg_inf_f(float v) {
    return std::isinf(v) && v < 0.0f;
}

bool is_valid_logit_f(float v) {
    return !std::isnan(v) && !(std::isinf(v) && v > 0.0f);
}

int32_t count_finite_f(const float * v, int32_t n) {
    int32_t count = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (std::isfinite(v[i])) ++count;
    }
    return count;
}

void append_u32(std::string & out, uint32_t v) {
    for (int shift = 24; shift >= 0; shift -= 8) {
        out.push_back(static_cast<char>((v >> static_cast<unsigned>(shift)) & 0xffu));
    }
}

void append_i32(std::string & out, int32_t v) {
    append_u32(out, static_cast<uint32_t>(v));
}

void append_u64(std::string & out, uint64_t v) {
    for (int shift = 56; shift >= 0; shift -= 8) {
        out.push_back(static_cast<char>((v >> static_cast<unsigned>(shift)) & 0xffu));
    }
}

void append_bytes(std::string & out, std::string_view s) {
    append_u64(out, static_cast<uint64_t>(s.size()));
    out.append(s.data(), s.size());
}

void append_kv_i64(std::string & out, const char * key, int64_t v) {
    out += key;
    out += '=';
    out += std::to_string(v);
    out += ';';
}

void append_kv_u64(std::string & out, const char * key, uint64_t v) {
    out += key;
    out += '=';
    out += std::to_string(v);
    out += ';';
}

void append_kv_s(std::string & out, const char * key, std::string_view s) {
    out += key;
    out += '=';
    out += std::to_string(s.size());
    out += ':';
    out.append(s.data(), s.size());
    out += ';';
}

void append_kv_double(std::string & out, const char * key, double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    out += key;
    out += '=';
    for (int shift = 60; shift >= 0; shift -= 4) {
        const unsigned d = static_cast<unsigned>((bits >> static_cast<unsigned>(shift)) & 0x0fu);
        out.push_back(static_cast<char>(d < 10u ? ('0' + d) : ('a' + (d - 10u))));
    }
    out += ';';
}

std::string serialize_telemetry(const DecodeTelemetry & t) {
    std::string out;
    out.reserve(1024);
    out += "decode-telemetry-v1;";
    append_kv_i64(out, "n_vocab", t.n_vocab);
    append_kv_i64(out, "step_index", t.step_index);
    append_kv_i64(out, "steps_used", t.steps_used);
    append_kv_i64(out, "step_budget", t.step_budget);
    append_kv_i64(out, "input_support", t.input_support);
    append_kv_i64(out, "input_masked_neg_inf", t.input_masked_neg_inf);
    append_kv_i64(out, "grammar_mask_allowed", t.grammar_mask_allowed);
    append_kv_i64(out, "grammar_mask_rejected", t.grammar_mask_rejected);
    append_kv_i64(out, "external_mask_allowed", t.external_mask_allowed);
    append_kv_i64(out, "combined_mask_present", t.combined_mask_present);
    append_kv_i64(out, "combined_mask_allowed", t.combined_mask_allowed);
    append_kv_i64(out, "support_after_mask", t.support_after_mask);
    append_kv_i64(out, "support_after_logit_stages", t.support_after_logit_stages);
    append_kv_i64(out, "support_final", t.support_final);
    append_kv_i64(out, "masked_inf_preserved", t.masked_inf_preserved);
    append_kv_i64(out, "logits_identity", t.logits_identity);
    append_kv_i64(out, "stages_requested", t.stages_requested);
    append_kv_i64(out, "stages_applied", t.stages_applied);
    append_kv_i64(out, "stages_skipped", t.stages_skipped);
    append_kv_i64(out, "stages_reordered", t.stages_reordered);
    append_kv_i64(out, "greedy_control", t.greedy_control);
    append_kv_i64(out, "pipeline_ran", t.pipeline_ran);
    append_kv_i64(out, "sampler_ran", t.sampler_ran);
    append_kv_i64(out, "pipeline_status_code", t.pipeline_status_code);
    append_kv_i64(out, "sampling_status_code", t.sampling_status_code);
    append_kv_double(out, "pipeline_entropy_before", t.pipeline_entropy_before);
    append_kv_double(out, "pipeline_entropy_after", t.pipeline_entropy_after);
    append_kv_double(out, "pipeline_kl_divergence", t.pipeline_kl_divergence);
    append_kv_i64(out, "pipeline_top_changed", t.pipeline_top_changed);
    append_kv_double(out, "probability", t.probability);
    append_kv_double(out, "entropy", t.entropy);
    append_kv_double(out, "uniform", t.uniform);
    append_kv_i64(out, "rng_draws", t.rng_draws);
    append_kv_s(out, "input_logits_sha256", t.input_logits_sha256);
    append_kv_s(out, "post_stage_logits_sha256", t.post_stage_logits_sha256);
    append_kv_s(out, "grammar_state_sha256_before", t.grammar_state_sha256_before);
    append_kv_s(out, "grammar_state_sha256_after", t.grammar_state_sha256_after);
    append_kv_s(out, "grammar_mask_sha256", t.grammar_mask_sha256);
    append_kv_s(out, "combined_mask_sha256", t.combined_mask_sha256);
    append_kv_s(out, "pipeline_receipt_sha256", t.pipeline_receipt_sha256);
    append_kv_s(out, "sampling_trace_sha256", t.sampling_trace_sha256);
    append_kv_s(out, "sampling_receipt_sha256", t.sampling_receipt_sha256);
    return out;
}

std::string digest_logits(const float * values, int32_t n) {
    std::string bytes;
    bytes.reserve(24u + static_cast<size_t>(n) * 4u);
    append_bytes(bytes, "CYBER-LLAMA-DECODE-LOGITS-v1");
    append_u32(bytes, static_cast<uint32_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &values[i], sizeof(bits));
        append_u32(bytes, bits);
    }
    return sha256_hex(bytes);
}

std::string digest_history(const int32_t * tokens, int32_t n) {
    std::string bytes;
    bytes.reserve(32u + static_cast<size_t>(n > 0 ? n : 0) * 4u);
    append_bytes(bytes, "CYBER-LLAMA-DECODE-HISTORY-v1");
    append_u32(bytes, static_cast<uint32_t>(n > 0 ? n : 0));
    for (int32_t i = 0; i < n; ++i) {
        append_i32(bytes, tokens[i]);
    }
    return sha256_hex(bytes);
}

std::string digest_mask(const sampling_policy::TokenMask & mask) {
    std::string bytes;
    const std::vector<uint64_t> & words = mask.words();
    bytes.reserve(32u + words.size() * 8u);
    append_bytes(bytes, "CYBER-LLAMA-DECODE-MASK-v1");
    append_u64(bytes, static_cast<uint64_t>(mask.size()));
    append_u32(bytes, static_cast<uint32_t>(words.size()));
    for (uint64_t w : words) {
        append_u64(bytes, w);
    }
    return sha256_hex(bytes);
}

std::string config_bytes(const DecodeConfig & cfg) {
    std::string bytes;
    bytes.reserve(256u);
    append_bytes(bytes, "CYBER-LLAMA-DECODE-CONFIG-v1");
    append_u32(bytes, kDecodeStackVersion);
    append_i32(bytes, cfg.max_steps);
    bytes.push_back(cfg.cancelled ? '1' : '0');

    const std::vector<logit_pipeline::StageConfig> stages =
            canonical_stage_order(cfg.logit_stages);
    append_u32(bytes, static_cast<uint32_t>(stages.size()));
    append_u64(bytes, logit_pipeline::pipeline_digest(stages));
    append_u64(bytes, sampling_policy::config_digest(cfg.sampling));

    append_u32(bytes, static_cast<uint32_t>(cfg.vocab.size()));
    for (const std::string & token : cfg.vocab) {
        append_bytes(bytes, token);
    }

    if (cfg.grammar_schema.has_value()) {
        bytes.push_back('1');
        grammar_guard::GrammarGuard probe(*cfg.grammar_schema, cfg.grammar_limits);
        append_bytes(bytes, probe.state_sha256());
    } else {
        bytes.push_back('0');
    }
    return bytes;
}

Status validate_config_internal(const DecodeConfig & cfg,
                                std::string & detail,
                                std::vector<logit_pipeline::StageConfig> & norm_stages,
                                bool & reordered) {
    detail.clear();
    reordered = false;

    if (cfg.max_steps <= 0) {
        detail = "max_steps must be positive";
        return Status::InvalidConfig;
    }
    if (cfg.max_steps > kMaxSteps) {
        detail = "max_steps exceeds kMaxSteps";
        return Status::LimitExceeded;
    }
    if (cfg.vocab.size() > static_cast<size_t>(kMaxVocab)) {
        detail = "vocabulary exceeds kMaxVocab";
        return Status::LimitExceeded;
    }
    if (cfg.logit_stages.size() > static_cast<size_t>(kMaxStages)) {
        detail = "stage count exceeds kMaxStages";
        return Status::LimitExceeded;
    }

    bool seen[6] = {false, false, false, false, false, false};
    for (const logit_pipeline::StageConfig & stage : cfg.logit_stages) {
        const int32_t kind = static_cast<int32_t>(stage.kind);
        if (kind < 0 || kind > 5) {
            detail = "unsupported logit stage kind";
            return Status::InvalidStage;
        }
        if (seen[kind]) {
            detail = "duplicate logit stage kind";
            return Status::DuplicateStage;
        }
        seen[kind] = true;
    }
    const int32_t stage_rc = logit_pipeline::validate_stages(cfg.logit_stages);
    if (stage_rc == -6) {
        detail = "logit stage bounds exceeded";
        return Status::LimitExceeded;
    }
    if (stage_rc != 0) {
        detail = std::string("invalid logit stage: ") +
                 logit_pipeline::status_text(stage_rc);
        return Status::InvalidStage;
    }
    norm_stages = canonical_stage_order(cfg.logit_stages);
    for (size_t i = 0; i < norm_stages.size(); ++i) {
        if (norm_stages[i].kind != cfg.logit_stages[i].kind) {
            reordered = true;
            break;
        }
    }

    const sampling_policy::PolicyStatus sampling_status =
            sampling_policy::validate_config(cfg.sampling);
    if (sampling_status != sampling_policy::PolicyStatus::Ok) {
        detail = std::string("invalid sampling config: ") +
                 sampling_policy::status_text(sampling_status);
        return Status::InvalidConfig;
    }

    if (cfg.grammar_schema.has_value()) {
        if (cfg.vocab.empty()) {
            detail = "grammar schema configured without vocabulary";
            return Status::NoDataMissingVocabulary;
        }
        grammar_guard::GrammarGuard probe(*cfg.grammar_schema, cfg.grammar_limits);
        if (!probe.schema_supported()) {
            const grammar_guard::Result r = probe.result();
            detail = std::string("invalid grammar schema: ") + r.reason;
            if (!r.detail.empty()) {
                detail += ": ";
                detail += r.detail;
            }
            return Status::InvalidConfig;
        }
    }
    return Status::Ok;
}

Status map_pipeline_status(int32_t rc) {
    switch (rc) {
        case 0:   return Status::Ok;
        case -2:  return Status::InvalidConfig;
        case -3:  return Status::NonFiniteLogits;
        case -4:  return Status::NoDataEmptySupport;
        case -5:  return Status::NoDataMissingContext;
        case -6:  return Status::LimitExceeded;
        case -7:  return Status::MaskViolation;
        case -1:  return Status::InvalidArgument;
        default:  return Status::PipelineRejected;
    }
}

Status map_sampling_status(sampling_policy::PolicyStatus status) {
    switch (status) {
        case sampling_policy::PolicyStatus::Ok:
            return Status::Ok;
        case sampling_policy::PolicyStatus::InvalidConfig:
            return Status::InvalidConfig;
        case sampling_policy::PolicyStatus::InvalidLogits:
            return Status::InvalidLogits;
        case sampling_policy::PolicyStatus::LogitNaN:
        case sampling_policy::PolicyStatus::LogitPosInf:
            return Status::NonFiniteLogits;
        case sampling_policy::PolicyStatus::EmptySupport:
            return Status::NoDataEmptySupport;
        case sampling_policy::PolicyStatus::MaskSizeMismatch:
            return Status::ShapeMismatch;
        case sampling_policy::PolicyStatus::HistoryInvalid:
            return Status::InvalidHistory;
        case sampling_policy::PolicyStatus::NumericOverflow:
            return Status::NumericOverflow;
        case sampling_policy::PolicyStatus::LimitExceeded:
            return Status::LimitExceeded;
        case sampling_policy::PolicyStatus::TamperDetected:
            return Status::TamperDetected;
    }
    return Status::SamplerRejected;
}

} // namespace

const char * status_text(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "OK";
        case Status::NoDataEmptySupport: return "NODATA:empty-support";
        case Status::NoDataCancelled: return "NODATA:cancelled";
        case Status::NoDataStepBudget: return "NODATA:step-budget-exhausted";
        case Status::NoDataMissingContext: return "NODATA:missing-context";
        case Status::NoDataMissingVocabulary: return "NODATA:missing-vocabulary";
        case Status::NoDataGrammarIncomplete: return "NODATA:grammar-incomplete";
        case Status::InvalidConfig: return "RED:invalid-config";
        case Status::DuplicateStage: return "RED:duplicate-stage";
        case Status::InvalidStage: return "RED:invalid-stage";
        case Status::InvalidLogits: return "RED:invalid-logits";
        case Status::NonFiniteLogits: return "RED:non-finite-logits";
        case Status::ShapeMismatch: return "RED:shape-mismatch";
        case Status::InvalidHistory: return "RED:invalid-history";
        case Status::GrammarRejected: return "RED:grammar-rejected";
        case Status::GrammarStateError: return "RED:grammar-state-error";
        case Status::PipelineRejected: return "RED:pipeline-rejected";
        case Status::SamplerRejected: return "RED:sampler-rejected";
        case Status::NumericOverflow: return "RED:numeric-overflow";
        case Status::MaskViolation: return "RED:mask-violation";
        case Status::LimitExceeded: return "RED:limit-exceeded";
        case Status::TamperDetected: return "RED:tamper-detected";
        case Status::InvalidArgument: return "RED:invalid-argument";
    }
    return "RED:unknown-status";
}

bool status_is_nodata(Status status) noexcept {
    const char * text = status_text(status);
    return std::strncmp(text, "NODATA:", 7) == 0;
}

bool status_is_red(Status status) noexcept {
    const char * text = status_text(status);
    return std::strncmp(text, "RED:", 4) == 0;
}

std::string sha256_hex(const void * data, size_t len) {
    return sampling_policy::sha256_hex(data, len);
}

std::string sha256_hex(const std::string & text) {
    return sampling_policy::sha256_hex(text);
}

std::vector<logit_pipeline::StageConfig> canonical_stage_order(
        const std::vector<logit_pipeline::StageConfig> & stages) {
    std::vector<logit_pipeline::StageConfig> out = stages;
    std::stable_sort(out.begin(), out.end(),
                     [](const logit_pipeline::StageConfig & a,
                        const logit_pipeline::StageConfig & b) {
                         return static_cast<int32_t>(a.kind) <
                                static_cast<int32_t>(b.kind);
                     });
    return out;
}

Status validate_config(const DecodeConfig & cfg, std::string * detail) {
    std::string local_detail;
    std::vector<logit_pipeline::StageConfig> norm_stages;
    bool reordered = false;
    const Status st = validate_config_internal(cfg, local_detail, norm_stages,
                                               reordered);
    if (detail != nullptr) {
        *detail = local_detail;
    }
    return st;
}

std::string decode_config_sha256(const DecodeConfig & cfg) {
    return sha256_hex(config_bytes(cfg));
}

std::string DecodeTrace::serialize() const {
    std::string out;
    out.reserve(2048);
    out += "decode-trace-v1;";
    append_kv_i64(out, "version", static_cast<int64_t>(version));
    append_kv_i64(out, "status", static_cast<int64_t>(status));
    append_kv_s(out, "reason", reason);
    append_kv_s(out, "detail", detail);
    append_kv_s(out, "config_sha256", config_sha256);
    append_kv_u64(out, "stage_digest", stage_digest);
    append_kv_u64(out, "sampling_config_digest", sampling_config_digest);
    append_kv_i64(out, "step_index", step_index);
    append_kv_i64(out, "steps_used", steps_used);
    append_kv_i64(out, "token", token);
    append_kv_double(out, "probability", probability);
    append_kv_double(out, "entropy", entropy);
    append_kv_double(out, "uniform", uniform);
    append_kv_i64(out, "rng_draws", rng_draws);
    append_kv_s(out, "history_sha256", history_sha256);
    append_kv_s(out, "prev_receipt_sha256", prev_receipt_sha256);
    append_kv_s(out, "telemetry", serialize_telemetry(telemetry));
    return out;
}

std::string DecodeTrace::sha256() const {
    return sha256_hex(serialize());
}

DecodeReceipt issue_receipt(const DecodeTrace & trace) {
    DecodeReceipt receipt;
    receipt.version = trace.version;
    receipt.trace_sha256 = trace.sha256();
    receipt.receipt_sha256 = sha256_hex(
            std::string("CYBER-LLAMA-DECODE-RECEIPT-v1|") + receipt.trace_sha256);
    return receipt;
}

Status verify_receipt(const DecodeTrace & trace, const DecodeReceipt & receipt) {
    if (trace.version != kDecodeStackVersion ||
        receipt.version != trace.version) {
        return Status::TamperDetected;
    }
    const std::string trace_sha = trace.sha256();
    if (receipt.trace_sha256 != trace_sha) {
        return Status::TamperDetected;
    }
    const std::string expected = sha256_hex(
            std::string("CYBER-LLAMA-DECODE-RECEIPT-v1|") + trace_sha);
    if (receipt.receipt_sha256 != expected) {
        return Status::TamperDetected;
    }
    return Status::Ok;
}

Status verify_result(const DecodeResult & result) {
    const Status receipt_status = verify_receipt(result.trace, result.receipt);
    if (receipt_status != Status::Ok) {
        return Status::TamperDetected;
    }
    if (result.trace.version != kDecodeStackVersion) {
        return Status::TamperDetected;
    }
    if (result.status != result.trace.status ||
        result.reason != result.trace.reason ||
        result.detail != result.trace.detail ||
        result.step_index != result.trace.step_index ||
        result.steps_used != result.trace.steps_used ||
        result.token != result.trace.token ||
        result.probability != result.trace.probability ||
        result.entropy != result.trace.entropy ||
        result.uniform != result.trace.uniform ||
        result.rng_draws != result.trace.rng_draws) {
        return Status::TamperDetected;
    }
    if (serialize_telemetry(result.telemetry) !=
        serialize_telemetry(result.trace.telemetry)) {
        return Status::TamperDetected;
    }
    if ((result.pipeline_ran ? 1 : 0) !=
            result.trace.telemetry.pipeline_ran ||
        (result.sampler_ran ? 1 : 0) !=
            result.trace.telemetry.sampler_ran) {
        return Status::TamperDetected;
    }
    if (result.pipeline_ran) {
        if (result.pipeline_result.receipt_sha256 !=
            result.trace.telemetry.pipeline_receipt_sha256) {
            return Status::TamperDetected;
        }
    }
    if (result.sampler_ran) {
        if (sampling_policy::verify_receipt(result.sampling.trace,
                                            result.sampling.receipt) !=
            sampling_policy::PolicyStatus::Ok) {
            return Status::TamperDetected;
        }
        if (result.sampling.trace.sha256() !=
                result.trace.telemetry.sampling_trace_sha256 ||
            result.sampling.receipt.receipt_sha256 !=
                result.trace.telemetry.sampling_receipt_sha256) {
            return Status::TamperDetected;
        }
    }
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// DecodeStack
// ---------------------------------------------------------------------------

Status DecodeStack::configure(const DecodeConfig & config) {
    std::string detail;
    std::vector<logit_pipeline::StageConfig> norm_stages;
    bool reordered = false;
    const Status st = validate_config_internal(config, detail, norm_stages,
                                               reordered);
    if (st != Status::Ok) {
        return st;
    }

    DecodeConfig normalized = config;
    normalized.logit_stages = norm_stages;

    std::optional<grammar_guard::GrammarGuard> new_guard;
    if (normalized.grammar_schema.has_value()) {
        new_guard.emplace(*normalized.grammar_schema, normalized.grammar_limits);
        if (!new_guard->schema_supported()) {
            return Status::InvalidConfig;
        }
    }

    const std::string new_sha = decode_config_sha256(normalized);
    const uint64_t new_stage_digest =
            logit_pipeline::pipeline_digest(normalized.logit_stages);
    const uint64_t new_sampling_digest =
            sampling_policy::config_digest(normalized.sampling);

    config_ = std::move(normalized);
    guard_ = std::move(new_guard);
    config_sha256_ = new_sha;
    stage_digest_ = new_stage_digest;
    sampling_digest_ = new_sampling_digest;
    stages_reordered_ = reordered;
    steps_used_ = 0;
    generated_.clear();
    last_receipt_sha256_ = "none";
    configured_ = true;
    return Status::Ok;
}

Status DecodeStack::reset() {
    if (!configured_) {
        return Status::InvalidConfig;
    }
    if (guard_.has_value()) {
        guard_->reset();
    }
    steps_used_ = 0;
    generated_.clear();
    last_receipt_sha256_ = "none";
    return Status::Ok;
}

std::string DecodeStack::grammar_state_sha256() const {
    if (!guard_.has_value()) {
        return "none";
    }
    return guard_->state_sha256();
}

bool DecodeStack::grammar_failed() const noexcept {
    return guard_.has_value() && guard_->failed();
}

Status DecodeStack::decode_step(const float * logits, int32_t n_vocab,
                                const int32_t * history, int32_t n_history,
                                const logit_pipeline::StageContext & stage_context,
                                bool cancel,
                                DecodeResult * out_result,
                                float * out_logits) {
    DecodeInput input;
    input.logits = logits;
    input.n_vocab = n_vocab;
    input.history = history;
    input.n_history = n_history;
    input.stage_context = stage_context;
    input.candidate_mask = nullptr;
    input.cancel = cancel;
    return decode_step(input, out_result, out_logits);
}

Status DecodeStack::decode_step(const DecodeInput & input,
                                DecodeResult * out_result,
                                float * out_logits) {
    DecodeResult local;
    local.step_index = steps_used_ + 1;
    local.steps_used = steps_used_;
    local.trace.version = kDecodeStackVersion;
    local.trace.config_sha256 = configured_ ? config_sha256_ : "unconfigured";
    local.trace.stage_digest = configured_ ? stage_digest_ : 0;
    local.trace.sampling_config_digest = configured_ ? sampling_digest_ : 0;
    local.trace.step_index = local.step_index;
    local.trace.steps_used = steps_used_;
    local.telemetry.step_index = local.step_index;
    local.telemetry.steps_used = steps_used_;
    local.telemetry.step_budget = configured_ ? config_.max_steps : 0;
    local.telemetry.stages_reordered = stages_reordered_ ? 1 : 0;
    local.telemetry.greedy_control =
            (configured_ &&
             (config_.sampling.greedy || config_.sampling.temperature == 0.0))
                    ? 1
                    : 0;

    auto finish = [&](Status st, const std::string & detail) -> Status {
        local.status = st;
        local.reason = status_text(st);
        local.detail = detail;
        if (st != Status::Ok) {
            local.token = -1;
            local.probability = 0.0;
            local.entropy = 0.0;
            local.uniform = 0.0;
            local.rng_draws = 0;
        }
        local.steps_used = steps_used_;
        local.telemetry.steps_used = steps_used_;
        local.telemetry.probability = local.probability;
        local.telemetry.entropy = local.entropy;
        local.telemetry.uniform = local.uniform;
        local.telemetry.rng_draws = local.rng_draws;
        local.telemetry.pipeline_ran = local.pipeline_ran ? 1 : 0;
        local.telemetry.sampler_ran = local.sampler_ran ? 1 : 0;

        local.trace.version = kDecodeStackVersion;
        local.trace.status = st;
        local.trace.reason = local.reason;
        local.trace.detail = local.detail;
        local.trace.config_sha256 =
                configured_ ? config_sha256_ : std::string("unconfigured");
        local.trace.stage_digest = configured_ ? stage_digest_ : 0;
        local.trace.sampling_config_digest =
                configured_ ? sampling_digest_ : 0;
        local.trace.step_index = local.step_index;
        local.trace.steps_used = local.steps_used;
        local.trace.token = local.token;
        local.trace.probability = local.probability;
        local.trace.entropy = local.entropy;
        local.trace.uniform = local.uniform;
        local.trace.rng_draws = local.rng_draws;
        local.trace.prev_receipt_sha256 = last_receipt_sha256_;
        local.trace.telemetry = local.telemetry;
        local.receipt = issue_receipt(local.trace);
        if (st == Status::Ok) {
            last_receipt_sha256_ = local.receipt.receipt_sha256;
        }
        if (out_result != nullptr) {
            *out_result = local;
        }
        return st;
    };

    if (!configured_) {
        return finish(Status::InvalidConfig, "decoder is not configured");
    }
    if (config_.cancelled || input.cancel) {
        return finish(Status::NoDataCancelled, "decode cancelled");
    }
    if (steps_used_ >= config_.max_steps) {
        return finish(Status::NoDataStepBudget, "step budget exhausted");
    }
    if (input.logits == nullptr || input.n_vocab <= 0) {
        return finish(Status::InvalidLogits,
                      "logits pointer is null or n_vocab is non-positive");
    }
    const int32_t n = input.n_vocab;
    if (n > kMaxVocab) {
        return finish(Status::LimitExceeded, "n_vocab exceeds kMaxVocab");
    }
    if (guard_.has_value() && config_.vocab.empty()) {
        return finish(Status::NoDataMissingVocabulary,
                      "grammar schema requires a vocabulary");
    }
    if ((!config_.vocab.empty() || guard_.has_value()) &&
        config_.vocab.size() != static_cast<size_t>(n)) {
        return finish(Status::ShapeMismatch,
                      "vocabulary size does not match n_vocab");
    }
    if (input.candidate_mask != nullptr &&
        input.candidate_mask->size() != static_cast<size_t>(n)) {
        return finish(Status::ShapeMismatch,
                      "candidate mask size does not match n_vocab");
    }

    // History validation matches sampling_policy's contract.
    if (input.n_history < 0) {
        return finish(Status::InvalidHistory, "negative history length");
    }
    if (input.n_history > sampling_policy::kMaxHistory) {
        return finish(Status::LimitExceeded, "history exceeds kMaxHistory");
    }
    if (input.n_history > 0 && input.history == nullptr) {
        return finish(Status::InvalidHistory,
                      "history pointer is null with positive length");
    }
    for (int32_t i = 0; i < input.n_history; ++i) {
        if (input.history[i] < 0 || input.history[i] >= n) {
            return finish(Status::InvalidHistory,
                          "history token id out of range");
        }
    }

    // Snapshot and validate logits: finite or exactly -INFINITY only.
    std::vector<float> input_snapshot(static_cast<size_t>(n));
    std::memcpy(input_snapshot.data(), input.logits,
                static_cast<size_t>(n) * sizeof(float));
    local.telemetry.n_vocab = n;
    local.telemetry.input_logits_sha256 =
            digest_logits(input_snapshot.data(), n);
    local.trace.history_sha256 =
            digest_history(input.history, input.n_history);

    int32_t input_support = 0;
    int32_t neg_inf_count = 0;
    for (int32_t i = 0; i < n; ++i) {
        const float v = input_snapshot[static_cast<size_t>(i)];
        if (!is_valid_logit_f(v)) {
            return finish(Status::NonFiniteLogits,
                          "input logits contain NaN or +INFINITY");
        }
        if (is_neg_inf_f(v)) {
            ++neg_inf_count;
        } else if (std::isfinite(v)) {
            ++input_support;
        }
    }
    local.telemetry.input_support = input_support;
    local.telemetry.input_masked_neg_inf = neg_inf_count;
    if (input_support == 0) {
        return finish(Status::NoDataEmptySupport,
                      "input logits have empty finite support");
    }

    // Grammar state / candidate mask.
    bool has_mask = false;
    sampling_policy::TokenMask combined_mask;
    if (guard_.has_value()) {
        if (!guard_->schema_supported()) {
            return finish(Status::GrammarStateError,
                          "grammar guard has unsupported schema");
        }
        if (guard_->failed()) {
            return finish(Status::GrammarStateError,
                          "grammar guard is in a failed state");
        }
        local.telemetry.grammar_state_sha256_before =
                guard_->state_sha256();
        combined_mask.reset(static_cast<size_t>(n), false);
        int32_t allowed = 0;
        for (int32_t i = 0; i < n; ++i) {
            const bool ok = guard_->allows(
                    config_.vocab[static_cast<size_t>(i)]);
            if (ok) {
                combined_mask.set(static_cast<size_t>(i), true);
                ++allowed;
            }
        }
        local.telemetry.grammar_mask_allowed = allowed;
        local.telemetry.grammar_mask_rejected = n - allowed;
        local.telemetry.grammar_mask_sha256 = digest_mask(combined_mask);
        has_mask = true;
    }
    if (input.candidate_mask != nullptr) {
        int32_t external_allowed = 0;
        for (int32_t i = 0; i < n; ++i) {
            if (input.candidate_mask->get(static_cast<size_t>(i))) {
                ++external_allowed;
            }
        }
        local.telemetry.external_mask_allowed = external_allowed;
        if (!has_mask) {
            combined_mask = *input.candidate_mask;
            has_mask = true;
        } else {
            for (int32_t i = 0; i < n; ++i) {
                if (!input.candidate_mask->get(static_cast<size_t>(i))) {
                    combined_mask.set(static_cast<size_t>(i), false);
                }
            }
        }
    }
    if (has_mask) {
        local.telemetry.combined_mask_present = 1;
        local.telemetry.combined_mask_sha256 = digest_mask(combined_mask);
        int32_t combined_allowed = 0;
        for (int32_t i = 0; i < n; ++i) {
            if (combined_mask.get(static_cast<size_t>(i))) {
                ++combined_allowed;
            }
        }
        local.telemetry.combined_mask_allowed = combined_allowed;
        if (combined_allowed == 0) {
            return finish(Status::NoDataEmptySupport,
                          "grammar/external mask rejected every token");
        }
    }

    std::vector<float> work = input_snapshot;
    if (has_mask) {
        for (int32_t i = 0; i < n; ++i) {
            float & v = work[static_cast<size_t>(i)];
            if (std::isfinite(v) &&
                !combined_mask.get(static_cast<size_t>(i))) {
                v = kNegInfF;
            }
        }
    }
    const int32_t support_after_mask = count_finite_f(work.data(), n);
    local.telemetry.support_after_mask = support_after_mask;
    if (support_after_mask == 0) {
        return finish(Status::NoDataEmptySupport,
                      "mask left no finite support");
    }

    // Logit intervention stages (canonical order).
    std::vector<float> staged(static_cast<size_t>(n), 0.0f);
    logit_pipeline::ProcessResult pipeline_result;
    const int32_t pipeline_rc = logit_pipeline::process_logits(
            config_.logit_stages, work.data(), n, input.stage_context,
            staged.data(), &pipeline_result);
    local.pipeline_result = pipeline_result;
    local.pipeline_ran = true;
    local.telemetry.pipeline_ran = 1;
    local.telemetry.pipeline_status_code = pipeline_rc;
    local.telemetry.pipeline_receipt_sha256 =
            pipeline_result.receipt_sha256;
    local.telemetry.stages_requested =
            pipeline_result.telemetry.n_stages_requested;
    local.telemetry.stages_applied =
            pipeline_result.telemetry.n_stages_applied;
    local.telemetry.stages_skipped =
            pipeline_result.telemetry.n_stages_skipped;
    local.telemetry.pipeline_entropy_before =
            pipeline_result.telemetry.entropy_before;
    local.telemetry.pipeline_entropy_after =
            pipeline_result.telemetry.entropy_after;
    local.telemetry.pipeline_kl_divergence =
            pipeline_result.telemetry.kl_divergence;
    local.telemetry.pipeline_top_changed =
            pipeline_result.telemetry.top_changed;
    if (pipeline_rc != 0) {
        return finish(map_pipeline_status(pipeline_rc),
                      std::string("logit pipeline: ") +
                              pipeline_result.typed_status);
    }
    local.telemetry.post_stage_logits_sha256 =
            digest_logits(staged.data(), n);

    // Mask preservation audit over both original -INF and newly masked slots.
    bool preserved = true;
    for (int32_t i = 0; i < n; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (is_neg_inf_f(input_snapshot[idx]) &&
            !is_neg_inf_f(staged[idx])) {
            preserved = false;
        }
        if (has_mask && std::isfinite(input_snapshot[idx]) &&
            !combined_mask.get(idx) && !is_neg_inf_f(staged[idx])) {
            preserved = false;
        }
    }
    local.telemetry.masked_inf_preserved = preserved ? 1 : 0;
    if (!preserved) {
        return finish(Status::MaskViolation,
                      "a masked -INFINITY slot was not preserved");
    }
    const int32_t support_after_stages =
            count_finite_f(staged.data(), n);
    local.telemetry.support_after_logit_stages = support_after_stages;
    if (support_after_stages == 0) {
        return finish(Status::NoDataEmptySupport,
                      "logit stages left no finite support");
    }
    local.telemetry.logits_identity =
            (std::memcmp(input_snapshot.data(), staged.data(),
                         static_cast<size_t>(n) * sizeof(float)) == 0)
                    ? 1
                    : 0;

    // Sampling.
    sampling_policy::HistoryView history_view;
    history_view.tokens = input.history;
    history_view.n_tokens = input.n_history;
    sampling_policy::SampleResult sample_result;
    const sampling_policy::PolicyStatus sampling_status =
            sampling_policy::sample_logits(
                    config_.sampling, staged.data(), n, history_view,
                    has_mask ? &combined_mask : nullptr, &sample_result);
    local.sampling = sample_result;
    local.sampler_ran = true;
    local.telemetry.sampler_ran = 1;
    local.telemetry.sampling_status_code =
            static_cast<int32_t>(sampling_status);
    local.telemetry.sampling_trace_sha256 =
            sample_result.trace.sha256();
    local.telemetry.sampling_receipt_sha256 =
            sample_result.receipt.receipt_sha256;
    if (sampling_status != sampling_policy::PolicyStatus::Ok) {
        return finish(map_sampling_status(sampling_status),
                      std::string("sampling: ") +
                              sampling_policy::status_text(sampling_status));
    }
    if (sample_result.token < 0 || sample_result.token >= n) {
        return finish(Status::SamplerRejected,
                      "sampler returned an out-of-range token");
    }
    local.token = sample_result.token;
    local.probability = sample_result.probability;
    local.entropy = sample_result.entropy;
    local.uniform = sample_result.trace.uniform;
    local.rng_draws = sample_result.trace.rng_draws;
    local.telemetry.support_final = sample_result.trace.support_final;
    local.telemetry.uniform = local.uniform;
    local.telemetry.rng_draws = local.rng_draws;

    // Advance grammar state on success only (mask already guaranteed viable).
    if (guard_.has_value()) {
        const std::string & selected_text =
                config_.vocab[static_cast<size_t>(local.token)];
        const grammar_guard::Result fed = guard_->feed(selected_text);
        if (!fed.ok()) {
            local.telemetry.grammar_state_sha256_after =
                    guard_->state_sha256();
            Status st = Status::GrammarRejected;
            if (fed.status == grammar_guard::Status::LimitExceeded) {
                st = Status::LimitExceeded;
            }
            return finish(st,
                          std::string("grammar rejected selected token: ") +
                                  fed.reason);
        }
        local.telemetry.grammar_state_sha256_after =
                guard_->state_sha256();
    }

    // Commit step, copy post-stage logits if requested, then seal receipt.
    if (out_logits != nullptr) {
        std::memcpy(out_logits, staged.data(),
                    static_cast<size_t>(n) * sizeof(float));
    }
    ++steps_used_;
    generated_.push_back(local.token);
    return finish(Status::Ok, "ok");
}

Status DecodeStack::finish(std::string * detail) {
    if (!configured_) {
        if (detail != nullptr) *detail = "decoder is not configured";
        return Status::InvalidConfig;
    }
    if (!guard_.has_value()) {
        if (detail != nullptr) *detail = "no grammar configured";
        return Status::Ok;
    }
    if (guard_->failed()) {
        if (detail != nullptr) {
            *detail = "grammar guard is in a failed state";
        }
        return Status::GrammarStateError;
    }
    const grammar_guard::Result r = guard_->finish();
    if (r.ok()) {
        if (detail != nullptr) *detail = "grammar complete";
        return Status::Ok;
    }
    if (detail != nullptr) {
        *detail = r.reason;
        if (!r.detail.empty()) {
            *detail += ": ";
            *detail += r.detail;
        }
    }
    if (r.status == grammar_guard::Status::Truncated) {
        return Status::NoDataGrammarIncomplete;
    }
    if (r.status == grammar_guard::Status::LimitExceeded) {
        return Status::LimitExceeded;
    }
    return Status::GrammarRejected;
}

} // namespace decode_stack
} // namespace cyber_llama
