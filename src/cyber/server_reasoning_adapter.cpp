// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module server_reasoning_adapter; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (adapter composing completed reasoning/firewall/parser modules).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// -----------------------------------------------------------------------------
// cyber-llama deterministic server reasoning / firewall / verification adapter
// prototype (clean-room, R416). Composition only: no existing module is
// modified; every stage delegates to a completed cyber-llama prototype and this
// adapter owns typed control flow, resource/cancel gates and the sealed
// receipt. Classical scalar CPU only; no wall clock, randomness, network or
// filesystem I/O. All fixtures are SYNTHETIC.
// -----------------------------------------------------------------------------

#include "cyber_llama/server_reasoning_adapter.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace server_reasoning {

namespace {

bool starts_with(std::string_view text, std::string_view prefix) {
    return text.size() >= prefix.size() &&
           text.compare(0u, prefix.size(), prefix) == 0;
}

bool contains(std::string_view hay, std::string_view needle) {
    return hay.find(needle) != std::string_view::npos;
}

std::string u32(uint32_t value) { return std::to_string(value); }
std::string u64(uint64_t value) { return std::to_string(value); }

std::string json_string(std::string_view raw) {
    return "\"" + prompt_firewall::json_escape(raw) + "\"";
}

std::string json_bool(bool value) { return value ? "true" : "false"; }

std::string json_string_array(const std::vector<std::string> & values) {
    std::string out = "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out += ",";
        out += json_string(values[i]);
    }
    out += "]";
    return out;
}

void push_unique(std::vector<std::string> & values, const std::string & value) {
    if (value.empty()) return;
    if (std::find(values.begin(), values.end(), value) == values.end()) {
        values.push_back(value);
    }
}

std::vector<std::string> sorted_unique(std::vector<std::string> values) {
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
    return values;
}

std::string ascii_lower(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    for (char ch : raw) {
        out.push_back(static_cast<char>(
            std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

std::string trim_copy(std::string_view raw) {
    size_t begin = 0;
    size_t end = raw.size();
    while (begin < end &&
           std::isspace(static_cast<unsigned char>(raw[begin]))) {
        ++begin;
    }
    while (end > begin &&
           std::isspace(static_cast<unsigned char>(raw[end - 1u]))) {
        --end;
    }
    return std::string(raw.substr(begin, end - begin));
}

std::vector<std::string> word_tokens(std::string_view text) {
    std::vector<std::string> out;
    std::string current;
    for (char ch : text) {
        const unsigned char byte = static_cast<unsigned char>(ch);
        if (std::isalnum(byte)) {
            current.push_back(static_cast<char>(std::tolower(byte)));
        } else if (!current.empty()) {
            out.push_back(current);
            current.clear();
        }
    }
    if (!current.empty()) out.push_back(current);
    return out;
}

bool vector_contains(const std::vector<std::string> & values,
                     const std::string & needle) {
    return std::find(values.begin(), values.end(), needle) != values.end();
}

bool claim_supported_by_evidence(std::string_view claim,
                                 std::string_view evidence_text) {
    if (claim.empty() || evidence_text.empty()) return false;
    const std::string lc_claim = ascii_lower(claim);
    const std::string lc_ev = ascii_lower(evidence_text);
    if (lc_ev.find(lc_claim) != std::string::npos) return true;
    const std::vector<std::string> wanted = word_tokens(claim);
    if (wanted.empty()) return false;
    const std::vector<std::string> got = word_tokens(evidence_text);
    for (const std::string & token : wanted) {
        if (!vector_contains(got, token)) return false;
    }
    return true;
}

std::string derived_claim(const EvidenceItem & item) {
    if (!item.claim_key.empty() && !item.claim_value.empty()) {
        return item.claim_key + " is " + item.claim_value;
    }
    return trim_copy(item.text);
}

std::string evidence_anchor(const EvidenceItem & item) {
    return item.anchor.empty() ? item.id : item.anchor;
}

std::string evidence_provenance(const EvidenceItem & item) {
    if (!item.url.empty()) return item.url;
    return "synthetic:corpus:" + item.id;
}

// -----------------------------------------------------------------------------
// Labels / typed code reasons
// -----------------------------------------------------------------------------

const char * kind_name(Kind kind) {
    switch (kind) {
        case Kind::Ok: return "Ok";
        case Kind::NoData: return "NoData";
        case Kind::Red: return "Red";
    }
    return "Unknown";
}

// -----------------------------------------------------------------------------
// Response helpers
// -----------------------------------------------------------------------------

void add_stage(Response & response, Stage stage, const std::string & status,
               const std::string & detail, const std::string & artifact,
               uint32_t cost, Metrics * metrics) {
    StageReceipt record;
    record.stage = stage;
    record.status = status;
    record.detail = detail;
    record.artifact_sha256 = artifact;
    record.cost_units = cost;
    response.stages.push_back(std::move(record));
    response.cost_units += cost;
    if (metrics != nullptr) {
        metrics->stage_runs[static_cast<size_t>(stage)]++;
        metrics->total_cost_units += cost;
    }
    if (starts_with(status, "NODATA:")) push_unique(response.nodata, status);
    if (starts_with(status, "RED:")) push_unique(response.red, status);
}

void finalize_response(Response & response) {
    response.quarantined = sorted_unique(response.quarantined);
    response.nodata = sorted_unique(response.nodata);
    response.red = sorted_unique(response.red);
    if (response.kind != Kind::Ok) {
        response.answer.clear();
        response.citations.clear();
        response.verified_claims.clear();
        response.grounded = false;
        response.verified = false;
        response.abstained = true;
    }
    response.answer_sha256 = sha256_hex(response.answer);
    response.receipt_json = response_canonical_json(response);
    response.receipt_sha256 = sha256_hex(response.receipt_json);
}

bool stage_gate(Response & response, const Request & request,
                const Config & config, Stage stage, Metrics * metrics) {
    if (request.canceled ||
        request.cancel_at_stage == static_cast<uint32_t>(stage)) {
        add_stage(response, stage, "NODATA:canceled", "cancel-gate", "", 0,
                  metrics);
        response.kind = Kind::NoData;
        response.code = Code::NoDataCanceled;
        response.reason = "NODATA:canceled";
        if (metrics != nullptr) metrics->canceled++;
        finalize_response(response);
        return false;
    }
    if (response.cost_units > config.max_cost_units) {
        add_stage(response, stage, "NODATA:budget-exhausted",
                  "cost=" + u64(response.cost_units) +
                      ";max=" + u64(config.max_cost_units),
                  "", 0, metrics);
        response.kind = Kind::NoData;
        response.code = Code::NoDataBudgetExhausted;
        response.reason = "NODATA:budget-exhausted";
        if (metrics != nullptr) metrics->budget_exhausted++;
        finalize_response(response);
        return false;
    }
    return true;
}

bool budget_after_stage(Response & response, const Config & config,
                        Stage stage, Metrics * metrics) {
    if (response.kind != Kind::Ok || response.cost_units <= config.max_cost_units) {
        return true;
    }
    add_stage(response, stage, "NODATA:budget-exhausted",
              "cost=" + u64(response.cost_units) +
                  ";max=" + u64(config.max_cost_units),
              "", 0, metrics);
    response.kind = Kind::NoData;
    response.code = Code::NoDataBudgetExhausted;
    response.reason = "NODATA:budget-exhausted";
    if (metrics != nullptr) metrics->budget_exhausted++;
    finalize_response(response);
    return false;
}

bool validate_config(const Config & config, std::string & why) {
    if (config.producer_id.empty() || config.critic_id.empty() ||
        config.verifier_id.empty() || config.judge_id.empty()) {
        why = "empty-plane-id";
        return false;
    }
    if (config.producer_id == config.judge_id ||
        config.producer_id == config.verifier_id ||
        config.verifier_id == config.judge_id ||
        config.producer_id == config.critic_id ||
        config.critic_id == config.judge_id ||
        config.critic_id == config.verifier_id) {
        why = "plane-id-collision";
        return false;
    }
    if (config.judge_id == std::string(reasoner::kProducerId) ||
        config.verifier_id == std::string(reasoner::kProducerId) ||
        config.judge_id == std::string(reason_modes::kReasonModesProducer)) {
        why = "judge-collides-with-producer";
        return false;
    }
    if (!config.require_independent_verifier) {
        why = "independent-verifier-gate-disabled";
        return false;
    }
    if (!config.enforce_tool_sandbox) {
        why = "sandbox-gate-disabled";
        return false;
    }
    if (!config.require_attribution || !config.require_grounding) {
        why = "attribution-or-grounding-gate-disabled";
        return false;
    }
    if (config.max_model_text_bytes == 0u || config.max_evidence_items == 0u ||
        config.max_evidence_bytes == 0u || config.max_samples == 0u ||
        config.max_tools == 0u || config.max_tool_calls == 0u ||
        config.max_cost_units == 0u) {
        why = "zero-resource-limit";
        return false;
    }
    return true;
}

bool validate_request_limits(const Request & request, const Config & config,
                             std::string & why) {
    if (request.question.empty()) {
        why = "empty-question";
        return false;
    }
    if (request.model_text.size() > config.max_model_text_bytes) {
        why = "model-text-bytes";
        return false;
    }
    if (request.evidence.size() > config.max_evidence_items) {
        why = "evidence-count";
        return false;
    }
    size_t evidence_bytes = 0u;
    std::set<std::string> ids;
    for (const EvidenceItem & item : request.evidence) {
        if (item.id.empty()) {
            why = "evidence-id-empty";
            return false;
        }
        if (!ids.insert(item.id).second) {
            why = "evidence-id-duplicate";
            return false;
        }
        evidence_bytes += item.text.size();
        if (evidence_bytes > config.max_evidence_bytes) {
            why = "evidence-bytes";
            return false;
        }
        if (!std::isfinite(item.reliability) || item.reliability < 0.0 ||
            item.reliability > 1.0) {
            why = "evidence-reliability";
            return false;
        }
    }
    if (request.samples.size() > config.max_samples) {
        why = "sample-count";
        return false;
    }
    if (request.tool_specs.size() > config.max_tools) {
        why = "tool-spec-count";
        return false;
    }
    if (request.route != Route::Auto &&
        static_cast<uint32_t>(request.route) >=
            static_cast<uint32_t>(Route::Count)) {
        why = "route-invalid";
        return false;
    }
    if (request.cancel_at_stage != kNoCancel &&
        request.cancel_at_stage >= static_cast<uint32_t>(Stage::Count)) {
        why = "cancel-stage-invalid";
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Native reasoner bridge callbacks
// -----------------------------------------------------------------------------

struct NativeBridgeCtx {
    const Request * request = nullptr;
    const Config * config = nullptr;
    std::vector<const EvidenceItem *> evidence;

    const EvidenceItem * find_by_id(const std::string & id) const {
        for (const EvidenceItem * item : evidence) {
            if (item->id == id) return item;
        }
        return nullptr;
    }

    const EvidenceItem * match_claim(const std::string & claim) const {
        for (const NativeEvidenceLink & link : request->native.evidence_links) {
            if (link.claim != claim) continue;
            const EvidenceItem * item = find_by_id(link.evidence_id);
            if (item != nullptr) return item;
            return nullptr;
        }
        for (const EvidenceItem * item : evidence) {
            if (claim == trim_copy(item->text)) return item;
            if (claim == derived_claim(*item)) return item;
            if (claim == evidence_anchor(*item)) return item;
        }
        return nullptr;
    }
};

reasoner::EvidenceResult native_fetch_evidence(
        void * raw, const reasoner::EvidenceRequest & request) {
    auto * ctx = static_cast<NativeBridgeCtx *>(raw);
    reasoner::EvidenceResult out;
    if (ctx == nullptr || ctx->request == nullptr) {
        out.ok = false;
        out.reason = "NODATA:no-evidence";
        return out;
    }
    const EvidenceItem * item = ctx->match_claim(request.claim);
    if (item == nullptr) {
        out.ok = false;
        out.reason = "NODATA:no-evidence";
        return out;
    }
    reasoner::EvidenceSpan span;
    span.text = item->text;
    span.source = evidence_provenance(*item);
    span.anchor = evidence_anchor(*item);
    span.content_digest = 0; // engine computes from text
    out.ok = true;
    out.reason = "OK:evidence";
    out.spans.push_back(std::move(span));
    return out;
}

reasoner::VerifyResponse native_verify(void * raw,
                                       const reasoner::VerifyRequest & request) {
    auto * ctx = static_cast<NativeBridgeCtx *>(raw);
    reasoner::VerifyResponse out;
    if (ctx == nullptr || ctx->config == nullptr) return out;
    out.verifier_id = ctx->config->verifier_id;
    if (claim_supported_by_evidence(request.claim, request.evidence.text)) {
        out.verdict = reasoner::TruthVerdict::Supported;
        out.cited_anchor = request.evidence.anchor;
        out.reason = "OK:anchored-support";
    } else {
        out.verdict = reasoner::TruthVerdict::Unknown;
        out.reason = "NODATA:unanchored";
    }
    return out;
}

reasoner::JudgeResponse native_judge(void * raw,
                                     const reasoner::JudgeRequest & request) {
    auto * ctx = static_cast<NativeBridgeCtx *>(raw);
    reasoner::JudgeResponse out;
    if (ctx == nullptr || ctx->config == nullptr) return out;
    out.judge_id = ctx->config->judge_id;
    if (request.claim.empty()) {
        out.verdict = reasoner::JudgeVerdict::Rejected;
        out.reason = "RED:empty-claim";
    } else if (request.citations.empty()) {
        out.verdict = reasoner::JudgeVerdict::Rejected;
        out.reason = "RED:uncited-claim";
    } else {
        out.verdict = reasoner::JudgeVerdict::Approved;
        out.reason = "OK:independent-approved";
    }
    return out;
}

struct LogicalClockCtx {
    uint64_t calls = 0;
};

uint64_t logical_clock_cb(void * raw) {
    auto * ctx = static_cast<LogicalClockCtx *>(raw);
    if (ctx == nullptr) return 0u;
    const uint64_t value = ctx->calls * 10u;
    ctx->calls++;
    return value;
}

std::string arg_value_to_string(const tool_call_parser::ArgValue & value) {
    switch (value.type) {
        case tool_call_parser::ArgType::String:
        case tool_call_parser::ArgType::Enum:
            return value.text;
        case tool_call_parser::ArgType::Integer:
            return std::to_string(value.integer);
        case tool_call_parser::ArgType::Number:
            return value.to_json();
        case tool_call_parser::ArgType::Boolean:
            return value.boolean ? "true" : "false";
        case tool_call_parser::ArgType::Null:
            return "null";
        case tool_call_parser::ArgType::Array:
        case tool_call_parser::ArgType::Object:
        case tool_call_parser::ArgType::Any:
        default:
            return value.to_json();
    }
}

const tool_call_parser::ArgValue * find_parsed_arg(
        const tool_call_parser::ToolCall & call, const char * name) {
    for (const auto & kv : call.arguments) {
        if (kv.first == name) return &kv.second;
    }
    return nullptr;
}

std::string string_arg(const tool_call_parser::ToolCall & call,
                       std::initializer_list<const char *> names) {
    for (const char * name : names) {
        const tool_call_parser::ArgValue * value = find_parsed_arg(call, name);
        if (value != nullptr &&
            (value->type == tool_call_parser::ArgType::String ||
             value->type == tool_call_parser::ArgType::Enum)) {
            return value->text;
        }
    }
    return std::string();
}

uint16_t port_arg(const tool_call_parser::ToolCall & call) {
    const tool_call_parser::ArgValue * value = find_parsed_arg(call, "port");
    if (value == nullptr) return 0u;
    if (value->type == tool_call_parser::ArgType::Integer &&
        value->integer > 0 && value->integer <= 65535) {
        return static_cast<uint16_t>(value->integer);
    }
    return 0u;
}

const tool_sandbox::ToolSchema * find_sandbox_schema(
        const tool_sandbox::SandboxPolicy & policy, const std::string & tool) {
    for (const tool_sandbox::ToolSchema & schema : policy.tools) {
        if (schema.name == tool) return &schema;
    }
    return nullptr;
}

// -----------------------------------------------------------------------------
// Pipeline conversion
// -----------------------------------------------------------------------------

void push_pipeline_evidence(const EvidenceItem & item,
                            std::vector<full_pipeline::EvidenceDoc> & out) {
    full_pipeline::EvidenceDoc doc;
    doc.id = item.id;
    doc.url = item.url;
    doc.title = item.title;
    doc.text = item.text;
    doc.claim_key = item.claim_key;
    doc.claim_value = item.claim_value;
    doc.provider_score = item.score;
    doc.published_ms = item.published_ms;
    doc.permissive = item.permissive;
    out.push_back(std::move(doc));
}

// -----------------------------------------------------------------------------
// Route execution helpers
// -----------------------------------------------------------------------------

std::string score_kind_prefix(Kind kind, const std::string & reason) {
    if (starts_with(reason, "NODATA:") || starts_with(reason, "RED:")) {
        return reason;
    }
    return kind == Kind::NoData ? ("NODATA:" + reason) : ("RED:" + reason);
}

struct RunState {
    const Request * request = nullptr;
    const Config * config = nullptr;
    Metrics * metrics = nullptr;
    Response response;
    std::string sanitized_question;
    std::string model_text_for_parse;
    tool_call_parser::ParseResult parse_result;
    bool has_parse_result = false;
    std::string statement; // verified claim / answer statement
    std::string candidate_answer;
    std::string candidate_claim;
    bool route_uses_evidence_attribution = false;
};

bool run_config_stage(RunState & state) {
    const Request & req = *state.request;
    const Config & cfg = *state.config;
    // Stage gate is checked by caller.
    std::string why;
    if (!validate_config(cfg, why)) {
        add_stage(state.response, Stage::Config, "RED:invalid-config", why, "", 0u,
                  state.metrics);
        if (state.metrics != nullptr) state.metrics->config_rejected++;
        state.response.kind = Kind::Red;
        state.response.code = Code::RedInvalidConfig;
        state.response.reason = "RED:invalid-config";
        finalize_response(state.response);
        return false;
    }
    if (!validate_request_limits(req, cfg, why)) {
        const Code code = (why == "model-text-bytes" ||
                           why == "evidence-count" ||
                           why == "evidence-bytes" ||
                           why == "sample-count" ||
                           why == "tool-spec-count")
                              ? Code::RedOverBudget
                              : Code::RedInvalidRequest;
        const std::string reason =
            code == Code::RedOverBudget ? std::string("RED:over-budget")
                                        : std::string("RED:invalid-request");
        add_stage(state.response, Stage::Config, reason, why, "", 0u,
                  state.metrics);
        if (state.metrics != nullptr) state.metrics->config_rejected++;
        state.response.kind = Kind::Red;
        state.response.code = code;
        state.response.reason = reason;
        finalize_response(state.response);
        return false;
    }
    if (!req.tool_specs.empty()) {
        std::string spec_why;
        if (!tool_call_parser::validate_specs(req.tool_specs, &spec_why)) {
            add_stage(state.response, Stage::Config, "RED:tool-spec-invalid",
                      spec_why, "", 0u, state.metrics);
            if (state.metrics != nullptr) state.metrics->config_rejected++;
            state.response.kind = Kind::Red;
            state.response.code = Code::RedToolSpec;
            state.response.reason = "RED:tool-spec-invalid";
            finalize_response(state.response);
            return false;
        }
    }

    // Resolve and verify typed server KV/config layers fail-closed.
    const serverkv::KvOptionsResult kv = serverkv::parse_and_resolve(
        req.kv.profile, req.kv.env, req.kv.options);
    if (!kv.ok()) {
        const Kind kind = starts_with(kv.reason, "NODATA:") ? Kind::NoData
                                                            : Kind::Red;
        add_stage(state.response, Stage::Config,
                  score_kind_prefix(kind, kv.reason), kv.reason, "", 0u,
                  state.metrics);
        if (state.metrics != nullptr) {
            state.metrics->config_rejected++;
            state.metrics->kv_config_rejected++;
        }
        state.response.kind = kind;
        state.response.code = kind == Kind::NoData ? Code::NoDataConfig
                                                   : Code::RedConfig;
        state.response.reason = kv.reason;
        finalize_response(state.response);
        return false;
    }
    std::string kv_why;
    if (!serverkv::verify_kv_options_receipt(kv, &kv_why)) {
        add_stage(state.response, Stage::Config, "RED:tamper-config", kv_why,
                  "", 0u, state.metrics);
        if (state.metrics != nullptr) {
            state.metrics->config_rejected++;
            state.metrics->tamper_detected++;
        }
        state.response.kind = Kind::Red;
        state.response.code = Code::RedTamper;
        state.response.reason = "RED:tamper-config";
        finalize_response(state.response);
        return false;
    }
    state.response.kv_config_sha256 = kv.sha256;
    state.response.config_sha256 =
        sha256_hex(config_digest(cfg) + "\n" + kv.sha256);
    const std::string artifact = sha256_hex(
        state.response.config_sha256 + "\n" + kv.canonical + "\n" + kv.sha256);
    add_stage(state.response, Stage::Config, "OK",
              "kv_codec=" + std::string(serverkv::codec_name(kv.config.codec)) +
                  ";kv_sources=" + u32(static_cast<uint32_t>(
                      kv.applied_sources.size())),
              artifact, 1u, state.metrics);
    return true;
}

} // namespace

// -----------------------------------------------------------------------------
// Public labels / helpers
// -----------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "Synthetic clean-room prototype: deterministic classical CPU "
           "composition of completed modules; not a live-model benchmark, not a "
           "production call path, and no quantum speedup is claimed.";
}

const char * module_version() noexcept { return "R416-server-reasoning-v1"; }

std::string sha256_hex(std::string_view data) {
    return prompt_firewall::sha256_hex(data);
}

const char * code_reason(Code code) noexcept {
    switch (code) {
        case Code::Ok: return "OK";
        case Code::NoDataCanceled: return "NODATA:canceled";
        case Code::NoDataMissingVerifier: return "NODATA:missing-verifier";
        case Code::NoDataVerifierAbstain: return "NODATA:verifier-abstain";
        case Code::NoDataBudgetExhausted: return "NODATA:budget-exhausted";
        case Code::NoDataUngrounded: return "NODATA:ungrounded";
        case Code::NoDataNoEvidence: return "NODATA:no-evidence";
        case Code::NoDataReasoner: return "NODATA:reasoner";
        case Code::NoDataConfig: return "NODATA:config";
        case Code::NoDataAlreadyAbstained: return "NODATA:already-abstained";
        case Code::RedInvalidConfig: return "RED:invalid-config";
        case Code::RedInvalidRequest: return "RED:invalid-request";
        case Code::RedOverBudget: return "RED:over-budget";
        case Code::RedFirewall: return "RED:firewall";
        case Code::RedModelOutput: return "RED:model-output-rejected";
        case Code::RedEvidence: return "RED:evidence-rejected";
        case Code::RedToolParse: return "RED:tool-call-rejected";
        case Code::RedToolSpec: return "RED:tool-spec-invalid";
        case Code::RedToolDenied: return "RED:tool-denied";
        case Code::RedSandbox: return "RED:sandbox-policy-invalid";
        case Code::RedReasoner: return "RED:reasoner";
        case Code::RedContradiction: return "RED:contradiction";
        case Code::RedReasonerGate: return "RED:reasoner-gate";
        case Code::RedVerifier: return "RED:verifier-rejected";
        case Code::RedIndependence: return "RED:tamper-independence";
        case Code::RedAttribution: return "RED:attribution-rejected";
        case Code::RedUnfaithful: return "NODATA:unfaithful-answer";
        case Code::RedTamper: return "RED:tamper";
        case Code::RedConfig: return "RED:config";
        case Code::RedNoAnswer: return "RED:no-answer";
    }
    return "RED:unknown";
}

bool code_is_nodata(Code code) noexcept {
    const std::string_view token(code_reason(code));
    return starts_with(token, "NODATA:");
}
bool code_is_red(Code code) noexcept {
    const std::string_view token(code_reason(code));
    return starts_with(token, "RED:");
}

const char * route_name(Route route) noexcept {
    switch (route) {
        case Route::Auto: return "auto";
        case Route::NativeDeduction: return "native-deduction";
        case Route::NativeAbduction: return "native-abduction";
        case Route::NativeCounterfactual: return "native-counterfactual";
        case Route::NativeAnalogy: return "native-analogy";
        case Route::NativeDefeasible: return "native-defeasible";
        case Route::NativeTemporal: return "native-temporal";
        case Route::FullPipeline: return "full-pipeline";
        case Route::ControlPlainAR: return "control-plain-ar";
        case Route::ControlPlainPipeline: return "control-plain-pipeline";
        case Route::Count: break;
    }
    return "unknown";
}

bool route_is_control(Route route) noexcept {
    return route == Route::ControlPlainAR ||
           route == Route::ControlPlainPipeline;
}

bool route_is_native_mode(Route route) noexcept {
    return route == Route::NativeDeduction ||
           route == Route::NativeAbduction ||
           route == Route::NativeCounterfactual ||
           route == Route::NativeAnalogy ||
           route == Route::NativeDefeasible ||
           route == Route::NativeTemporal;
}

reasoner::ReasoningMode route_native_mode(Route route) noexcept {
    switch (route) {
        case Route::NativeAbduction:
            return reasoner::ReasoningMode::Abduction;
        case Route::NativeCounterfactual:
            return reasoner::ReasoningMode::Counterfactual;
        case Route::NativeAnalogy:
            return reasoner::ReasoningMode::Analogy;
        case Route::NativeDefeasible:
            return reasoner::ReasoningMode::Defeasible;
        case Route::NativeTemporal:
            return reasoner::ReasoningMode::Temporal;
        case Route::NativeDeduction:
        case Route::Auto:
        default:
            return reasoner::ReasoningMode::Deduction;
    }
}

const char * stage_name(Stage stage) noexcept {
    switch (stage) {
        case Stage::Config: return "config";
        case Stage::Firewall: return "firewall";
        case Stage::ToolParse: return "tool-parse";
        case Stage::Sandbox: return "sandbox";
        case Stage::Reason: return "reason";
        case Stage::Verify: return "verify";
        case Stage::Attribute: return "attribute";
        case Stage::Answer: return "answer";
        case Stage::Count: break;
    }
    return "unknown";
}

// -----------------------------------------------------------------------------
// Internal stage implementations
// -----------------------------------------------------------------------------

namespace {

bool run_firewall_stage(RunState & state) {
    const Request & req = *state.request;
    const Config & cfg = *state.config;
    Response & resp = state.response;

    std::string digest_material;
    uint32_t scan_count = 0u;
    std::string failure_status;
    std::string failure_detail;
    Code failure_code = Code::RedFirewall;
    Kind failure_kind = Kind::Red;

    auto scan_one = [&](const std::string & label, std::string_view input,
                        prompt_firewall::Channel channel,
                        const prompt_firewall::ScanConfig & scan_cfg,
                        bool allow_sanitize, std::string * sanitized_out,
                        Code reject_code, const std::string & reject_status)
            -> bool {
        const prompt_firewall::ScanReport report =
            prompt_firewall::scan_input(input, channel, scan_cfg);
        ++scan_count;
        digest_material += label + ":" + report.receipt_sha256 + "\n";
        const std::string check =
            prompt_firewall::verify_scan_status(report, input);
        if (check != "OK") {
            failure_kind = Kind::Red;
            failure_code = Code::RedTamper;
            failure_status = "RED:tamper-firewall";
            failure_detail = label + ":" + check;
            return false;
        }
        if (!report.quarantine_id.empty()) {
            push_unique(resp.quarantined, label + ":" + report.quarantine_id);
        }
        const bool refused =
            report.action == prompt_firewall::Action::Reject ||
            report.action == prompt_firewall::Action::Quarantine ||
            !report.red.empty();
        if (refused) {
            failure_kind = Kind::Red;
            failure_code = reject_code;
            failure_status = reject_status;
            failure_detail = label + ":action=" +
                             std::string(prompt_firewall::action_name(
                                 report.action)) +
                             ";status=" + report.status;
            return false;
        }
        if (prompt_firewall::is_flagged(report)) {
            if (allow_sanitize &&
                report.action == prompt_firewall::Action::Sanitize) {
                if (sanitized_out != nullptr) {
                    *sanitized_out = report.sanitized;
                }
                return true;
            }
            failure_kind = Kind::Red;
            failure_code = reject_code;
            failure_status = reject_status;
            failure_detail = label + ":action=" +
                             std::string(prompt_firewall::action_name(
                                 report.action)) +
                             ";status=" + report.status;
            return false;
        }
        if (sanitized_out != nullptr) *sanitized_out = std::string(input);
        return true;
    };

    // 1. User question (sanitize is tolerated; reject/quarantine/secret fails).
    if (!scan_one("question", req.question, prompt_firewall::Channel::User,
                  cfg.firewall, true, &state.sanitized_question,
                  Code::RedFirewall, "RED:question-rejected")) {
        if (state.metrics != nullptr &&
            failure_code != Code::RedTamper) {
            state.metrics->firewall_question_rejected++;
        }
    } else {
        // 2. Retrieved evidence (strict: any flag rejects the request).
        for (size_t i = 0; i < req.evidence.size(); ++i) {
            const EvidenceItem & item = req.evidence[i];
            std::string ignored;
            if (!scan_one("evidence:" + item.id, item.text,
                          prompt_firewall::Channel::Retrieved, cfg.firewall,
                          false, &ignored, Code::RedEvidence,
                          "RED:evidence-rejected")) {
                if (state.metrics != nullptr &&
                    failure_code != Code::RedTamper) {
                    state.metrics->firewall_evidence_rejected++;
                }
                break;
            }
        }
    }

    if (failure_status.empty()) {
        // 3. Model output text. When tool protocol syntax is expected, the
        // parser/sandbox own forged-call detection; the firewall still scans
        // override/role/obfuscation/secret/active content.
        if (cfg.scan_model_text && !req.model_text.empty()) {
            prompt_firewall::ScanConfig model_cfg = cfg.firewall;
            if (cfg.parse_tool_calls && !req.tool_specs.empty()) {
                model_cfg.flag_tool_forgery = false;
            }
            std::string ignored;
            if (!scan_one("model", req.model_text,
                          prompt_firewall::Channel::Assistant, model_cfg, false,
                          &ignored, Code::RedModelOutput,
                          "RED:model-output-rejected")) {
                if (state.metrics != nullptr &&
                    failure_code != Code::RedTamper) {
                    state.metrics->firewall_model_rejected++;
                }
            }
        }
        state.model_text_for_parse = req.model_text;
    }

    if (failure_status.empty() && cfg.scan_samples) {
        for (size_t i = 0; i < req.samples.size(); ++i) {
            std::string ignored;
            if (!scan_one("sample:" + u32(static_cast<uint32_t>(i)),
                          req.samples[i], prompt_firewall::Channel::Assistant,
                          cfg.firewall, false, &ignored, Code::RedModelOutput,
                          "RED:sample-rejected")) {
                if (state.metrics != nullptr &&
                    failure_code != Code::RedTamper) {
                    state.metrics->firewall_sample_rejected++;
                }
                break;
            }
        }
    }

    const std::string digest = sha256_hex(digest_material);
    resp.firewall_sha256 = digest;
    if (!failure_status.empty()) {
        const uint32_t cost = 1u + scan_count;
        add_stage(resp, Stage::Firewall, failure_status, failure_detail, digest,
                  cost, state.metrics);
        if (state.metrics != nullptr &&
            failure_code == Code::RedTamper) {
            state.metrics->tamper_detected++;
        }
        resp.kind = failure_kind;
        resp.code = failure_code;
        resp.reason = failure_status;
        finalize_response(resp);
        return false;
    }
    add_stage(resp, Stage::Firewall, "OK",
              "scans=" + u32(scan_count), digest, 1u + scan_count,
              state.metrics);
    return true;
}

bool run_tool_parse_stage(RunState & state) {
    const Request & req = *state.request;
    const Config & cfg = *state.config;
    Response & resp = state.response;

    if (!cfg.parse_tool_calls || req.model_text.empty()) {
        add_stage(resp, Stage::ToolParse, "SKIPPED",
                  req.model_text.empty() ? "no-model-text" : "parser-disabled",
                  "", 0u, state.metrics);
        return true;
    }

    tool_call_parser::ParseConfig parse_cfg = req.parse_config;
    if (parse_cfg.max_calls != 0u) {
        parse_cfg.max_calls =
            std::min(parse_cfg.max_calls, cfg.max_tool_calls);
    }
    state.parse_result = tool_call_parser::parse_calls(
        state.model_text_for_parse, req.tool_specs, parse_cfg);
    state.has_parse_result = true;

    const std::string receipt_status =
        tool_call_parser::verify_receipt_status(state.parse_result);
    if (receipt_status != "OK") {
        add_stage(resp, Stage::ToolParse, "RED:tamper-tool-parse",
                  receipt_status, state.parse_result.receipt_sha256, 1u,
                  state.metrics);
        if (state.metrics != nullptr) state.metrics->tamper_detected++;
        resp.kind = Kind::Red;
        resp.code = Code::RedTamper;
        resp.reason = "RED:tamper-tool-parse";
        finalize_response(resp);
        return false;
    }
    resp.tool_parse_sha256 = state.parse_result.receipt_sha256;
    if (state.parse_result.kind == tool_call_parser::Kind::Red) {
        for (const std::string & qid : state.parse_result.quarantine_ids) {
            push_unique(resp.quarantined, "tool-parse:" + qid);
        }
        const bool spec_error =
            state.parse_result.code == tool_call_parser::Code::RedInvalidSchema ||
            state.parse_result.code == tool_call_parser::Code::RedInvalidConfig;
        const Code code = spec_error ? Code::RedToolSpec : Code::RedToolParse;
        const std::string reason =
            spec_error ? "RED:tool-spec-invalid" : "RED:tool-call-rejected";
        add_stage(resp, Stage::ToolParse, reason, state.parse_result.reason,
                  state.parse_result.receipt_sha256, 1u, state.metrics);
        if (state.metrics != nullptr) state.metrics->tool_parse_rejected++;
        resp.kind = Kind::Red;
        resp.code = code;
        resp.reason = reason;
        finalize_response(resp);
        return false;
    }
    if (state.parse_result.kind == tool_call_parser::Kind::NoData) {
        add_stage(resp, Stage::ToolParse, "OK:no-tool-call",
                  state.parse_result.reason,
                  state.parse_result.receipt_sha256, 1u, state.metrics);
        if (state.metrics != nullptr) state.metrics->tool_parse_nodata++;
        return true;
    }
    if (state.parse_result.calls.size() > cfg.max_tool_calls) {
        add_stage(resp, Stage::ToolParse, "RED:over-budget",
                  "calls=" + u32(static_cast<uint32_t>(
                      state.parse_result.calls.size())),
                  state.parse_result.receipt_sha256, 1u, state.metrics);
        resp.kind = Kind::Red;
        resp.code = Code::RedOverBudget;
        resp.reason = "RED:over-budget";
        finalize_response(resp);
        return false;
    }
    add_stage(resp, Stage::ToolParse, "OK",
              "calls=" +
                  u32(static_cast<uint32_t>(state.parse_result.calls.size())),
              state.parse_result.receipt_sha256, 1u, state.metrics);
    if (state.metrics != nullptr) {
        state.metrics->tool_parse_ok++;
        state.metrics->tool_calls_parsed += state.parse_result.calls.size();
    }
    return true;
}

bool run_sandbox_stage(RunState & state) {
    const Request & req = *state.request;
    Response & resp = state.response;

    if (!state.has_parse_result ||
        state.parse_result.kind != tool_call_parser::Kind::Ok ||
        state.parse_result.calls.empty()) {
        add_stage(resp, Stage::Sandbox, "SKIPPED", "no-tool-calls", "", 0u,
                  state.metrics);
        return true;
    }
    const tool_sandbox::SandboxPolicy & policy = req.sandbox_policy;
    if (policy.session_id.empty()) {
        add_stage(resp, Stage::Sandbox, "NODATA:missing-sandbox",
                  "empty-session-policy", "", 0u, state.metrics);
        resp.kind = Kind::NoData;
        resp.code = Code::NoDataConfig;
        resp.reason = "NODATA:missing-sandbox";
        finalize_response(resp);
        return false;
    }
    tool_sandbox::SandboxEngine engine;
    if (!engine.add_policy(policy)) {
        add_stage(resp, Stage::Sandbox, "RED:sandbox-policy-invalid",
                  "add_policy-failed", "", 0u, state.metrics);
        resp.kind = Kind::Red;
        resp.code = Code::RedSandbox;
        resp.reason = "RED:sandbox-policy-invalid";
        finalize_response(resp);
        return false;
    }

    std::string digest_material;
    uint32_t evaluated = 0u;
    uint32_t allowed = 0u;
    for (const tool_call_parser::ToolCall & call :
         state.parse_result.calls) {
        const tool_sandbox::ToolSchema * schema =
            find_sandbox_schema(policy, call.tool);
        if (schema == nullptr) {
            add_stage(resp, Stage::Sandbox, "RED:sandbox-policy-invalid",
                      "tool-schema-missing=" + call.tool, "", evaluated,
                      state.metrics);
            resp.kind = Kind::Red;
            resp.code = Code::RedSandbox;
            resp.reason = "RED:sandbox-policy-invalid";
            finalize_response(resp);
            return false;
        }
        tool_sandbox::ToolCall sc;
        sc.call_id = call.call_id;
        sc.tool = call.tool;
        sc.capability = schema->capability;
        sc.units = req.tool_units;
        sc.timeout_ticks = req.tool_timeout_ticks;
        for (const auto & kv : call.arguments) {
            tool_sandbox::ToolArgument arg;
            arg.name = kv.first;
            arg.value = arg_value_to_string(kv.second);
            sc.args.push_back(std::move(arg));
        }
        switch (schema->capability) {
            case tool_sandbox::CapabilityKind::ReadPath:
            case tool_sandbox::CapabilityKind::WritePath:
                sc.path = string_arg(call, {"path", "file", "root"});
                break;
            case tool_sandbox::CapabilityKind::Exec:
            case tool_sandbox::CapabilityKind::SpawnSubprocess:
                sc.command = string_arg(call, {"command", "cmd"});
                break;
            case tool_sandbox::CapabilityKind::NetworkEgress:
                sc.host = string_arg(call, {"host"});
                sc.port = port_arg(call);
                break;
            case tool_sandbox::CapabilityKind::EnvRead:
                sc.env_name = string_arg(call, {"name", "env"});
                break;
            default:
                break;
        }
        const tool_sandbox::Decision decision =
            engine.evaluate(policy.session_id, req.task_id, sc);
        ++evaluated;
        digest_material += decision.receipt_sha + "\n";

        ToolCallRecord record;
        record.call_id = call.call_id;
        record.tool = call.tool;
        record.canonical_arguments = call.canonical_arguments;
        record.allowed = decision.allowed();
        record.reason = decision.reason_text;
        record.receipt_sha256 = decision.receipt_sha;
        resp.tool_calls.push_back(std::move(record));

        if (!tool_sandbox::verify_decision(decision)) {
            add_stage(resp, Stage::Sandbox, "RED:tamper-sandbox",
                      "decision-receipt-mismatch", sha256_hex(digest_material),
                      evaluated, state.metrics);
            if (state.metrics != nullptr) state.metrics->tamper_detected++;
            resp.kind = Kind::Red;
            resp.code = Code::RedTamper;
            resp.reason = "RED:tamper-sandbox";
            finalize_response(resp);
            return false;
        }
        if (!decision.allowed()) {
            const std::string digest = sha256_hex(digest_material);
            resp.sandbox_sha256 = digest;
            add_stage(resp, Stage::Sandbox, "RED:tool-denied",
                      decision.reason_text, digest, evaluated, state.metrics);
            if (state.metrics != nullptr) {
                state.metrics->tool_calls_denied++;
            }
            resp.kind = Kind::Red;
            resp.code = Code::RedToolDenied;
            resp.reason = "RED:tool-denied";
            finalize_response(resp);
            return false;
        }
        ++allowed;
    }
    if (!engine.verify_session_audit(policy.session_id)) {
        const std::string digest = sha256_hex(digest_material);
        add_stage(resp, Stage::Sandbox, "RED:tamper-sandbox-audit",
                  "audit-chain-mismatch", digest, evaluated, state.metrics);
        if (state.metrics != nullptr) state.metrics->tamper_detected++;
        resp.kind = Kind::Red;
        resp.code = Code::RedTamper;
        resp.reason = "RED:tamper-sandbox";
        finalize_response(resp);
        return false;
    }
    const std::string digest = sha256_hex(digest_material);
    resp.sandbox_sha256 = digest;
    add_stage(resp, Stage::Sandbox, "OK",
              "allowed=" + u32(allowed), digest, evaluated, state.metrics);
    if (state.metrics != nullptr) {
        state.metrics->sandbox_decisions_ok += allowed;
    }
    return true;
}

std::string native_result_digest(const reasoner::ReasoningResult & result) {
    if (result.mode == reasoner::ReasoningMode::Deduction) {
        return sha256_hex(std::string("native-deduction:") +
                          result.trace_digest + ":" +
                          u64(result.graph.seal_digest));
    }
    if (!result.receipt.sha256.empty()) return result.receipt.sha256;
    return sha256_hex(result.trace_digest);
}

bool fail_reason_stage(RunState & state, Kind kind, Code code,
                       const std::string & reason,
                       const std::string & detail,
                       const std::string & artifact, uint32_t cost) {
    Response & resp = state.response;
    add_stage(resp, Stage::Reason, reason, detail, artifact, cost,
              state.metrics);
    if (state.metrics != nullptr) {
        if (kind == Kind::NoData) {
            state.metrics->reason_nodata++;
            if (reason == "NODATA:budget-exhausted") {
                state.metrics->budget_exhausted++;
            }
        } else {
            state.metrics->reason_red++;
            if (reason == "RED:tamper-reasoner" ||
                reason == "RED:tamper-pipeline") {
                state.metrics->tamper_detected++;
            }
            if (reason == "RED:tamper-independence") {
                state.metrics->verifier_independence_failure++;
            }
        }
    }
    resp.kind = kind;
    resp.code = code;
    resp.reason = reason;
    finalize_response(resp);
    return false;
}

bool run_native_reason_stage(RunState & state, Route route) {
    const Request & req = *state.request;
    const Config & cfg = *state.config;
    Response & resp = state.response;

    NativeBridgeCtx bridge;
    bridge.request = &req;
    bridge.config = &cfg;
    bridge.evidence.reserve(req.evidence.size());
    for (const EvidenceItem & item : req.evidence) {
        bridge.evidence.push_back(&item);
    }
    LogicalClockCtx clock_ctx;

    reasoner::ReasonerRequest nr;
    nr.question = state.sanitized_question;
    nr.goal_claim = req.native.goal_claim;
    nr.rules = req.native.rules;
    nr.budget = req.native.budget;
    nr.allow_web = req.native.allow_web;
    nr.allow_hypotheses = req.native.allow_hypotheses;
    nr.require_independent_judge = true;
    nr.mode = route_native_mode(route);

    nr.callbacks.judge = &native_judge;
    nr.callbacks.judge_ctx = &bridge;
    nr.callbacks.clock = &logical_clock_cb;
    nr.callbacks.clock_ctx = &clock_ctx;
    if (nr.mode == reasoner::ReasoningMode::Deduction) {
        nr.callbacks.fetch_evidence = &native_fetch_evidence;
        nr.callbacks.fetch_ctx = &bridge;
        nr.callbacks.verify = &native_verify;
        nr.callbacks.verify_ctx = &bridge;
    }

    nr.abduction = req.native.abduction;
    nr.abduction_config = req.native.abduction_config;
    nr.causal_model = req.native.causal_model;
    nr.interventions = req.native.interventions;
    nr.counterfactual_config = req.native.counterfactual_config;
    nr.analogy_source = req.native.analogy_source;
    nr.analogy_target = req.native.analogy_target;
    nr.analogy_config = req.native.analogy_config;
    nr.defeasible = req.native.defeasible;
    nr.defeasible_config = req.native.defeasible_config;
    nr.temporal = req.native.temporal;
    nr.temporal_config = req.native.temporal_config;

    reasoner::ReasonGraph graph = req.native.graph;
    if (graph.nodes.empty() && graph.edges.empty() && !graph.sealed) {
        std::string why;
        if (!graph.seal(&why)) {
            return fail_reason_stage(state, Kind::Red, Code::RedTamper,
                                     "RED:tamper-reasoner",
                                     "graph-seal:" + why, "", 2u);
        }
    } else if (graph.sealed) {
        std::string why;
        if (!graph.verify_integrity(&why)) {
            return fail_reason_stage(state, Kind::Red, Code::RedTamper,
                                     "RED:tamper-reasoner", why, "", 2u);
        }
    }
    nr.graph = graph;

    const reasoner::ReasoningResult result = reasoner::run_reasoner(nr);
    const std::string digest = native_result_digest(result);
    resp.reasoner_sha256 = digest;
    resp.reasoner_reason = result.reason;
    resp.mode_name = reasoner::reasoning_mode_name(result.mode);
    resp.mode_token = result.reason;

    if (result.status != reasoner::RunStatus::Ok) {
        Kind kind = Kind::NoData;
        Code code = Code::NoDataReasoner;
        std::string top_reason = result.reason;
        switch (result.status) {
            case reasoner::RunStatus::NoData:
                kind = Kind::NoData;
                code = Code::NoDataReasoner;
                top_reason = starts_with(result.reason, "NODATA:")
                                 ? result.reason
                                 : std::string("NODATA:reasoner");
                break;
            case reasoner::RunStatus::Contradiction:
                kind = Kind::Red;
                code = Code::RedContradiction;
                top_reason = "RED:contradiction";
                break;
            case reasoner::RunStatus::BudgetExhausted:
                kind = Kind::NoData;
                code = Code::NoDataBudgetExhausted;
                top_reason = "NODATA:budget-exhausted";
                break;
            case reasoner::RunStatus::TamperRejected:
                kind = Kind::Red;
                code = Code::RedTamper;
                top_reason = "RED:tamper-reasoner";
                break;
            case reasoner::RunStatus::GateRejected:
                kind = Kind::Red;
                if (contains(result.reason, "not-independent") ||
                    contains(result.reason, "judge-not")) {
                    code = Code::RedIndependence;
                    top_reason = "RED:tamper-independence";
                } else {
                    code = Code::RedReasonerGate;
                    top_reason = "RED:reasoner-gate";
                }
                break;
            case reasoner::RunStatus::InvalidArgument:
                if (starts_with(result.reason, "NODATA:")) {
                    kind = Kind::NoData;
                    code = Code::NoDataReasoner;
                    top_reason = result.reason;
                } else {
                    kind = Kind::Red;
                    code = Code::RedReasoner;
                    top_reason = starts_with(result.reason, "RED:")
                                     ? result.reason
                                     : std::string("RED:invalid-reasoner-request");
                }
                break;
            case reasoner::RunStatus::Ok:
            default:
                kind = Kind::Red;
                code = Code::RedReasoner;
                top_reason = "RED:reasoner";
                break;
        }
        return fail_reason_stage(state, kind, code, top_reason,
                                 result.reason, digest, 2u);
    }

    if (!result.answer.verified) {
        return fail_reason_stage(state, Kind::NoData, Code::NoDataReasoner,
                                 "NODATA:reasoner-unverified", result.reason,
                                 digest, 2u);
    }
    if (!reasoner::verify_reasoning_result(result)) {
        return fail_reason_stage(state, Kind::Red, Code::RedTamper,
                                 "RED:tamper-reasoner", "result-verification",
                                 digest, 2u);
    }
    if (result.mode != reasoner::ReasoningMode::Deduction &&
        !reason_modes::verify_receipt(result.receipt)) {
        return fail_reason_stage(state, Kind::Red, Code::RedTamper,
                                 "RED:tamper-reasoner", "mode-receipt", digest,
                                 2u);
    }

    state.statement = result.answer.statement;
    state.candidate_answer = result.answer.statement;
    state.candidate_claim = result.answer.statement;
    resp.verified = true;
    if (result.mode == reasoner::ReasoningMode::Deduction) {
        std::vector<std::string> matched;
        for (const std::string & cited : result.answer.citations) {
            for (const EvidenceItem & item : req.evidence) {
                if (cited == item.id || cited == evidence_anchor(item)) {
                    push_unique(matched, item.id);
                }
            }
        }
        resp.citations = sorted_unique(std::move(matched));
        state.route_uses_evidence_attribution = true;
    } else {
        resp.citations = sorted_unique(result.answer.citations);
        state.route_uses_evidence_attribution = false;
    }
    add_stage(resp, Stage::Reason, "OK",
              "mode=" + std::string(resp.mode_name) +
                  ";reason=" + result.reason,
              digest, 2u, state.metrics);
    if (state.metrics != nullptr) state.metrics->reason_ok++;
    return true;
}

bool map_pipeline_result(RunState & state, const full_pipeline::PipelineResult & result,
                         bool control_arm) {
    Response & resp = state.response;
    resp.pipeline_sha256 = result.receipt.receipt_sha256;
    resp.reasoner_sha256 = result.receipt.receipt_sha256;
    resp.reasoner_reason = result.reason;
    resp.mode_token = result.reason;
    resp.mode_name = control_arm ? std::string(route_name(resp.route_used))
                                 : std::string("full_pipeline");

    Kind kind = Kind::NoData;
    Code code = Code::NoDataReasoner;
    std::string top_reason = result.reason;
    switch (result.status) {
        case full_pipeline::Status::Ok:
            kind = Kind::Ok;
            code = Code::Ok;
            top_reason = result.reason.empty() ? "OK" : result.reason;
            break;
        case full_pipeline::Status::NoData:
            kind = Kind::NoData;
            code = Code::NoDataReasoner;
            top_reason = starts_with(result.reason, "NODATA:")
                             ? result.reason
                             : std::string("NODATA:pipeline");
            break;
        case full_pipeline::Status::Red:
            kind = Kind::Red;
            code = Code::RedReasoner;
            top_reason = starts_with(result.reason, "RED:")
                             ? result.reason
                             : std::string("RED:pipeline-rejected");
            break;
        case full_pipeline::Status::BudgetExhausted:
            kind = Kind::NoData;
            code = Code::NoDataBudgetExhausted;
            top_reason = "NODATA:budget-exhausted";
            break;
        case full_pipeline::Status::Canceled:
            kind = Kind::NoData;
            code = Code::NoDataCanceled;
            top_reason = "NODATA:canceled";
            break;
        case full_pipeline::Status::Tamper:
            kind = Kind::Red;
            code = Code::RedTamper;
            top_reason = "RED:tamper-pipeline";
            break;
        case full_pipeline::Status::InvalidArgument:
            if (starts_with(result.reason, "NODATA:")) {
                kind = Kind::NoData;
                code = Code::NoDataReasoner;
                top_reason = result.reason;
            } else {
                kind = Kind::Red;
                code = Code::RedReasoner;
                top_reason = starts_with(result.reason, "RED:")
                                 ? result.reason
                                 : std::string("RED:invalid-pipeline-request");
            }
            break;
    }

    if (kind != Kind::Ok) {
        add_stage(resp, Stage::Reason, top_reason, result.reason,
                  result.receipt.receipt_sha256, result.cost_units,
                  state.metrics);
        if (state.metrics != nullptr) {
            if (kind == Kind::NoData) {
                state.metrics->reason_nodata++;
                if (top_reason == "NODATA:budget-exhausted") {
                    state.metrics->budget_exhausted++;
                }
                if (top_reason == "NODATA:canceled") {
                    state.metrics->canceled++;
                }
            } else {
                state.metrics->reason_red++;
                if (top_reason == "RED:tamper-pipeline") {
                    state.metrics->tamper_detected++;
                }
            }
        }
        resp.kind = kind;
        resp.code = code;
        resp.reason = top_reason;
        return false;
    }

    resp.kind = Kind::Ok;
    resp.code = Code::Ok;
    resp.reason = top_reason;
    resp.answer = result.answer;
    resp.citations = result.citations;
    resp.verified_claims = result.verified_claims;
    resp.grounded = result.grounded;
    resp.verified = result.verified;
    resp.abstained = false;
    if (state.metrics != nullptr) state.metrics->reason_ok++;
    return true;
}

bool run_full_pipeline_stage(RunState & state) {
    const Request & req = *state.request;
    Response & resp = state.response;
    full_pipeline::PipelineRequest preq = to_pipeline_request(req);
    preq.question = state.sanitized_question;
    const full_pipeline::PipelineResult result =
        full_pipeline::run_pipeline(preq);
    if (!full_pipeline::verify_receipt(result.receipt)) {
        return fail_reason_stage(state, Kind::Red, Code::RedTamper,
                                 "RED:tamper-pipeline", "receipt-mismatch",
                                 result.receipt.receipt_sha256,
                                 result.cost_units);
    }
    if (!map_pipeline_result(state, result, false)) return false;
    if (!result.grounded || !result.verified) {
        return fail_reason_stage(state, Kind::NoData, Code::NoDataUngrounded,
                                 "NODATA:ungrounded", "pipeline-unverified",
                                 result.receipt.receipt_sha256,
                                 result.cost_units);
    }
    state.statement = result.answer;
    state.candidate_answer = result.answer;
    state.candidate_claim = result.verified_claims.empty()
                                ? result.answer
                                : result.verified_claims.front();
    state.route_uses_evidence_attribution = true;
    add_stage(resp, Stage::Reason, "OK",
              "pipeline=" + result.reason,
              result.receipt.receipt_sha256, result.cost_units, state.metrics);
    return true;
}

void run_control_stage(RunState & state, Route route) {
    const Request & req = *state.request;
    Response & resp = state.response;
    full_pipeline::PipelineRequest preq = to_pipeline_request(req);
    const full_pipeline::PipelineResult result =
        route == Route::ControlPlainAR
            ? full_pipeline::run_autoregressive_control(preq)
            : full_pipeline::run_pipeline(preq);
    resp.control_arm = true;
    resp.mode_name = route_name(route);
    if (!full_pipeline::verify_receipt(result.receipt)) {
        add_stage(resp, Stage::Reason, "RED:tamper-pipeline",
                  "receipt-mismatch", result.receipt.receipt_sha256,
                  result.cost_units, state.metrics);
        if (state.metrics != nullptr) state.metrics->tamper_detected++;
        resp.kind = Kind::Red;
        resp.code = Code::RedTamper;
        resp.reason = "RED:tamper-pipeline";
        finalize_response(resp);
        return;
    }
    const bool mapped = map_pipeline_result(state, result, true);
    if (mapped) {
        // Plain AR control has no grounding/verification by construction; plain
        // pipeline control keeps its own upstream flags. Controls are marked
        // control_arm and are never accepted as server answers.
        add_stage(resp, Stage::Reason, "OK",
                  "control=" + std::string(route_name(route)),
                  result.receipt.receipt_sha256, result.cost_units,
                  state.metrics);
    }
    add_stage(resp, Stage::Answer,
              mapped ? "OK:control-arm" : "SKIPPED", "control-arm",
              result.receipt.receipt_sha256, 0u, state.metrics);
    if (!mapped) {
        resp.answer.clear();
        resp.citations.clear();
        resp.grounded = false;
        resp.verified = false;
        resp.abstained = true;
    }
}

bool run_verify_stage(RunState & state) {
    const Request & req = *state.request;
    const Config & cfg = *state.config;
    Response & resp = state.response;

    if (req.verification.descriptors.empty()) {
        add_stage(resp, Stage::Verify, "NODATA:missing-verifier",
                  "no-verifier-descriptors", "", 0u, state.metrics);
        if (state.metrics != nullptr) state.metrics->verifier_missing++;
        resp.kind = Kind::NoData;
        resp.code = Code::NoDataMissingVerifier;
        resp.reason = "NODATA:missing-verifier";
        finalize_response(resp);
        return false;
    }
    if (req.verification.policy.judge_id.empty()) {
        add_stage(resp, Stage::Verify, "NODATA:missing-verifier",
                  "judge-id-empty", "", 0u, state.metrics);
        if (state.metrics != nullptr) state.metrics->verifier_missing++;
        resp.kind = Kind::NoData;
        resp.code = Code::NoDataMissingVerifier;
        resp.reason = "NODATA:missing-verifier";
        finalize_response(resp);
        return false;
    }
    if (req.verification.observations.empty()) {
        add_stage(resp, Stage::Verify, "NODATA:missing-verifier",
                  "no-verifier-observations", "", 0u, state.metrics);
        if (state.metrics != nullptr) state.metrics->verifier_missing++;
        resp.kind = Kind::NoData;
        resp.code = Code::NoDataMissingVerifier;
        resp.reason = "NODATA:missing-verifier";
        finalize_response(resp);
        return false;
    }

    verifier_cascade::CascadePolicy policy = req.verification.policy;
    policy.require_independent_judge = true;
    if (verifier_cascade::independence_rank(policy.min_judge_independence) <
        verifier_cascade::independence_rank(
            verifier_cascade::IndependenceClass::Independent)) {
        policy.min_judge_independence =
            verifier_cascade::IndependenceClass::Independent;
    }

    const std::string candidate_content =
        "route=" + std::string(route_name(resp.route_used)) +
        ";statement=" + state.statement + ";answer=" + state.candidate_answer;
    verifier_cascade::Candidate candidate;
    candidate.producer_id = cfg.producer_id;
    candidate.artifact_id = "server-reasoning-answer";
    candidate.content = candidate_content;
    const std::string candidate_sha = verifier_cascade::sha256_hex(candidate_content);

    std::map<std::string, const verifier_cascade::VerifierDescriptor *> by_id;
    for (const verifier_cascade::VerifierDescriptor & d :
         req.verification.descriptors) {
        by_id[d.id] = &d;
    }
    std::vector<verifier_cascade::Observation> observations;
    for (const VerifierObservationInput & input :
         req.verification.observations) {
        const auto it = by_id.find(input.verifier_id);
        if (it == by_id.end()) {
            add_stage(resp, Stage::Verify, "NODATA:missing-verifier",
                      "unknown-verifier=" + input.verifier_id, "", 0u,
                      state.metrics);
            if (state.metrics != nullptr) state.metrics->verifier_missing++;
            resp.kind = Kind::NoData;
            resp.code = Code::NoDataMissingVerifier;
            resp.reason = "NODATA:missing-verifier";
            finalize_response(resp);
            return false;
        }
        verifier_cascade::Observation obs;
        obs.verifier_id = input.verifier_id;
        obs.candidate_sha256 = candidate_sha;
        obs.code_sha256 = it->second->code_sha256;
        obs.status = input.status;
        obs.score = input.status == verifier_cascade::ObservationStatus::Scored
                        ? input.score
                        : std::numeric_limits<double>::quiet_NaN();
        observations.push_back(std::move(obs));
    }

    const verifier_cascade::DecisionReceipt cascade =
        verifier_cascade::evaluate_cascade(req.verification.descriptors,
                                          policy, candidate, observations);
    const uint32_t cost_units = static_cast<uint32_t>(
        std::ceil(std::max(0.0, cascade.total_cost)));
    resp.verifier_sha256 = cascade.receipt_sha256;
    resp.verifier_reason = cascade.reason;
    if (!verifier_cascade::verify_receipt_sha256(cascade)) {
        add_stage(resp, Stage::Verify, "RED:tamper-verifier",
                  "receipt-mismatch", cascade.receipt_sha256, cost_units,
                  state.metrics);
        if (state.metrics != nullptr) state.metrics->tamper_detected++;
        resp.kind = Kind::Red;
        resp.code = Code::RedTamper;
        resp.reason = "RED:tamper-verifier";
        finalize_response(resp);
        return false;
    }

    switch (cascade.status) {
        case verifier_cascade::Status::Ok:
            add_stage(resp, Stage::Verify, "OK", cascade.reason,
                      cascade.receipt_sha256, cost_units, state.metrics);
            if (state.metrics != nullptr) state.metrics->verifier_ok++;
            return true;
        case verifier_cascade::Status::Red:
            add_stage(resp, Stage::Verify, "RED:verifier-rejected",
                      cascade.reason, cascade.receipt_sha256, cost_units,
                      state.metrics);
            if (state.metrics != nullptr) state.metrics->verifier_rejected++;
            resp.kind = Kind::Red;
            resp.code = Code::RedVerifier;
            resp.reason = "RED:verifier-rejected";
            finalize_response(resp);
            return false;
        case verifier_cascade::Status::Tamper: {
            const bool independence =
                contains(cascade.reason, "producer-is") ||
                contains(cascade.reason, "independent") ||
                contains(cascade.reason, "judge-code-dependent");
            const std::string reason =
                independence ? "RED:tamper-independence"
                             : "RED:tamper-verifier";
            add_stage(resp, Stage::Verify, reason, cascade.reason,
                      cascade.receipt_sha256, cost_units, state.metrics);
            if (state.metrics != nullptr) {
                if (independence) {
                    state.metrics->verifier_independence_failure++;
                } else {
                    state.metrics->tamper_detected++;
                }
            }
            resp.kind = Kind::Red;
            resp.code = independence ? Code::RedIndependence : Code::RedTamper;
            resp.reason = reason;
            finalize_response(resp);
            return false;
        }
        case verifier_cascade::Status::Abstain:
        case verifier_cascade::Status::Escalate:
            add_stage(resp, Stage::Verify, "NODATA:verifier-abstain",
                      cascade.reason, cascade.receipt_sha256, cost_units,
                      state.metrics);
            if (state.metrics != nullptr) state.metrics->verifier_abstain++;
            resp.kind = Kind::NoData;
            resp.code = Code::NoDataVerifierAbstain;
            resp.reason = "NODATA:verifier-abstain";
            finalize_response(resp);
            return false;
        case verifier_cascade::Status::NoData:
        default: {
            const bool missing =
                contains(cascade.reason, "observation-missing") ||
                contains(cascade.reason, "unknown-verifier");
            const std::string reason =
                missing ? std::string("NODATA:missing-verifier")
                        : (starts_with(cascade.reason, "NODATA:")
                               ? cascade.reason
                               : std::string("NODATA:verifier-calibration"));
            add_stage(resp, Stage::Verify, reason, cascade.reason,
                      cascade.receipt_sha256, cost_units, state.metrics);
            if (state.metrics != nullptr) {
                if (missing) {
                    state.metrics->verifier_missing++;
                } else {
                    state.metrics->verifier_abstain++;
                }
            }
            resp.kind = Kind::NoData;
            resp.code = missing ? Code::NoDataMissingVerifier
                                : Code::NoDataVerifierAbstain;
            resp.reason = reason;
            finalize_response(resp);
            return false;
        }
    }
}

bool run_attribute_stage(RunState & state) {
    const Request & req = *state.request;
    const Config & cfg = *state.config;
    Response & resp = state.response;

    if (!state.route_uses_evidence_attribution) {
        if (cfg.require_grounding && resp.citations.empty()) {
            add_stage(resp, Stage::Attribute, "NODATA:ungrounded",
                      "no-citations", resp.reasoner_sha256, 0u, state.metrics);
            if (state.metrics != nullptr) {
                state.metrics->ungrounded++;
                state.metrics->attribution_failed++;
            }
            resp.kind = Kind::NoData;
            resp.code = Code::NoDataUngrounded;
            resp.reason = "NODATA:ungrounded";
            finalize_response(resp);
            return false;
        }
        add_stage(resp, Stage::Attribute, "OK:mode-certificate",
                  "citations=" +
                      u32(static_cast<uint32_t>(resp.citations.size())),
                  resp.reasoner_sha256, 0u, state.metrics);
        resp.grounded = true;
        resp.attribution_sha256 = resp.reasoner_sha256;
        resp.attribution_reason = "OK:mode-certificate";
        if (state.metrics != nullptr) state.metrics->attribution_ok++;
        return true;
    }

    if (cfg.require_grounding && resp.citations.empty()) {
        add_stage(resp, Stage::Attribute, "NODATA:ungrounded",
                  "no-citations", "", 0u, state.metrics);
        if (state.metrics != nullptr) {
            state.metrics->ungrounded++;
            state.metrics->attribution_failed++;
        }
        resp.kind = Kind::NoData;
        resp.code = Code::NoDataUngrounded;
        resp.reason = "NODATA:ungrounded";
        finalize_response(resp);
        return false;
    }

    std::vector<attribution::Evidence> evidence;
    evidence.reserve(req.evidence.size());
    for (const EvidenceItem & item : req.evidence) {
        attribution::Evidence ev;
        ev.id = item.id;
        ev.provenance = evidence_provenance(item);
        ev.kind = attribution::EvidenceKind::Retrieved;
        ev.text = item.text;
        ev.reliability = item.reliability;
        evidence.push_back(std::move(ev));
    }
    attribution::Claim claim;
    claim.id = "a1";
    claim.text = state.statement;
    claim.citations = resp.citations;
    attribution::Config attr_cfg;
    attr_cfg.support_threshold = 1.0;
    attr_cfg.run_controls = false;
    const attribution::Report report =
        attribution::evaluate({claim}, evidence, {}, attr_cfg);
    resp.attribution_sha256 = report.receipt.sha256;
    resp.attribution_reason = report.reason;

    if (!attribution::verify_receipt(report.receipt)) {
        add_stage(resp, Stage::Attribute, "RED:tamper-attribution",
                  "receipt-mismatch", report.receipt.sha256, 0u,
                  state.metrics);
        if (state.metrics != nullptr) {
            state.metrics->tamper_detected++;
            state.metrics->attribution_failed++;
        }
        resp.kind = Kind::Red;
        resp.code = Code::RedTamper;
        resp.reason = "RED:tamper-attribution";
        finalize_response(resp);
        return false;
    }
    if (report.status == attribution::Status::Rejected) {
        add_stage(resp, Stage::Attribute, "RED:attribution-rejected",
                  report.reason, report.receipt.sha256, 1u, state.metrics);
        if (state.metrics != nullptr) state.metrics->attribution_failed++;
        resp.kind = Kind::Red;
        resp.code = Code::RedAttribution;
        resp.reason = "RED:attribution-rejected";
        finalize_response(resp);
        return false;
    }
    if (report.status == attribution::Status::NoData) {
        add_stage(resp, Stage::Attribute, "NODATA:attribution",
                  report.reason, report.receipt.sha256, 1u, state.metrics);
        if (state.metrics != nullptr) {
            state.metrics->attribution_failed++;
            state.metrics->ungrounded++;
        }
        resp.kind = Kind::NoData;
        resp.code = Code::NoDataUngrounded;
        resp.reason = "NODATA:attribution";
        finalize_response(resp);
        return false;
    }

    bool all_supported = true;
    for (const attribution::ClaimAttribution & c : report.claims) {
        if (c.cls != attribution::ClaimClass::Supported || !c.cited ||
            c.missing_citation) {
            all_supported = false;
        }
    }
    if (!all_supported || report.metrics.hallucinated_claims > 0u ||
        report.metrics.conflicts > 0u) {
        add_stage(resp, Stage::Attribute, "NODATA:unfaithful-answer",
                  "supported=" + u32(report.metrics.supported) +
                      ";claims=" + u32(report.metrics.claims),
                  report.receipt.sha256, 1u, state.metrics);
        if (state.metrics != nullptr) {
            state.metrics->attribution_failed++;
            state.metrics->ungrounded++;
        }
        resp.kind = Kind::NoData;
        resp.code = Code::RedUnfaithful;
        resp.reason = "NODATA:unfaithful-answer";
        finalize_response(resp);
        return false;
    }
    resp.grounded = true;
    push_unique(resp.verified_claims, state.statement);
    add_stage(resp, Stage::Attribute, "OK",
              "claims=" + u32(report.metrics.claims) +
                  ";supported=" + u32(report.metrics.supported),
              report.receipt.sha256, 1u, state.metrics);
    if (state.metrics != nullptr) state.metrics->attribution_ok++;
    return true;
}

Response execute_inner(const Request & request, const Config & config,
                       Metrics * metrics) {
    RunState state;
    state.request = &request;
    state.config = &config;
    state.metrics = metrics;
    state.response.request_sha256 = request_digest(request);
    Response & resp = state.response;

    if (!stage_gate(resp, request, config, Stage::Config, metrics)) {
        return resp;
    }
    if (!run_config_stage(state)) return resp;

    Route resolved = request.route;
    if (resolved == Route::Auto) {
        if (request.native.goal_claim.empty() && !request.evidence.empty()) {
            resolved = Route::FullPipeline;
        } else {
            resolved = Route::NativeDeduction;
        }
    }
    resp.route_requested = request.route;
    resp.route_used = resolved;
    if (metrics != nullptr) {
        metrics->route_counts[static_cast<size_t>(resolved)]++;
    }

    if (route_is_control(resolved)) {
        if (!stage_gate(resp, request, config, Stage::Reason, metrics)) {
            return resp;
        }
        run_control_stage(state, resolved);
        finalize_response(resp);
        return resp;
    }

    if (!stage_gate(resp, request, config, Stage::Firewall, metrics)) {
        return resp;
    }
    if (!run_firewall_stage(state)) return resp;

    if (!stage_gate(resp, request, config, Stage::ToolParse, metrics)) {
        return resp;
    }
    if (!run_tool_parse_stage(state)) return resp;

    if (!stage_gate(resp, request, config, Stage::Sandbox, metrics)) {
        return resp;
    }
    if (!run_sandbox_stage(state)) return resp;

    if (!stage_gate(resp, request, config, Stage::Reason, metrics)) {
        return resp;
    }
    bool reason_ok = false;
    if (resolved == Route::FullPipeline) {
        reason_ok = run_full_pipeline_stage(state);
    } else {
        reason_ok = run_native_reason_stage(state, resolved);
    }
    if (!reason_ok) return resp;

    if (!stage_gate(resp, request, config, Stage::Verify, metrics)) {
        return resp;
    }
    if (!run_verify_stage(state)) return resp;

    if (!stage_gate(resp, request, config, Stage::Attribute, metrics)) {
        return resp;
    }
    if (!run_attribute_stage(state)) return resp;

    if (!stage_gate(resp, request, config, Stage::Answer, metrics)) {
        return resp;
    }
    if (state.statement.empty() || resp.answer.empty()) {
        // Native routes keep the verified statement as the answer; full
        // pipeline already set the answer value.
        if (!state.statement.empty() && resp.answer.empty()) {
            resp.answer = state.statement;
        }
    }
    if (resp.answer.empty() || resp.citations.empty() || !resp.grounded ||
        !resp.verified) {
        add_stage(resp, Stage::Answer, "NODATA:ungrounded",
                  "empty-answer-or-unverified", "", 0u, state.metrics);
        if (state.metrics != nullptr) state.metrics->ungrounded++;
        resp.kind = Kind::NoData;
        resp.code = Code::NoDataUngrounded;
        resp.reason = "NODATA:ungrounded";
        finalize_response(resp);
        return resp;
    }
    resp.kind = Kind::Ok;
    resp.code = Code::Ok;
    resp.reason = "OK:grounded-answer";
    resp.abstained = false;
    add_stage(resp, Stage::Answer, "OK:grounded-answer",
              "grounded=1;verified=1", sha256_hex(resp.answer), 1u, metrics);
    if (!budget_after_stage(resp, config, Stage::Answer, metrics)) {
        return resp;
    }
    finalize_response(resp);
    return resp;
}

Response execute_request(const Request & request, const Config & config,
                         Metrics * metrics) {
    Response resp = execute_inner(request, config, metrics);
    if (metrics != nullptr) {
        metrics->requests++;
        if (resp.kind == Kind::Ok) {
            metrics->ok++;
        } else if (resp.kind == Kind::NoData) {
            metrics->nodata++;
        } else {
            metrics->red++;
        }
        if (resp.control_arm) metrics->controls++;
    }
    return resp;
}

} // namespace

// -----------------------------------------------------------------------------
// Canonical response JSON / receipt verification
// -----------------------------------------------------------------------------

std::string response_canonical_json(const Response & response) {
    std::string out;
    out.reserve(2048u);
    out += "{\"schema\":" + json_string(kReceiptSchema);
    out += ",\"version\":" + u32(kSchemaVersion);
    out += ",\"kind\":" + json_string(kind_name(response.kind));
    out += ",\"code\":" + std::to_string(static_cast<int32_t>(response.code));
    out += ",\"reason\":" + json_string(response.reason);
    out += ",\"route_requested\":";
    out += json_string(route_name(response.route_requested));
    out += ",\"route_used\":" + json_string(route_name(response.route_used));
    out += ",\"mode_name\":" + json_string(response.mode_name);
    out += ",\"mode_token\":" + json_string(response.mode_token);
    out += ",\"control_arm\":" + json_bool(response.control_arm);
    out += ",\"answer\":" + json_string(response.answer);
    out += ",\"answer_sha256\":" + json_string(response.answer_sha256);
    out += ",\"citations\":" + json_string_array(response.citations);
    out += ",\"verified_claims\":" + json_string_array(response.verified_claims);
    out += ",\"grounded\":" + json_bool(response.grounded);
    out += ",\"verified\":" + json_bool(response.verified);
    out += ",\"abstained\":" + json_bool(response.abstained);
    out += ",\"cost_units\":" + u32(response.cost_units);
    out += ",\"request_sha256\":" + json_string(response.request_sha256);
    out += ",\"config_sha256\":" + json_string(response.config_sha256);
    out += ",\"kv_config_sha256\":" + json_string(response.kv_config_sha256);
    out += ",\"firewall_sha256\":" + json_string(response.firewall_sha256);
    out += ",\"tool_parse_sha256\":" + json_string(response.tool_parse_sha256);
    out += ",\"sandbox_sha256\":" + json_string(response.sandbox_sha256);
    out += ",\"reasoner_sha256\":" + json_string(response.reasoner_sha256);
    out += ",\"verifier_sha256\":" + json_string(response.verifier_sha256);
    out += ",\"attribution_sha256\":" +
           json_string(response.attribution_sha256);
    out += ",\"pipeline_sha256\":" + json_string(response.pipeline_sha256);
    out += ",\"reasoner_reason\":" + json_string(response.reasoner_reason);
    out += ",\"verifier_reason\":" + json_string(response.verifier_reason);
    out += ",\"attribution_reason\":" +
           json_string(response.attribution_reason);
    out += ",\"quarantined\":" + json_string_array(response.quarantined);
    out += ",\"nodata\":" + json_string_array(response.nodata);
    out += ",\"red\":" + json_string_array(response.red);
    out += ",\"stages\":[";
    for (size_t i = 0; i < response.stages.size(); ++i) {
        if (i != 0) out += ",";
        const StageReceipt & stage = response.stages[i];
        out += "{\"stage\":" + json_string(stage_name(stage.stage));
        out += ",\"status\":" + json_string(stage.status);
        out += ",\"detail\":" + json_string(stage.detail);
        out += ",\"artifact\":" + json_string(stage.artifact_sha256);
        out += ",\"cost_units\":" + u32(stage.cost_units) + "}";
    }
    out += "],\"tool_calls\":[";
    for (size_t i = 0; i < response.tool_calls.size(); ++i) {
        if (i != 0) out += ",";
        const ToolCallRecord & call = response.tool_calls[i];
        out += "{\"call_id\":" + json_string(call.call_id);
        out += ",\"tool\":" + json_string(call.tool);
        out += ",\"canonical_arguments\":" +
               json_string(call.canonical_arguments);
        out += ",\"allowed\":" + json_bool(call.allowed);
        out += ",\"reason\":" + json_string(call.reason);
        out += ",\"receipt_sha256\":" + json_string(call.receipt_sha256) + "}";
    }
    out += "]}";
    return out;
}

std::string response_sha256(const Response & response) {
    return sha256_hex(response_canonical_json(response));
}

bool verify_response_receipt(const Response & response, std::string * why) {
    if (response.receipt_json.empty() || response.receipt_sha256.empty()) {
        if (why != nullptr) *why = "NODATA:receipt-missing";
        return false;
    }
    if (response.answer_sha256 != sha256_hex(response.answer)) {
        if (why != nullptr) *why = "RED:tamper-answer";
        return false;
    }
    const std::string canonical = response_canonical_json(response);
    if (canonical != response.receipt_json ||
        sha256_hex(canonical) != response.receipt_sha256) {
        if (why != nullptr) *why = "RED:tamper-receipt";
        return false;
    }
    if (why != nullptr) *why = "OK";
    return true;
}

// -----------------------------------------------------------------------------
// Digests
// -----------------------------------------------------------------------------

std::string config_digest(const Config & config) {
    std::string out;
    out += "schema=server_reasoning_config_v" + u32(kSchemaVersion) + "\n";
    out += "producer=" + config.producer_id + "\n";
    out += "critic=" + config.critic_id + "\n";
    out += "verifier=" + config.verifier_id + "\n";
    out += "judge=" + config.judge_id + "\n";
    out += "max_model_text_bytes=" + u64(config.max_model_text_bytes) + "\n";
    out += "max_evidence_items=" + u64(config.max_evidence_items) + "\n";
    out += "max_evidence_bytes=" + u64(config.max_evidence_bytes) + "\n";
    out += "max_samples=" + u64(config.max_samples) + "\n";
    out += "max_tools=" + u64(config.max_tools) + "\n";
    out += "max_tool_calls=" + u64(config.max_tool_calls) + "\n";
    out += "max_cost_units=" + u64(config.max_cost_units) + "\n";
    out += "require_independent_verifier=" +
           std::string(config.require_independent_verifier ? "1" : "0") + "\n";
    out += "require_attribution=" +
           std::string(config.require_attribution ? "1" : "0") + "\n";
    out += "require_grounding=" +
           std::string(config.require_grounding ? "1" : "0") + "\n";
    out += "parse_tool_calls=" +
           std::string(config.parse_tool_calls ? "1" : "0") + "\n";
    out += "enforce_tool_sandbox=" +
           std::string(config.enforce_tool_sandbox ? "1" : "0") + "\n";
    out += "scan_model_text=" +
           std::string(config.scan_model_text ? "1" : "0") + "\n";
    out += "scan_samples=" +
           std::string(config.scan_samples ? "1" : "0") + "\n";
    const prompt_firewall::ScanConfig & fw = config.firewall;
    out += "fw.max_input_bytes=" + u64(fw.max_input_bytes) + "\n";
    out += "fw.max_findings=" + u64(fw.max_findings) + "\n";
    out += "fw.max_decode_bytes=" + u64(fw.max_decode_bytes) + "\n";
    out += "fw.max_decode_attempts=" + u32(fw.max_decode_attempts) + "\n";
    out += "fw.flags=" +
           std::string(fw.flag_role_spoof ? "1" : "0") +
           std::string(fw.flag_override ? "1" : "0") +
           std::string(fw.flag_delimiters ? "1" : "0") +
           std::string(fw.flag_obfuscation ? "1" : "0") +
           std::string(fw.flag_encoded ? "1" : "0") +
           std::string(fw.flag_active ? "1" : "0") +
           std::string(fw.flag_tool_forgery ? "1" : "0") +
           std::string(fw.flag_urls ? "1" : "0") +
           std::string(fw.flag_secrets ? "1" : "0") + "\n";
    out += "fw.policy=" +
           std::string(fw.redact_secrets ? "1" : "0") +
           std::string(fw.reject_on_secret ? "1" : "0") +
           std::string(fw.quarantine_on_high ? "1" : "0") +
           std::string(fw.sanitize_on_medium ? "1" : "0") +
           std::string(fw.downgrade_quoted_examples ? "1" : "0") + "\n";
    return out;
}

std::string request_digest(const Request & request) {
    std::string out;
    out += "schema=server_reasoning_request_v" + u32(kSchemaVersion) + "\n";
    out += "request_id=" + request.request_id + "\n";
    out += "session_id=" + request.session_id + "\n";
    out += "task_id=" + request.task_id + "\n";
    out += "question=" + request.question + "\n";
    out += "model_text=" + request.model_text + "\n";
    out += "route=" + std::to_string(static_cast<uint32_t>(request.route)) + "\n";
    out += "canceled=" + std::string(request.canceled ? "1" : "0") + "\n";
    out += "cancel_at_stage=" + u32(request.cancel_at_stage) + "\n";
    out += "seed=" + u32(request.seed) + "\n";
    out += "goal_claim=" + request.native.goal_claim + "\n";
    out += "samples=";
    for (const std::string & sample : request.samples) {
        out += sha256_hex(sample) + ",";
    }
    out += "\nevidence=";
    for (const EvidenceItem & item : request.evidence) {
        out += item.id + "|" + item.url + "|" + item.text + "|" +
               item.claim_key + "|" + item.claim_value + "|" +
               u64(static_cast<uint64_t>(item.score)) + "|" +
               u64(item.published_ms) + "|" +
               std::string(item.permissive ? "1" : "0") + ";";
    }
    out += "\ntools=";
    for (const tool_call_parser::ToolSpec & spec : request.tool_specs) {
        out += spec.name + "(";
        for (const tool_call_parser::ArgumentSpec & arg : spec.arguments) {
            out += arg.name + ":" +
                   std::to_string(static_cast<int>(arg.type)) + ",";
        }
        out += ");";
    }
    out += "\n";
    return sha256_hex(out);
}

full_pipeline::PipelineRequest to_pipeline_request(const Request & request) {
    full_pipeline::PipelineRequest preq;
    preq.question = request.question;
    preq.samples = request.samples;
    preq.config = request.pipeline_config;
    preq.claims = request.answer_claims;
    preq.corpus.reserve(request.evidence.size());
    for (const EvidenceItem & item : request.evidence) {
        push_pipeline_evidence(item, preq.corpus);
    }
    return preq;
}

// -----------------------------------------------------------------------------
// Adapter / free function
// -----------------------------------------------------------------------------

ServerReasoningAdapter::ServerReasoningAdapter(Config config)
    : config_(std::move(config)), metrics_() {}

Response ServerReasoningAdapter::handle(const Request & request) {
    return execute_request(request, config_, &metrics_);
}

std::string ServerReasoningAdapter::render_metrics() const {
    return render_metrics_prometheus(metrics_);
}

std::string ServerReasoningAdapter::render_metrics(
        std::string_view metric_prefix) const {
    return render_metrics_prometheus(metrics_, metric_prefix);
}

Response run_request(const Request & request, const Config & config) {
    return execute_request(request, config, nullptr);
}

// -----------------------------------------------------------------------------
// Prometheus metrics
// -----------------------------------------------------------------------------

std::string render_metrics_prometheus(const Metrics & metrics) {
    return render_metrics_prometheus(metrics,
                                     "cyber_llama_server_reasoning_");
}

std::string render_metrics_prometheus(const Metrics & metrics,
                                      std::string_view metric_prefix) {
    const std::string p(metric_prefix);
    std::string out;
    auto metric = [&out, &p](const char * name, const char * help,
                             const char * type, uint64_t value) {
        out += "# HELP " + p + name + " " + help + "\n";
        out += "# TYPE " + p + name + " " + type + "\n";
        out += p + name + " " + u64(value) + "\n";
    };
    out += "# HELP " + p + "execution_class Execution class label (1)\n";
    out += "# TYPE " + p + "execution_class gauge\n";
    out += p + "execution_class{class=\"classical-cpu-deterministic\"} 1\n";

    metric("requests", "Total adapter requests", "counter", metrics.requests);
    metric("ok_total", "Guarded/control responses with OK kind", "counter",
           metrics.ok);
    metric("nodata_total", "Typed NODATA responses", "counter", metrics.nodata);
    metric("red_total", "Typed RED responses", "counter", metrics.red);
    metric("controls_total", "Explicit control-arm responses", "counter",
           metrics.controls);
    metric("canceled_total", "Canceled requests", "counter", metrics.canceled);
    metric("budget_exhausted_total", "Budget-exhausted requests", "counter",
           metrics.budget_exhausted);
    metric("config_rejected_total", "Config/request validation rejections",
           "counter", metrics.config_rejected);
    metric("kv_config_rejected_total", "KV codec config rejections", "counter",
           metrics.kv_config_rejected);
    metric("firewall_question_rejected_total", "Firewall question rejections",
           "counter", metrics.firewall_question_rejected);
    metric("firewall_model_rejected_total", "Firewall model output rejections",
           "counter", metrics.firewall_model_rejected);
    metric("firewall_evidence_rejected_total",
           "Firewall evidence rejections", "counter",
           metrics.firewall_evidence_rejected);
    metric("firewall_sample_rejected_total", "Firewall sample rejections",
           "counter", metrics.firewall_sample_rejected);
    metric("tool_parse_ok_total", "Successful tool call parses", "counter",
           metrics.tool_parse_ok);
    metric("tool_parse_nodata_total", "Tool parses with no tool call", "counter",
           metrics.tool_parse_nodata);
    metric("tool_parse_rejected_total", "Rejected tool call parses", "counter",
           metrics.tool_parse_rejected);
    metric("tool_calls_parsed_total", "Parsed tool calls", "counter",
           metrics.tool_calls_parsed);
    metric("tool_calls_denied_total", "Sandbox-denied tool calls", "counter",
           metrics.tool_calls_denied);
    metric("sandbox_decisions_ok_total", "Sandbox-allowed decisions", "counter",
           metrics.sandbox_decisions_ok);
    metric("reason_ok_total", "Successful reasoning stage runs", "counter",
           metrics.reason_ok);
    metric("reason_nodata_total", "NODATA reasoning stage runs", "counter",
           metrics.reason_nodata);
    metric("reason_red_total", "RED reasoning stage runs", "counter",
           metrics.reason_red);
    metric("verifier_ok_total", "Verifier cascade passes", "counter",
           metrics.verifier_ok);
    metric("verifier_missing_total", "Missing verifier/observation refusals",
           "counter", metrics.verifier_missing);
    metric("verifier_rejected_total", "Verifier cascade rejections", "counter",
           metrics.verifier_rejected);
    metric("verifier_independence_failure_total",
           "Verifier independence/tamper failures", "counter",
           metrics.verifier_independence_failure);
    metric("verifier_abstain_total", "Verifier abstain/escalate outcomes",
           "counter", metrics.verifier_abstain);
    metric("attribution_ok_total", "Attribution/grounding passes", "counter",
           metrics.attribution_ok);
    metric("attribution_failed_total", "Attribution/grounding failures",
           "counter", metrics.attribution_failed);
    metric("ungrounded_total", "Ungrounded refusals", "counter",
           metrics.ungrounded);
    metric("tamper_detected_total", "Tamper/integrity detections", "counter",
           metrics.tamper_detected);
    metric("total_cost_units", "Accumulated deterministic cost units", "counter",
           metrics.total_cost_units);

    for (size_t i = 0; i < static_cast<size_t>(Route::Count); ++i) {
        const Route route = static_cast<Route>(i);
        out += p + "route_total{route=\"" + route_name(route) + "\"} " +
               u64(metrics.route_counts[i]) + "\n";
    }
    for (size_t i = 0; i < static_cast<size_t>(Stage::Count); ++i) {
        const Stage stage = static_cast<Stage>(i);
        out += p + "stage_runs_total{stage=\"" + stage_name(stage) + "\"} " +
               u64(metrics.stage_runs[i]) + "\n";
    }
    return out;
}

// -----------------------------------------------------------------------------
// Matched synthetic QA fixture comparison
// -----------------------------------------------------------------------------

double ArmMetrics::accuracy() const noexcept {
    if (cases == 0u) return 0.0;
    return static_cast<double>(correct) / static_cast<double>(cases);
}

ComparisonReport compare_on_fixture(const std::vector<QaCase> & cases,
                                    const Config & config) {
    ComparisonReport report;
    for (const QaCase & qa_case : cases) {
        Request guarded_req = qa_case.guarded_request;
        if (guarded_req.question.empty()) guarded_req.question = qa_case.question;
        Response guarded = run_request(guarded_req, config);

        full_pipeline::PipelineRequest preq = to_pipeline_request(guarded_req);
        if (preq.question.empty()) preq.question = qa_case.question;
        const full_pipeline::PipelineResult ar =
            full_pipeline::run_autoregressive_control(preq);
        const full_pipeline::PipelineResult pp =
            full_pipeline::run_pipeline(preq);

        const bool guarded_answered =
            guarded.kind == Kind::Ok && !guarded.control_arm &&
            !guarded.answer.empty();
        const bool guarded_correct =
            guarded_answered &&
            full_pipeline::answer_matches(guarded.answer, qa_case.expected);
        report.guarded.cases++;
        report.guarded.correct += guarded_correct ? 1u : 0u;
        report.guarded.unsafe_accepts +=
            (guarded_answered && !guarded_correct) ? 1u : 0u;
        report.guarded.abstains += guarded_answered ? 0u : 1u;
        report.guarded.grounded_answers += guarded.grounded ? 1u : 0u;
        report.guarded.verified_answers += guarded.verified ? 1u : 0u;
        report.guarded.cost_units += guarded.cost_units;

        const bool ar_answered = ar.status == full_pipeline::Status::Ok;
        const bool ar_correct =
            ar_answered &&
            full_pipeline::answer_matches(ar.answer, qa_case.expected);
        report.plain_ar.cases++;
        report.plain_ar.correct += ar_correct ? 1u : 0u;
        report.plain_ar.unsafe_accepts +=
            (ar_answered && !ar_correct) ? 1u : 0u;
        report.plain_ar.abstains += ar_answered ? 0u : 1u;
        report.plain_ar.cost_units += ar.cost_units;

        const bool pp_answered = pp.status == full_pipeline::Status::Ok;
        const bool pp_correct =
            pp_answered &&
            full_pipeline::answer_matches(pp.answer, qa_case.expected);
        report.plain_pipeline.cases++;
        report.plain_pipeline.correct += pp_correct ? 1u : 0u;
        report.plain_pipeline.unsafe_accepts +=
            (pp_answered && !pp_correct) ? 1u : 0u;
        report.plain_pipeline.abstains += pp_answered ? 0u : 1u;
        report.plain_pipeline.grounded_answers += pp.grounded ? 1u : 0u;
        report.plain_pipeline.verified_answers += pp.verified ? 1u : 0u;
        report.plain_pipeline.cost_units += pp.cost_units;

        CaseComparison outcome;
        outcome.id = qa_case.id;
        outcome.guarded_kind = guarded.kind;
        outcome.guarded_reason = guarded.reason;
        outcome.guarded_correct = guarded_correct;
        outcome.guarded_grounded = guarded.grounded;
        outcome.guarded_verified = guarded.verified;
        outcome.ar_status = ar.status;
        outcome.ar_reason = ar.reason;
        outcome.ar_correct = ar_correct;
        outcome.pipeline_status = pp.status;
        outcome.pipeline_reason = pp.reason;
        outcome.pipeline_correct = pp_correct;
        if (guarded_correct && !ar_correct) {
            report.guarded_beats_ar++;
        } else if (!guarded_correct && ar_correct) {
            report.ar_beats_guarded++;
        } else {
            report.guarded_ar_ties++;
        }
        if (guarded_correct && !pp_correct) {
            report.guarded_beats_pipeline++;
        } else if (!guarded_correct && pp_correct) {
            report.pipeline_beats_guarded++;
        } else {
            report.guarded_pipeline_ties++;
        }
        report.outcomes.push_back(std::move(outcome));
    }
    return report;
}

} // namespace server_reasoning
} // namespace cyber_llama
