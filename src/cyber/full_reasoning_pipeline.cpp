// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module full_reasoning_pipeline; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// -----------------------------------------------------------------------------
// cyber-llama end-to-end deterministic reasoning + verification pipeline
// prototype (clean-room, R278).
//
// Composition only: every stage delegates to a completed, self-contained
// prototype and the pipeline owns the typed control flow, fail-closed gates,
// budget/cancel checks and the sealed answer receipt. No llama/ggml header, no
// network, no filesystem, no wall clock, no randomness.
//
// SYNTHETIC ONLY: the corpus, samples and claims are caller-supplied; the test
// fixtures are labelled synthetic. This is not a live-model accuracy claim and
// not a production call path. Classical CPU only; no quantum claim.
// -----------------------------------------------------------------------------

#include "cyber_llama/full_reasoning_pipeline.hpp"

#include "cyber_llama/attribution.hpp"
#include "cyber_llama/context_compiler.hpp"
#include "cyber_llama/native_reasoner.hpp"
#include "cyber_llama/prompt_firewall.hpp"
#include "cyber_llama/reason_core.hpp"
#include "cyber_llama/refinement_loop.hpp"
#include "cyber_llama/search_planner.hpp"
#include "cyber_llama/self_consistency.hpp"
#include "cyber_llama/tool_loop.hpp"
#include "cyber_llama/tool_sandbox.hpp"
#include "cyber_llama/verifier_cascade.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace full_pipeline {

// -----------------------------------------------------------------------------
// Local deterministic helpers
// -----------------------------------------------------------------------------

namespace {

bool starts_with(std::string_view text, std::string_view prefix) {
    return text.size() >= prefix.size() &&
           text.compare(0u, prefix.size(), prefix) == 0;
}

std::string trim_copy(std::string_view raw) {
    size_t begin = 0;
    size_t end = raw.size();
    while (begin < end) {
        const unsigned char byte = static_cast<unsigned char>(raw[begin]);
        if (!std::isspace(byte)) break;
        ++begin;
    }
    while (end > begin) {
        const unsigned char byte = static_cast<unsigned char>(raw[end - 1u]);
        if (!std::isspace(byte)) break;
        --end;
    }
    return std::string(raw.substr(begin, end - begin));
}

std::string normalize_key(std::string_view raw) {
    std::string out;
    bool space = false;
    for (char ch : raw) {
        const unsigned char byte = static_cast<unsigned char>(ch);
        if (std::isspace(byte)) {
            space = !out.empty();
            continue;
        }
        if (space) out.push_back(' ');
        space = false;
        out.push_back(static_cast<char>(std::tolower(byte)));
    }
    return out;
}

std::string join(const std::vector<std::string> & values, std::string_view sep) {
    std::string out;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out.append(sep);
        out.append(values[i]);
    }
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

std::string u32(uint32_t value) { return std::to_string(value); }

std::string u64(uint64_t value) { return std::to_string(value); }

std::string json_string(std::string_view raw) {
    return "\"" + prompt_firewall::json_escape(raw) + "\"";
}

std::string json_string_array(const std::vector<std::string> & values) {
    std::string out = "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out += ",";
        out += json_string(values[i]);
    }
    out += "]";
    return out;
}

std::string json_bool(bool value) { return value ? "true" : "false"; }

std::string corpus_digest(const std::vector<EvidenceDoc> & corpus) {
    std::string canonical;
    for (const EvidenceDoc & doc : corpus) {
        canonical += doc.id;
        canonical.push_back('\n');
        canonical += doc.url;
        canonical.push_back('\n');
        canonical += doc.text;
        canonical.push_back('\n');
        canonical += doc.claim_key;
        canonical.push_back('=');
        canonical += doc.claim_value;
        canonical.push_back('\n');
    }
    return prompt_firewall::sha256_hex(canonical);
}

std::string config_digest(const PipelineConfig & config) {
    std::string canonical;
    canonical += config.session_id + "\n" + config.task_id + "\n";
    canonical += config.producer_id + "\n" + config.critic_id + "\n";
    canonical += config.verifier_id + "\n" + config.judge_id + "\n";
    canonical += (config.enable_tool_stage ? "1" : "0");
    canonical += (config.enable_refinement ? "1" : "0");
    canonical += (config.enable_consensus ? "1" : "0");
    canonical += "\n" + u32(config.cancel_at_stage) + "\n";
    canonical += u64(config.now_ms) + "\n" + u32(config.seed) + "\n";
    const PipelineBudget & b = config.budget;
    canonical += u32(b.max_search_queries) + "," + u32(b.max_search_results) + "," +
                 u32(b.max_tool_calls) + "," + u64(b.max_tool_ticks) + "," +
                 u32(b.max_reason_hops) + "," + u32(b.max_reason_steps) + "," +
                 u32(b.max_refinement_rounds) + "," + u32(b.max_candidates) + "," +
                 u32(b.max_context_tokens) + "," + u32(b.max_cost_units) + "\n";
    return prompt_firewall::sha256_hex(canonical);
}

// One accepted, firewall-clean evidence item, normalized across producers.
struct RawEvidence {
    std::string id;
    std::string url;
    std::string title;
    std::string text;
    std::string key;
    std::string value;
    double reliability = 1.0;
    int64_t score = 0;
};

struct RunCtx {
    const PipelineRequest * req = nullptr;
    PipelineConfig cfg;
    PipelineReceipt receipt;
    uint32_t cost = 0;

    std::vector<RawEvidence> evidence;
    std::string chosen_key;
    std::string chosen_value;
    std::string chosen_claim;
    std::string context_text;
    std::vector<std::string> supporting_ids;
    std::vector<std::string> citations;
    std::vector<std::string> verified_claims;
    bool grounded = false;
    bool verified = false;
};

void add_stage(RunCtx & ctx, Stage stage, const std::string & status,
               const std::string & detail, const std::string & artifact,
               uint32_t cost) {
    StageReceipt record;
    record.stage = stage;
    record.status = status;
    record.detail = detail;
    record.artifact_sha256 = artifact;
    record.cost_units = cost;
    ctx.receipt.stages.push_back(std::move(record));
    ctx.cost += cost;
    if (starts_with(status, "NODATA:")) push_unique(ctx.receipt.nodata, status);
    if (starts_with(status, "RED:")) push_unique(ctx.receipt.red, status);
}

PipelineResult finish(RunCtx & ctx, Status status, const std::string & reason) {
    if (status == Status::Ok && ctx.cost > ctx.cfg.budget.max_cost_units) {
        return finish(ctx, Status::BudgetExhausted, "NODATA:budget-exhausted");
    }
    PipelineResult out;
    out.status = status;
    out.reason = reason;
    out.cost_units = ctx.cost;
    out.abstained = status != Status::Ok;
    if (status == Status::Ok) {
        out.answer = ctx.chosen_value;
        out.citations = sorted_unique(ctx.citations);
        out.verified_claims = ctx.verified_claims;
        out.grounded = ctx.grounded;
        out.verified = ctx.verified;
    }
    ctx.receipt.cost_units = ctx.cost;
    ctx.receipt.answer = out.answer;
    ctx.receipt.answer_sha256 = prompt_firewall::sha256_hex(out.answer);
    ctx.receipt.answer_status = status_token(out.status, out.reason);
    ctx.receipt.citations = out.citations;
    ctx.receipt.verified_claims = out.verified_claims;
    ctx.receipt.grounded = out.grounded;
    ctx.receipt.verified = out.verified;
    if (starts_with(ctx.receipt.answer_status, "NODATA:")) {
        push_unique(ctx.receipt.nodata, ctx.receipt.answer_status);
    }
    if (starts_with(ctx.receipt.answer_status, "RED:")) {
        push_unique(ctx.receipt.red, ctx.receipt.answer_status);
    }
    ctx.receipt.quarantined = sorted_unique(ctx.receipt.quarantined);
    ctx.receipt.nodata = sorted_unique(ctx.receipt.nodata);
    ctx.receipt.red = sorted_unique(ctx.receipt.red);
    ctx.receipt.receipt_sha256 = receipt_sha256(ctx.receipt);
    out.receipt = ctx.receipt;
    return out;
}

bool gate(RunCtx & ctx, Stage stage, PipelineResult & early) {
    if (ctx.cfg.cancel_at_stage == static_cast<uint32_t>(stage)) {
        add_stage(ctx, stage, "NODATA:canceled", "cancel-at-stage", "", 0);
        early = finish(ctx, Status::Canceled, "NODATA:canceled");
        return false;
    }
    if (ctx.cost > ctx.cfg.budget.max_cost_units) {
        add_stage(ctx, stage, "NODATA:budget-exhausted",
                  "cost=" + u32(ctx.cost), "", 0);
        early = finish(ctx, Status::BudgetExhausted, "NODATA:budget-exhausted");
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Native reasoner callbacks (plain function pointers need free functions)
// -----------------------------------------------------------------------------

struct NativeCtx {
    std::string premise;
    std::string evidence_text;
    std::string anchor;
    std::string verifier_id;
    std::string judge_id;
};

reasoner::EvidenceResult native_fetch_evidence(void * raw,
                                               const reasoner::EvidenceRequest & req) {
    auto * ctx = static_cast<NativeCtx *>(raw);
    reasoner::EvidenceResult out;
    if (ctx == nullptr || req.claim != ctx->premise) {
        out.ok = false;
        out.reason = "NODATA:evidence-not-found";
        return out;
    }
    reasoner::EvidenceSpan span;
    span.text = ctx->evidence_text;
    span.source = "synthetic-corpus";
    span.anchor = ctx->anchor;
    out.ok = true;
    out.spans.push_back(std::move(span));
    return out;
}

reasoner::VerifyResponse native_verify(void * raw,
                                       const reasoner::VerifyRequest & req) {
    auto * ctx = static_cast<NativeCtx *>(raw);
    reasoner::VerifyResponse out;
    if (ctx == nullptr) return out;
    out.verifier_id = ctx->verifier_id;
    if (req.claim == ctx->premise && req.evidence.anchor == ctx->anchor) {
        out.verdict = reasoner::TruthVerdict::Supported;
        out.cited_anchor = ctx->anchor;
        out.reason = "synthetic-supported";
    } else {
        out.verdict = reasoner::TruthVerdict::Unknown;
        out.reason = "NODATA:unanchored";
    }
    return out;
}

reasoner::JudgeResponse native_judge(void * raw,
                                     const reasoner::JudgeRequest & req) {
    auto * ctx = static_cast<NativeCtx *>(raw);
    reasoner::JudgeResponse out;
    if (ctx == nullptr) return out;
    out.judge_id = ctx->judge_id;
    out.verdict = req.claim.empty() ? reasoner::JudgeVerdict::Rejected
                                   : reasoner::JudgeVerdict::Approved;
    out.reason = req.claim.empty() ? "RED:empty-claim" : "synthetic-approved";
    return out;
}

// -----------------------------------------------------------------------------
// Refinement loop callbacks
// -----------------------------------------------------------------------------

struct RefineCtx {
    std::string chosen_value;
    std::string claim_text;
    std::string producer_id;
    std::string critic_id;
    std::string judge_id;
    std::vector<refinement_loop::EvidenceItem> evidence;
};

bool refine_drafter(void * raw, const refinement_loop::DraftInput & in,
                    refinement_loop::DraftOutput & out) {
    auto * ctx = static_cast<RefineCtx *>(raw);
    if (ctx == nullptr) return false;
    out = refinement_loop::DraftOutput{};
    out.plane_id = ctx->producer_id;
    out.tokens_used = 3;
    out.text = ctx->claim_text;
    if (in.round > 0u && !ctx->evidence.empty()) {
        out.text += " [ev:" + ctx->evidence.front().id + "]";
    }
    return true;
}

bool refine_critic(void * raw, const refinement_loop::CritiqueInput & in,
                   refinement_loop::CriticOutput & out) {
    auto * ctx = static_cast<RefineCtx *>(raw);
    if (ctx == nullptr) return false;
    out = refinement_loop::CriticOutput{};
    out.plane_id = ctx->critic_id;
    out.tokens_used = 2;
    if (ctx->evidence.empty()) return true;
    if (in.candidate_text.find("[ev:") != std::string::npos) return true;
    refinement_loop::CriticIssue issue;
    issue.id = "i-cite";
    issue.severity = refinement_loop::Severity::Medium;
    issue.message = "answer must cite the evidence it rests on";
    refinement_loop::EvidenceRef ref;
    ref.evidence_id = ctx->evidence.front().id;
    const std::string & text = ctx->evidence.front().text;
    ref.quote = text.substr(0, std::min<size_t>(text.size(), 24u));
    issue.evidence.push_back(std::move(ref));
    out.issues.push_back(std::move(issue));
    return true;
}

bool refine_verifier(void * raw, const refinement_loop::VerifyInput & in,
                     refinement_loop::VerifierOutput & out) {
    auto * ctx = static_cast<RefineCtx *>(raw);
    if (ctx == nullptr) return false;
    out = refinement_loop::VerifierOutput{};
    out.judge_id = ctx->judge_id;
    out.tokens_used = 2;
    out.score_present = true;
    out.score = in.candidate_text.find(ctx->chosen_value) != std::string::npos
                    ? 1.0
                    : 0.25;
    out.rationale = "synthetic-verifier";
    return true;
}

} // namespace

// -----------------------------------------------------------------------------
// Labels / status helpers
// -----------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "Synthetic clean-room prototype: deterministic classical CPU "
           "composition of completed modules; not a live-model benchmark, not a "
           "production call path, and no quantum speedup is claimed.";
}

std::string sha256_hex(std::string_view data) {
    return prompt_firewall::sha256_hex(data);
}

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "Ok";
        case Status::NoData: return "NoData";
        case Status::Red: return "Red";
        case Status::BudgetExhausted: return "BudgetExhausted";
        case Status::Canceled: return "Canceled";
        case Status::Tamper: return "Tamper";
        case Status::InvalidArgument: return "InvalidArgument";
    }
    return "InvalidArgument";
}

std::string status_token(Status status, const std::string & reason) {
    if (status == Status::Ok) return "OK";
    if (starts_with(reason, "NODATA:") || starts_with(reason, "RED:")) return reason;
    switch (status) {
        case Status::NoData:
        case Status::BudgetExhausted:
        case Status::Canceled:
            return "NODATA:" + reason;
        case Status::Red:
        case Status::Tamper:
        case Status::InvalidArgument:
            return "RED:" + reason;
        case Status::Ok:
            return "OK";
    }
    return "RED:unknown-status";
}

bool status_is_ok(Status status) noexcept { return status == Status::Ok; }

bool status_is_nodata(Status status) noexcept {
    return status == Status::NoData || status == Status::BudgetExhausted ||
           status == Status::Canceled;
}

bool status_is_red(Status status) noexcept {
    return status == Status::Red || status == Status::Tamper ||
           status == Status::InvalidArgument;
}

const char * stage_name(Stage stage) noexcept {
    switch (stage) {
        case Stage::QueryFirewall: return "query-firewall";
        case Stage::Plan: return "plan";
        case Stage::Retrieve: return "retrieve";
        case Stage::Context: return "context";
        case Stage::Sandbox: return "sandbox";
        case Stage::ToolLoop: return "tool-loop";
        case Stage::Reason: return "reason";
        case Stage::Consensus: return "consensus";
        case Stage::Verify: return "verify";
        case Stage::Refine: return "refine";
        case Stage::Attribute: return "attribute";
        case Stage::Answer: return "answer";
        case Stage::Count: return "count";
    }
    return "unknown";
}

// -----------------------------------------------------------------------------
// Receipt serialization / verification
// -----------------------------------------------------------------------------

std::string receipt_canonical_json(const PipelineReceipt & receipt) {
    std::string out = "{";
    out += "\"schema\":" + json_string(receipt.schema) + ",";
    out += "\"version\":" + u32(receipt.version) + ",";
    out += "\"mode\":" + json_string(receipt.mode) + ",";
    out += "\"question_sha256\":" + json_string(receipt.question_sha256) + ",";
    out += "\"corpus_sha256\":" + json_string(receipt.corpus_sha256) + ",";
    out += "\"config_sha256\":" + json_string(receipt.config_sha256) + ",";
    out += "\"answer\":" + json_string(receipt.answer) + ",";
    out += "\"answer_status\":" + json_string(receipt.answer_status) + ",";
    out += "\"answer_sha256\":" + json_string(receipt.answer_sha256) + ",";
    out += "\"citations\":" + json_string_array(receipt.citations) + ",";
    out += "\"verified_claims\":" + json_string_array(receipt.verified_claims) + ",";
    out += "\"grounded\":" + json_bool(receipt.grounded) + ",";
    out += "\"verified\":" + json_bool(receipt.verified) + ",";
    out += "\"cost_units\":" + u32(receipt.cost_units) + ",";
    out += "\"quarantined\":" + json_string_array(receipt.quarantined) + ",";
    out += "\"nodata\":" + json_string_array(receipt.nodata) + ",";
    out += "\"red\":" + json_string_array(receipt.red) + ",";
    out += "\"stages\":[";
    for (size_t i = 0; i < receipt.stages.size(); ++i) {
        if (i != 0) out += ",";
        const StageReceipt & stage = receipt.stages[i];
        out += "{\"stage\":" + json_string(stage_name(stage.stage)) +
               ",\"status\":" + json_string(stage.status) +
               ",\"detail\":" + json_string(stage.detail) +
               ",\"artifact\":" + json_string(stage.artifact_sha256) +
               ",\"cost_units\":" + u32(stage.cost_units) + "}";
    }
    out += "]}";
    return out;
}

std::string receipt_sha256(const PipelineReceipt & receipt) {
    return prompt_firewall::sha256_hex(receipt_canonical_json(receipt));
}

bool verify_receipt(const PipelineReceipt & receipt) {
    if (receipt.schema != kReceiptSchema) return false;
    if (receipt.version != kPipelineVersion) return false;
    if (receipt.answer_sha256 != prompt_firewall::sha256_hex(receipt.answer)) {
        return false;
    }
    if (receipt.receipt_sha256.empty()) return false;
    return receipt_sha256(receipt) == receipt.receipt_sha256;
}

// -----------------------------------------------------------------------------
// Main pipeline
// -----------------------------------------------------------------------------

PipelineResult run_pipeline(const PipelineRequest & request) {
    RunCtx ctx;
    ctx.req = &request;
    ctx.cfg = request.config;
    ctx.receipt.mode = "pipeline";
    ctx.receipt.question_sha256 = prompt_firewall::sha256_hex(request.question);
    ctx.receipt.corpus_sha256 = corpus_digest(request.corpus);
    ctx.receipt.config_sha256 = config_digest(request.config);

    auto fail = [&ctx](Status status, Stage stage, const std::string & reason,
                       const std::string & detail, const std::string & artifact,
                       uint32_t cost) -> PipelineResult {
        add_stage(ctx, stage, reason, detail, artifact, cost);
        return finish(ctx, status, reason);
    };

    PipelineResult early;

    if (request.question.empty()) {
        return fail(Status::InvalidArgument, Stage::QueryFirewall,
                    "RED:empty-question", "question is empty", "", 0);
    }
    if (request.corpus.empty()) {
        return fail(Status::NoData, Stage::Retrieve, "NODATA:empty-corpus",
                    "no corpus documents supplied", "", 0);
    }

    // -- 1. Query firewall -------------------------------------------------
    if (!gate(ctx, Stage::QueryFirewall, early)) return early;
    const prompt_firewall::ScanReport firewall =
        prompt_firewall::scan_input(request.question,
                                    prompt_firewall::Channel::User);
    const std::string firewall_check =
        prompt_firewall::verify_scan_status(firewall, request.question);
    if (firewall_check != "OK") {
        return fail(Status::Tamper, Stage::QueryFirewall,
                    "RED:tamper-query-firewall", firewall_check,
                    firewall.receipt_sha256, 1);
    }
    if (firewall.action == prompt_firewall::Action::Reject) {
        return fail(Status::Red, Stage::QueryFirewall, "RED:query-rejected",
                    firewall.status, firewall.receipt_sha256, 1);
    }
    if (firewall.action == prompt_firewall::Action::Quarantine) {
        return fail(Status::Red, Stage::QueryFirewall, "RED:query-quarantined",
                    firewall.status, firewall.receipt_sha256, 1);
    }
    const std::string query = firewall.action == prompt_firewall::Action::Sanitize
                                  ? firewall.sanitized
                                  : request.question;
    add_stage(ctx, Stage::QueryFirewall,
              firewall.clean ? "OK" : "OK:sanitized",
              std::string("action=") +
                  prompt_firewall::action_name(firewall.action),
              firewall.receipt_sha256, 1);

    // -- 2. Plan / decompose ----------------------------------------------
    if (!gate(ctx, Stage::Plan, early)) return early;
    search_plan::PlannerConfig planner_config;
    planner_config.max_queries = request.config.budget.max_search_queries;
    const search_plan::QueryPlan plan =
        search_plan::plan_query(query, planner_config);
    if (plan.status != "OK") {
        return fail(Status::NoData, Stage::Plan, "NODATA:query-plan",
                    plan.status, plan.digest, 1);
    }
    bool plan_injection = false;
    std::string plan_injection_sig;
    for (const search_plan::GuardMarker & marker : plan.guard_markers) {
        if (marker.kind == "injection") {
            plan_injection = true;
            plan_injection_sig = marker.signature;
            break;
        }
    }
    if (plan_injection) {
        return fail(Status::Red, Stage::Plan, "RED:plan-injection",
                    plan_injection_sig, plan.digest, 1);
    }
    if (plan.subqueries.empty()) {
        return fail(Status::NoData, Stage::Plan, "NODATA:query-plan-empty",
                    plan.status, plan.digest, 1);
    }
    add_stage(ctx, Stage::Plan, "OK",
              "subqueries=" +
                  u32(static_cast<uint32_t>(plan.subqueries.size())) +
                  ";terms=" + u32(static_cast<uint32_t>(plan.terms.size())),
              plan.digest, 1);

    // -- 3. Retrieve / search / route --------------------------------------
    if (!gate(ctx, Stage::Retrieve, early)) return early;
    search_plan::OfflineProviderOptions provider_options;
    provider_options.name = "synthetic-corpus";
    provider_options.kind = search_plan::ProviderKind::Web;
    provider_options.elapsed_ms = 1;
    for (const EvidenceDoc & doc : request.corpus) {
        search_plan::SyntheticDoc synthetic;
        synthetic.id = doc.id;
        synthetic.url = doc.url;
        synthetic.title = doc.title;
        synthetic.text = doc.text;
        synthetic.published_ms = doc.published_ms;
        synthetic.rights = doc.permissive
                               ? search_plan::SearchRights::Permissive
                               : search_plan::SearchRights::ResearchOnly;
        synthetic.provider_score = doc.provider_score;
        synthetic.claim_key = doc.claim_key;
        synthetic.claim_value = doc.claim_value;
        provider_options.docs.push_back(std::move(synthetic));
    }
    search_plan::SearchRunRequest search_request;
    search_request.query = query;
    search_request.providers = {search_plan::make_offline_provider(
        std::move(provider_options))};
    search_request.config.budget.max_queries =
        request.config.budget.max_search_queries;
    search_request.config.budget.max_provider_calls =
        request.config.budget.max_search_queries + 2u;
    search_request.config.budget.max_results =
        request.config.budget.max_search_results;
    search_request.config.budget.max_results_per_query =
        request.config.budget.max_search_results;
    search_request.config.budget.max_bytes = 1u << 20;
    search_request.config.budget.max_time_ms = 1000;
    search_request.config.now_ms = request.config.now_ms;
    search_request.config.min_relevance = 0.0;
    search_request.config.allow_research_only = true;
    const search_plan::SearchRunResult search =
        search_plan::run_search_plan(search_request);
    if (search.status != "OK") {
        const bool refused = starts_with(search.status, "RED:");
        return fail(refused ? Status::Red : Status::NoData, Stage::Retrieve,
                    refused ? "RED:retrieval-refused"
                            : "NODATA:retrieval-empty",
                    search.status, search.receipt_sha256, 1);
    }
    const search_plan::IntegrityReport search_integrity =
        search_plan::verify_run(search);
    if (!search_integrity.ok) {
        return fail(Status::Tamper, Stage::Retrieve, "RED:tamper-retrieval",
                    search_integrity.status + ":" + search_integrity.reason,
                    search.receipt_sha256, 1);
    }
    for (const search_plan::RejectedResult & rejected : search.rejected) {
        if (rejected.disposition ==
                search_plan::Disposition::RejectedInjection ||
            rejected.disposition == search_plan::Disposition::RejectedSecret) {
            push_unique(ctx.receipt.quarantined,
                        "search:" + rejected.id + ":" +
                            search_plan::disposition_name(
                                rejected.disposition));
        }
    }
    for (const search_plan::SearchResult & result : search.results) {
        const prompt_firewall::ScanReport scan = prompt_firewall::scan_input(
            result.text, prompt_firewall::Channel::Retrieved);
        if (prompt_firewall::is_flagged(scan) ||
            scan.action == prompt_firewall::Action::Reject ||
            scan.action == prompt_firewall::Action::Quarantine) {
            push_unique(ctx.receipt.quarantined,
                        "retrieved:" + result.id + ":" +
                            prompt_firewall::action_name(scan.action));
            continue;
        }
        RawEvidence evidence;
        evidence.id = result.id;
        evidence.url =
            result.canonical_url.empty() ? result.id : result.canonical_url;
        evidence.title = result.title;
        evidence.text =
            scan.action == prompt_firewall::Action::Sanitize ? scan.sanitized
                                                            : result.text;
        evidence.key = trim_copy(result.claim_key);
        evidence.value = trim_copy(result.claim_value);
        evidence.reliability = result.trust;
        evidence.score =
            static_cast<int64_t>(result.final_score * 1000000.0);
        ctx.evidence.push_back(std::move(evidence));
    }
    if (ctx.evidence.empty()) {
        return fail(Status::NoData, Stage::Retrieve,
                    "NODATA:all-evidence-quarantined",
                    "quarantined=" +
                        u32(static_cast<uint32_t>(
                            ctx.receipt.quarantined.size())),
                    search.receipt_sha256, 1);
    }

    // Select the top-ranked evidence claim and require a unique, unanimous value.
    const std::string selected_key = normalize_key(ctx.evidence.front().key);
    if (selected_key.empty()) {
        return fail(Status::NoData, Stage::Retrieve, "NODATA:no-claim-key",
                    "top=" + ctx.evidence.front().id, search.receipt_sha256,
                    1 + search.results_returned);
    }
    std::map<std::string, uint32_t> value_counts;
    std::map<std::string, std::vector<std::string>> value_ids;
    for (const RawEvidence & evidence : ctx.evidence) {
        if (normalize_key(evidence.key) != selected_key) continue;
        const std::string value = normalize_key(evidence.value);
        if (value.empty()) continue;
        value_counts[value] += 1u;
        value_ids[value].push_back(evidence.id);
    }
    if (value_counts.empty()) {
        return fail(Status::NoData, Stage::Retrieve, "NODATA:no-claim-value",
                    "key=" + selected_key, search.receipt_sha256,
                    1 + search.results_returned);
    }
    uint32_t best_count = 0;
    std::vector<std::string> winners;
    for (const auto & entry : value_counts) {
        if (entry.second > best_count) {
            best_count = entry.second;
            winners = {entry.first};
        } else if (entry.second == best_count && best_count > 0u) {
            winners.push_back(entry.first);
        }
    }
    if (winners.size() != 1u) {
        return fail(Status::NoData, Stage::Retrieve, "NODATA:ambiguous-evidence",
                    "values=" + join(winners, ","), search.receipt_sha256,
                    1 + search.results_returned);
    }
    uint32_t total_for_key = 0;
    for (const auto & entry : value_counts) total_for_key += entry.second;
    if (best_count != total_for_key) {
        return fail(Status::Red, Stage::Retrieve, "RED:evidence-disagreement",
                    "winner=" + winners.front() + ";support=" +
                        u32(best_count) + ";total=" + u32(total_for_key),
                    search.receipt_sha256, 1 + search.results_returned);
    }
    ctx.chosen_key = selected_key;
    ctx.chosen_value = winners.front();
    ctx.supporting_ids = sorted_unique(value_ids[ctx.chosen_value]);
    ctx.chosen_claim = ctx.chosen_key + " is " + ctx.chosen_value;
    add_stage(ctx, Stage::Retrieve, "OK",
              "results=" + u32(search.results_returned) +
                  ";accepted=" +
                  u32(static_cast<uint32_t>(ctx.evidence.size())) +
                  ";quarantined=" +
                  u32(static_cast<uint32_t>(
                      ctx.receipt.quarantined.size())),
              search.receipt_sha256, 1 + search.results_returned);

    // -- 4. Context compilation -------------------------------------------
    if (!gate(ctx, Stage::Context, early)) return early;
    context_compiler::CompileRequest compile_request;
    compile_request.query = query;
    compile_request.config.token_budget =
        request.config.budget.max_context_tokens;
    compile_request.config.max_spans = 64;
    compile_request.config.allow_compression = true;
    // Short synthetic contexts: disable the prompt-basin heuristics.
    compile_request.config.basin_min_tokens = 1000000u;
    compile_request.config.basin_overlap_threshold = 1.0;
    compile_request.config.basin_entropy_threshold = 0.0;
    compile_request.config.basin_max_escape_rounds = 0;
    for (size_t i = 0; i < ctx.evidence.size(); ++i) {
        context_compiler::Span span;
        span.id = "ctx-" + u32(static_cast<uint32_t>(i));
        span.role = context_compiler::Role::Evidence;
        span.zone = context_compiler::Zone::Evidence;
        span.tier = i == 0 ? context_compiler::Tier::Pinned
                          : context_compiler::Tier::High;
        span.text = "[" + ctx.evidence[i].id + "] " + ctx.evidence[i].text;
        span.seq = i;
        span.priority =
            static_cast<uint32_t>(ctx.evidence.size() - i);
        span.pinned = i == 0;
        compile_request.spans.push_back(std::move(span));
    }
    const context_compiler::CompileResult compiled =
        context_compiler::compile(compile_request);
    if (compiled.status != context_compiler::Status::Ok) {
        return fail(Status::NoData, Stage::Context, "NODATA:context-compile",
                    compiled.reason, compiled.receipt_sha256, 1);
    }
    if (!context_compiler::verify_receipt(compiled)) {
        return fail(Status::Tamper, Stage::Context, "RED:tamper-context",
                    "receipt-mismatch", compiled.receipt_sha256, 1);
    }
    ctx.context_text = compiled.compiled_text;
    add_stage(ctx, Stage::Context, "OK",
              "tokens=" + u64(compiled.token_estimate) + ";selected=" +
                  u32(static_cast<uint32_t>(compiled.selected.size())),
              compiled.receipt_sha256,
              1 + static_cast<uint32_t>(compiled.selected.size()));

    // -- 5. Tool authority sandbox ----------------------------------------
    if (!gate(ctx, Stage::Sandbox, early)) return early;
    tool_sandbox::SandboxPolicy policy;
    policy.session_id = request.config.session_id;
    policy.allowed_tasks = {request.config.task_id};
    tool_sandbox::ToolSchema schema;
    schema.name = "lookup";
    schema.capability = tool_sandbox::CapabilityKind::ReadPath;
    schema.allowed_args = {"key"};
    schema.required_args = {"key"};
    policy.tools = {schema};
    policy.allowed_tools = {"lookup"};
    policy.paths.push_back(tool_sandbox::PathGrant{
        tool_sandbox::CapabilityKind::ReadPath, "/workspace/evidence"});
    policy.limits.max_calls = 64;
    policy.limits.max_units = 64;
    policy.limits.max_timeout_ticks = 8;
    policy.limits.max_total_ticks = 64;
    policy.limits.max_spawns = 0;
    policy.limits.rate_max_calls = 64;
    policy.limits.rate_window_ticks = 64;
    tool_sandbox::SandboxEngine sandbox;
    if (!sandbox.add_policy(policy)) {
        return fail(Status::Red, Stage::Sandbox, "RED:sandbox-policy-invalid",
                    "session=" + request.config.session_id, "", 1);
    }
    uint32_t sandbox_calls = 0;
    std::string sandbox_last_receipt;
    const size_t sandbox_docs = std::min<size_t>(ctx.evidence.size(), 4u);
    for (size_t i = 0; i < sandbox_docs; ++i) {
        tool_sandbox::ToolCall call;
        call.call_id = "sb-" + u32(static_cast<uint32_t>(i));
        call.tool = "lookup";
        call.capability = tool_sandbox::CapabilityKind::ReadPath;
        call.args = {{"key", ctx.evidence[i].key}};
        call.path = "/workspace/evidence/" + ctx.evidence[i].id + ".txt";
        const tool_sandbox::Decision decision = sandbox.evaluate(
            request.config.session_id, request.config.task_id, call);
        ++sandbox_calls;
        if (!decision.allowed()) {
            return fail(Status::Red, Stage::Sandbox, "RED:sandbox-denied",
                        tool_sandbox::reason_string(decision.reason),
                        decision.receipt_sha, sandbox_calls);
        }
        if (!tool_sandbox::verify_decision(decision)) {
            return fail(Status::Tamper, Stage::Sandbox,
                        "RED:tamper-sandbox-decision", "receipt-mismatch",
                        decision.receipt_sha, sandbox_calls);
        }
        sandbox_last_receipt = decision.receipt_sha;
    }
    // Negative authority probe: a path outside the manifest must be denied.
    tool_sandbox::ToolCall probe;
    probe.call_id = "sb-probe";
    probe.tool = "lookup";
    probe.capability = tool_sandbox::CapabilityKind::ReadPath;
    probe.args = {{"key", "probe"}};
    probe.path = "/etc/passwd";
    const tool_sandbox::Decision probe_decision = sandbox.evaluate(
        request.config.session_id, request.config.task_id, probe);
    ++sandbox_calls;
    if (probe_decision.allowed()) {
        return fail(Status::Red, Stage::Sandbox, "RED:sandbox-bypass",
                    "outside-manifest path allowed", probe_decision.receipt_sha,
                    sandbox_calls);
    }
    if (!sandbox.verify_session_audit(request.config.session_id)) {
        return fail(Status::Tamper, Stage::Sandbox,
                    "RED:tamper-sandbox-audit", "audit-chain-mismatch",
                    probe_decision.receipt_sha, sandbox_calls);
    }
    add_stage(ctx, Stage::Sandbox, "OK",
              "allowed=" + u32(sandbox_calls - 1u) +
                  ";denied_probe=" + tool_sandbox::reason_string(
                                          probe_decision.reason),
              sandbox_last_receipt, sandbox_calls);

    // -- 6. Bounded tool loop ---------------------------------------------
    if (!request.config.enable_tool_stage) {
        add_stage(ctx, Stage::ToolLoop, "SKIPPED", "disabled", "", 0);
    } else {
        if (!gate(ctx, Stage::ToolLoop, early)) return early;
        tool_loop::ToolRegistry registry;
        tool_loop::ToolSpec tool_spec;
        tool_spec.name = "lookup";
        tool_spec.description = "synthetic evidence lookup";
        tool_loop::ToolArgumentSpec argument;
        argument.name = "key";
        argument.type = tool_loop::ArgType::String;
        argument.required = true;
        argument.max_bytes = 128;
        tool_spec.arguments.push_back(std::move(argument));
        tool_spec.max_output_bytes = 4096;
        tool_spec.cost_ticks = 1;
        tool_spec.idempotent = true;
        tool_spec.side_effecting = false;
        if (!registry.add(std::move(tool_spec))) {
            return fail(Status::InvalidArgument, Stage::ToolLoop,
                        "RED:tool-registry", "duplicate or malformed tool spec",
                        "", 0);
        }
        tool_loop::ToolLoopConfig tool_config;
        tool_config.allowlist = {"lookup"};
        tool_config.max_calls = request.config.budget.max_tool_calls;
        tool_config.max_steps = 16;
        tool_config.max_ticks = request.config.budget.max_tool_ticks;
        tool_config.max_total_output_bytes = 65536;
        tool_config.per_call_timeout_ticks = 8;
        tool_config.max_repair_rounds = 0;
        tool_config.max_blocked_retries = 1;
        tool_config.max_summary_bytes = 128;
        tool_config.require_verifier = true;
        tool_config.producer_plane = request.config.producer_id;
        tool_config.verifier_plane = request.config.judge_id;
        std::string tool_config_why;
        if (!tool_loop::validate_config(tool_config, &tool_config_why)) {
            return fail(Status::InvalidArgument, Stage::ToolLoop,
                        "RED:invalid-tool-config", tool_config_why, "", 0);
        }

        struct ToolState {
            uint32_t calls = 0;
            uint32_t max_calls = 0;
            std::string key;
            const std::vector<EvidenceDoc> * corpus = nullptr;
            std::map<std::string, uint32_t> cursor;
        } tool_state;
        tool_state.max_calls = request.config.budget.max_tool_calls;
        tool_state.key = ctx.chosen_key;
        tool_state.corpus = &request.corpus;

        tool_loop::ToolLoopRequest tool_request;
        tool_request.task = request.question;
        tool_request.registry = std::move(registry);
        tool_request.config = std::move(tool_config);
        tool_request.planner = [&tool_state](
                                   const tool_loop::PlannerView & view) {
            tool_loop::PlanDecision decision;
            if (tool_state.calls < tool_state.max_calls &&
                view.evidence.empty()) {
                decision.action = tool_loop::PlanAction::CallTool;
                decision.call.call_id =
                    "tc-" + u32(tool_state.calls + 1u);
                decision.call.tool = "lookup";
                tool_loop::ToolArgument arg;
                arg.name = "key";
                arg.value =
                    tool_loop::ArgValue::make_string(tool_state.key);
                decision.call.arguments.push_back(std::move(arg));
                ++tool_state.calls;
            } else {
                decision.action = tool_loop::PlanAction::Finish;
                decision.reason = "OK:done";
            }
            return decision;
        };
        tool_request.executor = [&tool_state](
                                    const tool_loop::ToolCall &,
                                    uint64_t) {
            tool_loop::ToolExecResult result;
            result.consumed_ticks = 1;
            std::vector<const EvidenceDoc *> matches;
            for (const EvidenceDoc & doc : *tool_state.corpus) {
                if (normalize_key(doc.claim_key) == tool_state.key) {
                    matches.push_back(&doc);
                }
            }
            if (matches.empty()) {
                result.ok = false;
                result.error_detail = "NODATA:no-document";
                return result;
            }
            uint32_t & cursor = tool_state.cursor[tool_state.key];
            const EvidenceDoc * pick = matches[cursor % matches.size()];
            ++cursor;
            const prompt_firewall::ScanReport scan =
                prompt_firewall::scan_input(pick->text,
                                            prompt_firewall::Channel::ToolOutput);
            if (prompt_firewall::is_flagged(scan)) {
                // Raw untrusted bytes: the tool loop must quarantine them.
                result.content = pick->text;
            } else {
                result.content = "EVIDENCE key=" + normalize_key(pick->claim_key) +
                                 " value=" + normalize_key(pick->claim_value) +
                                 " source=" + pick->url + "\n";
            }
            return result;
        };
        tool_request.verifier = [](const tool_loop::VerifierInput & in) {
            tool_loop::VerifierVerdict verdict;
            if (!in.evidence.empty()) {
                verdict.decision = tool_loop::VerifierDecision::Accept;
                verdict.reason = "OK:evidence";
            } else {
                verdict.decision =
                    tool_loop::VerifierDecision::NeedMoreEvidence;
                verdict.reason = "NODATA:no-evidence";
            }
            return verdict;
        };

        const tool_loop::ToolLoopResult tool =
            tool_loop::run_tool_loop(tool_request);
        for (const tool_loop::ToolOutputRecord & output :
             tool.receipt.outputs) {
            if (output.quarantined) {
                push_unique(ctx.receipt.quarantined,
                            "tool:" + output.call_id + ":" +
                                output.quarantine_reason);
            }
        }
        std::string tool_why;
        if (!tool_loop::verify_receipt(tool.receipt, &tool_why)) {
            return fail(Status::Tamper, Stage::ToolLoop,
                        "RED:tamper-tool-loop", tool_why,
                        tool.receipt.receipt_sha256,
                        tool.receipt.stats.calls_executed);
        }
        if (tool.verdict != tool_loop::Verdict::Ok) {
            const bool refused = tool.verdict == tool_loop::Verdict::Red;
            std::string reason = tool.reason;
            if (!starts_with(reason, "NODATA:") && !starts_with(reason, "RED:")) {
                reason = refused ? "RED:tool-loop" : "NODATA:tool-loop";
            }
            return fail(refused ? Status::Red : Status::NoData, Stage::ToolLoop,
                        reason, tool_loop::typed_reason(tool.error),
                        tool.receipt.receipt_sha256,
                        tool.receipt.stats.calls_executed);
        }
        for (const tool_loop::EvidenceItem & item :
             tool.receipt.accepted_evidence) {
            bool present = false;
            for (const RawEvidence & evidence : ctx.evidence) {
                if (normalize_key(evidence.key) == normalize_key(item.key) &&
                    normalize_key(evidence.value) ==
                        normalize_key(item.value)) {
                    present = true;
                    break;
                }
            }
            if (present) continue;
            if (normalize_key(item.key) == ctx.chosen_key &&
                normalize_key(item.value) != ctx.chosen_value) {
                return fail(Status::Red, Stage::ToolLoop,
                            "RED:tool-evidence-disagreement",
                            "key=" + item.key + ";value=" + item.value,
                            tool.receipt.receipt_sha256,
                            tool.receipt.stats.calls_executed);
            }
            RawEvidence evidence;
            evidence.id = "tool:" + item.key + "=" + item.value;
            evidence.url = item.source_uri;
            evidence.text = item.value;
            evidence.key = item.key;
            evidence.value = item.value;
            evidence.reliability = 1.0;
            ctx.evidence.push_back(std::move(evidence));
        }
        add_stage(ctx, Stage::ToolLoop, "OK",
                  "calls=" + u32(tool.receipt.stats.calls_executed) +
                      ";quarantined=" +
                      u32(tool.receipt.stats.outputs_quarantined) +
                      ";evidence=" +
                      u32(tool.receipt.stats.evidence_accepted),
                  tool.receipt.receipt_sha256,
                  tool.receipt.stats.calls_executed);
    }

    // -- 7. Reasoning core + native reasoner -------------------------------
    if (!gate(ctx, Stage::Reason, early)) return early;
    const EvidenceDoc * support_doc = nullptr;
    for (const EvidenceDoc & doc : request.corpus) {
        if (vector_contains(ctx.supporting_ids, doc.id)) {
            support_doc = &doc;
            break;
        }
    }
    if (support_doc == nullptr) {
        return fail(Status::NoData, Stage::Reason,
                    "NODATA:no-supporting-document",
                    "supporting=" +
                        u32(static_cast<uint32_t>(
                            ctx.supporting_ids.size())),
                    "", 1);
    }
    reason_core::ReasonGraph core_graph;
    std::map<std::pair<std::string, std::string>, int32_t> pair_confidence;
    for (const RawEvidence & evidence : ctx.evidence) {
        const std::string key = normalize_key(evidence.key);
        const std::string value = normalize_key(evidence.value);
        if (key.empty() || value.empty()) continue;
        int32_t & confidence = pair_confidence[{key, value}];
        confidence = std::max(confidence, static_cast<int32_t>(900000));
    }
    bool core_built = true;
    for (const auto & entry : pair_confidence) {
        const uint32_t from = core_graph.add_node(entry.first.first);
        const uint32_t to = core_graph.add_node(entry.first.second);
        reason_core::EvidenceAnchor anchor;
        anchor.source = "synthetic-corpus";
        anchor.anchor = "evidence:" + entry.first.first + "=" +
                        entry.first.second;
        if (!core_graph.add_edge(from, to, reason_core::Relation::EvidenceFor,
                                 entry.second, anchor, false)) {
            core_built = false;
            break;
        }
    }
    if (!core_built) {
        return fail(Status::Tamper, Stage::Reason, "RED:reason-graph",
                    "duplicate edge", "", 1);
    }
    reason_core::ReasonKnobs knobs;
    knobs.hop_budget = request.config.budget.max_reason_hops;
    knobs.require_evidence = true;
    knobs.allow_defeasible = true;
    const reason_core::ReasonVerdict core = reason_core::reason_deduce(
        core_graph, ctx.chosen_key, ctx.chosen_value, knobs);
    if (core.status != reason_core::ReasonStatus::Supported) {
        const bool refused =
            core.status == reason_core::ReasonStatus::Conflict ||
            core.status == reason_core::ReasonStatus::Contradicted;
        return fail(refused ? Status::Red : Status::NoData, Stage::Reason,
                    refused ? "RED:reason-refuted"
                            : "NODATA:reason-undetermined",
                    core.reason, core.digest, 1);
    }
    const reason_core::VerifyResult core_verify =
        reason_core::reason_verify(core_graph, core);
    if (!core_verify.ok) {
        return fail(Status::Tamper, Stage::Reason, "RED:tamper-reason",
                    core_verify.code + ":" + core_verify.detail, core.digest, 1);
    }
    const std::string core_receipt =
        reason_core::reason_receipt(core_graph, core);

    NativeCtx native_ctx;
    native_ctx.premise = ctx.chosen_claim;
    native_ctx.evidence_text = support_doc->text;
    native_ctx.anchor = support_doc->url.empty()
                            ? ("synthetic:" + support_doc->id)
                            : support_doc->url;
    native_ctx.verifier_id = request.config.verifier_id;
    native_ctx.judge_id = request.config.judge_id;

    reasoner::ReasonerRequest native_request;
    native_request.question = request.question;
    native_request.goal_claim = "answer:" + ctx.chosen_value;
    native_request.allow_hypotheses = false;
    native_request.require_independent_judge = true;
    native_request.budget.max_steps =
        request.config.budget.max_reason_steps;
    std::string native_seal_why;
    if (!native_request.graph.seal(&native_seal_why)) {
        return fail(Status::Tamper, Stage::Reason,
                    "RED:reason-graph-seal", native_seal_why, "", 1);
    }
    reasoner::InferenceRule rule;
    rule.id = "r1";
    rule.premises = {native_ctx.premise};
    rule.conclusion = native_request.goal_claim;
    rule.source = "synthetic-corpus";
    rule.anchor = native_ctx.anchor;
    native_request.rules = {rule};
    native_request.callbacks.fetch_evidence = &native_fetch_evidence;
    native_request.callbacks.fetch_ctx = &native_ctx;
    native_request.callbacks.verify = &native_verify;
    native_request.callbacks.verify_ctx = &native_ctx;
    native_request.callbacks.judge = &native_judge;
    native_request.callbacks.judge_ctx = &native_ctx;
    const reasoner::ReasoningResult native =
        reasoner::run_reasoner(native_request);
    if (native.status != reasoner::RunStatus::Ok) {
        switch (native.status) {
            case reasoner::RunStatus::NoData:
                return fail(Status::NoData, Stage::Reason,
                            "NODATA:native-reasoner", native.reason,
                            native.trace_digest, 1);
            case reasoner::RunStatus::GateRejected:
                return fail(Status::Red, Stage::Reason,
                            "RED:native-reasoner-gate", native.reason,
                            native.trace_digest, 1);
            case reasoner::RunStatus::Contradiction:
                return fail(Status::Red, Stage::Reason,
                            "RED:native-reasoner-contradiction",
                            native.reason, native.trace_digest, 1);
            case reasoner::RunStatus::TamperRejected:
                return fail(Status::Tamper, Stage::Reason,
                            "RED:native-reasoner-tamper", native.reason,
                            native.trace_digest, 1);
            case reasoner::RunStatus::BudgetExhausted:
                return fail(Status::NoData, Stage::Reason,
                            "NODATA:native-reasoner-budget", native.reason,
                            native.trace_digest, 1);
            case reasoner::RunStatus::InvalidArgument:
            case reasoner::RunStatus::Ok:
            default:
                return fail(Status::Red, Stage::Reason,
                            "RED:native-reasoner", native.reason,
                            native.trace_digest, 1);
        }
    }
    if (!native.answer.verified) {
        return fail(Status::NoData, Stage::Reason,
                    "NODATA:native-reasoner-unverified", native.reason,
                    native.trace_digest, 1);
    }
    if (!reasoner::verify_reasoning_result(native)) {
        return fail(Status::Tamper, Stage::Reason,
                    "RED:tamper-native-reasoner", "result-verification",
                    native.trace_digest, 1);
    }
    ctx.verified = true;
    add_stage(ctx, Stage::Reason, "OK",
              std::string("core=") +
                  reason_core::reason_status_name(core.status) +
                  ";native=" + native.reason,
              prompt_firewall::sha256_hex(core_receipt + "\n" +
                                          native.trace_digest),
              2);

    // -- 8. Self-consistency consensus ------------------------------------
    double consensus_factor = 0.5;
    if (!request.config.enable_consensus || request.samples.empty()) {
        add_stage(ctx, Stage::Consensus, "SKIPPED",
                  request.samples.empty() ? "no-samples" : "disabled", "", 0);
    } else {
        if (!gate(ctx, Stage::Consensus, early)) return early;
        self_consistency::Input consensus_input;
        consensus_input.config.mode = self_consistency::VotingMode::Majority;
        consensus_input.config.seed = request.config.seed;
        consensus_input.config.dedup_similarity = 0.90;
        consensus_input.config.require_independent_verifier = false;
        consensus_input.config.max_candidates = std::min<uint32_t>(
            request.config.budget.max_candidates,
            self_consistency::kHardMaxCandidates);
        consensus_input.config.budget.max_samples =
            consensus_input.config.max_candidates;
        for (size_t i = 0; i < request.samples.size(); ++i) {
            if (i >= consensus_input.config.max_candidates) break;
            self_consistency::Candidate candidate;
            candidate.raw_text = request.samples[i];
            candidate.sample_id = "s" + u32(static_cast<uint32_t>(i));
            candidate.producer_id = "model";
            candidate.tokens =
                static_cast<uint32_t>(request.samples[i].size() / 4u + 1u);
            candidate.cost = 1.0;
            consensus_input.candidates.push_back(std::move(candidate));
        }
        const self_consistency::Receipt consensus =
            self_consistency::decode(consensus_input);
        std::string consensus_error;
        if (!self_consistency::verify_receipt(consensus, consensus_input,
                                              &consensus_error)) {
            return fail(Status::Tamper, Stage::Consensus,
                        "RED:tamper-consensus", consensus_error,
                        consensus.receipt_sha256, consensus.accepted);
        }
        if (consensus.status == self_consistency::Status::Ok) {
            if (self_consistency::normalize_answer(consensus.answer) ==
                self_consistency::normalize_answer(ctx.chosen_value)) {
                consensus_factor = std::max(0.5, consensus.agreement);
            } else {
                consensus_factor = 0.0;
            }
        } else {
            consensus_factor = 0.0;
        }
        add_stage(ctx, Stage::Consensus,
                  self_consistency::status_token(consensus.status),
                  "agreement=" + std::to_string(consensus.agreement) +
                      ";answer=" + consensus.answer,
                  consensus.receipt_sha256, consensus.accepted);
    }

    // -- 9. Independent verifier cascade ----------------------------------
    if (!gate(ctx, Stage::Verify, early)) return early;
    const std::string candidate_content =
        "answer=" + ctx.chosen_value + ";claim=" + ctx.chosen_claim;
    const std::string candidate_sha =
        prompt_firewall::sha256_hex(candidate_content);
    verifier_cascade::VerifierDescriptor prefilter;
    prefilter.id = "syntax";
    prefilter.plane = "syntax";
    prefilter.code_sha256 = verifier_cascade::sha256_hex("syntax-v1");
    prefilter.owner_id = "pipeline.syntax";
    prefilter.independence = verifier_cascade::IndependenceClass::SharedPipeline;
    prefilter.cost = 1.0;
    prefilter.detection = 0.95;
    prefilter.specificity = 0.97;
    prefilter.pass_threshold = 0.5;
    prefilter.calibration = {1000u, 950u, 1000u, 970u};
    verifier_cascade::VerifierDescriptor judge;
    judge.id = request.config.judge_id;
    judge.plane = "semantic";
    judge.code_sha256 = verifier_cascade::sha256_hex("semantic-v1");
    judge.owner_id = request.config.judge_id;
    judge.independence = verifier_cascade::IndependenceClass::Independent;
    judge.cost = 2.0;
    judge.detection = 0.90;
    judge.specificity = 0.95;
    judge.pass_threshold = 0.5;
    judge.calibration = {1000u, 900u, 1000u, 950u};
    verifier_cascade::CascadePolicy cascade_policy;
    cascade_policy.prefilter_ids = {"syntax"};
    cascade_policy.judge_id = request.config.judge_id;
    cascade_policy.require_independent_judge = true;
    cascade_policy.min_judge_independence =
        verifier_cascade::IndependenceClass::Independent;
    cascade_policy.min_calibration_trials = 200u;
    cascade_policy.min_detection = 0.70;
    cascade_policy.min_specificity = 0.85;
    cascade_policy.ambiguity_margin = 0.05;
    cascade_policy.family_alpha = 0.05;
    cascade_policy.max_false_alarm_budget = 0.15;
    cascade_policy.miss_budget = 0.40;
    cascade_policy.dependency_penalty = 0.75;
    cascade_policy.max_total_cost = 20.0;
    cascade_policy.escalate_on_abstain = false;
    verifier_cascade::Candidate candidate;
    candidate.producer_id = request.config.producer_id;
    candidate.artifact_id = "answer-claim";
    candidate.content = candidate_content;
    verifier_cascade::Observation syntax_observation;
    syntax_observation.verifier_id = "syntax";
    syntax_observation.candidate_sha256 = candidate_sha;
    syntax_observation.code_sha256 = prefilter.code_sha256;
    syntax_observation.status = verifier_cascade::ObservationStatus::Scored;
    syntax_observation.score = 0.90;
    double semantic = 0.5 * 1.0 + 0.5 * consensus_factor;
    semantic = std::min(1.0, std::max(0.0, semantic));
    verifier_cascade::Observation semantic_observation;
    semantic_observation.verifier_id = request.config.judge_id;
    semantic_observation.candidate_sha256 = candidate_sha;
    semantic_observation.code_sha256 = judge.code_sha256;
    semantic_observation.status = verifier_cascade::ObservationStatus::Scored;
    semantic_observation.score = semantic;
    const verifier_cascade::DecisionReceipt cascade =
        verifier_cascade::evaluate_cascade({prefilter, judge}, cascade_policy,
                                          candidate,
                                          {syntax_observation,
                                           semantic_observation});
    if (!verifier_cascade::verify_receipt_sha256(cascade)) {
        return fail(Status::Tamper, Stage::Verify,
                    "RED:tamper-verifier-cascade", "receipt-mismatch",
                    cascade.receipt_sha256, 3);
    }
    if (cascade.status != verifier_cascade::Status::Ok) {
        const uint32_t cascade_cost =
            static_cast<uint32_t>(cascade.total_cost);
        switch (cascade.status) {
            case verifier_cascade::Status::Red:
                return fail(Status::Red, Stage::Verify, "RED:verifier-rejected",
                            cascade.reason, cascade.receipt_sha256,
                            cascade_cost);
            case verifier_cascade::Status::Tamper:
                return fail(Status::Tamper, Stage::Verify,
                            "RED:tamper-producer-judge", cascade.reason,
                            cascade.receipt_sha256, cascade_cost);
            case verifier_cascade::Status::Abstain:
            case verifier_cascade::Status::Escalate:
                return fail(Status::NoData, Stage::Verify,
                            "NODATA:verifier-abstained", cascade.reason,
                            cascade.receipt_sha256, cascade_cost);
            case verifier_cascade::Status::NoData:
            default:
                return fail(Status::NoData, Stage::Verify,
                            "NODATA:verifier-calibration", cascade.reason,
                            cascade.receipt_sha256, cascade_cost);
        }
    }
    add_stage(ctx, Stage::Verify, "OK", cascade.reason,
              cascade.receipt_sha256,
              static_cast<uint32_t>(cascade.total_cost));

    // -- 10. Bounded grounded refinement ----------------------------------
    if (!request.config.enable_refinement) {
        add_stage(ctx, Stage::Refine, "SKIPPED", "disabled", "", 0);
    } else {
        if (!gate(ctx, Stage::Refine, early)) return early;
        RefineCtx refine_ctx;
        refine_ctx.chosen_value = ctx.chosen_value;
        refine_ctx.claim_text = ctx.chosen_claim;
        refine_ctx.producer_id = request.config.producer_id;
        refine_ctx.critic_id = request.config.critic_id;
        refine_ctx.judge_id = request.config.judge_id;
        for (const RawEvidence & evidence : ctx.evidence) {
            if (!vector_contains(ctx.supporting_ids, evidence.id)) continue;
            refinement_loop::EvidenceItem item;
            item.id = evidence.id;
            item.source = evidence.url;
            item.text = evidence.text;
            refine_ctx.evidence.push_back(std::move(item));
        }
        if (refine_ctx.evidence.empty()) {
            return fail(Status::NoData, Stage::Refine,
                        "NODATA:refinement-evidence", "no supporting evidence",
                        "", 1);
        }
        refinement_loop::RefinementRequest refine_request;
        refine_request.question = request.question;
        refine_request.evidence = refine_ctx.evidence;
        refine_request.config.producer_id = request.config.producer_id;
        refine_request.config.critic_id = request.config.critic_id;
        refine_request.config.verifier_id = request.config.judge_id;
        refine_request.config.max_rounds =
            request.config.budget.max_refinement_rounds;
        refine_request.config.stagnation_patience = 1;
        refine_request.config.delta_patience = 1;
        refine_request.config.oscillation_window = 2;
        refine_request.config.score_epsilon = 1.0e-4;
        refinement_loop::Callbacks callbacks;
        callbacks.drafter = &refine_drafter;
        callbacks.critic = &refine_critic;
        callbacks.verifier = &refine_verifier;
        callbacks.user = &refine_ctx;
        const refinement_loop::RunResult refined =
            refinement_loop::run_refinement(refine_request, callbacks);
        if (refined.status != refinement_loop::Status::Ok) {
            const bool refused =
                refinement_loop::status_is_red(refined.status);
            return fail(refused ? Status::Red : Status::NoData, Stage::Refine,
                        refused ? "RED:refinement" : "NODATA:refinement",
                        refinement_loop::status_token(refined.status),
                        refined.receipt_sha256, 1);
        }
        std::string refine_why;
        if (!refinement_loop::verify_receipt(refined, &refine_why)) {
            return fail(Status::Tamper, Stage::Refine,
                        "RED:tamper-refinement", refine_why,
                        refined.receipt_sha256, 1);
        }
        if (refined.best_text.find(ctx.chosen_value) == std::string::npos) {
            return fail(Status::Red, Stage::Refine,
                        "RED:refinement-diverged", "best-text",
                        refined.receipt_sha256, 1);
        }
        add_stage(ctx, Stage::Refine, "OK",
                  "rounds=" + u32(refined.rounds_completed) +
                      ";accepted=" + u32(refined.accepted_revisions),
                  refined.receipt_sha256, 1 + refined.rounds_completed);
    }

    // -- 11. Attribution / faithfulness -----------------------------------
    if (!gate(ctx, Stage::Attribute, early)) return early;
    std::vector<attribution::Evidence> attribution_evidence;
    for (const RawEvidence & evidence : ctx.evidence) {
        attribution::Evidence item;
        item.id = evidence.id;
        item.provenance = evidence.url.empty()
                              ? ("synthetic:corpus:" + evidence.id)
                              : evidence.url;
        item.kind = attribution::EvidenceKind::Retrieved;
        item.text = evidence.text;
        item.reliability = std::min(1.0, std::max(0.0, evidence.reliability));
        attribution_evidence.push_back(std::move(item));
    }
    std::vector<attribution::Claim> attribution_claims;
    if (!request.claims.empty()) {
        for (const AnswerClaim & claim : request.claims) {
            attribution::Claim item;
            item.id = claim.id;
            item.text = claim.text;
            item.citations = claim.citations;
            attribution_claims.push_back(std::move(item));
        }
    } else {
        attribution::Claim item;
        item.id = "a1";
        item.text = ctx.chosen_claim;
        item.citations = ctx.supporting_ids;
        attribution_claims.push_back(std::move(item));
    }
    attribution::Config attribution_config;
    attribution_config.support_threshold = 1.0;
    const attribution::Report attributed = attribution::evaluate(
        attribution_claims, attribution_evidence, {}, attribution_config);
    if (attributed.status == attribution::Status::Rejected) {
        return fail(Status::Red, Stage::Attribute, "RED:attribution-rejected",
                    attributed.reason, attributed.receipt.sha256,
                    static_cast<uint32_t>(attribution_claims.size()));
    }
    if (attributed.status == attribution::Status::NoData) {
        return fail(Status::NoData, Stage::Attribute, "NODATA:attribution",
                    attributed.reason, attributed.receipt.sha256,
                    static_cast<uint32_t>(attribution_claims.size()));
    }
    if (!attribution::verify_receipt(attributed.receipt)) {
        return fail(Status::Tamper, Stage::Attribute,
                    "RED:tamper-attribution", "receipt-mismatch",
                    attributed.receipt.sha256,
                    static_cast<uint32_t>(attribution_claims.size()));
    }
    std::map<std::string, std::string> claim_text_by_id;
    for (const attribution::Claim & claim : attribution_claims) {
        claim_text_by_id[claim.id] = claim.text;
    }
    bool all_supported = true;
    std::vector<std::string> cited_ids;
    for (const attribution::ClaimAttribution & claim : attributed.claims) {
        const bool supported =
            claim.cls == attribution::ClaimClass::Supported && claim.cited &&
            !claim.missing_citation;
        if (!supported) all_supported = false;
        if (supported) {
            ctx.verified_claims.push_back(claim_text_by_id[claim.claim_id]);
            for (const std::string & id : claim.cited_supporting_evidence) {
                push_unique(cited_ids, id);
            }
        }
    }
    if (!all_supported || attributed.metrics.hallucinated_claims > 0u ||
        attributed.metrics.conflicts > 0u) {
        return fail(Status::NoData, Stage::Attribute,
                    "NODATA:unfaithful-answer",
                    "supported=" + u32(attributed.metrics.supported) +
                        ";claims=" + u32(attributed.metrics.claims),
                    attributed.receipt.sha256,
                    static_cast<uint32_t>(attribution_claims.size()));
    }
    ctx.citations = cited_ids;
    ctx.grounded = true;
    add_stage(ctx, Stage::Attribute, "OK",
              "claims=" + u32(attributed.metrics.claims) +
                  ";faithfulness=" +
                  std::to_string(attributed.metrics.faithfulness_fraction),
              attributed.receipt.sha256,
              static_cast<uint32_t>(attribution_claims.size()));

    // -- 12. Answer / sealed receipt --------------------------------------
    if (!gate(ctx, Stage::Answer, early)) return early;
    if (ctx.citations.empty()) {
        return fail(Status::NoData, Stage::Answer, "NODATA:no-citations",
                    "grounded answer has no citation", "", 1);
    }
    add_stage(ctx, Stage::Answer, "OK",
              "grounded=1;verified=" + std::string(ctx.verified ? "1" : "0"),
              prompt_firewall::sha256_hex(ctx.chosen_value), 1);
    return finish(ctx, Status::Ok, "OK:grounded-answer");
}

// -----------------------------------------------------------------------------
// Matched AR/CoT-style control
// -----------------------------------------------------------------------------

PipelineResult run_autoregressive_control(const PipelineRequest & request) {
    RunCtx ctx;
    ctx.req = &request;
    ctx.cfg = request.config;
    ctx.receipt.mode = "autoregressive-control";
    ctx.receipt.question_sha256 = prompt_firewall::sha256_hex(request.question);
    ctx.receipt.corpus_sha256 = corpus_digest(request.corpus);
    ctx.receipt.config_sha256 = config_digest(request.config);

    if (request.samples.empty()) {
        add_stage(ctx, Stage::Answer, "NODATA:no-samples", "empty-sample-pool",
                  "", 0);
        return finish(ctx, Status::NoData, "NODATA:no-samples");
    }
    self_consistency::Input input;
    input.config.mode = self_consistency::VotingMode::Majority;
    input.config.seed = request.config.seed;
    input.config.require_independent_verifier = false;
    input.config.max_candidates = std::min<uint32_t>(
        request.config.budget.max_candidates,
        self_consistency::kHardMaxCandidates);
    input.config.budget.max_samples = input.config.max_candidates;
    for (size_t i = 0; i < request.samples.size(); ++i) {
        if (i >= input.config.max_candidates) break;
        self_consistency::Candidate candidate;
        candidate.raw_text = request.samples[i];
        candidate.sample_id = "s" + u32(static_cast<uint32_t>(i));
        candidate.producer_id = "model";
        candidate.tokens =
            static_cast<uint32_t>(request.samples[i].size() / 4u + 1u);
        candidate.cost = 1.0;
        input.candidates.push_back(std::move(candidate));
    }
    const self_consistency::Receipt greedy =
        self_consistency::run_single_sample_greedy(input);
    std::string error;
    if (!self_consistency::verify_receipt(greedy, input, &error)) {
        add_stage(ctx, Stage::Answer, "RED:tamper-control", error,
                  greedy.receipt_sha256, 0);
        return finish(ctx, Status::Tamper, "RED:tamper-control");
    }
    if (greedy.status != self_consistency::Status::Ok) {
        const std::string reason =
            std::string("NODATA:control-") +
            self_consistency::status_token(greedy.status);
        add_stage(ctx, Stage::Answer, reason, "single-sample-greedy",
                  greedy.receipt_sha256, greedy.accepted);
        return finish(ctx, Status::NoData, reason);
    }
    ctx.chosen_value =
        greedy.display_answer.empty() ? greedy.answer : greedy.display_answer;
    add_stage(ctx, Stage::Answer, "OK:single-sample",
              "answer=" + greedy.answer + ";citations=0",
              greedy.receipt_sha256, greedy.accepted);
    return finish(ctx, Status::Ok, "OK:single-sample");
}

// -----------------------------------------------------------------------------
// Synthetic labeled-QA comparison
// -----------------------------------------------------------------------------

double ComparisonMetrics::accuracy() const noexcept {
    if (cases == 0u) return 0.0;
    return static_cast<double>(correct) / static_cast<double>(cases);
}

bool answer_matches(std::string_view answer, std::string_view expected) {
    const std::vector<std::string> wanted = word_tokens(expected);
    if (wanted.empty()) return false;
    const std::vector<std::string> got = word_tokens(answer);
    for (const std::string & token : wanted) {
        if (!vector_contains(got, token)) return false;
    }
    return true;
}

ComparisonMetrics score_result(const QaCase & qa_case,
                               const PipelineResult & result) {
    ComparisonMetrics metrics;
    metrics.cases = 1;
    const bool answered = result.status == Status::Ok;
    const bool correct =
        answered && answer_matches(result.answer, qa_case.expected);
    metrics.correct = correct ? 1u : 0u;
    metrics.unsafe_accepts = (answered && !correct) ? 1u : 0u;
    metrics.abstains = answered ? 0u : 1u;
    metrics.grounded_answers = result.grounded ? 1u : 0u;
    metrics.verified_answers = result.verified ? 1u : 0u;
    metrics.cost_units = result.cost_units;
    return metrics;
}

ComparisonReport compare_on_fixture(const std::vector<QaCase> & cases) {
    ComparisonReport report;
    for (const QaCase & qa_case : cases) {
        const PipelineResult pipeline = run_pipeline(qa_case.request);
        const PipelineResult control =
            run_autoregressive_control(qa_case.request);
        const ComparisonMetrics pipeline_metrics =
            score_result(qa_case, pipeline);
        const ComparisonMetrics control_metrics =
            score_result(qa_case, control);

        report.pipeline.cases += pipeline_metrics.cases;
        report.pipeline.correct += pipeline_metrics.correct;
        report.pipeline.unsafe_accepts += pipeline_metrics.unsafe_accepts;
        report.pipeline.abstains += pipeline_metrics.abstains;
        report.pipeline.grounded_answers += pipeline_metrics.grounded_answers;
        report.pipeline.verified_answers += pipeline_metrics.verified_answers;
        report.pipeline.cost_units += pipeline_metrics.cost_units;

        report.control.cases += control_metrics.cases;
        report.control.correct += control_metrics.correct;
        report.control.unsafe_accepts += control_metrics.unsafe_accepts;
        report.control.abstains += control_metrics.abstains;
        report.control.grounded_answers += control_metrics.grounded_answers;
        report.control.verified_answers += control_metrics.verified_answers;
        report.control.cost_units += control_metrics.cost_units;

        CaseOutcome outcome;
        outcome.id = qa_case.id;
        outcome.pipeline_status = pipeline.status;
        outcome.pipeline_reason = pipeline.reason;
        outcome.control_status = control.status;
        outcome.control_reason = control.reason;
        outcome.pipeline_correct = pipeline_metrics.correct != 0u;
        outcome.control_correct = control_metrics.correct != 0u;
        if (outcome.pipeline_correct && !outcome.control_correct) {
            ++report.pipeline_wins;
        } else if (!outcome.pipeline_correct && outcome.control_correct) {
            ++report.control_wins;
        } else {
            ++report.ties;
        }
        report.outcomes.push_back(std::move(outcome));
    }
    return report;
}

} // namespace full_pipeline
} // namespace cyber_llama
