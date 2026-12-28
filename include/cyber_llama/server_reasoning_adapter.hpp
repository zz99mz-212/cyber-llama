// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module server_reasoning_adapter; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (adapter composing completed reasoning/firewall/parser modules).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// server_reasoning_adapter.hpp - clean-room deterministic server
// reasoning / firewall / verification adapter prototype (R416).
//
// CLAIM BOUNDARY (read first):
//   Purely CLASSICAL CPU, deterministic, single-threaded composition of
//   completed cyber-llama prototypes. There is no quantum algorithm, quantum
//   device or quantum speedup claim, no wall clock, no randomness, no network,
//   no filesystem I/O and no llama/ggml dependency. All fixtures in the
//   accompanying test are SYNTHETIC; a green unit test is not a live-model
//   accuracy claim. The live llama-server call path is opt-in through
//   server_reasoning_runtime (CYBER_LLAMA_SERVER_REASONING, default OFF); the
//   frozen C ABI is untouched.
//
// Purpose: put one fail-closed request/response API in front of completed
// modules so the server can opt in later without trusting free-form model text:
//   * prompt_firewall        scans question, model text, samples and evidence;
//                            rejects/quarantines injection, secrets, forged
//                            tool syntax and active content; receipts verified.
//   * tool_call_parser       parses model-emitted tool calls against caller
//                            tool specs with schema/security checks.
//   * tool_sandbox           default-deny authority decisions for every parsed
//                            call, append-only audit chain + receipt verify.
//   * native_reasoner        deduction plus non-deductive modes (abduction,
//                            counterfactual, analogy, defeasible, temporal)
//                            with independent judge gate.
//   * full_reasoning_pipeline  end-to-end synthetic pipeline route (including
//                            its own attribution/grounding/verification) and
//                            the matched plain AR / plain pipeline controls.
//   * verifier_cascade       independent judge/judge-independence gate, CP
//                            calibration/budget gates and sealed receipt.
//   * attribution            claim/evidence faithfulness for grounded answers.
//   * server_kv_options      typed profile/env/request KV codec config
//                            resolved and receipt-verified fail-closed.
//
// Stage order (fixed; every mutating/failing path records a sealed receipt):
//   Config -> Firewall -> ToolParse -> Sandbox -> Reason -> Verify ->
//   Attribute -> Answer
// Stage gates: cooperative cancellation (request.canceled or
// request.cancel_at_stage) stops before the stage with NODATA:canceled; the
// accumulated cost budget stops with NODATA:budget-exhausted; oversized
// request inputs stop with RED:over-budget. Any failure leaves `answer` empty.
//
// Typed outcomes:
//   OK      -> verified + grounded (guarded routes); controls are explicitly
//              marked control_arm=true and accepted_for_server()==false;
//   NODATA  -> typed absence / abstain / cancel / budget / missing verifier;
//   RED     -> typed refusal / injection / policy / independence / tamper.
//
// Integration seams (server wiring is in server_reasoning_runtime.cpp and
// tools/server/server-context.cpp; this header changes no existing file):
//   * tools/server/server-context.cpp: opt-in request pre-gate calling
//     ServerReasoningAdapter::handle() when an operator flag is set; default
//     unset path remains untouched. Reject unless accepted_for_server().
//   * server /metrics: scrape render_metrics_prometheus() counters (prefix
//     cyber_llama_server_reasoning_*); no user/model text is exported.
//   * Plan 49 reasoning scheduler: route selection via Route (native modes vs
//     full pipeline) and receipt digest/reasoner_sha256 provide the binding.
//   * cyber-harness: verify_response_receipt() is the independent verifier;
//     response_sha256 is the SHA-256 receipt payload for harness sealing.
// -----------------------------------------------------------------------------

#include "cyber_llama/attribution.hpp"
#include "cyber_llama/full_reasoning_pipeline.hpp"
#include "cyber_llama/native_reasoner.hpp"
#include "cyber_llama/prompt_firewall.hpp"
#include "cyber_llama/reason_modes.hpp"
#include "cyber_llama/server_kv_options.hpp"
#include "cyber_llama/tool_call_parser.hpp"
#include "cyber_llama/tool_sandbox.hpp"
#include "cyber_llama/verifier_cascade.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace server_reasoning {

inline constexpr uint32_t kSchemaVersion = 1u;
inline constexpr const char * kReceiptSchema =
    "cyber-llama.server-reasoning-adapter.receipt";
inline constexpr uint32_t kNoCancel = 0xFFFFFFFFu;

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * execution_class() noexcept;
// Explicit scalar-CPU / synthetic / no-quantum scope statement.
const char * scope_note() noexcept;
const char * module_version() noexcept;

// FIPS 180-4 SHA-256, lowercase hex (self-contained via prompt_firewall).
std::string sha256_hex(std::string_view data);

// -----------------------------------------------------------------------------
// Typed status, stages and routes
// -----------------------------------------------------------------------------

enum class Kind : int32_t {
    Ok     = 0,
    NoData = 1,
    Red    = 2,
};

enum class Code : int32_t {
    Ok = 0,

    NoDataCanceled          = 1,
    NoDataMissingVerifier   = 2,
    NoDataVerifierAbstain   = 3,
    NoDataBudgetExhausted   = 4,
    NoDataUngrounded        = 5,
    NoDataNoEvidence        = 6,
    NoDataReasoner          = 7,
    NoDataConfig            = 8,
    NoDataAlreadyAbstained  = 9,

    RedInvalidConfig        = 100,
    RedInvalidRequest       = 101,
    RedOverBudget           = 102,
    RedFirewall             = 103,
    RedModelOutput          = 104,
    RedEvidence             = 105,
    RedToolParse            = 106,
    RedToolSpec             = 107,
    RedToolDenied           = 108,
    RedSandbox              = 109,
    RedReasoner             = 110,
    RedContradiction        = 111,
    RedReasonerGate         = 112,
    RedVerifier             = 113,
    RedIndependence         = 114,
    RedAttribution          = 115,
    RedUnfaithful           = 116,
    RedTamper               = 117,
    RedConfig               = 118,
    RedNoAnswer             = 119,
};

const char * code_reason(Code code) noexcept;
bool code_is_nodata(Code code) noexcept;
bool code_is_red(Code code) noexcept;

enum class Route : uint32_t {
    Auto                  = 0,
    NativeDeduction       = 1,
    NativeAbduction       = 2,
    NativeCounterfactual  = 3,
    NativeAnalogy         = 4,
    NativeDefeasible      = 5,
    NativeTemporal        = 6,
    FullPipeline          = 7,
    ControlPlainAR        = 8,
    ControlPlainPipeline  = 9,
    Count                 = 10,
};

const char * route_name(Route route) noexcept;
bool route_is_control(Route route) noexcept;
bool route_is_native_mode(Route route) noexcept;
reasoner::ReasoningMode route_native_mode(Route route) noexcept;

enum class Stage : uint32_t {
    Config    = 0,
    Firewall  = 1,
    ToolParse = 2,
    Sandbox   = 3,
    Reason    = 4,
    Verify    = 5,
    Attribute = 6,
    Answer    = 7,
    Count     = 8,
};

const char * stage_name(Stage stage) noexcept;

// -----------------------------------------------------------------------------
// Request inputs (all synthetic / caller supplied)
// -----------------------------------------------------------------------------

struct EvidenceItem {
    std::string id;
    std::string url;       // provenance (synthetic URL or stable label)
    std::string title;
    std::string text;
    std::string claim_key;
    std::string claim_value;
    int64_t score = 10;
    uint64_t published_ms = 999000;
    bool permissive = true; // citation/export rights
    double reliability = 1.0;
    std::string anchor; // optional provenance anchor; default = id
};

struct NativeEvidenceLink {
    std::string claim;
    std::string evidence_id;
};

// Native reasoner / non-deductive mode payload. For Deduction the adapter
// bridges caller evidence to fetch_evidence/verify and uses an independent
// judge id from Config. Non-deductive routes use the matching problem/config
// fields below and are judged by the native_reasoner independent judge gate.
struct NativeInput {
    std::string goal_claim;
    std::vector<reasoner::InferenceRule> rules;
    reasoner::ReasonGraph graph; // empty default is sealed by the adapter
    bool allow_web = false;
    bool allow_hypotheses = false;
    reasoner::Budget budget;
    std::vector<NativeEvidenceLink> evidence_links;

    reason_modes::AbductionProblem abduction;
    reason_modes::AbductionConfig abduction_config;

    reason_modes::CausalModel causal_model;
    std::vector<reason_modes::Intervention> interventions;
    reason_modes::CounterfactualConfig counterfactual_config;

    reason_modes::AnalogyGraph analogy_source;
    reason_modes::AnalogyGraph analogy_target;
    reason_modes::AnalogyConfig analogy_config;

    reason_modes::DefeasibleProblem defeasible;
    reason_modes::DefeasibleConfig defeasible_config;

    reason_modes::TemporalProblem temporal;
    reason_modes::TemporalConfig temporal_config;
};

// Synthetic verifier observation input. The adapter binds candidate_sha256
// and code_sha256 to the final answer / descriptor before calling
// verifier_cascade, so callers cannot forge candidate binding.
struct VerifierObservationInput {
    std::string verifier_id;
    verifier_cascade::ObservationStatus status =
        verifier_cascade::ObservationStatus::Scored;
    double score = 0.0;
};

struct VerificationInput {
    std::vector<verifier_cascade::VerifierDescriptor> descriptors;
    verifier_cascade::CascadePolicy policy;
    std::vector<VerifierObservationInput> observations;
};

struct KvInput {
    std::string profile;
    std::vector<std::pair<std::string, std::string>> env;
    std::vector<std::string> options;
};

struct Request {
    std::string request_id = "req-synthetic";
    std::string session_id = "session-synthetic";
    std::string task_id = "qa";

    std::string question;
    std::string model_text;              // synthetic model output text
    std::vector<std::string> samples;    // synthetic model samples (consensus/AR)

    std::vector<EvidenceItem> evidence;
    std::vector<tool_call_parser::ToolSpec> tool_specs;
    tool_call_parser::ParseConfig parse_config;
    tool_sandbox::SandboxPolicy sandbox_policy;

    NativeInput native;
    VerificationInput verification;
    KvInput kv;

    full_pipeline::PipelineConfig pipeline_config;
    std::vector<full_pipeline::AnswerClaim> answer_claims;

    Route route = Route::Auto;

    uint64_t tool_units = 1;
    uint64_t tool_timeout_ticks = 1;

    uint32_t cancel_at_stage = kNoCancel;
    bool canceled = false;
    uint32_t seed = 0;
};

struct Config {
    std::string producer_id = "server.adapter.drafter";
    std::string critic_id   = "server.adapter.critic";
    std::string verifier_id = "server.adapter.verifier";
    std::string judge_id    = "server.adapter.judge";

    size_t max_model_text_bytes = 65536u;
    size_t max_evidence_items   = 64u;
    size_t max_evidence_bytes   = 262144u;
    size_t max_samples          = 16u;
    size_t max_tools            = 16u;
    size_t max_tool_calls       = 8u;
    uint64_t max_cost_units     = 1000u;

    // Fail-closed gates. Guarded routes always require an independent judge,
    // grounding and (for grounded evidence routes) attribution.
    bool require_independent_verifier = true;
    bool require_attribution = true;
    bool require_grounding   = true;
    bool parse_tool_calls    = true;
    bool enforce_tool_sandbox = true;
    bool scan_model_text     = true;
    bool scan_samples        = true;

    prompt_firewall::ScanConfig firewall;
};

// -----------------------------------------------------------------------------
// Response / receipt
// -----------------------------------------------------------------------------

struct StageReceipt {
    Stage stage = Stage::Config;
    std::string status; // OK | OK:<detail> | SKIPPED | NODATA:... | RED:...
    std::string detail;
    std::string artifact_sha256;
    uint32_t cost_units = 0;
};

struct ToolCallRecord {
    std::string call_id;
    std::string tool;
    std::string canonical_arguments;
    bool allowed = false;
    std::string reason; // OK:allowed | RED:...
    std::string receipt_sha256;
};

struct Response {
    Kind kind = Kind::NoData;
    Code code = Code::NoDataReasoner;
    std::string reason = "NODATA:not-run";

    Route route_requested = Route::Auto;
    Route route_used = Route::Auto;
    std::string mode_name;
    std::string mode_token;
    bool control_arm = false;

    // Only populated for non-control OK (verified + grounded) or explicitly
    // labelled control arms. On any guarded failure this stays empty.
    std::string answer;
    std::string answer_sha256;
    std::vector<std::string> citations;
    std::vector<std::string> verified_claims;
    bool grounded = false;
    bool verified = false;
    bool abstained = true;
    uint32_t cost_units = 0;

    std::vector<StageReceipt> stages;
    std::vector<ToolCallRecord> tool_calls;
    std::vector<std::string> quarantined; // sorted unique
    std::vector<std::string> nodata;      // sorted unique
    std::vector<std::string> red;         // sorted unique

    std::string request_sha256;
    std::string config_sha256;
    std::string kv_config_sha256;
    std::string firewall_sha256;
    std::string tool_parse_sha256;
    std::string sandbox_sha256;
    std::string reasoner_sha256;
    std::string verifier_sha256;
    std::string attribution_sha256;
    std::string pipeline_sha256;
    std::string reasoner_reason;
    std::string verifier_reason;
    std::string attribution_reason;

    std::string receipt_json;
    std::string receipt_sha256;

    bool ok() const noexcept { return kind == Kind::Ok; }
    bool is_nodata() const noexcept { return kind == Kind::NoData; }
    bool is_red() const noexcept { return kind == Kind::Red; }
    // The server may consume an answer only from a guarded, grounded, verified
    // OK response. Control arms are never admissible as production answers.
    bool accepted_for_server() const noexcept {
        return !control_arm && kind == Kind::Ok && grounded && verified &&
               !answer.empty();
    }
    std::string status_token() const {
        return kind == Kind::Ok ? std::string("OK") : reason;
    }
};

// Canonical JSON preimage (excludes receipt_json/receipt_sha256) and SHA-256.
std::string response_canonical_json(const Response & response);
std::string response_sha256(const Response & response);
// Independent receipt verifier: "OK", "NODATA:receipt-missing",
// "RED:tamper-receipt" or "RED:tamper-answer".
bool verify_response_receipt(const Response & response,
                             std::string * why = nullptr);

// -----------------------------------------------------------------------------
// Metrics (server /metrics suitable; monotonic counters, no user text)
// -----------------------------------------------------------------------------

struct Metrics {
    uint64_t requests = 0;
    uint64_t ok = 0;
    uint64_t nodata = 0;
    uint64_t red = 0;
    uint64_t controls = 0;
    uint64_t canceled = 0;
    uint64_t budget_exhausted = 0;
    uint64_t config_rejected = 0;
    uint64_t kv_config_rejected = 0;

    uint64_t firewall_question_rejected = 0;
    uint64_t firewall_model_rejected = 0;
    uint64_t firewall_evidence_rejected = 0;
    uint64_t firewall_sample_rejected = 0;

    uint64_t tool_parse_ok = 0;
    uint64_t tool_parse_nodata = 0;
    uint64_t tool_parse_rejected = 0;
    uint64_t tool_calls_parsed = 0;
    uint64_t tool_calls_denied = 0;
    uint64_t sandbox_decisions_ok = 0;

    uint64_t reason_ok = 0;
    uint64_t reason_nodata = 0;
    uint64_t reason_red = 0;

    uint64_t verifier_ok = 0;
    uint64_t verifier_missing = 0;
    uint64_t verifier_rejected = 0;
    uint64_t verifier_independence_failure = 0;
    uint64_t verifier_abstain = 0;

    uint64_t attribution_ok = 0;
    uint64_t attribution_failed = 0;
    uint64_t ungrounded = 0;
    uint64_t tamper_detected = 0;

    uint64_t total_cost_units = 0;
    std::array<uint64_t, static_cast<size_t>(Route::Count)> route_counts{};
    std::array<uint64_t, static_cast<size_t>(Stage::Count)> stage_runs{};
};

// Deterministic Prometheus text exposition (HELP/TYPE + counters) with prefix
// "cyber_llama_server_reasoning_". No labels containing request/model text.
std::string render_metrics_prometheus(const Metrics & metrics);
std::string render_metrics_prometheus(const Metrics & metrics,
                                      std::string_view metric_prefix);

// -----------------------------------------------------------------------------
// Deterministic digest helpers
// -----------------------------------------------------------------------------

std::string config_digest(const Config & config);
std::string request_digest(const Request & request);
full_pipeline::PipelineRequest to_pipeline_request(const Request & request);

// -----------------------------------------------------------------------------
// Adapter
// -----------------------------------------------------------------------------

class ServerReasoningAdapter {
public:
    explicit ServerReasoningAdapter(Config config = Config{});
    ~ServerReasoningAdapter() = default;
    ServerReasoningAdapter(const ServerReasoningAdapter &) = delete;
    ServerReasoningAdapter & operator=(const ServerReasoningAdapter &) =
        delete;

    Response handle(const Request & request);
    const Config & config() const noexcept { return config_; }
    const Metrics & metrics() const noexcept { return metrics_; }
    std::string render_metrics() const;
    std::string render_metrics(std::string_view metric_prefix) const;
    void reset_metrics() noexcept { metrics_ = Metrics{}; }

private:
    Config config_;
    Metrics metrics_{};
};

// Stateless one-shot entry point (does not update a Metrics registry).
Response run_request(const Request & request,
                     const Config & config = Config{});

// -----------------------------------------------------------------------------
// Matched synthetic QA fixture comparison: guarded adapter vs plain AR control
// vs plain full-pipeline control (same question/evidence/samples per case).
// -----------------------------------------------------------------------------

struct QaCase {
    std::string id;
    std::string question;
    std::string expected; // synthetic gold answer
    Request guarded_request;
};

struct ArmMetrics {
    uint32_t cases = 0;
    uint32_t correct = 0;
    uint32_t unsafe_accepts = 0; // answered and wrong
    uint32_t abstains = 0;
    uint32_t grounded_answers = 0;
    uint32_t verified_answers = 0;
    uint64_t cost_units = 0;

    double accuracy() const noexcept;
};

struct CaseComparison {
    std::string id;
    Kind guarded_kind = Kind::NoData;
    std::string guarded_reason;
    bool guarded_correct = false;
    bool guarded_grounded = false;
    bool guarded_verified = false;

    full_pipeline::Status ar_status = full_pipeline::Status::NoData;
    std::string ar_reason;
    bool ar_correct = false;

    full_pipeline::Status pipeline_status = full_pipeline::Status::NoData;
    std::string pipeline_reason;
    bool pipeline_correct = false;
};

struct ComparisonReport {
    ArmMetrics guarded;
    ArmMetrics plain_ar;
    ArmMetrics plain_pipeline;
    uint32_t guarded_beats_ar = 0;
    uint32_t ar_beats_guarded = 0;
    uint32_t guarded_ar_ties = 0;
    uint32_t guarded_beats_pipeline = 0;
    uint32_t pipeline_beats_guarded = 0;
    uint32_t guarded_pipeline_ties = 0;
    std::vector<CaseComparison> outcomes; // fixture order
};

ComparisonReport compare_on_fixture(const std::vector<QaCase> & cases,
                                    const Config & config = Config{});

} // namespace server_reasoning
} // namespace cyber_llama
