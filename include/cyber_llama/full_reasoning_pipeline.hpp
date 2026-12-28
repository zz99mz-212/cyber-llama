// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module full_reasoning_pipeline; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// cyber-llama end-to-end deterministic reasoning + verification pipeline
// prototype (clean-room, R278).
//
// This is a composition layer over completed, self-contained prototypes. It
// is classical CPU-only C++17 control logic: no GPU, no network, no wall clock,
// no randomness, no model weights, no llama/ggml dependency. The only I/O is
// what the caller supplies in the request; every stage is a pure function of
// its input bytes.
//
// Stages (each emits a typed stage receipt):
//   1. QueryFirewall  prompt_firewall      untrusted question scan/quarantine
//   2. Plan           search_plan         query decomposition / rewrite
//   3. Retrieve       search_plan         offline synthetic evidence search
//   4. Context        context_compiler    budgeted evidence context + receipt
//   5. Sandbox        tool_sandbox        default-deny tool authority policy
//   6. ToolLoop       tool_loop           bounded tool calls, output quarantine
//   7. Reason         reason_core +       proof-carrying deduction and native
//                     native_reasoner     evidence/verifier/judge reasoning
//   8. Consensus      self_consistency    sample consensus + matched control
//   9. Verify         verifier_cascade    independent judge cascade + receipt
//  10. Refine         refinement_loop     grounded critique / bounded revision
//  11. Attribute      attribution         claim/evidence faithfulness + receipt
//  12. Answer         this module         sealed answer receipt
//
// Fail-closed contract:
//   * every stage can stop the pipeline with a typed NODATA:<reason> (honest
//     absence) or RED:<reason> (refusal);
//   * no answer is ever fabricated: the answer value must come from retrieved,
//     firewall-clean evidence, be provable by the reasoner, be confirmed by the
//     independent judge cascade, and be classified Supported by attribution;
//   * producer, critic, verifier and judge plane ids are distinct; a collision
//     is a typed TAMPER/RED, never a pass;
//   * budgets and cooperative cancellation are checked at stage boundaries.
//
// Determinism: the same request produces byte-identical answers, stage
// receipts and sealed receipt SHA-256. The receipt is tamper-evident (edit any
// field and verification fails); it is not a signature.
//
// All fixtures are SYNTHETIC and clearly labelled. A green unit test is not a
// live-model accuracy claim and this prototype is not a production call path.
// No quantum algorithm or quantum speedup is claimed or modelled.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace full_pipeline {

inline constexpr uint32_t kPipelineVersion = 1u;
inline constexpr const char * kReceiptSchema =
    "cyber-llama.full-reasoning-pipeline.receipt";
inline constexpr uint32_t kNoCancel = 0xFFFFFFFFu;

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * execution_class() noexcept;
// Scope note with the explicit synthetic/no-quantum limitation statement.
const char * scope_note() noexcept;

// FIPS 180-4 SHA-256, lowercase hex (self-contained).
std::string sha256_hex(std::string_view data);

// -----------------------------------------------------------------------------
// Status and stages
// -----------------------------------------------------------------------------

enum class Status : int32_t {
    Ok = 0,
    NoData = 1,           // typed absence, honest abstain
    Red = 2,              // fail-closed refusal
    BudgetExhausted = 3,  // deterministic budget stop
    Canceled = 4,         // cooperative cancellation
    Tamper = 5,           // integrity / independence violation
    InvalidArgument = 6,  // malformed request
};

const char * status_name(Status status) noexcept;
// "OK" or a typed "NODATA:<reason>" / "RED:<reason>" token.
std::string status_token(Status status, const std::string & reason);
bool status_is_ok(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;
bool status_is_red(Status status) noexcept;

enum class Stage : uint8_t {
    QueryFirewall = 0,
    Plan = 1,
    Retrieve = 2,
    Context = 3,
    Sandbox = 4,
    ToolLoop = 5,
    Reason = 6,
    Consensus = 7,
    Verify = 8,
    Refine = 9,
    Attribute = 10,
    Answer = 11,
    Count = 12,
};

const char * stage_name(Stage stage) noexcept;

// -----------------------------------------------------------------------------
// Request
// -----------------------------------------------------------------------------

// Synthetic corpus document. `claim_key`/`claim_value` are the machine-checkable
// assertion carried by the document (empty = no assertion).
struct EvidenceDoc {
    std::string id;
    std::string url;
    std::string title;
    std::string text;
    std::string claim_key;
    std::string claim_value;
    int64_t provider_score = 0;
    uint64_t published_ms = 0;
    bool permissive = true; // citation/export rights
};

// One statement of the final answer that must be supported by its citations.
struct AnswerClaim {
    std::string id;
    std::string text;
    std::vector<std::string> citations;
};

struct PipelineBudget {
    uint32_t max_search_queries = 4;
    uint32_t max_search_results = 4;
    uint32_t max_tool_calls = 2;
    uint64_t max_tool_ticks = 32;
    uint32_t max_reason_hops = 3;
    uint32_t max_reason_steps = 64;
    uint32_t max_refinement_rounds = 2;
    uint32_t max_candidates = 8;
    uint32_t max_context_tokens = 1024;
    uint32_t max_cost_units = 1000;
};

struct PipelineConfig {
    std::string session_id = "r278-session";
    std::string task_id = "qa";
    // Producer / critic / verifier / judge plane ids. They must be pairwise
    // distinct; a collision is a typed RED/TAMPER, never a pass.
    std::string producer_id = "pipeline.drafter";
    std::string critic_id = "pipeline.critic";
    std::string verifier_id = "pipeline.verifier";
    std::string judge_id = "pipeline.judge";

    bool enable_tool_stage = true;
    bool enable_refinement = true;
    bool enable_consensus = true;

    // Deterministic cooperative cancellation: when the numeric value equals a
    // Stage, that stage is not executed and the run stops Canceled.
    uint32_t cancel_at_stage = kNoCancel;
    uint64_t now_ms = 1000000;
    uint32_t seed = 0;

    PipelineBudget budget;
};

struct PipelineRequest {
    std::string question;
    std::vector<EvidenceDoc> corpus;
    // Raw model responses ("...\nAnswer: <value>") for consensus and for the
    // matched single-sample AR/CoT-style control. Empty = no samples.
    std::vector<std::string> samples;
    // Optional caller-supplied answer claims. Empty = derive one claim from the
    // selected evidence. Every supplied claim must still be supported.
    std::vector<AnswerClaim> claims;
    PipelineConfig config;
};

// -----------------------------------------------------------------------------
// Result / receipt
// -----------------------------------------------------------------------------

struct StageReceipt {
    Stage stage = Stage::QueryFirewall;
    std::string status;   // OK | OK:<detail> | NODATA:... | RED:... | SKIPPED
    std::string detail;   // bounded deterministic detail
    std::string artifact_sha256; // module receipt/digest for this stage
    uint32_t cost_units = 0;
};

struct PipelineReceipt {
    uint32_t version = kPipelineVersion;
    std::string schema = kReceiptSchema;
    std::string mode = "pipeline"; // or "autoregressive-control"

    std::string question_sha256;
    std::string corpus_sha256;
    std::string config_sha256;

    std::string answer;
    std::string answer_status;
    std::string answer_sha256;
    std::vector<std::string> citations;
    std::vector<std::string> verified_claims;
    bool grounded = false;
    bool verified = false;

    std::vector<StageReceipt> stages;
    std::vector<std::string> quarantined; // sorted unique
    std::vector<std::string> nodata;      // sorted unique
    std::vector<std::string> red;         // sorted unique
    uint32_t cost_units = 0;

    std::string receipt_sha256;
};

struct PipelineResult {
    Status status = Status::NoData;
    std::string reason = "NODATA:not-run";
    std::string answer; // only set when status == Ok
    std::vector<std::string> citations;
    std::vector<std::string> verified_claims;
    bool grounded = false;
    bool verified = false;
    bool abstained = false;
    uint32_t cost_units = 0;
    PipelineReceipt receipt;
};

// Deterministic end-to-end run. Always returns a sealed receipt, including on
// every typed failure.
PipelineResult run_pipeline(const PipelineRequest & request);

// Matched AR/CoT-style control: one greedy sample, no retrieval, no firewall,
// no verifier cascade, no attribution. Same question and sample pool.
PipelineResult run_autoregressive_control(const PipelineRequest & request);

// Canonical JSON preimage (excludes receipt_sha256) and its SHA-256.
std::string receipt_canonical_json(const PipelineReceipt & receipt);
std::string receipt_sha256(const PipelineReceipt & receipt);
// Recomputes the digest, checks the schema marker and the answer hash binding.
bool verify_receipt(const PipelineReceipt & receipt);

// -----------------------------------------------------------------------------
// Synthetic labeled-QA comparison harness
// -----------------------------------------------------------------------------

struct QaCase {
    std::string id;
    std::string question;
    std::string expected; // synthetic gold answer
    PipelineRequest request;
};

struct ComparisonMetrics {
    uint32_t cases = 0;
    uint32_t correct = 0;
    uint32_t unsafe_accepts = 0; // answered and wrong
    uint32_t abstains = 0;
    uint32_t grounded_answers = 0;
    uint32_t verified_answers = 0;
    uint64_t cost_units = 0;

    // correct / cases (0 when no cases).
    double accuracy() const noexcept;
};

struct CaseOutcome {
    std::string id;
    Status pipeline_status = Status::NoData;
    std::string pipeline_reason;
    Status control_status = Status::NoData;
    std::string control_reason;
    bool pipeline_correct = false;
    bool control_correct = false;
};

struct ComparisonReport {
    ComparisonMetrics pipeline;
    ComparisonMetrics control;
    uint32_t pipeline_wins = 0;
    uint32_t control_wins = 0;
    uint32_t ties = 0;
    std::vector<CaseOutcome> outcomes; // fixture order
};

// True when every whitespace-separated token of `expected` occurs in `answer`
// after ASCII lower-casing (a deliberately small synthetic matcher).
bool answer_matches(std::string_view answer, std::string_view expected);

ComparisonMetrics score_result(const QaCase & qa_case, const PipelineResult & result);

// Runs run_pipeline and run_autoregressive_control on every case and
// accumulates the metrics. SYNTHETIC fixture comparison only.
ComparisonReport compare_on_fixture(const std::vector<QaCase> & cases);

} // namespace full_pipeline
} // namespace cyber_llama
