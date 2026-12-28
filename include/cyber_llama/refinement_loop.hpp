#pragma once

// -----------------------------------------------------------------------------
// cyber-llama deterministic bounded refinement / self-critique loop prototype
// (clean-room, R195).
//
// This is a standalone, model-agnostic C++17 prototype. It is purely CLASSICAL
// CPU control logic: no quantum algorithm, no quantum speedup claim, no random
// sampling, no wall clock, no filesystem/network access and no llama/ggml
// dependency. Callers supply the drafter, critic and independent verifier/judge
// through plain C function pointers with an opaque context.
//
// Loop contract:
//   * drafter produces an initial draft and, after each grounded critique, a
//     revision candidate;
//   * critic issues MUST cite grounded evidence (existing evidence id + quote
//     found verbatim in that evidence text); uncited or ungrounded issues are
//     rejected fail-closed (RED);
//   * an independent verifier/judge scores each candidate in [0,1] with a
//     finite scalar; the producer, critic and verifier plane ids must be
//     pairwise distinct (producer != judge);
//   * revisions carry candidate text, score, issues, cited evidence and a
//     deterministic SHA-256 delta hash;
//   * best-so-far selection is monotonic: only a score strictly above
//     best_score + score_epsilon is accepted; harmful / neutral revisions are
//     rejected and the loop rolls back to the current best;
//   * convergence / stagnation breakers stop on critic-clean drafts, repeated
//     negligible deltas, or a patience run without improvement; repeated
//     candidates or alternating score deltas trigger oscillation detection;
//   * budgets bound revision rounds, cumulative tokens and logical time
//     (injected monotonic clock), plus optional cooperative cancellation;
//   * every run emits a canonical trace JSON + SHA-256 and a receipt JSON +
//     SHA-256 binding the final best text and the request inputs;
//   * matched one-shot and naive fixed-round controls use the same callbacks,
//     validation and receipt machinery for comparison on synthetic fixtures.
//
// Test fixtures in the accompanying unit test are SYNTHETIC. A green unit
// test is not a live-model accuracy claim and not a production call path.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace refinement_loop {

inline constexpr uint32_t kSchemaVersion = 1u;
inline constexpr uint32_t kHardMaxRounds = 64u;
inline constexpr uint32_t kHardMaxIssues = 64u;
inline constexpr uint32_t kHardMaxEvidence = 256u;
inline constexpr uint32_t kHardMaxRefsPerIssue = 16u;
inline constexpr size_t kMaxIdBytes = 128u;
inline constexpr size_t kMaxQuoteBytes = 1024u;
inline constexpr size_t kMaxEvidenceTextBytes = 32768u;
inline constexpr uint32_t kHardMaxCandidateBytes = 1u << 20;

// "classical-cpu-deterministic" (explicitly contains no quantum claim).
const char * execution_class() noexcept;
// Audit note stating synthetic/prototype scope and classical-only claim.
const char * scope_note() noexcept;

// Self-contained FIPS 180-4 SHA-256, lowercase 64-char hex.
std::string sha256_hex(std::string_view data);

// ---------------------------------------------------------------------------
// Status / stop reason / labels
// ---------------------------------------------------------------------------

enum class Status : int32_t {
    Ok = 0,
    // Typed absence (NODATA): no final draft or contract input missing.
    NoDataMissingDrafter = -1,
    NoDataMissingCritic = -2,
    NoDataMissingVerifier = -3,
    NoDataInvalidConfig = -4,
    NoDataMissingClock = -5,
    NoDataInvalidEvidence = -6,
    NoDataBudgetExhausted = -7,
    NoDataCanceled = -8,
    NoDataVerifierScoreMissing = -9,
    NoDataCallbackFailed = -10,
    // Fail-closed rejections (RED): contract / judge / grounding / integrity.
    RejectedCriticNotIndependent = 10,
    RejectedJudgeNotIndependent = 11,
    RejectedIdentityMismatch = 12,
    RejectedUncitedIssue = 13,
    RejectedUngroundedCitation = 14,
    RejectedNonFinite = 15,
    RejectedInvalidScore = 16,
    RejectedInvalidOutput = 17,
    RejectedTamper = 18,
};

const char * status_name(Status status) noexcept;
// Stable token: "OK", "NODATA:<reason>" or "RED:<reason>".
const char * status_token(Status status) noexcept;
bool status_is_ok(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;
bool status_is_red(Status status) noexcept;

enum class StopReason : int32_t {
    None = 0,
    ConvergedCriticClean = 1,
    DeltaConverged = 2,
    Stagnant = 3,
    Oscillation = 4,
    MaxRounds = 5,
    BudgetTokens = 6,
    BudgetTime = 7,
    Canceled = 8,
    OneShotControl = 9,
    FixedRoundsControl = 10,
    Error = 11,
};

const char * stop_reason_name(StopReason reason) noexcept;
const char * stop_reason_token(StopReason reason) noexcept;

enum class Severity : uint8_t {
    Low = 0,
    Medium = 1,
    High = 2,
};

const char * severity_name(Severity severity) noexcept;

enum class RunMode : int32_t {
    Refinement = 0,
    OneShotControl = 1,
    NaiveFixedControl = 2,
};

const char * run_mode_name(RunMode mode) noexcept;

// ---------------------------------------------------------------------------
// Input schema
// ---------------------------------------------------------------------------

struct EvidenceItem {
    std::string id;
    std::string source;
    std::string text;
};

struct EvidenceRef {
    std::string evidence_id;
    std::string quote;
};

struct CriticIssue {
    std::string id;
    Severity severity = Severity::Medium;
    std::string message;
    std::vector<EvidenceRef> evidence;
};

// Recorded per-candidate revision artifact (including the round-0 draft).
struct Revision {
    uint32_t round = 0; // 0 = initial draft, 1.. = revision loop round
    std::string candidate_text;
    std::string parent_sha256;
    std::string content_sha256;
    std::string delta_sha256; // SHA-256 over parent/candidate hashes + issues
    double score = 0.0;
    bool score_present = false;
    double delta_vs_parent = 0.0;
    double delta_vs_best = 0.0;
    bool accepted = false;
    bool rejected = false;
    bool rollback = false; // rejected and final best rolled back past it
    std::vector<CriticIssue> issues;
    std::vector<EvidenceRef> evidence; // flattened cited evidence for the issues
    uint32_t tokens_used = 0;          // tokens spent producing/checking candidate
};

struct RefinementConfig {
    // Independent planes: pairwise distinct and non-empty.
    std::string producer_id = "drafter";
    std::string critic_id = "critic";
    std::string verifier_id = "verifier";
    uint32_t max_rounds = 8u;          // [1, kHardMaxRounds]
    uint32_t stagnation_patience = 2u; // [1, 32] non-improving rounds
    uint32_t delta_patience = 2u;      // [1, 32] negligible-delta rounds
    uint32_t oscillation_window = 6u;  // [2, 32] delta sign window
    double score_epsilon = 1.0e-4;     // (0, 0.5] strict improvement delta
    uint32_t max_tokens = 0u;          // 0 = unlimited cumulative budget
    uint64_t max_time_ms = 0u;         // 0 = unlimited logical ms
    uint32_t max_candidate_bytes = 16384u; // [1, kHardMaxCandidateBytes]
};

struct RefinementRequest {
    RefinementConfig config;
    std::string question;
    std::vector<EvidenceItem> evidence;
};

// ---------------------------------------------------------------------------
// External drafter / critic / verifier interfaces
// ---------------------------------------------------------------------------

struct DraftInput {
    uint32_t round = 0;
    bool is_revision = false;
    std::string question;
    std::string best_text;
    std::string best_sha256;
    std::vector<CriticIssue> issues;
    std::vector<EvidenceItem> evidence;
};

struct DraftOutput {
    std::string plane_id; // must equal config.producer_id
    std::string text;
    uint32_t tokens_used = 0;
};

struct CritiqueInput {
    uint32_t round = 0;
    std::string question;
    std::string candidate_text;
    std::string candidate_sha256;
    std::vector<EvidenceItem> evidence;
};

struct CriticOutput {
    std::string plane_id; // must equal config.critic_id and differ from producer
    std::vector<CriticIssue> issues;
    uint32_t tokens_used = 0;
};

struct VerifyInput {
    uint32_t round = 0;
    bool is_revision = false;
    std::string question;
    std::string candidate_text;
    std::string candidate_sha256;
    std::string parent_sha256;
    std::vector<CriticIssue> issues;
    std::vector<EvidenceItem> evidence;
};

struct VerifierOutput {
    std::string judge_id; // must equal config.verifier_id and differ from producer/critic
    double score = 0.0;
    bool score_present = true; // false => typed NODATA:verifier-score-missing
    std::string rationale;
    uint32_t tokens_used = 0;
};

using DrafterFn = bool (*)(void * user, const DraftInput & in, DraftOutput & out);
using CriticFn = bool (*)(void * user, const CritiqueInput & in, CriticOutput & out);
using VerifierFn = bool (*)(void * user, const VerifyInput & in, VerifierOutput & out);
using CancelFn = bool (*)(void * user);
using ClockFn = uint64_t (*)(void * user); // injected logical monotonic ms clock

struct Callbacks {
    DrafterFn drafter = nullptr;
    CriticFn critic = nullptr;
    VerifierFn verifier = nullptr;
    CancelFn canceled = nullptr; // optional, polled cooperatively
    ClockFn now_ms = nullptr;    // required when config.max_time_ms > 0
    void * user = nullptr;
};

// ---------------------------------------------------------------------------
// Result + receipt
// ---------------------------------------------------------------------------

struct RunResult {
    RunMode mode = RunMode::Refinement;
    Status status = Status::Ok;
    StopReason stop_reason = StopReason::None;
    bool ok = false;
    bool has_best = false;
    std::string best_text;
    std::string best_sha256;
    double best_score = 0.0;
    uint32_t best_round = 0;
    uint32_t rounds_completed = 0; // verified revision candidates
    uint32_t critic_rounds = 0;
    uint32_t accepted_revisions = 0;
    uint32_t rejected_revisions = 0;
    uint32_t rollbacks = 0;
    uint64_t total_tokens = 0;
    uint64_t elapsed_ms = 0;
    RefinementConfig config;
    std::vector<Revision> revisions;
    std::string question_sha256;
    std::string evidence_sha256;
    std::string trace_canonical_json;
    std::string trace_sha256;
    std::string receipt_canonical_json;
    std::string receipt_sha256;
};

// Primary deterministic refinement/self-critique loop.
RunResult run_refinement(const RefinementRequest & req, const Callbacks & cb);

// Matched control: initial draft + verifier only, no critique/revision.
RunResult run_one_shot_control(const RefinementRequest & req, const Callbacks & cb);

// Matched control: naive fixed-round loop that accepts every revision without
// monotonic best-so-far selection, rollback, stagnation or oscillation checks.
RunResult run_naive_fixed_round_control(const RefinementRequest & req,
                                        const Callbacks & cb,
                                        uint32_t fixed_rounds);

// Recompute canonical trace/receipt JSON and SHA-256, verify revision content
// hashes and the best-text binding. Returns false with a RED:* reason token on
// any tamper/inconsistency. Does not trust cached result digests.
bool verify_receipt(const RunResult & result, std::string * reason = nullptr);

} // namespace refinement_loop
} // namespace cyber_llama
