#pragma once

// -----------------------------------------------------------------------------
// cyber-llama native deterministic reasoning engine (prototype, R104).
//
// Model-agnostic, clean-room C++17 reasoning substrate intended to replace or
// augment free-form chain-of-thought with a typed, bounded, auditable graph:
//
//   * typed Claim / Evidence / Hypothesis nodes with provenance + anchors,
//   * typed Supports / Contradicts / DerivedFrom edges,
//   * deterministic backward-chaining rule expansion and evidence requests,
//   * pluggable local/tool evidence callback and optional web-search callback,
//   * pluggable hypothesis provider (e.g. a model) whose proposals are NEVER
//     trusted as facts: each pending hypothesis must pass the same evidence /
//     rule / verifier route as any other claim,
//   * per-span verifier callback with anchor binding (unanchored verdicts are
//     rejected), contradiction veto (no arbitrary winner), and an independent
//     judge gate (producer != judge; judge != verifier) before any answer,
//   * typed answers: verified, hypothesis-verified (abduced), NODATA,
//     contradiction, budget exhaustion, gate rejection, tamper rejection,
//   * bounded steps, estimated tokens, evidence/web requests and logical time
//     (injectable clock for deterministic tests), with fail-closed halting.
//
// No model-specific assumptions, no network code, no filesystem access, no
// randomness, no floating point, no llama/ggml dependency. Callbacks are plain
// C function pointers with an opaque context so this header can later be
// wrapped by cyber-llama server/context code without changing the core.
//
// Integrity digests use deterministic FNV-1a 64-bit (NOT cryptographic); they
// detect accidental or in-prototype tampering only. Production wiring should
// seal the final graph/answer with SHA-256 / the harness receipt path.
//
// All mechanisms are classical CPU logic. No claim of quantum speedup,
// physical spacetime dimensions, or general reasoning superiority is made.
// -----------------------------------------------------------------------------

#include "cyber_llama/reason_modes.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace reasoner {

inline constexpr uint32_t kNativeReasonerVersion = 1u;
inline constexpr uint32_t kInvalidNode = 0xFFFFFFFFu;
inline constexpr uint32_t kMaxRulePremises = 4u;
inline constexpr const char* kProducerId = "native_reasoner";

// -----------------------------------------------------------------------------
// Enums and stable names
// -----------------------------------------------------------------------------

enum class NodeKind : uint8_t {
    Claim = 0,
    Evidence = 1,
    Hypothesis = 2,
};

enum class EdgeKind : uint8_t {
    Supports = 0,
    Contradicts = 1,
    DerivedFrom = 2,
};

enum class NodeStatus : uint8_t {
    Pending = 0,
    Supported = 1,
    Contradicted = 2,
    NoData = 3,
};

enum class EvidenceKind : uint8_t {
    Local = 0, // local store / tool callback (fetch_evidence)
    Web = 1,   // optional web-search callback (web_search)
};

// Additive R271: deterministic reasoning mode routed through the same
// request/answer/receipt/ReasonGraph contract. Deduction (the default) is the
// original R104 engine; the other modes delegate to cyber_llama::reason_modes.
enum class ReasoningMode : uint8_t {
    Deduction = 0,
    Abduction = 1,
    Counterfactual = 2,
    Analogy = 3,
    Defeasible = 4,
    Temporal = 5,
};

// Verifier verdict for one (claim, evidence span) pair.
enum class TruthVerdict : uint8_t {
    Unknown = 0,
    Supported = 1,
    Contradicted = 2,
};

// Independent judge verdict on the composed candidate answer.
enum class JudgeVerdict : uint8_t {
    Unknown = 0,
    Approved = 1,
    Rejected = 2,
};

enum class RunStatus : int32_t {
    Ok = 0,
    NoData = 1,
    Contradiction = 2,
    BudgetExhausted = 3,
    TamperRejected = 4,
    InvalidArgument = 5,
    GateRejected = 6,
};

// Epistemic class of the emitted answer. Only Verified / HypothesisVerified
// assert a claim; everything else is a typed absence / refusal.
enum class EpistemicClass : uint8_t {
    Verified = 0,
    HypothesisVerified = 1, // deducted/hypothesis route; also abductive best explanation
    NoData = 2,
    Contradicted = 3,
    BudgetExhausted = 4,
    TamperRejected = 5,
    GateRejected = 6,
    Invalid = 7,
    // Additive R271 non-deductive mode classes. These never claim deductive
    // verification; they identify which sealed mode result was produced.
    CounterfactualEvaluated = 8,
    AnalogyMapped = 9,
    DefeasibleConcluded = 10,
    TemporalEvaluated = 11,
};

enum class Uncertainty : uint8_t {
    None = 0,
    Abduced = 1,      // hypothesis-verified: candidate verified, link to goal abduced
    NoData = 2,
    Contradiction = 3,
    Budget = 4,
    Integrity = 5,
    Gate = 6,
    Invalid = 7,
};

const char* node_kind_name(NodeKind kind);
const char* edge_kind_name(EdgeKind kind);
const char* node_status_name(NodeStatus status);
const char* evidence_kind_name(EvidenceKind kind);
const char* truth_verdict_name(TruthVerdict verdict);
const char* judge_verdict_name(JudgeVerdict verdict);
const char* run_status_name(RunStatus status);
const char* epistemic_class_name(EpistemicClass cls);
const char* uncertainty_name(Uncertainty uncertainty);
const char* reasoning_mode_name(ReasoningMode mode);
const char* reasoner_version();

// -----------------------------------------------------------------------------
// Deterministic digest + token estimate (no crypto, no model tokenizer)
// -----------------------------------------------------------------------------

uint64_t fnv1a64(const std::string& data);
std::string fnv1a64_hex(const std::string& data);

// Deterministic lexical token estimate: one unit per run of ASCII
// alphanumerics plus one unit per non-whitespace punctuation byte. This is a
// budget unit, not a model tokenizer.
uint32_t estimate_tokens(const std::string& text);

// -----------------------------------------------------------------------------
// Typed graph with provenance / anchors
// -----------------------------------------------------------------------------

struct Node {
    uint32_t id = 0;
    NodeKind kind = NodeKind::Claim;
    std::string text;
    std::string source; // provenance source, e.g. "kb", "web:example", "rule:r1"
    std::string anchor; // provenance anchor, e.g. "kb#p1", "https://...#L3"
    NodeStatus status = NodeStatus::Pending;
    uint64_t digest = 0; // set by ReasonGraph::seal()
};

struct Edge {
    uint32_t id = 0;
    uint32_t from = kInvalidNode;
    uint32_t to = kInvalidNode;
    EdgeKind kind = EdgeKind::Supports;
    std::string source; // verifier id or rule provenance source
    std::string anchor; // cited anchor / rule anchor
    uint64_t digest = 0; // set by ReasonGraph::seal()
};

class ReasonGraph {
public:
    std::vector<Node> nodes;
    std::vector<Edge> edges;
    bool sealed = false;
    uint64_t seal_digest = 0;

    // Construction helpers. add_node/add_edge clear the sealed flag.
    uint32_t add_node(NodeKind kind, const std::string& text,
                      const std::string& source, const std::string& anchor);
    uint32_t add_edge(uint32_t from, uint32_t to, EdgeKind kind,
                      const std::string& source, const std::string& anchor);

    Node* mutable_node(uint32_t id);
    const Node* node(uint32_t id) const;
    const Node* find_node(NodeKind kind, const std::string& text) const;

    // Computes per-node/per-edge digests and seal_digest. Returns false and
    // fills *why (if non-null) on malformed ids/edges.
    bool seal(std::string* why = nullptr);
    // Checks sealed flag, every node/edge digest, and seal_digest.
    bool verify_integrity(std::string* why = nullptr) const;
    // Recomputes the canonical content digest without touching stored digests.
    uint64_t recompute_digest() const;
};

// -----------------------------------------------------------------------------
// Callback contracts (all pointers optional unless noted by the engine)
// -----------------------------------------------------------------------------

struct EvidenceRequest {
    uint32_t claim_id = 0;
    std::string claim;
    std::string query; // deterministic: equals claim for the prototype
    EvidenceKind kind = EvidenceKind::Local;
    uint32_t attempt = 1;
};

struct EvidenceSpan {
    std::string text;
    std::string source;
    std::string anchor;
    // 0 means "compute from text"; nonzero must equal fnv1a64(text) or the
    // engine fails closed with RED:tamper-evidence-digest.
    uint64_t content_digest = 0;
};

struct EvidenceResult {
    bool ok = false; // false or empty spans => typed absence, never a guess
    std::string reason;
    std::vector<EvidenceSpan> spans;
};

using EvidenceFn = EvidenceResult (*)(void* ctx, const EvidenceRequest& request);
using WebSearchFn = EvidenceResult (*)(void* ctx, const EvidenceRequest& request);

struct HypothesisRequest {
    uint32_t claim_id = 0;
    std::string claim;
    std::string question;
};

struct HypothesisProposal {
    std::string text;
    std::string source;
    std::string anchor;
};

struct HypothesisResult {
    bool ok = false;
    std::string reason;
    std::vector<HypothesisProposal> proposals;
};

using HypothesizeFn = HypothesisResult (*)(void* ctx,
                                           const HypothesisRequest& request);

struct VerifyRequest {
    uint32_t claim_id = 0;
    std::string claim;
    EvidenceSpan evidence;
    uint32_t attempt = 1;
};

struct VerifyResponse {
    TruthVerdict verdict = TruthVerdict::Unknown;
    std::string verifier_id;   // required for Supported/Contradicted
    std::string cited_anchor;  // must equal request.evidence.anchor
    std::string reason;
};

using VerifyFn = VerifyResponse (*)(void* ctx, const VerifyRequest& request);

struct JudgeRequest {
    std::string producer_id; // always kProducerId
    std::string question;
    std::string claim;
    EpistemicClass candidate_class = EpistemicClass::Verified;
    std::vector<std::string> citations;
    std::vector<std::string> proof_steps;
    std::vector<std::string> verifier_ids;
};

struct JudgeResponse {
    JudgeVerdict verdict = JudgeVerdict::Unknown;
    std::string judge_id; // must be non-empty, != producer, != any verifier id
    std::string reason;
};

using JudgeFn = JudgeResponse (*)(void* ctx, const JudgeRequest& request);

using ClockFn = uint64_t (*)(void* ctx); // logical microseconds

struct Callbacks {
    EvidenceFn fetch_evidence = nullptr; // local store / tool evidence
    void* fetch_ctx = nullptr;
    WebSearchFn web_search = nullptr; // optional, only if allow_web
    void* web_ctx = nullptr;
    HypothesizeFn hypothesize = nullptr; // optional, proposals are untrusted
    void* hypothesis_ctx = nullptr;
    VerifyFn verify = nullptr; // required (producer != judge)
    void* verify_ctx = nullptr;
    JudgeFn judge = nullptr; // required if require_independent_judge
    void* judge_ctx = nullptr;
    ClockFn clock = nullptr; // optional logical clock
    void* clock_ctx = nullptr;
};

// -----------------------------------------------------------------------------
// Request / budget / rules / result
// -----------------------------------------------------------------------------

struct InferenceRule {
    std::string id;                     // unique, non-empty
    std::vector<std::string> premises;  // 1..kMaxRulePremises claim texts
    std::string conclusion;             // non-empty claim text
    std::string source;                 // non-empty rule provenance source
    std::string anchor;                 // non-empty rule provenance anchor
};

struct Budget {
    uint32_t max_steps = 64;              // policy actions (>= 1)
    uint32_t max_tokens = 4096;           // acquired evidence/proposals/answer (>= 1)
    uint32_t max_evidence_requests = 16;  // fetch_evidence calls
    uint32_t max_web_requests = 4;        // web_search calls
    uint32_t max_hypothesis_expansions = 4;
    uint64_t max_elapsed_us = 2000000;    // logical microseconds (>= 1)
};

struct ReasonerRequest {
    std::string question;    // goal label passed to judge/provenance
    std::string goal_claim;  // canonical proposition to prove (required non-empty for Deduction)
    ReasonGraph graph;       // initial typed graph (must be sealed + intact when supplied)
    std::vector<InferenceRule> rules;
    Callbacks callbacks;
    Budget budget;
    bool allow_web = false;
    bool allow_hypotheses = true;
    bool require_independent_judge = true;

    // Additive R271 mode routing. Deduction is the default and preserves the
    // original R104 request/rules/evidence/verifier/judge behavior. For
    // non-deductive modes the corresponding problem + config below are the
    // engine input; callbacks.fetch_evidence/web/hypothesize are not invoked.
    // Mode engines are deterministic pure CPU functions; their internal
    // search bounds live in the per-mode configs. Reasoner Budget still governs
    // output tokens, logical elapsed time, and step admission; evidence
    // requests/web requests stay 0 because no external evidence is fetched.
    ReasoningMode mode = ReasoningMode::Deduction;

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

struct Answer {
    EpistemicClass epistemic = EpistemicClass::NoData;
    Uncertainty uncertainty = Uncertainty::NoData;
    bool verified = false;
    bool judge_approved = false;
    std::string statement; // proven claim text; empty unless verified
    std::string text;      // rendered claim + citations, or typed NODATA:<reason>
    std::string reason;    // stable typed reason (OK:* / NODATA:* / RED:*)
    uint32_t root_claim_id = kInvalidNode;
    std::vector<std::string> citations;
    std::vector<std::string> proof_steps;
    std::vector<std::string> verifier_ids;
};

struct Metrics {
    uint32_t steps = 0;
    uint32_t tokens_used = 0;
    uint32_t evidence_requests = 0;
    uint32_t web_requests = 0;
    uint32_t hypothesis_expansions = 0;
    uint32_t evidence_spans = 0;
    uint32_t verifier_calls = 0;
    uint32_t judge_calls = 0;
    uint32_t rules_fired = 0;
    uint32_t contradictions = 0;
    uint32_t rejected_verifications = 0;
    uint32_t malformed_records = 0;
    uint32_t tamper_rejections = 0;
    uint64_t elapsed_us = 0;
};

struct ReasoningResult {
    RunStatus status = RunStatus::InvalidArgument;
    std::string reason; // same typed reason carried in answer.reason
    Answer answer;
    ReasonGraph graph;  // sealed final graph (or input graph on early tamper)
    Metrics metrics;
    std::string trace_digest; // deterministic digest of events + answer

    // Additive R271: mapped mode result (empty/default for Deduction).
    ReasoningMode mode = ReasoningMode::Deduction;
    reason_modes::Status mode_status = reason_modes::Status::Ok;
    reason_modes::Certificate certificate;
    reason_modes::Receipt receipt;
    std::vector<reason_modes::Witness> witnesses;
    reason_modes::Control control;
    std::string input_sha256;
    // SHA-256 of the canonical certificate fields above. Binds the certificate
    // exposed on ReasoningResult to the sealed receipt verification path.
    std::string certificate_digest;
};

ReasoningResult run_reasoner(const ReasonerRequest& request);

// Additive R271 convenience entry points (set request.mode then call
// run_reasoner). The caller's request copy is not mutated.
ReasoningResult run_abduction_reasoner(const ReasonerRequest& request);
ReasoningResult run_counterfactual_reasoner(const ReasonerRequest& request);
ReasoningResult run_analogy_reasoner(const ReasonerRequest& request);
ReasoningResult run_defeasible_reasoner(const ReasonerRequest& request);
ReasoningResult run_temporal_reasoner(const ReasonerRequest& request);

// Additive R271 integrity check. For non-deductive modes verifies the sealed
// receipt SHA-256, the certificate digest binding, witness mirroring, status /
// reason mapping, and sealed graph integrity. For Deduction checks graph
// integrity + trace digest shape. Returns false on typed failures that carry no
// sealed artifact (caller should inspect the typed reason instead).
bool verify_reasoning_result(const ReasoningResult& result);

} // namespace reasoner
} // namespace cyber_llama
