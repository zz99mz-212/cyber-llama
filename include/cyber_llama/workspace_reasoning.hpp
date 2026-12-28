// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module workspace_reasoning; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (composition of existing rights-gated workspace/reasoning modules).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// workspace_reasoning.hpp - rights-gated workspace knowledge ingestion, native
// reasoning-mode routing and a fail-closed web-search seam (cyber-llama).
//
// CLAIM BOUNDARY (read first):
//   Purely CLASSICAL CPU, deterministic, single-threaded C++17. No quantum
//   algorithm, device or speedup claim. No model weights are loaded, no
//   training happens here and no accuracy improvement is claimed. The optional
//   web seam performs NO network I/O itself: a caller injects a search
//   callback; this module only canonicalizes URLs, enforces the egress policy,
//   bounds the response and records typed receipts.
//
// What this layer composes (all completed cyber-llama prototypes):
//   * workspace_distill   rights registry / allowlisted walk / secret scan /
//                         exact dedup / contamination-safe splits / task
//                         records / sealed dataset manifest + receipt.
//   * knowledge_router    normalized queries, evidence candidates, citations,
//                         rights and content-hash validation (the index can be
//                         exposed as a WorkspaceKG adapter).
//   * native_reasoner     typed Claim/Evidence graph, native (non-CoT) mode
//                         routing for deduction / abduction / counterfactual /
//                         analogy / defeasible / temporal, independent judge.
//   * reason_modes        per-mode certificates, matched controls and sealed
//                         mode receipts.
//   * web_evidence        URL canonicalization and default-deny egress policy.
//
// Laws mirrored from cyber-harness / cyber-llama AGENTS.md:
//   * Rights default-deny. Unknown, unlicensed, quarantined or proprietary
//     material is never exported, packed or trained on. A source root is only
//     ever opened after SourceRegistry::classify() marked it exportable.
//   * Typed absence. Missing / denied data is NODATA:<reason>, never a zero,
//     an empty success or a guess.
//   * Producer != judge. The reasoning route has an independent judge plane;
//     the web seam is not trusted to grade its own results.
//   * No claim without a receipt. Index, retrieval, route, reasoner and web
//     results carry deterministic SHA-256 digests; outcomes are re-verifiable.
//   - No secrets in the tree: secret findings are rule names and span hashes;
//     matched bytes are redacted before indexing or dropped entirely.
//
// Production seam: InferenceEngine (inference_engine.hpp) calls this layer
// when a request opts in (`enable_workspace`). The server/context loop still
// owns request parsing, the operator flag and the web tool; see the receipt
// report for the exact remaining call sites.
// -----------------------------------------------------------------------------

#include "cyber_llama/knowledge_router.hpp"
#include "cyber_llama/native_reasoner.hpp"
#include "cyber_llama/web_evidence.hpp"
#include "cyber_llama/workspace_distill.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace workspace {

inline constexpr uint32_t kWorkspaceReasoningVersion = 1u;
inline constexpr const char * kProducerId = "workspace_reasoning";
inline constexpr const char * kIndexSchema =
        "cyber-llama.workspace-reasoning.index.v1";
inline constexpr const char * kOutcomeSchema =
        "cyber-llama.workspace-reasoning.outcome.v1";

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * execution_class() noexcept;
// Honest scope statement for audits / receipts.
const char * scope_note() noexcept;

// FIPS 180-4 SHA-256, lowercase hex (self-contained).
std::string sha256_hex(std::string_view data);

// -----------------------------------------------------------------------------
// 1. Typed status (fail closed)
// -----------------------------------------------------------------------------

enum class Status : int32_t {
    Ok = 0,

    // Typed absence: valid input, required data / rights / capability absent.
    NoDataDisabled = 1,
    NoDataNoSources = 2,
    NoDataNoRights = 3,
    NoDataNoEvidence = 4,
    NoDataEmptyIndex = 5,
    NoDataModeInputMissing = 6,
    NoDataWebDisabled = 7,
    NoDataWebUnavailable = 8,
    NoDataWebHostDenied = 9,
    NoDataWebNoResults = 10,
    NoDataReasoner = 11,
    NoDataVerifier = 12,
    NoDataJudge = 13,
    NoDataBudget = 14,
    NoDataDataset = 15,

    // Refusal: malformed, rights violation, tampered or verifier-rejected.
    RedRights = 100,
    RedManifest = 101,
    RedEvidence = 102,
    RedWebPolicy = 103,
    RedWebResult = 104,
    RedReasoner = 105,
    RedVerifier = 106,
    RedJudge = 107,
    RedModeResult = 108,
    RedHook = 109,
    RedInvalidArgument = 110,
};

const char * status_reason(Status status) noexcept;
bool status_is_ok(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;
bool status_is_red(Status status) noexcept;

// -----------------------------------------------------------------------------
// 2. Transfer ledger (clean-room authorization, typed metadata only)
// -----------------------------------------------------------------------------

// Mirrors the signed transfer-ledger entry required by the small_language
// license notice. This module does NOT verify signatures; it only refuses to
// flip owner_authorized unless every field is present and the source is not
// proprietary / quarantined. A real deployment verifies the ledger signature
// and reviewer plane out of band.
struct TransferLedgerRef {
    std::string source_repo;
    std::string source_commit;
    std::string source_path;
    std::string source_sha256;
    std::string clearance_sha256;
    std::string operator_id;
    std::string reviewer_plane;
};

bool ledger_ref_complete(const TransferLedgerRef & ledger) noexcept;
std::string ledger_ref_digest(const TransferLedgerRef & ledger);

// Returns false (and leaves the spec untouched) when the ledger is incomplete,
// the source is proprietary/quarantined, or the rights basis is unknown with a
// missing license. On success sets owner_authorized and returns true. It never
// downgrades a denial.
bool authorize_from_ledger(distill::SourceRootSpec & spec,
                           const TransferLedgerRef & ledger);

// Classifies one root with the workspace_distill registry. Metadata only: no
// file is opened.
distill::SourceClassification classify_source(
        const distill::SourceRootSpec & spec,
        const distill::SecretScanner * scanner = nullptr);

// -----------------------------------------------------------------------------
// 3. Rights-gated workspace index
// -----------------------------------------------------------------------------

struct IndexConfig {
    distill::WalkConfig walk;
    distill::SplitConfig split;
    distill::TaskConfig task;
    distill::SecretPolicy secret_policy =
            distill::SecretPolicy::Redact;
    std::uint32_t max_records = 0;      // 0 = unlimited
    std::uint32_t chunk_bytes = 512;    // soft chunk size
    std::uint32_t max_chunk_bytes = 2048;
    std::uint32_t max_chunks = 4096;    // hard index cap
    bool require_dataset_verification = true;
    std::string dataset_id = "workspace-reasoning";
};

// One bounded, post-redaction text span with typed provenance. `text` is the
// only content retained; no filesystem path is stored.
struct EvidenceChunk {
    std::string id;             // "<source_id>/<rel_path>#<begin>-<end>"
    std::string source_id;
    std::string rel_path;
    std::string license_id;
    std::string rights_basis;   // distill::rights_basis_name
    std::string split;          // "train" | "eval"
    std::string group;
    std::uint32_t span_begin = 0;
    std::uint32_t span_end = 0;
    std::string text;
    std::string content_sha256; // over `text`
    std::string file_sha256;    // post-redaction file hash (matches records)
    std::vector<std::string> redactions; // rule names only
};

struct IndexedSource {
    std::string id;
    std::string license_id;
    std::string basis;
    std::string disposition;
    std::string reason;
    bool exportable = false;
};

struct WorkspaceIndex {
    std::vector<IndexedSource> sources; // sorted by id
    std::vector<EvidenceChunk> chunks;  // sorted by id
    std::vector<std::string> nodata;    // sorted unique
    std::vector<std::string> excluded;  // "source/rel:reason", sorted
    distill::DatasetManifest manifest;
    distill::DistillReceipt receipt;
    std::string jsonl;
    std::string manifest_sha256 = "none";
    std::string dataset_receipt_sha256 = "none";
    std::string index_sha256 = "none";
    std::uint32_t files_indexed = 0;
    std::uint32_t chunks_indexed = 0;
    std::uint32_t duplicates = 0;
    std::uint32_t sources_total = 0;
    std::uint32_t sources_accepted = 0;
    std::uint32_t sources_denied = 0;
    bool dataset_verified = false;

    bool empty() const noexcept { return chunks.empty(); }
};

struct IndexBuild {
    Status status = Status::NoDataDisabled;
    std::string reason;
    WorkspaceIndex index;
};

// Builds the index from caller-supplied roots. Only roots classified
// exportable are ever walked. The complete workspace_distill pipeline runs for
// the dataset manifest/receipt and is independently verified before any chunk
// is indexed. No accepted source -> NODATA:no-rights; no chunks ->
// NODATA:empty-index.
IndexBuild build_workspace_index(
        const std::vector<distill::SourceRootSpec> & roots,
        const IndexConfig & config,
        const distill::SecretScanner * scanner = nullptr);

// Canonical JSON of the index identity (sources, chunk ids/hashes/spans,
// manifest/receipt digests). No source text.
std::string index_canonical_json(const WorkspaceIndex & index);
// Recomputes index_sha256 over the canonical identity.
bool verify_index_digest(const WorkspaceIndex & index);

// -----------------------------------------------------------------------------
// 4. Deterministic retrieval + knowledge adapter
// -----------------------------------------------------------------------------

struct Query {
    std::string text;
    std::uint32_t max_results = 4;
    std::uint32_t max_bytes = 4096;
    // Optional source-id filter. Empty = every indexed source.
    std::vector<std::string> source_ids;
};

struct RetrievedEvidence {
    EvidenceChunk chunk;
    std::string citation;
    std::uint32_t score = 0;
    std::vector<std::string> matched_terms;
};

struct RetrievalResult {
    Status status = Status::NoDataNoEvidence;
    std::string reason;
    std::string query_sha256 = "none";
    std::vector<RetrievedEvidence> evidence;
    std::vector<std::string> citations;
    std::vector<std::string> nodata;
    std::uint32_t bytes = 0;
    std::string digest = "none";
};

RetrievalResult retrieve(const WorkspaceIndex & index, const Query & query);

// Exposes the index as a knowledge_router Local adapter. Candidates carry
// WorkspaceKG provenance, permissive rights only for exportable sources, and
// the exact SHA-256 of the text so the router can validate them.
knowledge::AdapterSpec make_knowledge_adapter(const WorkspaceIndex & index,
                                              Query query,
                                              std::string name = "workspace-kg");

// -----------------------------------------------------------------------------
// 5. Fail-closed web-search seam
// -----------------------------------------------------------------------------

struct WebPolicy {
    bool enabled = false;
    // Default-deny: allowed_hosts empty refuses every target. https-only by
    // default and private/loopback/metadata targets are refused.
    web_evidence::EgressPolicy egress;
    std::uint32_t max_requests = 2;
    std::uint32_t max_results = 2;
    std::uint32_t max_snippet_bytes = 512;
    bool require_title = true;
};

struct WebRequest {
    std::string query;
    std::uint32_t max_results = 1;
};

// What a search provider returns. Every field is untrusted input.
struct WebResult {
    std::string url;
    std::string title;
    std::string snippet;
};

struct WebOutcome {
    bool ok = false;
    std::string reason;
    std::vector<WebResult> results;
};

using WebSearchFn = std::function<WebOutcome(const WebRequest &)>;

struct WebSeamResult {
    Status status = Status::NoDataWebDisabled;
    std::string reason;
    std::string query_sha256 = "none";
    std::vector<WebResult> accepted;   // canonical URLs only
    std::vector<std::string> rejected; // typed, host/rule only (no snippet)
    std::string digest = "none";
    std::uint32_t results_offered = 0;
};

// One bounded call. Enforces: policy enabled, callback present, non-empty
// bounded query, per-request result cap, URL canonicalization + egress policy,
// https (unless policy allows http), allowlisted host, bounded title/snippet.
// Provider failures are typed NODATA; a provider that violates the policy has
// its results rejected and the call ends RED when none survive.
WebSeamResult run_web_search(const WebSearchFn & fn,
                             const WebPolicy & policy,
                             const std::string & query,
                             std::uint32_t max_results = 0);

// Metadata-only preflight: policy enabled, callback present, bounded query,
// non-empty host allowlist and a positive result cap. Does not call fn.
Status web_policy_check(const WebPolicy & policy, const WebSearchFn & fn,
                        const std::string & query);

// -----------------------------------------------------------------------------
// 6. Native reasoning-mode routing + verification
// -----------------------------------------------------------------------------

enum class RoutePolicy : uint8_t { Auto = 0, Explicit = 1 };

struct ReasoningRequest {
    bool enabled = false;
    RoutePolicy route_policy = RoutePolicy::Auto;
    reasoner::ReasoningMode explicit_mode = reasoner::ReasoningMode::Deduction;
    std::string question;
    // Claim to establish. Empty -> the caller's generated answer text.
    std::string goal_claim;
    reasoner::Budget budget;
    bool allow_web = false;
    WebPolicy web_policy;
    bool require_independent_judge = true;
    bool allow_hypotheses = false;
    std::vector<reasoner::InferenceRule> rules;

    // Per-mode engine inputs (same types as native_reasoner::ReasonerRequest).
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

struct ReasoningRoute {
    reasoner::ReasoningMode mode = reasoner::ReasoningMode::Deduction;
    bool explicit_mode = false;
    std::string reason = "auto:default-deduction";
};

// Deterministic routing. Explicit policy uses `explicit_mode`. Auto picks the
// first mode whose required inputs are present in this priority order:
// temporal, counterfactual, analogy, abduction, defeasible, deduction. The
// reason string records the deciding evidence.
ReasoningRoute route_reasoning(const ReasoningRequest & request);

struct ReasoningOutcome {
    Status status = Status::NoDataDisabled;
    std::string reason;
    ReasoningRoute route;
    reasoner::ReasoningResult result;
    bool engine_verified = false; // verify_reasoning_result(result)
    bool accepted = false;        // success class matches the routed mode
    std::string answer_class = "none";
    std::string answer_text;
    std::vector<std::string> citations;
    std::string receipt_sha256 = "none";
    std::string input_sha256 = "none";
    std::string certificate_digest = "none";
    std::string control = "none"; // matched control summary (never a win claim)
    std::uint32_t evidence_requests = 0;
    std::uint32_t web_requests = 0;
    std::string web_digest = "none";
    std::string web_status = "NODATA:not-requested";
    std::string canonical_json;
    std::string outcome_sha256 = "none";
};

// Evidence / citation policy hooks. Returning false vetoes the item and the
// reasoning outcome fails closed (NODATA for a missing span, RED for a vetoed
// citation). `why` must be a typed reason.
using EvidenceHook = std::function<bool(const EvidenceChunk & chunk,
                                        std::string & why)>;
using CitationHook =
        std::function<bool(const std::vector<std::string> & citations,
                           std::string & why)>;

struct ReasoningHooks {
    EvidenceHook evidence;
    CitationHook citation;
    WebSearchFn web_search;
};

// Runs the routed native reasoner over `index` evidence. In deduction mode the
// workspace index is the local evidence provider and `hooks.web_search` (only
// when request.allow_web) is the untrusted web provider behind run_web_search.
// In non-deductive modes the corresponding mode inputs are the engine input and
// no evidence/web callback is invoked.
//
// The result is accepted only when run_reasoner returns OK, the mode receipt /
// certificate verifies and the epistemic class matches the mode:
//   deduction -> verified | hypothesis-verified
//   abduction -> hypothesis-verified
//   counterfactual -> counterfactual-evaluated
//   analogy -> analogy-mapped
//   defeasible -> defeasible-concluded
//   temporal -> temporal-evaluated
// Anything else is a typed absence/refusal; answer_text stays empty.
ReasoningOutcome run_native_reasoning(const ReasoningRequest & request,
                                     const WorkspaceIndex * index,
                                     const ReasoningHooks & hooks);

std::string reasoning_outcome_canonical_json(const ReasoningOutcome & outcome);
// Recomputes outcome_sha256 and checks the internal reasoner artifact.
bool verify_reasoning_outcome(const ReasoningOutcome & outcome);

} // namespace workspace
} // namespace cyber_llama
