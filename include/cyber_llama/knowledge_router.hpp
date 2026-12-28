#pragma once

// -----------------------------------------------------------------------------
// Deterministic grounded knowledge router (cyber-llama, clean-room).
//
// This module is a pure C++17 policy/evidence layer. It performs no network
// I/O, owns no sockets, calls no model, and mutates no KV or steering state.
// Callers inject retrieval adapters; the router bounds calls/bytes/candidates,
// validates provenance, rights and content hashes, resolves duplicate/conflict
// classes fail-closed, emits deterministic digests and cache/prefix keys, and
// produces a plan-only subspace steering descriptor for the host to apply.
//
// Epistemic law: only evidence that survives validation, conflict grouping and
// citation checks may back a FACT. Everything else is INCONCLUSIVE or typed
// NODATA:<reason>. Absence is never represented as a zero or an empty success.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace knowledge {

// SHA-256 helper used for content binding, citations and canonical digests.
std::string sha256_hex(std::string_view data);

// -----------------------------------------------------------------------------
// 1. Query normalization
// -----------------------------------------------------------------------------

// ASCII fold to lowercase, punctuation treated as separators, whitespace
// collapsed to single spaces, trimmed. Deterministic and locale-independent.
std::string normalize_text(std::string_view raw);

struct NormalizedQuery {
    std::string original;
    std::string normalized;
    std::vector<std::string> tokens; // order preserved, stop words removed
    std::vector<std::string> terms;  // sorted unique retrieval terms
    std::string digest;
};

NormalizedQuery normalize_query(std::string_view raw);

// -----------------------------------------------------------------------------
// 2. Evidence model and retrieval adapter interface
// -----------------------------------------------------------------------------

enum class Rights : uint8_t {
    Unknown      = 0,
    Permissive   = 1,
    ResearchOnly = 2,
    Denied       = 3,
};
const char * rights_name(Rights rights) noexcept;

enum class SourceKind : uint8_t {
    WorkspaceKG = 0,
    Web         = 1,
    BiTemporal  = 2,
    Parametric  = 3,
    Tool        = 4,
};
const char * source_kind_name(SourceKind kind) noexcept;

// A candidate offered by an adapter. `content_sha256` MUST equal
// sha256_hex(text). `source_uri` must be a non-empty URI without whitespace;
// Web candidates additionally require an https:// URI. `claim_value` defaults
// to text when empty. `valid_to_ns == 0` means open-ended.
struct EvidenceCandidate {
    std::string id;
    std::string source_uri;
    std::string title;
    std::string text;
    std::string claim_key;
    std::string claim_value;
    SourceKind  source                = SourceKind::WorkspaceKG;
    Rights      rights                = Rights::Unknown;
    uint64_t    valid_from_ns         = 0;
    uint64_t    valid_to_ns           = 0;
    bool        verifiable_ground_truth = false;
    double      confidence            = 0.5;
    int64_t     score_hint            = 0;
    bool        quarantined           = false;
    std::string quarantine_reason;
    std::string content_sha256;
};

struct AdapterRequest {
    NormalizedQuery query;
    uint32_t        max_results = 0;
    uint32_t        max_bytes   = 0;
};

struct AdapterResult {
    std::vector<EvidenceCandidate> candidates;
    std::string                    nodata;       // optional typed absence
    uint32_t                       bytes_fetched = 0;
};

using AdapterFn = std::function<AdapterResult(const AdapterRequest &)>;

enum class AdapterKind : uint8_t {
    Local = 0,
    Web   = 1,
    Tool  = 2,
};
const char * adapter_kind_name(AdapterKind kind) noexcept;

struct AdapterSpec {
    AdapterKind kind = AdapterKind::Local;
    std::string name;
    AdapterFn   fn;
};

// -----------------------------------------------------------------------------
// 3. Routing policy, dispositions, conflicts, citations and cache hints
// -----------------------------------------------------------------------------

struct RetrievalBudget {
    uint32_t max_calls      = 4;
    uint32_t max_web_calls  = 1;
    uint32_t max_tool_calls = 1;
    uint32_t max_candidates = 16;
    uint32_t max_bytes      = 65536;
};

struct RouterConfig {
    RetrievalBudget budget;
    uint32_t max_evidence       = 8;
    uint32_t max_evidence_bytes = 8192;
    double   min_confidence     = 0.0;
    uint64_t now_ns             = 0; // logical clock; 0 disables staleness checks
    bool     reject_stale       = true;
};

struct RouteRequest {
    std::string               query_text;
    std::vector<AdapterSpec>  adapters;
    RouterConfig              config;
};

enum class EvidenceDisposition : uint8_t {
    Accepted            = 0,
    RejectedNoProvenance = 1,
    RejectedRights      = 2,
    RejectedTampered    = 3,
    Quarantined         = 4,
    RejectedConflict    = 5,
    RejectedStale       = 6,
    RejectedBudget      = 7,
    RejectedPolicy      = 8,
    RejectedDuplicate   = 9,
};
const char * disposition_name(EvidenceDisposition d) noexcept;

struct EvidenceRecord {
    EvidenceCandidate   candidate;
    EvidenceDisposition disposition = EvidenceDisposition::Accepted;
    std::string         reason;
    std::string         citation;
    std::string         digest;
};

struct CacheHints {
    std::string query_key;
    std::string evidence_context_key;
    std::string kv_prefix_key;
    bool        prefix_reuse_eligible   = false;
    bool        evidence_reuse_eligible = false;
    uint32_t    stable_prefix_bytes     = 0;
    std::string nodata;
};

struct RoutingStats {
    uint32_t adapters_called = 0;
    uint32_t local_calls     = 0;
    uint32_t web_calls       = 0;
    uint32_t tool_calls      = 0;
    uint32_t offered         = 0;
    uint32_t accepted        = 0;
    uint32_t rejected        = 0;
    uint32_t quarantined     = 0;
    uint32_t conflicts       = 0;
    uint32_t bytes_fetched   = 0;
};

struct RoutingResult {
    NormalizedQuery              query;
    std::vector<EvidenceRecord>  records;   // all offered candidates, sorted
    std::vector<std::string>     conflicts; // conflicting claim keys
    std::vector<std::string>     citations; // unique accepted citations
    std::vector<std::string>     nodata;    // typed NODATA:<reason> lines
    CacheHints                   cache;
    RoutingStats                 stats;
    std::string                  digest;
};

std::string format_citation(const EvidenceCandidate &candidate);

struct CitationValidation {
    bool        valid = false;
    std::string reason;
};
CitationValidation validate_citation(std::string_view citation,
                                     const EvidenceCandidate &candidate);

RoutingResult route_knowledge(const RouteRequest &request);

// Convenience accessors over a routing result.
std::vector<const EvidenceRecord *> accepted_records(const RoutingResult &result);
bool has_conflict(const RoutingResult &result, std::string_view claim_key);

// -----------------------------------------------------------------------------
// 4. Plan-only activation / subspace steering descriptor (no model mutation)
// -----------------------------------------------------------------------------

struct SteeringPlanConfig {
    uint32_t    n_layer       = 1;
    uint32_t    il_start      = 0;
    uint32_t    il_end        = 0;
    uint32_t    basis_count   = 1;     // 1..64
    double      max_norm_ratio = 0.05; // clamped to [0, 0.15]
    std::string target_claim_key;      // empty = all accepted claims
};

struct SteeringPlan {
    bool        valid         = false;
    bool        plan_only     = true;
    bool        mutates_model = false;
    uint32_t    il_start      = 0;
    uint32_t    il_end        = 0;
    uint32_t    basis_count   = 0;
    double      max_norm_ratio = 0.0;
    std::string target_claim_key;
    std::vector<std::string> evidence_digests;
    std::string direction_sha256; // descriptor digest, not a model vector
    std::string host_seam;
    std::string nodata;
    std::string digest;
};

SteeringPlan build_steering_plan(const RoutingResult &result,
                                 const SteeringPlanConfig &config = {});

// -----------------------------------------------------------------------------
// 5. Grounded answer composition policy
// -----------------------------------------------------------------------------

enum class EpistemicClass : uint8_t {
    Fact         = 0,
    Inconclusive = 1,
    NoData       = 2,
};
const char * epistemic_class_name(EpistemicClass c) noexcept;

struct ClaimRequest {
    std::string claim_key;
    std::string text;
    std::string value; // optional; when non-empty must match accepted evidence
};

struct AnswerRequest {
    std::string                question;
    std::vector<ClaimRequest>  claims; // empty = derive claims from evidence
};

struct AnswerPolicy {
    uint32_t max_claims      = 4;
    uint32_t max_answer_bytes = 4096;
    bool     include_citations = true;
};

struct ComposedClaim {
    std::string                claim_key;
    std::string                text;
    std::string                value;
    EpistemicClass             cls = EpistemicClass::Inconclusive;
    std::vector<std::string>   evidence_ids;
    std::vector<std::string>   citations;
    double                     confidence = 0.0;
    std::string                note;
    std::string                digest;
};

struct ComposedAnswer {
    EpistemicClass             overall = EpistemicClass::NoData;
    bool                       grounded = false;
    std::string                text;
    std::vector<ComposedClaim> claims;
    std::vector<std::string>   citations;
    std::vector<std::string>   nodata;
    std::string                digest;
};

ComposedAnswer compose_grounded_answer(const AnswerRequest &request,
                                       const RoutingResult &routed,
                                       const AnswerPolicy &policy = {});

} // namespace knowledge
} // namespace cyber_llama
