#pragma once

// -----------------------------------------------------------------------------
// Deterministic search query planner / ranker prototype (cyber-llama, R207).
//
// Clean-room C++17 policy layer for web/workspace retrieval. It performs NO
// network I/O, owns no sockets, reads no wall clock, spawns no threads, calls
// no model and mutates no KV/steering state. Callers inject provider adapters
// (an offline synthetic fake is provided). All results and queries are treated
// as untrusted data: secrets and prompt-injection markers are rejected fail
// closed. Classical CPU only; no quantum speedup is claimed or modelled.
//
// Typed absence / refusal:
//   NODATA:<reason>  absence (empty query, no evidence, budget, all filtered)
//   RED:<reason>     refusal  (secret/injection guard, tamper, conflict, ...)
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace search_plan {

// FIPS 180-4 SHA-256, lowercase hex. Deterministic, self-contained.
std::string sha256_hex(std::string_view data);

// Deterministic JSON string escaping (compact, no locale dependence).
std::string json_escape(std::string_view raw);

// True when a status string is a typed absence / refusal status.
bool is_nodata_status(std::string_view status);
bool is_red_status(std::string_view status);
bool is_typed_status(std::string_view status);

// -----------------------------------------------------------------------------
// 1. Normalization and untrusted-input guards
// -----------------------------------------------------------------------------

// ASCII lower-case fold, non-alphanumeric bytes treated as separators,
// whitespace collapsed, trimmed. Locale-independent.
std::string normalize_text(std::string_view raw);

struct GuardMarker {
    std::string field;     // "query", "url", "title" or "text"
    std::string kind;      // "secret" or "injection"
    std::string signature; // fixed pattern label, never the secret value
    size_t      offset = 0;
    size_t      length = 0;
};

struct GuardReport {
    bool                      blocked       = false;
    bool                      has_secret    = false;
    bool                      has_injection = false;
    std::vector<GuardMarker>  markers;
    std::vector<std::string>  reasons; // unique sorted "kind:signature"
};

// Scans untrusted text for secret material and prompt-injection markers.
// Offsets/lengths refer to the input. No secret value is stored in a marker.
GuardReport scan_text_guard(std::string_view field, std::string_view text);

// Replaces guarded ranges with "[REDACTED:<kind>:<signature>]".
std::string redact_guarded(std::string_view text, const GuardReport & report);

// -----------------------------------------------------------------------------
// 2. Typed query decomposition / rewriting / entity extraction
// -----------------------------------------------------------------------------

enum class SubqueryKind : uint8_t {
    Primary = 0,
    Clause  = 1,
    Entity  = 2,
    Phrase  = 3,
    Compact = 4,
    Recency = 5,
};
const char * subquery_kind_name(SubqueryKind kind) noexcept;

struct PlannedSubquery {
    uint32_t                 id       = 0;
    SubqueryKind             kind     = SubqueryKind::Primary;
    std::string              text; // normalized retrieval text
    std::string              digest; // sha256(kind + "\n" + text)
    std::vector<std::string> tokens;
    std::vector<std::string> terms; // content terms (stop words removed)
    bool                     required = false;
};

struct PlannerConfig {
    uint32_t max_queries              = 6;
    uint32_t max_query_bytes          = 512;
    double   subquery_overlap_threshold = 0.90; // token-set Jaccard
    uint32_t max_entities             = 4;
    uint32_t max_phrases              = 3;
    uint32_t max_clauses              = 3;
    bool     generate_rewrites        = true;
};

struct QueryPlan {
    std::string status = "OK"; // "OK" | "NODATA:empty-query" | "RED:..."
    std::string original;      // redacted when blocked
    std::string normalized;    // normalized clean query (directives removed)
    std::vector<std::string> tokens;          // normalized query tokens
    std::vector<std::string> terms;           // sorted unique content terms
    std::vector<std::string> entities;        // normalized entity keys, in order
    std::vector<std::string> phrases;         // normalized quoted phrases
    std::vector<std::string> site_filters;    // from "site:<domain>" directives
    std::vector<std::string> exclude_terms;   // from "-term" / "exclude:term"
    bool                     recency_intent = false;
    std::string              recency_reason;  // "keyword:latest", "year:2026", ...
    std::vector<PlannedSubquery> subqueries;
    struct DroppedSubquery {
        std::string  text;
        SubqueryKind kind = SubqueryKind::Primary;
        std::string  reason; // "duplicate-text", "overlap", "max-queries", ...
    };
    std::vector<DroppedSubquery> dropped;
    std::vector<GuardMarker>     guard_markers;
    std::string digest; // canonical SHA-256 of the plan
};

QueryPlan plan_query(std::string_view raw,
                     const PlannerConfig & config = PlannerConfig{});
std::string compute_plan_digest(const QueryPlan & plan);

// -----------------------------------------------------------------------------
// 3. URL canonicalization, rights and source/domain/recency policy
// -----------------------------------------------------------------------------

enum class SearchRights : uint8_t {
    Unknown      = 0, // default-deny
    Permissive   = 1, // analysis + citation/export allowed
    ResearchOnly = 2, // optional local analysis, export denied
    Denied       = 3,
};
const char * rights_name(SearchRights rights) noexcept;

enum class ProviderKind : uint8_t { Workspace = 0, Web = 1, Tool = 2 };
const char * provider_kind_name(ProviderKind kind) noexcept;

struct CanonicalUrl {
    bool        valid = false;
    std::string error; // typed NODATA/RED when !valid
    std::string scheme;
    std::string host; // lowercase, no port
    std::string path;
    std::string query; // tracking params removed, sorted
    std::string canonical;
};

// Strict offline canonicalization. Supports https (and http only when
// allow_http), workspace:// and tool://. Rejects credentials, whitespace,
// control bytes, private/loopback/metadata hosts for web schemes, fragments and
// non-default ports. Never performs DNS or I/O.
CanonicalUrl canonicalize_url(std::string_view raw, bool allow_http = false);

bool is_private_host(std::string_view host);
bool domain_matches(std::string_view host, std::string_view pattern);
bool url_allowed_for_provider(const CanonicalUrl & url,
                              ProviderKind kind,
                              bool allow_http);

// -----------------------------------------------------------------------------
// 4. Search provider adapter interface and offline synthetic fake
// -----------------------------------------------------------------------------

struct SearchRequest {
    std::string              provider;
    ProviderKind             kind = ProviderKind::Web;
    std::string              query_text;
    std::string              subquery_digest;
    std::string              plan_digest;
    uint32_t                 max_results = 0;
    uint32_t                 max_bytes   = 0;
    uint64_t                 timeout_ms  = 0;
    std::vector<std::string> site_filters;
    std::vector<std::string> exclude_terms;
};

struct SearchHit {
    std::string  id;
    std::string  url;
    std::string  title;
    std::string  snippet;
    std::string  text;
    uint64_t     published_ms = 0;
    SearchRights rights       = SearchRights::Unknown;
    int64_t      provider_score = 0;
    uint32_t     bytes = 0; // optional assertion; validated against content size
    std::string  content_sha256; // optional assertion; validated against text
    std::string  claim_key;
    std::string  claim_value;
};

struct SearchResponse {
    std::string              status = "OK";
    std::vector<SearchHit>   hits;
    uint32_t                 bytes_returned = 0;
    uint64_t                 elapsed_ms     = 0;
    std::string              provider_name;
};

using SearchProviderFn = std::function<SearchResponse(const SearchRequest &)>;

struct SearchProviderAdapter {
    std::string      name;
    ProviderKind     kind = ProviderKind::Web;
    SearchProviderFn query;
};

// Synthetic in-memory fixture document for the offline fake. Clearly synthetic.
struct SyntheticDoc {
    std::string  id;
    std::string  url;
    std::string  title;
    std::string  text;
    uint64_t     published_ms = 0;
    SearchRights rights       = SearchRights::Permissive;
    int64_t      provider_score = 0;
    std::string  content_sha256; // empty => hash(text) computed by provider
    std::string  claim_key;
    std::string  claim_value;
};

struct OfflineProviderOptions {
    std::string              name = "offline-synthetic";
    ProviderKind             kind = ProviderKind::Web;
    std::vector<SyntheticDoc> docs;
    uint64_t                 elapsed_ms = 1;
    std::string              forced_status; // non-empty => return with no hits
    bool                     throw_exception = false;
};

// Deterministic lexical synthetic provider. Never touches the network.
SearchProviderAdapter make_offline_provider(OfflineProviderOptions options);

// -----------------------------------------------------------------------------
// 5. Search pipeline, ranking, citations, conflicts and typed receipts
// -----------------------------------------------------------------------------

struct SearchBudget {
    uint32_t max_queries          = 6;
    uint32_t max_provider_calls   = 8;
    uint32_t max_results          = 8;
    uint32_t max_results_per_query = 4;
    uint32_t max_bytes            = 65536;
    uint64_t max_time_ms          = 250;
};

struct SpanConfig {
    uint32_t max_spans_per_result = 2;
    size_t   min_span_bytes       = 8;
    size_t   max_span_bytes       = 240;
    bool     require_term_match   = true;
};

struct EvidenceSpan {
    size_t                   start = 0;
    size_t                   end   = 0; // exclusive, byte offsets into result.text
    std::string              text;
    std::string              span_sha256;
    double                   relevance = 0.0;
    std::vector<std::string> matched_terms;
};

struct SearchResult {
    std::string  id;
    std::string  provider;
    ProviderKind source_kind = ProviderKind::Web;
    std::string  subquery_digest;
    std::string  canonical_url;
    std::string  domain;
    std::string  title;
    std::string  snippet;
    std::string  text;
    std::string  normalized_text;
    std::string  content_sha256; // sha256(text)
    std::string  title_sha256;   // sha256(title)
    SearchRights rights = SearchRights::Unknown;
    bool         export_allowed  = false;
    uint64_t     published_ms    = 0;
    uint64_t     fetched_ms      = 0; // logical clock config.now_ms
    uint32_t     bytes           = 0;
    double       relevance       = 0.0;
    double       freshness       = 0.0;
    double       trust           = 0.0;
    double       base_score      = 0.0;
    double       final_score     = 0.0; // after diversity penalties
    std::vector<std::string> matched_terms;
    std::string  claim_key;
    std::string  claim_value;
    std::vector<EvidenceSpan> spans;
};

using EvidenceSpanHook =
    std::function<std::vector<EvidenceSpan>(const SearchResult &,
                                            const QueryPlan &,
                                            const SpanConfig &)>;

struct SearchConfig {
    SearchBudget budget;
    PlannerConfig planner;
    std::vector<std::string> allowed_domains; // empty => any
    std::vector<std::string> blocked_domains;
    bool   allow_http           = false;
    bool   allow_workspace      = true;
    bool   allow_web            = true;
    bool   allow_tool           = false;
    bool   allow_research_only  = false;
    uint64_t now_ms             = 0; // logical clock; 0 disables staleness age
    uint64_t max_age_ms         = 0; // 0 disables age filter
    bool   require_published    = false;
    double min_relevance        = 0.01;
    double near_duplicate_jaccard = 0.85;
    uint32_t max_per_domain     = 0; // 0 => only penalty, no hard cap
    double w_relevance          = 0.65;
    double w_freshness          = 0.15;
    double w_trust              = 0.20;
    double domain_repetition_penalty   = 0.10;
    double provider_repetition_penalty = 0.03;
    double freshness_half_life_ms      = 2592000000.0; // 30 days
    double unknown_freshness           = 0.20;
    SpanConfig span;
    // Optional evidence-span hook. Empty => built-in deterministic extractor.
    EvidenceSpanHook span_hook;
};

enum class Disposition : uint8_t {
    Accepted = 0,
    RejectedDuplicate,
    RejectedRights,
    RejectedDomain,
    RejectedStale,
    RejectedUrl,
    RejectedTamper,
    RejectedInjection,
    RejectedSecret,
    RejectedLowRelevance,
    RejectedEmpty,
    RejectedConflict,
    RejectedBudget,
    RejectedDiversity,
};
const char * disposition_name(Disposition disposition) noexcept;

struct RejectedResult {
    size_t       input_index = 0;
    std::string  id;
    std::string  provider;
    std::string  url;
    Disposition  disposition = Disposition::Accepted;
    std::string  reason;
};

struct ConflictRecord {
    std::string claim_key;
    std::vector<std::string> values;     // sorted unique normalized values
    std::vector<std::string> result_ids; // candidate ids in encounter order
    std::string status;                  // "RED:conflict:<claim_key>"
};

struct Citation {
    std::string label; // "[1]", "[2]", ...
    std::string result_id;
    std::string source_url;
    std::string title;
    size_t      start = 0;
    size_t      end   = 0;
    std::string quote;
    std::string span_sha256;
    double      relevance = 0.0;
    bool        export_allowed = false;
};

struct ProviderCallRecord {
    std::string  provider;
    ProviderKind kind = ProviderKind::Web;
    std::string  subquery_digest;
    std::string  status;
    uint32_t     hits       = 0;
    uint32_t     bytes      = 0;
    uint64_t     elapsed_ms = 0;
};

struct SearchRunResult {
    QueryPlan plan;
    std::string status = "NODATA:not-run";
    std::vector<ProviderCallRecord> provider_calls;
    std::vector<SearchResult>       results;   // ranked, accepted
    std::vector<RejectedResult>     rejected;
    std::vector<ConflictRecord>     conflicts;
    std::vector<Citation>           citations;
    uint32_t results_returned = 0;
    uint32_t bytes_collected  = 0;
    uint32_t hits_seen        = 0;
    uint64_t elapsed_ms       = 0;
    bool     budget_exhausted = false;
    std::string receipt_json;
    std::string receipt_sha256;
};

struct SearchRunRequest {
    std::string query;
    std::vector<SearchProviderAdapter> providers;
    SearchConfig config;
};

// Deterministic entry point:
//   plan query -> guard -> provider calls within budget/filters -> normalize,
//   guard, validate, dedup -> conflict fail-closed -> relevance/freshness/trust
//   ranking with source diversity -> evidence spans/citations -> receipt.
SearchRunResult run_search_plan(const SearchRunRequest & request);

// Default deterministic sentence/line evidence span extractor.
std::vector<EvidenceSpan> extract_evidence_spans(const SearchResult & result,
                                                 const QueryPlan & plan,
                                                 const SpanConfig & config);

bool verify_span(const SearchResult & result, const EvidenceSpan & span);
bool verify_citation(const SearchResult & result, const Citation & citation);
bool verify_search_result(const SearchResult & result,
                          std::string * reason = nullptr);

std::string build_receipt_json(const SearchRunResult & result);

struct IntegrityReport {
    bool        ok = false;
    std::string status; // "OK" or typed RED
    std::string reason;
};

IntegrityReport verify_receipt(const SearchRunResult & result);
IntegrityReport verify_run(const SearchRunResult & result);

} // namespace search_plan
} // namespace cyber_llama
