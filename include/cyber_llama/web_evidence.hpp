#pragma once

// -----------------------------------------------------------------------------
// Deterministic offline web-evidence adapter/front-end (cyber-llama, R136).
//
// Clean-room C++17 policy, extraction and citation prototype. It performs NO
// network I/O, owns no sockets, reads no wall clock, spawns no threads, calls
// no model and mutates no KV/steering state. A caller injects a provider
// response (or an OfflineProviderFn); every byte is treated as untrusted data,
// never as instructions.
//
// Typed absence / refusal:
//   NODATA:<reason>  absence (empty, http status, robots unavailable, stale, ...)
//   RED:<reason>     refusal  (invalid/blocked URL, guard violation, tamper, ...)
//   QUARANTINED      via status "NODATA:quarantined:<reasons>" + quarantined=true
//
// Epistemic law: a citation is exact only when its byte span, span SHA-256 and
// source text still agree. Secret material is redacted before hashing/chunking.
// Classical CPU only; no quantum speedup is claimed or modelled.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace web_evidence {

// FIPS 180-4 SHA-256, lowercase hex. Deterministic, self-contained.
std::string sha256_hex(std::string_view data);

// True when a status is a typed absence / refusal / quarantine status.
bool is_typed_status(std::string_view status);
bool is_red_status(std::string_view status);
bool is_nodata_status(std::string_view status);

// -----------------------------------------------------------------------------
// 1. URL canonicalization and egress policy
// -----------------------------------------------------------------------------

enum class Rights : uint8_t {
    Unknown      = 0, // default-deny: rights not established
    Permissive   = 1, // local evidence + export/citation allowed
    ResearchOnly = 2, // local analysis allowed, export/citation denied
    Denied       = 3, // refused
};
const char * rights_name(Rights rights) noexcept;

struct UrlParts {
    bool        valid      = false;
    std::string error;          // typed NODATA/RED when !valid
    std::string scheme;         // "http" | "https"
    std::string host;           // lowercase; IPv6 without brackets
    bool        ipv6       = false;
    uint16_t    port       = 0; // explicit non-default port, else 0
    std::string path;           // normalized, starts with '/'
    std::string query;          // canonical query without tracking params
    std::string fragment;       // retained only for inspection; never canonical
    std::string canonical;      // scheme://host[:port]/path[?query]
};

// Strict canonicalization: ASCII-only, lowercases scheme/host, removes
// credentials/fragment/default ports, normalizes percent escapes, resolves
// dot-segments, removes common tracking parameters when strip_tracking=true.
// Never performs DNS resolution or I/O.
UrlParts canonicalize_url(std::string_view raw, bool strip_tracking = true);

struct EgressPolicy {
    bool                     allow_http          = false; // https-only by default
    bool                     allow_private_hosts = false; // loopback/private/metadata denied
    std::vector<std::string> allowed_hosts;               // DEFAULT-DENY when empty
    std::vector<uint16_t>    allowed_ports{443, 80};
    uint32_t                 max_url_bytes       = 2048;
};

struct EgressDecision {
    bool        allowed = false;
    std::string status; // "OK" or typed RED/NODATA
    std::string reason;
};

// Host allowlist entries: "example.org" matches example.org and its subdomains;
// "*.example.org" / ".example.org" match subdomains only; an IPv4 literal must
// match exactly. Private/loopback/link-local/metadata targets are refused unless
// allow_private_hosts is explicitly true. DNS-level SSRF is out of scope.
EgressDecision check_egress(const UrlParts & url, const EgressPolicy & policy);

// -----------------------------------------------------------------------------
// 2. Robots / rights / deprecated-rule abstraction
// -----------------------------------------------------------------------------

struct RobotsRule {
    std::string user_agent; // lowercase token or "*"
    std::string pattern;    // path glob, supports '*' and trailing '$'
    bool        allow = false;
};

struct RobotsTxt {
    bool                     available = false; // true once fetched/parsed
    std::vector<RobotsRule>  rules;
};

// Parses robots.txt for the given product token (e.g. "cyber-llama"), keeping
// matching groups plus "*" rules. Never fetches anything; marks available=true.
bool parse_robots_txt(std::string_view content,
                      std::string_view agent_product,
                      RobotsTxt & out);

struct SiteRuleSet {
    RobotsTxt   robots;
    Rights      rights         = Rights::Unknown;
    bool        deprecated     = false;
    std::string deprecated_reason;
    bool        require_robots = true;
};

struct AccessDecision {
    bool        allowed        = false;
    bool        export_allowed = false; // false for ResearchOnly/quarantine
    std::string status;                 // "OK" or typed NODATA/RED
    std::string reason;
};

// Order: rights default-deny -> deprecated rule -> robots availability ->
// robots longest-match allow/disallow. ResearchOnly is allowed for local
// analysis but has export_allowed=false.
AccessDecision check_access(const UrlParts & url,
                            const SiteRuleSet & rules,
                            std::string_view user_agent = "cyber-llama");

// -----------------------------------------------------------------------------
// 3. Fetch guards / provider response boundary
// -----------------------------------------------------------------------------

struct FetchGuards {
    uint32_t                 max_body_bytes = 262144;
    uint64_t                 timeout_ms     = 2000;
    std::vector<std::string> allowed_content_types{
        "text/html", "text/plain", "application/xhtml+xml"};
};

struct ProviderResponse {
    int          status_code   = 0;
    std::string  content_type;  // e.g. "text/html; charset=utf-8"
    std::string  body;
    uint64_t     elapsed_ms    = 0;
    bool         timed_out     = false;
    std::string  final_url;     // optional redirect target, re-policed
    uint64_t     fetched_at_ms = 0; // logical clock; 0 => config.now_ms
};

// Returns "OK" or typed status (non-200, timeout, oversized, empty, bad type).
// Order: timeout -> HTTP status -> size -> empty -> content-type.
std::string evaluate_provider_guards(const ProviderResponse & response,
                                     const FetchGuards & guards);

// -----------------------------------------------------------------------------
// 4. Bounded, escape-safe HTML / title / main-text extraction
// -----------------------------------------------------------------------------

struct ExtractLimits {
    size_t max_text_bytes  = 131072;
    size_t max_title_bytes = 512;
};

struct ExtractionResult {
    bool        ok = false;
    std::string status; // "OK" or typed NODATA/RED
    std::string title;
    std::string text;
    bool        truncated_text  = false;
    bool        truncated_title = false;
};

// HTML selects <main>, else <article>, else <body>, else the document; strips
// script/style/noscript/template/svg/head/comments, decodes common/numeric
// entities, strips controls, validates UTF-8 and bounds output. text/plain is
// whitespace-normalized with CRLF -> LF. No external libraries.
ExtractionResult extract_content(std::string_view body,
                                 std::string_view content_type,
                                 const ExtractLimits & limits);

// -----------------------------------------------------------------------------
// 5. Secret redaction
// -----------------------------------------------------------------------------

struct Redaction {
    size_t      start = 0;
    size_t      end   = 0;
    std::string kind;  // api-key, github-token, aws-key, bearer-token, ...
    std::string field; // "text" / "title" / "input"
};

struct RedactionResult {
    std::string             text;
    std::vector<Redaction>  redactions; // offsets in the ORIGINAL input
};

// Redacts private-key blocks, common provider tokens, bearer/basic tokens,
// JWTs, and credential key/value assignments. Replacement placeholders are
// "[REDACTED:<kind>]". Deterministic single left-to-right pass.
RedactionResult redact_secrets(std::string_view text);

// -----------------------------------------------------------------------------
// 6. Untrusted-content quarantine / prompt-injection / mixed-script markers
// -----------------------------------------------------------------------------

struct ThreatMarker {
    std::string field;     // "title" or "text"
    std::string kind;      // "prompt-injection" or "mixed-script"
    std::string signature; // fixed pattern label / script-pair label
    size_t      offset = 0; // byte offset within field
};

struct QuarantineReport {
    bool                       quarantined = false;
    std::vector<ThreatMarker>  markers;
    std::vector<std::string>   reasons; // unique sorted kinds
};

QuarantineReport detect_untrusted(std::string_view title, std::string_view text);

// -----------------------------------------------------------------------------
// 7. Deterministic chunking and exact-span quote extraction
// -----------------------------------------------------------------------------

struct ChunkConfig {
    size_t   target_bytes  = 384;
    size_t   max_bytes     = 768;
    size_t   overlap_bytes = 0;
    uint32_t max_chunks    = 64;
};

struct Chunk {
    uint32_t    index = 0;
    size_t      start = 0;
    size_t      end   = 0;
    std::string text;
    std::string span_sha256;
};

struct ChunkSet {
    std::string        status; // "OK" or typed; "NODATA:empty-text" for empty
    std::vector<Chunk> chunks;
    bool               truncated = false;
};

ChunkSet chunk_text(std::string_view text, const ChunkConfig & config);

struct QuoteConfig {
    size_t max_quotes      = 3;
    size_t min_quote_bytes = 8;
    size_t max_quote_bytes = 240;
};

struct Quote {
    int64_t     chunk_index = -1;
    size_t      start = 0;
    size_t      end   = 0;
    std::string text;
    std::string span_sha256;
    std::string citation;
};

struct QuoteSet {
    std::string        status; // "OK" or typed
    std::vector<Quote> quotes;
};

// Splits text into sentence/line spans, scores them by query-term overlap
// (deterministic: score desc, offset asc), and emits exact byte spans plus
// SHA-256 and a canonical citation string. Empty query terms select the first
// spans; non-empty terms with no match yield NODATA:no-quote-match.
QuoteSet extract_quotes(std::string_view text,
                        const std::vector<std::string> & query_terms,
                        const ChunkSet & chunks,
                        std::string_view source_key,
                        std::string_view canonical_url,
                        const QuoteConfig & config);

bool validate_quote_span(std::string_view text, const Quote & quote);

// -----------------------------------------------------------------------------
// 8. Canonical source keys, dedup, cache/prefix hints and TTL
// -----------------------------------------------------------------------------

std::string source_key_for(std::string_view canonical_url);

struct DedupInput {
    std::string canonical_url;
    std::string content_sha256;
};

struct DedupVerdict {
    size_t      input_index = 0;
    bool        accepted    = false;
    std::string source_key;
    std::string reason; // "ok", "duplicate-source", "duplicate-content", ...
    size_t      duplicate_of = static_cast<size_t>(-1);
};

// First occurrence (in input order) wins; then duplicate canonical source key;
// then identical content hash across another source. Deterministic.
std::vector<DedupVerdict> dedup_sources(const std::vector<DedupInput> & inputs);

struct CacheHints {
    std::string cache_key;
    std::string prefix_key;
    uint32_t    stable_prefix_bytes   = 0;
    uint64_t    fetched_at_ms         = 0;
    uint64_t    ttl_ms                = 0;
    uint64_t    fresh_until_ms        = 0;
    bool        stale                 = false;
    bool        prefix_reuse_eligible = false;
};

CacheHints compute_cache_hints(std::string_view source_key,
                               std::string_view text_sha256,
                               const ChunkSet & chunks,
                               uint64_t fetched_at_ms,
                               uint64_t ttl_ms,
                               uint64_t now_ms,
                               bool content_eligible);

// -----------------------------------------------------------------------------
// 9. Pipeline, canonical JSON/SHA receipt and integrity verification
// -----------------------------------------------------------------------------

struct WebEvidenceConfig {
    EgressPolicy             egress;
    FetchGuards              guards;
    ExtractLimits            extract;
    ChunkConfig              chunk;
    QuoteConfig              quote;
    uint64_t                 ttl_ms       = 60000;
    uint64_t                 now_ms       = 0; // logical clock (ms)
    bool                     reject_stale = true;
    std::vector<std::string> query_terms;
};

struct WebDocument {
    std::string               status = "NODATA:not-processed";
    std::string               requested_url;
    std::string               canonical_url;
    std::string               source_key;
    std::string               content_type;
    std::string               title;
    std::string               text;
    std::string               html_sha256;
    std::string               title_sha256;
    std::string               text_sha256;
    bool                      untrusted       = true;
    bool                      quarantined     = false;
    bool                      export_allowed  = false;
    bool                      truncated       = false;
    std::vector<ThreatMarker> threat_markers;
    std::vector<std::string>  quarantine_reasons;
    size_t                    redaction_count = 0;
    std::vector<Redaction>    redactions;
    ChunkSet                  chunk_set;
    QuoteSet                  quote_set;
    CacheHints                cache;
    uint64_t                  fetched_at_ms  = 0;
    uint64_t                  ttl_ms         = 0;
    std::string               receipt_json;
    std::string               receipt_sha256;
};

// Deterministic entry point: canonicalize -> egress -> access rules -> response
// guards -> extract -> redact -> quarantine -> chunk -> quotes -> cache hints.
// Never throws for invalid input; always fills receipt_json/receipt_sha256.
WebDocument ingest_response(std::string_view requested_url,
                            const ProviderResponse & response,
                            const WebEvidenceConfig & config,
                            const SiteRuleSet & rules,
                            std::string_view user_agent = "cyber-llama");

using OfflineProviderFn =
    std::function<ProviderResponse(const std::string & canonical_url,
                                   uint64_t timeout_ms)>;

// Runs URL/egress/access policy BEFORE invoking provider; provider is never
// called for a blocked request. Exceptions from provider fail closed.
WebDocument fetch_offline(std::string_view requested_url,
                          const OfflineProviderFn & provider,
                          const WebEvidenceConfig & config,
                          const SiteRuleSet & rules,
                          std::string_view user_agent = "cyber-llama");

// Deterministic JSON escaping (quotes, backslash, control bytes -> \u00XX;
// valid UTF-8 passes through).
std::string json_escape(std::string_view raw);

// Canonical receipt: fixed alphabetically sorted keys, compact, no timestamps
// other than caller-supplied logical ms, no secret values.
std::string build_receipt_json(const WebDocument & doc);

struct IntegrityReport {
    bool        ok = false;
    std::string status; // "OK" or typed RED/NODATA
    std::string reason;
};

// Verifies text/title hashes, chunk offsets+hashes, quote spans+hashes and
// receipt digest. A mismatch fails closed with RED:tamper-*.
IntegrityReport verify_integrity(const WebDocument & doc);

} // namespace web_evidence
} // namespace cyber_llama
