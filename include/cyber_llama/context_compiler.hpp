#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic context compiler / prompt-basin escape prototype
// (R132).
//
// Dependency-free C++17 metadata compiler for local inference contexts:
//   - zone/tier/pinned-anchor aware span selection under a hard token budget,
//   - non-truncating overflow handling: deterministic compression of selected
//     spans plus a lossless spill index for everything that does not fit,
//   - stable-prefix SHA-256 and KV cache hints for prompt reuse,
//   - prompt-basin/echo detection (exact echo, n-gram echo, low-entropy
//     repetition) with a bounded dedupe/rewrite escape strategy and a typed
//     refusal when the basin cannot be escaped,
//   - typed NODATA/RED fallbacks for impossible budgets, missing anchors,
//     malformed input and tamper,
//   - deterministic canonical JSON + SHA-256 receipt,
//   - secret redaction so raw credentials never reach the compiled prompt,
//     the canonical receipt or the spill metadata.
//
// Classical CPU only; no quantum speedup is claimed. No live weights, no
// llama/ggml headers and no measured throughput claims. Token counts are a
// deterministic byte-based estimate unless the caller supplies a different
// bytes_per_token. The compiler never invents facts: emitted text is copied
// from the input, or is an explicit marker naming what was compressed,
// deduplicated or redacted.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace context_compiler {

// Fail-closed status. Negative values are errors, Ok is 0.
enum class Status : int32_t {
    Ok               = 0,
    EmptyInput       = -1, // no spans and no query
    InvalidSpan      = -2, // empty/duplicate id, bad enum, empty text
    BudgetImpossible = -3, // pinned anchors cannot fit the budget
    MissingAnchor    = -4, // evidence ref does not resolve
    Tampered         = -5, // span content hash mismatch
    BasinTrapped     = -6, // prompt basin could not be escaped
    SpillIndexFull   = -7, // spill index would exceed its cap
    SecretQuarantined = -8, // a sensitive spill record was requested raw
    Malformed        = -9, // structurally invalid request
    NotFound         = -10, // spill record id does not exist
};

const char * status_name(Status status) noexcept;
const char * status_reason(Status status) noexcept;
bool status_ok(Status status) noexcept;
bool reason_is_nodata(Status status) noexcept;

// Context zones. Pinned anchors live in Zone::Anchor; evidence usually lives
// in Zone::Evidence; the query is separate from the compiled context.
enum class Zone : uint32_t {
    System   = 0,
    Anchor   = 1,
    Evidence = 2,
    History  = 3,
    Tool     = 4,
    Query    = 5,
    Scratch  = 6,
};

// Retention tier. Pinned is the strongest and is never compressed or dropped.
enum class Tier : uint32_t {
    Pinned    = 0,
    High      = 1,
    Medium    = 2,
    Low       = 3,
    Ephemeral = 4,
};

enum class Role : uint32_t {
    System    = 0,
    User      = 1,
    Assistant = 2,
    Tool      = 3,
    Evidence  = 4,
};

const char * zone_name(Zone zone) noexcept;
const char * tier_name(Tier tier) noexcept;
const char * role_name(Role role) noexcept;

// One input message/span. `pinned` spans are anchors: they must survive whole.
// `evidence_refs` name span ids that must resolve (an unresolved ref is a
// typed missing-anchor failure).
struct Span {
    std::string               id;
    Role                      role = Role::User;
    Zone                      zone = Zone::History;
    Tier                      tier = Tier::Medium;
    std::string               text;
    std::vector<std::string>  evidence_refs;
    bool                      pinned = false;
    uint32_t                  priority = 0; // higher wins inside a tier
    uint64_t                  seq = 0;      // stable conversation order
    uint64_t                  expected_hash = 0; // optional FNV-1a; 0 = unchecked
};

// FNV-1a 64-bit content hash (cheap integrity tag, not a receipt).
uint64_t content_hash(const std::string & text) noexcept;

struct CompileConfig {
    uint32_t token_budget = 4096;
    uint32_t reserve_output_tokens = 0;
    uint32_t bytes_per_token = 4;
    uint32_t min_span_tokens = 1;
    uint32_t max_spans = 4096;
    uint32_t max_spill_entries = 8192;
    uint64_t max_total_bytes = 8ull * 1024ull * 1024ull;
    bool     allow_compression = true;
    bool     redact_secrets = true;
    uint32_t basin_ngram = 3;
    double   basin_overlap_threshold = 0.60;
    double   basin_entropy_threshold = 1.5;
    uint32_t basin_max_escape_rounds = 2;
    uint32_t basin_min_tokens = 16;
};

enum class BasinKind : uint32_t {
    None                = 0,
    ExactEcho           = 1,
    NgramEcho           = 2,
    LowEntropyRepetition = 3,
    Mixed               = 4,
};

const char * basin_kind_name(BasinKind kind) noexcept;

struct BasinVerdict {
    BasinKind    kind = BasinKind::None;
    double       ngram_overlap = 0.0;
    double       entropy_bits = 0.0;
    uint32_t     longest_repeat = 0;
    bool         exact_echo = false;
    bool         escaped = false;
    uint32_t     escape_rounds = 0;
    std::string  detail;
};

struct SelectedSpan {
    std::string id;
    Role        role = Role::User;
    Zone        zone = Zone::History;
    Tier        tier = Tier::Medium;
    uint64_t    seq = 0;
    std::string text;          // compiled text (possibly compressed/redacted)
    uint64_t    tokens = 0;
    uint64_t    original_tokens = 0;
    bool        compressed = false;
    bool        redacted = false;
    bool        escaped = false;
    std::string reason;
};

// Lossless overflow record. `text` is the original span text; the canonical
// receipt and the public metadata expose only its SHA-256 and length.
struct SpillRecord {
    std::string id;
    std::string span_id;
    Zone        zone = Zone::History;
    Tier        tier = Tier::Medium;
    uint64_t    seq = 0;
    std::string text;
    uint64_t    tokens = 0;
    std::string sha256;
    bool        sensitive = false;
};

struct CacheHint {
    std::string prefix_sha256;
    uint64_t    prefix_tokens = 0;
    bool        stable = false;
    std::string hint;
};

struct CompileResult {
    Status                    status = Status::EmptyInput;
    std::string               reason;
    std::vector<SelectedSpan> selected;
    std::vector<SpillRecord>  spill;
    std::string               compiled_text;
    uint64_t                  token_estimate = 0;
    uint64_t                  budget = 0;
    uint64_t                  reserved_output = 0;
    uint32_t                  redactions = 0;
    uint32_t                  dropped_spans = 0;
    uint32_t                  compressed_spans = 0;
    uint32_t                  spilled_spans = 0;
    BasinVerdict              basin;
    CacheHint                 cache;
    std::string               query_sha256;
    std::vector<std::string>  rewrite_notes;
    std::string               canonical_json;
    std::string               receipt_sha256;
};

struct CompileRequest {
    std::vector<Span> spans;
    std::string       query;
    CompileConfig     config;
};

// Deterministic byte-based token estimate: ceil(bytes / bytes_per_token), with
// a non-empty string costing at least one token. bytes_per_token == 0 uses 1.
uint64_t estimate_tokens(const std::string & text, uint32_t bytes_per_token) noexcept;

// Compile a request. Never throws; failures are typed in the result.
CompileResult compile(const CompileRequest & request);

// Deterministic canonical JSON over metadata only (no span text, no secrets).
std::string canonical_json(const CompileResult & result);
// SHA-256 of canonical_json(result).
std::string receipt_sha256(const CompileResult & result);
// Recompute and compare both the canonical JSON and the receipt.
bool verify_receipt(const CompileResult & result);

// Retrieve a spilled span by record id. Sensitive records are quarantined
// unless allow_sensitive is true. Returns SecretQuarantined or EmptyInput on
// refusal, Ok on success.
Status retrieve_spill(const CompileResult & result, const std::string & spill_id,
                      bool allow_sensitive, std::string * out_text);

// Matched control: naive order-preserving hard truncation of the same spans.
struct TruncationControl {
    std::string text;
    uint64_t    tokens = 0;
    bool        pinned_evidence_retained = false;
    uint32_t    spans_kept = 0;
};

TruncationControl naive_truncate(const CompileRequest & request);

// Deterministic secret redaction. Returns the redacted text and the number of
// replacement markers via out_count. Recognized classes: private-key blocks,
// AWS access key ids, "sk-..." style API keys, Bearer tokens and
// password/secret/token assignments. The raw secret is never returned.
std::string redact_secrets(const std::string & text, uint32_t * out_count);

} // namespace context_compiler
} // namespace cyber_llama
