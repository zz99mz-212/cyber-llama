#pragma once

// -----------------------------------------------------------------------------
// Deterministic fuzzy / content-defined KV prefix reuse (clean-room, R192).
//
// Problem: KV prefill is the expensive part of serving a long system prefix or a
// slightly edited prompt. Exact block caches only help when a token block is
// byte-identical; a one-token edit shifts every downstream block. This module
// adds a content-defined, sketch-assisted reuse policy on top of exact matching:
//
//   1. Content-defined chunking (FastCDC-like gear rolling hash, normalized
//      chunking, min/avg/max bounds) so a small edit only disturbs the chunk
//      that contains it and boundaries resynchronise afterwards.
//   2. Per-chunk sketches: a K-permutation MinHash signature over token
//      3-gram shingles (Jaccard estimate) and a 64-bit SimHash (Hamming
//      distance). These only *nominate* candidates; they never authorise reuse.
//   3. Exact verification before reuse: the nominated block's content is
//      re-hashed against its recorded SHA-256 key and the requested tokens are
//      compared token by token. Reuse is limited to the verified common prefix,
//      because KV for a token is only valid if every token before it matches.
//   4. A similarity threshold and an optional top-1/top-2 margin gate the
//      nomination; ties or near-ties are refused as ambiguous instead of
//      guessed.
//
// Laws encoded here:
//   - Approximate similarity never reuses KV. Only verified exact token
//     identity does. A nominated-but-unverified block is counted as a
//     would-be false reuse, never served.
//   - Tenant, session (optionally) and rights isolation: a block is only
//     considered inside its own tenant; a same-content block owned by another
//     tenant is a typed RED:cross-tenant refusal, never a read. Rights are
//     default-deny; "UnknownQuarantine" material is never reused.
//   - Pinned and evidence blocks are never approximated (only an exact full
//     content match may reuse them) and are never evicted.
//   - Collision / tamper rejection: every entry carries a SHA-256 content key
//     and an outer seal over its metadata. A stored block that no longer
//     matches its key is RED:tamper; a key match with different content is
//     RED:hash-collision (classifier row; a real SHA-256 collision is
//     infeasible to forge and is exercised as a truth table).
//   - Bounded: entry capacity and a modelled byte budget; deterministic LRU or
//     priority-then-LRU eviction with id tie-breaks (never address order).
//   - Every outcome is typed (OK/MISS/NODATA/RED) and the cache state has a
//     canonical, sorted-key receipt sealed with SHA-256, so identical operation
//     sequences produce identical receipts on any run.
//
// This is a classical scalar CPU algorithm. No quantum algorithm, speedup or
// hardware claim is made, and no claim is made about model quality: the cache
// models reusable KV bytes, it does not allocate llama.cpp cells itself.
//
// Dependencies: C++17 standard library only. No llama/ggml header.
// -----------------------------------------------------------------------------

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyber_llama {
namespace fuzzy_prefix {

// -----------------------------------------------------------------------------
// Limits and constants
// -----------------------------------------------------------------------------

constexpr size_t   kDigestBytes        = 32;
constexpr size_t   kMinhashK           = 8;   // MinHash permutations
constexpr uint32_t kShingleTokens      = 3;   // token n-gram width
constexpr uint64_t kEntryOverheadBytes = 128; // deterministic per-entry metadata
constexpr uint32_t kMaxChunkTokens     = 4096;
constexpr uint32_t kMaxPromptTokens    = 1u << 20;
constexpr size_t   kComponentMax       = 128; // tenant / rights label bytes

// -----------------------------------------------------------------------------
// Typed outcomes
// -----------------------------------------------------------------------------

enum class Status : int32_t {
    Hit    = 0, // reuse granted (reason OK:*)
    Miss   = 1, // no reuse; nothing is wrong (reason MISS:*)
    NoData = 2, // typed absence (reason NODATA:*)
    Red    = 3, // refused / integrity / authorization failure (reason RED:*)
};

const char * status_name(Status status) noexcept;

// Chunk verification classifier (pure, total). See the header note in the
// implementation for the precedence rules. The Collision row is exercised by
// the truth table because a real SHA-256 collision cannot be forged.
enum class VerifyClass : uint8_t {
    Match          = 0, // recorded == requested and content equal
    ContentMismatch = 1, // stored content is consistent, but it is another chunk
    Collision      = 2, // recorded == requested, stored content differs
    Tamper         = 3, // stored content does not match its own recorded key
};

const char * verify_class_name(VerifyClass vc) noexcept;

VerifyClass classify_chunk_verify(const std::array<uint8_t, kDigestBytes> & recorded_key,
                                  const std::array<uint8_t, kDigestBytes> & stored_computed,
                                  const std::array<uint8_t, kDigestBytes> & requested_computed,
                                  bool stored_content_equals_requested) noexcept;

// -----------------------------------------------------------------------------
// Digests / hex
// -----------------------------------------------------------------------------

void        sha256_bytes(const uint8_t * data, size_t len, uint8_t out[kDigestBytes]);
std::string hex_digest(const uint8_t digest[kDigestBytes]);
std::string sha256_hex(const std::string & data);
std::string hex_encode(const std::string & raw);

// -----------------------------------------------------------------------------
// Content-defined chunking and sketches
// -----------------------------------------------------------------------------

struct ChunkingConfig {
    uint32_t min_tokens = 32;
    uint32_t avg_tokens = 128;
    uint32_t max_tokens = 512;
};

bool chunking_config_valid(const ChunkingConfig & cfg) noexcept;

struct Chunk {
    std::vector<int32_t>                 tokens;
    uint32_t                             offset = 0; // token offset in the prompt
    std::array<uint8_t, kDigestBytes>     digest{};
    std::array<uint64_t, kMinhashK>       minhash{};
    uint64_t                             simhash = 0;
};

struct ChunkingResult {
    Status              status = Status::NoData;
    std::string         reason = "NODATA:empty-prompt";
    std::vector<Chunk>  chunks;

    bool ok() const noexcept { return status == Status::Hit; }
};

// SHA-256 over the domain tag, the token count and the little-endian token ids.
std::array<uint8_t, kDigestBytes> chunk_digest(const std::vector<int32_t> & tokens);
std::string                      chunk_digest_hex(const std::vector<int32_t> & tokens);

// FastCDC-like normalized chunking over the token stream. Deterministic for a
// given (tokens, config) on any platform. Empty input is NODATA:empty-prompt;
// an invalid config is RED:invalid-chunking; oversize input is RED:oversize.
ChunkingResult content_defined_chunks(const std::vector<int32_t> & tokens,
                                      const ChunkingConfig & cfg = {});

// MinHash signature over token n-gram shingles. An empty token stream has no
// shingles and yields an all-UINT64_MAX signature (documented, not a zero).
std::array<uint64_t, kMinhashK> minhash_signature(const std::vector<int32_t> & tokens);

// 64-bit SimHash of the token n-gram shingles (0 for an empty stream).
uint64_t simhash64(const std::vector<int32_t> & tokens);

// Fraction of equal MinHash slots; the Jaccard estimate in [0, 1].
double minhash_jaccard(const std::array<uint64_t, kMinhashK> & a,
                       const std::array<uint64_t, kMinhashK> & b) noexcept;

uint32_t hamming64(uint64_t a, uint64_t b) noexcept;

// Longest common token prefix of a and b (exact comparison).
uint32_t verified_common_prefix(const std::vector<int32_t> & a,
                                const std::vector<int32_t> & b) noexcept;

// -----------------------------------------------------------------------------
// Reuse cache
// -----------------------------------------------------------------------------

struct Owner {
    std::string tenant; // non-empty, <= kComponentMax bytes
    std::string rights; // non-empty, <= kComponentMax bytes
    uint64_t    session = 0;
};

enum class SessionScope : int32_t {
    TenantWide = 0, // blocks may be shared between sessions of one tenant
    SameSession = 1, // blocks are only visible to the owning session
};

struct CacheConfig {
    uint32_t        entry_capacity         = 128;
    uint64_t        byte_budget            = 64ull << 20;
    uint32_t        bytes_per_token        = 2048; // modelled KV bytes per token
    double          similarity_threshold   = 0.85; // MinHash Jaccard in [0, 1]
    double          similarity_margin      = 0.0;  // 0 disables the margin gate
    bool            allow_partial_prefix_reuse = true;
    bool            allow_fault_injection  = false;
    SessionScope    session_scope         = SessionScope::TenantWide;
    ChunkingConfig  chunking{};
};

struct InsertFlags {
    bool     pinned   = false;
    bool     evidence = false;
    uint32_t priority = 0;
};

struct InsertResult {
    Status      status = Status::NoData;
    std::string reason = "NODATA:empty-prompt";
    uint64_t    entry_id = 0;

    bool ok() const noexcept { return status == Status::Hit; }
};

struct LookupResult {
    Status      status = Status::Miss;
    std::string reason = "MISS:no-entry";
    uint64_t    entry_id = 0;
    uint32_t    matched_tokens = 0; // verified reusable prefix tokens
    uint64_t    reusable_bytes = 0;
    double      similarity = 0.0;   // best MinHash Jaccard estimate
    double      margin = 0.0;       // best - second best
    bool        exact = false;      // full content match
    bool        verified = false;   // token-by-token verification was applied
    bool        nominated = false;  // a fuzzy candidate passed threshold and margin
    // True when the similarity gate nominated a candidate whose content was
    // not fully equal: reusing the whole block without verification would
    // have been a false reuse. This is a counterfactual, never a served hit.
    bool        would_misreuse_unverified = false;

    bool ok() const noexcept { return status == Status::Hit; }
};

struct EntryView {
    bool        found = false;
    uint64_t    id = 0;
    std::string tenant;
    std::string rights;
    uint64_t    session = 0;
    uint32_t    tokens = 0;
    uint64_t    bytes = 0;
    bool        pinned = false;
    bool        evidence = false;
    uint32_t    priority = 0;
    uint64_t    hits = 0;
    uint64_t    last_used = 0;
    std::string digest_hex;
    std::string seal_hex;
};

struct OpResult {
    Status      status = Status::NoData;
    std::string reason = "NODATA:not-found";

    bool ok() const noexcept { return status == Status::Hit; }
};

struct EvictResult {
    Status      status = Status::Hit;
    std::string reason = "OK:evicted";
    uint32_t    evicted = 0;
    uint64_t    bytes_freed = 0;

    bool ok() const noexcept { return status == Status::Hit; }
};

enum class EvictionPolicy : int32_t {
    Lru            = 0, // least recently used first
    PriorityThenLru = 1, // lowest priority, then least recently used
};

enum class EntryMutation : int32_t {
    FlipFirstToken = 0, // content changes, recorded key/seal go stale
    TruncateContent = 1,
    RewriteRights   = 2, // metadata changes, seal goes stale
};

struct Stats {
    uint32_t entries = 0;
    uint64_t live_bytes = 0;
    uint64_t inserts = 0;
    uint64_t dedup_inserts = 0;
    uint64_t insert_rejects = 0;
    uint64_t evictions = 0;
    uint64_t lookups = 0;
    uint64_t exact_hits = 0;
    uint64_t fuzzy_hits = 0;
    uint64_t prefix_hits = 0;
    uint64_t misses = 0;
    uint64_t below_threshold = 0;
    uint64_t ambiguous = 0;
    uint64_t cross_tenant = 0;
    uint64_t cross_session = 0;
    uint64_t rights_denied = 0;
    uint64_t protected_rejects = 0;
    uint64_t tamper = 0;
    uint64_t collisions = 0;
    uint64_t invalid = 0;
    uint64_t fuzzy_candidates = 0;
    uint64_t fuzzy_would_misreuse = 0;
    uint64_t reusable_bytes = 0;
};

struct PromptReuse {
    Status                   status = Status::Miss;
    std::string              reason = "MISS:no-prefix-reuse";
    uint32_t                 chunks = 0;
    uint32_t                 reused_chunks = 0;
    uint32_t                 prefix_reused_chunks = 0; // partial (first divergent chunk)
    uint32_t                 reused_tokens = 0;
    uint64_t                 reusable_bytes = 0;
    std::vector<LookupResult> per_chunk;
};

class FuzzyPrefixCache {
  public:
    explicit FuzzyPrefixCache(const CacheConfig & cfg = {});
    ~FuzzyPrefixCache();

    FuzzyPrefixCache(FuzzyPrefixCache &&) noexcept;
    FuzzyPrefixCache & operator=(FuzzyPrefixCache &&) noexcept;
    FuzzyPrefixCache(const FuzzyPrefixCache &) = delete;
    FuzzyPrefixCache & operator=(const FuzzyPrefixCache &) = delete;

    InsertResult insert(const Owner & owner, const std::vector<int32_t> & tokens,
                        const InsertFlags & flags = {});

    // Exact lookup first; with allow_fuzzy, sketch nomination + verification.
    LookupResult lookup(const Owner & owner, const std::vector<int32_t> & tokens,
                        bool allow_fuzzy = true);

    // Chunks a prompt and reuses the longest verified leading prefix. Reuse
    // stops at the first divergent chunk (a later block's KV depends on the
    // full preceding context). Optionally inserts every chunk afterwards.
    PromptReuse reuse_prompt(const Owner & owner, const std::vector<int32_t> & tokens,
                             bool insert_after = true);

    bool       contains(uint64_t entry_id) const;
    EntryView  entry_view(uint64_t entry_id) const;
    OpResult   set_pinned(uint64_t entry_id, bool pinned);

    EvictResult evict_to(uint64_t target_bytes, uint32_t target_entries,
                         EvictionPolicy policy = EvictionPolicy::Lru);
    EvictResult evict_all_unpinned();

    // Audit seams, enabled only by CacheConfig::allow_fault_injection.
    OpResult inject_entry_mutation(uint64_t entry_id, EntryMutation mutation);
    OpResult inject_digest_rewrite(uint64_t entry_id, const std::vector<int32_t> & tokens);

    Stats       stats() const;
    std::string canonical_state() const;
    std::string canonical_digest() const;
    const CacheConfig & config() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// -----------------------------------------------------------------------------
// Synthetic trace controls: exact / fuzzy / LRU-prompt / no-reuse
// -----------------------------------------------------------------------------

enum class ReuseMode : int32_t {
    NoReuse   = 0, // baseline: every token is prefilled
    LruPrompt = 1, // whole-prompt exact cache, LRU (control)
    ExactChunk = 2,
    FuzzyChunk = 3,
};

const char * reuse_mode_name(ReuseMode mode) noexcept;

struct TracePrompt {
    std::string          label;
    Owner                owner;
    std::vector<int32_t> tokens;
};

struct BenchResult {
    ReuseMode mode = ReuseMode::NoReuse;
    uint64_t  prompts = 0;
    uint64_t  total_tokens = 0;
    uint64_t  reused_tokens = 0;
    uint64_t  prefill_tokens = 0;
    uint64_t  reusable_bytes = 0;
    double    savings_ratio = 0.0; // reused / total
    uint64_t  prompt_cache_hits = 0;
    uint64_t  fuzzy_candidates = 0;      // similarity gate accepted
    uint64_t  fuzzy_full_matches = 0;    // candidate content fully equal
    uint64_t  fuzzy_would_misreuse = 0;  // accepted but content differed
    double    false_reuse_rate = 0.0;    // would_misreuse / candidates
    Stats     cache_stats;
};

// Runs the trace through one mode. Synthetic input: no model is invoked and no
// claim is made about quality; the result models reusable KV bytes.
BenchResult run_synthetic_trace(const std::vector<TracePrompt> & trace, ReuseMode mode,
                                const CacheConfig & cfg = {});

} // namespace fuzzy_prefix
} // namespace cyber_llama

// -----------------------------------------------------------------------------
// Integration notes (not compiled; documented seams)
// -----------------------------------------------------------------------------
//
//   cyber_llama::prefix (prefix_tree)
//     - This module is the *policy* that decides which leading blocks of a
//       prompt can be reused; prefix_tree is the radix structure that owns the
//       exact block identity and refcounts. Seam: chunk a prompt with
//       content_defined_chunks(), feed each exact chunk digest to the tree,
//       and use FuzzyPrefixCache only for the first chunk that the tree misses.
//     - A partial verified prefix is not a tree node: only the verified leading
//       tokens may be forked. Never rewrite or delete tree nodes.
//
//   cyber_llama::semantic_cache
//     - Response-level cache and KV-level reuse are orthogonal. Keep their key
//       spaces separate: semantic_cache keys on normalized prompt + model +
//       config + evidence, while this cache keys on token content + tenant +
//       rights. Share the rights-label vocabulary ("public",
//       "UnknownQuarantine", ...) so default-deny is consistent.
//
//   server (tools/server/server-context.cpp)
//     - Before prefill: chunk the incoming prompt, then for each chunk in order
//       call lookup() while the preceding context is intact. Stop at the first
//       chunk that is not fully reused (a later block's KV depends on the full
//       preceding context).
//     - After prefill: insert() every chunk, including the divergent one.
//     - Opt-in env gate + metrics (suggested): CYBER_LLAMA_FUZZY_PREFIX=1,
//       cyber_fuzzy_prefix_{chunks,hits,prefix_tokens,reusable_bytes,
//       rejected_threshold,rejected_margin,rejected_protected}=...
//     - Request forks map to the Owner session; cross-slot sharing must stay
//       inside one tenant and an explicit rights label.
//
//   llama-context KV cache
//     - One matched token corresponds to one KV cell. A full-block hit or a
//       verified partial prefix maps to a KV row range and a zero-copy fork via
//       llama_memory_seq_cp(); restores use llama_state_seq_set_data() only
//       after integrity verification. Never call llama_memory_seq_rm().
//     - Eviction here only decides *which* prefix is cold; the memory module
//       performs the actual cell eviction.
//
//   Determinism / receipts
//     - canonical_state() is a sorted-key FP-CACHE-1 text receipt sealed by
//       canonical_digest(). Persist the digest next to any benchmark row so a
//       replayed operation sequence can be checked for identity.

