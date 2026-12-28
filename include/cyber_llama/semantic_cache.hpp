#pragma once

// -----------------------------------------------------------------------------
// Deterministic semantic response cache with safety gates (clean-room, R160).
//
// This is a standalone C++17 prototype: a bounded response cache keyed by
//
//     normalized prompt
//   + model id / model version / feature id
//   + config digest
//   + evidence / citation / provenance digest
//   + policy version + tenant id + rights label
//
// and optionally gated by a bounded sparse (or int8-quantized sparse) embedding
// cosine similarity with an acceptance threshold, a top-1/top-2 margin and
// out-of-distribution (OOD) rejection.
//
// Safety / determinism properties encoded here:
//   * ASCII normalization (lowercase, whitespace collapse, trim) before hashing;
//     non-ASCII bytes are preserved verbatim (no Unicode normalization).
//   * Exact identity match is checked first; semantic similarity is only ever
//     compared between entries with the same model/feature/config/evidence/
//     policy versions, the same tenant and a readable rights label. Rights are
//     default-deny: an entry is readable only by its own rights label or when
//     it is labelled "public", and only inside its own tenant.
//   * TTL against a caller-driven logical clock (no wall clock), plus explicit
//     invalidation by model, policy or tenant.
//   * Secret and prompt-poison rejection on insert; re-scanned on read.
//   * Collision guard: a key whose stored content digest differs is refused
//     (RED:key-collision) unless replace_on_key_collision is set.
//   * Every entry carries a content SHA-256 over its semantic payload; a
//     mismatch is RED:content-sha-mismatch. Exported records carry an outer
//     SHA-256; a mismatch is RED:tamper.
//   * Capacity (entries) and modelled byte budget with deterministic LRU or
//     priority-then-LRU eviction (ties broken by key digest, never by address).
//   * Typed results: Status::{Hit,Miss,NoData,Red} with documented reason
//     tokens. Absence is never a zero or an empty success.
//   * Canonical receipt text + SHA-256 for the cache state and for each
//     outcome, so identical operation sequences produce identical receipts.
//
// Classical scalar CPU only. No randomness, no wall clock, no filesystem, no
// network, no GPU, no llama/ggml header and no external library dependency.
// No quantum, plasma or physical-spacetime interpretation is claimed, and no
// claim is made about model answer quality: entries are caller-supplied.
//
// Record format (export_record / import_record), all strings hex encoded:
//
//   SC-RECORD-1
//   key=<hex>
//   model_id=<hex>
//   model_version=<hex>
//   feature_id=<hex>
//   config_digest=<hex>
//   evidence_digest=<hex>
//   policy_version=<hex>
//   tenant_id=<hex>
//   rights_label=<hex>
//   prompt=<hex>
//   response=<hex>
//   priority=<decimal int32>
//   ttl=<decimal u64>
//   created=<decimal u64>
//   last_used=<decimal u64>
//   hits=<decimal u64>
//   dim=<decimal u32>
//   nnz=<decimal u64>
//   idx=<comma separated decimal u32, may be empty>
//   val=<comma separated 8-hex-digit IEEE-754 float bits, may be empty>
//   content_sha=<64 hex>
//   sha256=<64 hex>        (over every preceding byte of the record)
//
// Reason tokens (stable prefixes):
//   OK:exact-hit, OK:semantic-hit, OK:stored
//   MISS:no-entry, MISS:below-threshold, MISS:ambiguous-margin, MISS:expired
//   NODATA:empty-prompt, NODATA:empty-response, NODATA:prompt-too-long,
//   NODATA:response-too-long, NODATA:invalid-identity, NODATA:invalid-embedding,
//   NODATA:non-finite, NODATA:dimension-mismatch, NODATA:embedding-too-dense,
//   NODATA:ood-norm, NODATA:invalid-quantization, NODATA:secret-rejected,
//   NODATA:poison-rejected, NODATA:capacity-zero, NODATA:entry-too-large,
//   NODATA:malformed-record
//   RED:key-collision, RED:tamper, RED:content-sha-mismatch, RED:poisoned-entry
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyber_llama {
namespace semantic_cache {

// -----------------------------------------------------------------------------
// Typed outcomes
// -----------------------------------------------------------------------------

enum class Status : int32_t {
    Hit    = 0,
    Miss   = 1,
    NoData = 2,
    Red    = 3,
};

// Human-readable name ("Hit", "Miss", "NoData", "Red").
const char * status_name(Status status) noexcept;

enum class PutStatus : int32_t {
    Stored    = 0,
    Duplicate = 1,
    NoData    = 2,
    Red       = 3,
};

const char * put_status_name(PutStatus status) noexcept;

// -----------------------------------------------------------------------------
// Digest / normalization helpers
// -----------------------------------------------------------------------------

// Lowercase FIPS 180-4 SHA-256 of the given bytes, as 64 hex characters.
std::string sha256_hex(const std::string & data);

// ASCII lowercase, whitespace runs collapsed to one space, trimmed. Bytes
// >= 0x80 are preserved unchanged (no Unicode normalization is attempted).
std::string normalize_prompt(const std::string & raw);

// -----------------------------------------------------------------------------
// Sparse / quantized embeddings
// -----------------------------------------------------------------------------

// Sparse vector: strictly increasing indices, finite values. dim is the
// declared embedding dimension (0 only allowed for an empty vector).
struct SparseVector {
    uint32_t dim = 0;
    std::vector<uint32_t> indices;
    std::vector<float> values;
};

// Bounded int8 quantization: value[i] = qvalues[i] * scale.
struct QuantizedSparse {
    uint32_t dim = 0;
    std::vector<uint32_t> indices;
    std::vector<int8_t> qvalues;
    float scale = 0.0f;
};

// Dequantizes to a SparseVector and validates it. On failure returns an empty
// vector and sets *reason (when non-null) to a typed NODATA:<reason> token.
SparseVector from_quantized(const QuantizedSparse & quantized, std::string * reason);

// Structural validation: equal lengths, strictly increasing in-range indices,
// finite values. Sets *reason on failure.
bool validate_sparse(const SparseVector & vec, std::string * reason);

// Euclidean norm of the raw values.
float sparse_l2_norm(const SparseVector & vec);

// Cosine similarity; returns 0 for a zero-norm vector and never divides by 0.
// The inputs need not be normalized and their dim fields are not consulted.
float sparse_cosine(const SparseVector & a, const SparseVector & b);

// -----------------------------------------------------------------------------
// Cache configuration
// -----------------------------------------------------------------------------

struct EntryIdentity {
    std::string model_id;
    std::string model_version;
    std::string feature_id;      // e.g. "chat.completion"
    std::string config_digest;   // sampling / decoding configuration digest
    std::string evidence_digest;  // citations / provenance digest
    std::string policy_version;
    std::string tenant_id;
    std::string rights_label;
};

struct SimilarityPolicy {
    bool enabled = false;
    uint32_t dim = 0;          // 0 = accept any (consistent) dimension
    float threshold = 0.85f;   // minimum cosine for a semantic hit
    float margin = 0.05f;      // required top1 - top2 separation
    float min_norm = 0.25f;    // OOD reject below this raw norm
    float max_norm = 4.0f;     // OOD reject above this raw norm
    std::size_t max_nnz = 256; // OOD reject above this many non-zeros
};

struct Limits {
    std::size_t max_entries = 128;
    std::size_t max_bytes = 1u << 20; // modelled entry bytes, see entry_bytes note
    std::size_t max_prompt_bytes = 4096;
    std::size_t max_response_bytes = 65536;
    uint64_t default_ttl_ticks = 0; // 0 = no expiry unless per-entry ttl is set
};

enum class EvictionPolicy : int32_t {
    Lru            = 0, // evict least recently used (tie: smallest key digest)
    PriorityThenLru = 1, // evict lowest priority, then LRU, then key digest
};

struct Config {
    Limits limits;
    SimilarityPolicy similarity;
    EvictionPolicy eviction = EvictionPolicy::Lru;
    bool reject_secrets = true;
    bool reject_poison = true;
    bool replace_on_key_collision = false;
};

struct PutRequest {
    EntryIdentity identity;
    std::string prompt;
    std::string response;
    SparseVector embedding; // optional
    int32_t priority = 0;
    uint64_t ttl_ticks = 0; // 0 = use limits.default_ttl_ticks
};

struct Query {
    EntryIdentity identity;
    std::string prompt;
    SparseVector embedding; // optional
};

struct Stats {
    uint64_t lookups = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t nodata = 0;
    uint64_t red = 0;
    uint64_t insertions = 0;
    uint64_t duplicates = 0;
    uint64_t rejections = 0;
    uint64_t evictions = 0;
    uint64_t expirations = 0;
    uint64_t invalidations = 0;
    uint64_t imports = 0;
};

struct Outcome {
    Status status = Status::Miss;
    std::string reason;
    std::string response;
    std::string entry_key;
    float similarity = 0.0f;
    std::string receipt; // SHA-256 hex of the canonical outcome record
};

struct PutResult {
    PutStatus status = PutStatus::NoData;
    std::string reason;
    std::string entry_key;
    std::string receipt; // SHA-256 hex of the canonical put record
};

// -----------------------------------------------------------------------------
// SemanticCache
// -----------------------------------------------------------------------------

class SemanticCache {
public:
    explicit SemanticCache(Config config = Config{});
    ~SemanticCache();

    SemanticCache(SemanticCache &&) noexcept;
    SemanticCache & operator=(SemanticCache &&) noexcept;
    SemanticCache(const SemanticCache &) = delete;
    SemanticCache & operator=(const SemanticCache &) = delete;

    // Inserts (or idempotently re-inserts) an entry. Fails closed with typed
    // NoData/Red results; never stores a rejected payload.
    PutResult put(const PutRequest & request);

    // Exact lookup first, then optional semantic lookup.
    Outcome lookup(const Query & query);

    // Removes every entry with the given model id and version. Returns count.
    std::size_t invalidate_model(const std::string & model_id, const std::string & model_version);
    // Removes every entry with the given policy version. Returns count.
    std::size_t invalidate_policy(const std::string & policy_version);
    // Removes every entry with the given tenant id. Returns count.
    std::size_t invalidate_tenant(const std::string & tenant_id);
    // Removes every entry whose TTL elapsed at the current clock. Returns count.
    std::size_t sweep_expired();

    // Advances the logical clock (no wall clock is ever read).
    void advance(uint64_t ticks = 1);
    uint64_t clock() const noexcept;

    Stats stats() const;
    std::size_t size() const noexcept;
    std::size_t bytes() const noexcept;

    // SHA-256 hex of receipt_text().
    std::string receipt() const;
    // Canonical, deterministic text: clock, limits, counters, sorted key list.
    std::string receipt_text() const;

    // Sorted (by key digest) canonical records, one per entry.
    std::vector<std::string> export_records() const;
    // Verifies the outer SHA-256, the key, the content SHA-256 and the safety
    // policy before inserting. Typed NoData/Red on rejection.
    PutResult import_record(const std::string & record);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace semantic_cache
} // namespace cyber_llama
