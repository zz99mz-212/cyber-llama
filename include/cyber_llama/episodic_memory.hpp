#pragma once

// -----------------------------------------------------------------------------
// Deterministic episodic / semantic memory index (cyber-llama, clean-room).
//
// This module is a pure C++17 in-process data structure. It performs no I/O,
// owns no threads, calls no model and touches no KV or steering state. It stores
// bounded entries (sparse or int8-quantized feature vectors plus symbolic keys,
// provenance, importance and logical timestamps), applies a consolidation /
// decay / merge / summarize policy, evicts under a hard entry and byte budget,
// and answers recall queries with conflict, quarantine, staleness and tamper
// handling. Every state transition is canonicalized into a SHA-256 receipt.
//
// Epistemic law: a sealed entry whose receipt does not match its content is
// never returned. Missing, stale, conflicting, quarantined or unsealed material
// is reported as a typed `NODATA:<reason>` line, never as an empty success or a
// zero score. All fixtures in the accompanying test are synthetic; no physical
// or quantum claim is made anywhere in this module.
//
// Byte accounting is a deterministic logical model (fixed struct bytes plus the
// sizes of owned buffers), not allocator capacity, so receipts are reproducible.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace episodic {

// Internal prototype version. This is not the libllama C ABI version.
constexpr uint32_t kEpisodicAbiVersion = 1;
constexpr uint64_t kNoEntry           = 0;

// -----------------------------------------------------------------------------
// 1. Status vocabulary
// -----------------------------------------------------------------------------

enum class Status : uint8_t {
    Ok = 0,
    NoData,
    Invalid,
    Tampered,
    Conflict,
    Quarantined,
    Stale,
    Evicted,
    BudgetExceeded,
    ShapeMismatch,
};

const char * status_name(Status status) noexcept;
bool         status_ok(Status status) noexcept;

// Lowercase 64-character SHA-256 hex digest. Self-contained clean-room
// implementation; used for entry, index and recall receipts.
std::string sha256_hex(std::string_view data);

// -----------------------------------------------------------------------------
// 2. Bounded feature vectors (sparse float or int8-quantized)
// -----------------------------------------------------------------------------

struct SparseTerm {
    uint32_t index = 0;
    float    value = 0.0f;
};

enum class VectorEncoding : uint8_t {
    Sparse       = 0, // sorted unique (index, value) terms, nnz bounded
    QuantizedInt8 = 1, // codes.size() == dim, value = scale * code
};

const char * vector_encoding_name(VectorEncoding encoding) noexcept;

struct FeatureVector {
    uint32_t         dim      = 0;
    VectorEncoding   encoding = VectorEncoding::Sparse;
    std::vector<SparseTerm> sparse; // Sparse: strictly increasing indices
    std::vector<int8_t>     codes;  // QuantizedInt8: exactly dim entries
    float                   scale = 1.0f; // QuantizedInt8 dequantization scale
};

// Deterministic logical byte size of the vector's owned storage.
uint64_t feature_bytes(const FeatureVector & vector) noexcept;
// All stored values are finite (and for quantized vectors scale is finite > 0).
bool     feature_is_finite(const FeatureVector & vector) noexcept;
double   feature_norm_sq(const FeatureVector & vector) noexcept;
float    feature_value(const FeatureVector & vector, uint32_t index) noexcept;
// Cosine similarity in [-1, 1]. Returns 0 when dimensions differ or either
// vector has zero norm; never returns NaN.
double   feature_cosine(const FeatureVector & a, const FeatureVector & b) noexcept;

// -----------------------------------------------------------------------------
// 3. Memory entries
// -----------------------------------------------------------------------------

struct MemoryEntry {
    uint64_t id       = 0; // 0 on insert: the index assigns the next free id
    std::string key;      // symbolic key (required, bounded)
    std::string provenance; // source tag / URI (bounded, may be empty)
    std::string payload;    // short summary text (bounded, may be empty)
    FeatureVector features;

    std::string claim_key;   // optional semantic slot
    std::string claim_value; // optional value for conflict resolution

    double   importance   = 0.5; // [0, 1]
    uint64_t timestamp    = 0;   // logical creation tick
    uint64_t last_access  = 0;   // logical access tick (recency / LRU)
    uint64_t access_count = 0;
    uint64_t valid_from   = 0;
    uint64_t valid_to     = 0;   // 0 = open ended
    uint64_t last_decay   = 0;   // logical tick of the last decay application

    uint32_t generation = 0; // consolidation / summary generation
    std::vector<uint64_t> parents; // ids merged or summarized into this entry

    bool        pinned     = false;
    bool        quarantined = false;
    std::string quarantine_reason;

    // Canonical entry receipt. Empty on input means "seal on insert".
    std::string content_hash;
};

uint64_t entry_bytes(const MemoryEntry & entry) noexcept;

enum class EvictionPolicy : uint8_t {
    ImportanceAwareLru = 0, // this module's policy
    Lru                = 1, // control
    Fifo               = 2, // control
    HnswLike           = 3, // control: bounded similarity graph centrality
};

const char * eviction_policy_name(EvictionPolicy policy) noexcept;

struct MemoryConfig {
    uint32_t max_entries       = 256;
    uint64_t max_bytes         = 1u << 20;
    uint32_t max_dim           = 4096;
    uint32_t max_nnz           = 512;
    uint32_t max_payload_bytes = 512;
    uint32_t max_key_bytes     = 128;
    uint32_t max_parents       = 16;
    uint32_t max_generation    = 8;
    double   min_importance    = 0.0;
    double   max_importance    = 1.0;
    EvictionPolicy eviction    = EvictionPolicy::ImportanceAwareLru;
};

bool config_valid(const MemoryConfig & config, std::string * reason = nullptr);

enum class EntryProblem : uint8_t {
    None = 0,
    Shape,
    NonFinite,
    ContentHash,
    Bounds,
    Time,
    Importance,
};

const char * entry_problem_name(EntryProblem problem) noexcept;

struct EntryValidation {
    bool         ok      = false;
    EntryProblem problem = EntryProblem::None;
    std::string  reason;
};

EntryValidation validate_features(const FeatureVector & features,
                                  const MemoryConfig & config);
EntryValidation validate_entry(const MemoryEntry & entry,
                               const MemoryConfig & config);

// -----------------------------------------------------------------------------
// 4. Canonical receipts
// -----------------------------------------------------------------------------

// Length-prefixed little-endian canonical serialization. `canonical_entry_bytes`
// deliberately excludes `content_hash` so it can be sealed and re-verified.
std::string canonical_entry_bytes(const MemoryEntry & entry);
std::string entry_receipt(const MemoryEntry & entry);
bool        entry_hash_matches(const MemoryEntry & entry);
// Fills `content_hash` from the current content (used after policy merges).
void        seal_entry(MemoryEntry & entry);

// -----------------------------------------------------------------------------
// 5. Recall
// -----------------------------------------------------------------------------

struct RecallQuery {
    FeatureVector features;
    std::string   key_hint;  // optional case-sensitive substring of entry.key
    std::string   claim_key; // optional exact semantic slot
    uint32_t      top_k = 5;
    uint64_t      now   = 0; // 0 disables staleness and recency terms
    double        min_score = 0.0;
    bool          allow_quarantined = false;
    bool          allow_stale       = false;

    // Scoring weights in [0, 1]. Setting both to 0 gives the similarity-only
    // control used by the synthetic comparison test.
    double importance_weight  = 0.5;
    double recency_weight     = 0.25;
    double recency_half_life  = 1000.0; // logical ticks; must be > 0 when used
    double staleness_penalty  = 0.25;   // applied only when allow_stale is true
};

enum class HitDisposition : uint8_t {
    Accepted = 0,
    RejectedStale,
    RejectedConflict,
    RejectedQuarantined,
    RejectedTampered,
    RejectedShape,
    RejectedScore,
};

const char * hit_disposition_name(HitDisposition disposition) noexcept;

struct RecallHit {
    uint64_t        entry_id = 0;
    double          similarity = 0.0;
    double          score = 0.0;
    double          importance_factor = 1.0;
    double          recency_factor = 1.0;
    HitDisposition  disposition = HitDisposition::Accepted;
    std::string     reason; // typed NODATA:<reason> when rejected
    std::string     receipt;
};

struct RecallStats {
    uint32_t considered  = 0;
    uint32_t accepted    = 0;
    uint32_t stale       = 0;
    uint32_t conflict    = 0;
    uint32_t quarantined = 0;
    uint32_t tampered    = 0;
    uint32_t shape       = 0;
    uint32_t below_score = 0;
    uint32_t truncated   = 0;
};

struct RecallResult {
    Status                  status = Status::NoData;
    std::vector<RecallHit>  hits;     // accepted, sorted, at most top_k
    std::vector<RecallHit>  rejected; // sorted by entry id
    std::vector<std::string> nodata;  // typed NODATA:<reason> lines
    RecallStats             stats;
    std::string             receipt;
};

// Pure recall over an explicit entry list. Entries must be sealed
// (non-empty matching content_hash); unsealed entries are rejected fail-closed.
RecallResult recall_entries(const std::vector<MemoryEntry> & entries,
                            const RecallQuery & query,
                            const MemoryConfig & config = {});

// -----------------------------------------------------------------------------
// 6. Policy
// -----------------------------------------------------------------------------

struct PolicyConfig {
    double   decay_half_life          = 1000.0; // <= 0 disables decay
    double   decay_floor             = 0.05;
    double   consolidate_similarity  = 0.90;
    uint32_t summary_group_min       = 3;
    uint32_t summary_max_terms       = 64;
    bool     allow_cross_claim_merge  = false;
};

bool policy_valid(const PolicyConfig & config, std::string * reason = nullptr);

struct PolicyReport {
    uint32_t decayed     = 0;
    uint32_t consolidated = 0;
    uint32_t summarized  = 0;
    uint32_t evicted     = 0;
    uint32_t skipped     = 0;
    std::vector<std::string> nodata;
    std::string before_receipt;
    std::string after_receipt;

    bool changed() const noexcept {
        return !before_receipt.empty() && before_receipt != after_receipt;
    }
};

// -----------------------------------------------------------------------------
// 7. Bounded memory index
// -----------------------------------------------------------------------------

struct InsertResult {
    Status                  status = Status::NoData;
    uint64_t                entry_id = 0;
    std::vector<uint64_t>   evicted;
    std::string             reason; // typed NODATA:<reason> on rejection
};

struct MemoryStats {
    uint64_t inserts       = 0;
    uint64_t rejected      = 0;
    uint64_t evictions     = 0;
    uint64_t recalls       = 0;
    uint64_t recall_hits   = 0;
    uint64_t consolidations = 0;
    uint64_t summaries     = 0;
    uint64_t decays        = 0;
    uint64_t bytes         = 0;
    uint32_t entries       = 0;
};

class MemoryIndex {
public:
    explicit MemoryIndex(MemoryConfig config = {});

    const MemoryConfig & config() const noexcept;
    void set_eviction_policy(EvictionPolicy policy) noexcept;
    EvictionPolicy eviction_policy() const noexcept;

    // Validates, seals (when content_hash is empty), assigns an id when id == 0,
    // and evicts under the entry/byte budget. Atomic: on rejection the index is
    // unchanged. A provided non-matching content_hash is rejected as Tampered.
    InsertResult insert(MemoryEntry entry);

    Status erase(uint64_t id);
    Status pin(uint64_t id, bool pinned);
    Status quarantine(uint64_t id, std::string reason);
    Status touch(uint64_t id, uint64_t now);
    const MemoryEntry * find(uint64_t id) const noexcept;

    RecallResult recall(const RecallQuery & query) const;

    PolicyReport decay(uint64_t now, const PolicyConfig & policy = {});
    PolicyReport consolidate(uint64_t now, const PolicyConfig & policy = {});
    PolicyReport summarize(uint64_t now, const PolicyConfig & policy = {});
    PolicyReport apply_policy(uint64_t now, const PolicyConfig & policy = {});

    const std::vector<MemoryEntry> & entries() const noexcept;
    uint64_t bytes() const noexcept;
    size_t size() const noexcept;
    const MemoryStats & stats() const noexcept;

    // SHA-256 over the canonical config and the sorted entry receipts. Two
    // indexes holding identical entries and config share a receipt regardless
    // of insertion order.
    std::string receipt() const;

    // Re-validates shape, bounds and receipts of every stored entry.
    bool audit(std::vector<std::string> * problems = nullptr) const;

private:
    uint64_t select_victim(const std::vector<uint64_t> & candidates) const;
    void     sort_entries();
    void     recompute_bytes();
    MemoryEntry * find_mut(uint64_t id) noexcept;

    MemoryConfig              config_;
    std::vector<MemoryEntry>  entries_; // always sorted by id
    uint64_t                  next_id_ = 1;
    uint64_t                  bytes_   = 0;
    mutable MemoryStats       stats_;
};

} // namespace episodic
} // namespace cyber_llama
