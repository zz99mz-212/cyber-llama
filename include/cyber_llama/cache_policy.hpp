#pragma once

// -----------------------------------------------------------------------------
// Deterministic KV-cache salience / eviction policy (clean-room C++17 prototype).
//
// Model: a resident set of KV token entries carrying metadata (recency, access
// frequency, cumulative attention weight / salience, token importance, byte
// cost and retention flags). A policy variant ranks entries and evicts down to
// an entry and/or byte budget. Evicted metadata is spilled into a cold index
// whose records are SHA-256 sealed and can be restored after verification.
//
// Laws encoded here:
//   - Pinned / zone-A entries, attention sink tokens and prefix/system anchors
//     are never evicted. If they alone exceed the budget the pass fails closed
//     with RED:overbudget instead of dropping protected state.
//   - Non-finite or out-of-range metadata is rejected with NODATA:non-finite /
//     NODATA:invalid-argument; it is never coerced into a score.
//   - Spill records are immutable metadata + a SHA-256 identity; a restore that
//     does not verify byte-for-byte is refused with RED:tamper.
//   - Every pass is deterministic: identical operation sequences produce an
//     identical trace, receipt and SHA-256 on any run.
//
// This is a classical policy over synthetic traces. It makes no claim about
// model quality, and no quantum/physical-spacetime interpretation.
//
// Dependencies: C++17 standard library only.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyber_llama {
namespace cache_policy {

// -----------------------------------------------------------------------------
// Self-contained FIPS 180-4 SHA-256 (clean-room)
// -----------------------------------------------------------------------------

// Computes the raw 32-byte SHA-256 digest of [data, data + len).
// When len == 0, data may be nullptr (hashes the empty message).
void sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]);

// Formats a 32-byte digest as 64 lowercase hexadecimal characters.
std::string hex_digest(const uint8_t digest[32]);

// Computes SHA-256 over [data, data + len) and returns lowercase hex.
std::string sha256_hex(const uint8_t * data, size_t len);

// -----------------------------------------------------------------------------
// Policy variants
// -----------------------------------------------------------------------------

enum class PolicyKind : int32_t {
    Lru            = 0, // evict least recently used
    Lfu            = 1, // evict least frequently used (recency tie-break)
    H2o            = 2, // attention-heavy-hitter eviction + recent window
    SnapKv         = 3, // recent window + top-k important protection
    HybridSalience = 4, // weighted attention/recency/frequency/importance + decay + hysteresis
};

const char * policy_kind_name(PolicyKind kind) noexcept;

// Typed outcomes. NODATA codes describe absence/validity; RED codes describe a
// refused or failed integrity/budget condition.
enum class PolicyCode : int32_t {
    Ok              = 0,
    InvalidArgument = -1, // NODATA:invalid-argument
    NotFound        = -2, // NODATA:not-found
    NonFinite       = -3, // NODATA:non-finite
    Duplicate       = -4, // RED:duplicate
    OverBudget      = -5, // RED:overbudget
    Tamper          = -6, // RED:tamper
    Empty           = -7, // NODATA:empty
};

const char * policy_code_reason(PolicyCode code) noexcept;

struct Outcome {
    PolicyCode  code   = PolicyCode::Ok;
    std::string reason = "OK"; // "OK" | "NODATA:<reason>" | "RED:<reason>"

    bool ok() const noexcept { return code == PolicyCode::Ok; }
};

// -----------------------------------------------------------------------------
// Per-token KV metadata
// -----------------------------------------------------------------------------

struct TokenMeta {
    uint64_t token_id    = 0;   // logical position; also the resident-set key
    uint32_t block_id    = 0;   // owning KV block (used by the diversity guard)
    uint64_t last_access = 0;   // tick of the most recent access (recency)
    uint64_t frequency   = 0;   // number of accesses
    double   attention   = 0.0; // cumulative attention weight / salience (>= 0)
    double   importance  = 0.0; // token importance in [0, 1]
    uint64_t bytes       = 1;   // resident byte cost (> 0)
    bool     pinned      = false; // zone-A: never evicted
    bool     sink        = false; // attention sink: never evicted
    bool     anchor      = false; // prefix/system anchor: never evicted
};

// -----------------------------------------------------------------------------
// Policy configuration
// -----------------------------------------------------------------------------

struct PolicyConfig {
    PolicyKind kind           = PolicyKind::HybridSalience;
    uint64_t   entry_budget   = 32;
    uint64_t   byte_budget    = 1ull << 20;

    uint32_t sink_tokens      = 4;  // token_id < sink_tokens is treated as a sink
    uint32_t recent_window    = 8;  // H2O/SnapKV: protect the N most recently used
    uint32_t important_k      = 8;  // SnapKV: protect the K most important

    double   w_attention      = 1.0;
    double   w_recency        = 0.25;
    double   w_frequency      = 0.25;
    double   w_importance     = 0.5;

    // Applied to attention at each aging epoch (starvation guard for salience).
    double   salience_decay   = 0.9;
    // Hysteresis half-band around the median candidate score, in score units.
    double   hysteresis_margin = 0.02;

    // Every aging_interval ticks (at most one aging step per eviction pass):
    // frequency halves and attention decays by salience_decay.
    uint32_t aging_interval   = 4096;
    // Max evictions per block in one pass while another block is evictable.
    uint32_t diversity_quota  = 1;
    // Consecutive passes a deferred entry may wait before diversity is bypassed.
    uint32_t starvation_rounds = 4;

    bool     spill_enabled    = true; // retain evicted metadata in the cold index
};

// -----------------------------------------------------------------------------
// Cold spill metadata
// -----------------------------------------------------------------------------

struct SpillRecord {
    uint64_t token_id    = 0;
    uint32_t block_id    = 0;
    uint64_t frequency   = 0;
    double   attention   = 0.0;
    double   importance  = 0.0;
    uint64_t bytes       = 1;
    bool     pinned      = false;
    bool     sink        = false;
    bool     anchor      = false;
    uint64_t evicted_pass = 0;
    std::string sha256; // identity over all fields above (64 lowercase hex)
};

// -----------------------------------------------------------------------------
// Policy engine
// -----------------------------------------------------------------------------

class CachePolicy {
public:
    struct EvictionReport {
        Outcome  outcome;
        uint32_t pass               = 0;
        uint32_t evicted            = 0;
        uint64_t freed_bytes        = 0;
        uint32_t protected_retained = 0;
        uint32_t diversity_deferred = 0;
        uint32_t starvation_forced  = 0;
        std::vector<uint64_t> evicted_ids; // ascending
        std::vector<uint64_t> spilled_ids; // ascending
        std::string trace_sha256;
    };

    explicit CachePolicy(PolicyConfig config);
    ~CachePolicy();

    CachePolicy(CachePolicy && other) noexcept;
    CachePolicy & operator=(CachePolicy && other) noexcept;
    CachePolicy(const CachePolicy &) = delete;
    CachePolicy & operator=(const CachePolicy &) = delete;

    const PolicyConfig & config() const noexcept;

    // Validation outcome of the constructor's config (never throws).
    Outcome config_status() const;

    // Inserts a new entry (RED:duplicate if the token_id is resident).
    Outcome insert(const TokenMeta & meta);
    // Inserts or replaces metadata, preserving residency bookkeeping.
    Outcome upsert(const TokenMeta & meta);

    // Records an access: frequency += 1, attention += delta (delta >= 0),
    // last_access = max(last_access, tick).
    Outcome touch(uint64_t token_id, uint64_t tick, double attention_delta = 0.0);

    bool contains(uint64_t token_id) const;
    bool get(uint64_t token_id, TokenMeta & out) const;

    size_t   entry_count() const;
    uint64_t resident_bytes() const;
    uint64_t evicted_total() const;
    uint64_t pass_count() const;

    // Deterministic score for one resident token (higher = keep).
    Outcome score_of(uint64_t token_id, double & out_score) const;

    // Runs one eviction pass down to the configured budgets.
    EvictionReport evict(uint64_t tick);

    // Cold spill index.
    Outcome spill_lookup(uint64_t token_id, SpillRecord & out) const;
    size_t  spill_count() const;
    std::string spill_index_sha256() const;

    // Restores a carried record after verifying its SHA-256 identity.
    Outcome restore(const SpillRecord & record, uint64_t tick);
    // Restores and removes the token's cold record on success.
    Outcome restore(uint64_t token_id, uint64_t tick);

    // Canonical, deterministic serialization.
    std::string trace_json() const;   // sorted-key resident trace
    std::string trace_sha256() const;  // SHA-256 over trace_json()
    std::string receipt_json() const;  // sorted-key receipt including SHAs

    // Clears all state, keeping the configuration.
    void reset();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cache_policy
} // namespace cyber_llama
