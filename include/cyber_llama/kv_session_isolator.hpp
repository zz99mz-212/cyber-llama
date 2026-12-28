#pragma once

// -----------------------------------------------------------------------------
// Deterministic KV session isolation, shared-prefix forking, and append-only
// rollback metadata (clean-room C++17 prototype).
//
// Model: an append-only block store keyed by content hash, plus sessions that
// hold an ordered *visible* prefix of immutable block references. Sessions are
// owned by (tenant, session) keys and carry a derived ownership token. A fork
// shares a parent's prefix by reference (zero copy) after verifying the prefix
// content hash; a child may then diverge, and a copy-on-write replace never
// mutates a block another session can still see.
//
// Laws encoded here:
//   - KV blocks are immutable; mutation means appending a new block.
//   - Rollback moves a session's visible prefix pointer and appends a
//     descriptor to an append-only, hash-chained journal. It never deletes a
//     block or a descriptor (the analogue of never calling seq_rm()).
//   - Cross-session reads/writes/restores that are not backed by the caller's
//     visible prefix are denied and recorded as leak attempts.
//   - Missing data is typed NODATA:<reason>; integrity/authorization/quota
//     failures are typed RED:<reason>.
//   - Every observable receipt is canonical JSON (sorted keys, no whitespace)
//     sealed with SHA-256.
//
// Dependencies: C++17 standard library only.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kv_session {

// Ownership identity. Canonical form is "<tenant>/<session>". Components must
// be non-empty, at most 128 bytes, and must not contain '/'.
struct OwnerKey {
    std::string tenant;
    std::string session;

    std::string canonical() const;
    bool operator<(const OwnerKey & other) const;
    bool operator==(const OwnerKey & other) const;
};

// Typed outcomes. NODATA codes describe absence; RED codes describe a refused
// or failed integrity/authorization/budget condition.
enum class IsolatorCode : int32_t {
    Ok              = 0,
    InvalidArgument = -1,
    NotFound        = -2,  // NODATA
    Cancelled       = -3,  // NODATA
    Closed          = -4,  // NODATA
    Conflict        = -5,  // RED (duplicate/occupied)
    Unauthorized    = -6,  // RED
    Tamper          = -7,  // RED
    Collision       = -8,  // RED
    QuotaExceeded   = -9,  // RED
    BudgetExceeded  = -10, // RED
    Capacity        = -11, // RED
};

// Canonical short reason for a code ("OK", "NODATA:not-found", ...).
const char * isolator_code_reason(IsolatorCode code) noexcept;

struct IsolatorOutcome {
    IsolatorCode code   = IsolatorCode::Ok;
    std::string  reason = "OK"; // "OK" | "NODATA:<reason>" | "RED:<reason>"

    bool ok() const noexcept { return code == IsolatorCode::Ok; }
};

struct IsolatorConfig {
    uint64_t global_budget_bytes        = 1ull << 20; // unique live block bytes
    uint64_t default_session_quota_bytes = 1ull << 18; // charged session bytes
    uint32_t max_sessions              = 16;          // concurrently open
    bool     dedup_identical_blocks    = true;        // content-addressed reuse
    bool     charge_shared_prefix_to_child = false;   // quota of inherited prefix
    uint64_t ownership_salt           = 0x9e3779b97f4a7c15ull;
};

// Public block projection (payload is never exposed here).
struct KvBlockRecord {
    uint64_t    id           = 0;
    std::string content_hash;
    uint64_t    bytes        = 0;
    uint32_t    visible_refs = 0;
    std::string owner_token;
    bool        shared       = false;
    bool        retired      = false;
};

// Public session projection.
struct SessionView {
    OwnerKey             key;
    std::string          ownership_token;
    uint64_t             quota_bytes    = 0;
    uint64_t             visible_bytes  = 0; // sum of visible block bytes
    uint64_t             charged_bytes  = 0; // counted against quota
    uint64_t             generation     = 0;
    uint32_t             inherited_blocks = 0;
    bool                 open          = false;
    bool                 cancelled     = false;
    std::vector<uint64_t> block_ids;
};

// Public journal projection (append-only, hash-chained).
struct JournalEntryView {
    uint64_t    seq = 0;
    std::string kind;   // open|append|fork|rollback|cow|close|cancel|evict|leak
    std::string owner;  // canonical key, empty for global entries
    std::string detail;
    std::string prev_hash;
    std::string entry_hash;
};

// Public rollback descriptor projection (append-only, hash-chained).
struct RollbackRecordView {
    uint64_t    seq = 0;
    std::string owner;
    uint32_t    from_blocks = 0;
    uint32_t    to_blocks   = 0;
    std::string from_prefix_hash;
    std::string to_prefix_hash;
    std::string reason;
    std::string prev_hash;
    std::string entry_hash;
};

struct AppendReceipt {
    IsolatorOutcome outcome;
    uint64_t        block_id       = 0;
    std::string     content_hash;
    uint64_t        charged_bytes  = 0;
    bool            dedup_reused   = false;
};

struct ForkReceipt {
    IsolatorOutcome outcome;
    std::string     prefix_hash;
    std::string     parent_token;
    std::string     child_token;
    uint32_t        shared_blocks = 0;
    uint64_t        shared_bytes  = 0;
};

struct RollbackReceipt {
    IsolatorOutcome outcome;
    uint64_t        descriptor_seq  = 0;
    std::string     descriptor_hash;
    std::string     prefix_hash;
};

struct ReadReceipt {
    IsolatorOutcome      outcome;
    std::string          content_hash;
    std::vector<uint8_t>  data;
};

struct PrefixReadReceipt {
    IsolatorOutcome      outcome;
    uint32_t             blocks      = 0;
    uint64_t             bytes       = 0;
    std::string          prefix_hash;
    std::vector<uint8_t>  data;
};

struct CowReceipt {
    IsolatorOutcome outcome;
    uint64_t        new_block_id      = 0;
    uint64_t        replaced_block_id = 0;
    std::string     content_hash;
};

struct EvictReceipt {
    IsolatorOutcome          outcome;
    uint32_t                 evicted_blocks  = 0;
    uint64_t                 reclaimed_bytes = 0;
    std::vector<uint64_t>    evicted_ids;
};

struct QuotaReport {
    IsolatorOutcome outcome;
    uint64_t        charged_bytes = 0;
    uint64_t        quota_bytes   = 0;
    uint64_t        headroom_bytes = 0;
};

struct Stats {
    uint64_t sessions_opened  = 0;
    uint64_t sessions_closed  = 0;
    uint64_t session_cancels  = 0;
    uint64_t appends          = 0;
    uint64_t dedup_hits       = 0;
    uint64_t forks            = 0;
    uint64_t rollbacks        = 0;
    uint64_t restores         = 0;
    uint64_t cow_replaces     = 0;
    uint64_t evictions        = 0;
    uint64_t leak_attempts    = 0;
    uint64_t tamper_events    = 0;
    uint64_t collisions       = 0;
    uint64_t quota_rejections = 0;
    uint64_t budget_rejections = 0;
};

// Deterministic CPU model. All mutation is mediated by this object; blocks are
// immutable once appended and descriptors are never removed.
class KvSessionIsolator {
public:
    explicit KvSessionIsolator(IsolatorConfig config = IsolatorConfig());
    ~KvSessionIsolator();

    KvSessionIsolator(const KvSessionIsolator &)            = delete;
    KvSessionIsolator & operator=(const KvSessionIsolator &) = delete;
    KvSessionIsolator(KvSessionIsolator &&) noexcept;
    KvSessionIsolator & operator=(KvSessionIsolator &&) noexcept;

    // ---- session lifecycle --------------------------------------------------
    // Opens a session (quota 0 selects the configured default).
    IsolatorOutcome open_session(const OwnerKey & key, uint64_t quota_bytes = 0);
    // Releases the session's visibility references; blocks and descriptors are
    // retained in the append-only store (evictable, never deleted here).
    IsolatorOutcome close_session(const OwnerKey & key);
    // Cooperative cancellation; further mutations/reads fail NODATA:cancelled.
    IsolatorOutcome cancel_session(const OwnerKey & key);
    bool has_open_session(const OwnerKey & key) const;

    // ---- block operations ---------------------------------------------------
    AppendReceipt append(const OwnerKey & key, const void * data, size_t len);
    AppendReceipt append_bytes(const OwnerKey & key, const std::vector<uint8_t> & data);
    // Copy-on-write replace of visible position `index`; other sessions keep
    // the old immutable block.
    CowReceipt cow_replace(const OwnerKey & key, uint32_t index, const void * data, size_t len);

    // ---- shared-prefix fork -------------------------------------------------
    // Child shares parent's first `prefix_blocks` blocks by reference. The
    // prefix content hash is recomputed and recorded; ownership tokens are
    // per-session.
    ForkReceipt fork_shared_prefix(const OwnerKey & parent,
                                   const OwnerKey & child,
                                   uint32_t         prefix_blocks,
                                   uint64_t         child_quota_bytes = 0);

    // ---- append-only rollback metadata -------------------------------------
    // Moves the visible prefix down to `to_blocks` and appends a hash-chained
    // descriptor. Never deletes blocks or descriptors.
    RollbackReceipt rollback(const OwnerKey & key, uint32_t to_blocks, const std::string & reason);
    // Re-applies a previously recorded descriptor to its owner's session. A
    // descriptor owned by another session is refused as a leak attempt.
    RollbackReceipt restore_rollback_descriptor(const OwnerKey & key, uint64_t descriptor_seq);
    bool rollback_descriptor(uint64_t seq, RollbackRecordView & out) const;

    // ---- reads and verification --------------------------------------------
    ReadReceipt read_block(const OwnerKey & key, uint64_t block_id);
    PrefixReadReceipt read_prefix(const OwnerKey & key, uint32_t n_blocks);
    std::string prefix_hash(const OwnerKey & key, uint32_t n_blocks) const;

    IsolatorOutcome verify_session(const OwnerKey & key);
    IsolatorOutcome verify_store();
    IsolatorOutcome verify_journal_chain() const;
    IsolatorOutcome verify_rollback_chain() const;

    // ---- quota and deterministic eviction ----------------------------------
    QuotaReport session_quota_report(const OwnerKey & key) const;
    // Evicts unreferenced blocks in (touch sequence, id) order until unique live
    // bytes fit `target_live_bytes` (or no candidate remains). Referenced and
    // shared blocks are pinned. Returns RED:global-budget-exceeded when the
    // target cannot be met.
    EvictReceipt evict_unreferenced(uint64_t target_live_bytes);
    // Convenience wrapper using the configured global budget as the target.
    EvictReceipt evict_unreferenced_to_budget();

    // ---- observability -----------------------------------------------------
    bool session_view(const OwnerKey & key, SessionView & out) const;
    bool block_view(uint64_t block_id, KvBlockRecord & out) const;
    std::vector<JournalEntryView> journal() const;
    Stats stats() const;
    uint64_t unique_block_bytes() const;
    uint64_t referenced_block_bytes() const;
    uint64_t retired_block_bytes() const;

    // Canonical JSON receipt (sorted keys, no whitespace) and its SHA-256.
    std::string canonical_receipt_json() const;
    std::string receipt_sha256() const;

    // ---- deterministic helpers ---------------------------------------------
    static std::string canonical_owner_key(const OwnerKey & key);
    static std::string sha256_hex(const void * data, size_t len);

    // ---- explicit test seams (no effect unless called) ---------------------
    // Flips payload bytes without updating the recorded hash, so tamper
    // detection can be exercised.
    bool mutate_block_payload_for_test(uint64_t block_id, size_t offset, uint8_t xor_mask);
    // Forces `content_hash` to resolve to a block with a different hash, so
    // collision handling can be exercised.
    bool force_hash_collision_for_test(const std::string & content_hash, uint64_t block_id);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace kv_session
} // namespace cyber_llama
