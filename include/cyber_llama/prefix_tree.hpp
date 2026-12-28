#pragma once

// -----------------------------------------------------------------------------
// Deterministic prompt / KV prefix tree (radix block cache), clean-room C++17.
//
// A prompt (or a KV block sequence) is split into fixed-size chunks of tokens.
// Each chunk is identified by a SHA-256 digest over a domain tag, the chunk
// length and the little-endian token ids. The tree is a radix tree over those
// chunk digests: the path from the root spells a prefix, and identical leading
// chunks are stored exactly once and shared by every session that references
// them. A node keeps the full chunk token bytes next to its digest so a digest
// match is always verified against the content (collision-safe lookup).
//
// Sessions own the nodes they create and hold an ordered path of references.
// refcount == number of sessions whose path contains the node. A lookup only
// walks nodes the calling session references: a matching node owned by another
// session is a boundary, never a read (no cross-session leak). `fork_session`
// is the explicit, audited way to grant a child session the parent's path.
//
// This is classical CPU code. No quantum algorithm, speedup or hardware claim.
// It is a policy/structure prototype: it models block sharing and prefill reuse
// counts; it does not allocate or move real llama.cpp KV cells itself. See the
// integration notes at the bottom of this header.
//
// Laws encoded here:
//   - Nodes are immutable content: a chunk is stored once per digest and its
//     token bytes are never rewritten. Divergence creates a new child.
//   - Missing data is typed NODATA:<reason>; refusals and integrity failures
//     are typed RED:<reason>. Never a silent zero or pass.
//   - Every observable receipt is a canonical, sorted-key line sealed with
//     SHA-256, so two runs with the same operations produce the same digest.
//   - Bounded: nodes, unique bytes and depth are capped; sessions are capped.
//
// Dependencies: C++17 standard library only.
// -----------------------------------------------------------------------------

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyber_llama {
namespace prefix {

// -----------------------------------------------------------------------------
// Limits and constants
// -----------------------------------------------------------------------------

constexpr size_t   kPrefixDigestBytes       = 32;
// Deterministic per-node accounting: fixed metadata + 4 bytes per stored token.
// It is an explicit constant, not sizeof(struct), so it is stable across
// compilers and builds.
constexpr uint64_t kPrefixNodeOverheadBytes = 128;
constexpr uint32_t kPrefixMaxChunkTokens    = 4096;
constexpr uint32_t kPrefixMaxTokens         = 1u << 20;  // 1M tokens per request
constexpr size_t   kPrefixOwnerComponentMax = 128;

// -----------------------------------------------------------------------------
// Typed outcomes
// -----------------------------------------------------------------------------
//
// NODATA: absence (the thing asked for is not there). RED: a refused or failed
// integrity / authorization / budget condition. `prefix_code_reason` is the
// single source of the canonical short strings.

enum class PrefixCode : int32_t {
    Ok                     = 0,
    // NODATA
    NotFound               = -1,  // NODATA:not-found
    EmptyPrefix            = -2,  // NODATA:empty-prefix
    SessionClosed          = -3,  // NODATA:session-closed
    SessionCancelled       = -4,  // NODATA:session-cancelled
    // RED
    InvalidArgument        = -5,   // RED:invalid-argument
    InvalidOwner           = -6,   // RED:invalid-owner
    DuplicateSession       = -7,   // RED:duplicate-session
    SessionCapacity        = -8,   // RED:session-capacity
    QuotaExceeded          = -9,   // RED:quota-exceeded
    NodeBudget             = -10,  // RED:node-budget
    ByteBudget             = -11,  // RED:byte-budget
    MaxDepth               = -12,  // RED:max-depth
    Oversize               = -13,  // RED:oversize
    HashCollision          = -14,  // RED:hash-collision
    Tamper                 = -15,  // RED:tamper
    CrossSessionLeak       = -16,  // RED:cross-session-leak
    NotEvictable           = -17,  // RED:not-evictable
    FaultInjectionDisabled = -18,  // RED:fault-injection-disabled
};

const char * prefix_code_reason(PrefixCode code) noexcept;
bool         prefix_code_ok(PrefixCode code) noexcept;

struct PrefixOutcome {
    PrefixCode  code   = PrefixCode::Ok;
    std::string reason = "OK";

    bool ok() const noexcept { return code == PrefixCode::Ok; }
};

PrefixOutcome prefix_outcome(PrefixCode code);

// Chunk verification classifier (pure, total). `recorded_key` is the digest the
// index holds for an entry, `stored_computed` is the digest of the bytes the
// entry actually contains, `requested_computed` is the digest of the bytes the
// caller asked for, and `stored_tokens_equal` says whether the bytes are equal.
//
// A true SHA-256 collision is infeasible to construct, so the Collision row is
// exercised by the classifier truth table rather than by forging a real one.
enum class PrefixVerify : uint8_t {
    Match          = 0,
    TokenMismatch  = 1,
    DigestMismatch = 2,
    Collision      = 3,
};

PrefixVerify prefix_classify_chunk(const std::array<uint8_t, kPrefixDigestBytes> & recorded_key,
                                   const std::array<uint8_t, kPrefixDigestBytes> & stored_computed,
                                   const std::array<uint8_t, kPrefixDigestBytes> & requested_computed,
                                   bool                                            stored_tokens_equal) noexcept;
const char * prefix_verify_reason(PrefixVerify verify) noexcept;

// -----------------------------------------------------------------------------
// Ownership identity
// -----------------------------------------------------------------------------
//
// Canonical form "<tenant>/<session>". Components must be non-empty, at most
// kPrefixOwnerComponentMax bytes and must not contain '/'.

struct OwnerKey {
    std::string tenant;
    std::string session;

    std::string canonical() const;
    bool        valid() const;
    bool        operator==(const OwnerKey & other) const;
    bool        operator<(const OwnerKey & other) const;
};

// -----------------------------------------------------------------------------
// Hashing
// -----------------------------------------------------------------------------

using ChunkDigest = std::array<uint8_t, kPrefixDigestBytes>;

std::string prefix_digest_hex(const ChunkDigest & digest);

// Self-contained SHA-256 (FIPS 180-4). Exposed so receipts and known-answer
// tests can be checked against published vectors.
ChunkDigest prefix_sha256(const uint8_t * data, size_t len);
std::string prefix_sha256_hex(const uint8_t * data, size_t len);

// Domain-tagged digest of one chunk: SHA-256("cyber-llama.prefix.chunk.v1",
// u32 token count LE, token ids as u32 LE). Length-prefixed, so [1,2] and
// [1,2,0] never collide by construction.
ChunkDigest prefix_chunk_digest(const int32_t * tokens, size_t n_tokens);
std::string prefix_chunk_hash_hex(const int32_t * tokens, size_t n_tokens);

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

enum class EvictionPolicy : uint8_t {
    Lru      = 0,  // evict least-recently-used leaf first
    Priority = 1,  // evict lowest-priority leaf first, LRU tie-break
};

struct TreeConfig {
    uint32_t       chunk_tokens                    = 8;           // tokens per radix node, 1..4096
    uint64_t       max_bytes                       = 1ull << 20;  // unique live node bytes
    size_t         max_nodes                       = 1024;        // live non-root nodes
    uint32_t       max_depth                       = 64;          // chunks per prefix
    size_t         max_sessions                    = 16;          // concurrently open sessions
    // When true, a session may acquire an existing node by supplying its exact
    // token content (content-addressed sharing). When false, acquiring a node it
    // does not already reference is RED:cross-session-leak.
    bool           allow_content_addressed_sharing = true;
    // Evict automatically before an insert fails on a node/byte budget.
    bool           auto_evict                      = true;
    // Charge a forked/inherited path against the child's quota too.
    bool           charge_inherited_prefix         = false;
    EvictionPolicy eviction                        = EvictionPolicy::Lru;
    uint64_t       ownership_salt                  = 0x9e3779b97f4a7c15ull;
    // Enables the audit-only node mutation seam (tamper tests). Off by default.
    bool           allow_integrity_fault_injection = false;
};

PrefixOutcome prefix_tree_config_valid(const TreeConfig & config);

// -----------------------------------------------------------------------------
// Projections and receipts
// -----------------------------------------------------------------------------

struct NodeView {
    uint64_t    id     = 0;
    uint64_t    parent = 0;
    uint32_t    depth  = 0;
    std::string key_hex;
    uint32_t    tokens    = 0;
    uint64_t    bytes     = 0;
    uint32_t    refcount  = 0;
    bool        pinned    = false;
    uint32_t    priority  = 0;
    uint64_t    last_used = 0;
    uint64_t    hits      = 0;
    uint32_t    children  = 0;
    std::string owner_token;  // empty when the owner session is gone
};

struct SessionView {
    uint64_t              id = 0;
    OwnerKey              owner;
    std::string           owner_token;
    uint64_t              quota_bytes   = 0;
    uint64_t              charged_bytes = 0;
    uint64_t              generation    = 0;
    uint64_t              forked_from   = 0;
    uint32_t              chunks        = 0;
    uint32_t              tokens        = 0;
    std::vector<uint64_t> path;
    bool                  open      = false;
    bool                  cancelled = false;
};

struct SnapshotView {
    uint64_t              session     = 0;
    uint64_t              generation  = 0;
    uint64_t              forked_from = 0;
    std::string           owner;
    std::string           owner_token;
    std::string           prefix_hash;
    uint32_t              chunks = 0;
    uint32_t              tokens = 0;
    uint64_t              bytes  = 0;
    std::vector<uint64_t> node_ids;
    bool                  open = false;
};

struct MatchResult {
    PrefixOutcome         outcome;
    uint32_t              matched_chunks = 0;
    uint32_t              matched_tokens = 0;
    uint64_t              matched_bytes  = 0;
    std::vector<uint64_t> node_ids;
    // A longer node existed but is not referenced by this session.
    bool                  blocked_by_isolation = false;
    bool                  complete             = false;  // matched the whole request
};

struct InsertResult {
    PrefixOutcome         outcome;
    uint32_t              chunks        = 0;
    uint32_t              tokens        = 0;
    uint32_t              created_nodes = 0;
    uint32_t              shared_nodes  = 0;
    uint64_t              charged_bytes = 0;
    std::string           prefix_hash;
    std::vector<uint64_t> node_ids;
};

struct ForkReceipt {
    PrefixOutcome outcome;
    uint64_t      parent_session = 0;
    uint64_t      child_session  = 0;
    uint32_t      shared_chunks  = 0;
    uint32_t      parent_tokens  = 0;
    uint64_t      shared_bytes   = 0;
    uint32_t      generation     = 0;
    std::string   prefix_hash;
    std::string   parent_token;
    std::string   child_token;
};

struct EvictResult {
    PrefixOutcome         outcome;
    uint32_t              evicted_nodes   = 0;
    uint64_t              reclaimed_bytes = 0;
    std::vector<uint64_t> evicted_ids;
};

struct TreeStats {
    uint64_t nodes_created    = 0;
    uint64_t nodes_evicted    = 0;
    uint64_t live_nodes       = 0;
    uint64_t live_bytes       = 0;
    uint64_t peak_nodes       = 0;
    uint64_t peak_bytes       = 0;
    uint64_t pinned_nodes     = 0;
    uint64_t sessions_opened  = 0;
    uint64_t sessions_closed  = 0;
    uint64_t forks            = 0;
    uint64_t inserts          = 0;
    uint64_t chunks_created   = 0;
    uint64_t chunks_shared    = 0;
    uint64_t lookups          = 0;
    uint64_t hits             = 0;
    uint64_t misses           = 0;
    uint64_t tokens_reused    = 0;
    uint64_t bytes_reused     = 0;
    uint64_t isolation_blocks = 0;
    uint64_t leak_denials     = 0;
    uint64_t collisions       = 0;
    uint64_t tamper_events    = 0;
    uint64_t eviction_runs    = 0;
};

struct TreeReceipt {
    uint64_t nodes                      = 0;
    uint64_t bytes                      = 0;
    uint64_t sessions                   = 0;
    uint64_t hits                       = 0;
    uint64_t misses                     = 0;
    uint8_t  digest[kPrefixDigestBytes] = {};  // SHA-256 of canonical_state()
};

std::string prefix_receipt_canonical(const TreeReceipt & receipt);

// Audit seam: a mutation applied to a stored node without updating its digest.
enum class NodeMutation : uint8_t {
    FlipStoredToken    = 0,  // corrupt content, keep the index key
    ForceForeignDigest = 1,  // re-key the node to another node's digest
};

// -----------------------------------------------------------------------------
// PromptPrefixTree
// -----------------------------------------------------------------------------
//
// Handles are opaque 64-bit ids. Session ids are capabilities, not secrets:
// KV content is additionally guarded per node by the refs set, but an operator
// holding a session id can read that session's metadata projection. The tenant
// boundary is enforced on chunk reads and on non-sharing acquisition.

class PromptPrefixTree {
  public:
    explicit PromptPrefixTree(const TreeConfig & config = TreeConfig());
    ~PromptPrefixTree();

    PromptPrefixTree(PromptPrefixTree && other) noexcept;
    PromptPrefixTree & operator=(PromptPrefixTree && other) noexcept;
    PromptPrefixTree(const PromptPrefixTree &)             = delete;
    PromptPrefixTree & operator=(const PromptPrefixTree &) = delete;

    const TreeConfig & config() const;
    PrefixOutcome      config_status() const;

    // Opens a session. `quota_bytes` == 0 means unlimited. The owner must be
    // unique among open sessions.
    PrefixOutcome open_session(const OwnerKey & owner, uint64_t quota_bytes, uint64_t & session_id_out);
    PrefixOutcome close_session(uint64_t session_id);
    PrefixOutcome cancel_session(uint64_t session_id);

    // Sets the session's prefix to `tokens[0..n_tokens)`, acquiring/sharing the
    // chunk path. Replaces any previous path. Empty input is NODATA:empty-prefix.
    PrefixOutcome insert(uint64_t session_id, const int32_t * tokens, size_t n_tokens, InsertResult * out = nullptr);

    // Longest prefix of `tokens` reachable through nodes this session holds.
    // Never reads another session's node; `blocked_by_isolation` marks the
    // boundary. A miss is Ok with matched_chunks == 0.
    MatchResult lookup(uint64_t session_id, const int32_t * tokens, size_t n_tokens);

    // Releases the session's current prefix (the session stays open).
    PrefixOutcome clear(uint64_t session_id);

    // Creates a child session that shares the parent's path by reference.
    ForkReceipt fork_session(uint64_t parent_session, const OwnerKey & child_owner, uint64_t child_quota);

    // Reads one node's chunk tokens. Denied (RED:cross-session-leak) unless the
    // session references the node.
    PrefixOutcome chunk_tokens(uint64_t session_id, uint64_t node_id, std::vector<int32_t> & out) const;
    PrefixOutcome node_view(uint64_t session_id, uint64_t node_id, NodeView & out) const;
    PrefixOutcome session_view(uint64_t session_id, SessionView & out) const;
    PrefixOutcome snapshot(uint64_t session_id, SnapshotView & out) const;

    PrefixOutcome set_priority(uint64_t session_id, uint64_t node_id, uint32_t priority);
    PrefixOutcome pin(uint64_t session_id, uint64_t node_id, bool pinned);

    // Evicts unpinned, unreferenced leaves until live bytes <= target_bytes and
    // live nodes <= target_nodes, or nothing is left to evict.
    EvictResult evict(uint64_t target_bytes, uint32_t target_nodes, EvictionPolicy policy);
    EvictResult evict_all_unpinned();

    // Re-hashes every node on the session's path and checks parent/child and
    // byte accounting. Any inconsistency is RED:tamper.
    PrefixOutcome verify_integrity(uint64_t session_id);

    // Audit seam, enabled only by TreeConfig::allow_integrity_fault_injection.
    PrefixOutcome inject_node_mutation(uint64_t node_id, NodeMutation mutation);

    TreeStats   stats() const;
    TreeReceipt receipt() const;
    std::string canonical_state() const;
    std::string canonical_digest() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace prefix
}  // namespace cyber_llama

// -----------------------------------------------------------------------------
// Integration notes (not compiled; documented seams)
// -----------------------------------------------------------------------------
//
//   server (tools/server/server-context.cpp)
//     - llama_token is int32_t, so `insert(..., tokens, n)` takes llama_token
//       arrays directly (static_cast<int32_t> is a no-op on this platform).
//     - Before prefill: lookup(session, prompt, n) -> reuse `matched_chunks`
//       blocks; only the suffix needs computation. After prefill: insert().
//     - A request fork (parallel slot or speculative child) maps to
//       fork_session(parent, child_owner, quota).
//
//   llama-context KV cache
//     - One radix node corresponds to `chunk_tokens` consecutive KV cells. The
//       node id is the lease handle; a real cache would map node id -> KV row
//       range and use llama_memory_seq_cp() for the zero-copy fork (never
//       llama_memory_seq_rm()).
//     - Eviction must run through the memory module's own eviction, not by
//       deleting cells here: this tree only decides *which* prefix is cold.
