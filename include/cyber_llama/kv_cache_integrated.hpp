// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_cache_integrated; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (integration/composition of existing KV modules).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// Integrated deterministic compressed-KV cache manager prototype (R241).
//
// Clean-room composition of existing classical CPU modules:
//   - prefix_tree       : prompt prefix blocks, sessions, ownership, LRU/pin
//   - kv_quant_ladder   : codec/config selection under error + byte budget,
//                         lossless raw fallback, checksummed wire, decode
//   - kv_cache_store    : persistent bounded journal store with ownership tags,
//                         CRC32/SHA-256 verification, optional in-memory mode
//   - kv_codec_guard    : safe at-rest envelope with owner/session/rights tags,
//                         FNV + SHA-256, expansion/error bounds and quarantine
//
// The manager is a prototype: it models compressed KV blocks, prefix reuse,
// deterministic receipts and typed failures on synthetic traces. It does not
// allocate or move real llama.cpp KV cells. Classical CPU only; no quantum
// algorithm, speedup or hardware claim is made.
//
// Typed outcomes:
//   - OK
//   - NODATA:<reason> for absence (not-found, expired, empty-prompt, ...)
//   - RED:<reason>   for refused/failed integrity, budget, authorization,
//                    codec, guard or store conditions
//   Missing data is never a zero, guess or pass. Faults fall back to
//   recomputation (and optionally lossless caching) and are recorded in both
//   the prompt result and the cumulative stats/receipts.
//
// Dependencies: C++17 standard library in this header; implementation links
// prefix_tree.cpp, kv_cache_store.cpp, kv_quant_ladder.cpp (+ spectral_kernels)
// and kv_codec_guard.cpp.
// -----------------------------------------------------------------------------

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvint {

constexpr size_t   kKvIntDigestBytes = 32;
constexpr uint32_t kKvIntMaxKvDim    = 65536;
constexpr uint32_t kKvIntMaxChunks   = 65536;

// -----------------------------------------------------------------------------
// Typed outcomes
// -----------------------------------------------------------------------------

enum class KvIntCode : int32_t {
    Ok = 0,
    // NODATA
    NotFound          = -1,
    Expired           = -2,
    EmptyPrompt       = -3,
    SessionClosed     = -4,
    // RED
    InvalidArgument        = -10,
    InvalidOwner           = -11,
    RightsDenied           = -12,
    DuplicateSession       = -13,
    SessionCapacity        = -14,
    ByteBudget             = -15,
    ErrorBudget            = -16,
    CodecError             = -17,
    GuardRejected          = -18,
    Tamper                 = -19,
    StoreError             = -20,
    QuotaExceeded          = -21,
    NotEvictable           = -22,
    InvalidConfig          = -23,
    FaultInjectionDisabled = -24,
    Closed                 = -25,
    Oversize               = -26,
};

const char * kvint_code_reason(KvIntCode code) noexcept;
bool         kvint_is_red(const std::string & reason) noexcept;
bool         kvint_is_nodata(const std::string & reason) noexcept;

struct IStatus {
    KvIntCode   code   = KvIntCode::Ok;
    std::string reason = "OK";
    std::string detail;

    bool ok() const noexcept { return code == KvIntCode::Ok; }
};

IStatus kvint_status(KvIntCode code, const std::string & detail = std::string());
std::string kvint_sha256_hex(const void * data, size_t len);

// -----------------------------------------------------------------------------
// Identity / configuration
// -----------------------------------------------------------------------------

struct Identity {
    std::string tenant;
    std::string session;
    std::string rights;  // "public" | "internal" | "restricted" (default-deny)

    std::string canonical() const;
    bool        valid(std::string * why = nullptr) const;
    bool        operator==(const Identity & other) const noexcept {
        return tenant == other.tenant && session == other.session && rights == other.rights;
    }
    bool operator!=(const Identity & other) const noexcept { return !(*this == other); }
};

struct ManagerConfig {
    // Storage backend: root_dir non-empty selects the persistent journal store;
    // otherwise an in-memory bounded map is used.
    std::string root_dir;

    // Prefix tree / prompt blocks.
    uint32_t chunk_tokens     = 8;
    uint64_t tree_max_bytes   = 1ull << 20;
    size_t   tree_max_nodes   = 1024;
    uint32_t tree_max_depth   = 128;
    size_t   max_sessions     = 16;
    bool     tree_auto_evict  = true;

    // Manager block cache bounds (stored payload bytes, deterministic LRU).
    uint32_t max_blocks        = 256;
    uint64_t max_live_bytes    = 1ull << 20;
    uint64_t max_block_raw_bytes = 1ull << 20;  // 0 disables the per-block cap

    // Codec selection.
    std::array<uint8_t, 4> bit_ladder = {{2, 4, 8, 16}};
    size_t   bit_ladder_len   = 4;
    double   max_rel_error    = 0.02;
    uint32_t quant_block_size = 32;
    bool     rotate           = true;
    uint64_t block_wire_budget = 0;  // per-block quant wire cap; 0 disables
    bool     lossless_fallback = true;
    bool     force_lossless    = false;  // exact baseline / control
    bool     enable_guard      = true;

    // Deterministic logical-tick expiry (0 = never expires).
    uint64_t block_ttl_ticks = 0;

    // Persistent store bounds (used when root_dir is non-empty).
    uint64_t store_quota_bytes          = 64ull << 20;
    uint64_t store_max_payload_bytes    = 1ull << 20;
    uint64_t store_session_quota_bytes  = 0;
    uint32_t store_max_blocks           = 4096;
    uint64_t store_max_file_bytes       = 64ull << 20;
    bool     store_fsync_on_append      = false;
    bool     store_persist_index        = true;

    // Audit-only fault-injection seam for tamper tests; off by default.
    bool     allow_fault_injection = false;
};

IStatus manager_config_valid(const ManagerConfig & cfg);

// -----------------------------------------------------------------------------
// Public metadata / result / stats / receipts
// -----------------------------------------------------------------------------

struct BlockInfo {
    std::string key;
    std::string chunk_digest;
    Identity    owner;
    uint32_t    tokens          = 0;
    uint32_t    kv_dim          = 0;
    uint32_t    elements        = 0;
    uint32_t    bits            = 0;
    bool        lossless        = false;
    bool        rotated         = false;
    bool        pinned          = false;
    uint64_t    hits            = 0;
    uint64_t    created_tick    = 0;
    uint64_t    last_used_tick  = 0;
    uint64_t    expires_tick    = 0;
    uint64_t    raw_bytes       = 0;
    uint64_t    quant_wire_bytes = 0;
    uint64_t    stored_bytes    = 0;
    double      rel_error       = 0.0;
    std::string quant_sha256;
    std::string stored_sha256;
};

struct LoadResult {
    IStatus    status;
    bool       rejected         = false;
    bool       expired          = false;
    bool       metadata_present = false;
    std::vector<float> values;
    BlockInfo  info;
};

struct PromptResult {
    IStatus    status;
    uint32_t   tokens_total      = 0;
    uint32_t   kv_dim            = 0;
    uint32_t   chunks_total      = 0;
    uint32_t   chunks_reused     = 0;
    uint32_t   chunks_computed   = 0;
    uint32_t   chunks_failed_store = 0;
    uint32_t   tree_matched_chunks = 0;
    uint32_t   tokens_reused     = 0;
    uint32_t   tokens_computed   = 0;
    uint64_t   raw_bytes_total   = 0;
    uint64_t   prefill_bytes_saved = 0;
    uint64_t   prefill_wire_bytes_written = 0;
    uint64_t   prefill_stored_bytes_written = 0;
    double     max_rel_error     = 0.0;
    uint32_t   blocks_evicted    = 0;
    uint64_t   bytes_evicted     = 0;
    std::vector<float>    kv_out;             // tokens * kv_dim reconstructed KV
    std::vector<uint8_t>  reused_chunk_flags; // 1 = served from cache
    std::vector<std::string> chunk_digests;
    std::vector<std::string> block_keys;
    std::vector<std::string> rejections;      // typed reasons, in chunk order
    std::string receipt_canonical;
    std::string receipt_sha256;
};

struct Stats {
    uint64_t prompts            = 0;
    uint64_t tokens_seen        = 0;
    uint64_t tokens_reused      = 0;
    uint64_t tokens_computed    = 0;
    uint64_t chunks_seen        = 0;
    uint64_t chunks_reused      = 0;
    uint64_t chunks_computed    = 0;
    uint64_t blocks_stored      = 0;
    uint64_t blocks_hits        = 0;
    uint64_t blocks_misses      = 0;
    uint64_t blocks_removed     = 0;
    uint64_t blocks_evicted     = 0;
    uint64_t blocks_expired     = 0;
    uint64_t blocks_pinned      = 0;
    uint64_t reject_missing     = 0;
    uint64_t reject_expired     = 0;
    uint64_t reject_tamper      = 0;
    uint64_t reject_guard       = 0;
    uint64_t reject_codec       = 0;
    uint64_t reject_budget      = 0;
    uint64_t lossless_fallbacks = 0;
    uint64_t recomputes         = 0;
    uint64_t recompute_without_store = 0;
    uint64_t bytes_stored_written = 0;
    uint64_t wire_bytes_written   = 0;
    uint64_t raw_bytes_written    = 0;
    uint64_t bytes_evicted        = 0;
    uint64_t bytes_reused         = 0;
    uint64_t prefill_bytes_saved  = 0;
    uint64_t store_errors         = 0;
    uint64_t sessions_opened      = 0;
    uint64_t sessions_closed      = 0;
    uint32_t live_blocks          = 0;
    uint64_t live_raw_bytes       = 0;
    uint64_t live_quant_wire_bytes = 0;
    uint64_t live_stored_bytes    = 0;
    uint64_t peak_live_blocks     = 0;
    uint64_t peak_live_stored_bytes = 0;
    uint64_t evictions            = 0;
    double   live_compression_ratio = 1.0;  // quant_wire / raw
    double   live_storage_ratio     = 1.0;  // stored / raw

    std::string canonical() const;
    std::string sha256() const;
};

struct Receipt {
    uint64_t prompts          = 0;
    uint64_t open_sessions    = 0;
    uint64_t live_blocks      = 0;
    uint64_t live_raw_bytes   = 0;
    uint64_t live_stored_bytes = 0;
    uint64_t hits             = 0;
    uint64_t misses           = 0;
    uint64_t recomputes       = 0;
    uint64_t evictions        = 0;
    std::string state_canonical;
    std::string state_digest;
    std::string receipt_canonical;
    std::string receipt_sha256;
};

struct EvictResult {
    IStatus status;
    uint32_t evicted_blocks = 0;
    uint64_t reclaimed_bytes = 0;
    std::vector<std::string> evicted_keys;
};

// -----------------------------------------------------------------------------
// Integrated cache manager
// -----------------------------------------------------------------------------

class IntegratedKvCache {
  public:
    explicit IntegratedKvCache(const ManagerConfig & cfg = ManagerConfig());
    ~IntegratedKvCache();

    IntegratedKvCache(IntegratedKvCache && other) noexcept;
    IntegratedKvCache & operator=(IntegratedKvCache && other) noexcept;
    IntegratedKvCache(const IntegratedKvCache &)             = delete;
    IntegratedKvCache & operator=(const IntegratedKvCache &) = delete;

    IStatus open_status() const;
    IStatus close();
    bool    is_open() const;
    const ManagerConfig & config() const;

    IStatus open_session(const Identity & identity, uint64_t quota_bytes, uint64_t & session_id);
    IStatus close_session(uint64_t session_id);

    // Process one synthetic/new prompt: reuse verified cached chunk blocks for
    // the leading/shared prefix, encode and cache the remaining chunks, and
    // fall back to recomputation on any rejected/expired/tampered/over-budget
    // block. `kv` is the ground-truth KV for all tokens (tokens * kv_dim floats).
    IStatus process_prompt(uint64_t session_id, const std::vector<int32_t> & tokens,
                           const std::vector<float> & kv, uint32_t kv_dim,
                           PromptResult & out);

    // Direct verified load (metadata path; does not recompute).
    IStatus load_block(uint64_t session_id, const std::string & block_key,
                       std::vector<float> & values_out, LoadResult * detail = nullptr);

    IStatus pin_block(uint64_t session_id, const std::string & block_key, bool pinned);
    IStatus remove_block(uint64_t session_id, const std::string & block_key);
    IStatus block_info(uint64_t session_id, const std::string & block_key, BlockInfo & out) const;
    IStatus list_blocks(uint64_t session_id, std::vector<BlockInfo> & out) const;

    // Evict deterministic LRU unpinned blocks until both bounds hold.
    EvictResult evict(uint32_t target_blocks, uint64_t target_bytes);

    // Deterministic logical clock for TTL tests and receipts.
    void     advance_ticks(uint64_t n = 1);
    uint64_t current_tick() const;

    Stats    stats() const;
    Receipt  receipt() const;
    std::string canonical_state() const;
    std::string canonical_digest() const;

    // Audit seam (requires allow_fault_injection): mode 0 mutates stored payload
    // without touching metadata (SHA/tamper check catches it); mode 1 mutates
    // and updates the metadata payload digest so the guard envelope check is
    // the rejecting layer.
    IStatus inject_block_mutation(uint64_t session_id, const std::string & block_key,
                                  uint32_t mode);

    // Deterministic helpers (public for verification/tests).
    static std::string chunk_digest_hex(const int32_t * tokens, size_t n_tokens);
    static std::string block_key_for_chunk(const Identity & owner, const int32_t * tokens,
                                           size_t n_tokens, uint32_t kv_dim);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace kvint
}  // namespace cyber_llama
