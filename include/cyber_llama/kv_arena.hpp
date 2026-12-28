#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic bounded KV/scratch arena allocator (R144).
//
// A page-aligned, best-fit free-list arena over a fixed-capacity backing store.
// Blocks carry generation handles: freeing a block leaves a tombstone that
// rejects a second free (RED:double-free), and reusing the slot bumps the
// generation so an old handle is rejected (RED:stale-handle). Reservations are
// charged against per-session and per-tenant quotas before any extent is
// consumed; commit zero-fills newly committed pages; grow extends in place when
// the adjacent extent is free and otherwise relocates the live bytes; shrink
// releases committed pages while keeping the reservation. Compaction packs all
// active blocks toward offset zero in current-offset order, preserving contents
// and handle identity while reporting old/new offsets.
//
// Fail-closed typing:
//   - "NODATA:<reason>" for absence (e.g. NODATA:uncommitted, NODATA:not-found)
//   - "RED:<reason>" for invalid input, stale/double-free handles, OOM, quota,
//     limit, overflow and detected backing tamper. Once verify_integrity()
//     detects tamper the arena is poisoned and refuses further mutation.
//
// Determinism: allocation decisions are ordered (best-fit, lowest offset on
// ties), all metadata is canonical, and state_digest()/trace_digest() are
// lowercase SHA-256 hex over canonical binary metadata + live bytes and over
// the operation log respectively.
//
// Classical CPU only, C++17 standard library only. No quantum speedup or
// measured throughput is claimed.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kv_arena {

constexpr uint64_t kArenaHardMaxCapacityBytes = 1ull << 28; // 256 MiB
constexpr uint64_t kArenaHardMaxPageBytes     = 1ull << 20; // 1 MiB
constexpr uint32_t kArenaHardMaxBlocks        = 1u << 20;

// Typed fail-closed status. Negative values are rejections, Ok is 0.
enum class ArenaCode : int32_t {
    Ok              = 0,
    InvalidConfig   = -1,  // RED: invalid arena configuration
    InvalidArgument = -2,  // RED: bad owner/size/offset/range
    InvalidHandle   = -3,  // RED: unknown handle id
    StaleHandle     = -4,  // RED: generation mismatch (reused slot)
    DoubleFree      = -5,  // RED: handle already released
    NotFound        = -6,  // NODATA: no such record
    Uncommitted     = -7,  // NODATA: block has no committed bytes
    OutOfMemory     = -8,  // RED: capacity/fragmentation exhaustion
    QuotaExceeded   = -9,  // RED: session/tenant quota
    LimitExceeded   = -10, // RED: block-size or block-count limit
    Overflow        = -11, // RED: alignment/size arithmetic overflow
    Tamper          = -12, // RED: integrity check failed / poisoned arena
};

const char * arena_code_name(ArenaCode code) noexcept;
const char * arena_code_reason(ArenaCode code) noexcept;
bool reason_is_nodata(const std::string & reason) noexcept;
bool reason_is_red(const std::string & reason) noexcept;

struct ArenaOutcome {
    ArenaCode   code   = ArenaCode::Ok;
    std::string reason = "OK"; // "OK" | "NODATA:<reason>" | "RED:<reason>"

    bool ok() const noexcept { return code == ArenaCode::Ok; }
};

// Ownership identity. Canonical form is "<tenant>/<session>". Both components
// must be non-empty, at most 128 bytes, and must not contain '/'.
struct ArenaOwner {
    std::string tenant;
    std::string session;

    std::string canonical() const;
    bool operator==(const ArenaOwner & other) const;
    bool operator<(const ArenaOwner & other) const;
};

struct ArenaConfig {
    uint64_t capacity_bytes                 = 1ull << 20; // page multiple, <= hard max
    uint64_t page_size                      = 4096;       // power of two
    uint64_t alignment                      = 64;         // power of two <= page_size
    uint64_t max_block_bytes                = 0;          // 0 => capacity_bytes
    uint32_t max_blocks                     = 1024;       // live block slots
    uint64_t default_session_quota_bytes    = 1ull << 18;
    uint64_t default_tenant_quota_bytes     = 1ull << 19;
};

struct KvArenaImpl;

struct BlockHandle {
    uint32_t id         = 0; // 0 is never valid
    uint32_t generation = 0;

    bool operator==(const BlockHandle & other) const {
        return id == other.id && generation == other.generation;
    }
    bool operator!=(const BlockHandle & other) const { return !(*this == other); }
};

struct BlockInfo {
    ArenaOutcome outcome;
    BlockHandle  handle;
    std::string  owner; // canonical "<tenant>/<session>"
    uint64_t     offset          = 0;
    uint64_t     reserved_bytes  = 0;
    uint64_t     committed_bytes = 0;
    uint64_t     content_checksum = 0;
    bool         active          = false;
    bool         has_data        = false;
};

struct ReserveReceipt {
    ArenaOutcome outcome;
    BlockHandle  handle;
    uint64_t     offset         = 0;
    uint64_t     reserved_bytes = 0;
};

struct BlockReceipt {
    ArenaOutcome outcome;
    BlockHandle  handle;
    uint64_t     offset          = 0;
    uint64_t     reserved_bytes  = 0;
    uint64_t     committed_bytes = 0;
    uint64_t     charge_delta    = 0; // quota delta charged on grow
    uint64_t     old_offset      = 0;
    bool         relocated       = false;
};

struct ReadReceipt {
    ArenaOutcome         outcome;
    std::vector<uint8_t> data;
};

struct WriteReceipt {
    ArenaOutcome outcome;
    uint64_t     bytes_written = 0;
    uint64_t     checksum      = 0;
};

struct FreeReceipt {
    ArenaOutcome outcome;
    uint64_t     offset         = 0;
    uint64_t     released_bytes = 0;
    uint32_t     free_extents   = 0;
    uint64_t     largest_free_extent = 0;
};

struct MovedBlock {
    uint32_t id             = 0;
    uint64_t old_offset     = 0;
    uint64_t new_offset     = 0;
    uint64_t reserved_bytes = 0;
    uint64_t copied_bytes   = 0;
};

struct CompactionReceipt {
    ArenaOutcome        outcome;
    uint64_t            blocks_moved      = 0;
    uint64_t            bytes_copied      = 0;
    uint32_t            free_extents_before = 0;
    uint32_t            free_extents_after  = 0;
    uint64_t            free_bytes_after    = 0;
    std::vector<MovedBlock> moves;
    std::string         digest_before;
    std::string         digest_after;
};

struct ArenaTelemetry {
    ArenaOutcome outcome;
    uint64_t capacity_bytes            = 0;
    uint64_t page_size                 = 0;
    uint64_t alignment                 = 0;
    uint64_t effective_max_block_bytes = 0;
    uint32_t max_blocks                = 0;
    uint64_t reserved_bytes            = 0;
    uint64_t committed_bytes           = 0;
    uint64_t free_bytes                = 0;
    uint64_t peak_reserved_bytes       = 0;
    uint64_t peak_committed_bytes      = 0;
    uint64_t active_blocks             = 0;
    uint64_t committed_blocks          = 0; // active blocks with committed_bytes > 0
    uint64_t reserved_uncommitted_blocks = 0;
    uint64_t free_extents              = 0;
    uint64_t largest_free_extent       = 0;
    uint64_t occupancy_ppm             = 0; // reserved / capacity
    uint64_t committed_ppm             = 0; // committed / capacity
    uint64_t fragmentation_ppm         = 0; // (free - largest) / free
    uint64_t reserve_calls             = 0;
    uint64_t commit_calls              = 0;
    uint64_t grow_calls                = 0;
    uint64_t shrink_calls              = 0;
    uint64_t write_calls               = 0;
    uint64_t free_calls                = 0;
    uint64_t compact_calls             = 0;
    uint64_t failed_allocations        = 0;
    uint64_t oom_rejections            = 0;
    uint64_t quota_rejections          = 0;
    uint64_t limit_rejections          = 0;
    uint64_t stale_handle_rejects      = 0;
    uint64_t double_free_rejects       = 0;
    uint64_t invalid_handle_rejects    = 0;
    uint64_t blocks_moved_total        = 0;
    uint64_t bytes_compacted_total     = 0;
    uint64_t tamper_events             = 0;
    bool     poisoned                  = false;
};

struct OwnerUsage {
    ArenaOutcome outcome;
    ArenaOwner   owner;
    uint64_t     session_used   = 0;
    uint64_t     session_quota  = 0;
    uint64_t     tenant_used    = 0;
    uint64_t     tenant_quota   = 0;
    uint64_t     global_used    = 0;
    uint64_t     global_quota   = 0;
};

struct IntegrityReport {
    ArenaOutcome outcome;
    uint64_t     active_blocks = 0;
    uint64_t     bytes_checked = 0;
    uint64_t     tamper_events = 0;
    std::string  digest;
};

struct ArenaReceipt {
    ArenaOutcome outcome;
    uint64_t     capacity_bytes         = 0;
    uint64_t     reserved_bytes         = 0;
    uint64_t     committed_bytes        = 0;
    uint64_t     free_bytes             = 0;
    uint64_t     peak_reserved_bytes    = 0;
    uint64_t     active_blocks          = 0;
    uint64_t     committed_blocks       = 0;
    uint64_t     free_extents           = 0;
    uint64_t     largest_free_extent    = 0;
    uint64_t     occupancy_ppm          = 0;
    uint64_t     fragmentation_ppm      = 0;
    uint64_t     reserve_calls          = 0;
    uint64_t     commit_calls           = 0;
    uint64_t     grow_calls             = 0;
    uint64_t     shrink_calls           = 0;
    uint64_t     free_calls             = 0;
    uint64_t     compact_calls          = 0;
    uint64_t     failed_allocations     = 0;
    uint64_t     quota_rejections       = 0;
    uint64_t     stale_handle_rejects   = 0;
    uint64_t     double_free_rejects    = 0;
    uint64_t     tamper_events          = 0;
    bool         poisoned               = false;
    std::string  state_digest;
    std::string  trace_digest;
};

class KvArena {
public:
    explicit KvArena(const ArenaConfig & config = ArenaConfig());
    ~KvArena();

    KvArena(KvArena && other) noexcept;
    KvArena & operator=(KvArena && other) noexcept;
    KvArena(const KvArena &) = delete;
    KvArena & operator=(const KvArena &) = delete;

    // Configuration outcome (Ok, or RED:invalid-config). Invalid arenas fail
    // closed with InvalidConfig on every operation.
    ArenaOutcome config_status() const;
    const ArenaConfig & config() const;

    // Reserve an aligned, page-granular region; charges owner quotas. The
    // block is reserved-but-uncommitted until commit().
    ReserveReceipt reserve(const ArenaOwner & owner, uint64_t bytes);

    // Commit up to `bytes` within the reservation (page-rounded, zero-filled
    // extension). Committing within already-committed bytes is an Ok no-op.
    BlockReceipt commit(BlockHandle handle, uint64_t bytes);

    // Grow committed bytes to cover `new_size`, extending the reservation in
    // place when adjacent free space allows, else relocating the reservation.
    BlockReceipt grow(BlockHandle handle, uint64_t new_size);

    // Shrink committed bytes (page-rounded down); reservation is retained.
    BlockReceipt shrink(BlockHandle handle, uint64_t new_size);

    // Release a reservation and coalesce with adjacent free extents.
    FreeReceipt free(BlockHandle handle);

    // Write within committed bytes and refresh the block content checksum.
    WriteReceipt write(BlockHandle handle, uint64_t offset,
                       const uint8_t * data, uint64_t len);

    // Read the full committed payload of a block (NODATA:uncommitted if none).
    ReadReceipt read(BlockHandle handle) const;

    // Inspect a live block (NODATA:not-found for an inactive live-less slot?).
    BlockInfo info(BlockHandle handle) const;

    // Deterministically pack active blocks toward offset 0, preserving live
    // contents and handle identity and reporting every moved block.
    CompactionReceipt compact();

    // Re-validate metadata invariants and live content checksums. A mismatch
    // poisons the arena (RED:tamper) and refuses further mutation.
    IntegrityReport verify_integrity();

    ArenaTelemetry telemetry() const;
    OwnerUsage owner_usage(const ArenaOwner & owner) const;

    // Quota overrides. Zero is rejected; lowering below current usage is
    // allowed and blocks future growth until usage drops.
    ArenaOutcome set_session_quota(const ArenaOwner & owner, uint64_t bytes);
    ArenaOutcome set_tenant_quota(const std::string & tenant, uint64_t bytes);

    // Deterministic SHA-256 receipts.
    ArenaReceipt receipt() const;
    std::string state_digest() const;
    std::string trace_digest() const;

    // Test-only fault injection: XOR one backing-store byte without updating
    // metadata/checksums so verify_integrity() must report tamper.
    bool debug_flip_backing_byte(uint64_t offset, uint8_t mask);

private:
    std::unique_ptr<KvArenaImpl> impl_;
};

} // namespace kv_arena
} // namespace cyber_llama
