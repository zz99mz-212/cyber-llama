#pragma once

// -----------------------------------------------------------------------------
// Paged compressed-KV memory hierarchy (clean-room prototype, R266).
//
// Purely CLASSICAL CPU code (C++17 standard library only). No quantum
// algorithm, quantum speedup or hardware claim is made. All fixtures in the
// accompanying test are SYNTHETIC; every measurement is a proof obligation,
// not a model-quality claim.
//
// The manager owns a two-tier KV page hierarchy:
//
//   hot tier   : decoded (decompressed) fixed-size pages in an LRU cache with
//                a bounded page count and byte cap. Pages may be pinned or
//                marked attention-critical; both are immune to eviction.
//   cold tier  : compressed pages, one sealed KVG1 envelope per page
//                (kv_codec_guard). The envelope authenticates the page with
//                FNV-1a-64 checksum + SHA-256, carries tenant/session/rights
//                tags and the measured relative error of the decoded page, and
//                wraps the inner codec wire produced by one of:
//                  RawF32       "raw.f32.v1"  little-endian f32 (lossless)
//                  QuantLadder  "kvql.v1"     kv_quant_ladder (lossy/lossless)
//                  ShardKv      "shkv.v1"     shard_kv (lossy/exact lane)
//
// On-demand fault-in validates the cold record (stored checksum + SHA, then
// the guard, then the inner codec), decodes into the hot tier, and updates the
// metrics. Prefetch and next-page lookahead warm the hot tier early. A
// decompression/guard failure marks the page poisoned and, when a recompute
// callback is installed and stale recompute is allowed, the page is
// regenerated, re-encoded and served (typed, never silent).
//
// Determinism: every container is ordered (std::map / explicit LRU list),
// eviction is LRU with a stable page-order tie-break, lookahead is ascending
// page order, and latency is a deterministic MODELED tick count (not wall
// clock). Two identical traces on fresh managers produce identical metrics and
// an identical self-hashed receipt.
//
// Ownership: pages are namespaced by tenant ("<tenant>/<session>" OwnerKey
// from kv_codec_guard). The tenant is the page-key namespace; the creating
// session, rights bitmask and owner tag are recorded per page and checked on
// every access (default-deny). Unknown rights bits are rejected.
//
// Typed absence: every outcome renders as "OK" | "NODATA:<reason>" |
// "RED:<reason>". Missing data is never a zero, a guess or a pass.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "cyber_llama/kv_codec_guard.hpp"
#include "cyber_llama/kv_quant_ladder.hpp"
#include "cyber_llama/shard_kv.hpp"

namespace cyber_llama {
namespace kvpaged {

// -----------------------------------------------------------------------------
// Limits / modeled latency constants
// -----------------------------------------------------------------------------

constexpr uint32_t kMaxHotCapacityPagesHard = 1u << 20;
constexpr uint32_t kMaxPagesHard            = 1u << 20;
constexpr uint64_t kMaxBytesHard            = 1ull << 34; // 16 GiB
constexpr uint32_t kMaxPageElementsHard     = 1u << 22;
constexpr uint32_t kMaxEventLogEntries      = 4096;

// Deterministic MODELED latency model (ticks, not nanoseconds).
constexpr uint64_t kModeledHitTicks        = 1;
constexpr uint64_t kModeledGuardTicks      = 8;
constexpr uint64_t kModeledFaultBaseTicks  = 12;
constexpr uint64_t kModeledDecodeTicksKb   = 1; // per started KiB of wire
constexpr uint64_t kModeledEvictTicks      = 1;

// -----------------------------------------------------------------------------
// Typed status
// -----------------------------------------------------------------------------

enum class Code : int32_t {
    Ok = 0,
    InvalidArgument = -1,      // RED:invalid-argument
    InvalidConfig = -2,        // RED:invalid-config
    NotFound = -3,             // NODATA:not-found
    OwnershipDenied = -4,      // RED:ownership-denied
    RightsDenied = -5,         // RED:rights-denied
    BoundsExceeded = -6,       // RED:bounds-exceeded
    ColdTierFull = -7,         // RED:cold-tier-full
    HotTierFull = -8,          // RED:hot-tier-full
    GuardRejected = -9,        // RED:guard-rejected
    TamperDetected = -10,      // RED:tamper-detected
    ChecksumMismatch = -11,    // RED:checksum-mismatch
    ShaMismatch = -12,         // RED:sha-mismatch
    CodecFailed = -13,         // RED:codec-failed
    ErrorBudgetExceeded = -14, // RED:error-budget-exceeded
    StaleNoRecompute = -15,    // NODATA:stale-no-recompute
    RecomputeFailed = -16,     // RED:recompute-failed
    Pinned = -17,              // RED:pinned
    DuplicatePage = -18,       // RED:duplicate-page
    Closed = -19,              // RED:closed
    EmptyInput = -20,          // NODATA:empty-input
};

const char * code_reason(Code code) noexcept;
bool code_ok(Code code) noexcept;
bool code_is_nodata(Code code) noexcept;

struct Status {
    Code        code   = Code::Ok;
    std::string reason = "OK";

    bool ok() const noexcept { return code == Code::Ok; }
};

// -----------------------------------------------------------------------------
// Codecs
// -----------------------------------------------------------------------------

enum class PageCodec : uint8_t {
    RawF32 = 0,       // lossless raw f32
    QuantLadder = 1,  // kv_quant_ladder
    ShardKv = 2,      // shard_kv
};

const char * page_codec_name(PageCodec codec) noexcept;
const char * page_codec_id(PageCodec codec) noexcept;

struct CodecConfig {
    PageCodec codec = PageCodec::ShardKv;
    // Target relative Frobenius error bound, finite in [0, 1]. 0 = lossless.
    double    max_rel_error = 0.05;
    // Force the codec's exact/lossless lane.
    bool      force_lossless = false;
    // Allow a recorded lossless fallback when the lossy lane cannot satisfy
    // the error budget. When false the store fails ErrorBudgetExceeded.
    bool      allow_lossless_fallback = true;

    // kv_quant_ladder knobs (QuantLadder).
    uint8_t   quant_bits = 8;
    uint32_t  quant_block_size = 32;
    bool      quant_rotate = true;
    kvquant::KvQuantMode quant_mode = kvquant::KvQuantMode::Symmetric;

    // shard_kv knobs (ShardKv); max_rel_error/force_lossless are overridden
    // by the fields above.
    shardkv::ShardKvConfig shard;
};

struct PageCodecStats {
    PageCodec codec = PageCodec::RawF32;
    bool      lossless = false;
    bool      fallback_used = false;
    uint64_t  raw_bytes = 0;
    uint64_t  wire_bytes = 0;
    double    rel_error = 0.0; // independently measured by the page manager
    std::string detail;
};

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

// Guard policy pre-populated for the page codecs (allowlist, read+decode,
// owner match, replay/duplicate ledgers on). Callers may narrow it; a
// configured codec outside the allowlist is rejected by create().
kvguard::GuardPolicy default_guard_policy();

struct Config {
    uint32_t tokens_per_page = 8;
    uint32_t dim = 32;

    uint32_t hot_capacity_pages = 4;
    uint64_t max_hot_bytes = 1ull << 22;

    uint32_t max_pages = 1024;
    uint64_t max_cold_bytes = 1ull << 22;
    uint32_t max_page_elements = 1u << 20;

    // Next-page lookahead used by prefetch_lookahead().
    uint32_t lookahead_pages = 2;

    // Failure policy.
    bool allow_stale_recompute = true;
    bool verify_sha_on_fault = true;
    bool enforce_error_budget = true;

    // Bounded deterministic event log (fault/prefetch order).
    uint32_t max_event_log = 256;

    CodecConfig codec;
    kvguard::GuardPolicy guard = default_guard_policy();
};

bool config_valid(const Config & cfg, std::string * reason = nullptr);
std::string config_canonical(const Config & cfg);

// -----------------------------------------------------------------------------
// Ownership / page identity
// -----------------------------------------------------------------------------

struct AccessContext {
    kvguard::OwnerKey owner;
    uint64_t rights = kvguard::kRightRead | kvguard::kRightDecode;
};

// Tenant-namespaced page identity: "<tenant>#<page>".
struct PageKey {
    std::string tenant;
    uint64_t    page = 0;

    std::string canonical() const;
    bool operator==(const PageKey & other) const noexcept {
        return page == other.page && tenant == other.tenant;
    }
    bool operator!=(const PageKey & other) const noexcept { return !(*this == other); }
    bool operator<(const PageKey & other) const noexcept {
        if (tenant != other.tenant) return tenant < other.tenant;
        return page < other.page;
    }
};

enum class PageState : uint8_t { Valid = 0, Stale = 1, Poisoned = 2 };
const char * page_state_name(PageState state) noexcept;

// -----------------------------------------------------------------------------
// Results / metrics / receipt
// -----------------------------------------------------------------------------

struct StoreResult {
    Status         status;
    bool           replaced = false;
    PageCodec      codec = PageCodec::RawF32;
    bool           lossless = false;
    bool           fallback_used = false;
    bool           hot = false;
    uint32_t       tokens = 0;
    uint32_t       dim = 0;
    uint64_t       raw_bytes = 0;
    uint64_t       wire_bytes = 0;
    uint64_t       envelope_bytes = 0;
    double         rel_error = 0.0;
    std::string    envelope_sha256;
};

struct GetResult {
    Status         status;
    bool           hit = false;        // served from the hot tier
    bool           fault = false;      // cold -> hot fault-in happened
    bool           prefetched = false; // the hot entry came from a prefetch
    bool           stale = false;      // page was marked stale
    bool           recomputed = false; // stale/poisoned page was regenerated
    uint64_t       modeled_ticks = 0;  // synchronous (critical-path) ticks
    std::vector<float> data;
};

struct PageInfo {
    PageKey        key;
    kvguard::OwnerKey owner;
    uint64_t       session_tag = 0;
    uint64_t       rights = 0;
    PageCodec      codec = PageCodec::RawF32;
    PageState      state = PageState::Valid;
    bool           lossless = false;
    bool           hot = false;
    uint32_t       pin_count = 0;
    bool           attention_critical = false;
    uint32_t       tokens = 0;
    uint32_t       dim = 0;
    uint64_t       generation = 0;
    uint64_t       raw_bytes = 0;
    uint64_t       wire_bytes = 0;
    uint64_t       envelope_bytes = 0;
    double         rel_error = 0.0;
    uint64_t       checksum = 0;
    std::string    envelope_sha256;
};

struct Metrics {
    // Request counters.
    uint64_t requests = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t faults = 0;

    // Prefetch counters.
    uint64_t prefetch_requests = 0;
    uint64_t prefetch_fills = 0;
    uint64_t prefetch_used = 0;   // prefetched page later requested while hot
    uint64_t prefetch_wasted = 0; // prefetched page evicted before use

    // Cache / retention counters.
    uint64_t evictions = 0;
    uint64_t pinned_protections = 0;
    uint64_t hot_insertions = 0;

    // Codec / integrity counters.
    uint64_t decompress_calls = 0;
    uint64_t decompress_failures = 0;
    uint64_t guard_rejections = 0;
    uint64_t tamper_detections = 0;

    // Stale / recovery counters.
    uint64_t stale_marks = 0;
    uint64_t stale_recomputes = 0;
    uint64_t stale_failures = 0;
    uint64_t stale_serves = 0;

    // Store counters.
    uint64_t stores = 0;
    uint64_t store_rejections = 0;
    uint64_t replacements = 0;

    // Gauges (recomputed from the live tiers).
    uint64_t pages_live = 0;
    uint64_t pages_poisoned = 0;
    uint64_t pages_stale = 0;
    uint64_t hot_pages = 0;
    uint64_t hot_bytes = 0;
    uint64_t peak_hot_bytes = 0;
    uint64_t cold_wire_bytes = 0;
    uint64_t uncompressed_paging_bytes = 0;
    double   cold_ratio = 0.0;    // cold_wire / uncompressed
    double   memory_saving = 0.0; // 1 - cold_ratio

    // Deterministic modeled latency (ticks).
    uint64_t modeled_ticks = 0;          // all work, including prefetch
    uint64_t modeled_critical_ticks = 0; // synchronous request path only
    uint64_t modeled_guard_ticks = 0;
    uint64_t modeled_decode_ticks = 0;
    uint64_t modeled_evict_ticks = 0;

    // Deterministic bounded event order.
    std::vector<uint64_t> fault_order;
    std::vector<uint64_t> prefetch_order;
};

struct TenantMetrics {
    std::string tenant;
    uint64_t pages = 0;
    uint64_t hot_pages = 0;
    uint64_t cold_bytes = 0;
    uint64_t raw_bytes = 0;
    uint64_t requests = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t faults = 0;
    uint64_t evictions = 0;
    uint64_t errors = 0;
    uint64_t ticks = 0;
};

struct Receipt {
    std::string canonical;
    std::string sha256; // self digest of `canonical`
};

// -----------------------------------------------------------------------------
// Recompute seam
// -----------------------------------------------------------------------------

// Called when a stale/poisoned page must be regenerated. Must fill exactly
// tokens*dim finite values for the page. Returns a typed Status.
using RecomputeFn = std::function<Status(const PageKey & key,
                                        uint32_t tokens, uint32_t dim,
                                        std::vector<float> & out)>;

// -----------------------------------------------------------------------------
// Manager
// -----------------------------------------------------------------------------

class PagedCompressedKv;
struct CreateResult {
    Status status;
    std::unique_ptr<PagedCompressedKv> manager;
};

class PagedCompressedKv {
public:
    ~PagedCompressedKv();
    PagedCompressedKv(const PagedCompressedKv &) = delete;
    PagedCompressedKv & operator=(const PagedCompressedKv &) = delete;
    PagedCompressedKv(PagedCompressedKv &&) = delete;
    PagedCompressedKv & operator=(PagedCompressedKv &&) = delete;

    static CreateResult create(const Config & cfg);

    const Config & config() const;

    // Recompute seam must be installed before use.
    void set_recompute_fn(RecomputeFn fn);

    // ---- cold tier ingest -------------------------------------------------
    // Stores one fixed-size page (tokens == cfg.tokens_per_page, dim ==
    // cfg.dim). A duplicate page fails DuplicatePage unless replace is true.
    StoreResult store_page(const AccessContext & access, uint64_t page,
                           const float * data, bool pin = false,
                           bool replace = false);

    // Same, but this page uses an explicit codec (must be in the guard
    // allowlist). The codec is recorded per page, so the cold tier may mix
    // lossless and lossy pages.
    StoreResult store_page_with_codec(const AccessContext & access, uint64_t page,
                                      const float * data, PageCodec codec,
                                      bool pin = false, bool replace = false);

    // ---- hot tier access --------------------------------------------------
    GetResult get_page(const AccessContext & access, uint64_t page);
    Status    prefetch_page(const AccessContext & access, uint64_t page);
    Status    prefetch_lookahead(const AccessContext & access, uint64_t from_page,
                                 uint32_t count, uint32_t * out_prefetched = nullptr);

    // ---- retention --------------------------------------------------------
    Status pin_page(const AccessContext & access, uint64_t page);
    Status unpin_page(const AccessContext & access, uint64_t page);
    Status set_attention_critical(const AccessContext & access, uint64_t page,
                                  bool critical);
    Status evict_page(const AccessContext & access, uint64_t page);
    Status clear_hot();

    // ---- lifecycle / inspection ------------------------------------------
    Status mark_stale(const AccessContext & access, uint64_t page);
    Status remove_page(const AccessContext & access, uint64_t page);
    bool   contains(const AccessContext & access, uint64_t page) const;
    Status page_info(const AccessContext & access, uint64_t page, PageInfo & out) const;

    std::vector<PageKey> hot_keys() const; // LRU order, most recent first

    const Metrics & metrics() const;
    std::map<std::string, TenantMetrics> tenant_metrics() const;

    std::string canonical_state() const;
    std::string state_digest() const;
    Receipt receipt() const;

    void close();
    bool closed() const;

    // ---- adversarial fixture seam (tests only) ----------------------------
    // Returns the stored envelope bytes, or nullptr when the page is absent.
    const std::vector<uint8_t> * debug_envelope(const AccessContext & access,
                                               uint64_t page) const;
    // Replaces the stored envelope. When update_record_metadata is true the
    // record checksum/SHA/length fields are recomputed from the new bytes
    // (simulating a coherent-but-malicious cold store); when false the old
    // metadata is kept (simulating bit tamper). Never validates the envelope.
    bool debug_replace_envelope(const AccessContext & access, uint64_t page,
                                std::vector<uint8_t> envelope,
                                bool update_record_metadata);

private:
    explicit PagedCompressedKv(const Config & cfg);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Execution-class tag: classical CPU only, never a quantum claim.
const char * execution_class() noexcept;
const char * scope_note() noexcept;

} // namespace kvpaged
} // namespace cyber_llama
