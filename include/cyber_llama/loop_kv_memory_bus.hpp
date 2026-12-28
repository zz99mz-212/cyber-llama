#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic LOOP-INDEXED COMPRESSED KV MEMORY BUS (PROTOTYPE).
//
// Purely CLASSICAL CPU numerical code (C++17 standard library only). No
// quantum algorithm, quantum speedup, GPU or accelerator claim is made.
// Everything is deterministic: identical inputs produce bit-identical wire
// bytes, tier decisions and receipts.
//
// Why
// ---
// A looped / multi-hop transformer re-runs its core for several passes
// (Plan 42 loop semantics, Plan 48 multi-hop inference). A naive cache keeps a
// full KV copy per pass, so memory grows linearly in the loop count. In a
// converged loop the per-pass KV barely moves, so the immutable base KV can be
// stored once and each pass can be represented as a residual delta against it.
// This prototype is that bus:
//
//   * base pass (loop 0): the immutable shared KV, stored losslessly once;
//   * shadow passes (1 .. n_loops-2): residual deltas against the base row,
//     compressed with KVMP / KVRE / KVQL under a certified ROW-level error
//     budget, or stored as an exact f32 delta when the codec cannot certify it;
//   * final pass (n_loops-1): staging rows that are ALWAYS lossless. They are
//     committed into the base slots by commit_final_pass(); staging is
//     transient and is freed at commit, so it is reported separately from the
//     steady-state shadow footprint.
//
// Hard budget (Plan 42 / KG-42-3, INV-42-4)
// -----------------------------------------
//   kv_bytes_looped / kv_bytes_base <= max_ratio   (default and hard max 1.25)
//
// `kv_bytes_base` is the stored size of ONE base pass (row payloads + row
// records). `kv_bytes_looped` is the steady-state shared footprint
// base + shadow deltas. Final-pass staging is transient (it replaces the base
// at commit) and is reported as `kv_bytes_staged`; it is never silently folded
// into the budget. An ingest that would push the ratio over the limit is
// refused with RED:kv-budget-exceeded and is not stored.
//
// Row identity and flags
// ----------------------
// Every KV row carries loop index, hop index, layer, head, K/V kind,
// anchor/pinned/final-pass flags and its token span. Anchor, pinned and
// final-pass rows are lossless by construction. A row's final_pass flag must
// agree with `loop_index == n_loops-1`; disagreement is RED:kv-metadata-mismatch.
//
// Integrity
// ---------
// Each row records the SHA-256 of its exact raw f32 row and of its stored
// payload. The container records a header, the canonical row records and a
// 32-byte SHA-256 trailer. Restore always re-checks identity, loop index and
// payload (wire) SHA. It additionally re-checks the raw SHA for every lossless
// row (base, shared-base, exact-delta, exact-row, pinned/anchor/final); lossy
// compressed rows intentionally differ from the exact raw row, so they are
// verified by payload SHA plus the certified row-error budget recorded in the
// stats. Tamper, truncation, malformed metadata, loop-index mismatch,
// non-finite input and over-budget states are typed NODATA/RED, never a silent
// zero or pass.
//
// Tiering
// -------
// The immutable base is always resident and is not part of tier accounting.
// Loop rows live in a HOT tier bounded by `hot_budget_bytes` and a
// deterministic COLD compact tier. Spill order is (unprotected first, highest
// loop index, oldest access sequence, canonical identity). Pinned/anchor/final
// rows never spill or evict. Eviction is explicit and deterministic; a restore
// of an evicted row is NODATA:kv-missing-row.
//
// Seams (documented, not modified here)
// -------------------------------------
//   * looped_transformer (Plan 42): LoopCommitStep / loop_should_commit_state
//     define the final-pass-only commit rule this bus mirrors; LoopKvBudget is
//     the telemetry shape this bus enforces structurally.
//   * llama-context: this bus is a shadow memory model; it never owns a
//     llama_context or calls seq_rm().
//   * long_horizon_kv (horizon::MultiTurnKvRing / KvCodecPolicy): the codec
//     taxonomy (KVMP/KVRE/KVQL) and cold-turn metadata mirror its policy seam.
//   * Plan 48 (multi-hop) uses hop_index; Plan 50 (STR-KV) is a future payload
//     codec behind the same LoopKvCodec switch.
//
// Wire format ("KVMB", little-endian, fail-closed)
// ------------------------------------------------
// Header, 72 bytes:
//   [ 0.. 4) magic "KVMB"
//   [ 4.. 6) version u16 = 1
//   [ 6]     flags u8: bit0 share_base, bit1 committed
//   [ 7]     codec u8 (LoopKvCodec)
//   [ 8..12) head_dim u32
//   [12..16) n_loops u32
//   [16..20) rows_per_pass u32
//   [20..24) base_rows u32
//   [24..28) loop_rows u32
//   [28..32) committed_loop u32 (0xFFFFFFFF when not committed)
//   [32..40) base_bytes u64
//   [40..48) shadow_bytes u64
//   [48..56) staged_bytes u64
//   [56..64) row_error_budget f64 bit pattern
//   [64..72) max_ratio f64 bit pattern
// Payload: canonical row records, sorted by
//   (loop_index, hop_index, layer, head, kind, token_start, token_len).
// Row record:
//   u16 loop_index, u16 hop_index, u16 layer, u16 head, u8 kind, u8 flags
//   (bit0 anchor, bit1 pinned, bit2 final_pass), u32 token_start,
//   u32 token_len, u8 storage (LoopKvStorage), u32 payload_len,
//   payload, raw_sha256[32], payload_sha256[32].
// Trailer: 32-byte SHA-256 over header || payload.
//
// Typed absence: statuses render as "OK", "NODATA:<reason>" or "RED:<reason>".
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "cyber_llama/kv_mixed_precision_codec.hpp"
#include "cyber_llama/kv_quant_ladder.hpp"
#include "cyber_llama/kv_rot_entropy_codec.hpp"

namespace cyber_llama {
namespace loopkv {

// Same hard ratio as Plan 42 (KG-42-3 / INV-42-4).
constexpr double   kLoopKvMaxRatio    = 1.25;
constexpr uint16_t kLoopKvWireVersion = 1;
constexpr size_t   kLoopKvHeaderBytes = 72;
constexpr size_t   kLoopKvTrailerBytes = 32;
constexpr size_t   kLoopKvRowRecordOverhead =
        2 + 2 + 2 + 2 + 1 + 1 + 4 + 4 + 1 + 4 + 32 + 32; // 87 bytes
constexpr uint32_t kLoopKvNoLoop = 0xFFFFFFFFu;

// -----------------------------------------------------------------------------
// Typed status / NODATA / RED reasons
// -----------------------------------------------------------------------------

enum class LoopKvStatus : int32_t {
    Ok                       = 0,
    InvalidArgument          = -1,
    InvalidConfig            = -2,
    NonFiniteInput           = -3,
    ShapeMismatch            = -4,
    MissingRow               = -5,  // NODATA
    MissingLoop              = -6,  // NODATA
    DuplicateRow             = -7,  // RED
    ErrorBudgetUnsatisfiable = -8,  // RED
    OverBudget               = -9,  // RED
    NotFinalPass             = -10, // RED
    AlreadyCommitted         = -11, // RED
    CapacityExceeded         = -12, // RED
    TruncatedWire            = -20,
    BadMagic                 = -21,
    UnsupportedVersion       = -22,
    MalformedHeader          = -23,
    ChecksumMismatch         = -24,
    ShaMismatch              = -25,
    MalformedPayload         = -26,
    MetadataMismatch         = -27,
    LoopIndexMismatch        = -28,
    TamperDetected           = -29,
    TrailingBytes            = -30,
};

// "OK", "NODATA:<reason>" or "RED:<reason>"; never a bare assertion.
const char * loop_kv_status_reason(LoopKvStatus status) noexcept;
inline bool loop_kv_ok(LoopKvStatus status) noexcept { return status == LoopKvStatus::Ok; }

// -----------------------------------------------------------------------------
// Codec / row vocabulary
// -----------------------------------------------------------------------------

enum class LoopKvCodec : uint8_t {
    Lossless     = 0, // exact f32 residual, no codec
    KvMp         = 1, // kv_mixed_precision_codec ("KVMP")
    KvRotEntropy = 2, // kv_rot_entropy_codec      ("KVRE")
    KvQuantLadder = 3, // kv_quant_ladder          ("KVQL")
};

const char * loop_kv_codec_name(LoopKvCodec codec) noexcept;
bool loop_kv_codec_valid(LoopKvCodec codec) noexcept;

enum class LoopKvRowKind : uint8_t { Key = 0, Value = 1 };
const char * loop_kv_row_kind_name(LoopKvRowKind kind) noexcept;

enum class LoopKvStorage : uint8_t {
    SharedBase      = 0, // decoded row == base row (zero payload)
    ExactDelta      = 1, // f32 residual against the base row (lossless; only
                         // when fl(base + residual) reproduces the row exactly)
    CompressedDelta = 2, // KVMP/KVRE/KVQL wire of the residual (certified)
    ExactRow        = 3, // f32 full row when no base match exists or the
                         // residual cannot round-trip exactly (lossless)
};

const char * loop_kv_storage_name(LoopKvStorage storage) noexcept;

enum class LoopKvTier : uint8_t { Hot = 0, Cold = 1 };
const char * loop_kv_tier_name(LoopKvTier tier) noexcept;

// -----------------------------------------------------------------------------
// Row identity
// -----------------------------------------------------------------------------

struct LoopKvRowMeta {
    uint32_t      loop_index = 0; // pass index, 0 = base
    uint32_t      hop_index  = 0; // hop inside a multi-hop pass (Plan 48)
    uint32_t      layer      = 0;
    uint32_t      head       = 0;
    LoopKvRowKind kind       = LoopKvRowKind::Key;
    bool          anchor     = false;
    bool          pinned     = false;
    bool          final_pass = false;
    uint32_t      token_start = 0;
    uint32_t      token_len   = 0;
};

bool operator==(const LoopKvRowMeta & a, const LoopKvRowMeta & b) noexcept;
bool operator!=(const LoopKvRowMeta & a, const LoopKvRowMeta & b) noexcept;

// Canonical identity without the loop index:
//   "H<hop>.L<layer>.h<head>.<K|V>.T<start>+<len>"
std::string loop_kv_base_identity(const LoopKvRowMeta & meta);
// Full identity: "<base>@P<loop>[A][P][F]".
std::string loop_kv_row_identity(const LoopKvRowMeta & meta);

struct LoopKvRowInput {
    LoopKvRowMeta      meta;
    std::vector<float> data; // exactly head_dim finite floats
};

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

struct LoopKvBusConfig {
    uint32_t     head_dim      = 0;
    uint32_t     n_loops       = 1;
    uint32_t     rows_per_pass = 0;
    LoopKvCodec  codec         = LoopKvCodec::KvMp;
    // Hard ceiling on kv_bytes_looped / kv_bytes_base. Must be finite and in
    // (0, kLoopKvMaxRatio]; 1.25 is the Plan 42 hard limit.
    double       max_ratio     = kLoopKvMaxRatio;
    // Certified relative-Frobenius bound on the RECONSTRUCTED row (not on the
    // codec's residual input). Compressed rows that cannot certify it fall
    // back to an exact delta if the byte budget allows, else RED.
    double       row_error_budget = 0.05;
    // Share the immutable base across passes. false = matched unshared control.
    bool         share_base    = true;
    // HOT tier byte bound; 0 = unbounded (no spill).
    uint64_t     hot_budget_bytes = 0;

    kvmp::KvMpConfig       kvmp{};
    kvrotent::KvRotConfig  kvrot{};
    kvquant::KvQuantConfig kvquant{};
};

// True iff every field is self-consistent and within hard ceilings. On failure
// writes "NODATA:<detail>" to `reason` when given.
bool loop_kv_config_valid(const LoopKvBusConfig & cfg, std::string * reason = nullptr) noexcept;

// -----------------------------------------------------------------------------
// Statistics / receipt
// -----------------------------------------------------------------------------

struct LoopKvStats {
    LoopKvStatus status = LoopKvStatus::Ok;

    uint32_t loops_stored = 0;
    uint32_t base_rows    = 0;
    uint32_t shadow_rows  = 0;
    uint32_t staged_rows  = 0;

    uint64_t base_bytes   = 0;
    uint64_t shadow_bytes = 0;
    uint64_t staged_bytes = 0;

    uint64_t kv_bytes_base       = 0; // one base pass, stored
    uint64_t kv_bytes_looped     = 0; // base + shadow (steady state)
    uint64_t kv_bytes_staged     = 0; // transient final-pass staging
    uint64_t kv_bytes_peak       = 0; // base + shadow + staged
    uint64_t unshared_control_bytes = 0; // n_loops * base (matched control)

    double   ratio        = 1.0;
    double   max_ratio    = kLoopKvMaxRatio;
    bool     within_budget = true;

    double   max_row_rel_error  = 0.0;
    double   mean_row_rel_error = 0.0;
    double   row_error_budget   = 0.0;

    uint32_t shared_rows     = 0;
    uint32_t exact_delta_rows = 0;
    uint32_t compressed_rows = 0;
    uint32_t exact_row_rows  = 0;
    uint32_t codec_rows[4]   = {0, 0, 0, 0};

    uint32_t hot_rows  = 0;
    uint32_t cold_rows = 0;
    uint64_t hot_bytes = 0;
    uint64_t cold_bytes = 0;
    uint32_t spill_events = 0;
    uint32_t evicted_rows = 0;

    uint32_t committed_loop = kLoopKvNoLoop;
    bool     committed = false;
};

struct LoopKvReceipt {
    uint16_t version = kLoopKvWireVersion;
    uint32_t n_loops = 0;
    uint32_t rows_per_pass = 0;
    uint32_t head_dim = 0;
    uint32_t base_rows = 0;
    uint32_t shadow_rows = 0;
    uint32_t staged_rows = 0;
    uint32_t compressed_rows = 0;
    uint32_t exact_delta_rows = 0;
    uint32_t shared_rows = 0;
    uint32_t exact_row_rows = 0;
    uint32_t committed_loop = kLoopKvNoLoop;
    bool     committed = false;
    uint64_t base_bytes = 0;
    uint64_t shadow_bytes = 0;
    uint64_t staged_bytes = 0;
    uint64_t kv_bytes_base = 0;
    uint64_t kv_bytes_looped = 0;
    double   ratio = 1.0;
    double   max_ratio = kLoopKvMaxRatio;
    bool     within_budget = true;
    double   max_row_rel_error = 0.0;

    std::string wire_sha256;    // lowercase hex SHA-256 of the wire bytes
    std::string canonical;     // deterministic one-line receipt
    std::string receipt_sha256; // SHA-256 of `canonical`
};

std::string loop_kv_receipt_canonical(const LoopKvReceipt & receipt);
LoopKvReceipt loop_kv_receipt(const std::vector<uint8_t> & wire, const LoopKvStats & stats);

// Execution-class tag; always "CLASSICAL_CPU_NO_QUANTUM" here.
const char * loop_kv_execution_class() noexcept;

// -----------------------------------------------------------------------------
// Memory bus
// -----------------------------------------------------------------------------

class LoopKvMemoryBus {
public:
    LoopKvMemoryBus();
    explicit LoopKvMemoryBus(const LoopKvBusConfig & cfg);
    ~LoopKvMemoryBus();

    LoopKvMemoryBus(const LoopKvMemoryBus &)            = delete;
    LoopKvMemoryBus & operator=(const LoopKvMemoryBus &) = delete;
    LoopKvMemoryBus(LoopKvMemoryBus &&) noexcept;
    LoopKvMemoryBus & operator=(LoopKvMemoryBus &&) noexcept;

    // Reconfigures and clears all stored rows.
    LoopKvStatus configure(const LoopKvBusConfig & cfg);
    const LoopKvBusConfig & config() const;
    void reset();

    // Base pass (loop 0) rows, stored losslessly and shared by every pass.
    // Must be ingested before any loop row; duplicates are RED.
    LoopKvStatus ingest_base_row(const LoopKvRowInput & row);
    LoopKvStatus ingest_base(const LoopKvRowInput * rows, size_t n);

    // Shadow (1..n_loops-2) or final (n_loops-1) pass row.
    LoopKvStatus ingest_loop_row(const LoopKvRowInput & row);
    LoopKvStatus ingest_loop_pass(const LoopKvRowInput * rows, size_t n, uint32_t loop_index);

    // Restores one row (hot or cold) and verifies identity, payload SHA and raw
    // SHA. `out` is cleared on failure.
    LoopKvStatus restore_row(const LoopKvRowMeta & meta, std::vector<float> & out) const;
    // Restores every stored row of a pass in canonical order.
    LoopKvStatus restore_pass(uint32_t loop_index, std::vector<std::vector<float>> & out) const;

    // Final-pass-only commit (INV-42-3 analogue): accepted only when
    // loop_index == n_loops-1 and every staged row is flagged final_pass.
    // Intermediate passes are RED:kv-not-final-pass. On success the staged rows
    // replace their base slots losslessly and all shadow/staging rows are
    // released.
    LoopKvStatus commit_final_pass(uint32_t loop_index);
    bool     is_committed() const noexcept;
    uint32_t committed_loop() const noexcept;

    // Canonical container round-trip. serialize() re-verifies every row's
    // payload SHA (and raw SHA by reconstruction) before writing.
    LoopKvStatus serialize(std::vector<uint8_t> & wire) const;
    static LoopKvStatus deserialize(const uint8_t * wire, size_t len, LoopKvMemoryBus & out);

    // Deterministic HOT/COLD tiering.
    LoopKvStatus spill_cold_if_needed(uint32_t * spilled = nullptr);
    LoopKvStatus evict_cold(uint64_t target_cold_bytes, uint32_t * evicted = nullptr);
    LoopKvStatus touch_row(const LoopKvRowMeta & meta);

    LoopKvStats stats() const;
    LoopKvStatus last_status() const noexcept;
    const char * last_status_reason() const noexcept;

    // ---- explicit test seams (no effect unless called) ---------------------
    // Flips payload bytes without updating the recorded SHA so tamper
    // detection can be exercised.
    bool mutate_row_payload_for_test(const LoopKvRowMeta & meta, size_t offset, uint8_t xor_mask);
    // Changes the stored loop index without updating the lookup map, so
    // loop-index mismatch detection can be exercised.
    bool mutate_row_loop_index_for_test(const LoopKvRowMeta & meta, uint32_t new_loop_index);
    // Forces a row's stored metadata layer without updating the lookup map.
    bool mutate_row_layer_for_test(const LoopKvRowMeta & meta, uint32_t new_layer);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace loopkv
} // namespace cyber_llama
