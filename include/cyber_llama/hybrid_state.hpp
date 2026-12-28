#pragma once

// -----------------------------------------------------------------------------
// Deterministic hybrid recurrent state manager (clean-room C++17 prototype).
//
// Models the persistent state of a ShortConv / SSM (Mamba2-style) / attention
// hybrid layer stack. Every state slot is typed by (session, hop, layer, kind)
// and owns one of:
//   - Conv        rolling short-convolution buffer,
//   - Ssm         recurrent SSM tensor,
//   - KvAttention paged attention state.
//
// Commit law (mirrors the looped-transformer final-pass gate):
//   - Intermediate passes write a *shadow* (pending) buffer only. The committed
//     buffer is immutable while a pass is in flight, so a shadow read can never
//     observe a partially committed state.
//   - Only a hook that is final (last pass AND last stage) may commit, and a
//     given final hook commits at most once. Non-final, mismatched, stale and
//     duplicate hooks are refused with typed RED reasons.
//   - Committed buffers are immutable and reference counted. Fork and snapshot
//     copy metadata only (copy-on-write); a mutation clones first when the
//     buffer is shared, so no session or hop can leak state into another.
//
// Typed outcomes follow the harness law: absence is NODATA:<reason>, refused or
// failed integrity/authorization/budget conditions are RED:<reason>. Nothing is
// reported as a bare boolean or a silent pass.
//
// Classical CPU only: scalar IEEE-754 arithmetic, no quantum/GPU claims.
// Dependencies: C++17 standard library only.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyber_llama {
namespace hybrid_state {

// ---------------------------------------------------------------------------
// Element types and slot kinds
// ---------------------------------------------------------------------------

// Storage dtype of a state tensor. F16/BF16 are stored verbatim (2 bytes per
// element) and decoded only for the finite-value guard.
enum class DType : int32_t {
    F32  = 0,
    F16  = 1,
    BF16 = 2,
};

std::size_t dtype_element_size(DType dtype) noexcept; // 4/2/2, 0 when invalid
const char * dtype_name(DType dtype) noexcept;        // "f32"/"f16"/"bf16"/"invalid"
bool dtype_valid(DType dtype) noexcept;

enum class SlotKind : int32_t {
    Conv        = 0,
    Ssm         = 1,
    KvAttention = 2,
};

const char * slot_kind_name(SlotKind kind) noexcept; // "conv"/"ssm"/"kv"/"invalid"
bool slot_kind_valid(SlotKind kind) noexcept;

// ---------------------------------------------------------------------------
// Typed outcome
// ---------------------------------------------------------------------------

enum class StateCode : int32_t {
    Ok                = 0,
    InvalidArgument   = -1,  // NODATA:invalid-argument
    NotFound          = -2,  // NODATA:not-found
    ShapeMismatch     = -3,  // RED:shape-mismatch
    DtypeMismatch     = -4,  // RED:dtype-mismatch
    NonFinite         = -5,  // RED:non-finite
    CapacityExceeded  = -6,  // RED:capacity-exceeded
    BudgetExceeded    = -7,  // RED:budget-exceeded
    ForbiddenCommit   = -8,  // RED:forbidden-commit
    AlreadyCommitted  = -9,  // RED:commit-duplicate
    Tamper            = -10, // RED:tamper
    Leaked            = -11, // RED:cross-session-leak
    Conflict          = -12, // RED:conflict
};

// "OK" | "NODATA:<reason>" | "RED:<reason>". Never a bare assertion.
const char * state_code_reason(StateCode code) noexcept;

// ---------------------------------------------------------------------------
// Shape / view / identity
// ---------------------------------------------------------------------------

// Dense row-major shape. Valid means: non-empty, every extent > 0, and the
// element count does not overflow uint64.
struct Shape {
    std::vector<int64_t> dims;

    bool valid() const noexcept;
    // Product of extents; 0 when invalid or when the product overflows.
    uint64_t element_count() const noexcept;
    // element_count * dtype element size with overflow guard. False when the
    // shape/dtype is invalid or the byte count would overflow.
    bool byte_size(DType dtype, uint64_t & out_bytes) const noexcept;

    bool operator==(const Shape & other) const noexcept { return dims == other.dims; }
    bool operator!=(const Shape & other) const noexcept { return !(*this == other); }
    std::string canonical() const; // "[8,4]"
};

// Session identity plus the ownership token minted when the session opened.
// A token is never reused by another live session; a wrong token is a typed
// cross-session leak, not an ordinary miss.
struct SessionAccess {
    uint32_t session = 0;
    uint64_t token   = 0;
};

// Slot identity inside one session. kind is part of the key so a hybrid layer
// may own independent conv/SSM/KV tensors at the same (hop, layer).
struct SlotKey {
    uint32_t hop   = 0;
    uint32_t layer = 0;
    SlotKind kind  = SlotKind::Conv;

    bool operator<(const SlotKey & other) const noexcept;
    bool operator==(const SlotKey & other) const noexcept;
    bool operator!=(const SlotKey & other) const noexcept { return !(*this == other); }
    std::string canonical() const; // "hop=0/layer=0/kind=conv"
};

// One core evaluation of a multi-pass loop. A hook is final only when it is the
// last pass and the last stage of that pass (n_passes/n_stages are the totals).
struct CommitHook {
    uint32_t pass     = 0;
    uint32_t n_passes = 1;
    uint32_t stage    = 0;
    uint32_t n_stages = 1;

    bool well_formed() const noexcept;
    bool is_final() const noexcept;
    std::string canonical() const; // "pass=0/3/stage=0/1"
};

// Caller-provided tensor view. bytes must equal Shape::byte_size(dtype).
struct TensorView {
    DType dtype = DType::F32;
    Shape shape;
    const void * data = nullptr;
    uint64_t bytes = 0;
};

// Public slot projection (payload is returned separately by read_*).
struct SlotView {
    SlotKey key;
    DType dtype = DType::F32;
    Shape shape;
    uint64_t bytes = 0;
    uint32_t generation = 0;
    bool has_pending = false;
    uint32_t pending_pass = 0;
    uint32_t pending_n_passes = 0;
    uint32_t pending_stage = 0;
    uint32_t pending_n_stages = 0;
    bool shared = false; // committed buffer is referenced by a fork/snapshot
    std::string digest; // canonical payload digest, hex
};

struct ForkReceipt {
    StateCode code = StateCode::Ok;
    uint32_t parent = 0;
    uint32_t child = 0;
    uint32_t shared_slots = 0;
    uint64_t shared_bytes = 0;
    std::string parent_digest;        // session digest (includes session id)
    std::string parent_payload_digest; // payload digest (ignores session id)
    std::string child_payload_digest;  // equal to parent at fork
};

// Deterministic counters. Only successful or explicitly refused operations
// increment them; const inspection never mutates the receipt.
struct HybridStats {
    uint64_t sessions_opened = 0;
    uint64_t sessions_closed = 0;
    uint64_t slots_opened = 0;
    uint64_t stages = 0;
    uint64_t commits = 0;
    uint64_t commit_rejections = 0;
    uint64_t forks = 0;
    uint64_t snapshots = 0;
    uint64_t restores = 0;
    uint64_t clears = 0;
    uint64_t resets = 0;
    uint64_t budget_rejections = 0;
    uint64_t capacity_rejections = 0;
    uint64_t nonfinite_rejections = 0;
    uint64_t leak_rejections = 0;
    uint64_t tamper_events = 0;
    uint64_t conflicts = 0;
};

struct HybridStateConfig {
    uint64_t budget_bytes = 1ull << 20; // unique live state bytes
    uint32_t max_slots    = 64;         // total slots across all sessions
};

// ---------------------------------------------------------------------------
// Manager
// ---------------------------------------------------------------------------

class HybridStateManager {
public:
    explicit HybridStateManager(HybridStateConfig config = HybridStateConfig());
    ~HybridStateManager();

    HybridStateManager(const HybridStateManager &) = delete;
    HybridStateManager & operator=(const HybridStateManager &) = delete;
    HybridStateManager(HybridStateManager &&) noexcept;
    HybridStateManager & operator=(HybridStateManager &&) noexcept;

    // ---- session lifecycle --------------------------------------------------
    // Idempotent for the same (session, token). A token already owned by a
    // different session is refused as a leak; token 0 is invalid.
    StateCode open_session(uint32_t session, uint64_t token);
    // Drops the session, its slots and its snapshots.
    StateCode close_session(const SessionAccess & access);
    bool has_session(uint32_t session) const;

    // ---- typed slots --------------------------------------------------------
    // Committed state starts zeroed with generation 0.
    StateCode open_slot(const SessionAccess & access,
                        const SlotKey & key,
                        DType dtype,
                        const Shape & shape);
    // Writes the shadow (pending) buffer for one core evaluation. The committed
    // buffer is never touched. A stale hook (older than the pending one) is
    // refused. The view is checked for dtype/shape/byte identity and finite
    // values before anything is stored.
    StateCode stage(const SessionAccess & access,
                    const SlotKey & key,
                    const CommitHook & hook,
                    const TensorView & view);
    // Commits the pending buffer exactly once, and only for a final hook that
    // matches the staged pass/stage. Duplicate final commits are refused.
    StateCode commit(const SessionAccess & access,
                     const SlotKey & key,
                     const CommitHook & hook);
    // Zeroes committed state (copy-on-write when shared), drops pending and
    // resets the commit gate. Never mutates another session/hop.
    StateCode clear_slot(const SessionAccess & access, const SlotKey & key);
    // Drops every slot and snapshot of the session; the session stays open.
    StateCode reset_session(const SessionAccess & access);

    // ---- snapshot / restore (metadata only, no deep copy) -------------------
    // Captures committed buffers by reference. Pending state is not captured.
    StateCode snapshot_session(const SessionAccess & access, uint64_t & snapshot_id);
    // Restores a snapshot into its owning session. Digest and payload are
    // re-verified; a foreign session or a tampered snapshot is refused.
    StateCode restore_session(const SessionAccess & access, uint64_t snapshot_id);
    StateCode release_snapshot(const SessionAccess & access, uint64_t snapshot_id);

    // ---- fork / copy-on-write ----------------------------------------------
    // Child shares the parent's committed buffers by reference. The child must
    // not already exist and child_token must be fresh. Child commit history and
    // pending state start empty, so the child can diverge independently.
    ForkReceipt fork_session(const SessionAccess & parent,
                             uint32_t child,
                             uint64_t child_token);

    // ---- reads / inspection ------------------------------------------------
    bool slot_view(const SessionAccess & access, const SlotKey & key, SlotView & out) const;
    std::vector<SlotView> session_slots(const SessionAccess & access) const;
    StateCode read_committed(const SessionAccess & access,
                             const SlotKey & key,
                             std::vector<uint8_t> & out) const;
    StateCode read_pending(const SessionAccess & access,
                           const SlotKey & key,
                           std::vector<uint8_t> & out) const;

    // Canonical slot payload digest (binds hop/layer/kind/dtype/shape/generation
    // and payload, not session id). Empty when the slot is unavailable.
    std::string slot_digest(const SessionAccess & access, const SlotKey & key) const;
    // Session identity digest (includes the session id).
    std::string session_digest(const SessionAccess & access) const;
    // Combined payload digest over the session's slots, ignoring session id.
    // Two sessions forked from the same state compare equal here.
    std::string session_payload_digest(const SessionAccess & access) const;

    // Recomputes every stored payload digest. Tampered payload -> Tamper.
    StateCode verify_integrity(const SessionAccess & access) const;
    // Checks ownership tokens, slot ownership, and cross-session/hop buffer
    // sharing invariants. An inconsistent shared buffer -> Leaked.
    StateCode verify_isolation(const SessionAccess & access) const;

    // ---- budget / capacity / observability ---------------------------------
    uint64_t unique_bytes() const;     // distinct live buffers (slots+snapshots)
    uint64_t referenced_bytes() const; // sum over slot references (shared counts twice)
    uint64_t budget_bytes() const;
    uint32_t slot_count() const;
    uint32_t session_count() const;
    HybridStats stats() const;
    HybridStateConfig config() const;

    // Canonical JSON receipt (sorted keys, no whitespace) and its SHA-256.
    std::string canonical_receipt_json() const;
    std::string receipt_digest() const;

    static std::string sha256_hex(const void * data, std::size_t len);

    // ---- explicit test seam (no effect unless called) -----------------------
    // Flips one committed payload byte without updating the stored digest, so
    // tamper detection can be exercised. Clones first when the buffer is shared
    // (copy-on-write), so the parent/sibling stays intact.
    bool mutate_committed_for_test(const SessionAccess & access,
                                   const SlotKey & key,
                                   uint64_t offset,
                                   uint8_t xor_mask);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hybrid_state
} // namespace cyber_llama
