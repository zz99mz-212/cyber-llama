#pragma once

// Deterministic classical-CPU runtime registry and lifecycle manager for
// adapters, steering vectors and DoLa profiles.
//
// Scope: pure metadata/content management with SHA-256 content binding,
// generation-validated handles, per-session activation isolation, bounded
// memory with deterministic eviction, transactional swap/rollback and RAII
// activation leases. No tensor kernels are executed here and no GPU/quantum
// mechanism is involved; every ordering is deterministic.

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyber_llama {
namespace adapter_runtime {

using ContentHash = std::array<uint8_t, 32>;

enum class Status : int32_t {
    Ok = 0,
    InvalidArgument = -1,
    Missing = -2,          // NODATA:missing
    NotLoaded = -3,        // NODATA:not-loaded
    NoHistory = -4,        // NODATA:no-history
    StaleHandle = -5,      // RED:stale-handle
    ShapeMismatch = -6,    // RED:shape-mismatch
    LayerForbidden = -7,   // RED:layer-forbidden
    ModelIncompatible = -8,// RED:model-mismatch
    Unauthorized = -9,     // RED:unauthorized
    Tampered = -10,        // RED:tamper
    OverBudget = -11,      // RED:overbudget
    Conflict = -12,        // RED:conflict
    MemoryMismatch = -13,  // RED:memory-mismatch
};

const char * status_name(Status status) noexcept;
const char * status_tag(Status status) noexcept;

enum class Kind : int32_t {
    Adapter = 0,
    SteeringVector = 1,
    DolaProfile = 2,
};

const char * kind_name(Kind kind) noexcept;

enum class Scope : int32_t {
    Session = 0,
    Global = 1,
};

enum class Rights : int32_t {
    UnknownQuarantine = 0, // default-deny
    Denied = 1,
    Allowed = 2,
};

struct Shape {
    uint32_t n_layers = 0;
    uint32_t hidden_size = 0;
    uint32_t vocab_size = 0;
    uint32_t layer_first = 0;
    uint32_t layer_last = 0; // exclusive
    uint32_t rank = 0;       // required > 0 for Kind::Adapter, else 0
};

struct ModelDescriptor {
    std::string model_id;
    uint32_t n_layers = 0;
    uint32_t hidden_size = 0;
    uint32_t vocab_size = 0;
    uint32_t version = 0;
    std::vector<uint32_t> forbidden_layers;
};

struct Descriptor {
    std::string id;
    uint32_t version = 1;
    Kind kind = Kind::SteeringVector;
    Scope scope = Scope::Session;
    int32_t priority = 0;
    Rights rights = Rights::UnknownQuarantine;
    std::string license;
    std::string model_id; // empty = model_id not constrained
    Shape shape;
    uint64_t memory_bytes = 0; // must equal payload size at registration
    ContentHash content_sha256{}; // zero = computed; non-zero = expected
};

// Payload byte count implied by (kind, shape). Returns 0 for invalid shapes.
// Layouts (little-endian host byte order, sizeof(float) == 4):
//   Adapter        : layer_count * rank * hidden * 2 floats (A and B factors)
//   SteeringVector : layer_count * hidden floats
//   DolaProfile    : layer_count * 4 floats (shallow_pass, beta, alpha, kl_max)
size_t expected_payload_bytes(Kind kind, const Shape & shape) noexcept;

ContentHash sha256(const uint8_t * data, size_t size) noexcept;
ContentHash sha256(const std::vector<uint8_t> & data) noexcept;
std::string hash_hex(const ContentHash & hash);

bool is_zero_hash(const ContentHash & hash) noexcept;

struct AdapterHandle {
    uint64_t slot = 0;       // 1-based registry slot
    uint64_t generation = 0; // entry generation; stale after eviction
};

struct ActivationHandle {
    uint64_t session_id = 0; // 0 = global target
    uint64_t slot = 0;
    uint64_t entry_generation = 0;
    uint64_t activation_id = 0; // unique per activation binding
};

struct AdapterInfo {
    Descriptor descriptor;
    ContentHash content_sha256{};
    uint64_t memory_bytes = 0;
    AdapterHandle handle{};
    bool loaded = false;
    uint64_t load_sequence = 0;
};

struct Receipt {
    uint64_t sequence = 0;
    std::string operation;
    Status status = Status::InvalidArgument;
    std::string status_tag;
    uint64_t session_id = 0;
    AdapterHandle handle{};
    ActivationHandle activation{};
    std::string adapter_id;
    uint32_t adapter_version = 0;
    ContentHash content_sha256{};
    uint64_t memory_bytes = 0;
    uint64_t used_bytes = 0;
    uint64_t quota_bytes = 0;
    uint64_t target_generation = 0;
    uint32_t evicted = 0;
    ContentHash digest{}; // SHA-256 over canonical receipt fields
};

struct Result {
    Status status = Status::InvalidArgument;
    AdapterHandle handle{};
    ActivationHandle activation{};
    uint32_t evicted = 0;
    Receipt receipt{};
    bool ok() const noexcept { return status == Status::Ok; }
};

struct ResolvedBinding {
    AdapterInfo info;
    ActivationHandle activation{};
    Scope scope = Scope::Session;
};

struct ResolveResult {
    Status status = Status::Ok;
    std::vector<ResolvedBinding> bindings;
    Receipt receipt{};
    bool ok() const noexcept { return status == Status::Ok; }
};

class AdapterRuntime;

// RAII activation lease. Destruction deactivates the held activation if it is
// still current; stale handles are ignored. The referenced runtime MUST outlive
// the guard. Non-copyable, movable, destructor is noexcept.
class ActivationGuard {
public:
    ActivationGuard() noexcept = default;
    ActivationGuard(AdapterRuntime & runtime, ActivationHandle handle) noexcept;
    ~ActivationGuard();
    ActivationGuard(const ActivationGuard &) = delete;
    ActivationGuard & operator=(const ActivationGuard &) = delete;
    ActivationGuard(ActivationGuard && other) noexcept;
    ActivationGuard & operator=(ActivationGuard && other) noexcept;

    bool valid() const noexcept { return runtime_ != nullptr && armed_; }
    ActivationHandle handle() const noexcept { return handle_; }
    // Relinquish ownership without deactivating.
    ActivationHandle release() noexcept;
    // Deactivate now; returns true when deactivation returned Ok or was stale.
    bool deactivate_now() noexcept;

private:
    AdapterRuntime * runtime_ = nullptr;
    ActivationHandle handle_{};
    bool armed_ = false;
};

class AdapterRuntime {
public:
    AdapterRuntime(const ModelDescriptor & model, uint64_t quota_bytes);
    ~AdapterRuntime();
    AdapterRuntime(const AdapterRuntime &) = delete;
    AdapterRuntime & operator=(const AdapterRuntime &) = delete;
    AdapterRuntime(AdapterRuntime &&) = delete;
    AdapterRuntime & operator=(AdapterRuntime &&) = delete;

    const ModelDescriptor & model() const noexcept;
    uint64_t quota_bytes() const noexcept;
    uint64_t used_bytes() const noexcept;
    bool model_valid() const noexcept;

    // Validate descriptor/content against model, rights and compatibility, then
    // store the content. Does not charge quota until load.
    Result register_adapter(const Descriptor & descriptor,
                            const std::vector<uint8_t> & payload);

    // Charge quota and mark loaded. If `payload` is non-null its SHA-256 must
    // match the registered content hash (tamper detection). When over budget,
    // deterministic inactive eviction is attempted (priority asc, then oldest
    // load first); pinned active entries are never evicted.
    Result load_adapter(AdapterHandle handle);
    Result load_adapter(AdapterHandle handle,
                        const std::vector<uint8_t> & payload);

    // Activate loaded adapter in its declared scope. session_id 0 is the
    // global target and is valid only for Scope::Global; otherwise session_id
    // must be non-zero and is valid only for Scope::Session.
    Result activate(AdapterHandle handle, uint64_t session_id);

    // Replace the currently active binding of the incoming adapter's kind in
    // the target. Optionally validates `expected_current` first (stale
    // expected handles are rejected). Returns a fresh ActivationHandle; the
    // previous activation handle becomes stale.
    Result swap(AdapterHandle incoming, uint64_t session_id);
    Result swap(AdapterHandle incoming, uint64_t session_id,
                ActivationHandle expected_current);

    // Deactivate a binding by activation handle. Stale handles are rejected.
    Result deactivate(ActivationHandle handle);

    // Restore the target's previous activation snapshot (LIFO). Optionally
    // validates `expected_current` first. All restored bindings receive fresh
    // activation ids, so prior activation handles become stale.
    Result rollback(uint64_t session_id);
    Result rollback(uint64_t session_id, ActivationHandle expected_current);

    // Deterministic effective view for a session: global and session bindings
    // are merged per kind by (priority desc, session scope over global, newer
    // activation). The resulting list is sorted by (priority desc, kind asc).
    ResolveResult resolve(uint64_t session_id);

    // Recompute stored content SHA and compare with the registration hash.
    Result verify_integrity(AdapterHandle handle);

    Status inspect(AdapterHandle handle, AdapterInfo * out) const;

    const std::vector<Receipt> & receipts() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace adapter_runtime
} // namespace cyber_llama
