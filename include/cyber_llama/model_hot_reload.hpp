// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module model_hot_reload; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (deterministic model lifecycle/hot-swap state machine).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// model_hot_reload.hpp - deterministic model lifecycle / hot-swap prototype
// (clean-room C++17, R247).
//
// CLAIM BOUNDARY (read first):
//   This is a SYNTHETIC lifecycle-state prototype. It does not load a model, run
//   a tensor kernel, allocate VRAM, touch a GPU, read the wall clock, spawn a
//   thread or perform network I/O. "Payload" bytes are caller-supplied
//   placeholders that are only hashed with SHA-256; generations are metadata
//   records. Every ordering is deterministic and every receipt is reproducible.
//
// Lifecycle state machine (one immutable generation per record):
//
//   Empty --stage--> Staged --verify--> Verified --activate--> Active
//                       |                 |                      |
//                       |                 +--failure--> Failed   +--drain--> Draining
//                       +--failure--> Failed                     |             |
//                                                                  |   +--retire--> Retired
//                                                                  |   +--rollback--> RolledBack
//                                                                  +--rollback--> RolledBack
//
//   Draining --restore(rollback)--> Active
//   Failed / RolledBack --retire--> Retired
//
//   Any transition outside lifecycle_transition_allowed() fails closed with
//   RED:invalid-transition. Generations are never reused; a ModelHandle binds
//   (generation id, issue token) and a stale/forged token is RED:stale-handle.
//
// Hot-swap semantics:
//   - stage_candidate() stores immutable metadata plus a synthetic payload and
//     checks structural manifest validity, capability compatibility,
//     provenance presence, duplicate generations and generation capacity.
//   - verify_candidate() re-checks the manifest digest, the payload SHA-256,
//     the license allowlist, the default-deny rights level and the VRAM /
//     resource envelope (typed NODATA when unknown, RED when exceeded).
//   - activate() is an all-or-nothing swap: on success the previous Active
//     generation becomes Draining (in-flight leases keep it pinned) and the
//     candidate becomes Active; new request leases bind the new generation.
//     On health failure or timeout the candidate becomes Failed and the
//     previous generation stays/returns Active - never a half-swapped state.
//   - The previous good generation is retained as last-known-good and can be
//     restored by rollback(); retire() is refused while leases remain.
//
// Laws encoded here:
//   - No claim without a receipt: every operation returns a LifecycleReceipt
//     with a canonical JSON body and a SHA-256 digest; verify_lifecycle_receipt
//     recomputes it.
//   - Typed absence: unknown engine/memory/policy inputs are "NODATA:<reason>",
//     policy/tamper/limit failures are "RED:<reason>", never a silent pass.
//   - Rights default-deny: RightsLevel::UnknownQuarantine never activates.
//   - Producer != judge: tests recompute digests independently.
//
// Integration seams (documented, not wired here):
//   - server: acquire_request_lease() before a request, release on completion;
//     begin_drain() on shutdown, retire() after the last lease.
//   - model_registry_runtime: supply a resolved descriptor as CandidateManifest
//     and its canonical digest as expected_manifest_sha256.
//   - resource_planner: fill ResourceEnvelope from MemorySnapshot / admission.
//
// Limitations: single-process, single-threaded by construction (no locks); the
// payload is retained in memory for re-verification; receipts grow unbounded
// while the event log is bounded FIFO; the digest is a content fingerprint,
// not a signature.
//
// This is a new-file prototype. It changes no existing ABI, loader, server,
// CMake target or harness behaviour.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyber_llama {
namespace model_lifecycle {

// ---------------------------------------------------------------------------
// Self-contained SHA-256 (FIPS 180-4) helpers
// ---------------------------------------------------------------------------

std::string sha256_hex(const void * data, size_t len);
std::string sha256_hex(const std::string & text);
// True only for a lowercase 64-character hexadecimal digest.
bool is_sha256_hex(const std::string & value) noexcept;

// ---------------------------------------------------------------------------
// Lifecycle state machine
// ---------------------------------------------------------------------------

enum class LifecycleState : int32_t {
    Empty = 0,     // no generation record
    Staged = 1,    // metadata + payload stored, structural checks done
    Verified = 2,  // SHA/license/rights/resources accepted
    Active = 3,    // serving new requests
    Draining = 4,  // no new requests; in-flight leases pin the generation
    Failed = 5,    // verification/activation failure (terminal until retire)
    RolledBack = 6,// superseded by a rollback (terminal until retire)
    Retired = 7,   // unloaded; the only state that frees residency
};

const char * lifecycle_state_name(LifecycleState state) noexcept;
bool is_terminal_state(LifecycleState state) noexcept;
bool is_resident_state(LifecycleState state) noexcept;
bool lifecycle_transition_allowed(LifecycleState from, LifecycleState to) noexcept;

enum class RightsLevel : int32_t {
    UnknownQuarantine = 0, // default-deny
    Denied = 1,
    Allowed = 2,
};

const char * rights_level_name(RightsLevel level) noexcept;

// ---------------------------------------------------------------------------
// Typed outcomes
// ---------------------------------------------------------------------------

enum class LifecycleCode : int32_t {
    Ok = 0,                    // OK
    InvalidArgument = -1,      // NODATA:invalid-argument
    InvalidConfig = -2,        // NODATA:invalid-config
    ManifestMissing = -3,      // NODATA:manifest-missing
    LicenseUnknown = -4,       // NODATA:license-unknown
    CapabilityUnknown = -5,    // NODATA:capability-unknown
    CapabilityIncompatible = -6,// NODATA:capability-incompatible
    MemoryUnknown = -7,        // NODATA:memory-unknown
    ProvenanceMissing = -8,    // NODATA:provenance-missing
    NoLastKnownGood = -9,      // NODATA:no-last-known-good
    ActivationTimeout = -10,   // NODATA:activation-timeout
    DrainPending = -11,        // NODATA:drain-pending
    Overflow = -12,            // NODATA:overflow
    StaleHandle = -13,         // RED:stale-handle
    InvalidTransition = -14,   // RED:invalid-transition
    ManifestTamper = -15,      // RED:manifest-tamper
    PayloadTamper = -16,       // RED:payload-tamper
    LicenseDenied = -17,       // RED:license-denied
    RightsDenied = -18,        // RED:rights-denied
    RightsQuarantined = -19,   // RED:rights-quarantined
    VramExceeded = -20,        // RED:vram-exceeded
    CapacityExceeded = -21,    // RED:capacity-exceeded
    DrainIncomplete = -22,     // RED:drain-incomplete
    HealthCheckFailed = -23,   // RED:health-check-failed
    DuplicateGeneration = -24, // RED:duplicate-generation
    NotActive = -25,           // RED:not-active
    InvalidLease = -26,        // RED:invalid-lease
};

const char * lifecycle_code_name(LifecycleCode code) noexcept;
const char * lifecycle_code_reason(LifecycleCode code) noexcept;
bool lifecycle_code_ok(LifecycleCode code) noexcept;

// ---------------------------------------------------------------------------
// Candidate metadata
// ---------------------------------------------------------------------------

struct CandidateManifest {
    std::string model_id;
    uint32_t model_version = 0;
    std::string architecture;
    std::string license;
    RightsLevel rights = RightsLevel::UnknownQuarantine;
    std::string provenance_source;
    // Expected SHA-256 of the synthetic payload (lowercase 64-hex).
    std::string payload_sha256;
    uint64_t weights_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t scratch_bytes = 0;
    uint32_t context_tokens = 0;
    uint32_t kv_element_bits = 16;
    bool loop_required = false;
    bool hop_required = false;
};

// Canonical JSON (fixed key order, escaped strings) and its SHA-256.
std::string candidate_manifest_canonical_json(const CandidateManifest & manifest);
std::string candidate_manifest_sha256(const CandidateManifest & manifest);

struct CandidateSpec {
    CandidateManifest manifest;
    // When non-empty it must be a valid 64-hex digest equal to the computed
    // manifest digest, otherwise staging fails with RED:manifest-tamper.
    std::string expected_manifest_sha256;
    // Synthetic placeholder bytes; only hashed, never interpreted.
    std::vector<uint8_t> payload;
};

// ---------------------------------------------------------------------------
// Host / resource inputs
// ---------------------------------------------------------------------------

struct EngineProfile {
    bool known = false;
    uint32_t max_context_tokens = 0;
    // Bit position = bits per KV element (for example bit 16 for 16-bit KV).
    uint64_t kv_element_bits_mask = 0;
    bool loop_supported = false;
    bool hop_supported = false;
    // Empty means no architecture restriction; non-empty is an allowlist.
    std::vector<std::string> supported_architectures;
};

struct ResourceEnvelope {
    bool known = false;
    uint64_t vram_capacity_bytes = 0;
    uint64_t vram_reserved_bytes = 0;
};

struct LifecycleConfig {
    uint32_t max_resident_generations = 4;
    uint32_t max_parallel_slots = 1;
    bool require_provenance = true;
    // Exact, case-sensitive license allowlist. Empty fails closed.
    std::vector<std::string> allowed_licenses;
    EngineProfile engine;
    ResourceEnvelope resources;
    uint64_t max_event_log_entries = 1024;
};

bool validate_lifecycle_config(const LifecycleConfig & config,
                               std::string * reason = nullptr) noexcept;

// ---------------------------------------------------------------------------
// Handles, leases and generation inspection
// ---------------------------------------------------------------------------

// Immutable generation handle: generation id plus the token issued at staging.
struct ModelHandle {
    uint64_t generation = 0;
    uint64_t token = 0;
};

struct LeaseHandle {
    uint64_t lease_id = 0;
    uint64_t generation = 0;
};

inline bool operator==(const ModelHandle & a, const ModelHandle & b) noexcept {
    return a.generation == b.generation && a.token == b.token;
}
inline bool operator!=(const ModelHandle & a, const ModelHandle & b) noexcept {
    return !(a == b);
}
inline bool operator==(const LeaseHandle & a, const LeaseHandle & b) noexcept {
    return a.lease_id == b.lease_id && a.generation == b.generation;
}
inline bool operator!=(const LeaseHandle & a, const LeaseHandle & b) noexcept {
    return !(a == b);
}

struct GenerationInfo {
    uint64_t generation = 0;
    uint64_t token = 0;
    std::string model_id;
    uint32_t model_version = 0;
    LifecycleState state = LifecycleState::Empty;
    RightsLevel rights = RightsLevel::UnknownQuarantine;
    std::string license;
    std::string architecture;
    std::string manifest_sha256;
    std::string payload_sha256;
    uint64_t weights_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t scratch_bytes = 0;
    uint64_t total_bytes = 0;
    uint64_t lease_count = 0;
    uint64_t total_leases = 0;
};

// ---------------------------------------------------------------------------
// Deterministic event log and receipts
// ---------------------------------------------------------------------------

enum class EventKind : int32_t {
    Staged = 0,
    Verified = 1,
    Activated = 2,
    Drained = 3,
    Restored = 4,
    Retired = 5,
    Failed = 6,
    RolledBack = 7,
    LeaseAcquired = 8,
    LeaseReleased = 9,
};

const char * event_kind_name(EventKind kind) noexcept;

struct LifecycleEvent {
    uint64_t seq = 0;
    EventKind kind = EventKind::Staged;
    LifecycleCode code = LifecycleCode::Ok;
    std::string reason = "OK";
    uint64_t generation = 0;
    uint64_t related_generation = 0;
    LifecycleState from_state = LifecycleState::Empty;
    LifecycleState to_state = LifecycleState::Empty;
    uint64_t lease_count = 0;
    std::string manifest_sha256;
};

std::string lifecycle_event_canonical_json(const LifecycleEvent & event);

struct LifecycleReceipt {
    uint64_t seq = 0;
    std::string operation;
    LifecycleCode code = LifecycleCode::InvalidArgument;
    std::string reason = "NODATA:invalid-argument";
    uint64_t generation = 0;
    uint64_t previous_generation = 0;
    uint64_t last_known_good = 0;
    LifecycleState before = LifecycleState::Empty;
    LifecycleState after = LifecycleState::Empty;
    uint64_t lease_count = 0;
    std::string manifest_sha256;
    std::string payload_sha256;
    std::string canonical_json;
    std::string digest;

    bool ok() const noexcept { return code == LifecycleCode::Ok; }
};

// Canonical body (everything except canonical_json/digest).
std::string lifecycle_receipt_body_json(const LifecycleReceipt & receipt);
// Recomputes the body and digest; false on any field or digest tamper.
bool verify_lifecycle_receipt(const LifecycleReceipt & receipt);

struct LifecycleResult {
    LifecycleCode code = LifecycleCode::InvalidArgument;
    std::string reason = "NODATA:invalid-argument";
    ModelHandle handle{};
    LeaseHandle lease{};
    LifecycleReceipt receipt{};

    bool ok() const noexcept { return code == LifecycleCode::Ok; }
};

// ---------------------------------------------------------------------------
// Activation gate (caller-supplied synthetic health/quiesce verdicts)
// ---------------------------------------------------------------------------

enum class HealthVerdict : int32_t {
    Healthy = 0,
    Degraded = 1, // fails closed: RED:health-check-failed
    Failed = 2,
};

const char * health_verdict_name(HealthVerdict verdict) noexcept;

struct ActivationGate {
    HealthVerdict health = HealthVerdict::Healthy;
    bool timed_out = false;
    // When true, activation is deferred with NODATA:drain-pending while the
    // previous generation still has in-flight leases.
    bool require_quiesced = false;
};

// ---------------------------------------------------------------------------
// Lifecycle manager
// ---------------------------------------------------------------------------

class ModelLifecycleManager;

// RAII lease guard. The referenced manager MUST outlive the guard. Moving is
// allowed; copying is not. The destructor releases the lease if still armed.
class GenerationLease {
public:
    GenerationLease() noexcept = default;
    GenerationLease(ModelLifecycleManager & manager, LeaseHandle lease) noexcept;
    ~GenerationLease();
    GenerationLease(const GenerationLease &) = delete;
    GenerationLease & operator=(const GenerationLease &) = delete;
    GenerationLease(GenerationLease && other) noexcept;
    GenerationLease & operator=(GenerationLease && other) noexcept;

    bool valid() const noexcept { return manager_ != nullptr && armed_; }
    LeaseHandle handle() const noexcept { return lease_; }
    // Relinquish ownership without releasing the underlying lease.
    LeaseHandle release() noexcept;
    // Release now; true when the manager accepted the release.
    bool release_now() noexcept;

private:
    ModelLifecycleManager * manager_ = nullptr;
    LeaseHandle lease_{};
    bool armed_ = false;
};

class ModelLifecycleManager {
public:
    explicit ModelLifecycleManager(LifecycleConfig config);
    ~ModelLifecycleManager();
    ModelLifecycleManager(const ModelLifecycleManager &) = delete;
    ModelLifecycleManager & operator=(const ModelLifecycleManager &) = delete;
    ModelLifecycleManager(ModelLifecycleManager &&) = delete;
    ModelLifecycleManager & operator=(ModelLifecycleManager &&) = delete;

    const LifecycleConfig & config() const noexcept;
    bool config_valid() const noexcept;

    // Stage immutable metadata + synthetic payload. Checks manifest structure,
    // expected manifest digest, capability compatibility, provenance, duplicate
    // generations and resident-generation capacity. No VRAM check here.
    LifecycleResult stage_candidate(const CandidateSpec & candidate);

    // Re-check manifest digest and payload SHA-256, then license allowlist,
    // default-deny rights and the VRAM/resource envelope. Staged -> Verified.
    LifecycleResult verify_candidate(ModelHandle handle);

    // Atomic swap. On success the previous Active generation becomes Draining
    // and the candidate becomes Active. On timeout/health failure the candidate
    // becomes Failed and the previous generation remains Active.
    LifecycleResult activate(ModelHandle handle, const ActivationGate & gate = {});

    // Active -> Draining; clears the serving pointer. In-flight leases remain.
    LifecycleResult begin_drain(ModelHandle handle);

    // Unload a Draining/Failed/RolledBack generation. Refused while leased.
    LifecycleResult retire(ModelHandle handle);

    // Restore the last-known-good generation to Active and mark the current
    // generation RolledBack.
    LifecycleResult rollback();

    // Pin a generation for an in-flight request. Active and Draining allowed.
    LifecycleResult acquire_lease(ModelHandle handle);
    // Pin the current Active generation for a new request.
    LifecycleResult acquire_request_lease();
    LifecycleResult release_lease(LeaseHandle lease);

    bool inspect(ModelHandle handle, GenerationInfo * out) const;
    bool find_active(ModelHandle * out) const;
    bool find_last_known_good(ModelHandle * out) const;
    uint32_t resident_count() const noexcept;
    uint64_t next_generation_id() const noexcept;

    const std::vector<LifecycleReceipt> & receipts() const noexcept;
    const std::vector<LifecycleEvent> & events() const noexcept;
    uint64_t dropped_events() const noexcept;
    std::string event_log_json() const;
    std::string event_log_sha256() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace model_lifecycle
} // namespace cyber_llama
