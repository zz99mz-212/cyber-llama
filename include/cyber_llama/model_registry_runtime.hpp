#pragma once

// -----------------------------------------------------------------------------
// Clean-room runtime model-resolution pipeline prototype (R142).
//
// Connects the completed metadata/probing modules into one deterministic
// resolution path:
//
//   local GGUF path (bounded gguf_probe) OR explicit raw metadata
//     -> model_catalog resolve/validate (+ conservative generic fallback)
//     -> dynamic_arch descriptor + capability negotiation
//     -> resource_planner admission (quiet-hours, slots, context, KV budget)
//     -> optional hop_compiler receipt
//     -> canonical JSON / SHA-256 resolution receipt
//
// Properties:
//   - deterministic, no wall-clock reads (local hour is caller supplied);
//   - no model payload or tensor bytes loaded (bounded metadata probe only);
//   - no raw metadata / tokenizer / prompt text emitted in receipts;
//   - typed "NODATA:<reason>" / "RED:<reason>" failures from each stage;
//   - descriptor-hash cache with policy/resource fingerprint staleness checks,
//     source-path invalidation and deterministic FIFO eviction;
//   - receipts are canonical JSON with a SHA-256 digest and verify_receipt().
//
// This file is a new-file prototype; it does not change any existing ABI.
// -----------------------------------------------------------------------------

#include "cyber_llama/dynamic_arch.hpp"
#include "cyber_llama/gguf_probe.hpp"
#include "cyber_llama/hop_compiler.hpp"
#include "cyber_llama/model_catalog.hpp"
#include "cyber_llama/resource_planner.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>

namespace cyber_llama {
namespace registry {

enum class RuntimeStatus : int32_t {
    Ok              = 0,
    InvalidRequest  = -1,
    ProbeRejected   = -2,
    CatalogRejected = -3,
    PolicyRejected  = -4,
    ArchRejected    = -5,
    ResourceRejected = -6,
    HopRejected     = -7,
};

const char * runtime_status_name(RuntimeStatus status) noexcept;

enum class CacheDisposition : int32_t {
    Miss             = 0,
    Hit              = 1,
    StaleInvalidated = 2,
};

const char * cache_disposition_name(CacheDisposition disposition) noexcept;

// User-side runtime policy. Resource constraints live in PlannerConfig and
// MemorySnapshot; policy carries the human intent knobs.
struct RuntimePolicy {
    // 0 => use the model's context_length. A non-zero value greater than the
    // model maximum fails closed with NODATA:unsupported-context.
    uint32_t max_context_tokens = 4096;
    // Upper bound on parallel slots; must be 1..8.
    uint32_t max_slots = 1;

    bool loop_allowed = false;
    bool hop_allowed = false;

    // 1..8; requested_loops > 1 requires loop_allowed.
    uint32_t requested_loops = 1;
    // 1..8; requested_hops > 1 requires hop_allowed.
    uint32_t requested_hops = 1;

    // Compile a single-hop plan even when requested_hops == 1.
    bool include_hop_plan = false;
    // Allow hop_compiler to fall back to a single hop on budget/state failure.
    bool allow_hop_fallback = false;

    // Quiet-hours override (sets PlannerConfig::force_allow_quiet_hours).
    bool allow_quiet_hours = false;
    bool dev_mode = false;
    // Caller-supplied local hour [0, 23].
    uint32_t local_hour = 12;

    // 4, 8, 16 or 32 bits per KV element.
    uint32_t kv_element_bits = 16;
};

struct RuntimeRequest {
    // If non-empty, bounded probe_file() is used. Mutually exclusive with a
    // non-empty explicit metadata descriptor.
    std::string gguf_path;
    catalog::RawMetadata metadata;
    gguf_probe::ProbeLimits probe_limits;

    plan::PlannerConfig planner_config;
    plan::MemorySnapshot memory;
    plan::SlotRequest slot; // req_id/priority/prefix used for admission echo
    RuntimePolicy policy;
};

// Stable resolution receipt. On every failure path canonical_json and digest
// are still populated with the completed stages and the typed reason.
struct ResolutionReceipt {
    RuntimeStatus status = RuntimeStatus::InvalidRequest;
    std::string reason = "RED:invalid-request";
    bool ok() const noexcept { return status == RuntimeStatus::Ok; }

    // Input / probe provenance
    std::string source_kind = "absent"; // gguf-path | explicit-metadata
    std::string source_path;
    bool probe_performed = false;
    uint64_t probe_bytes_consumed = 0;
    uint64_t file_size_bytes = 0;
    std::string probe_descriptor_sha256;
    std::string metadata_sha256;

    // Catalog stage
    bool catalog_resolved = false;
    bool catalog_matched_builtin = false;
    bool catalog_generic_fallback = false;
    catalog::ModelDescriptor catalog_descriptor;
    std::string descriptor_sha256;

    // Dynamic architecture stage
    bool arch_resolved = false;
    std::string arch_name;
    std::string arch_type_name;
    std::string arch_family;
    bool arch_known_family = false;
    bool arch_generic_fallback = false;
    uint32_t arch_loopable_layers = 0;
    bool arch_loop_supported = false;
    bool arch_hop_support = false;
    std::string arch_kv_shared_policy = "unknown";
    uint32_t effective_context = 0;
    uint32_t effective_loops = 1;

    // Policy echo
    uint32_t max_context_tokens = 0;
    uint32_t max_slots = 0;
    bool loop_allowed = false;
    bool hop_allowed = false;
    uint32_t local_hour = 0;
    bool quiet_hours = false;
    bool quiet_override_used = false;
    std::string quiet_override_reason;

    // Resource admission stage
    bool resource_planned = false;
    bool admitted = false;
    std::string admission_reason;
    uint32_t parallel_cap = 0;
    uint64_t vram_free_bytes = 0;
    uint64_t model_weights_bytes = 0;
    uint64_t usable_vram_bytes = 0;
    uint64_t available_for_kv_bytes = 0;
    uint64_t kv_base_per_token_bytes = 0;
    uint64_t kv_looped_per_token_bytes = 0;
    double kv_loop_ratio = 1.0;
    bool loop_kv_guard_ok = true;

    // Optional hop plan receipt
    bool hop_requested = false;
    bool has_hop_plan = false;
    hop_compiler::HopPlanReceipt hop_plan;

    // Deterministic canonical JSON + SHA-256.
    std::string canonical_json;
    std::string digest;
};

struct RuntimeResult {
    ResolutionReceipt receipt;
    CacheDisposition cache = CacheDisposition::Miss;
};

struct CacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t stale_invalidations = 0;
    uint64_t evictions = 0;
    uint64_t invalidations = 0;
    size_t entries = 0;
};

struct RuntimeResolverOptions {
    bool enable_cache = true;
    size_t max_cache_entries = 16;
};

// Deterministic canonical JSON regenerated from receipt fields (never trusts
// receipt.canonical_json / receipt.digest).
std::string canonical_json_for(const ResolutionReceipt & receipt);
bool verify_receipt(const ResolutionReceipt & receipt);
std::string sha256_hex(const std::string & data);

class ModelRegistryRuntime {
public:
    explicit ModelRegistryRuntime(
            const catalog::ModelCatalog & catalog = catalog::builtin_catalog(),
            const dynarch::DynamicArchRegistry & arch_registry =
                    dynarch::DynamicArchRegistry::builtin(),
            RuntimeResolverOptions options = {});

    // Runs the full pipeline and returns a deterministic receipt.
    RuntimeResult resolve(const RuntimeRequest & request);

    // Cache management.
    void invalidate_cache();
    CacheStats cache_stats() const;
    size_t cache_size() const noexcept;

private:
    struct CacheEntry {
        std::string descriptor_hash;
        std::string request_fingerprint;
        std::string source_path;
        uint64_t file_size_bytes = 0;
        uint64_t insertion_seq = 0;
        ResolutionReceipt receipt;
    };

    std::string effective_request_fingerprint(
            const RuntimeRequest & request,
            const plan::PlannerConfig & cfg,
            uint32_t effective_context,
            uint32_t effective_loops) const;

    catalog::ModelCatalog catalog_;
    dynarch::DynamicArchRegistry arch_registry_;
    RuntimeResolverOptions options_;
    std::map<std::string, CacheEntry> cache_;
    uint64_t next_seq_ = 0;
    CacheStats stats_;
};

} // namespace registry
} // namespace cyber_llama
