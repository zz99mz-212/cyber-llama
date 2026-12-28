#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic five-model fleet conformance planner (R262).
//
// Metadata-only composition prototype for the five local model families
// observed in the R63 inventory (lfm2, nemotron_h, gemma3, gemma4, qwen35).
// It composes the existing metadata/planner modules:
//
//   model_catalog          descriptor source, validation, typed metadata
//                          resolution (built-in match or conservative
//                          generic fallback for an unseen architecture)
//   dynamic_arch           architecture-family capability probe
//   hop_compiler           bounded multi-hop plan + KV policy receipt
//   resource_planner       per-token KV estimate + loop-KV guard + parallel
//                          cap estimate (only with a caller memory snapshot)
//   rope_context           RoPE descriptor + context budget
//   model_provenance      SHA-256 receipt digests + secret-material screen
//   model_registry_runtime end-to-end metadata resolution seam (catalog ->
//                          dynamic arch -> resource admission)
//
// Per model the report records: geometry and capability flags, loop/hop
// eligibility and windows, KV-sharing policy, RoPE/context budget, resource
// estimate, read-only training/calibration compatibility, and a canonical
// JSON receipt with its own SHA-256 digest.
//
// Evidence discipline:
//   - all values come from descriptors/metadata; nothing loads model weights,
//     opens a GGUF payload, or claims measured throughput/quality;
//   - KV byte numbers are deterministic metadata proxies (uniform
//     n_kv_heads x head_dim per KV layer), not measured VRAM. They match R63's
//     documented per-token attention-KV values only where the model's KV
//     geometry is uniform; Gemma4's mixed SWA/full/reused layout is explicitly
//     a proxy, never the true mixed allocation;
//   - missing/unsupported metadata is typed "NODATA:<reason>"; invalid input is
//     "RED:<reason>"; a stage is never silently promoted to OK;
//   - the fleet `status` covers the descriptor + loop/hop/KV/resource core
//     plan. Advisory stages (RoPE context budget, dynamic-arch probe, registry
//     resolution, live-VRAM parallel cap, calibration compatibility) carry
//     their own typed status fields and are not hidden by an OK core status.
//
// Determinism: no wall-clock reads, no randomness, no locale-dependent number
// formatting; evaluate_fleet() orders entries lexicographically. The
// canonical JSON is regenerated from fields (never trusted) and verified by
// verify_fleet_report()/verify_model_conformance() for tamper detection.
//
// This is a new-file prototype: no existing ABI, CMake, docs or harness file
// is modified.
// -----------------------------------------------------------------------------

#include "cyber_llama/dynamic_arch.hpp"
#include "cyber_llama/hop_compiler.hpp"
#include "cyber_llama/model_catalog.hpp"
#include "cyber_llama/model_provenance.hpp"
#include "cyber_llama/model_registry_runtime.hpp"
#include "cyber_llama/resource_planner.hpp"
#include "cyber_llama/rope_context.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace fleet {

// ---------------------------------------------------------------------------
// Status and stable typed reasons
// ---------------------------------------------------------------------------

// Aggregate status of one composed model report.
//   Ok     - descriptor valid and the loop/hop/KV/resource core plan is OK.
//   NoData - typed metadata absence: unseen generic fallback, unsupported
//            capability, or conflicting/missing metadata (see reason).
//   Red    - hard failure: invalid request, malformed/corrupt input, secret
//            material, or a failed digest/tamper check.
enum class ConformanceStatus : int32_t {
    Ok     = 0,
    NoData = 1,
    Red    = 2,
};

const char * conformance_status_name(ConformanceStatus status) noexcept;
bool conformance_status_ok(ConformanceStatus status) noexcept;

constexpr const char * kFleetSchema = "cyber-llama.fleet-conformance.v1";
constexpr const char * kMetadataEvidenceLabel = "synthetic/metadata-only";

// Hard prototype bounds (not model facts).
constexpr uint32_t kMaxFleetEntries = 32;
constexpr uint32_t kMaxContextTokens = 16777216;
constexpr uint32_t kMaxPlanHops = 8;

// ---------------------------------------------------------------------------
// Request
// ---------------------------------------------------------------------------

struct ConformanceRequest {
    // Requested per-hop context budget in tokens (1..kMaxContextTokens).
    uint32_t context_tokens = 4096;
    // Loop and hop requests bounded by kMaxPlanHops (and the model maximum).
    uint32_t loops = 4;
    uint32_t hops = 4;
    // KV element width for the metadata KV proxy: 4, 8, 16 or 32.
    uint32_t kv_element_bits = 16;
    // Optional KV byte cap for the RoPE context budget; 0 = unlimited.
    uint64_t kv_budget_bytes = 0;

    // Hop-compiler KV policy request. Auto prefers shared when capable.
    hop_compiler::KvPolicyMode hop_kv_mode = hop_compiler::KvPolicyMode::Auto;
    // Extra gated-KV bytes per hop as a percentage of the base KV bytes.
    // 0 keeps the hop compiler's own deterministic default. Values above the
    // hard 1.25x ratio guard make the hop plan fail closed.
    uint32_t hop_gated_extra_percent = 0;

    // Caller-supplied memory snapshot for admission/cap estimates. The
    // default is deliberately unknown: no VRAM number is invented.
    plan::MemorySnapshot memory{false, 0, 0, 0};

    // Caller-supplied local hour for the registry planner (no clock read).
    uint32_t local_hour = 12;

    // Run the composed registry resolver stage.
    bool include_registry = true;
};

// Validates request bounds. Returns false with a typed reason.
bool validate_request(const ConformanceRequest & request,
                      std::string * reason = nullptr);

// Deterministic canonical JSON of the request echo.
std::string request_canonical_json(const ConformanceRequest & request);

// ---------------------------------------------------------------------------
// Read-only training/calibration compatibility
// ---------------------------------------------------------------------------

// Metadata-level compatibility only. `training` and `calibration` never
// authorize weight mutation, data export or a model load; they state whether
// the descriptor carries enough observed, rights-clean metadata for a
// read-only consumer. Reasons are "OK:..." or typed "NODATA:<reason>".
struct ReadOnlyCompatibility {
    bool training = false;
    bool calibration = false;
    std::string training_reason = "NODATA:not-evaluated";
    std::string calibration_reason = "NODATA:not-evaluated";
};

// ---------------------------------------------------------------------------
// Per-model conformance report
// ---------------------------------------------------------------------------

struct ModelConformance {
    ConformanceStatus status = ConformanceStatus::NoData;
    std::string reason = "NODATA:not-evaluated";
    bool ok() const noexcept { return status == ConformanceStatus::Ok; }

    // Identity / provenance class ("builtin-descriptor" | "resolved-metadata"
    // | "generic-fallback" | "metadata-rejected").
    std::string arch;
    std::string model_id;
    std::string model_name;
    std::string source_kind;
    bool generic_fallback = false;

    // Catalog descriptor validation and digest.
    std::string descriptor_status = "NODATA:not-evaluated";
    std::string descriptor_sha256;

    // Geometry and capability metadata.
    uint32_t n_layer = 0;
    uint32_t d_model = 0;
    uint32_t n_head = 0;
    uint32_t n_head_kv = 0;
    uint32_t n_ctx = 0;
    uint32_t n_vocab = 0;
    uint32_t n_kv_layers = 0;
    uint32_t n_attention_layers = 0;
    uint32_t n_recurrent_layers = 0;
    uint32_t swa_window = 0;
    uint32_t shared_kv_layers = 0;
    uint32_t full_attention_interval = 0;
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    uint32_t head_dim_k = 0;
    uint32_t head_dim_v = 0;
    bool layer_kv_reuse = false;
    bool is_moe = false;
    bool is_ssm = false;
    bool is_hybrid = false;
    bool has_recurrent_state = false;
    std::string recurrent_kind = "none";
    std::string kv_sharing = "unknown";

    // Loop eligibility and the default core window.
    bool loop_eligible = false;
    std::string loop_reason = "NODATA:not-evaluated";
    uint32_t loop_core_begin = 0;
    uint32_t loop_core_end = 0;
    uint32_t max_loops = 0;

    // Hop eligibility and the bounded multi-hop receipt.
    bool hop_eligible = false;
    std::string hop_reason = "NODATA:not-evaluated";
    uint32_t hop_min_window = 0;
    uint32_t hop_max_window = 0;
    bool hop_shared_kv_allowed = false;
    bool hop_gated_kv_allowed = false;
    double hop_max_kv_ratio = 0.0;
    std::string hop_plan_status = "NODATA:not-evaluated";
    std::string hop_plan_reason = "NODATA:not-evaluated";
    uint32_t hop_plan_hops = 0;
    double hop_plan_kv_ratio = 1.0;
    std::string hop_plan_digest;

    // RoPE descriptor and context budget.
    std::string rope_status = "NODATA:not-evaluated";
    std::string rope_reason = "NODATA:not-evaluated";
    uint32_t rope_dim = 0;
    double rope_freq_base = 0.0;
    std::string rope_scaling = "unknown";
    std::string context_status = "NODATA:not-evaluated";
    std::string context_reason = "NODATA:not-evaluated";
    uint32_t context_native = 0;
    uint32_t context_requested = 0;
    uint32_t context_admissible = 0;
    uint64_t context_kv_bytes_per_token = 0;
    uint64_t context_kv_bytes_used = 0;

    // Deterministic KV metadata proxy + admission estimate.
    std::string resource_status = "NODATA:not-evaluated";
    std::string resource_reason = "NODATA:not-evaluated";
    uint64_t kv_base_bytes_per_token = 0;
    uint64_t kv_looped_bytes_per_token = 0;
    double kv_loop_ratio = 1.0;
    bool kv_loop_guard_ok = false;
    std::string parallel_cap_status = "NODATA:not-evaluated";
    std::string parallel_cap_reason = "NODATA:not-evaluated";
    uint32_t parallel_cap = 0;

    // Dynamic-arch probe cross-check.
    std::string arch_probe_status = "NODATA:not-evaluated";
    std::string arch_family;
    bool arch_known_family = false;
    bool arch_loop_supported = false;
    bool arch_hop_support = false;
    std::string arch_kv_shared_policy = "unknown";

    // Composed registry resolution seam.
    std::string registry_status = "NODATA:not-evaluated";
    std::string registry_reason = "NODATA:not-evaluated";
    bool registry_catalog_resolved = false;
    bool registry_catalog_matched = false;
    bool registry_arch_resolved = false;
    bool registry_admitted = false;
    std::string registry_digest;

    // Metadata-level read-only compatibility (never a training claim).
    ReadOnlyCompatibility readonly;

    // Canonical JSON (all fields above, fixed order) and its SHA-256.
    // The digest field itself is not part of the hashed body.
    std::string canonical_json;
    std::string sha256;
};

// ---------------------------------------------------------------------------
// Fleet report
// ---------------------------------------------------------------------------

struct FleetReport {
    std::string schema = kFleetSchema;
    std::string evidence = kMetadataEvidenceLabel;

    // Request echo (part of the digest).
    uint32_t context_tokens = 0;
    uint32_t loops = 0;
    uint32_t hops = 0;
    uint32_t kv_element_bits = 0;
    uint64_t kv_budget_bytes = 0;
    bool memory_known = false;
    uint64_t memory_vram_free_bytes = 0;
    uint64_t memory_model_weights_bytes = 0;
    uint32_t local_hour = 0;

    // Entry order is significant and bound by the digest (evaluate_fleet()
    // orders canonical archs lexicographically).
    std::vector<ModelConformance> models;

    uint32_t ok_count = 0;
    uint32_t nodata_count = 0;
    uint32_t red_count = 0;

    std::string canonical_json;
    std::string sha256;
};

// ---------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------

// Evaluates one catalog descriptor through every composed stage.
ModelConformance evaluate_descriptor(
        const catalog::ModelDescriptor & descriptor,
        const ConformanceRequest & request = ConformanceRequest());

// Resolves raw metadata through the catalog first:
//   - known arch: validates/merges metadata (conflicts fail closed);
//   - unseen arch: conservative generic fallback (loop/hop/KV unknown);
//   - missing/malformed: typed NODATA/RED report with no fabricated fields.
ModelConformance evaluate_metadata(
        const catalog::RawMetadata & metadata,
        const ConformanceRequest & request = ConformanceRequest());

// Resolves one built-in arch/alias; an unknown name yields a typed NoData
// report (never a synthetic descriptor).
ModelConformance evaluate_builtin(
        const std::string & arch_or_alias,
        const ConformanceRequest & request = ConformanceRequest());

// Evaluates every canonical built-in architecture (the five-model fleet),
// sorted lexicographically by canonical arch.
FleetReport evaluate_fleet(
        const ConformanceRequest & request = ConformanceRequest(),
        const catalog::ModelCatalog & catalog = catalog::builtin_catalog());

// Builds and seals a report from already-evaluated entries, preserving order.
FleetReport make_fleet_report(std::vector<ModelConformance> models,
                              const ConformanceRequest & request);

// ---------------------------------------------------------------------------
// Canonical JSON / SHA-256 / tamper verification
// ---------------------------------------------------------------------------

// Canonical JSON with fixed key order and no whitespace. The conformance JSON
// excludes the `sha256` field (it is the hash of this body); the report embeds
// each sealed entry with its digest and excludes only its own digest.
std::string model_conformance_canonical_json(const ModelConformance & model);
std::string model_conformance_sha256(const ModelConformance & model);
std::string fleet_report_canonical_json(const FleetReport & report);
std::string fleet_report_sha256(const FleetReport & report);

// Recomputes the canonical body and digest and compares them with the stored
// values. Any changed field, digest, or reordered report entry fails.
bool verify_model_conformance(const ModelConformance & model);
bool verify_fleet_report(const FleetReport & report);

// ---------------------------------------------------------------------------
// Integration seams
// ---------------------------------------------------------------------------

// Builds a registry runtime request from a catalog descriptor. The registry is
// asked to resolve/admit at the requested context with one loop and one hop;
// loop/hop planning is the fleet's own hop_compiler stage. Caller memory is
// forwarded as-is (unknown stays unknown).
registry::RuntimeRequest make_registry_request(
        const catalog::ModelDescriptor & descriptor,
        const ConformanceRequest & request);

} // namespace fleet
} // namespace cyber_llama
