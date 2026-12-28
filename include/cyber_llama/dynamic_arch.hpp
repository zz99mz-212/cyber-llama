#pragma once

// -----------------------------------------------------------------------------
// Deterministic dynamic-architecture capability registry + prober (Plan 46/47).
//
// Clean-room, dependency-free (C++17 standard library only) prototype:
//   - generic descriptor for an arbitrary model architecture,
//   - built-in family table for local model families (llama, qwen2/3, mistral,
//     gemma, phi, deepseek, granite, lfm2, mamba),
//   - metadata-driven generic fallback for unseen models,
//   - deterministic validation + capability negotiation with typed NODATA
//     failure reasons,
//   - extension API (add_family / add_architecture) for new families.
//
// No llama/ggml headers are included; this module is producer-only metadata
// logic and claims no measured throughput or receipt.
// -----------------------------------------------------------------------------

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace cyber_llama {
namespace dynarch {

// Fail-closed status. Negative values are errors; Ok is 0.
enum class ArchStatus : int32_t {
    Ok                    = 0,
    InvalidDescriptor     = -1, // bad geometry / overlapping ranges / bad policy
    UnknownArchitecture   = -2, // no family match and no usable metadata
    UnsupportedCapability = -3, // tool / multimodal / layers / hop request
    UnsupportedQuantization = -4,
    UnsupportedLoop       = -5,
    UnsupportedContext    = -6,
    InvalidRequest        = -7,
    InsufficientMetadata  = -8, // unseen arch metadata lacks required geometry
    DuplicateRegistration = -9,
};

// Stable human-readable reason ("OK" or "NODATA:<reason>").
const char * arch_status_reason(ArchStatus status) noexcept;

enum class ArchType : uint32_t {
    Unknown = 0,
    Llama,
    Qwen2,
    Qwen3,
    Mistral,
    Gemma,
    Phi,
    DeepSeek,
    Granite,
    Lfm2,
    Mamba,
};

const char * arch_type_name(ArchType type) noexcept;
// Case-insensitive canonicalization: "llama", "llama3", "qwen2", "lfm2", ...
ArchType arch_type_from_name(const std::string & name) noexcept;

// KV sharing policy for loop passes.
enum class KvSharedPolicy : uint8_t {
    Unknown  = 0,
    Shared   = 1, // loop passes reuse the same KV rows (O(1) depth overhead)
    Separate = 2, // loop passes allocate separate KV rows (ratio scales with hops)
    Hybrid   = 3, // mixed / layer-dependent sharing
};

const char * kv_shared_policy_name(KvSharedPolicy policy) noexcept;
KvSharedPolicy kv_shared_policy_from_name(const std::string & name) noexcept;

// Half-open layer range [begin, end).
struct LayerRange {
    uint32_t begin = 0;
    uint32_t end   = 0;

    uint32_t length() const noexcept { return end > begin ? end - begin : 0u; }
};

// Generic architecture descriptor. Geometry fields are required; capability
// flags are family defaults or explicit metadata overrides.
struct ArchDescriptor {
    std::string name;            // instance/model name, e.g. "qwen2-7b-instruct"
    ArchType    type = ArchType::Unknown;
    std::string type_name;       // textual arch tag, e.g. "llama", "acme-moe"

    uint32_t n_layers    = 0;
    uint32_t d_model     = 0;
    uint32_t n_heads     = 0;
    uint32_t n_kv_heads  = 0;
    uint32_t context_length = 0;

    std::string quantization = "f16"; // storage quantization tag (lowercase)
    std::vector<std::string> supported_quantizations;

    std::vector<LayerRange> loopable_ranges;
    bool     hop_support  = false;
    uint32_t max_loop_hops = 1; // 1 .. kMaxLoopHops

    KvSharedPolicy kv_shared_policy = KvSharedPolicy::Unknown;

    bool tool_calling = false;
    bool multimodal   = false;
    bool native_loop_arch = false;

    std::map<std::string, std::string> metadata;
};

constexpr uint32_t kMaxLoopHops = 8;
constexpr uint32_t kMaxLayers   = 1024;
constexpr uint32_t kMaxHeads    = 512;

// Resolved capabilities emitted by the prober / negotiator.
struct ArchCapabilities {
    std::string arch_name;
    std::string resolved_family;
    ArchType    type = ArchType::Unknown;
    std::string type_name;

    uint32_t n_layers   = 0;
    uint32_t d_model    = 0;
    uint32_t n_heads    = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim   = 0;
    uint32_t context_length = 0;

    std::string quantization;
    std::vector<std::string> supported_quantizations;

    std::vector<LayerRange> loopable_ranges;
    uint32_t loopable_layer_count = 0;
    bool     loop_supported       = false;
    bool     hop_support          = false;
    uint32_t max_loop_hops        = 1;
    bool     native_loop_arch     = false;

    KvSharedPolicy kv_shared_policy = KvSharedPolicy::Unknown;
    bool kv_sharing_supported = false;

    bool tool_calling = false;
    bool multimodal   = false;

    bool known_family     = false;
    bool generic_fallback = false;
    bool registered_custom = false;
};

struct ArchProbeResult {
    ArchStatus      status = ArchStatus::InvalidDescriptor;
    std::string     reason = "NODATA:invalid-descriptor";
    ArchCapabilities capabilities;
    bool known_family     = false;
    bool generic_fallback = false;
};

// Negotiation request against a probed capability set.
struct CapabilityRequest {
    uint32_t required_context = 0;      // 0 => use model max context_length
    uint32_t required_layers  = 0;      // 0 => no minimum
    std::string required_quantization;  // empty => descriptor quantization
    uint32_t required_loops = 1;        // 1 => no looping
    std::vector<LayerRange> required_loop_ranges; // each must lie in loopable ranges
    bool require_hop_support  = false;
    bool require_tool_calling = false;
    bool require_multimodal   = false;
    bool require_kv_sharing   = false; // requires KvSharedPolicy::Shared
};

struct CapabilityNegotiation {
    ArchStatus      status = ArchStatus::InvalidDescriptor;
    std::string     reason = "NODATA:invalid-descriptor";
    ArchCapabilities capabilities;
    bool known_family     = false;
    bool generic_fallback = false;
    uint32_t effective_context = 0;
    std::string effective_quantization;
    uint32_t effective_loops = 1;
};

// Family template: the "easy-add" extension unit. Geometry always comes from
// the descriptor/metadata; a template supplies capability defaults and policy.
struct ArchFamilyTemplate {
    std::string family_name; // canonical lowercase, matched against type names
    ArchType    type = ArchType::Unknown;
    std::vector<std::string> aliases; // optional extra prefix matches
    std::vector<std::string> supported_quantizations;
    KvSharedPolicy default_kv_shared_policy = KvSharedPolicy::Separate;

    bool     supports_looping  = false;
    bool     native_loop_arch  = false;
    bool     hop_support       = false;
    uint32_t max_loop_hops     = 1;
    double   default_loop_begin_fraction = 0.25;
    double   default_loop_end_fraction   = 0.75;

    bool tool_calling = false;
    bool multimodal   = false;
};

// Registry with built-in local families plus easy-add extension API.
class DynamicArchRegistry {
public:
    DynamicArchRegistry();

    // Easy-add extension API. Duplicate family_name fails closed.
    bool add_family(const ArchFamilyTemplate & tpl, std::string * err = nullptr);

    // Register an exact architecture descriptor (matched by lowercased name).
    bool add_architecture(const ArchDescriptor & desc, std::string * err = nullptr);

    // Probe a descriptor: validates geometry, resolves a family (or generic
    // fallback), fills canonical capabilities.
    ArchProbeResult probe(const ArchDescriptor & desc) const;

    // Probe raw key/value metadata (GGUF-like) for a known or unseen model.
    // Missing required geometry => InsufficientMetadata; missing arch tag =>
    // UnknownArchitecture.
    ArchProbeResult probe_metadata(
            const std::map<std::string, std::string> & metadata,
            const std::string & name_hint = "") const;

    // Deterministic validation + capability negotiation.
    CapabilityNegotiation negotiate(
            const ArchDescriptor & desc,
            const CapabilityRequest & request) const;

    CapabilityNegotiation negotiate_metadata(
            const std::map<std::string, std::string> & metadata,
            const CapabilityRequest & request,
            const std::string & name_hint = "") const;

    std::vector<std::string> registered_families() const;
    const ArchFamilyTemplate * find_family(const ArchDescriptor & desc) const;

    // Process-wide table of built-in local model families (immutable).
    static const DynamicArchRegistry & builtin();

private:
    std::vector<ArchFamilyTemplate> families_;
    std::vector<ArchDescriptor>     custom_;
};

// Computes per-token KV geometry assumptions from a descriptor (helper seam for
// the resource planner; pure metadata, no runtime probing).
struct DescriptorKvShape {
    uint32_t n_layers         = 0;
    uint32_t n_kv_heads       = 0;
    uint32_t head_dim         = 0;
    uint32_t max_context      = 0;
    uint32_t loopable_layers  = 0;
    bool     hop_support      = false;
    KvSharedPolicy kv_shared_policy = KvSharedPolicy::Unknown;
};

DescriptorKvShape descriptor_kv_shape(const ArchDescriptor & desc) noexcept;

// Convenience: descriptor built from metadata; on failure returns a default
// descriptor and writes status/reason when non-null.
ArchDescriptor descriptor_from_metadata(
        const std::map<std::string, std::string> & metadata,
        const std::string & name_hint = "",
        ArchStatus * status = nullptr,
        std::string * reason = nullptr);

} // namespace dynarch
} // namespace cyber_llama
