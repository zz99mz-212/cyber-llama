#pragma once

// -----------------------------------------------------------------------------
// Raw local-GGUF architecture catalog for dynamic model support (cyber-llama).
//
// Clean-room C++17 metadata/policy layer. No llama/ggml/GPU/network dependency:
//   - ModelDescriptor: architecture geometry, recurrence/MoE/SSM flags, loop
//     and hop windows, KV-sharing policy, observed provenance.
//   - RawMetadata: flattened GGUF metadata fields (keys documented per field)
//     used for metadata-driven validation and generic fallback of unseen archs.
//   - ModelCatalog: built-in catalog for the five locally observed model
//     architectures (lfm2, nemotron_h, gemma3/rnj-1, gemma4, qwen35) plus an
//     extension API (add_model / add_alias) for new architectures.
//   - Capability predicates: loopable, loop/hop window validation, loop KV
//     shared, MoE/SSM/recurrent-state detection.
//   - Deterministic canonical JSON and self-contained SHA-256 digests.
//
// Evidence discipline: built-in entries contain values observed from the local
// GGUF headers on 2026-12-22; report:
//   cyber-harness/plans/recon/R63-local-gguf-models-architecture-inventory.md
// Missing metadata is never fabricated: unseen architectures get a conservative
// generic fallback (no loop/hop/KV-sharing promises) or a typed NODATA status.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cyber_llama {
namespace catalog {

// ---------------------------------------------------------------------------
// Status and stable typed reasons ("OK" or "NODATA:<reason-token>")
// ---------------------------------------------------------------------------

enum class CatalogStatus : int32_t {
    Ok                      = 0,
    InvalidArgument         = -1,
    MalformedDescriptor     = -2,
    InsufficientMetadata    = -3,
    UnsupportedQuantization = -4,
    UnknownArchitecture     = -5,
    UnsupportedLoop         = -6,
    UnsupportedHop          = -7,
    DuplicateRegistration   = -8,
    MetadataConflict        = -9,
};

const char * catalog_status_name(CatalogStatus status) noexcept;
const char * catalog_status_reason(CatalogStatus status) noexcept;

// Self-contained SHA-256 (lowercase hex) for canonical digests.
std::string sha256_hex(const std::string & data);
std::string sha256_hex(const void * data, size_t len);

// Quantization helpers mapping llama general.file_type values.
// Returns nullptr / -1 when the value/tag is not a recognized GGUF quant tag.
const char * quantization_name_from_file_type(int32_t file_type) noexcept;
int32_t file_type_from_quantization(const std::string & quantization) noexcept;
bool quantization_tag_supported(const std::string & quantization) noexcept;

// Lowercase ASCII trim; "-"/"_" are left as-is (aliases are explicit).
std::string normalize_arch_token(const std::string & token);

// ---------------------------------------------------------------------------
// Descriptor types
// ---------------------------------------------------------------------------

enum class RecurrentKind : uint8_t {
    None             = 0,
    ShortConv        = 1, // LFM2 short convolution
    Mamba2           = 2, // Nemotron-H Mamba2 SSM
    GatedDeltaNet    = 3, // Qwen3.5 linear attention (gated delta net)
    UnknownRecurrent = 4, // generic fallback with SSM metadata only
};

const char * recurrent_kind_name(RecurrentKind kind) noexcept;

enum class KvSharing : uint8_t {
    Unknown     = 0,
    Shared      = 1, // loop passes reuse the same KV slots (O(1) depth)
    Unshared    = 2, // loop passes would allocate separate KV rows
    LayerReused = 3, // layers reuse other layers' KV cache (ISWA-style)
};

const char * kv_sharing_name(KvSharing sharing) noexcept;

// Half-open layer range [begin, end).
struct LayerRange {
    uint32_t begin = 0;
    uint32_t end   = 0;

    uint32_t length() const noexcept { return end > begin ? end - begin : 0u; }
    bool empty() const noexcept { return begin >= end; }
};

struct ModelDescriptor {
    // Identity / provenance
    std::string arch;        // canonical architecture tag (GGUF general.architecture)
    std::string model_id;    // stable catalog entry id
    std::string model_name;  // GGUF general.name
    std::string size_label;  // GGUF general.size_label

    std::string quantization;   // "Q8_0", "Q4_K_M", ...
    int32_t     file_type = -1; // GGUF general.file_type, -1 if not supplied

    // Geometry
    uint32_t n_layer = 0;
    uint32_t n_embd  = 0;
    uint32_t n_head  = 0;
    uint32_t n_head_kv = 0; // maximum/effective KV heads; per-layer vector overrides
    uint32_t head_dim_k = 0;
    uint32_t head_dim_v = 0;
    uint32_t head_dim_k_swa = 0;
    uint32_t head_dim_v_swa = 0;
    uint32_t n_ctx   = 0;
    uint32_t n_vocab = 0;

    // Optional per-layer KV head counts (empty => uniform n_head_kv).
    std::vector<uint32_t> n_head_kv_per_layer;

    // RoPE / attention metadata
    std::string rope_type  = "unknown"; // none|norm|neox|mrope|imrope|unknown
    double      rope_freq_base = 0.0;
    uint32_t    rope_dim = 0;
    std::string rope_scaling = "none";
    double      final_logit_softcap = 0.0;
    uint32_t    n_embd_per_layer = 0; // Gemma4 per-layer input embedding width

    // Attention layout
    uint32_t    swa_window = 0;   // sliding window size, 0 = none
    std::string swa_pattern;      // per-layer 'T'=SWA / 'F'=full; empty if uniform
    uint32_t    shared_kv_layers = 0;
    uint32_t    n_kv_layers = 0;  // layers with their own KV cache tensors
    uint32_t    n_attention_layers = 0;
    uint32_t    n_recurrent_layers = 0;
    uint32_t    full_attention_interval = 0; // Qwen3.5 full-attn cadence, 0 = n/a

    // Recurrent / MoE / SSM parameters
    RecurrentKind recurrent_kind = RecurrentKind::None;
    bool     is_moe = false;
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    uint32_t shortconv_l_cache = 0;
    uint32_t ssm_conv_kernel = 0;
    uint32_t ssm_group_count = 0;
    uint32_t ssm_inner_size  = 0;
    uint32_t ssm_state_size  = 0;
    uint32_t ssm_dt_rank     = 0;

    // Loop capability (native builder + default 25%-75% core window)
    bool     loop_capable = false;
    uint32_t max_loops = 1;
    bool     supports_heun_rk2 = false;
    bool     supports_norm_match = false;
    bool     final_pass_state_commit = false;
    std::vector<LayerRange> loopable_ranges; // default/recommended core windows

    // Hop capability (multi_hop LayerWindow ranges)
    bool     hop_supported = false;
    uint32_t hop_min_window_layers = 0;
    uint32_t hop_max_window_layers = 0;
    bool     hop_shared_kv_allowed = false;
    bool     hop_gated_kv_allowed = false;
    double   hop_max_kv_ratio = 1.25;

    // KV policy for loop passes / layer reuse
    KvSharing loop_kv_sharing = KvSharing::Unknown;
    bool      layer_kv_reuse = false;

    // True once when produced by conservative metadata-only fallback.
    bool generic_fallback = false;

    // Observed provenance (empty / 0 => unobserved; JSON emits typed NODATA)
    std::string source_path;
    uint64_t    file_size_bytes = 0;
    std::string sha256;
};

// ---------------------------------------------------------------------------
// Raw GGUF metadata view (all optional: absence is distinguishable from zero)
// ---------------------------------------------------------------------------

struct RawMetadata {
    std::string architecture; // general.architecture

    std::optional<std::string> name;        // general.name
    std::optional<std::string> size_label;  // general.size_label
    std::optional<int32_t>     file_type;   // general.file_type
    std::optional<std::string> quantization; // explicit tag override (optional)

    std::optional<uint32_t> n_layer; // <arch>.block_count
    std::optional<uint32_t> n_embd;  // <arch>.embedding_length
    std::optional<uint32_t> n_head;  // <arch>.attention.head_count
    std::optional<uint32_t> n_head_kv; // <arch>.attention.head_count_kv (scalar form)
    std::vector<uint32_t> n_head_kv_per_layer; // <arch>.attention.head_count_kv (array form)

    std::optional<uint32_t> head_dim_k;     // <arch>.attention.key_length
    std::optional<uint32_t> head_dim_v;     // <arch>.attention.value_length
    std::optional<uint32_t> head_dim_k_swa; // <arch>.attention.key_length_swa
    std::optional<uint32_t> head_dim_v_swa; // <arch>.attention.value_length_swa

    std::optional<uint32_t> n_ctx;   // <arch>.context_length
    std::optional<uint32_t> n_vocab; // <arch>.vocab_size or tokenizer list length

    std::optional<double>      rope_freq_base; // <arch>.rope.freq_base
    std::optional<std::string> rope_type;      // derived from arch / rope metadata
    std::optional<uint32_t>    rope_dim;       // <arch>.rope.dimension_count
    std::optional<std::string> rope_scaling;   // e.g. "yarn", "mrope_sections:..."

    std::optional<double>   final_logit_softcap; // <arch>.final_logit_softcapping
    std::optional<uint32_t> n_embd_per_layer; // <arch>.embedding_length_per_layer_input

    std::optional<uint32_t>    swa_window;   // <arch>.attention.sliding_window
    std::optional<std::string> swa_pattern;  // <arch>.attention.sliding_window_pattern
    std::optional<uint32_t>    shared_kv_layers; // attention.shared_kv_layers
    std::optional<uint32_t>    full_attention_interval; // qwen35.full_attention_interval

    std::optional<uint32_t> shortconv_l_cache; // lfm2.shortconv.l_cache
    std::optional<uint32_t> ssm_conv_kernel;   // <arch>.ssm.conv_kernel
    std::optional<uint32_t> ssm_group_count;   // <arch>.ssm.group_count
    std::optional<uint32_t> ssm_inner_size;    // <arch>.ssm.inner_size
    std::optional<uint32_t> ssm_state_size;    // <arch>.ssm.state_size
    std::optional<uint32_t> ssm_dt_rank;       // <arch>.ssm.time_step_rank

    std::optional<uint32_t> expert_count;      // <arch>.expert_count
    std::optional<uint32_t> expert_used_count; // <arch>.expert_used_count

    // Observed provenance (optional)
    std::optional<std::string> source_path;
    std::optional<uint64_t>    file_size_bytes;
    std::optional<std::string> sha256;
};

struct Resolution {
    CatalogStatus status = CatalogStatus::InvalidArgument;
    std::string   reason = "NODATA:invalid-argument";
    ModelDescriptor descriptor;
    bool matched_builtin = false;
    bool generic_fallback = false;
};

struct CatalogEntry {
    ModelDescriptor descriptor;
    std::vector<std::string> aliases; // extra aliases (canonical arch always resolves)
};

// ---------------------------------------------------------------------------
// Validation and capability predicates
// ---------------------------------------------------------------------------

// Validates geometry, quantization, layer ranges, loop/hop policies, sha.
// Returns Ok or a typed status; *reason receives "OK" or "NODATA:<detail>".
CatalogStatus validate_descriptor(const ModelDescriptor & desc, std::string * reason = nullptr);

// Default 25%-75% core window matching compute_core_bounds(); {0,0} if n_layer<4.
LayerRange default_core_window(uint32_t n_layer) noexcept;

bool loopable(const ModelDescriptor & desc) noexcept;
bool hop_supported(const ModelDescriptor & desc) noexcept;
bool kv_shared(const ModelDescriptor & desc) noexcept;
bool is_moe(const ModelDescriptor & desc) noexcept;
bool is_ssm(const ModelDescriptor & desc) noexcept;
bool has_recurrent_state(const ModelDescriptor & desc) noexcept;
bool is_hybrid(const ModelDescriptor & desc) noexcept;

// Validates a loop core window [core_start, core_end) for this descriptor.
CatalogStatus validate_loop_window(
        const ModelDescriptor & desc,
        uint32_t core_start,
        uint32_t core_end,
        std::string * reason = nullptr) noexcept;

// Validates a hop layer window [first, last_exclusive). shared_kv and gated_kv
// are mutually exclusive. Fails closed for non-hop-capable descriptors.
CatalogStatus validate_hop_window(
        const ModelDescriptor & desc,
        uint32_t first_layer,
        uint32_t last_layer_exclusive,
        bool shared_kv = false,
        bool gated_kv = false,
        std::string * reason = nullptr) noexcept;

bool hop_window_valid(
        const ModelDescriptor & desc,
        uint32_t first_layer,
        uint32_t last_layer_exclusive,
        bool shared_kv = false,
        bool gated_kv = false) noexcept;

// ---------------------------------------------------------------------------
// Deterministic canonical JSON / SHA-256 output
// ---------------------------------------------------------------------------

std::string descriptor_canonical_json(const ModelDescriptor & desc);
std::string descriptor_sha256(const ModelDescriptor & desc);

// ---------------------------------------------------------------------------
// Extensible catalog
// ---------------------------------------------------------------------------

class ModelCatalog {
public:
    ModelCatalog() = default;

    // Copy of the built-in observed catalog ready for extension.
    static ModelCatalog with_builtins();

    // Registers a descriptor. Aliases are normalized/trimmed; duplicates fail
    // closed with DuplicateRegistration. Validates the descriptor first.
    CatalogStatus add_model(
            const ModelDescriptor & desc,
            const std::vector<std::string> & aliases = {},
            std::string * reason = nullptr);

    // Adds an alias resolving to an existing canonical arch or alias.
    CatalogStatus add_alias(
            const std::string & alias,
            const std::string & target_arch_or_alias,
            std::string * reason = nullptr);

    // Case-insensitive lookup by canonical arch or alias; nullptr if absent.
    const ModelDescriptor * find(const std::string & arch_or_alias) const;

    // Metadata-driven resolution:
    //  - known arch: validates supplied metadata against the observed entry
    //    (missing fields are filled from the entry; conflicts fail closed);
    //  - unseen arch: builds a conservative generic fallback if required
    //    geometry/vocab/quantization are supplied, else typed NODATA.
    Resolution resolve_metadata(const RawMetadata & meta) const;

    // Sorted canonical archs / sorted extra aliases for an entry.
    std::vector<std::string> canonical_archs() const;
    std::vector<std::string> aliases_for(const std::string & arch_or_alias) const;

    const std::vector<CatalogEntry> & entries() const noexcept { return entries_; }

    // Deterministic canonical JSON (entries sorted by canonical arch) and SHA.
    std::string canonical_json() const;
    std::string sha256_digest() const;

private:
    const CatalogEntry * find_entry(const std::string & arch_or_alias) const;

    std::vector<CatalogEntry> entries_;
};

// Built-in observed catalog singleton and convenience lookup.
const ModelCatalog & builtin_catalog();
const ModelDescriptor * lookup_builtin(const std::string & arch_or_alias);

// Convenience metadata resolution against builtin_catalog().
Resolution resolve_metadata(const RawMetadata & meta);

} // namespace catalog
} // namespace cyber_llama
