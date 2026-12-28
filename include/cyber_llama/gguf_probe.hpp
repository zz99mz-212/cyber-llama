#pragma once

// -----------------------------------------------------------------------------
// Bounded, dependency-free GGUF metadata prober (clean-room C++17).
//
// Purpose: model capability discovery from a GGUF v2/v3 header, metadata
// key/value table and bounded tensor-info table. This is NOT a tensor loader:
// it never touches tensor payload bytes and never allocates based on untrusted
// sizes beyond explicit ProbeLimits.
//
// Safety properties:
//   - magic "GGUF", version 2 or 3, little-endian only;
//   - every read/offset/size uses checked arithmetic and a bounded cursor;
//   - string/key/tensor-name lengths, array counts, nesting depth, key/value
//     counts, tensor counts, tensor dims/offsets and metadata bytes are capped;
//   - arrays are validated element-by-element, but only a bounded prefix is
//     retained in memory;
//   - malformed/truncated/oversized inputs fail closed with a typed
//     "RED:<reason>" status and no partial descriptor;
//   - missing capability fields remain typed absent (emitted as
//     "NODATA:missing" in canonical JSON); an unknown architecture parses
//     successfully with whatever typed fields exist.
//
// No llama/ggml/GPU/network dependency. Namespace is isolated from active
// dynamic_arch / model_catalog lanes; results can be adapted into their
// metadata views by the caller.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace gguf_probe {

// ---------------------------------------------------------------------------
// Status / typed reasons
// ---------------------------------------------------------------------------

enum class ProbeStatus : int32_t {
    Ok                    = 0,
    InvalidArgument       = -1,
    BadMagic              = -2,
    ByteOrderNotLittleEndian = -3,
    UnsupportedVersion    = -4,
    Truncated             = -5,
    MalformedMetadata     = -6,
    UnsupportedType       = -7,
    LimitExceeded         = -8,
    FileNotFound          = -9,
    IoError               = -10,
};

// Stable short status name and canonical reason string:
//   Ok                          -> "OK"
//   FileNotFound / IoError      -> "NODATA:<reason-token>"
//   all parser rejections       -> "RED:<reason-token>"
const char * probe_status_name(ProbeStatus status) noexcept;
const char * probe_status_reason(ProbeStatus status) noexcept;

// ---------------------------------------------------------------------------
// Explicit bounds (all defaults are deliberately conservative)
// ---------------------------------------------------------------------------

struct ProbeLimits {
    uint64_t max_metadata_bytes           = 16ULL * 1024ULL * 1024ULL;
    uint64_t max_string_bytes             = 1ULL * 1024ULL * 1024ULL;
    uint64_t max_key_bytes                = 4096ULL;
    uint64_t max_tensor_name_bytes        = 4096ULL;
    uint64_t max_array_elements           = 1000000ULL;
    uint64_t max_array_depth              = 8ULL;
    uint64_t max_kv_count                 = 65536ULL;
    uint64_t max_tensor_count             = 262144ULL;
    uint64_t max_tensor_dims              = 8ULL;
    uint64_t max_tensor_type_code         = 4096ULL;
    uint64_t max_tensor_offset            = (1ULL << 50);
    uint64_t max_dim_value                = (1ULL << 40);
    uint64_t max_stored_array_elements    = 256ULL;
    uint64_t max_stored_value_nodes       = 131072ULL;
    uint64_t max_loop_hints               = 64ULL;
    uint64_t max_probe_bytes              = 16ULL * 1024ULL * 1024ULL; // file probe cap
};

// Hard ceilings enforced even if a caller passes larger values.
constexpr uint64_t kHardMaxArrayDepth       = 32ULL;
constexpr uint64_t kHardMaxMetadataBytes    = 256ULL * 1024ULL * 1024ULL;
constexpr uint64_t kHardMaxArrayElements    = (1ULL << 24);
constexpr uint64_t kHardMaxStoredNodes      = (1ULL << 20);
constexpr uint64_t kHardMaxProbeBytes       = 256ULL * 1024ULL * 1024ULL;

// Returns false and writes "RED:<detail>" to *reason (when non-null) if any
// limit is zero, above its hard ceiling, or inconsistent.
bool validate_probe_limits(const ProbeLimits & limits, std::string * reason = nullptr) noexcept;

// ---------------------------------------------------------------------------
// GGUF metadata types / values
// ---------------------------------------------------------------------------

enum class GgufType : uint32_t {
    UInt8   = 0,
    Int8    = 1,
    UInt16  = 2,
    Int16   = 3,
    UInt32  = 4,
    Int32   = 5,
    Float32 = 6,
    Bool    = 7,
    String  = 8,
    Array   = 9,
    UInt64  = 10,
    Int64   = 11,
    Float64 = 12,
};

const char * gguf_type_name(uint32_t type_code) noexcept;
bool gguf_type_valid(uint32_t type_code) noexcept;

struct GgufValue {
    GgufType type = GgufType::UInt8;

    bool     bool_value  = false;
    uint64_t uint_value  = 0;
    int64_t  int_value   = 0;
    double   float_value = 0.0;
    std::string string_value;

    // Array view. `array_count` is the validated total element count;
    // `array_values` holds a bounded stored prefix (may be shorter).
    uint32_t array_element_type = 0;
    uint64_t array_count = 0;
    std::vector<GgufValue> array_values;

    bool is_integer() const noexcept;
    bool as_u64(uint64_t * out) const noexcept; // unsigned, or non-negative signed
    bool as_i64(int64_t * out) const noexcept;
    bool as_f64(double * out) const noexcept;   // float/double or integer
    bool as_bool(bool * out) const noexcept;
    const std::string * as_string() const noexcept;
};

struct MetadataEntry {
    std::string key;
    GgufValue   value;
};

struct LoopHint {
    std::string key;
    std::string value; // canonical scalar/string rendering
};

// ---------------------------------------------------------------------------
// Generic capability descriptor (all fields optional: absence != zero)
// ---------------------------------------------------------------------------

struct CapabilityDescriptor {
    std::optional<std::string> architecture; // general.architecture
    std::optional<std::string> name;         // general.name

    std::optional<uint64_t> block_count;     // <arch>.block_count / .layer_count
    std::optional<uint64_t> embedding_length;
    std::optional<uint64_t> head_count;
    std::optional<uint64_t> head_count_kv;   // scalar form only
    std::optional<std::vector<uint64_t>> head_count_kv_per_layer; // array form
    std::optional<uint64_t> head_dim_k;
    std::optional<uint64_t> head_dim_v;
    std::optional<uint64_t> context_length;
    std::optional<uint64_t> vocab_size;
    std::optional<uint64_t> sliding_window;

    std::optional<uint64_t> rope_dimension_count;
    std::optional<double>   rope_freq_base;
    std::optional<double>   rope_freq_scale;
    std::optional<std::string> rope_scaling_type;

    std::optional<uint32_t> file_type; // general.file_type
    std::optional<std::string> quantization; // mapped from file_type when known
    std::optional<uint32_t> dominant_tensor_type_code;
    std::optional<std::string> dominant_tensor_type; // known ggml type name
    std::vector<std::pair<uint32_t, uint64_t>> tensor_type_histogram;
    std::optional<uint64_t> tensor_count;
    std::optional<uint64_t> metadata_kv_count;

    // MoE / expert hints
    std::optional<uint64_t> expert_count;
    std::optional<uint64_t> expert_used_count;
    std::optional<bool>     moe;

    // SSM / recurrent hints
    std::optional<uint64_t> ssm_conv_kernel;
    std::optional<uint64_t> ssm_group_count;
    std::optional<uint64_t> ssm_inner_size;
    std::optional<uint64_t> ssm_state_size;
    std::optional<uint64_t> ssm_dt_rank;
    std::optional<bool>     recurrent;

    // Any metadata key containing "loop" (case-insensitive), sorted by key.
    std::vector<LoopHint> loop_hints;
    bool loop_hints_truncated = false;
};

struct ProbeResult {
    ProbeStatus  status = ProbeStatus::InvalidArgument;
    std::string  reason = "RED:invalid-argument";
    std::string  detail;
    uint64_t     bytes_consumed = 0; // bytes inspected through end of tensor info
    uint64_t     file_size_bytes = 0; // set by probe_file (2026-12-22)
    std::string  source_path;        // set by probe_file
    CapabilityDescriptor descriptor;
    std::vector<MetadataEntry> metadata;
};

// Parses a caller-owned buffer. The buffer need only cover header + metadata +
// tensor info; tensor payload bytes are never read.
ProbeResult probe_buffer(const uint8_t * data, size_t size,
                         const ProbeLimits & limits = ProbeLimits{});
ProbeResult probe_buffer(const std::vector<uint8_t> & data,
                         const ProbeLimits & limits = ProbeLimits{});

// Read-only file probe. Reads at most limits.max_probe_bytes from the front of
// the file (never maps or loads tensor payload). FileNotFound / IoError are
// reported as NODATA:*; malformed content as RED:*.
ProbeResult probe_file(const std::string & path,
                       const ProbeLimits & limits = ProbeLimits{});

// ---------------------------------------------------------------
// Hints and canonical output
// -----------------------------------------------------------

// Mapped general.file_type tag (e.g. 15 -> "Q4_K_M"), nullptr if unknown.
const char * quantization_hint_from_file_type(uint32_t file_type) noexcept;

// Mapped ggml tensor type name (e.g. 12 -> "Q4_K"), nullptr if unknown.
const char * tensor_type_hint_name(uint32_t type_code) noexcept;

// Sorted names of optional capability fields that are absent (typed missing).
std::vector<std::string> missing_capability_fields(const CapabilityDescriptor & desc);

// Deterministic canonical JSON (sorted field names; absent optionals emitted as
// the JSON string "NODATA:missing"; finite doubles formatted in classic locale).
std::string descriptor_canonical_json(const CapabilityDescriptor & desc);
std::string result_canonical_json(const ProbeResult & result);

// Self-contained SHA-256 (lowercase hex).
std::string digest_sha256_hex(const void * data, size_t len);
std::string digest_sha256_hex(const std::string & data);
std::string descriptor_sha256(const CapabilityDescriptor & desc);

} // namespace gguf_probe
} // namespace cyber_llama
