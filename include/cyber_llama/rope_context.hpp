#pragma once

// -----------------------------------------------------------------------------
// Deterministic RoPE / context-length policy for dynamic models (cyber-llama).
//
// Clean-room C++17 prototype. Dependencies: the C++17 standard library only
// (no llama/ggml/GPU/network, no Vulkan). Scope:
//   - RopeDescriptor: rotary dimension count, frequency base (theta), scaling
//     policy (none / linear / NTK-aware / YaRN-style piecewise), pair layout
//     (half-split rotate_half vs adjacent pairs), ImRoPE and sliding-window
//     flags, native training context length.
//   - CatalogRopeFields + descriptor_from_catalog(): typed mapping from the
//     model-catalog / GGUF metadata surface (every field optional, so absence
//     is distinguishable from zero).
//   - Base and scaled inverse frequencies, per-position cos/sin, and full
//     cos/sin tables for positions within or beyond the native context, with
//     finite guards and an explicit context policy.
//   - Context budget / admissible n_ctx (scaling cap and KV-byte cap).
//   - Extrapolation diagnostics: wrapped phase error and relative position
//     bound against the matched native-RoPE control.
//   - Sliding-window attention boundaries (per-layer SWA on/off).
//   - Deterministic canonical JSON, self-contained SHA-256 digest, receipt,
//     and tamper verification.
//   - Matched control: native RoPE (scaling disabled) of the same descriptor.
//
// Evidence discipline: unobserved metadata is typed absence, never a guess.
// Failures are typed "NODATA:<reason>" (missing/unsupported) or
// "RED:<reason>" (invalid, non-finite, over-context, tampered). This is
// classical CPU arithmetic on doubles: no quantum mechanism is used and no
// quantum speedup is claimed or implied.
//
// Limitations (deliberate, clean-room scope):
//   - Multi-dimensional MRoPE section indices are not modelled (mrope is
//     rejected as unsupported); ImRoPE is modelled as an interleaved pair
//     layout flag only.
//   - NTK scaling is the static declared-factor form, not the runtime
//     sequence-length-dependent "dynamic NTK" sweep.
//   - YaRN mscale is applied to cos/sin (as in the published recipe), so
//     cos^2 + sin^2 == mscale^2, not 1, when mscale != 1.
//   - cos/sin come from the platform libm: bit-identical results are
//     guaranteed on one platform/toolchain, not across libm implementations.
// -----------------------------------------------------------------------------

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cyber_llama {
namespace rope {

// Hard resource bounds (prototype safety limits, not model facts).
constexpr uint32_t kMaxRopeDim       = 4096u;
constexpr uint32_t kMaxContextTokens = 1u << 20;
constexpr double   kMaxFreqBase      = 1e9;
constexpr double   kMaxScalingFactor = 1e6;

// ---------------------------------------------------------------------------
// Typed status
// ---------------------------------------------------------------------------

enum class RopeStatus : int32_t {
    Ok                    = 0,
    InvalidArgument       = -1,
    InvalidRopeDim        = -2,
    InvalidFreqBase       = -3,
    InvalidScaling        = -4,
    NonFinite             = -5,
    PositionOutOfBounds   = -6,
    UnsupportedScaling    = -7,
    MissingField          = -8,
    OverContext           = -9,
    ExtrapolationExceeded = -10,
    EmptyTable            = -11,
    Tampered              = -12,
    InsufficientKvBudget  = -13,
    UnsupportedRopeType   = -14,
    RopeDisabled          = -15,
};

const char * rope_status_name(RopeStatus status) noexcept;
// "OK", "NODATA:<reason>" or "RED:<reason>".
const char * rope_status_reason(RopeStatus status) noexcept;
bool rope_status_is_ok(RopeStatus status) noexcept;
// True when the reason is typed absence or a hard failure (never "OK").
bool rope_status_fail_closed(RopeStatus status) noexcept;

// ---------------------------------------------------------------------------
// Policy enums
// ---------------------------------------------------------------------------

enum class RopeScalingKind : uint8_t {
    None   = 0,
    Linear = 1, // position interpolation: inv_freq / factor
    Ntk    = 2, // NTK-aware: base' = base * factor^(d/(d-2))
    Yarn   = 3, // YaRN-style piecewise interpolation/extrapolation + mscale
};
const char * rope_scaling_kind_name(RopeScalingKind kind) noexcept;

// How the half-dimension frequencies are paired with the rotary vector.
enum class RopeLayout : uint8_t {
    HalfSplit = 0, // rotate_half / GPT-NeoX: (x[i], x[i + d/2])
    Adjacent  = 1, // GPT-J / "normal": (x[2i], x[2i+1])
};
const char * rope_layout_name(RopeLayout layout) noexcept;

// What to do when a request exceeds the context the descriptor declares.
enum class ContextPolicy : uint8_t {
    Reject             = 0, // typed failure (RED:over-context / RED:extrapolation-exceeded)
    ClampToNative      = 1, // clamp to the native context length
    AllowExtrapolation = 2, // compute anyway up to the hard bound
};
const char * context_policy_name(ContextPolicy policy) noexcept;

// ---------------------------------------------------------------------------
// Descriptor
// ---------------------------------------------------------------------------

struct RopeScaling {
    RopeScalingKind kind = RopeScalingKind::None;
    double factor = 1.0;                // declared context extension factor (> 0)
    double original_max_position = 0.0; // 0 => use RopeDescriptor::n_ctx_train
    double beta_fast = 32.0;            // YaRN correction low/high boundaries
    double beta_slow = 1.0;
    double extrapolation_factor = 1.0;  // YaRN ext_factor in [0, 1]
    double attn_factor = 0.0;           // YaRN mscale override; 0 => auto
};

struct RopeDescriptor {
    uint32_t rope_dim = 0;   // rotated dimensions, even, in [2, kMaxRopeDim]
    double   freq_base = 0.0; // theta (> 1)
    RopeScaling scaling;
    RopeLayout  layout = RopeLayout::HalfSplit;
    bool        imrope = false;      // ImRoPE flag; requires Adjacent layout
    bool        sliding_window = false;
    uint32_t    sliding_window_size = 0;
    uint32_t    n_ctx_train = 0;     // native context; 0 => unobserved
    uint32_t    head_dim = 0;        // 0 => unknown; rope_dim must be <= head_dim
};

// Flattened model-catalog / GGUF metadata view. All fields optional: absence
// is typed absence, never a zero.
struct CatalogRopeFields {
    std::optional<uint32_t>    n_ctx;          // <arch>.context_length
    std::optional<std::string> rope_type;      // none|norm|neox|mrope|imrope|unknown
    std::optional<double>      rope_freq_base; // <arch>.rope.freq_base
    std::optional<uint32_t>    rope_dim;       // <arch>.rope.dimension_count
    std::optional<std::string> rope_scaling;   // none|linear[:..]|ntk|dynamic|yarn[:..]
    std::optional<uint32_t>    swa_window;     // <arch>.attention.sliding_window
    std::optional<std::string> swa_pattern;    // per-layer 'T'/'F'
    std::optional<uint32_t>    head_dim;       // <arch>.attention.key_length
};

// Parses a scaling tag: "none"|"" -> None, "linear[:<params>]" -> Linear,
// "ntk"|"dynamic" -> Ntk, "yarn[:<params>]" -> Yarn. Parameters after ':' are
// either a bare factor ("yarn:4") or comma-separated key=value pairs with keys
// factor, original_max_position, beta_fast, beta_slow, extrapolation_factor,
// attn_factor. Unknown tags -> UnsupportedScaling (NODATA); malformed numbers
// or non-positive factors -> InvalidScaling (RED).
RopeStatus parse_scaling_tag(const std::string & tag, RopeScaling * out,
                             std::string * reason = nullptr);

// Maps catalog fields onto a descriptor. Missing rope type/dim/base are typed
// NODATA; rope_type "none" is NODATA:rope-disabled; "mrope" is
// NODATA:unsupported-rope-type. rope_dim falls back to head_dim when absent.
RopeStatus descriptor_from_catalog(const CatalogRopeFields & fields,
                                   RopeDescriptor * out,
                                   std::string * reason = nullptr);

// Per-layer SWA switch from a pattern such as "TFTF". nullopt when the pattern
// is empty, too short, or contains an unknown character.
std::optional<bool> swa_layer_enabled(const std::string & pattern,
                                      uint32_t layer) noexcept;

// ---------------------------------------------------------------------------
// Frequencies and cos/sin
// ---------------------------------------------------------------------------

RopeStatus validate_rope_descriptor(const RopeDescriptor & d,
                                    std::string * reason = nullptr);

// base^(-2i/d) for i in [0, d/2).
RopeStatus rope_base_inv_freq(const RopeDescriptor & d,
                             std::vector<double> * out,
                             std::string * reason = nullptr);

// Scaling policy applied to the base frequencies.
RopeStatus rope_scaled_inv_freq(const RopeDescriptor & d,
                               std::vector<double> * out,
                               std::string * reason = nullptr);

// YaRN helpers, exposed for tests and diagnostics.
double rope_yarn_ramp(double low, double high, uint32_t pair_index) noexcept;
double rope_yarn_mscale(const RopeScaling & scaling) noexcept;

// cos/sin for one position (vectors of length d/2), already scaled by mscale.
RopeStatus rope_cos_sin_at(const RopeDescriptor & d, uint32_t position,
                          std::vector<double> * cos_out,
                          std::vector<double> * sin_out,
                          std::string * reason = nullptr);

// Rotary element indices for a frequency pair. Out of range -> (0, 0).
void rope_pair_indices(const RopeDescriptor & d, uint32_t pair_index,
                       uint32_t * i0, uint32_t * i1) noexcept;

// Matched control: same geometry/flags/base with scaling disabled.
RopeDescriptor native_rope_control(const RopeDescriptor & d) noexcept;

// ---------------------------------------------------------------------------
// Table, digest and receipt
// ---------------------------------------------------------------------------

struct RopeTable {
    uint32_t rope_dim = 0;
    uint32_t half_dim = 0;
    uint32_t n_positions = 0;
    double   freq_base = 0.0;
    double   mscale = 1.0;
    RopeLayout layout = RopeLayout::HalfSplit;
    bool     imrope = false;
    bool     sliding_window = false;
    uint32_t swa_window = 0;
    uint32_t n_ctx_train = 0;
    bool     beyond_native = false;
    std::string policy_note; // "OK" | "OK:extrapolated" | "OK:clamped" | "NODATA:..."

    std::vector<double> inv_freq;        // half_dim scaled frequencies
    std::vector<double> native_inv_freq; // half_dim base frequencies
    std::vector<double> cos;            // n_positions * half_dim, row-major
    std::vector<double> sin;            // n_positions * half_dim, row-major

    std::string canonical_json;
    std::string sha256; // SHA-256 of canonical_json (lowercase hex)
};

// Builds a table for positions [0, n_positions). The context policy decides
// what happens beyond the declared range; with ClampToNative the produced
// table can be shorter than requested.
RopeStatus build_rope_table(const RopeDescriptor & d, uint32_t n_positions,
                            RopeTable * out,
                            ContextPolicy policy = ContextPolicy::Reject,
                            std::string * reason = nullptr);

std::string rope_sha256_hex(const std::string & data);
std::string rope_table_canonical_json(const RopeTable & table);
std::string rope_table_sha256(const RopeTable & table);

// Full structural + finite + magnitude + digest check (tamper detection).
bool verify_rope_table(const RopeTable & table);

struct RopeReceipt {
    std::string schema;
    std::string status;
    uint32_t    n_positions = 0;
    uint32_t    half_dim = 0;
    std::string table_sha256;
    std::string canonical_json;
    std::string sha256;
};

RopeReceipt rope_receipt(const RopeTable & table);
std::string rope_receipt_canonical_json(const RopeReceipt & receipt);
bool verify_rope_receipt(const RopeReceipt & receipt);

// ---------------------------------------------------------------------------
// Context budget
// ---------------------------------------------------------------------------

struct KvGeometry {
    uint32_t n_layers = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t element_bytes = 2;
};

struct ContextBudgetRequest {
    RopeDescriptor descriptor;
    uint32_t n_ctx_requested = 0;
    ContextPolicy policy = ContextPolicy::Reject;
    KvGeometry kv;                // any zero field => geometry unknown
    uint64_t kv_budget_bytes = 0;  // 0 => unlimited
};

struct ContextBudget {
    RopeStatus status = RopeStatus::InvalidArgument;
    std::string reason = "NODATA:invalid-argument";
    std::string kv_note = "NODATA:kv-geometry-incomplete";
    uint32_t n_ctx_native = 0;
    uint32_t n_ctx_requested = 0;
    uint32_t n_ctx_admissible = 0;
    uint32_t max_ctx_by_scaling = 0; // 0 => unknown
    uint32_t max_ctx_by_kv = 0;      // 0 => not limited / unknown
    bool     over_native = false;
    bool     extrapolated = false;
    bool     clamped = false;
    bool     kv_budget_limited = false;
    uint64_t kv_bytes_per_token = 0;
    uint64_t kv_bytes_used = 0;
};

ContextBudget compute_context_budget(const ContextBudgetRequest & request);

// ---------------------------------------------------------------------------
// Extrapolation diagnostics
// ---------------------------------------------------------------------------

struct ExtrapolationDiagnostics {
    RopeStatus status = RopeStatus::InvalidArgument;
    std::string reason = "NODATA:invalid-argument";
    uint32_t n_ctx = 0;
    uint32_t n_ctx_native = 0;
    uint32_t worst_pair = 0;
    double   native_inv_freq_worst = 0.0;
    double   scaled_inv_freq_worst = 0.0;
    double   relative_position_bound = 0.0; // max native/scaled frequency ratio
    double   phase_error_rad = 0.0;         // max wrapped phase error at n_ctx-1
    double   phase_error_ratio = 0.0;       // phase_error_rad / pi
    double   declared_factor = 1.0;
    bool     within_native = false;
    bool     within_declared_range = false;
    bool     admissible = false;
};

RopeStatus diagnose_extrapolation(const RopeDescriptor & d, uint32_t n_ctx,
                                  ExtrapolationDiagnostics * out);

// ---------------------------------------------------------------------------
// Sliding-window attention boundaries
// ---------------------------------------------------------------------------

struct AttentionWindow {
    bool     valid = true;
    uint32_t query_position = 0;
    uint32_t n_available_keys = 0; // keys [0, n_available_keys)
    uint32_t window = 0;          // 0 => full causal attention
    uint32_t first_key = 0;
    uint32_t last_key = 0;
    uint32_t count = 0;
};

// Causal window for a query: full when the descriptor has no SWA or the layer
// is not an SWA layer; otherwise the last `sliding_window_size` keys.
AttentionWindow compute_attention_window(const RopeDescriptor & d,
                                         uint32_t query_position,
                                         uint32_t n_available_keys,
                                         bool layer_is_swa) noexcept;

} // namespace rope
} // namespace cyber_llama
