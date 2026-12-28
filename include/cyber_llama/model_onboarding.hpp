#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic model onboarding + capability negotiation prototype
// for unseen / new architectures (R254, cyber-llama). C++17, standard library
// only: no llama/ggml/GPU/network/filesystem dependency, no wall clock, no
// randomness. Classical CPU metadata logic only; no throughput or quantum claim.
//
// Pipeline (each stage fail-closed with a typed "NODATA:<reason>" or
// "RED:<reason>" status):
//
//   synthetic GGUF-like descriptor bytes OR structured metadata
//     -> bounded probe / metadata validation (critical fields required)
//     -> plugin lookup / conservative generic-fallback descriptor
//     -> dynamic architecture capability negotiation (loop / hop / KV / flags)
//     -> model adapter / template / tokenizer compatibility
//     -> resource + multi-hop plan feasibility (synthetic byte model)
//     -> canonical JSON onboarding receipt + SHA-256 + known/missing capability
//        and limitation lists
//
// Extension API: `OnboardingRegistry::register_plugin()` registers a new
// architecture plugin (capability/loop/hop/quant/tokenizer/template defaults).
// An unseen architecture with sufficient metadata onboards through the
// conservative generic fallback (no loop/hop capability promised) and can then
// be re-negotiated after a plugin is registered.
//
// Descriptor bytes format (synthetic GGUF-like, little-endian, metadata only):
//   magic "GGUF", u32 version (2 or 3), u64 tensor_count (must be 0),
//   u64 kv_count, then kv_count entries of:
//     string key (u64 len + bytes), u32 type, typed value.
//   Types follow GGUF scalar codes (0..12 including arrays). Unknown keys are
//   validated and discarded; raw payload keys (tokenizer.chat_template,
//   tokenizer.ggml.tokens, general.name) are never stored or emitted.
//
// Receipts contain only validated tokens/counts/booleans (never raw metadata,
// template source, tokenizer vocab or model name), are deterministic canonical
// JSON with a SHA-256 digest, and are verifiable via verify_receipt().
//
// Status: prototype, synthetic tests only (tests/cyber/test_model_onboarding.cpp).
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace cyber_llama {
namespace onboarding {

// ---------------------------------------------------------------------------
// Typed status: OK / NODATA:<reason> / RED:<reason>
// ---------------------------------------------------------------------------

enum class Code : int32_t {
    Ok = 0,

    // Rejections: malformed, unsafe, over-limit or tampered input (RED).
    InvalidArgument = -1,
    InvalidRequest = -2,
    BadMagic = -3,
    UnsupportedVersion = -4,
    Truncated = -5,
    MalformedMetadata = -6,
    UnsupportedType = -7,
    LimitExceeded = -8,
    Overflow = -9,
    InvalidGeometry = -10,
    QuantizationMismatch = -11,
    InvalidPlugin = -12,
    DuplicatePlugin = -13,
    InvalidLoopWindow = -14,
    InvalidBudget = -15,
    InsufficientMemory = -16,
    TamperedReceipt = -17,
    AmbiguousInput = -18,

    // Typed absence: valid input, required data/capability absent (NODATA).
    InsufficientMetadata = -30,
    GenericFallbackDisabled = -31,
    UnsupportedQuantization = -32,
    UnsupportedTokenizer = -33,
    UnsupportedTemplate = -34,
    UnsupportedRopeScaling = -35,
    UnsupportedContext = -36,
    UnsupportedCapability = -37,
    UnsupportedLoop = -38,
    LoopLimitExceeded = -39,
    LoopWindowInsufficient = -40,
    UnsupportedHop = -41,
    HopLimitExceeded = -42,
    HopWindowInsufficient = -43,
    KvPolicyUnsupported = -44,
    StateCommitIncompatible = -45,
    ResourceBudgetUnknown = -46,
    WeightsUnknown = -47,
};

const char * code_name(Code code) noexcept;
// Stable typed reason token: "OK", "NODATA:<reason>" or "RED:<reason>".
// Some pipeline failures append a specific token; callers should compare the
// receipt reason with the same NODATA:/RED: prefix class.
const char * code_reason(Code code) noexcept;
bool code_is_red(Code code) noexcept;
bool code_is_nodata(Code code) noexcept;

// ---------------------------------------------------------------------------
// Geometry / policy primitives
// ---------------------------------------------------------------------------

struct LayerRange {
    uint32_t begin = 0;
    uint32_t end = 0;

    uint32_t length() const noexcept { return end > begin ? end - begin : 0u; }
    bool empty() const noexcept { return begin >= end; }
};

enum class KvSharing : uint8_t {
    Unknown = 0,
    Shared = 1,   // loop/hop passes reuse KV rows (ratio ~ 1.0)
    Separate = 2, // separate rows per pass (conservative: rejected >1 loop/hop)
    Hybrid = 3,
};

const char * kv_sharing_name(KvSharing sharing) noexcept;
KvSharing kv_sharing_from_name(const std::string & name) noexcept;

constexpr uint32_t kMaxLoops = 8u;
constexpr uint32_t kMaxHops = 8u;
constexpr uint32_t kMaxLayers = 1024u;
constexpr uint32_t kMaxHeads = 512u;
constexpr uint32_t kMaxEmbd = 1048576u;
constexpr uint32_t kMaxContext = 16777216u;
constexpr uint32_t kMaxVocab = 16777216u;
constexpr uint32_t kMaxExperts = 4096u;
constexpr double kMaxKvLoopRatio = 1.25;

struct OnboardingLimits {
    uint64_t max_descriptor_bytes = 1ULL << 20; // 1 MiB synthetic metadata cap
    uint32_t max_kv_entries = 4096u;
    uint32_t max_key_bytes = 256u;
    uint32_t max_string_bytes = 4096u;      // recognized short string fields
    uint32_t max_long_string_bytes = 262144u; // skipped raw string values
    uint32_t max_array_elements = 65536u;
    uint32_t max_array_depth = 4u;
    uint32_t max_loop_windows = 16u;
    uint32_t max_arch_token_bytes = 64u;
};

// Returns false and writes "RED:<detail>" when any limit is zero, above a hard
// ceiling, or inconsistent.
bool validate_limits(const OnboardingLimits & limits,
                     std::string * reason = nullptr) noexcept;

// ---------------------------------------------------------------------------
// Structured metadata input (all optional fields distinguish absent vs zero)
// ---------------------------------------------------------------------------

struct ModelMetadata {
    // Identity. `model_name` is informational and never copied to receipts.
    std::string architecture;
    std::string model_name;

    // Critical geometry + quantization + tokenizer hint.
    std::optional<uint32_t> n_layers;
    std::optional<uint32_t> n_embd;
    std::optional<uint32_t> n_heads;
    std::optional<uint32_t> n_kv_heads;
    std::optional<uint32_t> head_dim; // optional; must equal n_embd / n_heads
    std::optional<uint32_t> context_length;
    std::optional<uint32_t> vocab_size;
    std::optional<int32_t> file_type;
    std::string quantization; // explicit tag, e.g. "Q4_K_M" (empty => use file_type)
    std::string tokenizer_type; // spm | bpe | gpt2 | wordpiece | byte

    // RoPE / attention hints.
    std::optional<uint32_t> rope_dim;
    std::optional<double> rope_freq_base;
    std::string rope_scaling; // "", none | linear | yarn | dynamic
    std::optional<uint32_t> sliding_window;

    // SSM / recurrent / MoE / hybrid hints.
    bool is_ssm = false;
    bool is_recurrent = false;
    bool is_hybrid = false;
    bool is_moe = false;
    std::optional<uint32_t> n_experts;
    std::optional<uint32_t> n_experts_used;
    std::optional<uint32_t> ssm_state_size;
    std::optional<uint32_t> ssm_conv_kernel;
    std::optional<uint32_t> ssm_inner_size;
    std::optional<uint32_t> ssm_group_count;

    // Advisory loop / hop / KV hints. Hints never grant capability on their own;
    // an architecture plugin must negotiate loop/hop support.
    bool loop_hint = false;
    bool hop_hint = false;
    std::vector<LayerRange> loop_windows;
    std::string kv_sharing_hint; // "" | unknown | shared | separate | hybrid

    // Template / adapter capability hints.
    std::string template_family; // "" => generic fallback
    bool byte_fallback = false;
    bool supports_tools = false;
    bool supports_reasoning = false;
    bool supports_multimodal = false;
};

// ---------------------------------------------------------------------------
// Architecture plugin + registry (extension API)
// ---------------------------------------------------------------------------

struct ArchPlugin {
    std::string arch_name; // canonical lowercase token, e.g. "acme-newwave"
    std::vector<std::string> aliases;

    bool loop_supported = false;
    uint32_t max_loops = 1u; // 1..kMaxLoops
    bool hop_supported = false;
    uint32_t max_hops = 1u;  // 1..kMaxHops
    KvSharing kv_sharing = KvSharing::Unknown;
    bool final_pass_state_commit = false;

    // Default loopable core window, basis points over n_layers [0,10000].
    uint32_t loop_begin_bp = 2500u;
    uint32_t loop_end_bp = 7500u;

    // Empty lists mean the registry's standard supported sets.
    std::vector<std::string> supported_quantizations; // uppercase tags
    std::vector<std::string> supported_tokenizers;    // lowercase tokens
    std::vector<std::string> supported_templates;     // lowercase families

    bool supports_tools = false;
    bool supports_reasoning = false;
};

bool validate_plugin(const ArchPlugin & plugin,
                     std::string * reason = nullptr) noexcept;

class OnboardingRegistry {
public:
    // Includes the built-in known-architecture profiles unless false.
    explicit OnboardingRegistry(bool include_builtins = true);

    // Immutable process-wide builtin table.
    static const OnboardingRegistry & builtin();

    // Registration extension API. Rejects invalid plugins and duplicate
    // names/aliases with "RED:..." reason tokens.
    bool register_plugin(const ArchPlugin & plugin,
                         std::string * reason = nullptr);

    bool has_plugin(const std::string & arch) const;
    const ArchPlugin * find_plugin(const std::string & arch) const;
    bool is_builtin(const std::string & arch) const;
    std::vector<std::string> list_architectures() const;

private:
    std::map<std::string, ArchPlugin> plugins_;
    std::map<std::string, std::string> alias_to_name_;
    std::map<std::string, bool> builtin_;
};

// ---------------------------------------------------------------------------
// Request / options / budget
// ---------------------------------------------------------------------------

struct CapabilityRequest {
    // 0 => use the model's full context_length. A positive value above the
    // model maximum fails closed with NODATA:unsupported-context.
    uint32_t required_context = 0;
    uint32_t requested_loops = 1u; // 1..kMaxLoops
    uint32_t requested_hops = 1u;  // 1..kMaxHops

    // Empty => model's own quantization.
    std::string required_quantization;

    bool require_kv_shared = false;
    bool require_tools = false;
    bool require_reasoning = false;
};

// Synthetic resource budget. known=false or weights_known=false is typed
// absence when a resource plan is required; never treated as zero/fit.
struct ResourceBudget {
    bool known = false;
    uint64_t vram_free_bytes = 0;
    uint64_t vram_total_bytes = 0;
    bool weights_known = false;
    uint64_t weights_bytes = 0;
    uint64_t reserved_other_bytes = 0;
    uint32_t kv_element_bits = 16u; // 4, 8, 16 or 32
};

struct OnboardOptions {
    bool require_resource_plan = true;
    bool allow_generic_fallback = true;
    OnboardingLimits limits;
};

struct OnboardInput {
    enum class Source : int32_t {
        Structured = 0,
        DescriptorBytes = 1,
    };

    Source source = Source::Structured;
    ModelMetadata metadata;
    std::vector<uint8_t> descriptor_bytes;
};

// ---------------------------------------------------------------------------
// Receipt
// ---------------------------------------------------------------------------

struct OnboardReceipt {
    Code code = Code::InvalidArgument;
    std::string reason = "RED:invalid-argument";
    bool ok() const noexcept { return code == Code::Ok; }
    std::string stage = "input";

    // Identity / architecture resolution.
    std::string architecture;
    std::string resolved_arch; // matched plugin arch name or "generic-fallback"
    bool known_arch = false;
    bool custom_plugin = false;
    bool generic_fallback = false;
    bool metadata_validated = false;

    // Validated model facts.
    uint32_t n_layers = 0;
    uint32_t n_embd = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t context_length = 0;
    uint32_t vocab_size = 0;
    std::string quantization;
    std::string rope_scaling;
    bool is_ssm = false;
    bool is_recurrent = false;
    bool is_hybrid = false;
    bool is_moe = false;
    uint32_t n_experts = 0;
    uint32_t n_experts_used = 0;
    std::string kv_sharing = "unknown";

    // Negotiated capabilities.
    bool loop_supported = false;
    uint32_t max_loops = 1;
    uint32_t effective_loops = 1;
    bool hop_supported = false;
    uint32_t max_hops = 1;
    uint32_t effective_hops = 1;
    uint32_t loopable_layers = 0;
    uint32_t loop_begin = 0;
    uint32_t loop_end = 0;
    uint32_t effective_context = 0;
    bool tools_supported = false;
    bool reasoning_supported = false;
    bool multimodal_supported = false;

    // Adapter / template / tokenizer compatibility.
    bool compatibility_checked = false;
    bool tokenizer_compatible = false;
    std::string tokenizer_type;
    bool template_compatible = false;
    bool template_fallback = false;
    std::string template_family;

    // Resource / hop feasibility (synthetic byte model, not a measurement).
    bool resource_checked = false;
    bool resource_feasible = false;
    uint64_t vram_free_bytes = 0;
    uint64_t weights_bytes = 0;
    uint64_t kv_per_token_bytes = 0;
    uint64_t kv_required_bytes = 0;
    uint64_t total_required_bytes = 0;
    bool hop_feasible = false;
    uint32_t hop_kv_ratio_permille = 1000;

    // Sorted, unique capability / limitation tokens.
    std::vector<std::string> known_capabilities;
    std::vector<std::string> missing_capabilities;
    std::vector<std::string> limitations;

    // Deterministic canonical JSON and self-contained SHA-256 (lowercase hex).
    std::string canonical_json;
    std::string sha256;
};

// ---------------------------------------------------------------------------
// Byte descriptor probe
// ---------------------------------------------------------------------------

struct ParseResult {
    Code code = Code::Ok;
    std::string reason = "OK";
    ModelMetadata metadata;
    uint32_t kv_entries = 0;
};

ParseResult parse_descriptor_bytes(const uint8_t * data, size_t size,
                                   const OnboardingLimits & limits = {});
ParseResult parse_descriptor_bytes(const std::vector<uint8_t> & data,
                                   const OnboardingLimits & limits = {});

// ---------------------------------------------------------------------------
// Pipeline entry points
// ---------------------------------------------------------------------------

OnboardReceipt onboard(const OnboardInput & input,
                       const CapabilityRequest & request = {},
                       const ResourceBudget & budget = {},
                       const OnboardingRegistry & registry =
                               OnboardingRegistry::builtin(),
                       const OnboardOptions & options = {});

OnboardReceipt onboard_metadata(const ModelMetadata & metadata,
                                const CapabilityRequest & request = {},
                                const ResourceBudget & budget = {},
                                const OnboardingRegistry & registry =
                                        OnboardingRegistry::builtin(),
                                const OnboardOptions & options = {});

OnboardReceipt onboard_bytes(const std::vector<uint8_t> & bytes,
                             const CapabilityRequest & request = {},
                             const ResourceBudget & budget = {},
                             const OnboardingRegistry & registry =
                                     OnboardingRegistry::builtin(),
                             const OnboardOptions & options = {},
                             const OnboardingLimits & limits = {});

// ---------------------------------------------------------------------------
// Determinism / tamper verification
// ---------------------------------------------------------------------------

std::string canonical_json_for(const OnboardReceipt & receipt);
bool verify_receipt(const OnboardReceipt & receipt,
                    std::string * reason = nullptr);
std::string sha256_hex(const std::string & data);
std::string sha256_hex(const void * data, size_t len);

} // namespace onboarding
} // namespace cyber_llama
