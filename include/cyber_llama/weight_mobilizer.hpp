#pragma once

// -----------------------------------------------------------------------------
// weight_mobilizer.hpp - deterministic full-weight mobilization / intervention
// planner prototype (Plan 42 "full-weight mobilization"; clean-room C++17).
//
// CLAIM BOUNDARY (read this first):
//   * Classical CPU planner only. There is NO quantum computation, NO quantum
//     speedup and NO quantum-inspired kernel here: every step is deterministic
//     integer/string bookkeeping over tensor METADATA descriptors.
//   * This module never opens, reads, maps, mutates, quantizes, packs, trains on
//     or exports tensor payloads, model files, prompts, datasets, credentials or
//     any other user data. It plans against caller-supplied descriptors and
//     returns a plan/receipt. There is no file, network, environment or secret
//     access anywhere in this translation unit.
//   * A plan is a validated INTENTION, not a capability. Applying a plan belongs
//     to the llama-model / llama-context / beyond_ar wiring seams and must be
//     exercised there, with a receipt, before any capability is claimed.
//   * Rights default-deny: embeddings, output head and normalization tensors are
//     prohibited intervention sites unless the caller explicitly allows them.
//
// Planner contract:
//   1. Validate the model descriptor (unique named tensors, known dtype/role,
//      non-zero geometry, quant block alignment, architecture invariants).
//   2. Validate resource constraints (non-zero memory envelope, usable VRAM
//      fraction in (0, 1000] permille, dtype allow-list).
//   3. Validate intervention intents (bounded strength, adapter rank, supported
//      quantization targets, KV element width, bridge endpoints).
//   4. Resolve each intent to a deterministic layer/site window of tensors,
//      enforcing role/site compatibility, forbidden-site policy and per-tensor
//      shape compatibility (adapter rank <= min(rows, cols), quant block
//      alignment, embedding/output vocab geometry, norm width, ...).
//
// Role granularity: TensorDescriptor carries the coarse role
// (attention/ffn/norm/embedding/output/router) plus an optional finer
// Projection tag. A site selects tensors of its role inside the layer window;
// when the descriptor supplies a projection tag it must match the site, while
// Projection::Any keeps the coarse whole-role window. The planner never guesses
// a projection from tensor names.
//   5. Estimate a conservative memory envelope (weight bytes at effective bits,
//      intervention workspace, one-token KV) and fail closed if any budget is
//      unknown or exceeded.
//   6. Emit a canonical JSON plan, a SHA-256 digest, and a receipt. Refusals are
//      typed: "NODATA:<reason>" for insufficient metadata and "RED:<reason>" for
//      invalid/mismatched/unsupported/tampered input.
//
// Dependencies: C++17 standard library only (no llama/ggml headers). Nothing is
// exported through cyber_llama_ext.h and the locked ABI is untouched.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace mobilize {

// Bounded input sizes (fail closed above these).
constexpr uint32_t kMaxNameBytes  = 256;
constexpr uint32_t kMaxLayers     = 1024;
constexpr uint32_t kMaxRank       = 64;
constexpr double   kMaxStrength   = 8.0;

// Fail-closed status. Negative values are errors; Ok is 0. Every refusal maps
// to a stable "NODATA:<reason>" or "RED:<reason>" token for telemetry.
enum class MobilizeStatus : int32_t {
    Ok                      = 0,
    InvalidArgument         = -1, // bad intent/constraint field, out-of-range span
    InvalidDescriptor       = -2, // architecture/descriptor inconsistency
    DuplicateTensor         = -3, // tensor name appears twice
    ShapeMismatch           = -4, // declared geometry incompatible with intent
    UnsupportedDtype        = -5, // unknown dtype or dtype outside allow-list
    UnsupportedQuantization = -6, // unsupported/ineffective quantization target
    ForbiddenSite           = -7, // embedding/output/norm without explicit allow
    BudgetExceeded          = -8, // memory envelope or active-site cap exceeded
    MetadataInsufficient    = -9, // typed NODATA: cannot decide without metadata
    UnsupportedArchitecture = -10, // e.g. router site on a dense model
    TamperDetected          = -11, // receipt/plan digest mismatch
};

// "OK", "NODATA:<token>" or "RED:<token>".
const char * mobilize_status_reason(MobilizeStatus status) noexcept;
// Bare lowercase token ("ok", "shape-mismatch", ...).
const char * mobilize_status_token(MobilizeStatus status) noexcept;

// One-line, test-checkable claim boundary (classical, metadata-only).
const char * weight_mobilizer_boundary_notice() noexcept;

enum class TensorRole : int32_t {
    Attention = 0,
    Ffn       = 1,
    Norm      = 2,
    Embedding = 3,
    Output    = 4,
    Router    = 5,
    Unknown   = 6,
};

enum class TensorDType : int32_t {
    F32     = 0,
    F16     = 1,
    BF16    = 2,
    Q8_0    = 3,
    Q4_0    = 4,
    Q4_K    = 5,
    Q6_K    = 6,
    IQ2_XXS = 7,
    Unknown = 8,
};

// Optional finer projection tag. Any keeps the coarse role-window behaviour.
enum class Projection : int32_t {
    Any  = 0,
    Q    = 1,
    K    = 2,
    V    = 3,
    O    = 4,
    Gate = 5,
    Up   = 6,
    Down = 7,
};

// Architecture family of the descriptor (metadata declaration only).
enum class ArchKind : int32_t {
    Dense       = 0,
    Moe         = 1,
    HybridQuant = 2,
};

// Intervention site. Attention/Ffn/Router/Embedding/Output/Norm map to tensor
// roles; KvCache is a plan-level budget window (no tensor is touched).
enum class SiteKind : int32_t {
    AttentionQ = 0,
    AttentionK = 1,
    AttentionV = 2,
    AttentionO = 3,
    FfnGate    = 4,
    FfnUp      = 5,
    FfnDown    = 6,
    Router     = 7,
    Embedding  = 8,
    Output     = 9,
    Norm       = 10,
    KvCache    = 11,
};

// Intervention intent kind.
enum class IntentKind : int32_t {
    Steering           = 0, // additive activation steering vector
    Adapter            = 1, // low-rank adapter hook
    DoLa               = 2, // dynamic early-exit / layer contrast offset
    Cad                = 3, // contrastive activation decoding coefficients
    Cfg                = 4, // classifier-free guidance coefficients
    EmbeddingBridge    = 5, // embedding-space alignment pair
    KvPolicy           = 6, // KV element width / per-token budget policy
    QuantizationBudget = 7, // per-tensor quantization target width
};

const char * tensor_role_name(TensorRole role) noexcept;
const char * tensor_dtype_name(TensorDType dtype) noexcept;
const char * projection_name(Projection projection) noexcept;
const char * arch_kind_name(ArchKind kind) noexcept;
const char * site_kind_name(SiteKind site) noexcept;
const char * intent_kind_name(IntentKind kind) noexcept;

// Conservative effective bits per element, including block-scale overhead for
// quantized formats (upper bound, used for memory estimation only). 0 for
// Unknown.
uint32_t tensor_dtype_effective_bits(TensorDType dtype) noexcept;
// Quant block size along the column dimension; 0 for non-quantized formats.
uint32_t tensor_dtype_block_elems(TensorDType dtype) noexcept;
bool tensor_dtype_is_quantized(TensorDType dtype) noexcept;

// Metadata-only tensor descriptor. No pointer, no payload, no file path.
// layer is the owning decoder layer in [0, n_layers); final norm/output use
// n_layers-1. projection is an optional finer tag (Any = whole role window).
struct TensorDescriptor {
    std::string name;
    uint32_t    layer        = 0;
    uint32_t    rows         = 0;
    uint32_t    cols         = 0;
    TensorDType dtype        = TensorDType::Unknown;
    TensorRole  role         = TensorRole::Unknown;
    Projection  projection   = Projection::Any;
    bool        is_moe_expert = false;
};

// Metadata-only model descriptor.
struct ModelDescriptor {
    std::string name;
    ArchKind    kind       = ArchKind::Dense;
    uint32_t    n_layers   = 0;
    uint32_t    d_model    = 0;
    uint32_t    vocab_size = 0; // required only when embedding/output tensors exist
    std::vector<TensorDescriptor> tensors;
};

// Memory / policy envelope. max_* == 0 is typed NODATA (unknown budget), never
// "unlimited". vram_usable_permille is an integer fraction in (0, 1000].
struct ResourceConstraints {
    uint64_t max_total_bytes      = 0;
    uint64_t max_host_bytes       = 0;
    uint64_t max_vram_bytes       = 0;
    uint64_t reserve_bytes        = 0;
    uint32_t vram_usable_permille = 1000;
    uint32_t max_active_sites     = 0; // 0 => no explicit cap
    bool     allow_embedding_sites = false;
    bool     allow_output_sites   = false;
    bool     allow_norm_sites     = false;
    std::vector<TensorDType> allowed_dtypes; // empty => all supported dtypes
};

// One intervention request. layer_first/layer_last are inclusive.
struct InterventionIntent {
    IntentKind  kind        = IntentKind::Steering;
    std::string name;
    uint32_t    layer_first = 0;
    uint32_t    layer_last  = 0;
    SiteKind    site        = SiteKind::AttentionO;
    double      strength    = 0.0; // finite, |strength| <= 8
    uint32_t    rank        = 0;   // Adapter: [1, 64]
    uint32_t    target_bits = 0;   // QuantizationBudget: {4, 8, 16}
    uint32_t    kv_bits     = 0;   // KvPolicy: {4, 8, 16, 32}
    bool        requires_grad = false;
    std::string bridge_source; // EmbeddingBridge endpoint tensor names
    std::string bridge_target;
};

// Resolved deterministic window for one intent.
struct SiteWindow {
    uint32_t                intent_index = 0;
    IntentKind              intent       = IntentKind::Steering;
    std::string             intent_name;
    SiteKind                site         = SiteKind::AttentionO;
    uint32_t                layer_first  = 0;
    uint32_t                layer_last   = 0;
    std::vector<std::string> tensor_names; // sorted; empty for KvCache
    uint64_t                estimated_bytes = 0;
};

// Validated mobilization plan. On refusal, windows and cost fields are cleared
// but model/arch/policy fields are retained so the refusal is attributable.
struct MobilizationPlan {
    MobilizeStatus status = MobilizeStatus::Ok;
    std::string    reason = "OK";
    std::string    model;
    ArchKind       arch   = ArchKind::Dense;
    uint32_t       n_layers = 0;
    uint32_t       d_model  = 0;

    std::vector<SiteWindow>  windows;
    std::vector<std::string> prohibited_sites; // sorted, e.g. "embedding"
    std::vector<std::string> allowed_overrides; // sorted, e.g. "embedding:explicit"

    uint32_t targeted_tensors   = 0; // distinct tensor names across windows
    uint32_t quantized_tensors  = 0;

    uint64_t weight_bytes         = 0; // descriptor table at effective bits
    uint64_t intervention_bytes   = 0; // steering/adapter/DoLa/CAD/CFG/bridge
    uint64_t quant_savings_bytes  = 0; // baseline - projected for quant targets
    uint64_t kv_bytes_per_token   = 0; // one-token KV at the requested width
    uint64_t total_bytes          = 0; // weight + intervention + kv
    uint64_t host_bytes           = 0; // weight + intervention
    uint64_t vram_bytes           = 0; // kv
    uint64_t usable_budget_bytes  = 0; // max_total - reserve
    bool     within_budget        = false;

    std::string canonical_json;
    std::string digest; // SHA-256 hex over canonical_json
};

// Compact receipt binding the plan digest to the decision.
struct MobilizationReceipt {
    std::string    plan_digest;
    std::string    model;
    ArchKind       arch   = ArchKind::Dense;
    MobilizeStatus status = MobilizeStatus::Ok;
    std::string    reason = "OK";
    uint32_t       n_layers = 0;
    uint32_t       windows  = 0;
    uint32_t       targeted_tensors = 0;
    uint64_t       total_bytes = 0;
    bool           budget_ok = false;
    std::string    digest; // SHA-256 hex over canonical receipt fields
};

// Explicit metadata-only safety profile (all flags false by construction).
struct MobilizationSafety {
    bool reads_tensor_payloads = false;
    bool writes_model_files    = false;
    bool performs_io           = false;
    bool network_egress        = false;
    bool reads_secrets         = false;
    bool quantum_acceleration  = false;
};

MobilizationSafety mobilization_safety() noexcept;

MobilizeStatus validate_model_descriptor(
        const ModelDescriptor & model, std::string * reason = nullptr) noexcept;
MobilizeStatus validate_resource_constraints(
        const ResourceConstraints & constraints, std::string * reason = nullptr) noexcept;
MobilizeStatus validate_intent(
        const InterventionIntent & intent, std::string * reason = nullptr) noexcept;

// Deterministic plan. Pure: same inputs -> byte-identical canonical JSON/digest.
MobilizationPlan plan_mobilization(
        const ModelDescriptor & model,
        const ResourceConstraints & constraints,
        const std::vector<InterventionIntent> & intents);

// Canonical JSON of the plan fields (never includes canonical_json/digest).
std::string canonical_plan_json(const MobilizationPlan & plan);
std::string compute_plan_digest(const MobilizationPlan & plan);
bool        verify_plan_digest(const MobilizationPlan & plan);

MobilizationReceipt make_receipt(const MobilizationPlan & plan);
std::string canonical_receipt_json(const MobilizationReceipt & receipt);
std::string compute_receipt_digest(const MobilizationReceipt & receipt);
bool        verify_receipt_digest(const MobilizationReceipt & receipt);

// Self-contained SHA-256 (deterministic receipt/telemetry digests).
std::string mobilize_sha256_hex(std::string_view data);

} // namespace mobilize
} // namespace cyber_llama
