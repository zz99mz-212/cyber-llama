#pragma once

// -----------------------------------------------------------------------------
// Clean-room architecture-aware multi-hop plan compiler prototype (R112).
//
// Deterministic, dependency-free C++17 metadata compiler. It turns a generic
// model descriptor (family/flags/geometry/loopable windows/context budget/KV
// capability) into a bounded, validated multi-hop plan:
//   - per-hop ordered layer-window schedules,
//   - shared/gated KV policy with a hard total-ratio cap (<= 1.25),
//   - SSM/hybrid final-pass-only state-commit compatibility checks,
//   - adaptive-halt hints and optional single-hop fallback,
//   - deterministic canonical JSON + SHA-256 receipt digest,
//   - typed NODATA/RED failure reasons.
//
// No live weights, no llama/ggml headers, no measured throughput claims. The
// KV byte numbers are synthetic metadata models unless supplied by the caller.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace hop_compiler {

// Fail-closed status. Negative values are errors, Ok is 0.
enum class Status : int32_t {
    Ok                    = 0,
    InvalidDescriptor     = -1, // zero/negative geometry or malformed flags
    UnsupportedDescriptor = -2, // outside supported bounds / unknown enum
    InvalidWindow         = -3, // empty, zero-length, or out-of-range window
    WindowOverlap         = -4, // overlapping loopable/hop windows
    WindowGap             = -5, // non-contiguous windows (gap between ranges)
    MissingKvCapability   = -6, // descriptor cannot satisfy KV policy
    KvBudgetExceeded      = -7, // total/base ratio > max ratio (or > 1.25)
    HybridStateMismatch   = -8, // hybrid/SSM state flags or commit hook mismatch
    InvalidHopBudget      = -9, // min/max/target hop request invalid
    InvalidPolicy         = -10, // invalid KV policy / max ratio / halt config
    ContextBudgetExceeded = -11, // required context > descriptor context budget
};

const char * status_name(Status status) noexcept;
// Stable typed reason: "OK", "NODATA:<reason>" or "RED:<reason>".
const char * status_reason(Status status) noexcept;
bool reason_is_nodata(Status status) noexcept;
bool reason_is_red(Status status) noexcept;

constexpr uint32_t kMaxHops    = 8u;
constexpr uint32_t kMaxLayers  = 1024u;
constexpr uint32_t kMaxEmbd    = 1048576u;
constexpr uint32_t kMaxContext = 16777216u;
// Hard total ratio ceiling: total_kv_bytes / base_kv_bytes <= 1.25.
constexpr double   kMaxKvRatio = 1.25;

enum class ArchFamily : uint32_t {
    Generic = 0,
    Dense,
    Llama,
    Qwen,
    Gemma3,
    Gemma4,
    Lfm2Hybrid,
    NemotronHybrid,
    SsmHybrid,
};

const char * arch_family_name(ArchFamily family) noexcept;
// Case-insensitive alias canonicalization; unknown names -> Generic.
ArchFamily arch_family_from_name(const std::string & name) noexcept;

// Final-pass-only gate compatibility for recurrent/conv/SSM state.
enum class StateCommitHook : uint32_t {
    Unspecified  = 0,
    Absent       = 1,
    PerPass      = 2, // commits on every evaluation (incompatible with multi-hop)
    FinalPassOnly = 3, // only final evaluation commits (required for multi-hop)
};

const char * state_commit_hook_name(StateCommitHook hook) noexcept;

enum class KvPolicyMode : uint32_t {
    Auto = 0,          // shared if capable/budgeted, otherwise gated
    PreferShared = 1,
    RequireShared = 2,
    PreferGated = 3,
    RequireGated = 4,
};

const char * kv_policy_mode_name(KvPolicyMode mode) noexcept;

enum class KvPolicyKind : uint32_t {
    Base = 0,   // single-hop base traversal (no cross-hop reuse/append)
    Shared = 1, // later hops reuse hop-0 KV rows (ratio ~ 1.0)
    Gated = 2,  // later hops append gated KV rows (ratio grows per hop)
};

const char * kv_policy_kind_name(KvPolicyKind kind) noexcept;

// Half-open layer range [begin, end). Multiple loopable windows must be
// non-overlapping and contiguous (tile a single loopable core).
struct LayerRange {
    uint32_t begin = 0;
    uint32_t end   = 0;
};

struct ModelDescriptor {
    std::string name;
    ArchFamily family = ArchFamily::Generic;
    std::string family_tag; // textual arch tag, e.g. "qwen3", "lfm2", "acme-x"

    uint32_t n_layer = 0;
    uint32_t n_embd  = 0;

    bool is_ssm    = false;
    bool is_hybrid = false;
    bool is_moe    = false;

    // Empty => family profile default (25%..75% core, whole [0,n_layer) for
    // tiny models). Explicit windows must tile one contiguous loopable core.
    std::vector<LayerRange> loopable_windows;

    uint32_t context_budget = 0; // tokens, per-hop context budget
    bool shared_kv_capable  = false;
    bool gated_kv_capable   = false;

    StateCommitHook state_commit_hook = StateCommitHook::Unspecified;
};

struct HaltHintConfig {
    double residual_threshold  = 1.0e-3;
    double entropy_threshold   = 0.5;
    double margin_threshold    = 0.5;
    double verifier_threshold  = 0.5;
    bool   require_external_verifier = true;
    bool   allow_early_halt          = true;
};

struct CompileRequest {
    uint32_t target_hops = 4;
    uint32_t min_hops    = 1;
    uint32_t max_hops    = 4;

    uint32_t required_context_tokens = 0; // 0 => descriptor.context_budget

    KvPolicyMode kv_mode      = KvPolicyMode::Auto;
    double       kv_max_ratio = kMaxKvRatio; // must be in [1.0, 1.25]
    // Synthetic KV byte model. base == 0 => descriptor-derived proxy.
    uint64_t base_kv_bytes          = 0;
    // 0 => max(1, base / 8) per extra gated hop.
    uint64_t gated_kv_bytes_per_hop = 0;
    // Reserved shared-pool overhead counted on the shared policy.
    uint64_t shared_kv_bytes        = 0;

    bool fallback_to_single_hop = false;
    HaltHintConfig halt;
};

struct LayerWindow {
    uint32_t first_layer          = 0;
    uint32_t last_layer_exclusive = 0;

    // KV action for this window on this hop. Exactly one of shared_kv/gated_kv
    // is set on a valid compiled window (hop 0 writes base KV as gated_kv).
    bool shared_kv = false;
    bool gated_kv  = false;

    // Hybrid/SSM state hooks: intermediate hops read shadow state only.
    bool contains_ssm_state = false;
    bool reads_shadow_state = false;
    bool commits_state      = false;

    uint32_t length() const noexcept {
        return last_layer_exclusive > first_layer
                   ? last_layer_exclusive - first_layer
                   : 0u;
    }
};

struct HopPlan {
    uint32_t hop_index = 0;
    bool is_final = false;
    bool terminal = false;
    bool early_halt_allowed = false;
    bool reads_shadow_state = false;
    bool commits_state      = false;
    uint32_t layer_evaluations = 0;
    std::vector<LayerWindow> windows;
};

struct KvPolicyPlan {
    KvPolicyKind kind = KvPolicyKind::Base;
    bool shared_kv = false;
    bool gated_kv  = false;

    bool commit_hook_required   = false;
    bool commit_hook_present    = false;
    bool final_pass_commit_only = true;

    uint64_t base_kv_bytes   = 0;
    uint64_t shared_kv_bytes = 0;
    uint64_t gated_kv_bytes  = 0;
    uint64_t total_kv_bytes  = 0;

    double ratio       = 1.0;
    double max_ratio   = kMaxKvRatio;
    bool   within_budget = true;
};

struct HaltHintPlan {
    uint32_t min_hops    = 1;
    uint32_t max_hops    = 1;
    uint32_t hop_budget  = 1;

    bool allow_early_halt = false;
    bool require_external_verifier = true;
    // If early halt is allowed, halting may occur after hop indices >= this
    // value (1-based count). 0 means early halt is disabled.
    uint32_t first_early_halt_after_hop = 0;

    double residual_threshold = 1.0e-3;
    double entropy_threshold  = 0.5;
    double margin_threshold   = 0.5;
    double verifier_threshold = 0.5;

    std::string default_halt_reason = "max-hops";
    std::string early_halt_reason   = "confidence";
    std::string verifier_absent_reason = "NODATA:verifier-absent";
};

struct HopPlanReceipt {
    Status status = Status::InvalidDescriptor;
    std::string reason = "RED:invalid-descriptor";
    bool ok() const noexcept { return status == Status::Ok; }

    // Resolved descriptor/request echo (canonicalized).
    std::string model_name;
    ArchFamily family = ArchFamily::Generic;
    std::string family_tag;
    std::string family_name;
    std::string architecture_profile;
    bool generic_fallback = false;
    bool is_ssm = false;
    bool is_hybrid = false;
    bool is_moe = false;
    uint32_t n_layer = 0;
    uint32_t n_embd = 0;
    uint32_t context_budget = 0;
    bool shared_kv_capable = false;
    bool gated_kv_capable = false;
    StateCommitHook state_commit_hook = StateCommitHook::Unspecified;

    uint32_t requested_hops = 0;
    uint32_t requested_min_hops = 0;
    uint32_t requested_max_hops = 0;
    uint32_t required_context_tokens = 0;
    KvPolicyMode requested_kv_mode = KvPolicyMode::Auto;
    double requested_kv_max_ratio = kMaxKvRatio;
    uint64_t requested_base_kv_bytes = 0;
    uint64_t requested_gated_kv_bytes_per_hop = 0;
    uint64_t requested_shared_kv_bytes = 0;
    bool fallback_allowed = false;

    // Compiled core and plan.
    uint32_t core_begin = 0;
    uint32_t core_end = 0;
    std::vector<LayerRange> core_windows;
    uint32_t hop_count = 0;
    bool single_hop_fallback_used = false;
    std::string fallback_reason;
    bool state_commit_gated = false;
    std::vector<HopPlan> hops;
    KvPolicyPlan kv;
    HaltHintPlan halt;

    // Deterministic canonical JSON body and its SHA-256 digest.
    std::string canonical_json;
    std::string digest;
};

// Validates a loopable-window list: non-empty, non-zero, in bounds, and after
// sorting by begin either strictly overlapping (WindowOverlap) or leaving a
// gap (WindowGap) fails closed.
Status validate_layer_windows(const std::vector<LayerRange> & windows,
                              uint32_t n_layer);

// Validates one hop's compiled windows: non-empty, in bounds, ordered,
// contiguous, and exactly one KV action flag per window.
Status validate_hop_windows(const std::vector<LayerWindow> & windows,
                            uint32_t n_layer);

// Compiles a bounded multi-hop plan. Always returns a receipt with deterministic
// canonical_json and digest, including on typed failures.
HopPlanReceipt compile_hop_plan(const ModelDescriptor & descriptor,
                                const CompileRequest & request);

// Deterministic canonical JSON regenerated from receipt fields (does not read
// receipt.canonical_json or receipt.digest).
std::string canonical_json_for(const HopPlanReceipt & receipt);

// Verifies canonical_json matches fields and digest == sha256(canonical_json).
bool verify_receipt(const HopPlanReceipt & receipt);

// Self-contained SHA-256.
std::string sha256_hex(const void * data, size_t len);
std::string sha256_hex(const std::string & text);

} // namespace hop_compiler
} // namespace cyber_llama
