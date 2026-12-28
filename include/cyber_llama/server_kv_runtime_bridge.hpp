// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module server_kv_runtime_bridge; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// R364 clean-room deterministic server KV configuration -> attention-aware
// runtime bridge prototype.
//
// Purely CLASSICAL CPU, C++17-standard-library composition glue written on top
// of already completed cyber-llama prototypes. No quantum algorithm, quantum
// speedup, GPU/accelerator or physical-spacetime claim is made. No wall clock,
// randomness, network or file I/O is used. All fixtures in the accompanying
// test are SYNTHETIC proof obligations, never real-model quality claims.
//
// Composed modules (not modified by this file):
//   - server_kv_options (R257/R339): typed server/profile/env/request parsing,
//                                    validation, canonical config + SHA receipt.
//   - runtime_profiles  (R269b/R334/R355): resolved kv.* settings, loop KV ratio
//                                    cap (<=1.25) and quiet-hours decision.
//   - long_horizon_kv   (R158/R284/R345): canonical KvCodecPolicyConfig and
//                                    codec policy names / validation.
//   - kv_attention_runtime (R292): per-layer/head attention-aware plan and the
//                                    two-tier compressed KV cache runtime.
//
// Bridge responsibilities:
//   * Resolve typed server/profile/env/request KV options together with an
//     optional runtime_profiles document into a canonical KvCodecPolicyConfig,
//     RuntimeConfig and deterministic bridge receipt.
//   * Map the new classical codecs KVRE, KVMP, KVQL, ASTR, SHARD, composed
//     stack and default lossless CKV2/none onto the horizon policy config and
//     the attention-runtime codec lanes.
//   * Enforce error (<=0.25), byte, loop KV ratio (<=1.25), pinned-lossless,
//     rights, quiet-hours and modeled-latency gates. Default CKV2 behaves as a
//     bit-exact lossless lane; no-compression (`codec=none`) is its matched
//     contract control.
//   * Build a per-layer/head runtime plan, exercise it with synthetic stored
//     pages (store/get/prefetch/pin) and seal a receipt binding config +
//     policy + runtime config + plan + cache state.
//   * Fail closed with typed NODATA:<reason> / RED:<reason> on unsupported
//     codecs/configs, conflicts, unsafe or secret options, over-budget
//     requests, gate failures and tamper. All receipts are SHA-256 digests.
//
// Matched controls (synthetic comparison only; never production defaults):
//   Guarded   -- full config + plan + rights/quiet/latency gates + receipt.
//   ConfigOnly-- fixed primary codec from resolved config for every unit (no
//                attention-aware per-unit plan selection).
//   Static    -- attention-blind static/uniform control assignment from plan.
//   Unmanaged -- same plan as Guarded but bridge-level quiet/rights/latency
//                gates are observed and not enforced (unsafe-admission arm).
//
// Production seams (documented only; no existing source is wired or changed):
//   * tools/server/server-context.cpp / server_kv_options: resolve runtime
//     profile + typed server KV options through resolve_bridge_config() and
//     reject on the typed status before mutating cache state.
//   * kv_attention_runtime: consume BridgePlan::plan per-layer/head assignment
//     and store pages through ServerKvRuntimeBridge with owner/rights tags.
//   * Plan 50 (STR-KV) residual allocation: consume assignment error/bytes and
//     the config+plan+cache receipt digest as an input binding.
//   * long_horizon_kv: mapped KvCodecPolicyConfig is directly valid for
//     validate_kv_codec_policy() / compress_kv_block_policy().
// -----------------------------------------------------------------------------

#include "cyber_llama/kv_attention_runtime.hpp"
#include "cyber_llama/long_horizon_kv.hpp"
#include "cyber_llama/runtime_profiles.hpp"
#include "cyber_llama/server_kv_options.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace serverkvrt {

constexpr uint32_t kSchemaVersion = 1u;
constexpr uint64_t kHardMaxLatencyTicks = 1ull << 32;
constexpr uint32_t kMaxSyntheticUnits = 4096u;

// "classical-cpu-deterministic" (intentionally contains no quantum claim).
const char * execution_class() noexcept;
// Honest scope statement for audits/receipts.
const char * scope_note() noexcept;
const char * module_version() noexcept;

// -----------------------------------------------------------------------------
// Typed status ("OK" | "NODATA:<reason>" | "RED:<reason>")
// -----------------------------------------------------------------------------

enum class Kind : int32_t {
    Ok = 0,
    NoData = 1,
    Red = 2,
};

struct Status {
    Kind kind = Kind::Ok;
    std::string reason;

    bool ok() const noexcept { return kind == Kind::Ok; }
    bool nodata() const noexcept { return kind == Kind::NoData; }
    bool red() const noexcept { return kind == Kind::Red; }
    std::string token() const;
};

Status make_ok();
Status make_nodata(const std::string & reason);
Status make_rejected(const std::string & reason);
std::string status_token(Kind kind, const std::string & reason);

// -----------------------------------------------------------------------------
// Matched control modes
// -----------------------------------------------------------------------------

enum class ControlMode : uint32_t {
    Guarded = 0,
    ConfigOnly = 1,
    Static = 2,
    Unmanaged = 3,
};

const char * control_mode_name(ControlMode mode) noexcept;
bool control_is_matched(ControlMode mode) noexcept;
bool control_is_unmanaged(ControlMode mode) noexcept;

// -----------------------------------------------------------------------------
// Bridge configuration (geometry, cache budgets and gates)
// -----------------------------------------------------------------------------

struct BridgeConfig {
    // Synthetic attention fixture geometry (SYNTHETIC; proof obligations only).
    uint32_t layers = 1;
    uint32_t heads = 4;
    uint32_t tokens = 64;
    uint32_t dim = 8;
    uint32_t queries = 8;
    uint64_t query_seed = 0x5233363442524731ULL; // "R364BRG1"
    bool causal = true;

    // Canonical kv_attention_runtime RuntimeConfig geometry / cache budgets.
    uint32_t tokens_per_page = 32;
    uint32_t top_k = 4;
    uint32_t hot_capacity_pages = 4;
    uint64_t max_hot_bytes = 8ull << 20;
    uint32_t max_pages = 4096;
    uint64_t max_cold_bytes = 64ull << 20;
    uint64_t max_page_elements = 1u << 20;
    uint64_t max_envelope_bytes = 8ull << 20;
    uint32_t lookahead_pages = 1;

    // Planning byte budget. When byte_budget == 0 the budget is derived from
    // global_byte_ratio (raw / ratio) except for the lossless-only lane, which
    // receives a budget large enough for raw + lossless envelope overhead.
    uint64_t byte_budget = 0;
    double global_byte_ratio = 1.5;

    // Gates.
    double max_relative_error = 0.25; // server_kv_options::kMaxErrorBudget
    double max_kv_ratio = 1.25;       // runtime_profiles::kHardMaxKvRatio
    uint64_t max_plan_bytes = 0;      // 0 = disabled; else RED:over-budget
    bool enforce_quiet_hours = true;
    bool enforce_rights = true;
    uint64_t latency_budget_ticks = 128; // deterministic modeled ticks per op
    std::vector<kvap::KvPolicyUnitId> attention_critical;
    std::vector<kvap::KvPolicyUnitId> pinned_lossless;
};

Status validate_bridge_config(const BridgeConfig & config,
                              std::string * reason = nullptr) noexcept;

// -----------------------------------------------------------------------------
// Bridge request (typed server/profile/request + optional runtime profile)
// -----------------------------------------------------------------------------

struct BridgeRequest {
    // R257/R339 typed server layers: structured profile text, prefixed env and
    // typed CLI-style request options. Precedence:
    //   defaults < runtime_profile kv.* < server_profile < env < request
    std::string server_profile;
    std::vector<std::pair<std::string, std::string>> env;
    std::vector<std::string> options;

    // Optional R269b/R334/R355 runtime profile. Either resolve runtime_document
    // with runtime_inputs, or supply an already resolved+verified profile.
    bool use_runtime_profile = false;
    bool has_runtime_resolved = false;
    runtime_profiles::Document runtime_document;
    runtime_profiles::ResolveInputs runtime_inputs;
    runtime_profiles::ResolvedProfile runtime_resolved;

    // Access identity for the rights gate and synthetic cache operations.
    std::string tenant = "tenant-synthetic";
    std::string session = "session-synthetic";
    uint64_t rights = kvguard::kRightRead | kvguard::kRightDecode;
    int local_hour = 12; // quiet-hours gate hour [0,23]
};

// -----------------------------------------------------------------------------
// Resolved canonical configuration
// -----------------------------------------------------------------------------

struct ResolvedBridgeConfig {
    Status status;
    ControlMode control = ControlMode::Guarded;
    bool gates_enforced = true;
    bool gate_bypassed = false;

    serverkv::KvOptionsResult kv;
    serverkv::ResolvedKvConfig server_config;
    horizon::KvCodecPolicyConfig policy;
    kvrt::RuntimeConfig runtime;

    bool has_runtime_profile = false;
    bool runtime_profile_contributed = false;
    runtime_profiles::ResolvedProfile runtime_profile;
    runtime_profiles::QuietDecision quiet;
    std::string quiet_token = "OK";
    Status access_status;

    std::vector<std::string> runtime_codec_ids;
    std::string primary_runtime_codec;
    bool no_compression = false;
    bool lossless = true;
    std::string applied_sources;

    std::string policy_canonical;
    std::string policy_sha256;
    std::string runtime_config_canonical;
    std::string runtime_config_sha256;
    std::string canonical_json;
    std::string sha256;
};

// Resolves server options (+ optional runtime profile), maps them to the
// canonical horizon KvCodecPolicyConfig and kvrt RuntimeConfig, and enforces
// config-level plus quiet/rights gates. Unmanaged only bypasses the bridge
// admission gates (quiet/rights); config safety stays fail-closed.
ResolvedBridgeConfig resolve_bridge_config(
        const BridgeRequest & request,
        const BridgeConfig & config = BridgeConfig{},
        ControlMode control = ControlMode::Guarded);

// Whole-configuration value mapping helpers (also usable independently).
Status build_policy_config(const serverkv::ResolvedKvConfig & config,
                           horizon::KvCodecPolicyConfig & out);
Status map_runtime_codecs(const serverkv::ResolvedKvConfig & config,
                          std::vector<std::string> & out_codec_ids,
                          std::string & out_primary,
                          bool * out_no_compression = nullptr,
                          bool * out_lossless = nullptr);
Status build_runtime_config(const serverkv::ResolvedKvConfig & config,
                            const std::vector<std::string> & codec_ids,
                            const BridgeConfig & bridge_config,
                            kvrt::RuntimeConfig & out);

// Canonical deterministic serialization + FIPS 180-4 SHA-256 helpers.
std::string canonical_policy_text(const horizon::KvCodecPolicyConfig & policy);
std::string sha256_hex(const std::string & bytes);
std::string resolved_canonical_json(const ResolvedBridgeConfig & resolved);
bool verify_resolved_bridge_receipt(const ResolvedBridgeConfig & resolved,
                                    std::string * reason = nullptr);

// -----------------------------------------------------------------------------
// Per-layer/head plan
// -----------------------------------------------------------------------------

struct BridgePlan {
    Status status;
    ControlMode control = ControlMode::Guarded;
    kvae::AttentionInput input;      // SYNTHETIC fixture
    kvrt::RuntimePlan plan;          // per-layer/head runtime plan
    std::string config_sha256;
    std::string fixture_label = "SYNTHETIC";
    std::string data_provenance = "SYNTHETIC";
    std::string query_provenance = "SYNTHETIC";

    std::string plan_canonical_json;
    std::string plan_sha256;
    std::string plan_receipt_sha256;
    std::string canonical_json;
    std::string sha256;
};

// Deterministic synthetic structured attention fixture (Needle/LowRank
// per-head mix) labelled SYNTHETIC. Classical CPU only.
kvae::AttentionInput make_synthetic_attention_input(const BridgeConfig & config);
BridgePlan build_bridge_plan(const ResolvedBridgeConfig & resolved,
                             const BridgeConfig & config = BridgeConfig{});
// Recomputes plan + bridge plan receipts and validates the plan structure.
bool verify_bridge_plan(const BridgePlan & plan, std::string * reason = nullptr);

// Per-unit lookup in the plan; empty string if missing.
std::string plan_assignment_codec(const kvrt::RuntimePlan & plan,
                                  uint32_t layer, uint32_t head);
// Per-layer list of codec ids (index = head) for the given layer.
std::vector<std::string> plan_layer_codecs(const kvrt::RuntimePlan & plan,
                                           uint32_t layer);

// -----------------------------------------------------------------------------
// Cache operations
// -----------------------------------------------------------------------------

struct BridgeStoreResult {
    Status status;
    kvrt::StoreResult runtime;
};

struct BridgeGetResult {
    Status status;
    kvrt::GetResult runtime;
};

struct BridgeReceipt {
    std::string control;
    std::string config_sha256;
    std::string server_kv_sha256;
    std::string policy_sha256;
    std::string runtime_config_sha256;
    std::string plan_sha256;
    std::string plan_receipt_sha256;
    std::string cache_state_digest;
    std::string quiet_token;
    bool access_ok = false;
    bool gates_enforced = true;
    bool deletion_free = true;

    std::string canonical_json;
    std::string sha256;
};

std::string canonical_bridge_receipt_json(const BridgeReceipt & receipt);
bool verify_bridge_receipt(const BridgeReceipt & receipt,
                           std::string * reason = nullptr);

class ServerKvRuntimeBridge;

struct CreateResult {
    Status status;
    std::unique_ptr<ServerKvRuntimeBridge> bridge;
};

// Stateful bridge: owns resolved config, verified plan and kvrt cache runtime.
class ServerKvRuntimeBridge {
public:
    ~ServerKvRuntimeBridge();
    ServerKvRuntimeBridge(const ServerKvRuntimeBridge &) = delete;
    ServerKvRuntimeBridge & operator=(const ServerKvRuntimeBridge &) = delete;
    ServerKvRuntimeBridge(ServerKvRuntimeBridge &&) = delete;
    ServerKvRuntimeBridge & operator=(ServerKvRuntimeBridge &&) = delete;

    static CreateResult create(const BridgeRequest & request,
                               const BridgeConfig & config = BridgeConfig{},
                               ControlMode control = ControlMode::Guarded);

    const ResolvedBridgeConfig & resolved() const noexcept;
    const BridgePlan & bridge_plan() const noexcept;
    const kvrt::RuntimeConfig & runtime_config() const noexcept;
    const horizon::KvCodecPolicyConfig & policy_config() const noexcept;
    ControlMode control() const noexcept;

    uint32_t layers() const noexcept;
    uint32_t heads() const noexcept;
    uint32_t tokens() const noexcept;
    uint32_t dim() const noexcept;
    uint32_t pages_per_unit() const noexcept;

    // Codec selected for each unit under the active control mode.
    const std::string & codec_for_unit(uint32_t layer, uint32_t head) const;

    // Gate status snapshot.
    Status access_gate() const;
    Status quiet_gate() const;

    // ---- cache operations (typed fail-closed) -----------------------------
    BridgeStoreResult store_page(uint32_t layer, uint32_t head, uint32_t page,
                                 const std::vector<float> & keys,
                                 const std::vector<float> & values,
                                 bool pin = false,
                                 bool attention_critical = false,
                                 bool replace = false);
    BridgeGetResult get_page(uint32_t layer, uint32_t head, uint32_t page);
    Status prefetch_page(uint32_t layer, uint32_t head, uint32_t page);
    Status prefetch_lookahead(uint32_t layer, uint32_t head, uint32_t page,
                              uint32_t count = 0,
                              uint32_t * out_prefetched = nullptr);
    Status pin_page(uint32_t layer, uint32_t head, uint32_t page);
    Status unpin_page(uint32_t layer, uint32_t head, uint32_t page);
    Status set_attention_critical(uint32_t layer, uint32_t head, uint32_t page,
                                  bool critical);
    Status clear_hot();
    Status page_info(uint32_t layer, uint32_t head, uint32_t page,
                     kvrt::PageInfo & out) const;
    bool contains(uint32_t layer, uint32_t head, uint32_t page) const;

    // ---- inspection / receipts -------------------------------------------
    const kvrt::RuntimeMetrics & metrics() const;
    std::string state_digest() const;
    BridgeReceipt receipt() const;
    // Internal receipt integrity plus equality with the live current receipt.
    bool verify_receipt(const BridgeReceipt & receipt,
                        std::string * reason = nullptr) const;
    // Tamper-audit seam: replaces the cold KVG1 envelope for a stored page.
    bool debug_replace_envelope(uint32_t layer, uint32_t head, uint32_t page,
                                std::vector<uint8_t> envelope,
                                bool update_record_metadata);
    const std::vector<uint8_t> * debug_envelope(uint32_t layer, uint32_t head,
                                                uint32_t page) const;

private:
    ServerKvRuntimeBridge();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Runs a deterministic synthetic validation pass over all units/pages:
// store, cold miss + hot hit round-trip, prefetch, pin, plan/receipt verify.
// Fixtures are SYNTHETIC; classical CPU only.
struct SyntheticValidationReport {
    Status status;
    ControlMode control = ControlMode::Guarded;
    std::string fixture_label = "SYNTHETIC";
    std::string data_provenance = "SYNTHETIC:r364-bridge-pages";
    std::string query_provenance = "SYNTHETIC:r364-seeded";

    uint32_t layers = 0;
    uint32_t heads = 0;
    uint32_t tokens = 0;
    uint32_t dim = 0;
    uint32_t pages_per_unit = 0;
    uint64_t units = 0;

    uint64_t pages_stored = 0;
    uint64_t pages_retrieved = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t prefetch_fills = 0;
    uint64_t pinned_pages = 0;
    uint64_t modeled_ticks = 0;
    double max_observed_rel_error = 0.0;

    bool plan_verified = false;
    bool receipt_verified = false;
    bool lossless_exact = false;
    bool cache_state_digest_present = false;

    std::string plan_sha256;
    std::string cache_state_digest;
    std::string receipt_sha256;
};

SyntheticValidationReport run_synthetic_validation(
        const BridgeRequest & request,
        const BridgeConfig & config = BridgeConfig{},
        ControlMode control = ControlMode::Guarded);

} // namespace serverkvrt
} // namespace cyber_llama
