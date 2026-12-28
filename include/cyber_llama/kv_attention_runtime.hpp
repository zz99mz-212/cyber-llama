#pragma once

// -----------------------------------------------------------------------------
// R292 deterministic end-to-end attention-aware compressed KV cache runtime.
//
// Clean-room classical CPU composition (C++17 standard library only; no
// quantum algorithm, quantum speedup, GPU/accelerator or physical-spacetime
// claim). All fixtures in the accompanying test are SYNTHETIC except the
// explicitly optional read-only R214 KVEX0001 capture check, whose queries
// remain SYNTHETIC.
//
// Composition (completed modules, not modified):
//   - kv_attention_eval (R240) : exact attention-output evaluation metrics for
//                                 every (layer,head) codec candidate.
//   - kv_attention_policy (R281): per-unit multiple-choice knapsack over the
//                                 R240 rows, matched uniform/static/best-single
//                                 controls, isotropic reduction to uniform.
//   - kv_codec_guard (R220)    : KVG1 envelope authentication, owner/session/
//                                 rights tags, replay/duplicate ledgers.
//   - kv_paged_compressed (R266): decoded hot page tier with bounded LRU,
//                                 pinning, attention-critical protection,
//                                 modeled ticks and tenant accounting. Used here
//                                 with its lossless raw.f32.v1 lane as the hot
//                                 decoded-page substrate.
//   - codecs                   : KVRE (kv_rot_entropy_codec), KVMP
//                                 (kv_mixed_precision_codec), KVQL
//                                 (kv_quant_ladder), ASTR (spectral_tensor_kv),
//                                 SHARD (shard_kv).
//
// Architecture (two tiers):
//   cold compressed tier : one append-only KVG1 envelope per
//                          (owner, layer, head, page) holding K and V codec
//                          wires encoded with the planned per-head codec. No
//                          cold delete API exists: records are isolated by
//                          tenant/session owner key and rights, never removed or
//                          overwritten across owners ("deletion-free").
//   hot decoded tier     : bounded decoded page cache managed by
//                          kvpaged::PagedCompressedKv (raw.f32.v1 lossless
//                          backing) with LRU eviction, pinning, attention-
//                          critical protection, deterministic prefetch, and
//                          modeled (non-wall-clock) ticks.
//
// Fail-closed typed outcomes:
//   Ok       -> "OBSERVED"
//   NoData   -> "NODATA:<reason>"
//   Rejected -> "RED:<reason>"
// Missing data is never zero, a guess or a pass. Malformed/tampered/overbudget
// paths return typed NODATA/RED. Plans and simulation reports carry canonical
// JSON and SHA-256 receipts; verification recomputes them.
//
// Provenance labels: SYNTHETIC for generated fixtures, OBSERVED-CAPTURED for
// read-only captured KV (queries remain SYNTHETIC seeded).
//
// Production seams (documented only; no existing source is modified here):
//   - tools/server/server-context.cpp can opt into per-head plans behind
//     server_kv_options; cold records map naturally to cache page metadata.
//   - Plan 50 (STR-KV) residual allocation can consume the plan assignment and
//     measured attention metrics.
//   - A real llama.cpp KV allocator can replace the synthetic page store while
//     retaining the codec-plan / ownership / receipt contract.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "cyber_llama/kv_attention_eval.hpp"
#include "cyber_llama/kv_attention_policy.hpp"
#include "cyber_llama/kv_codec_guard.hpp"

namespace cyber_llama {
namespace kvrt {

// -----------------------------------------------------------------------------
// Metadata
// -----------------------------------------------------------------------------

const char * execution_class() noexcept;
const char * scope_note() noexcept;
const char * module_version() noexcept;

// -----------------------------------------------------------------------------
// Status / typed absence
// -----------------------------------------------------------------------------

enum class StatusCode : int32_t {
    Ok = 0,
    NoData = 1,
    Rejected = 2,
};

struct Status {
    StatusCode code = StatusCode::Ok;
    std::string reason; // bare reason, rendered by token()

    bool ok() const noexcept { return code == StatusCode::Ok; }
    std::string token() const;
};

Status make_ok();
Status make_nodata(const std::string & reason);
Status make_rejected(const std::string & reason);
const char * status_code_name(StatusCode code) noexcept;
std::string status_token(StatusCode code, const std::string & reason = {});

constexpr const char * kSyntheticLabel = "SYNTHETIC";
constexpr const char * kCapturedLabel = "OBSERVED-CAPTURED";

// -----------------------------------------------------------------------------
// Codec catalog (all completed classical codecs)
// -----------------------------------------------------------------------------

struct CodecSpec {
    std::string id;
    std::string family; // "control", "kvql", "kvre", "kvmp", "astr", "shard"
    uint8_t nominal_bits = 0;
    bool lossless = false;
};

const std::vector<CodecSpec> & codec_catalog();
// Opt-in KVMP v2 codec IDs (R385): kvmp_b4_v2, kvmp_b8_v2, kvmp_b10_v2,
// kvmp_b12_v2, kvmp_b16_v2. They use the additive KVMP wire version 2
// (compact width/scale metadata, opt-in 10/12/16-bit rungs and the
// deterministic byte-saving allocator refinement) while keeping the v1 IDs
// above byte-identical. These entries are deliberately NOT part of
// codec_catalog() or default_codec_ids(): existing plans, metrics and digests
// are unchanged unless a caller names them explicitly in
// RuntimeConfig::codec_ids.
const std::vector<CodecSpec> & kvmp_v2_codec_catalog();
const CodecSpec * find_codec(const std::string & id);
std::vector<std::string> default_codec_ids();

// Single-matrix [tokens][dim] encode/decode through the selected codec.
// encode_matrix computes wire bytes; when rel_error or lossless is non-null
// it independently decodes and measures the reconstruction error.
StatusCode encode_matrix(const std::string & codec_id,
                         const float * data, uint32_t tokens, uint32_t dim,
                         std::vector<uint8_t> & wire,
                         double * rel_error = nullptr,
                         bool * lossless = nullptr);

StatusCode decode_matrix(const std::string & codec_id,
                         const uint8_t * wire, size_t wire_len,
                         uint32_t tokens, uint32_t dim,
                         std::vector<float> & out);

// -----------------------------------------------------------------------------
// Runtime configuration
// -----------------------------------------------------------------------------

struct RuntimeConfig {
    // Page geometry for the cold/hot paged cache. `tokens` must be a positive
    // multiple of tokens_per_page for plan/simulation/cache use.
    uint32_t tokens_per_page = 32;
    uint32_t top_k = 4;

    // Hot decoded-page tier (kv_paged_compressed RawF32).
    uint32_t hot_capacity_pages = 4;
    uint64_t max_hot_bytes = 8ull << 20;
    uint32_t max_pages = 4096;
    uint64_t max_cold_bytes = 64ull << 20;
    uint64_t max_page_elements = 1u << 20;
    uint64_t max_envelope_bytes = 8ull << 20;
    uint32_t lookahead_pages = 1;

    // Independent reconstructed-error bound enforced by the KVG1 envelope.
    double max_relative_error = 1.0;

    // Deletion-free ownership is a hard property of this runtime.
    bool deletion_free = true;

    // Candidate codecs (empty -> default_codec_ids()).
    std::vector<std::string> codec_ids;

    // Planning constraints (byte budget, caps, pinned lossless units) and
    // planner config (weights, allocator, top_k, symmetry reduction).
    kvap::KvPolicyConstraints constraints;
    kvap::KvPolicyConfig policy;

    // Attention-critical units: pages of these heads are marked
    // attention-critical in the hot tier (immune to eviction). Explicit
    // pin/attention-critical requests are also available through the cache API.
    std::vector<kvap::KvPolicyUnitId> attention_critical;
};

StatusCode validate_config(const RuntimeConfig & config,
                           std::string * reason = nullptr) noexcept;
std::string config_canonical(const RuntimeConfig & config);

// -----------------------------------------------------------------------------
// Attention-aware plan
// -----------------------------------------------------------------------------

struct RuntimeUnitAssignment {
    kvap::KvPolicyUnitId id{};
    std::string codec_id;
    std::string family;
    bool lossless = false;
    bool pinned_lossless = false;
    bool attention_critical = false;

    uint64_t encoded_bytes = 0;
    uint64_t raw_bytes = 0;
    double error = 0.0;
    double softmax_kl = 0.0;
    double output_relative_error = 0.0;
    double topk_retention = 0.0;
};

struct RuntimeControl {
    std::string id; // uniform, static, best-single, uniform-kvre, static-kvre, ...
    Status status;
    uint64_t bytes = 0;
    bool under_budget = false;
    double error = 0.0;
    double softmax_kl = 0.0;
    double output_relative_error = 0.0;
    double topk_retention = 0.0;
    std::vector<std::string> codec_per_unit;
};

struct RuntimePlan {
    Status status;
    std::string token;
    std::string allocator;
    std::string fixture_label = kSyntheticLabel;
    std::string data_provenance = kSyntheticLabel;
    std::string query_provenance = kSyntheticLabel;

    uint32_t layers = 0;
    uint32_t heads = 0;
    uint32_t units = 0;
    uint32_t tokens_per_page = 0;
    uint32_t top_k = 0;

    uint64_t raw_bytes = 0;
    uint64_t budget_bytes = 0;
    uint64_t planned_bytes = 0;
    double byte_ratio = 0.0;
    double target_ratio = 0.0;
    bool budget_satisfied = false;

    bool symmetric_table = false;
    bool degraded_to_uniform = false;
    bool informative = false;
    bool win_claimed = false;
    bool deletion_free = true;

    uint32_t pinned_lossless_units = 0;
    uint32_t attention_critical_units = 0;

    double mean_error = 0.0;
    double mean_softmax_kl = 0.0;
    double mean_output_relative_error = 0.0;
    double mean_topk_retention = 0.0;

    std::vector<RuntimeUnitAssignment> assignments;
    std::vector<RuntimeControl> controls;

    std::string planner_plan_sha256;
    std::string planner_receipt_sha256;

    std::string plan_canonical_json;
    std::string plan_sha256;
    std::string receipt_json;
    std::string receipt_sha256;
};

RuntimePlan plan_attention(const kvae::AttentionInput & input,
                           const RuntimeConfig & config = {});

std::string plan_canonical_json(const RuntimePlan & plan);
std::string plan_sha256(const RuntimePlan & plan);
std::string plan_receipt_json(const RuntimePlan & plan);
std::string plan_receipt_sha256(const RuntimePlan & plan);
bool verify_plan_receipt(const RuntimePlan & plan);
StatusCode plan_integrity_status(const RuntimePlan & plan,
                                 std::string * reason = nullptr);

std::string sha256_hex(const std::string & bytes);

// -----------------------------------------------------------------------------
// Ownership / cache API
// -----------------------------------------------------------------------------

// Access identity. Rights default to read+decode; unknown bits are rejected.
struct AccessContext {
    kvguard::OwnerKey owner;
    uint64_t rights = kvguard::kRightRead | kvguard::kRightDecode;
};

struct PageKey {
    uint32_t layer = 0;
    uint32_t head = 0;
    uint32_t page = 0;

    bool operator==(const PageKey & other) const noexcept {
        return layer == other.layer && head == other.head && page == other.page;
    }
    bool operator!=(const PageKey & other) const noexcept {
        return !(*this == other);
    }
    bool operator<(const PageKey & other) const noexcept {
        if (layer != other.layer) return layer < other.layer;
        if (head != other.head) return head < other.head;
        return page < other.page;
    }
};

struct StoreResult {
    Status status;
    bool replaced = false;
    std::string codec_id;
    bool lossless = false;
    uint32_t tokens = 0;
    uint32_t dim = 0;
    uint64_t raw_bytes = 0;
    uint64_t codec_wire_bytes = 0;
    uint64_t envelope_bytes = 0;
    double rel_error = 0.0;
    std::string envelope_sha256;
    uint64_t paged_page_id = 0;
};

struct GetResult {
    Status status;
    bool hit = false;         // served from hot decoded tier
    bool miss = false;        // hot tier did not hold the page
    bool fault = false;       // hot miss triggered cold decompression
    bool prefetched = false;  // hot entry was warmed by prefetch
    bool decompressed = false; // cold codec decode ran on this call
    uint64_t modeled_ticks = 0;
    uint32_t tokens = 0;
    uint32_t dim = 0;
    std::vector<float> keys;   // [tokens][dim]
    std::vector<float> values; // [tokens][dim]
};

struct PageInfo {
    PageKey key;
    kvguard::OwnerKey owner;
    uint64_t session_tag = 0;
    uint64_t rights = 0;
    std::string codec_id;
    bool lossless = false;
    bool hot = false;
    uint32_t pin_count = 0;
    bool pinned = false;
    bool attention_critical = false;
    bool prefetched = false;
    uint32_t tokens = 0;
    uint32_t dim = 0;
    uint64_t raw_bytes = 0;
    uint64_t codec_wire_bytes = 0;
    uint64_t envelope_bytes = 0;
    double rel_error = 0.0;
    uint64_t checksum = 0;
    std::string envelope_sha256;
    uint64_t paged_page_id = 0;
};

struct RuntimeMetrics {
    // Cold store.
    uint64_t stores = 0;
    uint64_t store_rejections = 0;
    uint64_t replacements = 0;
    uint64_t duplicate_rejections = 0;

    // Requests / hot cache.
    uint64_t requests = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t hot_faults = 0;
    uint64_t hot_insertions = 0;
    uint64_t evictions = 0;
    uint64_t pinned_protections = 0;
    uint64_t attention_critical_protections = 0;

    // Cold decompression.
    uint64_t decompress_calls = 0;
    uint64_t decompress_failures = 0;
    uint64_t guard_rejections = 0;
    uint64_t tamper_detections = 0;

    // Deterministic prefetch.
    uint64_t prefetch_requests = 0;
    uint64_t prefetch_fills = 0;
    uint64_t prefetch_used = 0;
    uint64_t prefetch_wasted = 0;

    // Gauges.
    uint64_t pages_live = 0;
    uint64_t hot_pages = 0;
    uint64_t hot_bytes = 0;
    uint64_t peak_hot_bytes = 0;
    uint64_t raw_bytes = 0;
    uint64_t codec_wire_bytes = 0;
    uint64_t compressed_cold_bytes = 0;
    uint64_t decoded_backing_bytes = 0;
    double cold_compression_ratio = 0.0; // raw / compressed cold

    // Deterministic modeled ticks (not wall clock).
    uint64_t modeled_ticks = 0;
};

struct TenantMetrics {
    std::string tenant;
    uint64_t pages = 0;
    uint64_t raw_bytes = 0;
    uint64_t compressed_cold_bytes = 0;
    uint64_t requests = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t decompressions = 0;
    uint64_t errors = 0;
    uint64_t stores = 0;
};

struct Receipt {
    std::string canonical;
    std::string sha256;
};

struct CreateResult {
    Status status;
    std::unique_ptr<class AttentionKvRuntime> runtime;
};

// -----------------------------------------------------------------------------
// Runtime cache manager
// -----------------------------------------------------------------------------
class AttentionKvRuntime {
public:
    ~AttentionKvRuntime();
    AttentionKvRuntime(const AttentionKvRuntime &) = delete;
    AttentionKvRuntime & operator=(const AttentionKvRuntime &) = delete;
    AttentionKvRuntime(AttentionKvRuntime &&) = delete;
    AttentionKvRuntime & operator=(AttentionKvRuntime &&) = delete;

    static CreateResult create(const RuntimeConfig & config,
                               uint32_t layers, uint32_t heads,
                               uint32_t tokens, uint32_t dim);

    const RuntimeConfig & config() const;
    uint32_t layers() const;
    uint32_t heads() const;
    uint32_t tokens() const;
    uint32_t dim() const;
    uint32_t tokens_per_page() const;
    uint32_t pages_per_unit() const;

    // ---- compressed cold ingest ------------------------------------------
    StoreResult store_page(const AccessContext & access, const PageKey & key,
                           const std::vector<float> & keys,
                           const std::vector<float> & values,
                           const std::string & codec_id,
                           bool pin = false,
                           bool attention_critical = false,
                           bool replace = false);

    // ---- hot tier access --------------------------------------------------
    GetResult get_page(const AccessContext & access, const PageKey & key);
    Status prefetch_page(const AccessContext & access, const PageKey & key);
    Status prefetch_lookahead(const AccessContext & access, const PageKey & base,
                              uint32_t count = 0,
                              uint32_t * out_prefetched = nullptr);

    // ---- retention --------------------------------------------------------
    Status pin_page(const AccessContext & access, const PageKey & key);
    Status unpin_page(const AccessContext & access, const PageKey & key);
    Status set_attention_critical(const AccessContext & access,
                                  const PageKey & key, bool critical);
    Status clear_hot(); // clears decoded hot pages only; cold records persist

    // ---- lifecycle / inspection ------------------------------------------
    void close();
    bool closed() const;
    bool contains(const AccessContext & access, const PageKey & key) const;
    Status page_info(const AccessContext & access, const PageKey & key,
                     PageInfo & out) const;

    const RuntimeMetrics & metrics() const;
    std::map<std::string, TenantMetrics> tenant_metrics() const;

    std::string canonical_state() const;
    std::string state_digest() const;
    Receipt receipt() const;

    // ---- adversarial fixture seam (audit / tests only) ---------------------
    const std::vector<uint8_t> * debug_envelope(const AccessContext & access,
                                                const PageKey & key) const;
    // Replaces the stored KVG1 envelope. When update_record_metadata is true,
    // the runtime record checksum/SHA/length are recomputed from the new bytes
    // (coherent-but-malicious tamper); when false the old metadata is kept
    // (bit tamper). Never validates the envelope.
    bool debug_replace_envelope(const AccessContext & access, const PageKey & key,
                                std::vector<uint8_t> envelope,
                                bool update_record_metadata);

private:
    AttentionKvRuntime();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// -----------------------------------------------------------------------------
// Synthetic long-context end-to-end cache simulation
// -----------------------------------------------------------------------------

struct StrategyMetrics {
    Status status;
    std::string token;
    std::string id; // attention-aware, uniform, static, best-single, uniform-kvre, ...
    std::string fixture_label = kSyntheticLabel;
    std::string data_provenance = kSyntheticLabel;
    std::string query_provenance = kSyntheticLabel;

    uint32_t layers = 0;
    uint32_t heads = 0;
    uint32_t units = 0;
    uint32_t tokens = 0;
    uint32_t dim = 0;
    uint32_t queries = 0;
    uint32_t tokens_per_page = 0;
    uint32_t pages_per_unit = 0;

    uint64_t raw_bytes = 0;
    uint64_t budget_bytes = 0;
    uint64_t planned_unit_bytes = 0;
    uint64_t codec_wire_bytes = 0;
    uint64_t cold_stored_bytes = 0;
    bool budget_satisfied = false;
    double byte_ratio = 0.0; // raw / cold_stored

    // End-to-end attention output metrics (from reconstructed KV through R240
    // exact attention trace).
    double mean_softmax_kl = 0.0;
    double mean_topk_overlap = 0.0;
    double mean_topk_retention = 0.0;
    double v_output_relative_error = 0.0;
    double key_relative_frobenius = 0.0;
    double value_relative_frobenius = 0.0;

    // Cache metrics.
    uint64_t requests = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t hot_faults = 0;
    uint64_t decompress_calls = 0;
    uint64_t evictions = 0;
    uint64_t pinned_protections = 0;
    uint64_t attention_critical_protections = 0;
    uint64_t prefetch_requests = 0;
    uint64_t prefetch_fills = 0;
    uint64_t prefetch_used = 0;
    uint64_t prefetch_wasted = 0;
    uint64_t guard_rejections = 0;
    uint64_t tamper_detections = 0;
    uint64_t modeled_ticks = 0;
    uint64_t hot_pages_live = 0;
    uint64_t peak_hot_bytes = 0;

    std::vector<std::string> codec_per_unit;
};

struct ControlComparison {
    std::string control_id;
    bool better_kl = false;
    bool better_output = false;
    bool better_topk = false;
    bool strict_win = false;
};

struct SimulationReport {
    Status status;
    std::string token;
    std::string fixture_label = kSyntheticLabel;
    std::string data_provenance = kSyntheticLabel;
    std::string query_provenance = kSyntheticLabel;

    uint32_t layers = 0;
    uint32_t heads = 0;
    uint32_t units = 0;
    uint32_t tokens = 0;
    uint32_t dim = 0;
    uint32_t queries = 0;
    uint32_t tokens_per_page = 0;
    uint32_t pages_per_unit = 0;

    uint64_t raw_bytes = 0;
    uint64_t budget_bytes = 0;

    bool attention_aware_win_claimed = false;
    bool budget_equal_for_all_strategies = true;
    bool deletion_free = true;

    std::vector<StrategyMetrics> strategies;
    std::vector<ControlComparison> comparisons;

    std::string plan_sha256;
    std::string plan_receipt_sha256;
    std::string report_canonical_json;
    std::string report_sha256;
    std::string receipt_json;
    std::string receipt_sha256;
};

SimulationReport simulate_long_context(const kvae::AttentionInput & input,
                                       const RuntimeConfig & config = {});

std::string report_canonical_json(const SimulationReport & report);
std::string report_sha256(const SimulationReport & report);
std::string report_receipt_json(const SimulationReport & report);
std::string report_receipt_sha256(const SimulationReport & report);
bool verify_report_receipt(const SimulationReport & report);
StatusCode report_integrity_status(const SimulationReport & report,
                                   std::string * reason = nullptr);

} // namespace kvrt
} // namespace cyber_llama
