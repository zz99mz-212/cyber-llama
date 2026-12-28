// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module model_shard_plan; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#pragma once

// -----------------------------------------------------------------------------
// cyber-llama deterministic model shard / offload placement planner prototype
// (clean-room, R168).
//
// This is a standalone, model-agnostic C++17 prototype. It consumes bounded
// descriptors of model layers/tensors and of device tiers (GPU VRAM / CPU RAM
// with headroom, KV reserve and scratch) and produces a deterministic
// per-layer / per-expert-shard placement plan.
//
// Properties enforced by this module:
//   * dtype/quant byte accounting (explicit byte sizes win; element counts are
//     converted with saturating packed-size arithmetic);
//   * two-pool device accounting: weight pool = capacity - headroom - scratch -
//     KV reserve, plus a KV pool = KV reserve (when the reserve is zero, KV is
//     charged to the weight pool);
//   * layer-contiguity: every device owns one contiguous run of layer indices
//     (a pinned layer that would reopen a closed device is a typed RED);
//   * attention + KV co-location, shared final-pass layers co-located with the
//     output layer, embedding/output placement preferences, MoE expert shards
//     split across devices, a per-device expert cap and layer cap;
//   * host-storage / device-execution staging (spill or prefetch-streamed) when
//     VRAM is exhausted but CPU RAM and GPU scratch are available, with an
//     explicit per-forward-pass + initial-load transfer budget;
//   * fail-closed typed status: NODATA for missing / non-finite / out-of-range /
//     oversized / duplicate / impossible-capacity input, RED for unsatisfiable
//     placement constraints, transfer-budget exhaustion and placement failure;
//   * deterministic canonical JSON for both input and plan, SHA-256 binding,
//     and digest/consistency verification (tamper detection);
//   * a matched naive all-or-nothing offload control (`plan_all_or_nothing`)
//     using the same validation, accounting and receipt machinery.
//
// There is NO randomness, wall clock, filesystem, network, llama/ggml header,
// GPU driver or external library dependency. All arithmetic is classical scalar
// CPU logic. Latency/cost figures are ESTIMATES derived from caller-supplied
// bandwidth/latency/cost hints, not measurements. No quantum, plasma or
// physical-spacetime claim is made. Test fixtures in the accompanying unit test
// are SYNTHETIC.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace model_shard_plan {

inline constexpr uint32_t kSchemaVersion = 1u;
inline constexpr uint32_t kHardMaxLayers = 1024u;
inline constexpr uint32_t kHardMaxDevices = 16u;
inline constexpr uint32_t kHardMaxExpertsPerLayer = 4096u;
inline constexpr size_t kMaxNameBytes = 128u;
inline constexpr uint64_t kHardMaxBytes = (uint64_t{1} << 60);

// "classical-cpu-deterministic" (explicitly contains no quantum claim).
const char * execution_class() noexcept;
// Audit note stating the synthetic/estimate scope and classical-only claim.
const char * scope_note() noexcept;

// ---------------------------------------------------------------------------
// Status / typed tokens
// ---------------------------------------------------------------------------
//
// NODATA:<reason>  - descriptor missing, malformed, oversized or the aggregate
//                    capacity budget is impossible.
// RED:<reason>     - descriptors are valid but the placement constraints cannot
//                    be satisfied (conflict), the transfer budget is exceeded,
//                    or the deterministic placement pass failed.

enum class Status : int32_t {
    Ok = 0,
    RedConstraintConflict = 1,
    RedTransferBudgetExceeded = 2,
    RedPlacementFailed = 3,
    NoDataEmptyModel = -1,
    NoDataNoDevice = -2,
    NoDataInvalidConfig = -3,
    NoDataMissingField = -4,
    NoDataNonFinite = -5,
    NoDataOutOfRange = -6,
    NoDataOversized = -7,
    NoDataDuplicateId = -8,
    NoDataInsufficientCapacity = -9,
};

const char * status_name(Status status) noexcept;
// Stable token: "OK", "RED:<reason>" or "NODATA:<reason>".
const char * status_token(Status status) noexcept;
bool status_is_ok(Status status) noexcept;
bool status_is_red(Status status) noexcept;
bool status_is_nodata(Status status) noexcept;

// ---------------------------------------------------------------------------
// Descriptor enums
// ---------------------------------------------------------------------------

enum class DeviceKind : int32_t { Gpu = 0, Cpu = 1 };
const char * device_kind_name(DeviceKind kind) noexcept;

enum class LayerKind : int32_t {
    Embedding = 0,
    Attention = 1,
    Ssm = 2,
    Moe = 3,
    Dense = 4,
    Norm = 5,
    Output = 6,
};
const char * layer_kind_name(LayerKind kind) noexcept;

enum class DType : int32_t { F32 = 0, F16 = 1, Bf16 = 2, Q8 = 3, Q4 = 4, Q2 = 5 };
const char * dtype_name(DType dtype) noexcept;
// Element width in bits (0 for an unknown enum value).
uint32_t dtype_bits(DType dtype) noexcept;
// ceil(elements * bits / 8), overflow-saturating: a result greater than
// kHardMaxBytes means the descriptor is oversized.
uint64_t packed_bytes(uint64_t elements, DType dtype) noexcept;

enum class DevicePreference : int32_t { Auto = 0, ForceCpu = 1, ForceGpu = 2 };
const char * device_preference_name(DevicePreference pref) noexcept;

enum class PlacementAction : int32_t { Resident = 0, Spill = 1, Stream = 2 };
const char * placement_action_name(PlacementAction action) noexcept;

// ---------------------------------------------------------------------------
// Input schema
// ---------------------------------------------------------------------------

struct DeviceSpec {
    std::string id;
    DeviceKind kind = DeviceKind::Gpu;
    uint64_t capacity_bytes = 0;
    uint64_t headroom_bytes = 0;   // runtime reserve, never allocatable
    uint64_t kv_reserve_bytes = 0; // KV-cache pool carved out of capacity
    uint64_t scratch_bytes = 0;    // staging/workspace, never holds weights
    double bandwidth_gbps = 0.0;   // finite, > 0 (GB/s = 1e9 bytes/s)
    double latency_us = 0.0;       // finite, >= 0, per-transfer fixed cost hint
    double cost_per_gb = 0.0;      // finite, >= 0, relative cost hint
    uint32_t tier_priority = 0;    // lower = preferred within a device kind
};

// For MoE layers, weight_bytes is the NON-expert portion; the expert portion is
// expert_count * expert_bytes. Total layer weight = weight_bytes +
// expert_count * expert_bytes. KV bytes are only valid on Attention layers.
struct LayerSpec {
    std::string name;
    uint32_t layer_index = 0;
    LayerKind kind = LayerKind::Dense;
    DType dtype = DType::F16;
    uint64_t elements = 0;     // optional parameter count (weight_bytes == 0)
    uint64_t weight_bytes = 0; // explicit non-expert weight bytes
    uint64_t kv_elements = 0;  // optional KV element count (kv_bytes == 0)
    uint64_t kv_bytes = 0;     // explicit KV bytes (Attention only)
    uint32_t expert_count = 0; // MoE only
    uint64_t expert_elements = 0;
    uint64_t expert_bytes = 0; // per expert
    std::string group;         // non-empty: co-locate all members on one device
    int32_t pinned_device = -1; // -1 = auto, else index into Input::devices
    bool shared_across_final_pass = false;
};

struct Constraints {
    // This prototype always co-locates an attention layer with its KV bytes.
    // Setting this false is rejected as NODATA:invalid-config, never ignored.
    bool keep_attention_with_kv = true;
    // Auto = no constraint; ForceCpu/ForceGpu make the placement a hard
    // constraint (an unsatisfiable preference is a typed RED).
    DevicePreference embedding_device = DevicePreference::Auto;
    DevicePreference output_device = DevicePreference::Auto;
    // Output layer and shared-final-pass layers are one co-located group.
    bool final_pass_shared_with_output = true;
    bool allow_moe_expert_split = true;
    uint32_t max_experts_per_device = 0; // 0 = unlimited
    uint32_t max_layers_per_device = 0;  // 0 = unlimited
    bool require_layer_contiguity = true;
    bool allow_spill = true;  // host storage + device execution allowed
    bool allow_stream = true; // prefetch-overlapped variant of spill
    // Prefer device execution from host storage over plain CPU execution when
    // VRAM is exhausted and scratch is available.
    bool prefer_gpu_execution = true;
    // Applied to initial_load_bytes + per_pass_transfer_bytes. 0 = unlimited.
    uint64_t max_transfer_bytes = 0;
    double cpu_compute_factor = 4.0; // finite, > 0
    double gpu_compute_factor = 0.1; // finite, > 0
};

struct Config {
    uint64_t seed = 0; // bound into the receipt; ordering is canonical anyway
    Constraints constraints;
};

struct Input {
    Config config;
    std::vector<DeviceSpec> devices;
    std::vector<LayerSpec> layers;
};

// ---------------------------------------------------------------------------
// Plan output
// ---------------------------------------------------------------------------

struct ShardAssignment {
    uint32_t layer_index = 0;
    std::string layer_name;
    LayerKind kind = LayerKind::Dense;
    // Execution device (where the shard computes).
    uint32_t device_index = 0;
    std::string device_id;
    // Storage device (equal to device_index for Resident; a CPU device for
    // Spill/Stream).
    uint32_t storage_device_index = 0;
    std::string storage_device_id;
    PlacementAction action = PlacementAction::Resident;
    // Expert range [expert_begin, expert_end); [0,0) for non-MoE shards.
    uint32_t expert_begin = 0;
    uint32_t expert_end = 0;
    uint64_t weight_bytes = 0;
    uint64_t kv_bytes = 0;
};

struct DeviceLoad {
    uint32_t device_index = 0;
    std::string device_id;
    DeviceKind kind = DeviceKind::Gpu;
    uint64_t weight_capacity_bytes = 0;
    uint64_t kv_capacity_bytes = 0;
    uint64_t weights_used_bytes = 0;
    uint64_t kv_used_bytes = 0;
    uint64_t staging_used_bytes = 0;
    uint64_t staged_storage_bytes = 0; // part of weights_used for Spill/Stream
    uint32_t shard_count = 0;
    uint32_t resident_shards = 0;
    uint32_t spill_shards = 0;
    uint32_t stream_shards = 0;
    double utilization = 0.0; // weights_used / weight_capacity (0 when cap == 0)
};

struct StreamSegment {
    uint32_t order = 0;
    uint32_t layer_index = 0;
    uint32_t storage_device_index = 0;
    uint32_t execution_device_index = 0;
    PlacementAction action = PlacementAction::Stream;
    uint64_t bytes = 0;
    double transfer_us = 0.0;
    bool prefetch = false; // false for the first copy in a pipeline
};

struct Plan {
    uint32_t schema_version = kSchemaVersion;
    bool synthetic = true;
    std::string execution_class = "classical-cpu-deterministic";
    std::string control = "planner"; // or "all-or-nothing-offload"
    Status status = Status::NoDataEmptyModel;
    std::string reason = "NODATA:empty-model";
    bool feasible = false;
    uint32_t device_count = 0;
    uint32_t layer_count = 0;
    uint32_t unit_count = 0;
    uint32_t shard_count = 0;
    uint32_t devices_used = 0;
    uint32_t gpu_devices_used = 0;
    uint64_t total_weight_bytes = 0;
    uint64_t total_kv_bytes = 0;
    uint64_t total_model_bytes = 0;
    uint64_t total_effective_capacity_bytes = 0;
    uint64_t gpu_capacity_bytes = 0;
    uint64_t cpu_capacity_bytes = 0;
    uint64_t resident_bytes = 0;
    uint64_t spill_bytes = 0;
    uint64_t stream_bytes = 0;
    uint64_t initial_load_bytes = 0;
    uint64_t per_pass_transfer_bytes = 0;
    uint64_t estimated_vram_bytes = 0;
    uint64_t estimated_ram_bytes = 0;
    double estimated_transfer_us = 0.0;
    double estimated_latency_us = 0.0;
    double estimated_cost = 0.0;
    double gpu_weight_utilization = 0.0;
    bool transfer_budget_limited = false;
    bool has_spill = false;
    bool has_stream = false;
    std::vector<DeviceLoad> device_loads;
    std::vector<ShardAssignment> assignments;
    std::vector<StreamSegment> streaming;
    std::string input_sha256;
    std::string plan_sha256;
};

// ---------------------------------------------------------------------------
// Planning
// ---------------------------------------------------------------------------

// Deterministic shard/offload placement. Never throws for caller-controlled
// content; malformed or unsatisfiable input yields a typed status.
Plan plan(const Input & input);

// Matched naive all-or-nothing offload control: the same validation and
// receipt machinery, but every layer must fit on ONE device (GPU if possible,
// else CPU) with no split, spill or streaming.
Plan plan_all_or_nothing(const Input & input);

// ---------------------------------------------------------------------------
// Hashing / verification
// ---------------------------------------------------------------------------

// Lowercase 64-character SHA-256 hex digest (self-contained FIPS 180-4).
std::string sha256_hex(std::string_view data);

// Canonical SHA-256 of the full descriptor set bound to the control kind
// ("planner" or "all-or-nothing-offload").
std::string compute_input_sha256(const Input & input,
                                 std::string_view control = "planner");

// Canonical JSON preimage of the plan (all fields except plan_sha256).
std::string canonical_plan_json(const Plan & plan);

// SHA-256 of canonical_plan_json(plan).
std::string compute_plan_sha256(const Plan & plan);

// Verify the plan digest, status/reason/feasibility agreement and the internal
// load/assignment/stream consistency.
bool verify_plan(const Plan & plan, std::string * error = nullptr);

// Verify the plan digest and that the plan's input_sha256 matches the supplied
// input (recomputed for plan.control).
bool verify_plan(const Plan & plan, const Input & input,
                 std::string * error = nullptr);

// ---------------------------------------------------------------------------
// Matched control comparison
// ---------------------------------------------------------------------------

struct Comparison {
    bool planner_feasible = false;
    bool control_feasible = false;
    uint64_t planner_gpu_resident_bytes = 0;
    uint64_t control_gpu_resident_bytes = 0;
    uint64_t planner_resident_bytes = 0;
    uint64_t control_resident_bytes = 0;
    uint64_t planner_transfer_bytes = 0;
    uint64_t control_transfer_bytes = 0;
    double planner_latency_us = 0.0;
    double control_latency_us = 0.0;
    double latency_speedup = 0.0; // control / planner when planner > 0
    int64_t vram_delta_bytes = 0; // planner - control (VRAM footprint)
    std::string verdict;
};

Comparison compare_plans(const Plan & planner, const Plan & control);

} // namespace model_shard_plan
} // namespace cyber_llama
