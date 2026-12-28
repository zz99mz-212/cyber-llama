#pragma once

// -----------------------------------------------------------------------------
// Compressed multi-hop / nextgen synthetic runner prototype (R259).
//
// Clean-room, deterministic, purely classical CPU composition of existing
// cyber-llama prototypes:
//
//   synthetic task -> hop_compiler plan
//     -> multi_hop latent executor over synthetic layers + KV blocks
//        (KV codec via kv_error_compensation, workspace carry via working_memory)
//     -> knowledge_router evidence/citation/grounded answer
//     -> adaptive_halt verifier/halt decision
//     -> combined SHA-256 receipt + matched controls.
//
// Every fixture here is SYNTHETIC: no weights are loaded, no live model is
// called, no network/GPU/filesystem I/O happens, and no wall clock is read.
// This is not a quantum or physical-spacetime mechanism; all arithmetic is
// scalar IEEE-754 on the CPU.
//
// Fail-closed law: a missing, unhealthy or tampered component yields a typed
// "NODATA:<reason>" / "RED:<reason>" receipt with an empty final answer. The
// runner never fabricates evidence, citations or a confidence value.
// -----------------------------------------------------------------------------

#include "cyber_llama/adaptive_halt.hpp"
#include "cyber_llama/hop_compiler.hpp"
#include "cyber_llama/knowledge_router.hpp"
#include "cyber_llama/multi_hop.hpp"
#include "cyber_llama/working_memory.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace cmh {

// "classical-cpu-deterministic-synthetic" (contains no quantum claim).
const char * execution_class() noexcept;
// Explicit scope statement for receipts/reports.
const char * scope_note() noexcept;

// Hard KV ratio ceiling shared with hop_compiler/multi_hop (Plan 48/50 law).
constexpr double kHardMaxKvRatio = 1.25;

// -----------------------------------------------------------------------------
// 1. Typed status
// -----------------------------------------------------------------------------

enum class Status : int32_t {
    Ok                  = 0,
    InvalidRequest      = -1, // malformed request/config
    PlanRejected        = -2, // hop_compiler RED/NODATA
    ExecutorRejected    = -3, // synthetic layer/KV readout failure
    KvPolicyRejected    = -4, // codec config invalid
    KvBudgetExceeded    = -5, // effective/raw ratio > max_ratio or byte budget
    KvErrorFloor        = -6, // codec reconstruction error > error floor
    WorkingMemoryRejected = -7,
    MultiHopFailed      = -8, // multi_hop guards/budget/executor refused
    HaltRejected        = -9, // adaptive_halt abstained or continued
    EvidenceRejected    = -10, // router/grounding refused
    MissingComponent    = -11, // NODATA: a required component was absent
    UnhealthyComponent  = -12, // RED: a component reported an unhealthy state
    IntegrityFailed     = -13, // receipt/digest verification failed
};

const char * status_name(Status status) noexcept;
// Stable token: "OK", "NODATA:<reason>" or "RED:<reason>".
std::string status_token(Status status);

// Components that can be disabled/unhealthy for fail-closed tests.
enum class Component : uint32_t {
    HopCompiler = 0,
    MultiHop,
    KvCodec,
    WorkingMemory,
    KnowledgeAdapter,
    AdaptiveHalt,
};

const char * component_name(Component component) noexcept;

// -----------------------------------------------------------------------------
// 2. Synthetic multi-hop retrieval task
// -----------------------------------------------------------------------------

// Chain fact: facts[i].object == facts[i+1].subject.
struct SyntheticFact {
    std::string subject;
    std::string relation;
    std::string object;
};

struct SyntheticTask {
    std::string name;
    std::vector<SyntheticFact> facts;
    std::string start_entity;
    std::string question;
    std::string expected_answer;

    uint32_t expected_hops() const {
        return static_cast<uint32_t>(facts.size());
    }
};

// Deterministic 3-hop chain fixture (synthetic knowledge graph only).
SyntheticTask make_default_synthetic_task();

// Deterministic entity/relation embeddings (unit norm, near-orthogonal).
std::vector<double> entity_vector(uint32_t entity_index, uint32_t dim);
std::vector<double> relation_vector(uint32_t relation_index, uint32_t dim);

// -----------------------------------------------------------------------------
// 3. Synthetic model, KV compression and working-memory policy
// -----------------------------------------------------------------------------

struct SyntheticModelConfig {
    uint32_t latent_dim        = 16;
    uint32_t kv_tokens         = 8;  // max associative KV tokens (chain facts)
    uint32_t kv_dim            = 16; // must equal latent_dim
    double   attention_scale   = 0.0; // 0 => 16/sqrt(kv_dim) sharpened toy attention
    double   residual_mix      = 0.10;
    uint64_t seed              = 0x5EEDC0DEULL;
};

struct KvCompressionPolicy {
    bool     enabled            = true;
    uint8_t  bits               = 8;   // kv_error_compensation ladder
    uint32_t block_size         = 32;
    float    gain               = 1.0f;
    float    decay              = 1.0f;
    bool     dither             = false;
    bool     auto_fallback      = true;
    // Hard effective/raw ratio cap; must be in [1.0, kHardMaxKvRatio].
    double   max_ratio          = kHardMaxKvRatio;
    // 0 => unbounded; otherwise effective bytes must stay <= byte_budget.
    uint64_t byte_budget        = 0;
    // Error floor: per-block relative Frobenius error must stay below this.
    double   max_relative_error = 0.05;
};

struct WorkingMemoryPolicy {
    bool                   enabled = false;
    working_memory::Config config;
    double                 blend         = 0.10; // weight of retrieved state
    double                 min_similarity = 0.90;
};

struct HaltPolicy {
    bool     enabled       = true;
    bool     calibrated    = true;  // false => matched static uncalibrated control
    double   target_risk   = 0.25;
    uint32_t min_hops      = 1;
    uint32_t max_hops      = 0;     // 0 => planned hops
    bool     require_halt  = true;  // decide() must return Halt
};

// -----------------------------------------------------------------------------
// 4. Request
// -----------------------------------------------------------------------------

enum class ControlMode : uint32_t {
    Full          = 0, // compressed multi-hop + working memory + adaptive halt
    SingleHop     = 1, // matched control: plan/hops forced to one
    NoCompression = 2, // matched control: raw KV (no codec/working memory)
    StaticHalt    = 3, // matched control: uncalibrated static halt decision
};

const char * control_mode_name(ControlMode mode) noexcept;

struct RunnerRequest {
    SyntheticTask task = make_default_synthetic_task();

    hop_compiler::ModelDescriptor descriptor;
    hop_compiler::CompileRequest compile;

    multi_hop::GuardConfig  guards;
    multi_hop::HaltConfig   multi_hop_halt; // min/max overwritten from the plan
    multi_hop::KvBudgetMetadata kv_budget;  // plan-level metadata budget

    SyntheticModelConfig model;
    KvCompressionPolicy  kv;
    WorkingMemoryPolicy  working_memory;
    HaltPolicy           halt;

    knowledge::RouterConfig router;
    knowledge::AnswerPolicy answer;

    ControlMode control = ControlMode::Full;
    std::vector<Component> disabled_components;
    std::vector<Component> unhealthy_components;

    // Adapter fault injection: when true one evidence text hash is rewritten
    // so the router must reject it as tampered.
    bool tamper_evidence = false;
    uint64_t now_ns = 1000000ULL;
};

// -----------------------------------------------------------------------------
// 5. Receipt
// -----------------------------------------------------------------------------

struct HopKvRecord {
    uint32_t    hop        = 0;
    uint32_t    window     = 0;
    uint32_t    layers     = 0;
    uint32_t    tokens     = 0;
    uint32_t    dim        = 0;
    uint64_t    raw_bytes  = 0;
    uint64_t    wire_bytes = 0;
    uint64_t    wm_bytes   = 0;
    double      rel_error  = 0.0;
    double      max_abs_error = 0.0;
    bool        lossless   = true;
    bool        codec_ok   = true;
    std::string codec_status = "OK";
};

struct CompressionStats {
    uint64_t raw_bytes      = 0;
    uint64_t wire_bytes     = 0;
    uint64_t wm_bytes       = 0;
    uint64_t effective_bytes = 0;
    double   ratio          = 1.0; // effective / raw
    double   max_rel_error  = 0.0;
    uint32_t blocks         = 0;
    bool     within_ratio   = true;
    bool     within_budget  = true;
    bool     within_error_floor = true;
};

struct RunnerReceipt {
    bool        synthetic = true;
    std::string execution_class;
    Status      status = Status::InvalidRequest;
    std::string reason = "NODATA:missing-request";
    std::string failed_stage;
    ControlMode control = ControlMode::Full;
    std::string control_name;

    // Hop compiler.
    hop_compiler::Status plan_status = hop_compiler::Status::InvalidDescriptor;
    std::string plan_reason = "RED:invalid-descriptor";
    std::string plan_digest;
    uint32_t    planned_hops = 0;

    // Multi-hop execution.
    multi_hop::Status multi_hop_status = multi_hop::Status::InvalidArgument;
    std::string       multi_hop_reason;
    uint32_t          hops_executed = 0;
    bool              halted_early = false;
    std::string       multi_hop_receipt_sha256;
    std::vector<double>   final_latent;
    std::vector<uint32_t> resolved_entities; // per executed hop
    std::vector<std::string> resolved_names;
    bool     resolution_correct = false;
    uint32_t matched_claims = 0;
    uint32_t total_claims = 0;
    uint32_t expected_claims = 0;
    double   quality_score = 0.0; // matched / expected claims, in [0,1]
    uint64_t compute_units = 0;   // synthetic layer evaluations
    uint32_t compute_hops  = 0;

    CompressionStats compression;
    std::vector<HopKvRecord> kv_records;
    bool     working_memory_used = false;
    uint64_t working_memory_bytes = 0;
    double   working_memory_max_rel_error = 0.0;

    // Adaptive halt / verifier gate.
    adaptive_halt::Status       halt_status = adaptive_halt::Status::NoDataInvalidConfig;
    adaptive_halt::DecisionKind halt_kind = adaptive_halt::DecisionKind::Abstain;
    std::string halt_reason;
    std::string halt_decision_sha256;
    bool        halt_accepted = false;

    // Knowledge routing / grounded answer.
    std::string query_digest;
    std::string routing_digest;
    std::string answer_digest;
    bool        grounded = false;
    std::string answer_overall = "NODATA";
    std::string answer_text;
    std::vector<std::string> citations;
    std::vector<std::string> nodata;
    std::vector<std::string> conflicts;

    // Combined deterministic receipt.
    std::string canonical_json;
    std::string receipt_sha256;
};

// Runs the synthetic compressed multi-hop pipeline. Always returns a fully
// populated receipt (including typed failures) with canonical_json/receipt_sha256.
RunnerReceipt run_compressed_multihop(const RunnerRequest & request);

std::string canonical_json_for(const RunnerReceipt & receipt);
bool        verify_receipt(const RunnerReceipt & receipt);
std::string sha256_hex(const std::string & text);

// -----------------------------------------------------------------------------
// 6. Matched controls (single-hop / no-compression / static halt)
// -----------------------------------------------------------------------------

struct Comparison {
    RunnerReceipt full;
    RunnerReceipt single_hop;
    RunnerReceipt no_compression;
    RunnerReceipt static_halt;

    double full_quality       = 0.0;
    double single_hop_quality = 0.0;
    double no_compression_quality = 0.0;
    double static_halt_quality = 0.0;

    uint64_t full_bytes       = 0;
    uint64_t no_compression_bytes = 0;
    uint64_t full_compute     = 0;
    uint64_t no_compression_compute = 0;
    uint64_t single_hop_compute = 0;

    bool   quality_retained   = false; // full >= single_hop
    bool   byte_savings       = false; // full effective < no-compression raw
    bool   compute_bounded    = false; // full compute <= no-compression compute
    double quality_delta_vs_single_hop = 0.0;
    double byte_savings_ratio = 0.0;   // 1 - full/no_compression
    std::string digest;
    bool        deterministic_controls = false;
};

// Runs the full pipeline plus the three matched controls on the same request
// (control-specific fields are overridden, everything else is held fixed).
Comparison run_matched_controls(const RunnerRequest & request);

} // namespace cmh
} // namespace cyber_llama
