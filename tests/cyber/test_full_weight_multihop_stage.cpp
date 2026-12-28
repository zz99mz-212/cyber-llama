// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module full_weight_multihop_stage; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (integration adapter composing completed cyber-llama prototypes).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 deterministic unit suite for:
//   cyber_llama::fwmh::full_weight_multihop_stage (Plan 48/49 wiring).
// SYNTHETIC fixtures only: no real weights, no model, no I/O/GPU/wall clock and
// no quantum/plasma/physical-spacetime claim. Zero external test framework.

#include "cyber_llama/full_weight_multihop_stage.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama;
using cyber_llama::fwmh::Status;
using cyber_llama::fwmh::StageOutcome;
using cyber_llama::fwmh::StageRequest;

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line,
               const std::string & msg = "") {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) \
    g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

bool has_prefix(const std::string & value, const char * prefix) {
    return value.rfind(prefix, 0) == 0;
}

bool is_sha256_hex(const std::string & value) {
    if (value.size() != 64u) return false;
    for (char c : value) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Verifiers (independent producer/judge identities are configuration, not the
// function body; a real deployment supplies an independently built binary).
// ---------------------------------------------------------------------------

int32_t accepting_verifier(const double *, int32_t, double, double * score,
                           void *) {
    *score = 0.9;
    return 0;
}

int32_t rejecting_verifier(const double *, int32_t, double, double * score,
                           void *) {
    *score = 0.1;
    return 0;
}

// ---------------------------------------------------------------------------
// Hop compiler fixture
// ---------------------------------------------------------------------------

hop_compiler::ModelDescriptor hop_descriptor() {
    hop_compiler::ModelDescriptor d;
    d.name = "synthetic-stage-model";
    d.family = hop_compiler::ArchFamily::Lfm2Hybrid;
    d.family_tag = "lfm2";
    d.n_layer = 12;
    d.n_embd = 64;
    d.is_hybrid = true;
    d.context_budget = 4096;
    d.shared_kv_capable = true;
    d.gated_kv_capable = true;
    d.state_commit_hook = hop_compiler::StateCommitHook::FinalPassOnly;
    d.loopable_windows = {{4u, 8u}};
    return d;
}

hop_compiler::CompileRequest hop_request() {
    hop_compiler::CompileRequest r;
    r.target_hops = 2;
    r.min_hops = 1;
    r.max_hops = 2;
    r.required_context_tokens = 128;
    r.kv_mode = hop_compiler::KvPolicyMode::Auto;
    r.kv_max_ratio = hop_compiler::kMaxKvRatio;
    r.base_kv_bytes = 1000;
    r.gated_kv_bytes_per_hop = 125;
    r.fallback_to_single_hop = true;
    return r;
}

multi_hop::HopSchedule hop_schedule() {
    multi_hop::HopSchedule s;
    multi_hop::LayerWindow first;
    first.first_layer = 0;
    first.last_layer_exclusive = 4;
    first.shared_kv = true;
    multi_hop::LayerWindow second;
    second.first_layer = 4;
    second.last_layer_exclusive = 8;
    second.shared_kv = true;
    s.hops = {{first}, {second}};
    return s;
}

multi_hop::KvBudgetMetadata hop_kv_budget() {
    multi_hop::KvBudgetMetadata kv;
    kv.base_kv_bytes = 1000;
    kv.shared_kv_bytes = 100;
    kv.gated_kv_bytes = 100;
    return kv;
}

// ---------------------------------------------------------------------------
// Shard plan fixture
// ---------------------------------------------------------------------------

model_shard_plan::DeviceSpec stage_gpu() {
    model_shard_plan::DeviceSpec d;
    d.id = "gpu0";
    d.kind = model_shard_plan::DeviceKind::Gpu;
    d.capacity_bytes = 64u << 20;
    d.headroom_bytes = 1u << 20;
    d.kv_reserve_bytes = 4u << 20;
    d.scratch_bytes = 1u << 20;
    d.bandwidth_gbps = 900.0;
    d.latency_us = 5.0;
    d.cost_per_gb = 0.01;
    d.tier_priority = 0;
    return d;
}

model_shard_plan::DeviceSpec stage_cpu() {
    model_shard_plan::DeviceSpec d;
    d.id = "cpu0";
    d.kind = model_shard_plan::DeviceKind::Cpu;
    d.capacity_bytes = 128u << 20;
    d.headroom_bytes = 1u << 20;
    d.bandwidth_gbps = 50.0;
    d.latency_us = 20.0;
    d.cost_per_gb = 0.001;
    d.tier_priority = 10;
    return d;
}

model_shard_plan::LayerSpec shard_layer(uint32_t index,
                                        model_shard_plan::LayerKind kind,
                                        uint64_t weight, uint64_t kv = 0) {
    model_shard_plan::LayerSpec l;
    l.name = std::string(model_shard_plan::layer_kind_name(kind)) + "-" +
             std::to_string(index);
    l.layer_index = index;
    l.kind = kind;
    l.dtype = model_shard_plan::DType::F16;
    l.weight_bytes = weight;
    l.kv_bytes = kv;
    return l;
}

model_shard_plan::Input shard_input(bool with_devices = true) {
    model_shard_plan::Input in;
    if (with_devices) {
        in.devices = {stage_gpu(), stage_cpu()};
    }
    in.layers.push_back(shard_layer(0, model_shard_plan::LayerKind::Embedding,
                                    4096));
    in.layers.push_back(shard_layer(1, model_shard_plan::LayerKind::Attention,
                                    8192, 2048));
    in.layers.push_back(shard_layer(2, model_shard_plan::LayerKind::Dense,
                                    8192));
    in.layers.push_back(shard_layer(3, model_shard_plan::LayerKind::Output,
                                    4096));
    return in;
}

// ---------------------------------------------------------------------------
// Resource planner fixture
// ---------------------------------------------------------------------------

plan::PlannerConfig planner_config() {
    plan::PlannerConfig c;
    c.max_parallel_slots = 4;
    c.reference_context_tokens = 128;
    c.reference_loops = 1;
    c.quiet_start_hour = 21;
    c.quiet_end_hour = 9;
    return c;
}

plan::MemorySnapshot memory_snapshot() {
    plan::MemorySnapshot m;
    m.known = true;
    m.vram_free_bytes = 1ull << 30;
    m.vram_total_bytes = 8ull << 30;
    m.model_weights_bytes = 4096;
    return m;
}

plan::KvShape kv_shape() {
    plan::KvShape s;
    s.n_layers = 12;
    s.n_kv_heads = 4;
    s.head_dim = 64;
    s.kv_element_bits = 16;
    s.max_context_tokens = 4096;
    s.hop_supported = true;
    return s;
}

// ---------------------------------------------------------------------------
// Weight mobilization fixture
// ---------------------------------------------------------------------------

mobilize::ModelDescriptor mobility_model() {
    mobilize::ModelDescriptor m;
    m.name = "synthetic-stage-mobilize";
    m.kind = mobilize::ArchKind::Dense;
    m.n_layers = 2;
    m.d_model = 64;
    m.vocab_size = 128;
    auto tensor = [](const std::string & name, uint32_t layer, uint32_t rows,
                     uint32_t cols, mobilize::TensorRole role,
                     mobilize::Projection projection) {
        mobilize::TensorDescriptor t;
        t.name = name;
        t.layer = layer;
        t.rows = rows;
        t.cols = cols;
        t.dtype = mobilize::TensorDType::F16;
        t.role = role;
        t.projection = projection;
        return t;
    };
    for (uint32_t l = 0; l < m.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        m.tensors.push_back(tensor(p + "attn_o.weight", l, 64, 64,
                                   mobilize::TensorRole::Attention,
                                   mobilize::Projection::O));
        m.tensors.push_back(tensor(p + "ffn_down.weight", l, 64, 128,
                                   mobilize::TensorRole::Ffn,
                                   mobilize::Projection::Down));
    }
    return m;
}

mobilize::ResourceConstraints mobility_constraints() {
    mobilize::ResourceConstraints c;
    c.max_total_bytes = 1ull << 30;
    c.max_host_bytes = 1ull << 30;
    c.max_vram_bytes = 64ull << 20;
    c.vram_usable_permille = 1000;
    c.max_active_sites = 8;
    return c;
}

std::vector<mobilize::InterventionIntent> mobility_intents() {
    mobilize::InterventionIntent steer;
    steer.kind = mobilize::IntentKind::Steering;
    steer.name = "steer-o";
    steer.site = mobilize::SiteKind::AttentionO;
    steer.layer_first = 0;
    steer.layer_last = 1;
    steer.strength = 0.5;
    return {steer};
}

// ---------------------------------------------------------------------------
// Full-weight controller fixture
// ---------------------------------------------------------------------------

fwlc::LayerSpec controller_layer(uint32_t layer, uint64_t bytes,
                                 bool available = true,
                                 bool resident = false) {
    fwlc::LayerSpec l;
    l.layer = layer;
    l.shard_id = "shard-" + std::to_string(layer);
    l.shard_bytes = bytes;
    l.shard_available = available;
    l.initially_resident = resident;
    l.self_weight = 0.72;
    l.neighbor_weight = 0.22;
    l.bias = 0.35;
    return l;
}

fwlc::HopSpec controller_hop(uint32_t index, std::vector<uint32_t> layers) {
    fwlc::HopSpec h;
    h.hop_index = index;
    h.layers = std::move(layers);
    h.mode = fwlc::LoopMode::Banach;
    h.kv_base_bytes = 1000;
    h.kv_extra_bytes = 100;
    h.kv_shadow_raw_bytes_per_pass = 200;
    return h;
}

fwlc::Request controller_request() {
    fwlc::Request r;
    r.task_id = "stage-synthetic-controller";
    r.model.name = "synthetic-stage-4x4";
    r.model.n_layers = 4;
    r.model.dim = 4;
    for (uint32_t l = 0; l < 4; ++l) {
        r.model.layers.push_back(controller_layer(l, 1024));
    }
    r.hops = {controller_hop(0, {0, 1}), controller_hop(1, {2, 3})};
    r.initial_state = {0.3, -0.5, 0.2, 0.4};
    return r;
}

fwlc::Config controller_config() {
    fwlc::Config c = fwlc::default_config();
    c.vram_budget_bytes = 8192;
    c.max_layer_evals = 256;
    c.halt.min_loop_passes = 2;
    c.halt.max_loop_passes = 2;
    c.halt.allow_early_halt = false;
    c.halt.require_convergence = false;
    c.kv.enabled = true;
    c.kv.compression_ratio = 0.25;
    c.kv.max_ratio = 1.25;
    c.producer_id = "stage-producer";
    c.verifier_id = "stage-independent-verifier";
    return c;
}

// ---------------------------------------------------------------------------
// Loop KV fixture (mirrors the committed geometry of the bus' own suite)
// ---------------------------------------------------------------------------

constexpr uint32_t kLoopHeadDim = 1024;
constexpr uint32_t kLoopRowsPerPass = 4;
constexpr uint32_t kLoopPasses = 4;

loopkv::LoopKvBusConfig loop_kv_config() {
    loopkv::LoopKvBusConfig cfg;
    cfg.head_dim = kLoopHeadDim;
    cfg.n_loops = kLoopPasses;
    cfg.rows_per_pass = kLoopRowsPerPass;
    cfg.codec = loopkv::LoopKvCodec::KvMp;
    cfg.max_ratio = loopkv::kLoopKvMaxRatio;
    cfg.row_error_budget = 0.05;
    cfg.share_base = true;
    cfg.kvmp.tile_size = 64;
    cfg.kvmp.max_rel_error = 0.5;
    cfg.kvmp.allow_raw_tiles = false;
    cfg.kvmp.allow_raw_fallback = false;
    cfg.kvrot.block_size = 32;
    cfg.kvrot.bits = 4;
    cfg.kvrot.bit_mode = kvrotent::KvRotBitMode::Fixed;
    cfg.kvquant.block_size = 32;
    cfg.kvquant.bits = 4;
    return cfg;
}

float loop_hash_unit(uint32_t a, uint32_t b) {
    uint32_t h = a * 374761393u + b * 668265263u + 0x9e3779b9u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= h >> 16;
    return static_cast<float>(h & 0xFFFFFFu) / 16777216.0f;
}

float loop_base_component(uint32_t idx, uint32_t i) {
    return 0.6f * std::sin(0.05f * static_cast<float>(i + 1) +
                          0.1f * static_cast<float>(idx)) +
           0.3f * std::cos(0.013f * static_cast<float>(i * 7u + idx + 1)) +
           0.05f * (loop_hash_unit(idx, i) - 0.5f);
}

float loop_delta_component(uint32_t loop, uint32_t idx, uint32_t i) {
    const float shrink = std::pow(0.6f, static_cast<float>(loop));
    return shrink * (0.01f * loop_base_component(idx, i) +
                     0.003f * (loop_hash_unit(idx * 131u + i, loop) - 0.5f));
}

std::vector<loopkv::LoopKvRowInput> loop_pass(uint32_t loop) {
    std::vector<loopkv::LoopKvRowInput> rows(kLoopRowsPerPass);
    for (uint32_t idx = 0; idx < kLoopRowsPerPass; ++idx) {
        loopkv::LoopKvRowMeta meta;
        meta.loop_index = loop;
        meta.hop_index = 0;
        meta.layer = 0;
        meta.head = 0;
        meta.kind = ((idx / 2u) % 2u) != 0 ? loopkv::LoopKvRowKind::Value
                                          : loopkv::LoopKvRowKind::Key;
        meta.token_start = idx % 2u;
        meta.token_len = 1;
        meta.final_pass = loop != 0 && loop == kLoopPasses - 1;
        rows[idx].meta = meta;
        rows[idx].data.resize(kLoopHeadDim);
        for (uint32_t i = 0; i < kLoopHeadDim; ++i) {
            rows[idx].data[i] = loop_base_component(idx, i) +
                                (loop == 0 ? 0.0f
                                           : loop_delta_component(loop, idx, i));
        }
    }
    return rows;
}

// ---------------------------------------------------------------------------
// Working memory fixture
// ---------------------------------------------------------------------------

working_memory::Config working_config() {
    working_memory::Config c;
    c.dim = 4;
    c.max_slots = 4;
    c.max_bytes = 4096;
    c.sketch_rank = 2;
    c.max_pinned = 2;
    return c;
}

working_memory::StateInput working_state() {
    working_memory::StateInput s;
    s.latent = {0.1f, 0.2f, -0.3f, 0.4f};
    s.key = "fwlc-final";
    s.summary = "hop state";
    s.provenance = "fwmh";
    s.salience = 0.9;
    s.pinned = true;
    return s;
}

// ---------------------------------------------------------------------------
// Native reasoning / verification gate fixture
// ---------------------------------------------------------------------------

server_reasoning::VerificationInput reasoning_verification() {
    server_reasoning::VerificationInput input;
    verifier_cascade::VerifierDescriptor prefilter;
    prefilter.id = "syntax";
    prefilter.plane = "syntax";
    prefilter.code_sha256 = verifier_cascade::sha256_hex("synthetic-syntax-v1");
    prefilter.owner_id = "server.syntax";
    prefilter.independence = verifier_cascade::IndependenceClass::SharedPipeline;
    prefilter.cost = 1.0;
    prefilter.detection = 0.95;
    prefilter.specificity = 0.97;
    prefilter.pass_threshold = 0.50;
    prefilter.calibration = {1000u, 950u, 1000u, 970u};

    verifier_cascade::VerifierDescriptor judge;
    judge.id = "judge-independent";
    judge.plane = "semantic";
    judge.code_sha256 = verifier_cascade::sha256_hex("synthetic-semantic-v1");
    judge.owner_id = "server.judge";
    judge.independence = verifier_cascade::IndependenceClass::Independent;
    judge.cost = 2.0;
    judge.detection = 0.90;
    judge.specificity = 0.95;
    judge.pass_threshold = 0.50;
    judge.calibration = {1000u, 900u, 1000u, 950u};

    input.descriptors = {prefilter, judge};
    input.policy.prefilter_ids = {"syntax"};
    input.policy.judge_id = "judge-independent";
    input.policy.require_independent_judge = true;
    input.policy.min_judge_independence =
            verifier_cascade::IndependenceClass::Independent;
    input.policy.min_calibration_trials = 200u;
    input.policy.min_detection = 0.70;
    input.policy.min_specificity = 0.85;
    input.policy.ambiguity_margin = 0.05;
    input.policy.family_alpha = 0.05;
    input.policy.max_false_alarm_budget = 0.15;
    input.policy.miss_budget = 0.40;
    input.policy.dependency_penalty = 0.75;
    input.policy.max_total_cost = 20.0;
    input.policy.escalate_on_abstain = false;

    server_reasoning::VerifierObservationInput pre;
    pre.verifier_id = "syntax";
    pre.status = verifier_cascade::ObservationStatus::Scored;
    pre.score = 0.90;
    server_reasoning::VerifierObservationInput judge_obs;
    judge_obs.verifier_id = "judge-independent";
    judge_obs.status = verifier_cascade::ObservationStatus::Scored;
    judge_obs.score = 0.91;
    input.observations = {pre, judge_obs};
    return input;
}

server_reasoning::Request reasoning_request() {
    server_reasoning::Request req;
    req.request_id = "stage-reasoning";
    req.session_id = "stage-session";
    req.task_id = "qa";
    req.question = "What is the capital of France?";
    req.model_text = "The capital of France is Paris.";
    req.samples = {"trace a.\nAnswer: lyon", "trace b.\nAnswer: paris",
                   "trace c.\nAnswer: paris", "trace d.\nAnswer: paris"};
    server_reasoning::EvidenceItem e1;
    e1.id = "paris-1";
    e1.url = "https://synthetic.example/paris-1";
    e1.title = "Synthetic paris-1";
    e1.text = "The capital of France is Paris.";
    e1.claim_key = "capital_france";
    e1.claim_value = "paris";
    e1.score = 20;
    e1.published_ms = 999000;
    e1.permissive = true;
    e1.reliability = 1.0;
    server_reasoning::EvidenceItem e2 = e1;
    e2.id = "paris-2";
    e2.url = "https://synthetic.example/paris-2";
    e2.text = "Paris is the capital of France.";
    e2.score = 15;
    req.evidence = {e1, e2};
    req.native.goal_claim = "The capital of France is Paris.";
    req.verification = reasoning_verification();
    req.route = server_reasoning::Route::Auto;
    return req;
}

// ---------------------------------------------------------------------------
// Full stage request
// ---------------------------------------------------------------------------

StageRequest full_request() {
    StageRequest r;
    r.compile_hops = true;
    r.require_hop_plan = true;
    r.hop_descriptor = hop_descriptor();
    r.hop_compile = hop_request();

    r.validate_multi_hop = true;
    r.multi_hop_schedule = hop_schedule();
    r.multi_hop_kv = hop_kv_budget();
    r.multi_hop_max_ratio = multi_hop::kDefaultKvMaxRatio;

    r.plan_shards = true;
    r.require_shard_plan = true;
    r.shard_input = shard_input();

    r.plan_resources = true;
    r.planner_config = planner_config();
    r.memory = memory_snapshot();
    r.kv_shape = kv_shape();
    r.slot.req_id = 7;
    r.slot.context_tokens = 128;
    r.slot.n_loops = 1;
    r.local_hour = 12;
    r.n_loops = 2;

    r.plan_mobilization = true;
    r.mobility_model = mobility_model();
    r.mobility_constraints = mobility_constraints();
    r.mobility_intents = mobility_intents();

    r.controller = controller_request();
    r.controller_config = controller_config();
    r.run_controls = true;
    r.require_controller_verifier = true;
    r.require_final_pass_commit = true;

    r.exercise_loop_kv = true;
    r.loop_kv_config = loop_kv_config();
    r.loop_kv_base_rows = loop_pass(0);
    r.loop_kv_pass_rows.resize(kLoopPasses);
    for (uint32_t pass = 1; pass < kLoopPasses; ++pass) {
        r.loop_kv_pass_rows[pass] = loop_pass(pass);
    }

    r.exercise_working_memory = true;
    r.working_memory_config = working_config();
    r.working_memory_state = working_state();

    r.require_reasoning_gate = true;
    r.reasoning_request = reasoning_request();
    r.reasoning_config = server_reasoning::Config{};

    r.producer_plane = "inference_engine";
    r.judge_plane = "fwmh_independent_verifier";
    r.seed = 42;
    return r;
}

fwmh::StageHooks stage_hooks() {
    fwmh::StageHooks h;
    h.controller_verifier = accepting_verifier;
    return h;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

void test_metadata_and_status() {
    std::printf("[SECTION] metadata and typed status\n");
    CHECK(std::string(fwmh::execution_class()) ==
          "classical-cpu-deterministic-synthetic");
    CHECK(std::string(fwmh::scope_note()).find("no quantum") !=
          std::string::npos);
    CHECK(std::string(fwmh::status_reason(Status::Ok)) == "OK");
    CHECK(std::string(fwmh::status_reason(Status::NoDataMissingWeights)) ==
          "NODATA:missing-weights");
    CHECK(std::string(fwmh::status_reason(Status::RedTamper)) == "RED:tamper");
    CHECK(std::string(fwmh::status_reason(Status::RedProducerEqualsJudge)) ==
          "RED:producer-equals-judge");
    CHECK(fwmh::status_ok(Status::Ok));
    CHECK(fwmh::status_nodata(Status::NoDataMissingHopPlan));
    CHECK(!fwmh::status_nodata(Status::RedTamper));
    CHECK(fwmh::status_red(Status::RedTamper));
    CHECK(!fwmh::status_red(Status::NoDataMissingHopPlan));
    CHECK(fwmh::sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(fwmh::sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

void test_full_stage_ok() {
    std::printf("[SECTION] full stage (all sub-stages) OK + determinism\n");
    const StageRequest request = full_request();
    const StageOutcome first = fwmh::run_stage(request, stage_hooks());
    const StageOutcome second = fwmh::run_stage(request, stage_hooks());
    CHECK_MSG(first.ok(), first.reason);
    CHECK(first.reason == "OK");
    CHECK(fwmh::status_ok(first.status));
    CHECK(first.hop_compiled);
    CHECK(first.hop_plan_ok);
    CHECK(first.hop_count >= 1u);
    CHECK(is_sha256_hex(first.hop_plan_digest));
    CHECK(first.multi_hop_validated);
    CHECK(first.multi_hop_kv_ratio <= 1.25 + 1e-12);
    CHECK(first.shard_planned);
    CHECK(first.shard_feasible);
    CHECK(is_sha256_hex(first.shard_plan_sha256));
    CHECK(first.resource_planned);
    CHECK(first.resource_admitted);
    CHECK(first.resource_cap >= 1u);
    CHECK(first.mobilization_planned);
    CHECK(first.mobilization_within_budget);
    CHECK(is_sha256_hex(first.mobilization_digest));
    CHECK(first.controller_ran);
    CHECK(first.controller.status == fwlc::Status::Ok);
    CHECK(is_sha256_hex(first.controller.receipt_sha256));
    CHECK(first.has_comparison);
    CHECK(is_sha256_hex(first.comparison_digest));
    CHECK(!first.comparison_verdict.empty());
    CHECK(first.final_pass_commit);
    CHECK(first.commit_pass + 1u == first.passes_executed);
    CHECK(first.controller.post_commit_mutations == 0u);
    CHECK(first.verifier_independent);
    CHECK(first.loop_kv_exercised);
    CHECK(first.loop_kv_within_budget);
    CHECK(first.loop_kv_ratio <= 1.25 + 1e-12);
    CHECK(first.loop_kv_committed);
    CHECK(first.loop_kv_committed_loop == kLoopPasses - 1);
    CHECK(is_sha256_hex(first.loop_kv_receipt_sha256));
    CHECK(first.working_memory_exercised);
    CHECK(first.working_memory_id != 0);
    CHECK(first.working_memory_slots == 1u);
    CHECK(is_sha256_hex(first.working_memory_receipt_sha256));
    CHECK(first.reasoning_gated);
    CHECK(first.reasoning_accepted);
    CHECK(first.reasoning_verified);
    CHECK(is_sha256_hex(first.reasoning_receipt_sha256));
    CHECK(is_sha256_hex(first.reasoning_verifier_sha256));
    CHECK(first.producer_differs_from_judge);
    CHECK(is_sha256_hex(first.digest));
    std::printf("[INFO] controller passes=%u commit_pass=%u kv_ratio=%.6f\n",
                first.passes_executed, first.commit_pass,
                first.controller.kv_ratio);
    std::printf("[INFO] loop_kv base=%llu looped=%llu ratio=%.6f\n",
                static_cast<unsigned long long>(first.loop_kv_base_bytes),
                static_cast<unsigned long long>(first.loop_kv_looped_bytes),
                first.loop_kv_ratio);
    std::printf("[INFO] control verdict=%s\n",
                first.comparison_verdict.c_str());

    // Deterministic: identical request -> identical sealed outcome.
    CHECK(first.digest == second.digest);
    CHECK(first.canonical_json == second.canonical_json);
    CHECK(first.controller.receipt_sha256 ==
          second.controller.receipt_sha256);
    CHECK(first.comparison_digest == second.comparison_digest);

    std::string error;
    CHECK(fwmh::verify_stage_outcome(first, &error));
    CHECK(error == "OK");
}

void test_controls_and_mobilization_policy() {
    std::printf("[SECTION] matched controls (no-mobilization/no-loop/single-hop)\n");
    StageRequest request = full_request();
    const StageOutcome ondemand = fwmh::run_stage(request, stage_hooks());
    CHECK_MSG(ondemand.ok(), ondemand.reason);
    CHECK(ondemand.mobilization_policy == "on-demand");
    CHECK(ondemand.has_comparison);
    CHECK(!ondemand.comparison.naive_no_mobilization.receipt_sha256.empty());
    CHECK(!ondemand.comparison.no_loop.receipt_sha256.empty());
    CHECK(!ondemand.comparison.single_hop.receipt_sha256.empty());
    CHECK(!ondemand.comparison.no_prefetch.receipt_sha256.empty());

    // The matched no-mobilization control runs the same plan eagerly.
    request.no_mobilization_control = true;
    const StageOutcome eager = fwmh::run_stage(request, stage_hooks());
    CHECK_MSG(eager.ok(), eager.reason);
    CHECK(eager.mobilization_policy == "eager-all-resident");
    CHECK(eager.has_comparison);

    // Controls are deterministic and bound into the sealed outcome.
    const StageOutcome eager2 = fwmh::run_stage(request, stage_hooks());
    CHECK(eager.digest == eager2.digest);
    CHECK(eager.comparison_digest == eager2.comparison_digest);
}

void test_default_off_and_typed_absences() {
    std::printf("[SECTION] fail-closed: missing plan/weights/shards/verifier\n");
    {
        // Default request: empty hop descriptor -> RED from the hop compiler.
        const StageOutcome outcome = fwmh::run_stage(StageRequest{}, stage_hooks());
        CHECK(!outcome.ok());
        CHECK(fwmh::status_red(outcome.status));
        CHECK(has_prefix(outcome.reason, "RED:"));
        std::string error;
        CHECK(fwmh::verify_stage_outcome(outcome, &error));
    }
    {
        // Missing weight shard -> typed NODATA from the controller.
        StageRequest request = full_request();
        request.controller.model.layers[1].shard_available = false;
        const StageOutcome outcome = fwmh::run_stage(request, stage_hooks());
        CHECK(!outcome.ok());
        CHECK(outcome.status == Status::NoDataMissingWeights);
        CHECK(outcome.reason == "NODATA:missing-weights");
        std::string error;
        CHECK(fwmh::verify_stage_outcome(outcome, &error));
    }
    {
        // Missing devices -> typed NODATA from the shard planner.
        StageRequest request = full_request();
        request.shard_input = shard_input(false);
        const StageOutcome outcome = fwmh::run_stage(request, stage_hooks());
        CHECK(!outcome.ok());
        CHECK(outcome.status == Status::NoDataMissingShardPlan);
        CHECK(has_prefix(outcome.reason, "NODATA:"));
    }
    {
        // Missing verifier -> typed NODATA (require_controller_verifier).
        StageRequest request = full_request();
        fwmh::StageHooks hooks;
        const StageOutcome outcome = fwmh::run_stage(request, hooks);
        CHECK(!outcome.ok());
        CHECK(outcome.status == Status::NoDataMissingVerifier);
        CHECK(outcome.reason == "NODATA:verifier-missing");
    }
    {
        // Producer == judge is a hard RED.
        StageRequest request = full_request();
        request.judge_plane = request.producer_plane;
        const StageOutcome outcome = fwmh::run_stage(request, stage_hooks());
        CHECK(outcome.status == Status::RedProducerEqualsJudge);
        CHECK(outcome.reason == "RED:producer-equals-judge");
    }
}

void test_budget_and_commit_gates() {
    std::printf("[SECTION] budget and final-pass-only commit gates\n");
    {
        // Shared/gated KV over the hard ratio -> RED:kv-budget-exceeded.
        StageRequest request = full_request();
        request.multi_hop_kv.base_kv_bytes = 1000;
        request.multi_hop_kv.shared_kv_bytes = 0;
        request.multi_hop_kv.gated_kv_bytes = 1000;
        const StageOutcome outcome = fwmh::run_stage(request, stage_hooks());
        CHECK(outcome.status == Status::RedKvBudgetExceeded);
        CHECK(outcome.reason == "RED:kv-budget-exceeded");
    }
    {
        // Unknown VRAM -> typed NODATA from the resource planner.
        StageRequest request = full_request();
        request.memory.known = false;
        const StageOutcome outcome = fwmh::run_stage(request, stage_hooks());
        CHECK(!outcome.ok());
        CHECK(outcome.status == Status::NoDataMissingResourcePlan);
        CHECK(has_prefix(outcome.reason, "NODATA:"));
    }
    {
        // Quiet hours refuse with a typed NODATA.
        StageRequest request = full_request();
        request.local_hour = 23;
        const StageOutcome outcome = fwmh::run_stage(request, stage_hooks());
        CHECK(outcome.status == Status::NoDataQuietHours);
        CHECK(outcome.reason == "NODATA:local-model-forbidden-quiet-hours");
    }
    {
        // Controller VRAM budget below the plan -> RED:vram-budget-exceeded.
        StageRequest request = full_request();
        request.controller_config.vram_budget_bytes = 512;
        const StageOutcome outcome = fwmh::run_stage(request, stage_hooks());
        CHECK(outcome.status == Status::RedVramBudgetExceeded);
        CHECK(outcome.reason == "RED:vram-budget-exceeded");
    }
    {
        // Intermediate commit is rejected by the controller config validator.
        StageRequest request = full_request();
        request.controller_config.allow_intermediate_commit = true;
        const StageOutcome outcome = fwmh::run_stage(request, stage_hooks());
        CHECK(outcome.status == Status::RedInvalidConfig);
        CHECK(outcome.reason == "RED:unsafe-commit");
    }
    {
        // Independent verifier rejects the final state -> RED.
        StageRequest request = full_request();
        fwmh::StageHooks hooks;
        hooks.controller_verifier = rejecting_verifier;
        const StageOutcome outcome = fwmh::run_stage(request, hooks);
        CHECK(!outcome.ok());
        CHECK(outcome.status == Status::RedVerifierRejected);
        CHECK(has_prefix(outcome.reason, "RED:"));
    }
}

void test_loop_kv_and_working_memory() {
    std::printf("[SECTION] loop-KV shadow invariants + working memory\n");
    {
        // A missing intermediate pass is a typed NODATA, never a silent skip.
        StageRequest request = full_request();
        request.loop_kv_pass_rows[2].clear();
        const StageOutcome outcome = fwmh::run_stage(request, stage_hooks());
        CHECK(outcome.status == Status::NoDataLoopKv);
        CHECK(has_prefix(outcome.reason, "NODATA:loop-kv-pass-absent"));
    }
    {
        // Working-memory latent wider than the configured dimension -> RED.
        StageRequest request = full_request();
        request.working_memory_config.dim = 8;
        const StageOutcome outcome = fwmh::run_stage(request, stage_hooks());
        CHECK(!outcome.ok());
        CHECK(fwmh::status_red(outcome.status));
    }
    {
        // Empty latent is typed absence.
        StageRequest request = full_request();
        request.working_memory_state.latent.clear();
        const StageOutcome outcome = fwmh::run_stage(request, stage_hooks());
        CHECK(outcome.status == Status::NoDataWorkingMemory);
    }
}

void test_tamper_detection() {
    std::printf("[SECTION] sealed outcome tamper detection\n");
    const StageOutcome sealed = fwmh::run_stage(full_request(), stage_hooks());
    CHECK_MSG(sealed.ok(), sealed.reason);
    std::string error;
    CHECK(fwmh::verify_stage_outcome(sealed, &error));

    {
        StageOutcome tampered = sealed;
        tampered.digest[0] = (tampered.digest[0] == '0') ? '1' : '0';
        CHECK(!fwmh::verify_stage_outcome(tampered, &error));
    }
    {
        StageOutcome tampered = sealed;
        tampered.canonical_json.push_back(' ');
        CHECK(!fwmh::verify_stage_outcome(tampered, &error));
    }
    {
        StageOutcome tampered = sealed;
        tampered.controller.kv_ratio += 0.5;
        CHECK(!fwmh::verify_stage_outcome(tampered, &error));
    }
    {
        StageOutcome tampered = sealed;
        tampered.status = Status::RedTamper;
        tampered.reason = "RED:tamper";
        CHECK(!fwmh::verify_stage_outcome(tampered, &error));
    }
    {
        StageOutcome tampered = sealed;
        tampered.loop_kv_ratio += 0.25;
        CHECK(!fwmh::verify_stage_outcome(tampered, &error));
    }
    {
        StageOutcome tampered = sealed;
        tampered.comparison_digest = "none";
        CHECK(!fwmh::verify_stage_outcome(tampered, &error));
    }
    {
        StageOutcome unsealed;
        unsealed.status = Status::Ok;
        unsealed.reason = "OK";
        CHECK(!fwmh::verify_stage_outcome(unsealed, &error));
        CHECK(error == "RED:tamper:receipt-missing");
    }
}

void test_hop_single_fallback() {
    std::printf("[SECTION] hop single-hop fallback is explicit, never silent\n");
    StageRequest request = full_request();
    request.require_hop_plan = false;
    request.hop_compile.max_hops = 1;
    request.hop_compile.target_hops = 1;
    const StageOutcome outcome = fwmh::run_stage(request, stage_hooks());
    // Either a valid single-hop plan or an explicit fallback: never a claimed
    // multi-hop plan when only one hop was compiled.
    CHECK(outcome.hop_compiled);
    CHECK(outcome.hop_count <= 1u);
    if (!outcome.hop_plan_ok) {
        CHECK(outcome.hop_single_fallback);
    }
}

} // namespace

int main() {
    std::printf("SYNTHETIC classical-CPU full-weight multi-hop stage tests "
                "(no quantum/live-model claim)\n");
    test_metadata_and_status();
    test_full_stage_ok();
    test_controls_and_mobilization_policy();
    test_default_off_and_typed_absences();
    test_budget_and_commit_gates();
    test_loop_kv_and_working_memory();
    test_tamper_detection();
    test_hop_single_fallback();
    std::printf("\nRESULT: passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
