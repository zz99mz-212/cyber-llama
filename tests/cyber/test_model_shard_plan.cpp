// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module model_shard_plan; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Clean-room standalone C++17 tests for cyber_llama::model_shard_plan.
// All fixtures in this file are SYNTHETIC (invented layer/device descriptors).
// No external framework; links only the C++ standard library.

#include "cyber_llama/model_shard_plan.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::model_shard_plan;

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
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))
#define CHECK_EQ(a, b) \
    g_tr.check((a) == (b), #a " == " #b, __FILE__, __LINE__)

bool near_eq(double a, double b, double eps = 1.0e-9) {
    return std::fabs(a - b) <= eps;
}

constexpr uint64_t kM = 1000000ULL; // 1e6 bytes

// SYNTHETIC device fixtures -------------------------------------------------

DeviceSpec make_gpu(const std::string & id, uint64_t capacity,
                    uint64_t headroom, uint64_t kv_reserve, uint64_t scratch,
                    double bandwidth = 900.0, uint32_t tier = 0) {
    DeviceSpec d;
    d.id = id;
    d.kind = DeviceKind::Gpu;
    d.capacity_bytes = capacity;
    d.headroom_bytes = headroom;
    d.kv_reserve_bytes = kv_reserve;
    d.scratch_bytes = scratch;
    d.bandwidth_gbps = bandwidth;
    d.latency_us = 5.0;
    d.cost_per_gb = 0.01;
    d.tier_priority = tier;
    return d;
}

DeviceSpec make_cpu(const std::string & id, uint64_t capacity,
                    uint64_t headroom = 100 * kM, double bandwidth = 50.0,
                    uint32_t tier = 10) {
    DeviceSpec d;
    d.id = id;
    d.kind = DeviceKind::Cpu;
    d.capacity_bytes = capacity;
    d.headroom_bytes = headroom;
    d.kv_reserve_bytes = 0;
    d.scratch_bytes = 0;
    d.bandwidth_gbps = bandwidth;
    d.latency_us = 20.0;
    d.cost_per_gb = 0.001;
    d.tier_priority = tier;
    return d;
}

// Standard GPU: weight pool 700e6, KV pool 200e6, scratch 50e6.
DeviceSpec standard_gpu() {
    return make_gpu("gpu0", 1000 * kM, 50 * kM, 200 * kM, 50 * kM);
}

// Standard CPU: weight pool 3.9e9.
DeviceSpec standard_cpu() { return make_cpu("cpu0", 4000 * kM); }

// SYNTHETIC layer fixtures --------------------------------------------------

LayerSpec make_layer(uint32_t index, const std::string & name, LayerKind kind,
                     uint64_t weight, uint64_t kv = 0,
                     uint32_t experts = 0, uint64_t expert_bytes = 0) {
    LayerSpec l;
    l.name = name;
    l.layer_index = index;
    l.kind = kind;
    l.dtype = DType::F16;
    l.weight_bytes = weight;
    l.kv_bytes = kv;
    l.expert_count = experts;
    l.expert_bytes = expert_bytes;
    return l;
}

LayerSpec attention(uint32_t index, uint64_t weight = 60 * kM,
                    uint64_t kv = 10 * kM) {
    return make_layer(index, "attn" + std::to_string(index),
                      LayerKind::Attention, weight, kv);
}

Input two_tier_input() {
    Input in;
    in.devices = {standard_gpu(), standard_cpu()};
    return in;
}

const ShardAssignment * find_assignment(const Plan & p, uint32_t layer_index) {
    for (const ShardAssignment & a : p.assignments) {
        if (a.layer_index == layer_index) return &a;
    }
    return nullptr;
}

// ---------------------------------------------------------------------------

void test_labels_and_dtypes() {
    CHECK_EQ(std::string(execution_class()),
             std::string("classical-cpu-deterministic"));
    const std::string note(scope_note());
    CHECK(note.find("classical") != std::string::npos);
    CHECK(note.find("no quantum") != std::string::npos);
    CHECK(note.find("synthetic") != std::string::npos);

    CHECK_EQ(std::string(dtype_name(DType::Q4)), std::string("q4"));
    CHECK_EQ(dtype_name(DType::F16), std::string("f16"));
    CHECK_EQ(dtype_bits(DType::F32), 32u);
    CHECK_EQ(dtype_bits(DType::Q4), 4u);
    CHECK_EQ(packed_bytes(0u, DType::F16), 0u);
    CHECK_EQ(packed_bytes(3u, DType::F16), 6u);
    CHECK_EQ(packed_bytes(10u, DType::Q4), 5u);
    CHECK_EQ(packed_bytes(9u, DType::Q4), 5u); // ceil(36/8)
    CHECK_EQ(packed_bytes(8u, DType::Q8), 8u);
    CHECK(packed_bytes(kHardMaxBytes, DType::F32) > kHardMaxBytes);

    CHECK_EQ(std::string(status_token(Status::Ok)), std::string("OK"));
    CHECK_EQ(std::string(status_token(Status::NoDataMissingField)),
             std::string("NODATA:missing-field"));
    CHECK_EQ(std::string(status_token(Status::RedConstraintConflict)),
             std::string("RED:constraint-conflict"));
    CHECK(status_is_ok(Status::Ok));
    CHECK(status_is_nodata(Status::NoDataInsufficientCapacity));
    CHECK(status_is_red(Status::RedTransferBudgetExceeded));
    CHECK(!status_is_red(Status::NoDataOutOfRange));
    CHECK_EQ(std::string(sha256_hex("abc")),
             std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb4"
                         "10ff61f20015ad"));
}

// SYNTHETIC dense fixture: 8 layers (embedding, 6 attention+KV, output) that
// fit entirely in the standard GPU VRAM budget.
void test_dense_fits_vram() {
    Input in = two_tier_input();
    in.layers.push_back(make_layer(0, "embed", LayerKind::Embedding, 30 * kM));
    for (uint32_t i = 1; i <= 6; ++i) in.layers.push_back(attention(i));
    in.layers.push_back(make_layer(7, "output", LayerKind::Output, 40 * kM));

    Plan p = plan(in);
    CHECK(status_is_ok(p.status));
    CHECK_EQ(std::string(p.reason), std::string("OK"));
    CHECK(p.feasible);
    CHECK_EQ(p.unit_count, 8u);
    CHECK_EQ(p.shard_count, 8u);
    CHECK_EQ(p.assignments.size(), 8u);
    CHECK_EQ(p.gpu_devices_used, 1u);
    CHECK_EQ(p.devices_used, 1u);
    CHECK(!p.has_spill);
    CHECK(!p.has_stream);
    CHECK_EQ(p.per_pass_transfer_bytes, 0u);
    CHECK_EQ(p.initial_load_bytes, 430 * kM);
    CHECK_EQ(p.estimated_vram_bytes, 490 * kM); // 430 weights + 60 KV
    CHECK_EQ(p.estimated_ram_bytes, 0u);
    CHECK_EQ(p.device_loads[0].weights_used_bytes, 430 * kM);
    CHECK_EQ(p.device_loads[0].kv_used_bytes, 60 * kM);
    CHECK_EQ(p.device_loads[0].staging_used_bytes, 0u);
    CHECK_EQ(p.device_loads[1].shard_count, 0u);
    CHECK(p.gpu_weight_utilization > 0.0);
    CHECK(p.estimated_latency_us > 0.0);
    CHECK_EQ(p.plan_sha256.size(), 64u);
    CHECK_EQ(p.input_sha256.size(), 64u);
    for (const ShardAssignment & a : p.assignments) {
        CHECK_EQ(a.device_index, 0u);
        CHECK(a.action == PlacementAction::Resident);
    }

    std::string err;
    CHECK(verify_plan(p, &err));
    CHECK(err.empty());
    CHECK(verify_plan(p, in, &err));

    // Matched control: everything fits on the GPU, so both plans coincide.
    Plan control = plan_all_or_nothing(in);
    CHECK(status_is_ok(control.status));
    CHECK_EQ(std::string(control.control),
             std::string("all-or-nothing-offload"));
    CHECK_EQ(control.assignments.size(), 8u);
    const Comparison cmp = compare_plans(p, control);
    CHECK_EQ(std::string(cmp.verdict), std::string("tie"));
    CHECK(near_eq(cmp.planner_latency_us, cmp.control_latency_us));
}

// SYNTHETIC dense fixture: 16 layers that exceed the GPU but fit GPU + CPU.
// The planner must split contiguously (GPU prefix, CPU suffix); the control
// must offload everything to the CPU.
void test_split_cpu_gpu_contiguity() {
    Input in = two_tier_input();
    in.layers.push_back(make_layer(0, "embed", LayerKind::Embedding, 30 * kM));
    for (uint32_t i = 1; i <= 14; ++i) in.layers.push_back(attention(i));
    in.layers.push_back(make_layer(15, "output", LayerKind::Output, 40 * kM));

    Plan p = plan(in);
    CHECK(status_is_ok(p.status));
    CHECK_EQ(p.devices_used, 2u);
    CHECK_EQ(p.gpu_devices_used, 1u);
    CHECK(!p.has_spill);
    CHECK(!p.has_stream);
    CHECK_EQ(p.assignments.size(), 16u);
    CHECK_EQ(p.device_loads[0].shard_count, 12u);
    CHECK_EQ(p.device_loads[1].shard_count, 4u);
    CHECK_EQ(p.device_loads[0].weights_used_bytes, 690 * kM);
    CHECK_EQ(p.device_loads[0].kv_used_bytes, 110 * kM);
    CHECK_EQ(p.device_loads[1].weights_used_bytes, 250 * kM); // 220 + 30 KV
    CHECK_EQ(p.estimated_vram_bytes, 800 * kM);
    CHECK_EQ(p.estimated_ram_bytes, 250 * kM);

    // Layer contiguity: the GPU prefix and the CPU suffix, no interleaving.
    for (size_t i = 0; i < 12; ++i) {
        CHECK_EQ(p.assignments[i].device_index, 0u);
    }
    for (size_t i = 12; i < 16; ++i) {
        CHECK_EQ(p.assignments[i].device_index, 1u);
    }

    Plan control = plan_all_or_nothing(in);
    CHECK(status_is_ok(control.status));
    CHECK_EQ(control.gpu_devices_used, 0u);
    CHECK_EQ(control.device_loads[1].shard_count, 16u);

    const Comparison cmp = compare_plans(p, control);
    CHECK_EQ(std::string(cmp.verdict), std::string("planner-faster"));
    CHECK(cmp.latency_speedup > 1.0);
    CHECK_EQ(cmp.control_gpu_resident_bytes, 0u);
    CHECK(cmp.planner_gpu_resident_bytes > 0u);

    std::string err;
    CHECK(verify_plan(p, in, &err));
    CHECK(verify_plan(control, in, &err));
}

// SYNTHETIC oversized fixture: the model cannot fit in the aggregate budget of
// either strategy -> typed NODATA, never a silent partial plan.
void test_impossible_capacity_nodata() {
    Input in;
    in.devices = {make_gpu("gpu0", 100 * kM, 10 * kM, 10 * kM, 10 * kM),
                  make_cpu("cpu0", 200 * kM, 10 * kM)};
    in.layers.push_back(make_layer(0, "huge", LayerKind::Dense, 500 * kM));

    Plan p = plan(in);
    CHECK_EQ(p.status, Status::NoDataInsufficientCapacity);
    CHECK_EQ(std::string(p.reason),
             std::string("NODATA:insufficient-capacity"));
    CHECK(status_is_nodata(p.status));
    CHECK(!p.feasible);
    CHECK(p.assignments.empty());
    CHECK(p.device_loads.empty());
    CHECK_EQ(p.shard_count, 0u);
    CHECK_EQ(p.estimated_vram_bytes, 0u);
    std::string err;
    CHECK(verify_plan(p, in, &err));

    Plan control = plan_all_or_nothing(in);
    CHECK_EQ(control.status, Status::NoDataInsufficientCapacity);
    CHECK(!control.feasible);
    const Comparison cmp = compare_plans(p, control);
    CHECK_EQ(std::string(cmp.verdict), std::string("planner-infeasible"));
}

// SYNTHETIC embedding/output constraint fixtures.
void test_embedding_output_constraints() {
    Input in = two_tier_input();
    in.layers.push_back(make_layer(0, "embed", LayerKind::Embedding, 30 * kM));
    in.layers.push_back(attention(1));
    in.layers.push_back(make_layer(2, "norm", LayerKind::Norm, 5 * kM));
    in.layers.push_back(make_layer(3, "output", LayerKind::Output, 40 * kM));
    in.config.constraints.embedding_device = DevicePreference::ForceCpu;
    in.config.constraints.output_device = DevicePreference::ForceGpu;

    Plan p = plan(in);
    CHECK(status_is_ok(p.status));
    const ShardAssignment * emb = find_assignment(p, 0);
    const ShardAssignment * out = find_assignment(p, 3);
    CHECK(emb != nullptr);
    CHECK(out != nullptr);
    if (emb != nullptr) {
        CHECK_EQ(p.device_loads[emb->device_index].kind, DeviceKind::Cpu);
    }
    if (out != nullptr) {
        CHECK_EQ(p.device_loads[out->device_index].kind, DeviceKind::Gpu);
    }
    // CPU run {0}, GPU run {1,2,3}: both contiguous.
    CHECK_EQ(p.devices_used, 2u);
    std::string err;
    CHECK(verify_plan(p, in, &err));

    // Unsatisfiable preference: no CPU device.
    Input no_cpu = in;
    no_cpu.devices = {standard_gpu()};
    Plan r1 = plan(no_cpu);
    CHECK_EQ(r1.status, Status::RedConstraintConflict);
    CHECK_EQ(std::string(r1.reason), std::string("RED:constraint-conflict"));

    // Unsatisfiable preference: no GPU device.
    Input no_gpu = in;
    no_gpu.devices = {standard_cpu()};
    Plan r2 = plan(no_gpu);
    CHECK_EQ(r2.status, Status::RedConstraintConflict);
    CHECK(status_is_red(r2.status));
}

// SYNTHETIC MoE fixture: 8 experts of 50e6 with a 100e6 non-expert body, on a
// GPU and a CPU that can each hold only 300e6.
void test_moe_expert_split() {
    Input in;
    in.devices = {make_gpu("gpu0", 380 * kM, 50 * kM, 30 * kM, 0),
                  make_cpu("cpu0", 300 * kM, 0)};
    in.layers.push_back(
        make_layer(0, "moe0", LayerKind::Moe, 100 * kM, 0, 8, 50 * kM));

    Plan p = plan(in);
    CHECK(status_is_ok(p.status));
    CHECK_EQ(p.assignments.size(), 2u);
    CHECK(!p.has_spill);
    CHECK(!p.has_stream);
    CHECK_EQ(p.device_loads[0].weights_used_bytes, 300 * kM);
    CHECK_EQ(p.device_loads[1].weights_used_bytes, 200 * kM);
    if (p.assignments.size() == 2u) {
        CHECK_EQ(p.assignments[0].expert_begin, 0u);
        CHECK_EQ(p.assignments[0].expert_end, 4u);
        CHECK_EQ(p.assignments[0].device_index, 0u);
        CHECK_EQ(p.assignments[1].expert_begin, 4u);
        CHECK_EQ(p.assignments[1].expert_end, 8u);
        CHECK_EQ(p.assignments[1].device_index, 1u);
        CHECK_EQ(p.assignments[0].weight_bytes, 300 * kM);
        CHECK_EQ(p.assignments[1].weight_bytes, 200 * kM);
    }
    std::string err;
    CHECK(verify_plan(p, in, &err));

    // An expert cap that no combination of devices can satisfy is a typed RED.
    Input capped = in;
    capped.config.constraints.max_experts_per_device = 3u;
    Plan r = plan(capped);
    CHECK(status_is_red(r.status));
    CHECK_EQ(std::string(r.reason), std::string("RED:constraint-conflict"));

    // With no cap the whole-layer control also cannot fit (500e6 > 300e6 each).
    Plan control = plan_all_or_nothing(in);
    CHECK_EQ(control.status, Status::NoDataInsufficientCapacity);
}

// SYNTHETIC SSM fixture: SSM layers carry no KV; KV on a non-attention layer is
// rejected as a malformed descriptor.
void test_ssm_layers() {
    Input in = two_tier_input();
    in.layers.push_back(make_layer(0, "embed", LayerKind::Embedding, 30 * kM));
    in.layers.push_back(make_layer(1, "ssm0", LayerKind::Ssm, 80 * kM));
    in.layers.push_back(make_layer(2, "ssm1", LayerKind::Ssm, 80 * kM));
    in.layers.push_back(make_layer(3, "output", LayerKind::Output, 40 * kM));

    Plan p = plan(in);
    CHECK(status_is_ok(p.status));
    CHECK_EQ(p.assignments.size(), 4u);
    const ShardAssignment * ssm = find_assignment(p, 1);
    CHECK(ssm != nullptr);
    if (ssm != nullptr) {
        CHECK(ssm->kind == LayerKind::Ssm);
        CHECK_EQ(ssm->kv_bytes, 0u);
    }

    Input bad = two_tier_input();
    bad.layers.push_back(make_layer(0, "dense", LayerKind::Dense, 10 * kM, 5 * kM));
    Plan r = plan(bad);
    CHECK_EQ(r.status, Status::NoDataOutOfRange);
}

// SYNTHETIC spill/stream fixture: 16 resident-sized layers, a GPU that holds
// 14 of them and a large scratch area; the last two must be host-stored.
void test_spill_and_stream_plan() {
    Input in;
    in.devices = {make_gpu("gpu0", 1500 * kM, 50 * kM, 100 * kM, 500 * kM),
                  standard_cpu()};
    for (uint32_t i = 0; i < 16; ++i) {
        in.layers.push_back(make_layer(i, "dense" + std::to_string(i),
                                       LayerKind::Dense, 60 * kM));
    }

    Plan p = plan(in);
    CHECK(status_is_ok(p.status));
    CHECK_EQ(p.assignments.size(), 16u);
    CHECK_EQ(p.device_loads[0].weights_used_bytes, 840 * kM);
    CHECK_EQ(p.device_loads[0].staging_used_bytes, 120 * kM);
    CHECK_EQ(p.device_loads[1].staged_storage_bytes, 120 * kM);
    CHECK(p.has_stream);
    CHECK(!p.has_spill);
    CHECK_EQ(p.stream_bytes, 120 * kM);
    CHECK_EQ(p.spill_bytes, 0u);
    CHECK_EQ(p.per_pass_transfer_bytes, 120 * kM);
    CHECK_EQ(p.initial_load_bytes, 840 * kM);
    CHECK_EQ(p.streaming.size(), 2u);
    if (p.streaming.size() == 2u) {
        CHECK(!p.streaming[0].prefetch);
        CHECK(p.streaming[1].prefetch);
        CHECK_EQ(p.streaming[0].bytes, 60 * kM);
        CHECK_EQ(p.streaming[0].storage_device_index, 1u);
        CHECK_EQ(p.streaming[0].execution_device_index, 0u);
        CHECK(p.streaming[0].action == PlacementAction::Stream);
    }
    for (const ShardAssignment & a : p.assignments) {
        if (a.action == PlacementAction::Resident) continue;
        CHECK_EQ(a.storage_device_index, 1u);
        CHECK_EQ(a.device_index, 0u);
        CHECK_EQ(p.device_loads[a.storage_device_index].kind, DeviceKind::Cpu);
    }
    std::string err;
    CHECK(verify_plan(p, in, &err));

    // Synchronous spill variant.
    Input spill = in;
    spill.config.constraints.allow_stream = false;
    Plan sp = plan(spill);
    CHECK(status_is_ok(sp.status));
    CHECK(sp.has_spill);
    CHECK(!sp.has_stream);
    CHECK_EQ(sp.spill_bytes, 120 * kM);

    // No staging preference: the two overflowing layers become CPU-resident.
    Input cpu_res = in;
    cpu_res.config.constraints.prefer_gpu_execution = false;
    Plan cr = plan(cpu_res);
    CHECK(status_is_ok(cr.status));
    CHECK(!cr.has_spill);
    CHECK(!cr.has_stream);
    CHECK_EQ(cr.per_pass_transfer_bytes, 0u);
    CHECK_EQ(cr.device_loads[1].weights_used_bytes, 120 * kM);

    // Transfer budget: initial 840e6 + per-pass 120e6 exceeds 100 bytes.
    Input tight = in;
    tight.config.constraints.max_transfer_bytes = 100u;
    Plan tr = plan(tight);
    CHECK(status_is_red(tr.status));
    CHECK_EQ(std::string(tr.reason),
             std::string("RED:transfer-budget-exceeded"));
    CHECK(tr.transfer_budget_limited);
    CHECK(verify_plan(tr, &err));
}

// SYNTHETIC per-device layer cap: 8 layers fit VRAM but only 4 may live there.
void test_max_layers_per_device() {
    Input in = two_tier_input();
    for (uint32_t i = 0; i < 8; ++i) {
        in.layers.push_back(make_layer(i, "l" + std::to_string(i),
                                       LayerKind::Dense, 10 * kM));
    }
    in.config.constraints.max_layers_per_device = 4u;
    Plan p = plan(in);
    CHECK(status_is_ok(p.status));
    CHECK_EQ(p.device_loads[0].shard_count, 4u);
    CHECK_EQ(p.device_loads[1].shard_count, 4u);
    CHECK_EQ(p.devices_used, 2u);
}

void test_determinism_and_tamper() {
    Input in = two_tier_input();
    in.layers.push_back(make_layer(0, "embed", LayerKind::Embedding, 30 * kM));
    for (uint32_t i = 1; i <= 14; ++i) in.layers.push_back(attention(i));
    in.layers.push_back(make_layer(15, "output", LayerKind::Output, 40 * kM));
    in.config.seed = 7u;

    Plan p1 = plan(in);
    Plan p2 = plan(in);
    CHECK(status_is_ok(p1.status));
    CHECK_EQ(canonical_plan_json(p1), canonical_plan_json(p2));
    CHECK_EQ(p1.plan_sha256, p2.plan_sha256);
    CHECK_EQ(p1.input_sha256, p2.input_sha256);
    CHECK_EQ(p1.plan_sha256.size(), 64u);

    // Seed is bound into the receipt but does not change canonical placement.
    Input seeded = in;
    seeded.config.seed = 8u;
    Plan ps = plan(seeded);
    CHECK(ps.input_sha256 != p1.input_sha256);
    CHECK(ps.plan_sha256 != p1.plan_sha256);
    CHECK_EQ(ps.assignments.size(), p1.assignments.size());
    for (size_t i = 0; i < ps.assignments.size() && i < p1.assignments.size();
         ++i) {
        CHECK_EQ(ps.assignments[i].device_index, p1.assignments[i].device_index);
        CHECK_EQ(ps.assignments[i].expert_begin, p1.assignments[i].expert_begin);
    }

    std::string err;
    CHECK(verify_plan(p1, in, &err));
    CHECK(err.empty());

    Plan tampered = p1;
    tampered.assignments[0].weight_bytes += 1u;
    CHECK(!verify_plan(tampered, &err));
    CHECK(err.find("tamper") != std::string::npos);

    Plan bad_digest = p1;
    bad_digest.plan_sha256[0] =
        (bad_digest.plan_sha256[0] == '0') ? '1' : '0';
    CHECK(!verify_plan(bad_digest, &err));

    Input altered = in;
    altered.layers[0].weight_bytes += 1u;
    CHECK(!verify_plan(p1, altered, &err));
    CHECK(err.find("input-digest") != std::string::npos);
}

void test_invalid_descriptors() {
    Input base = two_tier_input();
    base.layers.push_back(make_layer(0, "l0", LayerKind::Dense, 10 * kM));

    Input in = base;
    in.devices.clear();
    CHECK_EQ(plan(in).status, Status::NoDataNoDevice);

    in = base;
    in.layers.clear();
    CHECK_EQ(plan(in).status, Status::NoDataEmptyModel);

    in = base;
    in.devices[0].id.clear();
    CHECK_EQ(plan(in).status, Status::NoDataMissingField);

    in = base;
    in.devices[0].capacity_bytes = 0;
    CHECK_EQ(plan(in).status, Status::NoDataMissingField);

    in = base;
    in.devices[0].bandwidth_gbps = std::numeric_limits<double>::quiet_NaN();
    CHECK_EQ(plan(in).status, Status::NoDataNonFinite);

    in = base;
    in.devices[0].headroom_bytes = in.devices[0].capacity_bytes;
    CHECK_EQ(plan(in).status, Status::NoDataOutOfRange);

    in = base;
    in.devices[1].id = in.devices[0].id;
    CHECK_EQ(plan(in).status, Status::NoDataDuplicateId);

    in = base;
    in.layers[0].name.clear();
    CHECK_EQ(plan(in).status, Status::NoDataMissingField);

    in = base;
    in.layers[0].name = std::string(kMaxNameBytes + 1u, 'x');
    CHECK_EQ(plan(in).status, Status::NoDataOversized);

    in = base;
    in.layers.push_back(make_layer(0, "dup", LayerKind::Dense, 10 * kM));
    CHECK_EQ(plan(in).status, Status::NoDataDuplicateId);

    in = base;
    in.layers[0] =
        make_layer(0, "moe", LayerKind::Moe, 10 * kM, 0, 4, 0);
    CHECK_EQ(plan(in).status, Status::NoDataMissingField);

    in = base;
    in.layers[0] =
        make_layer(0, "dense-experts", LayerKind::Dense, 10 * kM, 0, 4, 10);
    CHECK_EQ(plan(in).status, Status::NoDataOutOfRange);

    in = base;
    in.layers[0] = make_layer(0, "dense-kv", LayerKind::Dense, 10 * kM, 5 * kM);
    CHECK_EQ(plan(in).status, Status::NoDataOutOfRange);

    in = base;
    in.layers[0].pinned_device = 5;
    CHECK_EQ(plan(in).status, Status::NoDataOutOfRange);

    in = base;
    in.layers[0] = make_layer(0, "empty", LayerKind::Dense, 0);
    CHECK_EQ(plan(in).status, Status::NoDataMissingField);

    in = base;
    in.config.constraints.keep_attention_with_kv = false;
    CHECK_EQ(plan(in).status, Status::NoDataInvalidConfig);
    in.config.constraints.keep_attention_with_kv = true;
    in.config.constraints.gpu_compute_factor = 0.0;
    CHECK_EQ(plan(in).status, Status::NoDataInvalidConfig);

    in = base;
    in.layers.clear();
    for (uint32_t i = 0; i <= kHardMaxLayers; ++i) {
        in.layers.push_back(make_layer(i, "l" + std::to_string(i),
                                       LayerKind::Dense, 1));
    }
    CHECK_EQ(plan(in).status, Status::NoDataOversized);

    // A NODATA plan is still a verifiable receipt.
    in = base;
    in.devices.clear();
    Plan nodata = plan(in);
    std::string err;
    CHECK(verify_plan(nodata, in, &err));
}

void test_contiguity_conflict() {
    Input in = two_tier_input();
    for (uint32_t i = 0; i < 3; ++i) {
        in.layers.push_back(make_layer(i, "l" + std::to_string(i),
                                       LayerKind::Dense, 10 * kM));
    }
    in.layers[0].pinned_device = 0; // GPU
    in.layers[1].pinned_device = 1; // CPU
    in.layers[2].pinned_device = 0; // GPU again -> non-contiguous
    Plan p = plan(in);
    CHECK_EQ(p.status, Status::RedConstraintConflict);
    CHECK_EQ(std::string(p.reason), std::string("RED:constraint-conflict"));

    // Same pins, contiguity disabled -> legal.
    in.config.constraints.require_layer_contiguity = false;
    Plan relaxed = plan(in);
    CHECK(status_is_ok(relaxed.status));
    CHECK_EQ(relaxed.assignments.size(), 3u);

    // Non-consecutive explicit group members cannot be co-located contiguously.
    Input grouped = two_tier_input();
    grouped.layers.push_back(make_layer(0, "a", LayerKind::Dense, 10 * kM));
    grouped.layers.push_back(make_layer(1, "b", LayerKind::Dense, 10 * kM));
    grouped.layers.push_back(make_layer(2, "c", LayerKind::Dense, 10 * kM));
    grouped.layers[0].group = "x";
    grouped.layers[2].group = "x";
    Plan g = plan(grouped);
    CHECK_EQ(g.status, Status::RedConstraintConflict);
}

void test_final_pass_group() {
    Input in = two_tier_input();
    in.layers.push_back(make_layer(0, "embed", LayerKind::Embedding, 10 * kM));
    for (uint32_t i = 1; i <= 3; ++i) {
        in.layers.push_back(make_layer(i, "d" + std::to_string(i),
                                       LayerKind::Dense, 10 * kM));
    }
    in.layers.push_back(make_layer(4, "final_norm", LayerKind::Norm, 5 * kM));
    in.layers[4].shared_across_final_pass = true;
    in.layers.push_back(make_layer(5, "output", LayerKind::Output, 10 * kM));
    in.config.constraints.output_device = DevicePreference::ForceGpu;

    Plan p = plan(in);
    CHECK(status_is_ok(p.status));
    const ShardAssignment * shared = find_assignment(p, 4);
    const ShardAssignment * out = find_assignment(p, 5);
    CHECK(shared != nullptr);
    CHECK(out != nullptr);
    if (shared != nullptr && out != nullptr) {
        CHECK_EQ(shared->device_index, out->device_index);
        CHECK_EQ(p.device_loads[out->device_index].kind, DeviceKind::Gpu);
    }

    // Shared final layer separated from the output layer -> typed RED.
    Input gap = two_tier_input();
    gap.layers.push_back(make_layer(0, "embed", LayerKind::Embedding, 10 * kM));
    gap.layers.push_back(make_layer(1, "d1", LayerKind::Dense, 10 * kM));
    gap.layers.push_back(make_layer(2, "d2", LayerKind::Dense, 10 * kM));
    gap.layers.push_back(make_layer(3, "shared", LayerKind::Norm, 5 * kM));
    gap.layers[3].shared_across_final_pass = true;
    gap.layers.push_back(make_layer(4, "mid", LayerKind::Norm, 5 * kM));
    gap.layers.push_back(make_layer(5, "output", LayerKind::Output, 10 * kM));
    Plan g = plan(gap);
    CHECK_EQ(g.status, Status::RedConstraintConflict);

    // Same model with the final-pass grouping disabled is placeable.
    gap.config.constraints.final_pass_shared_with_output = false;
    Plan ok = plan(gap);
    CHECK(status_is_ok(ok.status));
}

// SYNTHETIC tight-CPU fixture: the whole model fits on neither device alone but
// fits across GPU + CPU, so the control is infeasible while the planner is not.
void test_control_infeasible_comparison() {
    Input in;
    in.devices = {standard_gpu(), make_cpu("cpu0", 500 * kM, 100 * kM)};
    in.layers.push_back(make_layer(0, "embed", LayerKind::Embedding, 30 * kM));
    for (uint32_t i = 1; i <= 14; ++i) in.layers.push_back(attention(i));
    in.layers.push_back(make_layer(15, "output", LayerKind::Output, 40 * kM));

    Plan p = plan(in);
    CHECK(status_is_ok(p.status));
    Plan control = plan_all_or_nothing(in);
    CHECK_EQ(control.status, Status::NoDataInsufficientCapacity);
    CHECK(!control.feasible);
    const Comparison cmp = compare_plans(p, control);
    CHECK_EQ(std::string(cmp.verdict), std::string("control-infeasible"));
    CHECK(cmp.planner_feasible);
    CHECK(!cmp.control_feasible);
    CHECK(cmp.vram_delta_bytes > 0);
}

} // namespace

int main() {
    test_labels_and_dtypes();
    test_dense_fits_vram();
    test_split_cpu_gpu_contiguity();
    test_impossible_capacity_nodata();
    test_embedding_output_constraints();
    test_moe_expert_split();
    test_ssm_layers();
    test_spill_and_stream_plan();
    test_max_layers_per_device();
    test_determinism_and_tamper();
    test_invalid_descriptors();
    test_contiguity_conflict();
    test_final_pass_group();
    test_control_infeasible_comparison();
    std::printf("model_shard_plan tests: %d passed, %d failed\n", g_tr.passed,
                g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
