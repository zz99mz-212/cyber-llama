// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module pipeline_parallel; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Clean-room standalone C++17 tests for cyber_llama::pipeline_parallel.
// All fixtures in this file are SYNTHETIC (invented devices/stages/microbatches).
// No external framework; links only the C++ standard library.

#include "cyber_llama/pipeline_parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace cyber_llama::pipeline_parallel;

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

std::string tok(Status s) { return std::string(status_token(s)); }

// SYNTHETIC fixtures --------------------------------------------------------

DeviceSpec make_device(const std::string & id, uint64_t memory,
                       double gflops = 1.0, double bandwidth = 1.0,
                       double latency = 0.0,
                       DeviceKind kind = DeviceKind::Gpu) {
    DeviceSpec d;
    d.id = id;
    d.kind = kind;
    d.memory_bytes = memory;
    d.compute_gflops = gflops;
    d.bandwidth_gbps = bandwidth;
    d.transfer_latency_us = latency;
    return d;
}

StageSpec make_stage(const std::string & name, uint32_t device,
                     uint64_t flops_per_token, uint64_t activation_bytes,
                     uint32_t slots, std::vector<uint32_t> preds,
                     uint64_t weight_bytes = 0) {
    StageSpec s;
    s.name = name;
    s.device_index = device;
    s.compute_flops_per_token = flops_per_token;
    s.activation_bytes = activation_bytes;
    s.buffer_slots = slots;
    s.depends_on = std::move(preds);
    s.weight_bytes = weight_bytes;
    return s;
}

MicrobatchSpec make_mb(const std::string & id, uint32_t tokens = 1,
                       uint64_t release = 0) {
    MicrobatchSpec m;
    m.id = id;
    m.tokens = tokens;
    m.release_us = release;
    return m;
}

// Two stages on two devices, two microbatches.
// compute = 100 us each, transfer = 100 us (100000 B at 1000 B/us).
Input pipeline_input() {
    Input in;
    in.devices = {make_device("d0", 1000000), make_device("d1", 1000000)};
    in.stages = {make_stage("s0", 0, 100000, 100000, 2, {}),
                 make_stage("s1", 1, 100000, 100000, 2, {0})};
    in.microbatches = {make_mb("m0"), make_mb("m1")};
    return in;
}

const Event * find_event(const Schedule & sc, EventKind kind, uint32_t stage,
                         uint32_t mb) {
    for (const Event & e : sc.events) {
        if (e.kind == kind && e.stage_index == stage &&
            e.microbatch_index == mb) {
            return &e;
        }
    }
    return nullptr;
}

uint32_t count_events(const Schedule & sc, EventKind kind) {
    uint32_t n = 0;
    for (const Event & e : sc.events) {
        if (e.kind == kind) ++n;
    }
    return n;
}

// Maximum number of activation buffers simultaneously held by one stage.
// A buffer is held from transfer start to compute end.
uint32_t max_buffer_occupancy(const Schedule & sc, uint32_t stage) {
    std::vector<std::pair<uint64_t, int>> iv;
    for (const Event & c : sc.events) {
        if (c.kind != EventKind::Compute || c.stage_index != stage) continue;
        const Event * x =
            find_event(sc, EventKind::Transfer, stage, c.microbatch_index);
        if (x == nullptr) continue; // source stage holds no input buffer
        const int held = static_cast<int>(c.buffer_slots);
        iv.push_back({x->start_us, +held});
        iv.push_back({c.end_us, -held});
    }
    std::sort(iv.begin(), iv.end(),
              [](const std::pair<uint64_t, int> & a,
                 const std::pair<uint64_t, int> & b) {
                  if (a.first != b.first) return a.first < b.first;
                  return a.second < b.second;
              });
    int cur = 0;
    int best = 0;
    for (const auto & e : iv) {
        cur += e.second;
        best = std::max(best, cur);
    }
    return static_cast<uint32_t>(best);
}

// Explicit dependency/order invariants (independent of verify_schedule).
void check_order_invariants(const Schedule & sc) {
    for (const Event & e : sc.events) {
        if (e.kind != EventKind::Compute) continue;
        if (e.microbatch_index > 0) {
            const Event * prev = find_event(sc, EventKind::Compute,
                                            e.stage_index,
                                            e.microbatch_index - 1);
            CHECK(prev != nullptr);
            if (prev != nullptr) CHECK(e.start_us >= prev->end_us);
        }
        const Event * x =
            find_event(sc, EventKind::Transfer, e.stage_index,
                       e.microbatch_index);
        if (x != nullptr) CHECK(x->end_us <= e.start_us);
    }
    // One compute engine per device: compute intervals never overlap.
    const uint32_t D = sc.metrics.device_count;
    for (uint32_t d = 0; d < D; ++d) {
        std::vector<std::pair<uint64_t, uint64_t>> iv;
        for (const Event & e : sc.events) {
            if (e.kind == EventKind::Compute && e.dst_device_index == d) {
                iv.push_back({e.start_us, e.end_us});
            }
        }
        std::sort(iv.begin(), iv.end());
        for (size_t i = 1; i < iv.size(); ++i) {
            CHECK(iv[i].first >= iv[i - 1].second);
        }
    }
}

// ---------------------------------------------------------------------------

void test_labels_and_tokens() {
    CHECK_EQ(std::string(execution_class()),
             std::string("classical-cpu-deterministic"));
    const std::string note(scope_note());
    CHECK(note.find("Synthetic") != std::string::npos);
    CHECK(note.find("no quantum") != std::string::npos ||
          note.find("no quantum algorithm") != std::string::npos);
    CHECK(note.find("classical") != std::string::npos);

    CHECK_EQ(tok(Status::Ok), std::string("OK"));
    CHECK_EQ(tok(Status::RedCycle), std::string("RED:cycle"));
    CHECK_EQ(tok(Status::RedCapacityExceeded),
             std::string("RED:capacity-exceeded"));
    CHECK_EQ(tok(Status::RedInsufficientBuffers),
             std::string("RED:insufficient-buffers"));
    CHECK_EQ(tok(Status::RedTimeout), std::string("RED:timeout"));
    CHECK_EQ(tok(Status::NoDataCancelled), std::string("NODATA:cancelled"));
    CHECK_EQ(tok(Status::NoDataNonFinite), std::string("NODATA:non-finite"));
    CHECK(status_is_ok(Status::Ok));
    CHECK(status_is_red(Status::RedDeadlock));
    CHECK(status_is_nodata(Status::NoDataOutOfRange));
    CHECK(!status_is_red(Status::NoDataOutOfRange));

    CHECK_EQ(std::string(mode_name(Mode::OverlapPrefetch)),
             std::string("overlap-prefetch"));
    CHECK_EQ(std::string(mode_name(Mode::PipelineNoPrefetch)),
             std::string("pipeline-no-prefetch"));
    CHECK_EQ(std::string(mode_name(Mode::Serial)), std::string("serial"));
    CHECK_EQ(std::string(event_kind_name(EventKind::Transfer)),
             std::string("transfer"));
    CHECK_EQ(std::string(device_kind_name(DeviceKind::Cpu)),
             std::string("cpu"));

    CHECK_EQ(sha256_hex("abc"),
             std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb4"
                         "10ff61f20015ad"));
    CHECK_EQ(sha256_hex("").size(), static_cast<size_t>(64));
}

void test_single_stage() {
    Input in;
    in.devices = {make_device("only", 1000)};
    in.stages = {make_stage("s0", 0, 100000, 0, 1, {})};
    in.microbatches = {make_mb("m0", 2)};
    const Schedule sc = schedule(in);
    CHECK(sc.feasible);
    CHECK_EQ(tok(sc.status), std::string("OK"));
    CHECK_EQ(sc.events.size(), static_cast<size_t>(1));
    CHECK_EQ(sc.events[0].kind, EventKind::Compute);
    CHECK_EQ(sc.events[0].duration_us, uint64_t{200}); // 2 tokens
    CHECK_EQ(sc.metrics.makespan_us, uint64_t{200});
    CHECK_EQ(sc.metrics.transfer_events, 0u);
    CHECK_EQ(sc.metrics.critical_path_us, uint64_t{200});
    CHECK_EQ(sc.metrics.tokens, uint64_t{2});
    CHECK(near_eq(sc.metrics.throughput_microbatches_per_s, 5000.0));
    CHECK(verify_schedule(sc));
    CHECK(verify_schedule(sc, in));
}

void test_transfer_latency_bytes() {
    Input in;
    in.devices = {make_device("d0", 1000000, 1.0, 1.0, 10.0),
                  make_device("d1", 1000000, 1.0, 1.0, 10.0)};
    in.stages = {make_stage("s0", 0, 100000, 100000, 2, {}),
                 make_stage("s1", 1, 100000, 100000, 2, {0})};
    in.microbatches = {make_mb("m0")};
    const Schedule sc = schedule(in);
    CHECK(sc.feasible);
    const Event * x = find_event(sc, EventKind::Transfer, 1, 0);
    CHECK(x != nullptr);
    if (x != nullptr) {
        CHECK_EQ(x->bytes, uint64_t{100000});
        CHECK_EQ(x->duration_us, uint64_t{110}); // 100 transfer + 10 latency
        CHECK_EQ(x->src_device_index, 0u);
        CHECK_EQ(x->dst_device_index, 1u);
        CHECK_EQ(x->buffer_slots, 1u);
    }
    const Event * c1 = find_event(sc, EventKind::Compute, 1, 0);
    CHECK(c1 != nullptr);
    if (c1 != nullptr && x != nullptr) CHECK_EQ(c1->start_us, x->end_us);
}

void test_overlap_vs_controls() {
    const Input in = pipeline_input();
    const Comparison cmp = compare(in);
    CHECK(cmp.ok);
    CHECK_EQ(cmp.status_token, std::string("OK"));
    CHECK_EQ(cmp.overlap_makespan_us, uint64_t{400});
    CHECK_EQ(cmp.no_prefetch_makespan_us, uint64_t{500});
    CHECK_EQ(cmp.serial_makespan_us, uint64_t{600});
    CHECK(cmp.overlap_makespan_us < cmp.no_prefetch_makespan_us);
    CHECK(cmp.no_prefetch_makespan_us < cmp.serial_makespan_us);
    CHECK(near_eq(cmp.speedup_vs_serial, 1.5));
    CHECK(near_eq(cmp.speedup_vs_no_prefetch, 1.25));
    CHECK_EQ(cmp.saved_vs_serial_us, uint64_t{200});
    CHECK_EQ(cmp.saved_vs_no_prefetch_us, uint64_t{100});
    CHECK_EQ(cmp.overlap_stall_us, uint64_t{0});
    CHECK_EQ(cmp.no_prefetch_stall_us, uint64_t{100});
    CHECK_EQ(cmp.serial_stall_us, uint64_t{0});
    CHECK(near_eq(cmp.overlap_throughput, 5000.0));
    CHECK(near_eq(cmp.no_prefetch_throughput, 4000.0));
    CHECK(near_eq(cmp.serial_throughput, 1000000.0 / 300.0));
    CHECK_EQ(cmp.verdict, std::string("overlap-faster"));

    Input overlap_in = in;
    overlap_in.config.mode = Mode::OverlapPrefetch;
    const Schedule overlap = schedule(overlap_in);
    CHECK(overlap.feasible);
    CHECK_EQ(overlap.metrics.makespan_us, uint64_t{400});
    CHECK_EQ(overlap.metrics.total_compute_us, uint64_t{400});
    CHECK_EQ(overlap.metrics.total_transfer_us, uint64_t{200});
    CHECK_EQ(overlap.metrics.prefetch_events, 1u);
    CHECK_EQ(overlap.metrics.bubble_us, uint64_t{400});
    CHECK_EQ(count_events(overlap, EventKind::Compute), 4u);
    CHECK_EQ(count_events(overlap, EventKind::Transfer), 2u);
    CHECK(near_eq(overlap.metrics.compute_utilization, 0.5));
    CHECK_EQ(overlap.metrics.critical_path_us, uint64_t{300});
    CHECK(overlap.metrics.makespan_us >= overlap.metrics.critical_path_us);

    Input no_prefetch_in = in;
    no_prefetch_in.config.mode = Mode::PipelineNoPrefetch;
    const Schedule no_prefetch = schedule(no_prefetch_in);
    CHECK(no_prefetch.feasible);
    CHECK_EQ(no_prefetch.metrics.makespan_us, uint64_t{500});
    CHECK_EQ(no_prefetch.metrics.total_stall_us, uint64_t{100});
    CHECK_EQ(no_prefetch.metrics.prefetch_events, 0u);

    Input serial_in = in;
    serial_in.config.mode = Mode::Serial;
    const Schedule serial = schedule(serial_in);
    CHECK(serial.feasible);
    CHECK_EQ(serial.metrics.makespan_us, uint64_t{600});
    CHECK_EQ(serial.metrics.prefetch_events, 0u);
    CHECK_EQ(serial.metrics.event_count, 6u); // 2 transfers + 4 computes
}

void test_invariants_and_determinism() {
    Input in = pipeline_input();
    const Schedule a = schedule(in);
    const Schedule b = schedule(in);
    CHECK(a.feasible);
    CHECK_EQ(a.schedule_sha256, b.schedule_sha256);
    CHECK_EQ(a.input_sha256, b.input_sha256);
    CHECK_EQ(canonical_schedule_json(a), canonical_schedule_json(b));
    CHECK_EQ(compute_schedule_sha256(a), a.schedule_sha256);
    CHECK_EQ(compute_input_sha256(in), a.input_sha256);
    CHECK(verify_schedule(a));
    CHECK(verify_schedule(a, in));
    check_order_invariants(a);

    // Dense canonical event sequence + chronological order.
    for (size_t i = 0; i < a.events.size(); ++i) {
        CHECK_EQ(a.events[i].seq, static_cast<uint32_t>(i));
        if (i > 0) CHECK(a.events[i].start_us >= a.events[i - 1].start_us);
    }

    // Tamper: event field.
    Schedule t1 = a;
    t1.events[0].start_us += 1;
    std::string err1;
    CHECK(!verify_schedule(t1, &err1));
    CHECK_EQ(err1, std::string("schedule-digest-tamper"));

    // Tamper: metrics.
    Schedule t2 = a;
    t2.metrics.makespan_us += 1;
    CHECK(!verify_schedule(t2));

    // Tamper: digest itself.
    Schedule t3 = a;
    t3.schedule_sha256[0] = t3.schedule_sha256[0] == '0' ? '1' : '0';
    CHECK(!verify_schedule(t3));

    // Tamper: event count metric.
    Schedule t4 = a;
    t4.metrics.event_count += 1;
    CHECK(!verify_schedule(t4));

    // Input binding: a changed input no longer verifies.
    Input changed = in;
    changed.microbatches[0].tokens = 3;
    std::string err2;
    CHECK(!verify_schedule(a, changed, &err2));
    CHECK_EQ(err2, std::string("input-binding"));

    // Typed verification: OK / RED:tamper / RED:invariant / NODATA.
    CHECK(verify_schedule_status(a) == Status::Ok);
    CHECK(verify_schedule_status(t3) == Status::RedTamper); // digest tamper
    CHECK(verify_schedule_status(a, &changed) == Status::RedTamper);
    Schedule invariant = a;
    invariant.metrics.makespan_us += 1;
    invariant.schedule_sha256 = compute_schedule_sha256(invariant);
    CHECK(verify_schedule_status(invariant) == Status::RedInvariant);
    Schedule missing = a;
    missing.schedule_sha256.clear();
    CHECK(verify_schedule_status(missing) == Status::NoDataMissingField);
}

void test_double_buffering() {
    Input overlap_in = pipeline_input();
    const Schedule overlap = schedule(overlap_in);
    CHECK_EQ(max_buffer_occupancy(overlap, 1), 2u); // double buffered

    Input plain_in = pipeline_input();
    plain_in.config.mode = Mode::PipelineNoPrefetch;
    const Schedule plain = schedule(plain_in);
    CHECK_EQ(max_buffer_occupancy(plain, 1), 1u); // single buffer control

    // More slots never exceed the configured cap.
    Input wide_in = pipeline_input();
    wide_in.stages[1].buffer_slots = 4;
    const Schedule wide = schedule(wide_in);
    CHECK(wide.feasible);
    CHECK(max_buffer_occupancy(wide, 1) <= 4u);
}

void test_diamond_dag() {
    Input in;
    in.devices = {make_device("d0", 1000000), make_device("d1", 1000000),
                  make_device("d2", 1000000), make_device("d3", 1000000)};
    in.stages = {make_stage("s0", 0, 100000, 100000, 2, {}),
                 make_stage("s1", 1, 100000, 100000, 2, {0}),
                 make_stage("s2", 2, 100000, 100000, 2, {0}),
                 make_stage("s3", 3, 100000, 100000, 2, {1, 2})};
    in.microbatches = {make_mb("m0")};
    const Schedule sc = schedule(in);
    CHECK(sc.feasible);
    CHECK_EQ(sc.metrics.makespan_us, uint64_t{600});
    CHECK_EQ(sc.metrics.compute_events, 4u);
    CHECK_EQ(sc.metrics.transfer_events, 3u);

    const Event * x3 = find_event(sc, EventKind::Transfer, 3, 0);
    CHECK(x3 != nullptr);
    if (x3 != nullptr) {
        CHECK_EQ(x3->bytes, uint64_t{200000});
        CHECK_EQ(x3->buffer_slots, 2u);
        CHECK_EQ(x3->duration_us, uint64_t{200}); // 2 x 100 us edges
        CHECK_EQ(x3->start_us, uint64_t{300});    // max(C1 end, C2 end)
    }
    const Event * c1 = find_event(sc, EventKind::Compute, 1, 0);
    const Event * c2 = find_event(sc, EventKind::Compute, 2, 0);
    const Event * c3 = find_event(sc, EventKind::Compute, 3, 0);
    CHECK(c1 != nullptr && c2 != nullptr && c3 != nullptr);
    if (c1 != nullptr && c2 != nullptr && c3 != nullptr) {
        CHECK(c3->start_us >= c1->end_us);
        CHECK(c3->start_us >= c2->end_us);
    }
    CHECK_EQ(max_buffer_occupancy(sc, 3), 2u);
    CHECK(verify_schedule(sc, in));
}

void test_capacity_red() {
    Input in = pipeline_input();
    in.devices[1].memory_bytes = 100000; // stage 1 needs 2 slots * 100000
    const Schedule sc = schedule(in);
    CHECK(!sc.feasible);
    CHECK_EQ(tok(sc.status), std::string("RED:capacity-exceeded"));
    CHECK_EQ(sc.events.size(), static_cast<size_t>(0));
    // Typed failure still has an internally consistent receipt.
    CHECK(verify_schedule(sc));

    Input weights = pipeline_input();
    weights.stages[0].weight_bytes = 2000000;
    const Schedule wsc = schedule(weights);
    CHECK_EQ(tok(wsc.status), std::string("RED:capacity-exceeded"));
}

void test_insufficient_buffers() {
    Input in;
    in.devices = {make_device("d0", 1000000), make_device("d1", 1000000),
                  make_device("d2", 1000000)};
    in.stages = {make_stage("s0", 0, 100000, 100000, 2, {}),
                 make_stage("s1", 1, 100000, 100000, 2, {0}),
                 make_stage("s2", 2, 100000, 100000, 1, {0, 1})};
    in.microbatches = {make_mb("m0")};
    const Schedule sc = schedule(in);
    CHECK(!sc.feasible);
    CHECK_EQ(tok(sc.status), std::string("RED:insufficient-buffers"));
}

void test_cycle_red() {
    Input in;
    in.devices = {make_device("d0", 1000000)};
    in.stages = {make_stage("s0", 0, 100000, 0, 2, {1}),
                 make_stage("s1", 0, 100000, 0, 2, {0})};
    in.microbatches = {make_mb("m0")};
    const Schedule sc = schedule(in);
    CHECK(!sc.feasible);
    CHECK_EQ(tok(sc.status), std::string("RED:cycle"));

    Input self = in;
    self.stages = {make_stage("s0", 0, 100000, 0, 2, {0})};
    const Schedule ssc = schedule(self);
    CHECK_EQ(tok(ssc.status), std::string("RED:cycle"));
}

void test_nonfinite_and_range() {
    auto expect = [](Input in, const char * token) {
        const Schedule sc = schedule(in);
        CHECK_MSG(tok(sc.status) == token, tok(sc.status));
    };
    Input nan_bw = pipeline_input();
    nan_bw.devices[0].bandwidth_gbps =
        std::numeric_limits<double>::quiet_NaN();
    expect(nan_bw, "NODATA:non-finite");

    Input inf_compute = pipeline_input();
    inf_compute.devices[1].compute_gflops =
        std::numeric_limits<double>::infinity();
    expect(inf_compute, "NODATA:non-finite");

    Input neg_latency = pipeline_input();
    neg_latency.devices[0].transfer_latency_us = -1.0;
    expect(neg_latency, "NODATA:out-of-range");

    Input zero_compute = pipeline_input();
    zero_compute.devices[0].compute_gflops = 0.0;
    expect(zero_compute, "NODATA:out-of-range");

    Input bad_device = pipeline_input();
    bad_device.stages[1].device_index = 7;
    expect(bad_device, "NODATA:out-of-range");

    Input bad_dep = pipeline_input();
    bad_dep.stages[1].depends_on = {99};
    expect(bad_dep, "NODATA:out-of-range");

    Input zero_slots = pipeline_input();
    zero_slots.stages[1].buffer_slots = 0;
    expect(zero_slots, "NODATA:out-of-range");

    Input zero_tokens = pipeline_input();
    zero_tokens.microbatches[0].tokens = 0;
    expect(zero_tokens, "NODATA:out-of-range");

    Input dup_dep = pipeline_input();
    dup_dep.stages[1].depends_on = {0, 0};
    expect(dup_dep, "NODATA:invalid-config");
}

void test_timeout_and_cancel() {
    Input timeout = pipeline_input();
    timeout.config.max_time_us = 150;
    const Schedule t = schedule(timeout);
    CHECK(!t.feasible);
    CHECK_EQ(tok(t.status), std::string("RED:timeout"));
    CHECK(verify_schedule(t)); // partial trace is still consistent

    Input serial_timeout = pipeline_input();
    serial_timeout.config.mode = Mode::Serial;
    serial_timeout.config.max_time_us = 150;
    CHECK_EQ(tok(schedule(serial_timeout).status), std::string("RED:timeout"));

    Input cancel = pipeline_input();
    cancel.config.cancel_after_us = 150;
    const Schedule c = schedule(cancel);
    CHECK(!c.feasible);
    CHECK_EQ(tok(c.status), std::string("NODATA:cancelled"));

    Input cancel_now = pipeline_input();
    cancel_now.config.cancel_requested = true;
    const Schedule cn = schedule(cancel_now);
    CHECK_EQ(tok(cn.status), std::string("NODATA:cancelled"));
    CHECK_EQ(cn.events.size(), static_cast<size_t>(0));

    // A generous horizon does not trip.
    Input generous = pipeline_input();
    generous.config.max_time_us = 1000;
    CHECK(schedule(generous).feasible);
}

void test_empty_and_limits() {
    {
        Input in;
        in.stages = {make_stage("s0", 0, 1, 0, 1, {})};
        in.microbatches = {make_mb("m0")};
        CHECK_EQ(tok(schedule(in).status), std::string("NODATA:empty-devices"));
    }
    {
        Input in;
        in.devices = {make_device("d0", 1000)};
        in.microbatches = {make_mb("m0")};
        CHECK_EQ(tok(schedule(in).status), std::string("NODATA:empty-stages"));
    }
    {
        Input in;
        in.devices = {make_device("d0", 1000)};
        in.stages = {make_stage("s0", 0, 1, 0, 1, {})};
        CHECK_EQ(tok(schedule(in).status),
                 std::string("NODATA:empty-microbatches"));
    }
    {
        Input in;
        for (uint32_t i = 0; i < kHardMaxDevices + 1u; ++i) {
            in.devices.push_back(make_device("d" + std::to_string(i), 1000));
        }
        in.stages = {make_stage("s0", 0, 1, 0, 1, {})};
        in.microbatches = {make_mb("m0")};
        CHECK_EQ(tok(schedule(in).status),
                 std::string("NODATA:limit-exceeded"));
    }
    {
        Input in;
        in.devices = {make_device("dup", 1000), make_device("dup", 1000)};
        in.stages = {make_stage("s0", 0, 1, 0, 1, {})};
        in.microbatches = {make_mb("m0")};
        CHECK_EQ(tok(schedule(in).status), std::string("NODATA:duplicate-id"));
    }
    {
        Input in;
        in.devices = {make_device("", 1000)};
        in.stages = {make_stage("s0", 0, 1, 0, 1, {})};
        in.microbatches = {make_mb("m0")};
        CHECK_EQ(tok(schedule(in).status),
                 std::string("NODATA:missing-field"));
    }
}

void test_ingress_serialization() {
    Input in;
    in.devices = {make_device("d0", 1000000), make_device("d1", 1000000)};
    in.stages = {make_stage("s0", 0, 100000, 100000, 2, {}),
                 make_stage("s1", 1, 100000, 100000, 2, {0}),
                 make_stage("s2", 1, 100000, 100000, 2, {0})};
    in.microbatches = {make_mb("m0")};
    const Schedule sc = schedule(in);
    CHECK(sc.feasible);
    const Event * x1 = find_event(sc, EventKind::Transfer, 1, 0);
    const Event * x2 = find_event(sc, EventKind::Transfer, 2, 0);
    CHECK(x1 != nullptr && x2 != nullptr);
    if (x1 != nullptr && x2 != nullptr) {
        CHECK_EQ(x1->start_us, uint64_t{100});
        // Both transfers enter device 1: one ingress engine serializes them.
        CHECK_EQ(x2->start_us, uint64_t{200});
    }
    CHECK(verify_schedule(sc, in));
}

void test_same_device_link() {
    Input in;
    in.devices = {make_device("d0", 1000000, 1.0, 1.0, 10.0)};
    in.stages = {make_stage("s0", 0, 100000, 100000, 2, {}),
                 make_stage("s1", 0, 100000, 100000, 2, {0})};
    in.microbatches = {make_mb("m0")};
    const Schedule sc = schedule(in);
    CHECK(sc.feasible);
    CHECK_EQ(sc.metrics.makespan_us, uint64_t{200});
    const Event * x = find_event(sc, EventKind::Transfer, 1, 0);
    CHECK(x != nullptr);
    if (x != nullptr) {
        CHECK_EQ(x->duration_us, uint64_t{0}); // same-device copy, no link
        CHECK_EQ(x->bytes, uint64_t{100000});
        CHECK(!x->prefetched);
    }
    const Comparison cmp = compare(in);
    CHECK(cmp.ok);
    CHECK_EQ(cmp.verdict, std::string("no-gain"));
    CHECK_EQ(cmp.overlap_makespan_us, cmp.serial_makespan_us);
}

void test_release_times() {
    Input in = pipeline_input();
    in.microbatches[1].release_us = 500;
    const Schedule sc = schedule(in);
    CHECK(sc.feasible);
    for (const Event & e : sc.events) {
        if (e.microbatch_index == 1) CHECK(e.start_us >= 500);
    }
    // release is a floor, not a delay of the first microbatch
    const Event * c00 = find_event(sc, EventKind::Compute, 0, 0);
    CHECK(c00 != nullptr);
    if (c00 != nullptr) CHECK_EQ(c00->start_us, uint64_t{0});
}

} // namespace

int main() {
    test_labels_and_tokens();
    test_single_stage();
    test_transfer_latency_bytes();
    test_overlap_vs_controls();
    test_invariants_and_determinism();
    test_double_buffering();
    test_diamond_dag();
    test_capacity_red();
    test_insufficient_buffers();
    test_cycle_red();
    test_nonfinite_and_range();
    test_timeout_and_cancel();
    test_empty_and_limits();
    test_ingress_serialization();
    test_same_device_link();
    test_release_times();

    std::printf("pipeline_parallel tests: %d passed, %d failed\n", g_tr.passed,
                g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
