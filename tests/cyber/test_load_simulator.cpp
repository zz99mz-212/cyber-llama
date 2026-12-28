// Standalone C++17 unit test suite for cyber_llama::load_simulator
// (deterministic discrete-event serving/load simulator over SYNTHETIC traces).
// Zero external test framework dependencies.
//
// Every workload here is synthetic. This is a classical simulator prototype;
// no quantum/physical interpretation, no hardware measurement and no
// model-quality claim is made.

#include "cyber_llama/load_simulator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::load_simulator;

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line) {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s\n", file, line, expr);
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)

// -----------------------------------------------------------------------------
// Fixtures
// -----------------------------------------------------------------------------

// Power-of-two rates keep every modelled ns duration exact in binary floating
// point, so latency assertions can be exact.
SimConfig base_cfg() {
    SimConfig c;
    c.model.prefill_tokens_per_sec = 1024.0;
    c.model.decode_tokens_per_sec = 128.0;
    c.model.max_batch_tokens = 1024;
    c.model.max_batch_requests = 8;
    c.model.max_prefill_chunk = 1024;
    c.model.slots = 4;
    c.model.kv_bytes_per_token = 1000;
    c.model.vram_kv_bytes = 1ull << 30;
    c.model.prefix_hit_prefill_factor = 0.1;
    c.model.chunked_prefill = true;
    c.service.starvation_threshold_ns = 1000000000ull;
    return c;
}

Request mk(uint64_t id, uint64_t arrival, uint32_t prompt, uint32_t output, int32_t prio = 0) {
    Request r;
    r.id = id;
    r.arrival_ns = arrival;
    r.prompt_tokens = prompt;
    r.output_tokens = output;
    r.priority = prio;
    return r;
}

const RequestRecord * find_rec(const SimResult & res, uint64_t id) {
    for (const RequestRecord & rec : res.requests) {
        if (rec.id == id) return &rec;
    }
    return nullptr;
}

const PriorityStats * find_prio(const SimResult & res, int32_t priority) {
    for (const PriorityStats & ps : res.metrics.per_priority) {
        if (ps.priority == priority) return &ps;
    }
    return nullptr;
}

double mean_wait(const SimResult & res) {
    double sum = 0.0;
    uint64_t n = 0;
    for (const RequestRecord & rec : res.requests) {
        if (rec.code == SimCode::Ok) {
            sum += static_cast<double>(rec.wait_ns);
            ++n;
        }
    }
    return n == 0 ? -1.0 : sum / static_cast<double>(n);
}

uint64_t ttft_gap(const SimResult & res, uint64_t a, uint64_t b) {
    const RequestRecord * ra = find_rec(res, a);
    const RequestRecord * rb = find_rec(res, b);
    if (ra == nullptr || rb == nullptr) return std::numeric_limits<uint64_t>::max();
    return ra->ttft_ns > rb->ttft_ns ? ra->ttft_ns - rb->ttft_ns : rb->ttft_ns - ra->ttft_ns;
}

template <typename F>
Outcome run_bad(F mutate) {
    SimConfig c = base_cfg();
    mutate(c);
    Simulator sim(c);
    return sim.run({}).outcome;
}

// -----------------------------------------------------------------------------
// 0. SHA-256 known-answer vectors (validates the clean-room implementation).
// -----------------------------------------------------------------------------
void test_sha256_vectors() {
    std::printf("[SECTION] sha256 known-answer vectors\n");
    const std::string abc = "abc";
    CHECK(sha256_hex(reinterpret_cast<const uint8_t *>(abc.data()), abc.size()) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex(nullptr, 0) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    // 56-byte message forces the two-block padding path.
    const std::string m = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    CHECK(sha256_hex(reinterpret_cast<const uint8_t *>(m.data()), m.size()) ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
}

// -----------------------------------------------------------------------------
// 1. Configuration validation (typed NODATA, never coerced).
// -----------------------------------------------------------------------------
void test_config_validation() {
    std::printf("[SECTION] configuration validation\n");
    Simulator good(base_cfg());
    CHECK(good.config_status().ok());
    CHECK(good.config().model.slots == 4u);

    CHECK(run_bad([](SimConfig & c) { c.model.slots = 0; }).code == SimCode::InvalidConfig);
    CHECK(run_bad([](SimConfig & c) { c.model.max_batch_requests = 0; }).code == SimCode::InvalidConfig);
    CHECK(run_bad([](SimConfig & c) { c.model.max_batch_tokens = 0; }).code == SimCode::InvalidConfig);
    CHECK(run_bad([](SimConfig & c) { c.model.max_prefill_chunk = 0; }).code == SimCode::InvalidConfig);
    CHECK(run_bad([](SimConfig & c) { c.model.prefill_tokens_per_sec = 0.0; }).code == SimCode::InvalidConfig);
    CHECK(run_bad([](SimConfig & c) { c.model.prefill_tokens_per_sec = std::numeric_limits<double>::quiet_NaN(); }).code == SimCode::InvalidConfig);
    CHECK(run_bad([](SimConfig & c) { c.model.decode_tokens_per_sec = std::numeric_limits<double>::infinity(); }).code == SimCode::InvalidConfig);
    CHECK(run_bad([](SimConfig & c) { c.model.kv_bytes_per_token = 0; }).code == SimCode::InvalidConfig);
    CHECK(run_bad([](SimConfig & c) { c.model.vram_kv_bytes = 0; }).code == SimCode::InvalidConfig);
    CHECK(run_bad([](SimConfig & c) { c.model.prefix_hit_prefill_factor = 1.5; }).code == SimCode::InvalidConfig);
    CHECK(run_bad([](SimConfig & c) { c.model.prefix_hit_prefill_factor = -0.1; }).code == SimCode::InvalidConfig);
    CHECK(run_bad([](SimConfig & c) { c.service.thermal_factor = 0.0; }).code == SimCode::InvalidConfig);
    CHECK(run_bad([](SimConfig & c) { c.service.thermal_factor = 1.5; }).code == SimCode::InvalidConfig);
    CHECK(run_bad([](SimConfig & c) { c.service.max_queue = 0; }).code == SimCode::InvalidConfig);
    CHECK(run_bad([](SimConfig & c) { c.service.step_ns_floor = 0; }).code == SimCode::InvalidConfig);
    CHECK(run_bad([](SimConfig & c) { c.service.starvation_threshold_ns = 0; }).code == SimCode::InvalidConfig);
    CHECK(run_bad([](SimConfig & c) { c.policy = static_cast<QueuePolicy>(99); }).code == SimCode::InvalidConfig);
    CHECK(run_bad([](SimConfig & c) { c.batching = static_cast<BatchingMode>(99); }).code == SimCode::InvalidConfig);

    Simulator invalid(base_cfg());
    CHECK(std::string(sim_code_reason(SimCode::QuietHours)) ==
          "NODATA:local-model-forbidden-quiet-hours");
    CHECK(std::string(queue_policy_name(QueuePolicy::RoundRobin)) == "round-robin");
    CHECK(std::string(batching_mode_name(BatchingMode::Continuous)) == "continuous");
}

// -----------------------------------------------------------------------------
// 2. Structural request validation fails the run closed.
// -----------------------------------------------------------------------------
void test_request_validation() {
    std::printf("[SECTION] request validation\n");
    Simulator sim(base_cfg());

    std::vector<Request> dup{mk(1, 0, 8, 1), mk(1, 10, 8, 1)};
    CHECK(sim.run(dup).outcome.code == SimCode::DuplicateRequest);

    std::vector<Request> empty_req{mk(1, 0, 0, 0)};
    CHECK(sim.run(empty_req).outcome.code == SimCode::InvalidArgument);

    Request bad_prefix = mk(1, 0, 4, 1);
    bad_prefix.cached_prefix_tokens = 5;
    CHECK(sim.run({bad_prefix}).outcome.code == SimCode::InvalidArgument);

    Request bad_cancel = mk(1, 100, 4, 1);
    bad_cancel.cancel_at_ns = 50;
    CHECK(sim.run({bad_cancel}).outcome.code == SimCode::InvalidArgument);
}

// -----------------------------------------------------------------------------
// 3. Empty workload: valid run, typed NODATA metrics.
// -----------------------------------------------------------------------------
void test_empty_workload() {
    std::printf("[SECTION] empty workload typed NODATA\n");
    Simulator sim(base_cfg());
    const SimResult res = sim.run({});
    CHECK(res.outcome.ok());
    CHECK(!res.metrics.has_requests);
    CHECK(res.requests.empty());
    CHECK(res.metrics.requests_total == 0u);
    CHECK(!res.metrics.ttft_ns.available);
    CHECK(res.metrics.ttft_ns.samples == 0u);
    CHECK(!res.metrics.wait_ns.available);
    CHECK(!res.metrics.latency_ns.available);
    CHECK(!res.metrics.throughput_available);
    CHECK(res.metrics.per_priority.empty());
    CHECK(res.receipt_sha256.size() == 64u);
    CHECK(res.receipt_text.find("NODATA:empty") != std::string::npos);
    CHECK(res.receipt_text.find("outcome code=0") != std::string::npos);
}

// -----------------------------------------------------------------------------
// 4. Single-request latency arithmetic (exact power-of-two rates).
// -----------------------------------------------------------------------------
void test_single_request_latency() {
    std::printf("[SECTION] single-request TTFT/TPOT/latency\n");
    Simulator sim(base_cfg());

    const SimResult one = sim.run({mk(1, 0, 128, 1)});
    CHECK(one.outcome.ok());
    CHECK(one.metrics.completed == 1u);
    const RequestRecord * r1 = find_rec(one, 1);
    CHECK(r1 != nullptr);
    CHECK(r1 != nullptr && r1->admitted_ns == 0u);
    CHECK(r1 != nullptr && r1->wait_ns == 0u);
    CHECK(r1 != nullptr && r1->ttft_ns == 125000000ull);   // 128 / 1024 s
    CHECK(r1 != nullptr && r1->latency_ns == 125000000ull);
    CHECK(r1 != nullptr && r1->has_ttft);
    CHECK(r1 != nullptr && !r1->has_tpot);                 // one output token
    CHECK(!one.metrics.tpot_ns.available);

    const SimResult many = sim.run({mk(1, 0, 128, 11)});
    const RequestRecord * r11 = find_rec(many, 1);
    CHECK(r11 != nullptr);
    CHECK(r11 != nullptr && r11->ttft_ns == 125000000ull);
    CHECK(r11 != nullptr && r11->has_tpot);
    CHECK(r11 != nullptr && r11->tpot_ns == 7812500.0);    // 1 / 128 s
    CHECK(r11 != nullptr && r11->latency_ns == 203125000ull); // 125ms + 10 * 7.8125ms
    CHECK(r11 != nullptr && r11->output_generated == 11u);
    CHECK(many.metrics.tpot_ns.available);
    CHECK(many.metrics.tpot_ns.samples == 1u);
    CHECK(many.metrics.ttft_ns.p50_ns == 125000000.0);
}

// -----------------------------------------------------------------------------
// 5. Determinism and receipt tamper detection.
// -----------------------------------------------------------------------------
void test_determinism_and_tamper() {
    std::printf("[SECTION] determinism / receipt tamper\n");
    Simulator sim(base_cfg());
    CHECK(sim.prime_prefix(7, 64).ok());

    std::vector<Request> wl;
    for (uint64_t i = 0; i < 8; ++i) {
        Request r = mk(i + 1, i * 10000000ull, 64, 3, static_cast<int32_t>(i % 3));
        r.prefix_key = (i % 2 == 0) ? 7u : 0u;
        wl.push_back(r);
    }
    const SimResult a = sim.run(wl);
    const SimResult b = sim.run(wl);
    CHECK(a.outcome.ok() && b.outcome.ok());
    CHECK(a.receipt_text == b.receipt_text);
    CHECK(a.receipt_sha256 == b.receipt_sha256);
    CHECK(a.metrics.completed == b.metrics.completed);
    CHECK(a.metrics.busy_ns == b.metrics.busy_ns);
    CHECK(a.metrics.ttft_ns.p95_ns == b.metrics.ttft_ns.p95_ns);

    std::string tampered = a.receipt_text;
    const size_t pos = tampered.find("completed=");
    CHECK(pos != std::string::npos);
    if (pos != std::string::npos) tampered[pos] = tampered[pos] == 'c' ? 'd' : 'c';
    CHECK(receipt_sha256(tampered) != a.receipt_sha256);
    CHECK(receipt_sha256(a.receipt_text) == a.receipt_sha256);

    SimConfig throttled = base_cfg();
    throttled.service.thermal_factor = 0.5;
    Simulator sim2(throttled);
    const SimResult c = sim2.run(wl);
    CHECK(c.receipt_sha256 != a.receipt_sha256);
}

// -----------------------------------------------------------------------------
// 6. Matched control: naive FCFS/static batching vs FCFS/continuous batching.
// -----------------------------------------------------------------------------
void test_continuous_vs_static() {
    std::printf("[SECTION] continuous batching vs static control\n");
    // One long request occupies a slot; shorts arriving later can use the
    // second slot under continuous batching, but a static batch makes them
    // wait until the whole batch drains.
    std::vector<Request> wl;
    wl.push_back(mk(1, 0, 128, 41));            // long
    wl.push_back(mk(2, 50000000ull, 128, 1));   // short
    wl.push_back(mk(3, 100000000ull, 128, 1));  // short

    SimConfig cfg = base_cfg();
    cfg.model.slots = 2;
    cfg.model.max_batch_requests = 2;

    Simulator cont(cfg);
    cfg.batching = BatchingMode::Static;
    Simulator stat(cfg);

    const SimResult rc = cont.run(wl);
    const SimResult rs = stat.run(wl);
    CHECK(rc.outcome.ok() && rs.outcome.ok());
    CHECK(rc.metrics.completed == wl.size());
    CHECK(rs.metrics.completed == wl.size());
    CHECK(rc.metrics.peak_running <= 2u);
    CHECK(rs.metrics.peak_running <= 2u);
    CHECK(mean_wait(rc) >= 0.0);
    CHECK(mean_wait(rs) >= 0.0);
    CHECK(mean_wait(rc) < mean_wait(rs)); // continuous refills freed slots
    const RequestRecord * c2 = find_rec(rc, 2);
    const RequestRecord * s2 = find_rec(rs, 2);
    CHECK(c2 != nullptr && s2 != nullptr);
    CHECK(c2 != nullptr && s2 != nullptr && c2->wait_ns < s2->wait_ns);
}

// -----------------------------------------------------------------------------
// 7. Prefix sharing reduces prefill work.
// -----------------------------------------------------------------------------
void test_prefix_sharing() {
    std::printf("[SECTION] prefix sharing / hit cost\n");
    SimConfig cfg = base_cfg();
    cfg.model.slots = 1;

    Request a = mk(1, 0, 128, 1);
    a.prefix_key = 7;
    Request b = mk(2, 0, 128, 1);
    b.prefix_key = 7;
    Request c = mk(2, 0, 128, 1); // no sharing

    Simulator sim(cfg);
    const SimResult shared = sim.run({a, b});
    const SimResult plain = sim.run({a, c});
    CHECK(shared.outcome.ok() && plain.outcome.ok());
    CHECK(shared.metrics.prefill_work_tokens < plain.metrics.prefill_work_tokens);
    CHECK(shared.metrics.prefill_work_tokens == 141u); // 128 + round(128 * 0.1)
    CHECK(plain.metrics.prefill_work_tokens == 256u);
    const RequestRecord * rb = find_rec(shared, 2);
    CHECK(rb != nullptr && rb->prefix_hit_tokens == 128u);

    CHECK(sim.prime_prefix(99, 64).ok());
    CHECK(sim.prime_prefix(1, 0).code == SimCode::InvalidArgument);
    Request primed = mk(3, 0, 128, 1);
    primed.prefix_key = 99;
    const SimResult rp = sim.run({primed});
    const RequestRecord * r3 = find_rec(rp, 3);
    CHECK(r3 != nullptr && r3->prefix_hit_tokens == 64u);
    CHECK(rp.metrics.prefill_work_tokens == 70u); // round(64 * 0.1 + 64)

    // Boundary factors: 1.0 saves nothing, 0.0 makes the hit free.
    SimConfig no_saving = cfg;
    no_saving.model.prefix_hit_prefill_factor = 1.0;
    Simulator sim_full(no_saving);
    CHECK(sim_full.prime_prefix(5, 128).ok());
    Request all_hit = mk(4, 0, 128, 1);
    all_hit.prefix_key = 5;
    CHECK(sim_full.run({all_hit}).metrics.prefill_work_tokens == 128u);

    SimConfig free_hit = cfg;
    free_hit.model.prefix_hit_prefill_factor = 0.0;
    Simulator sim_free(free_hit);
    CHECK(sim_free.prime_prefix(5, 128).ok());
    CHECK(sim_free.run({all_hit}).metrics.prefill_work_tokens == 0u);
}

// -----------------------------------------------------------------------------
// 8. VRAM cap prevents over-admission; oversized requests are refused.
// -----------------------------------------------------------------------------
void test_vram_admission() {
    std::printf("[SECTION] VRAM admission cap\n");
    SimConfig cfg = base_cfg();
    cfg.model.slots = 4;
    cfg.model.max_batch_requests = 4;
    cfg.model.kv_bytes_per_token = 1000;
    cfg.model.vram_kv_bytes = 10000; // two 6000-byte reservations cannot coexist

    std::vector<Request> wl;
    for (uint64_t i = 1; i <= 4; ++i) wl.push_back(mk(i, 0, 4, 2));
    wl.push_back(mk(99, 0, 20, 1)); // 21000 bytes > arena

    Simulator sim(cfg);
    const SimResult res = sim.run(wl);
    CHECK(res.outcome.ok());
    CHECK(res.metrics.completed == 4u);
    CHECK(res.metrics.peak_running == 1u);
    CHECK(res.metrics.kv_reserved_peak_bytes == 6000u);
    CHECK(res.metrics.kv_reserved_peak_bytes <= res.metrics.kv_capacity_bytes);
    CHECK(res.invariants.no_slot_over_admission);
    CHECK(res.invariants.kv_within_capacity);
    CHECK(res.metrics.rejected_vram == 1u);
    CHECK(res.metrics.rejected == 1u);
    const RequestRecord * big = find_rec(res, 99);
    CHECK(big != nullptr && big->code == SimCode::VramExceeded);
    CHECK(res.receipt_text.find("no_slot_over_admission=1") != std::string::npos);
    CHECK(res.receipt_text.find("kv_within_capacity=1") != std::string::npos);
}

// -----------------------------------------------------------------------------
// 9. Bounded waiting queue: overflow is refused, never dropped silently.
// -----------------------------------------------------------------------------
void test_bounded_queue() {
    std::printf("[SECTION] bounded queue\n");
    SimConfig cfg = base_cfg();
    cfg.model.slots = 1;
    cfg.model.max_batch_requests = 1;
    cfg.service.max_queue = 2;

    std::vector<Request> wl{mk(1, 0, 1024, 1)}; // runs for ~1 s
    for (uint64_t i = 2; i <= 6; ++i) wl.push_back(mk(i, 500000000ull, 1, 1));

    Simulator sim(cfg);
    const SimResult res = sim.run(wl);
    CHECK(res.outcome.ok());
    CHECK(res.metrics.rejected_queue_full == 3u);
    CHECK(res.metrics.rejected == 3u);
    CHECK(res.metrics.completed == 3u); // first + two queued
    CHECK(res.invariants.bounded_queue);
    for (const RequestRecord & rec : res.requests) {
        if (rec.id >= 4) CHECK(rec.code == SimCode::QueueFull);
    }
}

// -----------------------------------------------------------------------------
// 10. Cancellation releases the slot and KV immediately.
// -----------------------------------------------------------------------------
void test_cancellation() {
    std::printf("[SECTION] cancellation\n");
    SimConfig cfg = base_cfg();
    cfg.model.slots = 1;
    cfg.model.kv_bytes_per_token = 10;
    cfg.model.vram_kv_bytes = 12000; // A (10340) and B (5130) cannot coexist

    Request a = mk(1, 0, 1024, 10);
    a.cancel_at_ns = 500000000ull;
    Request b = mk(2, 0, 512, 1);

    Simulator sim(cfg);
    const SimResult res = sim.run({a, b});
    CHECK(res.outcome.ok());
    const RequestRecord * ra = find_rec(res, 1);
    CHECK(ra != nullptr);
    CHECK(ra != nullptr && ra->code == SimCode::Cancelled);
    CHECK(ra != nullptr && ra->completion_ns == 500000000ull);
    CHECK(ra != nullptr && ra->output_generated == 0u);
    CHECK(ra != nullptr && ra->admitted_ns == 0u);
    const RequestRecord * rb = find_rec(res, 2);
    CHECK(rb != nullptr && rb->code == SimCode::Ok);
    CHECK(rb != nullptr && rb->admitted_ns >= 1000000000ull); // only after A's step ends
    CHECK(res.metrics.cancelled == 1u);
    CHECK(res.metrics.completed == 1u);
    CHECK(res.metrics.kv_reserved_peak_bytes == 10340u); // never A + B together
    CHECK(res.metrics.busy_ns >= 1500000000ull);         // A's wasted step still counted
}

// -----------------------------------------------------------------------------
// 11. Quiet-hours and thermal gates fail closed.
// -----------------------------------------------------------------------------
void test_service_gates() {
    std::printf("[SECTION] quiet-hours / thermal gates\n");
    SimConfig cfg = base_cfg();
    cfg.service.quiet_hours = true;
    cfg.service.quiet_hours_until_ns = 1000000000ull;

    std::vector<Request> wl{mk(1, 0, 128, 1), mk(2, 2000000000ull, 128, 1)};
    Simulator quiet(cfg);
    const SimResult rq = quiet.run(wl);
    CHECK(rq.outcome.ok());
    CHECK(rq.metrics.rejected_quiet_hours == 1u);
    CHECK(rq.metrics.completed == 1u);
    const RequestRecord * q1 = find_rec(rq, 1);
    CHECK(q1 != nullptr && q1->code == SimCode::QuietHours);
    CHECK(q1 != nullptr && q1->reason == "NODATA:local-model-forbidden-quiet-hours");

    cfg.service.quiet_hours_override = true;
    Simulator overridden(cfg);
    CHECK(overridden.run(wl).metrics.completed == 2u);

    SimConfig deny = base_cfg();
    deny.service.thermal_deny = true;
    Simulator hot(deny);
    const SimResult rh = hot.run({mk(1, 0, 128, 1), mk(2, 0, 128, 1)});
    CHECK(rh.outcome.ok());
    CHECK(rh.metrics.rejected_thermal == 2u);
    CHECK(rh.metrics.completed == 0u);
    CHECK(!rh.metrics.ttft_ns.available);
    CHECK(!rh.metrics.throughput_available);
}

// -----------------------------------------------------------------------------
// 12. Thermal throttle scales service time.
// -----------------------------------------------------------------------------
void test_thermal_throttle() {
    std::printf("[SECTION] thermal throttle\n");
    Simulator full(base_cfg());
    SimConfig half_cfg = base_cfg();
    half_cfg.service.thermal_factor = 0.5;
    Simulator half(half_cfg);

    const SimResult rf = full.run({mk(1, 0, 128, 1)});
    const SimResult rh = half.run({mk(1, 0, 128, 1)});
    const RequestRecord * f = find_rec(rf, 1);
    const RequestRecord * h = find_rec(rh, 1);
    CHECK(f != nullptr && h != nullptr);
    CHECK(f != nullptr && f->latency_ns == 125000000ull);
    CHECK(h != nullptr && h->latency_ns == 250000000ull);
}

// -----------------------------------------------------------------------------
// 13. Priority ordering and starvation / fairness metric.
// -----------------------------------------------------------------------------
void test_priority_starvation() {
    std::printf("[SECTION] priority starvation / fairness\n");
    SimConfig cfg = base_cfg();
    cfg.model.slots = 1;
    cfg.model.max_batch_requests = 1;

    std::vector<Request> wl;
    wl.push_back(mk(1, 0, 128, 1, -10)); // low priority, earliest id
    for (uint64_t i = 2; i <= 11; ++i) wl.push_back(mk(i, 0, 128, 1, 10));

    Simulator fcfs(cfg);
    cfg.policy = QueuePolicy::StaticPriority;
    Simulator prio(cfg);

    const SimResult rf = fcfs.run(wl);
    const SimResult rp = prio.run(wl);
    CHECK(rf.metrics.completed == wl.size());
    CHECK(rp.metrics.completed == wl.size());

    const RequestRecord * low_f = find_rec(rf, 1);
    const RequestRecord * low_p = find_rec(rp, 1);
    CHECK(low_f != nullptr && low_p != nullptr);
    CHECK(low_f != nullptr && low_f->wait_ns == 0u);       // FCFS: earliest id
    CHECK(low_p != nullptr && low_p->wait_ns > 1000000000ull); // static priority starves it

    const PriorityStats * pf = find_prio(rf, -10);
    const PriorityStats * pp = find_prio(rp, -10);
    CHECK(pf != nullptr && pp != nullptr);
    CHECK(pf != nullptr && pf->starved == 0u);
    CHECK(pp != nullptr && pp->starved == 1u);
    CHECK(rp.metrics.starvation_events >= 1u);
    CHECK(!rp.metrics.per_priority.empty());
    CHECK(rp.metrics.per_priority.front().priority == -10);
}

// -----------------------------------------------------------------------------
// 14. Round-robin slot budget spreads prefill work.
// -----------------------------------------------------------------------------
void test_round_robin_fairness() {
    std::printf("[SECTION] round-robin slot budget\n");
    SimConfig cfg = base_cfg();
    cfg.model.slots = 2;
    cfg.model.max_batch_requests = 2;
    cfg.model.max_batch_tokens = 10;
    cfg.model.max_prefill_chunk = 1024;

    const std::vector<Request> wl{mk(1, 0, 100, 1), mk(2, 0, 100, 1)};

    Simulator fcfs(cfg);
    cfg.policy = QueuePolicy::RoundRobin;
    Simulator rr(cfg);

    const SimResult rf = fcfs.run(wl);
    const SimResult rr_res = rr.run(wl);
    CHECK(rf.metrics.completed == 2u);
    CHECK(rr_res.metrics.completed == 2u);
    CHECK(ttft_gap(rf, 1, 2) > 0u);
    CHECK(ttft_gap(rr_res, 1, 2) == 0u);
    CHECK(ttft_gap(rr_res, 1, 2) < ttft_gap(rf, 1, 2));
}

// -----------------------------------------------------------------------------
// 15. Percentiles, throughput and priority aggregation on a mixed workload.
// -----------------------------------------------------------------------------
void test_percentiles_throughput() {
    std::printf("[SECTION] percentiles / throughput\n");
    SimConfig cfg = base_cfg();
    cfg.model.slots = 4;
    cfg.model.max_batch_requests = 4;

    std::vector<Request> wl;
    for (uint64_t i = 0; i < 20; ++i) {
        wl.push_back(mk(i + 1, i * 10000000ull, 64, static_cast<uint32_t>(2 + (i % 4)),
                        static_cast<int32_t>(i % 5)));
    }

    Simulator sim(cfg);
    const SimResult res = sim.run(wl);
    CHECK(res.outcome.ok());
    CHECK(res.metrics.completed == 20u);
    CHECK(res.metrics.ttft_ns.available);
    CHECK(res.metrics.ttft_ns.samples == 20u);
    CHECK(res.metrics.tpot_ns.available);
    CHECK(res.metrics.tpot_ns.samples == 20u);
    CHECK(res.metrics.wait_ns.available);
    CHECK(res.metrics.latency_ns.available);
    CHECK(res.metrics.ttft_ns.p50_ns <= res.metrics.ttft_ns.p95_ns);
    CHECK(res.metrics.ttft_ns.p95_ns <= res.metrics.ttft_ns.p99_ns);
    CHECK(res.metrics.ttft_ns.p99_ns <= res.metrics.ttft_ns.max_ns);
    CHECK(res.metrics.latency_ns.p50_ns <= res.metrics.latency_ns.p99_ns);
    CHECK(res.metrics.throughput_available);
    CHECK(res.metrics.output_tokens_per_sec > 0.0);
    CHECK(res.metrics.requests_per_sec > 0.0);
    CHECK(res.metrics.utilization > 0.0);
    CHECK(res.metrics.makespan_ns > 0u);
    CHECK(res.metrics.busy_ns > 0u);
    CHECK(res.metrics.per_priority.size() == 5u);
    for (size_t i = 1; i < res.metrics.per_priority.size(); ++i) {
        CHECK(res.metrics.per_priority[i - 1].priority < res.metrics.per_priority[i].priority);
    }
}

// -----------------------------------------------------------------------------
// 16. Zero-output requests: completion without TTFT (typed absence).
// -----------------------------------------------------------------------------
void test_zero_output() {
    std::printf("[SECTION] zero-output requests\n");
    Simulator sim(base_cfg());
    const SimResult res = sim.run({mk(1, 0, 128, 0)});
    CHECK(res.outcome.ok());
    CHECK(res.metrics.completed == 1u);
    const RequestRecord * r = find_rec(res, 1);
    CHECK(r != nullptr && r->completion_ns == 125000000ull);
    CHECK(r != nullptr && !r->has_ttft);
    CHECK(r != nullptr && !r->has_tpot);
    CHECK(!res.metrics.ttft_ns.available); // no first token exists
    CHECK(!res.metrics.tpot_ns.available);
    CHECK(res.metrics.latency_ns.available);

    const SimResult mixed = sim.run({mk(1, 0, 128, 0), mk(2, 0, 128, 2)});
    CHECK(mixed.metrics.ttft_ns.available);
    CHECK(mixed.metrics.ttft_ns.samples == 1u);
}

// -----------------------------------------------------------------------------
// 17. Chunked vs unchunked prefill.
// -----------------------------------------------------------------------------
void test_chunked_prefill() {
    std::printf("[SECTION] chunked prefill\n");
    SimConfig chunked = base_cfg();
    chunked.model.max_batch_tokens = 150;
    chunked.model.max_prefill_chunk = 100;
    Simulator sim_chunked(chunked);
    const SimResult rc = sim_chunked.run({mk(1, 0, 300, 1)});
    CHECK(rc.metrics.completed == 1u);
    CHECK(rc.metrics.steps == 3u);

    SimConfig full = chunked;
    full.model.chunked_prefill = false;
    Simulator sim_full(full);
    const SimResult rf = sim_full.run({mk(1, 0, 300, 1)});
    CHECK(rf.metrics.completed == 1u);
    CHECK(rf.metrics.steps == 1u); // atomic prefill is never stuck behind the budget
    CHECK(rf.metrics.busy_ns == rc.metrics.busy_ns); // chunking conserves modelled work
}

// -----------------------------------------------------------------------------
// 18. Deterministic tie-breaking for equal arrival times.
// -----------------------------------------------------------------------------
void test_tie_break() {
    std::printf("[SECTION] deterministic tie-break\n");
    SimConfig cfg = base_cfg();
    cfg.model.slots = 1;
    cfg.model.max_batch_requests = 1;

    Simulator sim(cfg);
    const SimResult forward = sim.run({mk(7, 0, 128, 1), mk(3, 0, 128, 1)});
    const SimResult reverse = sim.run({mk(3, 0, 128, 1), mk(7, 0, 128, 1)});

    const RequestRecord * f3 = find_rec(forward, 3);
    const RequestRecord * f7 = find_rec(forward, 7);
    const RequestRecord * r3 = find_rec(reverse, 3);
    CHECK(f3 != nullptr && f7 != nullptr && r3 != nullptr);
    CHECK(f3 != nullptr && f7 != nullptr && f3->ttft_ns < f7->ttft_ns);
    CHECK(f3 != nullptr && r3 != nullptr && f3->ttft_ns == r3->ttft_ns);
}

// -----------------------------------------------------------------------------
// 19. Per-request overflow is a typed refusal, not a wrap.
// -----------------------------------------------------------------------------
void test_overflow() {
    std::printf("[SECTION] overflow refusal\n");
    Simulator sim(base_cfg());
    Request huge = mk(1, 0, 0xFFFFFFF0u, 0x20u); // prompt + output > UINT32_MAX
    const SimResult res = sim.run({huge});
    CHECK(res.outcome.ok());
    CHECK(res.metrics.rejected_overflow == 1u);
    const RequestRecord * r = find_rec(res, 1);
    CHECK(r != nullptr && r->code == SimCode::Overflow);

    SimConfig kv_huge = base_cfg();
    kv_huge.model.kv_bytes_per_token = std::numeric_limits<uint64_t>::max();
    Simulator sim_kv(kv_huge);
    const SimResult res_kv = sim_kv.run({mk(2, 0, 1, 1)});
    CHECK(res_kv.metrics.rejected_overflow == 1u);
    CHECK(!res_kv.metrics.ttft_ns.available);
}

} // namespace

int main() {
    std::printf("cyber_llama::load_simulator test suite (synthetic workloads)\n");
    test_sha256_vectors();
    test_config_validation();
    test_request_validation();
    test_empty_workload();
    test_single_request_latency();
    test_determinism_and_tamper();
    test_continuous_vs_static();
    test_prefix_sharing();
    test_vram_admission();
    test_bounded_queue();
    test_cancellation();
    test_service_gates();
    test_thermal_throttle();
    test_priority_starvation();
    test_round_robin_fairness();
    test_percentiles_throughput();
    test_zero_output();
    test_chunked_prefill();
    test_tie_break();
    test_overflow();

    std::printf("checks: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
