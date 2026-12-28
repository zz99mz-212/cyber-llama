// Standalone C++17 unit test for cyber_llama::request_queue (R261).
// Zero external test framework dependencies.
//
// SYNTHETIC ONLY: every timestamp, request, budget, cancellation, deadline and
// trace below is scripted by the test harness. This is NOT a live server run,
// NOT a production call path, and NOT evidence of live scheduler/model/KV
// behavior. Classical CPU scalar prototype only: no threads, wall clock,
// randomness, quantum algorithm or quantum speedup.
//
// Covers: priority classes / weighted fairness / aging override, deadline
// expiry / cancellation / backpressure, admission rejections and refunds,
// prefill/decode stages, prefix hints, deterministic ordering and receipts,
// SHA/config digests, tamper guards, bounded history, and matched
// FCFS/static-priority synthetic control comparison.

#include "cyber_llama/request_queue.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line,
               const std::string & msg = "") {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line,
                         expr, msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) \
    g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::request_queue;

bool contains(const std::string & text, const std::string & needle) {
    return text.find(needle) != std::string::npos;
}

Request mk(uint64_t id, uint64_t arrival = 0,
           PriorityClass priority = PriorityClass::Normal,
           uint32_t prompt = 4u, uint32_t output = 2u) {
    Request r;
    r.id = id;
    r.arrival_ns = arrival;
    r.priority = priority;
    r.prompt_tokens = prompt;
    r.output_tokens = output;
    return r;
}

Config roomy_config() {
    Config c;
    c.max_queue = 64u;
    c.backpressure_soft_watermark = 48u;
    c.max_active_slots = 2u;
    c.token_budget = 1ULL << 20u;
    c.context_budget_tokens = 1ULL << 20u;
    c.memory_free_bytes = 1ULL << 30u;
    c.memory_usable_percent = 100u;
    c.memory_headroom_bytes = 0u;
    c.model_weights_bytes = 0u;
    c.compute_scratch_bytes_per_slot = 0u;
    c.kv_bytes_per_token = 1u;
    c.starvation_threshold_ns = 10000000u;
    return c;
}

// Drain queued requests at a fixed timestamp, completing each admission
// immediately, and return admission order.
std::vector<uint64_t> drain_order(RequestQueueScheduler & q, uint64_t now_ns) {
    std::vector<uint64_t> order;
    uint32_t guard = 0;
    while ((q.queued_count() > 0u || q.active_count() > 0u) && guard < 1024u) {
        ++guard;
        const ScheduleResult sr = q.schedule(now_ns);
        CHECK(sr.status.ok());
        for (const AdmissionDecision & d : sr.admissions) {
            order.push_back(d.request_id);
        }
        std::vector<uint64_t> active;
        for (const auto & kv : q.requests()) {
            if (stage_is_active(kv.second.stage)) active.push_back(kv.first);
        }
        for (uint64_t id : active) {
            const Status st = q.complete_request(id, now_ns);
            CHECK(st.ok());
        }
    }
    CHECK(guard < 1024u);
    return order;
}

int class_rank(PriorityClass p) {
    if (p == PriorityClass::Interactive) return 3;
    if (p == PriorityClass::Normal) return 2;
    if (p == PriorityClass::Batch) return 1;
    return 0;
}

PriorityClass request_class(const RequestQueueScheduler & q, uint64_t id) {
    const RequestInfo * info = q.request(id);
    return info ? info->priority : PriorityClass::Normal;
}

// -----------------------------------------------------------------------------
// Labels, config, SHA-256 and resource-planner-like memory budget
// -----------------------------------------------------------------------------

void test_labels_config_sha_memory() {
    std::printf("[SECTION] labels_config_sha_memory (SYNTHETIC)\n");

    CHECK(std::strcmp(execution_class(), "classical-cpu-deterministic") == 0);
    const std::string claim_text = claim();
    CHECK(contains(claim_text, "classical CPU"));
    CHECK(contains(claim_text, "no quantum"));
    CHECK(contains(claim_text, "synthetic"));

    CHECK(std::strcmp(priority_class_name(PriorityClass::Interactive),
                      "interactive") == 0);
    CHECK(std::strcmp(priority_class_name(PriorityClass::Normal), "normal") ==
          0);
    CHECK(std::strcmp(priority_class_name(PriorityClass::Batch), "batch") ==
          0);
    CHECK(std::strcmp(policy_mode_name(PolicyMode::Guarded), "guarded") == 0);
    CHECK(std::strcmp(policy_mode_name(PolicyMode::ControlFcfs),
                      "control_fcfs") == 0);
    CHECK(std::strcmp(policy_mode_name(PolicyMode::ControlStaticPriority),
                      "control_static_priority") == 0);
    CHECK(std::strcmp(stage_name(Stage::Queued), "queued") == 0);
    CHECK(std::strcmp(stage_name(Stage::Prefill), "prefill") == 0);
    CHECK(std::strcmp(stage_name(Stage::Decode), "decode") == 0);
    CHECK(std::strcmp(stage_name(Stage::Completed), "completed") == 0);
    CHECK(std::strcmp(stage_name(Stage::Cancelled), "cancelled") == 0);
    CHECK(std::strcmp(stage_name(Stage::Expired), "expired") == 0);
    CHECK(!stage_is_active(Stage::Queued));
    CHECK(stage_is_active(Stage::Prefill));
    CHECK(stage_is_active(Stage::Decode));
    CHECK(!stage_is_active(Stage::Completed));
    CHECK(stage_is_terminal(Stage::Completed));
    CHECK(stage_is_terminal(Stage::Cancelled));
    CHECK(stage_is_terminal(Stage::Expired));
    CHECK(!stage_is_terminal(Stage::Decode));

    CHECK(std::strcmp(queue_code_reason(QueueCode::QueueFull),
                      "RED:queue-full") == 0);
    CHECK(std::strcmp(queue_code_reason(QueueCode::TokenBudgetExceeded),
                      "RED:token-budget-exceeded") == 0);
    CHECK(std::strcmp(queue_code_reason(QueueCode::MemoryUnknown),
                      "NODATA:memory-unknown") == 0);
    CHECK(std::strcmp(queue_code_reason(QueueCode::DeadlineExpired),
                      "NODATA:deadline-expired") == 0);
    CHECK(std::strcmp(backpressure_level_name(BackpressureLevel::Soft),
                      "soft") == 0);
    CHECK(std::strcmp(event_kind_name(EventKind::DeadlineExpired),
                      "deadline_expired") == 0);

    // FIPS 180-4 known-answer vectors for the local SHA-256.
    CHECK(sha256_hex(std::string("abc")) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex(std::string("")) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex(std::string("abcdbcdecdefdefgefghfghighijhijkijkljklmklm"
                                 "nlmnomnopnopq")) ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    CHECK(is_sha256_hex(sha256_hex(std::string("r261"))));
    CHECK(!is_sha256_hex("ABC"));
    CHECK(!is_sha256_hex(std::string(64u, 'G')));

    Config cfg;
    CHECK(config_valid(cfg));
    CHECK(std::strcmp(config_error(cfg), "OK") == 0);
    const std::string cfg_sha = config_sha256(cfg);
    CHECK(cfg_sha.size() == 64u);
    CHECK(is_sha256_hex(cfg_sha));
    CHECK(config_sha256(cfg) == cfg_sha);
    CHECK(priority_class_weight(cfg, PriorityClass::Interactive) == 4u);
    CHECK(priority_class_weight(cfg, PriorityClass::Normal) == 2u);
    CHECK(priority_class_weight(cfg, PriorityClass::Batch) == 1u);

    Config bad = cfg;
    bad.policy = static_cast<PolicyMode>(99);
    CHECK(!config_valid(bad));
    CHECK(contains(config_error(bad), "policy"));
    bad = cfg;
    bad.max_queue = 0u;
    CHECK(!config_valid(bad));
    CHECK(contains(config_error(bad), "max-queue"));
    bad = cfg;
    bad.backpressure_soft_watermark = cfg.max_queue + 1u;
    CHECK(!config_valid(bad));
    bad = cfg;
    bad.max_active_slots = 0u;
    CHECK(!config_valid(bad));
    bad = cfg;
    bad.token_budget = 0u;
    CHECK(!config_valid(bad));
    bad = cfg;
    bad.context_budget_tokens = kHardMaxBudgetTokens + 1u;
    CHECK(!config_valid(bad));
    bad = cfg;
    bad.memory_usable_percent = 101u;
    CHECK(!config_valid(bad));
    bad = cfg;
    bad.kv_bytes_per_token = 0u;
    CHECK(!config_valid(bad));
    bad = cfg;
    bad.class_weight_batch = 0u;
    CHECK(!config_valid(bad));
    bad = cfg;
    bad.aging_interval_ns = 0u;
    CHECK(!config_valid(bad));
    bad = cfg;
    bad.aging_step = 0u;
    CHECK(!config_valid(bad));
    bad = cfg;
    bad.max_aging_boost = kHardMaxAgingBoost + 1u;
    CHECK(!config_valid(bad));
    bad = cfg;
    bad.max_history = 0u;
    CHECK(!config_valid(bad));

    Config m = cfg;
    m.memory_free_bytes = 1000u;
    m.memory_usable_percent = 80u;
    m.memory_headroom_bytes = 100u;
    m.model_weights_bytes = 100u;
    const MemoryBudget mb = compute_memory_budget(m);
    CHECK(mb.status == QueueCode::Ok);
    CHECK(mb.known);
    CHECK(mb.usable_by_fraction_bytes == 800u);
    CHECK(mb.usable_by_headroom_bytes == 900u);
    CHECK(mb.usable_total_bytes == 800u);
    CHECK(mb.usable_for_requests_bytes == 700u);

    m.memory_known = false;
    const MemoryBudget unknown = compute_memory_budget(m);
    CHECK(unknown.status == QueueCode::MemoryUnknown);
    CHECK(!unknown.known);
    CHECK(unknown.reason == "NODATA:memory-unknown");
    CHECK(unknown.usable_for_requests_bytes == 0u);
}

// -----------------------------------------------------------------------------
// Bounded queue, typed submission rejections, backpressure, timestamp guards
// -----------------------------------------------------------------------------

void test_bounds_backpressure_guards() {
    std::printf("[SECTION] bounds_backpressure_guards (SYNTHETIC)\n");

    Config c = roomy_config();
    c.max_queue = 4u;
    c.backpressure_soft_watermark = 2u;
    c.max_active_slots = 1u;
    RequestQueueScheduler q(c);
    CHECK(q.config_valid());
    CHECK(q.backpressure_status().ok());
    CHECK(q.backpressure_status().reason == "OK:backpressure-none");

    for (uint64_t id = 1u; id <= 4u; ++id) {
        const SubmitResult sr = q.submit(mk(id), 0u);
        CHECK(sr.status.ok());
        CHECK(sr.queued);
        CHECK(sr.id == id);
        CHECK(sr.queue_depth == id);
        if (id == 1u) {
            CHECK(sr.backpressure == BackpressureLevel::None);
        } else if (id < 4u) {
            CHECK(sr.backpressure == BackpressureLevel::Soft);
        } else {
            CHECK(sr.backpressure == BackpressureLevel::Hard);
        }
        if (id == 2u) {
            CHECK(q.backpressure_status().code == QueueCode::BackpressureSoft);
            CHECK(q.backpressure_status().reason ==
                  "NODATA:backpressure-soft");
        }
    }
    CHECK(q.queued_count() == 4u);
    CHECK(q.metrics().max_queue_depth == 4u);
    CHECK(q.backpressure_status().code == QueueCode::BackpressureHard);
    CHECK(q.backpressure_status().reason == "RED:backpressure-hard");

    const SubmitResult full = q.submit(mk(5u), 0u);
    CHECK(full.status.code == QueueCode::QueueFull);
    CHECK(full.status.reason == "RED:queue-full");
    CHECK(!full.queued);
    CHECK(!q.has_request(5u));
    CHECK(q.queued_count() == 4u);
    CHECK(q.metrics().rejected_queue_full == 1u);

    const SubmitResult dup = q.submit(mk(1u), 0u);
    CHECK(dup.status.code == QueueCode::DuplicateRequest);
    CHECK(dup.status.reason == "NODATA:duplicate-request");
    CHECK(q.metrics().rejected_duplicate == 1u);

    Request bad = mk(6u);
    bad.prompt_tokens = 0u;
    const SubmitResult bad_res = q.submit(bad, 0u);
    CHECK(bad_res.status.code == QueueCode::InvalidRequest);
    CHECK(contains(bad_res.status.reason, "RED:invalid-request"));
    CHECK(q.metrics().rejected_invalid_request == 1u);

    Request late = mk(7u);
    late.deadline_ns = 5u;
    const SubmitResult late_res = q.submit(late, 10u);
    CHECK(late_res.status.code == QueueCode::DeadlineExpired);
    CHECK(late_res.status.reason == "NODATA:deadline-expired");
    CHECK(q.metrics().rejected_deadline == 1u);

    Request already_cancelled = mk(8u);
    already_cancelled.cancel_at_ns = 5u;
    const SubmitResult cancelled_res = q.submit(already_cancelled, 10u);
    CHECK(cancelled_res.status.code == QueueCode::Cancelled);
    CHECK(cancelled_res.status.reason == "NODATA:cancelled");
    CHECK(q.metrics().rejected_cancelled == 1u);

    const uint64_t receipts_before = q.receipts().size();
    const ScheduleResult regressed = q.schedule(5u);
    CHECK(regressed.status.code == QueueCode::TimestampRegression);
    CHECK(regressed.status.reason == "NODATA:timestamp-regression");
    CHECK(q.now_ns() == 10u);
    CHECK(q.receipts().size() == receipts_before);
    CHECK(q.metrics().timestamp_rejections == 1u);

    const ScheduleResult overflow_time = q.schedule(kHardMaxTimeNs + 1u);
    CHECK(overflow_time.status.code == QueueCode::InvalidTimestamp);
    CHECK(q.metrics().timestamp_rejections == 2u);
    CHECK(q.now_ns() == 10u);

    // Drain through the single slot; backpressure must clear as the queue empties.
    uint32_t guard = 0;
    while (q.queued_count() > 0u && guard < 16u) {
        ++guard;
        const ScheduleResult sr = q.schedule(10u);
        CHECK(sr.status.ok());
        CHECK(sr.admissions.size() == 1u);
        const Status done = q.complete_request(sr.admissions[0].request_id, 10u);
        CHECK(done.ok());
    }
    CHECK(guard < 16u);
    CHECK(q.queued_count() == 0u);
    CHECK(q.active_count() == 0u);
    CHECK(q.reserved_tokens() == 0u);
    CHECK(q.reserved_context_tokens() == 0u);
    CHECK(q.reserved_memory_bytes() == 0u);
    CHECK(q.current_backpressure() == BackpressureLevel::None);
    CHECK(q.backpressure_status().ok());
    CHECK(q.verify_integrity().ok());
}

// -----------------------------------------------------------------------------
// Priority classes, weighted fairness and aging / starvation override
// -----------------------------------------------------------------------------

void test_priority_fairness_aging() {
    std::printf("[SECTION] priority_fairness_aging (SYNTHETIC)\n");

    // A. Initial priority dispatch across policies.
    {
        Config base = roomy_config();
        base.max_active_slots = 1u;

        auto run3 = [&](PolicyMode mode) {
            Config c = base;
            c.policy = mode;
            RequestQueueScheduler q(c);
            CHECK(q.submit(mk(1u, 0u, PriorityClass::Batch), 0u).status.ok());
            CHECK(q.submit(mk(2u, 0u, PriorityClass::Normal), 0u).status.ok());
            CHECK(q.submit(mk(3u, 0u, PriorityClass::Interactive), 0u)
                      .status.ok());
            return drain_order(q, 0u);
        };
        const std::vector<uint64_t> fcfs =
            run3(PolicyMode::ControlFcfs);
        const std::vector<uint64_t> sp =
            run3(PolicyMode::ControlStaticPriority);
        const std::vector<uint64_t> guarded =
            run3(PolicyMode::Guarded);
        CHECK(fcfs == (std::vector<uint64_t>{1u, 2u, 3u}));
        CHECK(sp == (std::vector<uint64_t>{3u, 2u, 1u}));
        CHECK(!guarded.empty());
        CHECK(guarded[0] == 3u);
    }

    // B. Weighted fair share: 8 Interactive, 4 Normal, 2 Batch all waiting.
    {
        Config c = roomy_config();
        c.policy = PolicyMode::Guarded;
        c.max_active_slots = 1u;
        c.starvation_threshold_ns = 10000000u;
        c.class_weight_interactive = 4u;
        c.class_weight_normal = 2u;
        c.class_weight_batch = 1u;
        RequestQueueScheduler q(c);
        const std::vector<PriorityClass> classes = {
            PriorityClass::Batch, PriorityClass::Interactive,
            PriorityClass::Normal, PriorityClass::Interactive,
            PriorityClass::Batch, PriorityClass::Normal,
            PriorityClass::Interactive, PriorityClass::Normal,
            PriorityClass::Interactive, PriorityClass::Normal,
            PriorityClass::Interactive, PriorityClass::Interactive,
            PriorityClass::Interactive, PriorityClass::Interactive};
        for (uint64_t i = 0; i < classes.size(); ++i) {
            const SubmitResult sr =
                q.submit(mk(i + 1u, 0u, classes[i]), 0u);
            CHECK(sr.status.ok());
        }
        const std::vector<uint64_t> order = drain_order(q, 0u);
        CHECK(order.size() == classes.size());
        const Metrics & m = q.metrics();
        CHECK(m.class_admissions[0] == 8u);
        CHECK(m.class_admissions[1] == 4u);
        CHECK(m.class_admissions[2] == 2u);
        CHECK(m.class_admissions[0] > m.class_admissions[1]);
        CHECK(m.class_admissions[1] > m.class_admissions[2]);
        CHECK(m.class_admissions[2] > 0u);
        CHECK(order[0] == 2u); // Interactive first (id 2)
        auto first_of_class = [&](PriorityClass pc) -> int {
            for (size_t i = 0; i < order.size(); ++i) {
                if (request_class(q, order[i]) == pc) return static_cast<int>(i);
            }
            return -1;
        };
        CHECK(first_of_class(PriorityClass::Batch) >= 0);
        CHECK(first_of_class(PriorityClass::Interactive) == 0);
        CHECK(first_of_class(PriorityClass::Batch) < 6);
        CHECK(q.verify_integrity().ok());
    }

    // C. Aging / starvation override: an aged Batch request is admitted at the
    // hard threshold even while Interactive arrivals keep winning fair share
    // because the Batch class already has a large cumulative served count.
    {
        Config c = roomy_config();
        c.policy = PolicyMode::Guarded;
        c.max_active_slots = 1u;
        c.starvation_threshold_ns = 25u;
        c.aging_interval_ns = 5u;
        c.aging_step = 1u;
        c.max_aging_boost = 4u;
        c.class_weight_interactive = 4u;
        c.class_weight_normal = 2u;
        c.class_weight_batch = 1u;
        RequestQueueScheduler q(c);

        // Pre-serve 10 Batch requests to raise the Batch class's served count.
        for (uint64_t id = 1u; id <= 10u; ++id) {
            CHECK(q.submit(mk(id, 0u, PriorityClass::Batch), 0u).status.ok());
            const ScheduleResult sr = q.schedule(0u);
            CHECK(sr.status.ok());
            CHECK(sr.admissions.size() == 1u);
            CHECK(q.complete_request(sr.admissions[0].request_id, 0u).ok());
        }
        CHECK(q.metrics().class_admissions[2] == 10u);

        // Aged Batch request starts waiting at t=0.
        CHECK(q.submit(mk(100u, 0u, PriorityClass::Batch), 0u).status.ok());

        uint64_t batch_admitted_at = 0u;
        for (uint64_t t = 1u; t <= 30u; ++t) {
            CHECK(q.submit(mk(200u + t, t, PriorityClass::Interactive), t)
                      .status.ok());
            const ScheduleResult sr = q.schedule(t);
            CHECK(sr.status.ok());
            CHECK(sr.admissions.size() == 1u);
            if (sr.admissions[0].request_id == 100u) {
                batch_admitted_at = t;
            }
            for (const AdmissionDecision & d : sr.admissions) {
                CHECK(q.complete_request(d.request_id, t).ok());
            }
            if (batch_admitted_at != 0u) break;
        }
        CHECK(batch_admitted_at == 25u);
        CHECK(q.request(100u) != nullptr);
        if (q.request(100u) != nullptr) {
            CHECK(q.request(100u)->admitted_ns == 25u);
            CHECK(q.request(100u)->arrival_ns == 0u);
            CHECK(q.request(100u)->stage == Stage::Completed);
            CHECK(q.request(100u)->reserved_tokens == 0u);
        }
        CHECK(q.metrics().starvation_override_selections >= 1u);
        CHECK(q.verify_integrity().ok());
    }
}

// -----------------------------------------------------------------------------
// Admission rejections, atomic budgets, refunds, stages, prefix, deadlines
// -----------------------------------------------------------------------------

void test_admission_rejections_refunds_stages() {
    std::printf("[SECTION] admission_rejections_refunds_stages (SYNTHETIC)\n");

    // Token budget rejection: no partial reservation, refund on completion.
    {
        Config c = roomy_config();
        c.max_active_slots = 2u;
        c.token_budget = 50u; // A=30 fits, B=30 would exceed
        RequestQueueScheduler q(c);
        Request a = mk(1u, 0u, PriorityClass::Normal, 10u, 20u);
        Request b = mk(2u, 0u, PriorityClass::Normal, 10u, 20u);
        CHECK(q.submit(a, 0u).status.ok());
        CHECK(q.submit(b, 0u).status.ok());
        const ScheduleResult sr = q.schedule(0u);
        CHECK(sr.status.ok());
        CHECK(sr.admissions.size() == 1u);
        CHECK(sr.admissions[0].request_id == 1u);
        CHECK(sr.blocked_status.code == QueueCode::TokenBudgetExceeded);
        CHECK(sr.blocked_status.reason == "RED:token-budget-exceeded");
        CHECK(sr.blocked_request_id == 2u);
        CHECK(q.active_count() == 1u);
        CHECK(q.reserved_tokens() == 30u);
        CHECK(q.queued_count() == 1u);
        CHECK(q.metrics().rejected_tokens == 1u);

        const AdmissionDecision denied = q.try_admit(2u, 0u);
        CHECK(!denied.admitted);
        CHECK(denied.status.code == QueueCode::TokenBudgetExceeded);
        CHECK(q.active_count() == 1u);
        CHECK(q.reserved_tokens() == 30u);
        CHECK(q.metrics().admission_rejections == 1u);
        CHECK(q.metrics().rejected_tokens == 2u);

        CHECK(q.complete_request(1u, 1u).ok());
        CHECK(q.active_count() == 0u);
        CHECK(q.reserved_tokens() == 0u);
        CHECK(q.metrics().total_tokens_reserved == 30u);
        CHECK(q.metrics().total_tokens_refunded == 30u);
        const ScheduleResult admitted_b = q.schedule(1u);
        CHECK(admitted_b.admissions.size() == 1u);
        CHECK(admitted_b.admissions[0].request_id == 2u);
        CHECK(q.reserved_tokens() == 30u);
        CHECK(q.verify_integrity().ok());
    }

    // Context budget rejection.
    {
        Config c = roomy_config();
        c.max_active_slots = 2u;
        c.context_budget_tokens = 50u;
        RequestQueueScheduler q(c);
        Request a = mk(1u, 0u, PriorityClass::Normal, 10u, 10u);
        a.context_tokens = 40u;
        Request b = mk(2u, 0u, PriorityClass::Normal, 10u, 10u);
        b.context_tokens = 20u;
        CHECK(q.submit(a, 0u).status.ok());
        CHECK(q.submit(b, 0u).status.ok());
        const ScheduleResult sr = q.schedule(0u);
        CHECK(sr.admissions.size() == 1u);
        CHECK(sr.blocked_status.code == QueueCode::ContextBudgetExceeded);
        CHECK(sr.blocked_status.reason == "RED:context-budget-exceeded");
        CHECK(q.reserved_context_tokens() == 40u);
        CHECK(q.active_count() == 1u);
        CHECK(q.metrics().rejected_context == 1u);
        CHECK(q.complete_request(1u, 1u).ok());
        CHECK(q.reserved_context_tokens() == 0u);
        CHECK(q.metrics().total_context_tokens_refunded == 40u);
        CHECK(q.verify_integrity().ok());
    }

    // Memory budget rejection (usable=min(free, free-headroom)-weights).
    {
        Config c = roomy_config();
        c.max_active_slots = 2u;
        c.memory_free_bytes = 5000u;
        c.memory_usable_percent = 100u;
        c.memory_headroom_bytes = 0u;
        c.model_weights_bytes = 1000u; // usable_for_requests = 4000
        c.compute_scratch_bytes_per_slot = 100u;
        c.kv_bytes_per_token = 10u;
        RequestQueueScheduler q(c);
        Request a = mk(1u, 0u, PriorityClass::Normal, 10u, 10u);
        a.context_tokens = 100u; // 1000 + 100 scratch = 1100
        Request b = mk(2u, 0u, PriorityClass::Normal, 10u, 10u);
        b.context_tokens = 400u; // 4000 + 100 scratch = 4100 > 4000
        CHECK(q.submit(a, 0u).status.ok());
        CHECK(q.submit(b, 0u).status.ok());
        const ScheduleResult sr = q.schedule(0u);
        CHECK(sr.admissions.size() == 1u);
        CHECK(sr.blocked_status.code == QueueCode::MemoryBudgetExceeded);
        CHECK(sr.blocked_status.reason == "RED:memory-budget-exceeded");
        CHECK(q.reserved_memory_bytes() == 1100u);
        CHECK(q.active_count() == 1u);
        CHECK(q.metrics().rejected_memory == 1u);
        CHECK(q.complete_request(1u, 1u).ok());
        CHECK(q.reserved_memory_bytes() == 0u);
        CHECK(q.metrics().total_memory_bytes_refunded == 1100u);
        CHECK(q.verify_integrity().ok());
    }

    // Slot rejection.
    {
        Config c = roomy_config();
        c.max_active_slots = 1u;
        RequestQueueScheduler q(c);
        CHECK(q.submit(mk(1u), 0u).status.ok());
        CHECK(q.submit(mk(2u), 0u).status.ok());
        const ScheduleResult sr = q.schedule(0u);
        CHECK(sr.admissions.size() == 1u);
        CHECK(sr.blocked_status.code == QueueCode::SlotBudgetExceeded);
        CHECK(sr.blocked_status.reason == "RED:slot-budget-exceeded");
        CHECK(q.active_count() == 1u);
        CHECK(q.metrics().rejected_slots == 1u);
        CHECK(q.complete_request(1u, 1u).ok());
        const ScheduleResult next = q.schedule(1u);
        CHECK(next.admissions.size() == 1u);
        CHECK(next.admissions[0].request_id == 2u);
        CHECK(q.verify_integrity().ok());
    }

    // Typed NODATA:memory-unknown when memory budget is unavailable.
    {
        Config c = roomy_config();
        c.memory_known = false;
        RequestQueueScheduler q(c);
        CHECK(q.submit(mk(1u), 0u).status.ok());
        const ScheduleResult sr = q.schedule(0u);
        CHECK(sr.admissions.empty());
        CHECK(sr.blocked_status.code == QueueCode::MemoryUnknown);
        CHECK(sr.blocked_status.reason == "NODATA:memory-unknown");
        CHECK(q.active_count() == 0u);
        CHECK(q.reserved_memory_bytes() == 0u);
        CHECK(q.queued_count() == 1u);
        CHECK(q.metrics().rejected_memory_unknown == 1u);
        const AdmissionDecision d = q.try_admit(1u, 0u);
        CHECK(!d.admitted);
        CHECK(d.status.code == QueueCode::MemoryUnknown);
        CHECK(q.verify_integrity().ok());
    }

    // Stages, prefix hints, cancellation refunds, deadline/auto-cancel sweeps.
    {
        Config c = roomy_config();
        c.max_active_slots = 2u;
        c.token_budget = 1000u;
        c.context_budget_tokens = 1000u;
        RequestQueueScheduler q(c);

        Request p1 = mk(10u, 0u);
        p1.prefix_key = 99u;
        p1.shared_prefix_tokens = 2u;
        Request p2 = mk(11u, 0u);
        p2.prefix_key = 99u;
        p2.shared_prefix_tokens = 1u;
        CHECK(q.submit(p1, 0u).status.ok());
        CHECK(q.submit(p2, 0u).status.ok());

        const ScheduleResult sr = q.schedule(0u);
        CHECK(sr.status.ok());
        CHECK(sr.admissions.size() == 2u);
        CHECK(sr.admissions[0].request_id == 10u);
        CHECK(sr.admissions[1].request_id == 11u);
        CHECK(!sr.admissions[0].prefix_hit);
        CHECK(sr.admissions[1].prefix_hit);
        CHECK(q.metrics().prefix_hint_hits == 1u);
        CHECK(q.request(11u) != nullptr);
        if (q.request(11u) != nullptr) {
            CHECK(q.request(11u)->prefix_hit);
            CHECK(q.request(11u)->prefix_source_id == 10u);
            CHECK(q.request(11u)->shared_prefix_tokens == 1u);
        }
        CHECK(q.prefill_count() == 2u);
        CHECK(q.decode_count() == 0u);
        const uint64_t tokens_two = q.reserved_tokens();
        const uint64_t context_two = q.reserved_context_tokens();
        const uint64_t memory_two = q.reserved_memory_bytes();
        CHECK(tokens_two == 12u); // each (4+2)=6
        CHECK(context_two == 12u); // each context=prompt+output=6
        CHECK(memory_two > 0u);

        CHECK(q.finish_prefill(10u, 0u).ok());
        CHECK(q.prefill_count() == 1u);
        CHECK(q.decode_count() == 1u);
        CHECK(q.metrics().prefill_transitions == 1u);
        CHECK(q.request(10u)->stage == Stage::Decode);
        const Status wrong = q.finish_prefill(10u, 0u);
        CHECK(wrong.code == QueueCode::WrongStage);
        CHECK(contains(wrong.reason, "RED:invalid-stage"));
        CHECK(q.finish_prefill(999u, 0u).code == QueueCode::NotFound);

        CHECK(q.complete_request(10u, 0u).ok());
        CHECK(q.metrics().completions == 1u);
        CHECK(q.request(10u)->stage == Stage::Completed);
        CHECK(q.reserved_tokens() == 6u);
        CHECK(q.reserved_context_tokens() == 6u);
        CHECK(q.reserved_memory_bytes() == memory_two / 2u);
        CHECK(q.metrics().total_tokens_refunded == 6u);
        CHECK(q.complete_request(10u, 0u).code == QueueCode::WrongStage);

        const Status cancel_active =
            q.cancel_request(11u, "client gone", 0u);
        CHECK(cancel_active.ok());
        CHECK(contains(cancel_active.reason, "OK:cancelled:client_gone"));
        CHECK(q.request(11u)->stage == Stage::Cancelled);
        CHECK(q.active_count() == 0u);
        CHECK(q.reserved_tokens() == 0u);
        CHECK(q.reserved_context_tokens() == 0u);
        CHECK(q.reserved_memory_bytes() == 0u);
        CHECK(q.metrics().cancellations_active == 1u);
        CHECK(q.metrics().total_tokens_refunded == tokens_two);
        CHECK(q.metrics().total_context_tokens_refunded == context_two);
        CHECK(q.metrics().total_memory_bytes_refunded == memory_two);

        CHECK(q.submit(mk(12u, 1u), 1u).status.ok());
        const Status cancel_queued = q.cancel_request(12u, "queued drop", 1u);
        CHECK(cancel_queued.ok());
        CHECK(q.queued_count() == 0u);
        CHECK(q.metrics().cancellations_queued == 1u);
        CHECK(q.cancel_request(999u, "none", 1u).code == QueueCode::NotFound);
        CHECK(q.cancel_request(12u, "again", 1u).code ==
              QueueCode::WrongStage);

        Request d1 = mk(20u, 1u);
        d1.deadline_ns = 50u;
        Request d2 = mk(21u, 1u);
        d2.deadline_ns = 50u;
        CHECK(q.submit(d1, 1u).status.ok());
        CHECK(q.submit(d2, 1u).status.ok());
        const ScheduleResult expired = q.schedule(100u);
        CHECK(expired.status.ok());
        CHECK(expired.expired_ids.size() == 2u);
        if (expired.expired_ids.size() == 2u) {
            CHECK(expired.expired_ids[0] == 20u);
            CHECK(expired.expired_ids[1] == 21u);
        }
        CHECK(q.request(20u)->stage == Stage::Expired);
        CHECK(q.request(21u)->stage == Stage::Expired);
        CHECK(q.queued_count() == 0u);
        CHECK(q.metrics().deadline_expirations_queued == 2u);

        Request active_deadline = mk(30u, 100u);
        active_deadline.deadline_ns = 150u;
        Request active_cancel = mk(31u, 100u);
        active_cancel.cancel_at_ns = 160u;
        CHECK(q.submit(active_deadline, 100u).status.ok());
        CHECK(q.submit(active_cancel, 100u).status.ok());
        const ScheduleResult admitted_pair = q.schedule(100u);
        CHECK(admitted_pair.admissions.size() == 2u);
        CHECK(q.active_count() == 2u);
        const uint64_t reserved_before_expiry = q.reserved_tokens();
        CHECK(reserved_before_expiry == 12u);

        const ScheduleResult expiry = q.schedule(150u);
        CHECK(expiry.expired_ids.size() == 1u);
        if (!expiry.expired_ids.empty()) {
            CHECK(expiry.expired_ids[0] == 30u);
        }
        CHECK(q.request(30u)->stage == Stage::Expired);
        CHECK(q.request(31u)->stage == Stage::Prefill);
        CHECK(q.active_count() == 1u);
        CHECK(q.reserved_tokens() == 6u);
        CHECK(q.metrics().deadline_expirations_active == 1u);

        const ScheduleResult auto_cancel = q.schedule(160u);
        CHECK(auto_cancel.auto_cancelled_ids.size() == 1u);
        if (!auto_cancel.auto_cancelled_ids.empty()) {
            CHECK(auto_cancel.auto_cancelled_ids[0] == 31u);
        }
        CHECK(q.request(31u)->stage == Stage::Cancelled);
        CHECK(q.active_count() == 0u);
        CHECK(q.reserved_tokens() == 0u);
        CHECK(q.metrics().auto_cancellations == 1u);
        CHECK(q.metrics().total_tokens_refunded ==
              q.metrics().total_tokens_reserved);
        CHECK(q.metrics().total_context_tokens_refunded ==
              q.metrics().total_context_tokens_reserved);
        CHECK(q.metrics().total_memory_bytes_refunded ==
              q.metrics().total_memory_bytes_reserved);
        CHECK(q.verify_integrity().ok());
    }

    // Invalid request field guards.
    {
        Config c = roomy_config();
        RequestQueueScheduler q(c);
        Request r = mk(1u);
        r.shared_prefix_tokens = r.prompt_tokens + 1u;
        CHECK(q.submit(r, 0u).status.code == QueueCode::InvalidRequest);
        r = mk(2u);
        r.context_tokens = 1u; // below prompt_tokens=4
        CHECK(q.submit(r, 0u).status.code == QueueCode::InvalidRequest);
        r = mk(3u, 5u); // future arrival relative to now=0
        CHECK(q.submit(r, 0u).status.code == QueueCode::InvalidRequest);
        auto auto_res = q.submit(mk(0u), 0u);
        CHECK(auto_res.status.ok());
        CHECK(auto_res.assigned_id);
        CHECK(auto_res.id == 1u);
        CHECK(q.next_request_id() == 2u);
    }
}

// -----------------------------------------------------------------------------
// Deterministic ordering, receipts, SHA/tamper guards, bounded history
// -----------------------------------------------------------------------------

struct ScenarioDigest {
    std::vector<std::string> receipt_hashes;
    std::string last_hash;
    uint64_t receipts = 0;
    uint64_t admissions = 0;
    uint64_t completions = 0;
    uint64_t cancellations = 0;
    uint64_t expirations = 0;
    std::vector<uint64_t> order;
};

ScenarioDigest run_deterministic_scenario() {
    Config c = roomy_config();
    c.max_active_slots = 2u;
    c.max_queue = 16u;
    c.backpressure_soft_watermark = 12u;
    c.aging_interval_ns = 5u;
    c.max_aging_boost = 4u;
    c.starvation_threshold_ns = 50u;
    RequestQueueScheduler q(c);
    ScenarioDigest out;

    Request i1 = mk(1u, 0u, PriorityClass::Interactive);
    Request n1 = mk(2u, 0u, PriorityClass::Normal);
    Request b1 = mk(3u, 0u, PriorityClass::Batch);
    b1.prefix_key = 7u;
    b1.shared_prefix_tokens = 1u;
    Request i2 = mk(4u, 5u, PriorityClass::Interactive);
    i2.prefix_key = 7u;
    i2.shared_prefix_tokens = 1u;
    CHECK(q.submit(i1, 0u).status.ok());
    CHECK(q.submit(n1, 0u).status.ok());
    CHECK(q.submit(b1, 0u).status.ok());
    CHECK(q.submit(i2, 5u).status.ok());

    const ScheduleResult s1 = q.schedule(10u);
    CHECK(s1.status.ok());
    for (const AdmissionDecision & d : s1.admissions) {
        out.order.push_back(d.request_id);
    }
    if (!s1.admissions.empty()) {
        CHECK(q.finish_prefill(s1.admissions[0].request_id, 10u).ok());
    }
    const ScheduleResult s2 = q.schedule(10u);
    for (const AdmissionDecision & d : s2.admissions) {
        out.order.push_back(d.request_id);
    }
    for (const auto & kv : q.requests()) {
        if (stage_is_active(kv.second.stage)) {
            CHECK(q.complete_request(kv.first, 20u).ok());
        }
    }
    const ScheduleResult s3 = q.schedule(20u);
    for (const AdmissionDecision & d : s3.admissions) {
        out.order.push_back(d.request_id);
    }
    CHECK(q.submit(mk(5u, 20u), 20u).status.ok());
    CHECK(q.cancel_request(5u, "det cancel", 25u).ok());
    Request d = mk(6u, 25u);
    d.deadline_ns = 40u;
    CHECK(q.submit(d, 25u).status.ok());
    const ScheduleResult s4 = q.schedule(100u);
    CHECK(s4.status.ok());

    out.receipts = q.receipts().size();
    out.last_hash = q.last_receipt_sha256();
    out.admissions = q.metrics().admissions;
    out.completions = q.metrics().completions;
    out.cancellations = q.metrics().cancellations_queued +
                        q.metrics().cancellations_active +
                        q.metrics().auto_cancellations;
    out.expirations = q.metrics().deadline_expirations_queued +
                      q.metrics().deadline_expirations_active;
    for (const Receipt & r : q.receipts()) {
        out.receipt_hashes.push_back(r.receipt_sha256);
    }
    CHECK(q.verify_integrity().ok());
    return out;
}

void test_determinism_receipts_tamper() {
    std::printf("[SECTION] determinism_receipts_tamper (SYNTHETIC)\n");

    const ScenarioDigest a = run_deterministic_scenario();
    const ScenarioDigest b = run_deterministic_scenario();
    CHECK(a.receipts > 0u);
    CHECK(a.receipt_hashes == b.receipt_hashes);
    CHECK(a.last_hash == b.last_hash);
    CHECK(a.receipts == b.receipts);
    CHECK(a.order == b.order);
    CHECK(a.admissions == b.admissions);
    CHECK(a.completions == b.completions);
    CHECK(a.cancellations == b.cancellations);
    CHECK(a.expirations == b.expirations);
    CHECK(a.last_hash != std::string(kGenesisReceiptSha256));

    // Build a fresh controller for receipt inspection and pure tamper tests.
    Config c = roomy_config();
    c.max_active_slots = 1u;
    c.max_history = 64u;
    RequestQueueScheduler q(c);
    CHECK(q.submit(mk(1u, 0u, PriorityClass::Interactive), 0u).status.ok());
    CHECK(q.submit(mk(2u, 0u, PriorityClass::Batch), 0u).status.ok());
    CHECK(q.schedule(10u).status.ok());
    const uint64_t admitted_id = q.receipts().empty() ? 0u : 1u;
    CHECK(q.finish_prefill(admitted_id, 10u).ok());
    CHECK(q.complete_request(admitted_id, 20u).ok());
    CHECK(q.schedule(20u).status.ok());
    CHECK(q.verify_integrity().ok());
    CHECK(verify_receipt_chain(q.receipts()));
    std::string err;
    CHECK(verify_receipt_chain(q.receipts(), &err));
    CHECK(err == "OK");
    CHECK(verify_receipt_chain(std::vector<Receipt>(), &err));
    for (const Receipt & r : q.receipts()) {
        CHECK(verify_receipt_sha256(r));
    }

    const std::vector<Receipt> base = q.receipts();
    CHECK(base.size() >= 3u);
    if (base.size() >= 3u) {
        auto bad_hash = [&](Receipt r) {
            CHECK(!verify_receipt_sha256(r));
        };
        Receipt t = base[1];
        t.receipt_version = 2u;
        bad_hash(t);
        t = base[1];
        t.seq += 1u;
        bad_hash(t);
        t = base[1];
        t.now_ns += 1u;
        bad_hash(t);
        t = base[1];
        t.kind = EventKind::Cancel;
        bad_hash(t);
        t = base[1];
        t.request_id += 1u;
        bad_hash(t);
        t = base[1];
        t.stage = Stage::Decode;
        bad_hash(t);
        t = base[1];
        t.code = QueueCode::QueueFull;
        bad_hash(t);
        t = base[1];
        t.reason += ":x";
        bad_hash(t);
        t = base[1];
        t.queue_depth += 1u;
        bad_hash(t);
        t = base[1];
        t.active_slots += 1u;
        bad_hash(t);
        t = base[1];
        t.reserved_tokens += 1u;
        bad_hash(t);
        t = base[1];
        t.reserved_context_tokens += 1u;
        bad_hash(t);
        t = base[1];
        t.reserved_memory_bytes += 1u;
        bad_hash(t);
        t = base[1];
        t.class_admissions[0] += 1u;
        bad_hash(t);
        t = base[1];
        t.config_sha256 = sha256_hex(std::string("different-config"));
        bad_hash(t);
        t = base[1];
        t.prev_receipt_sha256 = sha256_hex(std::string("broken-link"));
        bad_hash(t);
        t = base[1];
        t.receipt_sha256 = sha256_hex(std::string("tampered"));
        bad_hash(t);

        std::vector<Receipt> chain = base;
        std::swap(chain[0], chain[1]);
        CHECK(!verify_receipt_chain(chain, &err));

        chain = base;
        chain[1].reason += ":x";
        CHECK(!verify_receipt_chain(chain, &err));
        CHECK(!verify_receipt_sha256(chain[1]));

        chain = base;
        chain[1].prev_receipt_sha256 = sha256_hex(std::string("break"));
        chain[1].receipt_sha256 = request_receipt_sha256(chain[1]);
        CHECK(verify_receipt_sha256(chain[1]));
        CHECK(!verify_receipt_chain(chain, &err));
        CHECK(contains(err, "link-mismatch"));

        chain = base;
        chain[1].config_sha256 = sha256_hex(std::string("other-config"));
        chain[1].receipt_sha256 = request_receipt_sha256(chain[1]);
        CHECK(verify_receipt_sha256(chain[1]));
        CHECK(!verify_receipt_chain(chain, &err));
        CHECK(contains(err, "config-mismatch"));

        size_t regression_index = 0u;
        for (size_t i = 2u; i < base.size(); ++i) {
            if (base[i - 1u].now_ns > 0u &&
                base[i].now_ns >= base[i - 1u].now_ns) {
                regression_index = i;
                break;
            }
        }
        CHECK(regression_index > 0u);
        if (regression_index > 0u) {
            chain = base;
            chain[regression_index].now_ns =
                chain[regression_index - 1u].now_ns - 1u;
            chain[regression_index].receipt_sha256 =
                request_receipt_sha256(chain[regression_index]);
            CHECK(!verify_receipt_chain(chain, &err));
            CHECK(contains(err, "time-regression"));
        }

        chain = base;
        chain.erase(chain.begin());
        CHECK(!verify_receipt_chain(chain, &err));
        CHECK(contains(err, "seq-mismatch"));
    }

    // In-memory integrity verification detects corruption and fail-closes.
    {
        RequestQueueScheduler t(c);
        CHECK(t.submit(mk(1u), 0u).status.ok());
        CHECK(t.verify_integrity().ok());
        const uint64_t receipts_before = t.receipts().size();
        const RequestInfo info_before = *t.request(1u);
        // Test-only simulated corruption of the retained in-memory receipt.
        auto & mutable_receipts =
            const_cast<std::vector<Receipt> &>(t.receipts());
        mutable_receipts[0].reason += ":tampered";
        const Status bad = t.verify_integrity();
        CHECK(bad.code == QueueCode::Tampered);
        CHECK(bad.reason == "RED:tampered");
        CHECK(t.tampered());
        CHECK(contains(t.tamper_reason(), "receipt_hash_mismatch"));
        CHECK(t.metrics().tamper_detections == 1u);

        const Status s1 = t.submit(mk(2u), 0u).status;
        CHECK(s1.code == QueueCode::Tampered);
        CHECK(s1.reason == "RED:tampered");
        const ScheduleResult s2 = t.schedule(0u);
        CHECK(s2.status.code == QueueCode::Tampered);
        const AdmissionDecision s3 = t.try_admit(1u, 0u);
        CHECK(s3.status.code == QueueCode::Tampered);
        CHECK(t.finish_prefill(1u, 0u).code == QueueCode::Tampered);
        CHECK(t.complete_request(1u, 0u).code == QueueCode::Tampered);
        CHECK(t.cancel_request(1u, "x", 0u).code == QueueCode::Tampered);
        CHECK(t.verify_integrity().code == QueueCode::Tampered);
        CHECK(t.latch_tamper("again", 0u).code == QueueCode::Tampered);
        CHECK(t.receipts().size() == receipts_before);
        CHECK(t.request(1u) != nullptr);
        if (t.request(1u) != nullptr) {
            CHECK(t.request(1u)->stage == info_before.stage);
            CHECK(t.request(1u)->last_reason == info_before.last_reason);
        }
        CHECK(t.metrics().tamper_ops_rejected >= 7u);
    }

    // External latch_tamper fail-closed.
    {
        RequestQueueScheduler t(c);
        CHECK(t.submit(mk(1u), 0u).status.ok());
        CHECK(t.latch_tamper("persisted receipt mismatch", 100u).ok());
        CHECK(t.tampered());
        CHECK(contains(t.tamper_reason(), "persisted_receipt_mismatch"));
        CHECK(t.metrics().tamper_detections == 1u);
        CHECK(t.schedule(101u).status.code == QueueCode::Tampered);
        CHECK(t.verify_integrity().code == QueueCode::Tampered);
        CHECK(t.latch_tamper("again", 102u).code == QueueCode::Tampered);
        CHECK(t.metrics().tamper_ops_rejected >= 3u);
    }

    // Invalid config dominates; no receipts are written.
    {
        Config bad_cfg = roomy_config();
        bad_cfg.max_queue = 0u;
        RequestQueueScheduler t(bad_cfg);
        CHECK(!t.config_valid());
        CHECK(contains(t.config_error(), "max-queue"));
        CHECK(t.submit(mk(1u), 0u).status.code == QueueCode::InvalidConfig);
        CHECK(t.schedule(0u).status.code == QueueCode::InvalidConfig);
        CHECK(t.latch_tamper("x", 0u).code == QueueCode::InvalidConfig);
        CHECK(t.verify_integrity().code == QueueCode::InvalidConfig);
        CHECK(t.receipts().empty());
        CHECK(!t.tampered());
    }

    // Bounded history retains an anchor that verify_integrity can check.
    {
        Config hist = roomy_config();
        hist.max_history = 4u;
        hist.max_active_slots = 1u;
        RequestQueueScheduler t(hist);
        for (uint64_t i = 1u; i <= 6u; ++i) {
            CHECK(t.submit(mk(i), 0u).status.ok());
            CHECK(t.schedule(0u).status.ok());
            for (const auto & kv : t.requests()) {
                if (stage_is_active(kv.second.stage)) {
                    CHECK(t.complete_request(kv.first, 0u).ok());
                }
            }
        }
        CHECK(t.receipts().size() == 4u);
        CHECK(t.events().size() == 4u);
        CHECK(t.history_truncated() > 0u);
        CHECK(t.verify_integrity().ok());
        CHECK(!verify_receipt_chain(t.receipts(), &err));
        CHECK(contains(err, "seq-mismatch"));
        for (const Receipt & r : t.receipts()) {
            CHECK(verify_receipt_sha256(r));
        }
    }
}

// -----------------------------------------------------------------------------
// Matched FCFS / static-priority controls on a synthetic trace
// -----------------------------------------------------------------------------

struct ControlRun {
    std::vector<uint64_t> order;
    std::array<uint64_t, kPriorityClassCount> class_counts{};
    uint64_t admissions = 0;
    uint64_t completions = 0;
    uint64_t receipts = 0;
    std::string last_hash;
    bool integrity_ok = false;
    bool chain_ok = false;
};

ControlRun run_control_trace(PolicyMode mode) {
    Config c = roomy_config();
    c.policy = mode;
    c.max_active_slots = 1u;
    c.max_queue = 32u;
    c.backpressure_soft_watermark = 24u;
    c.starvation_threshold_ns = 10000000u;
    RequestQueueScheduler q(c);

    // Synthetic trace: 14 requests all arriving at t=0 with mixed classes.
    const std::vector<PriorityClass> classes = {
        PriorityClass::Batch, PriorityClass::Interactive,
        PriorityClass::Normal, PriorityClass::Interactive,
        PriorityClass::Batch, PriorityClass::Normal,
        PriorityClass::Interactive, PriorityClass::Normal,
        PriorityClass::Interactive, PriorityClass::Normal,
        PriorityClass::Interactive, PriorityClass::Interactive,
        PriorityClass::Interactive, PriorityClass::Interactive};
    for (uint64_t i = 0; i < classes.size(); ++i) {
        CHECK(q.submit(mk(i + 1u, 0u, classes[i]), 0u).status.ok());
    }
    ControlRun out;
    out.order = drain_order(q, 0u);
    out.class_counts = q.metrics().class_admissions;
    out.admissions = q.metrics().admissions;
    out.completions = q.metrics().completions;
    out.receipts = q.receipts().size();
    out.last_hash = q.last_receipt_sha256();
    out.integrity_ok = q.verify_integrity().ok();
    out.chain_ok = verify_receipt_chain(q.receipts());
    CHECK(q.queued_count() == 0u);
    CHECK(q.active_count() == 0u);
    CHECK(q.reserved_tokens() == 0u);
    CHECK(q.metrics().total_tokens_refunded ==
          q.metrics().total_tokens_reserved);
    return out;
}

void test_control_comparison() {
    std::printf("[SECTION] control_comparison (SYNTHETIC)\n");

    const ControlRun fcfs = run_control_trace(PolicyMode::ControlFcfs);
    const ControlRun sp =
        run_control_trace(PolicyMode::ControlStaticPriority);
    const ControlRun guarded = run_control_trace(PolicyMode::Guarded);

    CHECK(fcfs.order.size() == 14u);
    CHECK(sp.order.size() == 14u);
    CHECK(guarded.order.size() == 14u);
    CHECK(fcfs.admissions == 14u && sp.admissions == 14u &&
          guarded.admissions == 14u);
    CHECK(fcfs.completions == 14u && sp.completions == 14u &&
          guarded.completions == 14u);
    CHECK(fcfs.integrity_ok && sp.integrity_ok && guarded.integrity_ok);
    CHECK(fcfs.chain_ok && sp.chain_ok && guarded.chain_ok);

    // FCFS control: arrival/id order for equal arrival timestamps.
    if (fcfs.order.size() == 14u) {
        for (uint64_t i = 0; i < 14u; ++i) {
            CHECK(fcfs.order[i] == i + 1u);
        }
    }

    // Static-priority control: strict class rank, arrival/id within class.
    {
        Config sp_cfg = roomy_config();
        sp_cfg.policy = PolicyMode::ControlStaticPriority;
        sp_cfg.max_active_slots = 1u;
        RequestQueueScheduler q(sp_cfg);
        const std::vector<PriorityClass> classes = {
            PriorityClass::Batch, PriorityClass::Interactive,
            PriorityClass::Normal, PriorityClass::Interactive,
            PriorityClass::Batch, PriorityClass::Normal,
            PriorityClass::Interactive, PriorityClass::Normal,
            PriorityClass::Interactive, PriorityClass::Normal,
            PriorityClass::Interactive, PriorityClass::Interactive,
            PriorityClass::Interactive, PriorityClass::Interactive};
        for (uint64_t i = 0; i < classes.size(); ++i) {
            CHECK(q.submit(mk(i + 1u, 0u, classes[i]), 0u).status.ok());
        }
        const std::vector<uint64_t> order = drain_order(q, 0u);
        CHECK(order.size() == 14u);
        int prev_rank = 99;
        for (uint64_t id : order) {
            const RequestInfo * info = q.request(id);
            CHECK(info != nullptr);
            if (info != nullptr) {
                const int rank = class_rank(info->priority);
                CHECK(rank <= prev_rank);
                prev_rank = rank;
            }
        }
        CHECK(!order.empty() && order.front() == 2u);
        CHECK(!order.empty() && order.back() == 5u);
    }

    // Guarded: weighted fair share counts (4:2:1) and no class starvation.
    CHECK(guarded.class_counts[0] == 8u);
    CHECK(guarded.class_counts[1] == 4u);
    CHECK(guarded.class_counts[2] == 2u);
    CHECK(guarded.order.size() == 14u);
    if (guarded.order.size() == 14u) {
        CHECK(guarded.order.front() == 2u); // Interactive first
        const auto it_batch =
            std::find(guarded.order.begin(), guarded.order.end(), 1u);
        CHECK(it_batch != guarded.order.end());
        if (it_batch != guarded.order.end()) {
            const size_t batch_pos =
                static_cast<size_t>(it_batch - guarded.order.begin());
            CHECK(batch_pos < 6u); // admitted early by weighted fairness
            CHECK(batch_pos < 12u); // earlier than static control's first Batch
        }
    }

    // Controls are distinct on the same trace.
    CHECK(fcfs.order != sp.order);
    CHECK(sp.order != guarded.order);

    // Same-policy rerun reproduces receipts and hash bit-for-bit.
    const ControlRun guarded2 = run_control_trace(PolicyMode::Guarded);
    CHECK(guarded2.order == guarded.order);
    CHECK(guarded2.receipts == guarded.receipts);
    CHECK(guarded2.last_hash == guarded.last_hash);
    CHECK(guarded2.class_counts == guarded.class_counts);
}

} // namespace

int main() {
    std::printf("cyber_llama::request_queue test suite (SYNTHETIC ONLY)\n");
    std::printf("claim: %s\n", claim());
    test_labels_config_sha_memory();
    test_bounds_backpressure_guards();
    test_priority_fairness_aging();
    test_admission_rejections_refunds_stages();
    test_determinism_receipts_tamper();
    test_control_comparison();
    std::printf("RESULT: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
