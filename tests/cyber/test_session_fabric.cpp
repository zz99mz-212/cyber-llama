// SPDX-License-Identifier: MIT
// Standalone C++17 test suite for cyber_llama::session_fabric.
// Zero external framework dependencies; deterministic CPU-only fixtures.
#include "cyber_llama/session_fabric.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace cyber_llama::session_fabric;

namespace {

struct TestRunner {
    int passed = 0;
    int failed = 0;
    void check(bool cond, const char * expr, const char * file, int line, const std::string & msg = "") {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n",
                         file, line, expr, msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

bool contains(const std::vector<std::string> & v, const std::string & s) {
    return std::find(v.begin(), v.end(), s) != v.end();
}

bool starts_with(const std::string & s, const std::string & p) {
    return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}

SessionFabricConfig base_cfg() {
    SessionFabricConfig c;
    c.max_active_sessions = 4u;
    c.max_prefill_chunks_per_tick = 4u;
    c.prefill_token_budget = 128u;
    c.max_prefill_chunk_tokens = 64u;
    c.decode_token_budget_per_tick = 0u;
    c.kv_memory_budget_bytes = 8ULL * 1024ULL * 1024ULL;
    c.default_kv_bytes_per_token = 1024ULL;
    c.max_sessions_per_prefix_group = 0u;
    c.max_sessions_per_tenant = 0u;
    c.interactive_weight = 4u;
    c.normal_weight = 2u;
    c.background_weight = 1u;
    c.default_max_wait_ticks = 16ULL;
    c.adaptive.enabled = false;
    return c;
}

SessionRequest make_req(const std::string & id, uint32_t prompt, uint32_t decode) {
    SessionRequest r;
    r.req_id = id;
    r.prompt_tokens = prompt;
    r.decode_budget = decode;
    r.prefilled_tokens = 0u;
    r.kv_bytes_per_token = 1024ULL;
    r.context_tokens = prompt + decode;
    return r;
}

void test_enqueue_validation() {
    std::printf("[TEST] enqueue_validation\n");
    SessionFabricConfig cfg = base_cfg();
    cfg.kv_memory_budget_bytes = 4ULL * 1024ULL * 1024ULL;
    SessionFabricScheduler s(cfg);
    std::string reason;

    SessionRequest bad = make_req("", 4u, 0u);
    CHECK(s.enqueue(bad, &reason) == Status::InvalidArgument);
    CHECK(reason == "NODATA:missing-session-id");

    bad = make_req("empty_work", 0u, 0u);
    CHECK(s.enqueue(bad, &reason) == Status::InvalidArgument);
    CHECK(reason == "RED:empty-work");

    bad = make_req("prefill_over", 4u, 1u);
    bad.prefilled_tokens = 5u;
    CHECK(s.enqueue(bad, &reason) == Status::Overflow);
    CHECK(reason == "RED:prefill-overflow");

    bad = make_req("decode_over", 4u, 2u);
    bad.decoded_tokens = 3u;
    CHECK(s.enqueue(bad, &reason) == Status::Overflow);
    CHECK(reason == "RED:decode-overflow");

    bad = make_req("ctx_small", 8u, 1u);
    bad.context_tokens = 4u;
    CHECK(s.enqueue(bad, &reason) == Status::InvalidArgument);
    CHECK(reason == "RED:context-too-small");

    bad = make_req("weight_big", 4u, 1u);
    bad.priority_weight = cfg.max_priority_weight + 1u;
    CHECK(s.enqueue(bad, &reason) == Status::InvalidArgument);
    CHECK(reason == "RED:priority-weight-out-of-range");

    bad = make_req("deadline_past", 4u, 1u);
    bad.deadline_ticks = 1u;
    bad.arrival_tick = 5u;
    CHECK(s.enqueue(bad, &reason) == Status::InvalidArgument);
    CHECK(reason == "RED:deadline-not-in-future");

    bad = make_req("ghost_model", 4u, 1u);
    bad.model_id = "ghost";
    CHECK(s.enqueue(bad, &reason) == Status::ModelUnknown);
    CHECK(starts_with(reason, "NODATA:model-not-registered"));

    bad = make_req("too_much_kv", 4u, 1u);
    bad.context_tokens = 100000u;
    CHECK(s.enqueue(bad, &reason) == Status::KvBudgetExceeded);
    CHECK(reason == "NODATA:kv-budget-exceeded");

    // Valid enqueue with string id.
    SessionRequest ok = make_req("ok_1", 8u, 2u);
    CHECK(s.enqueue(ok, &reason) == Status::Ok);
    CHECK(reason.empty());
    CHECK(s.enqueue(ok, &reason) == Status::Duplicate);
    CHECK(reason == "RED:duplicate-req-id");

    // Valid enqueue with numeric id only.
    SessionRequest num;
    num.session_id = 4242ULL;
    num.prompt_tokens = 4u;
    num.decode_budget = 1u;
    num.kv_bytes_per_token = 1024ULL;
    CHECK(s.enqueue(num, &reason) == Status::Ok);
    SessionSnapshot snap;
    CHECK(s.get_session(4242ULL, &snap, &reason));
    CHECK(snap.req_id == "sid:4242");
    CHECK(snap.session_id == 4242ULL);
    CHECK(snap.state == SessionState::Queued);
    CHECK(snap.priority == PriorityClass::Normal);
    CHECK(snap.priority_weight == cfg.normal_weight);
    CHECK(!snap.holds_slot);

    // Duplicate numeric id.
    SessionRequest num2 = num;
    num2.req_id = "alias";
    CHECK(s.enqueue(num2, &reason) == Status::Duplicate);
    CHECK(reason == "RED:duplicate-session-id");

    // No id at all.
    SessionRequest noid;
    noid.prompt_tokens = 1u;
    noid.kv_bytes = 100ULL;
    CHECK(s.enqueue(noid, &reason) == Status::InvalidArgument);
    CHECK(reason == "NODATA:missing-session-id");

    // Priority weights default per class.
    SessionRequest i = make_req("prio_i", 4u, 1u);
    i.priority = PriorityClass::Interactive;
    CHECK(s.enqueue(i, &reason) == Status::Ok);
    SessionRequest b = make_req("prio_b", 4u, 1u);
    b.priority = PriorityClass::Background;
    CHECK(s.enqueue(b, &reason) == Status::Ok);
    CHECK(s.get_session("prio_i", &snap));
    CHECK(snap.priority_weight == cfg.interactive_weight);
    CHECK(s.get_session("prio_b", &snap));
    CHECK(snap.priority_weight == cfg.background_weight);

    SessionRequest explicit_w = make_req("prio_w", 4u, 1u);
    explicit_w.priority_weight = 7u;
    CHECK(s.enqueue(explicit_w, &reason) == Status::Ok);
    CHECK(s.get_session("prio_w", &snap));
    CHECK(snap.priority_weight == 7u);

    // Unknown KV fail-closed.
    SessionFabricConfig no_kv = base_cfg();
    no_kv.default_kv_bytes_per_token = 0ULL;
    SessionFabricScheduler s_nokv(no_kv);
    SessionRequest unk = make_req("unknown_kv", 4u, 1u);
    unk.kv_bytes_per_token = 0ULL;
    CHECK(s_nokv.enqueue(unk, &reason) == Status::UnknownKv);
    CHECK(reason == "NODATA:kv-unknown");

    // Explicit KV bytes override.
    SessionRequest explicit_kv = make_req("explicit_kv", 16u, 4u);
    explicit_kv.kv_bytes = 4096ULL;
    explicit_kv.kv_bytes_per_token = 0ULL;
    CHECK(s_nokv.enqueue(explicit_kv, &reason) == Status::Ok);
    CHECK(s_nokv.get_session("explicit_kv", &snap));
    CHECK(snap.kv_bytes == 4096ULL);

    // Pending/active queries, missing session typed reason.
    CHECK(s.pending("ok_1"));
    CHECK(!s.active("ok_1"));
    CHECK(!s.pending("missing"));
    CHECK(!s.has_session("missing"));
    CHECK(!s.get_session("missing", &snap, &reason));
    CHECK(starts_with(reason, "NODATA:session-not-found"));

    // Terminal state helpers.
    CHECK(is_terminal_state(SessionState::Completed));
    CHECK(is_terminal_state(SessionState::Cancelled));
    CHECK(is_terminal_state(SessionState::Expired));
    CHECK(!is_terminal_state(SessionState::Queued));
    CHECK(std::string(status_name(Status::UnknownKv)) == "UnknownKv");
    CHECK(std::string(session_state_name(SessionState::Preempted)) == "Preempted");
    CHECK(std::string(priority_class_name(PriorityClass::Background)) == "Background");
}

void test_mixed_prefill_decode_chunks() {
    std::printf("[TEST] mixed_prefill_decode_chunks\n");
    SessionFabricConfig cfg = base_cfg();
    cfg.max_active_sessions = 4u;
    cfg.max_prefill_chunks_per_tick = 3u;
    cfg.prefill_token_budget = 100u;
    cfg.max_prefill_chunk_tokens = 32u;
    SessionFabricScheduler s(cfg);
    std::string reason;

    // Pre-existing decoding session (prefilled full prompt).
    SessionRequest d = make_req("decode_a", 20u, 4u);
    d.prefilled_tokens = 20u;
    d.model_id = "default";
    CHECK(s.enqueue(d, &reason) == Status::Ok);

    // Chunked prefill session needing 70 tokens.
    SessionRequest p = make_req("prefill_a", 70u, 2u);
    CHECK(s.enqueue(p, &reason) == Status::Ok);

    PlanTickResult r1 = s.plan_tick(1u);
    CHECK(r1.status == Status::Ok);
    CHECK(r1.admitted);
    CHECK(r1.refusal_reason.empty());
    CHECK(contains(r1.admitted_ids, "decode_a"));
    CHECK(contains(r1.admitted_ids, "prefill_a"));
    CHECK(r1.decode_req_ids.size() == 1u);
    CHECK(r1.decode_req_ids[0] == "decode_a");
    CHECK(r1.decode_tokens_total == 1u);
    CHECK(r1.decode_by_model.size() == 1u);
    CHECK(r1.decode_by_model[0].model_id == "default");
    CHECK(r1.decode_by_model[0].req_ids.size() == 1u);
    // Prefill chunks: budget 100, chunk 32, max chunks 3 => 32 + 32 + 6 = 70.
    CHECK(r1.prefill_chunks.size() == 3u);
    CHECK(r1.prefill_chunks_dispatched == 3u);
    CHECK(r1.prefill_tokens_total == 70u);
    CHECK(r1.prefill_chunks[0].tokens == 32u);
    CHECK(r1.prefill_chunks[1].tokens == 32u);
    CHECK(r1.prefill_chunks[2].tokens == 6u);
    CHECK(r1.prefill_chunks[0].req_id == "prefill_a");
    CHECK(r1.prefill_chunks[0].start_offset == 0u);
    CHECK(r1.prefill_chunks[0].end_offset == 32u);
    CHECK(r1.prefill_chunks[1].start_offset == 32u);
    CHECK(r1.prefill_chunks[2].end_offset == 70u);
    CHECK(r1.prefill_chunk_req_id == "prefill_a");
    CHECK(r1.prefill_chunk_tokens == 32u);
    CHECK(r1.prefill_chunk_model_id == "default");
    SessionSnapshot snap;
    CHECK(s.get_session("prefill_a", &snap));
    CHECK(snap.state == SessionState::Decoding);
    CHECK(snap.prefilled_tokens == 70u);
    CHECK(snap.served_tokens == 70u);
    CHECK(snap.holds_slot);
    CHECK(s.get_session("decode_a", &snap));
    CHECK(snap.state == SessionState::Decoding);
    CHECK(snap.decoded_tokens == 1u);
    CHECK(r1.fair_share_served.interactive_tokens + r1.fair_share_served.normal_tokens +
              r1.fair_share_served.background_tokens == 71u);
    CHECK(r1.metrics.total_prefill_tokens == 70u);
    CHECK(r1.metrics.total_decode_tokens == 1u);
    CHECK(r1.metrics.active_sessions == 2u);
    CHECK(r1.metrics.kv_used_bytes ==
          1024ULL * (24ULL + 72ULL));

    // Verify receipt of tick 1.
    ReceiptVerification v = SessionFabricScheduler::verify_receipt(r1);
    CHECK(v.ok);
    CHECK(v.status == Status::Ok);
    CHECK(r1.receipt_sha256.size() == 64u);

    // Tick 2: both decoded sessions take one decode token; no prefill remains.
    PlanTickResult r2 = s.plan_tick(2u);
    CHECK(r2.status == Status::Ok);
    CHECK(r2.tick == 2u);
    CHECK(r2.cycle == 2u);
    CHECK(r2.prefill_chunks.empty());
    CHECK(r2.decode_req_ids.size() == 2u);
    CHECK(s.get_session("prefill_a", &snap));
    CHECK(snap.prefilled_tokens == 70u);
    CHECK(snap.decoded_tokens == 1u);

    // Separate clean scenario with prompt 70: 32+32+6 = 70 in tick 1 actually.
    SessionFabricScheduler s2(cfg);
    SessionRequest p2 = make_req("prefill_b", 70u, 2u);
    CHECK(s2.enqueue(p2, &reason) == Status::Ok);
    PlanTickResult a = s2.plan_tick(1u);
    CHECK(a.prefill_chunks.size() == 3u);
    CHECK(a.prefill_chunks[0].tokens == 32u);
    CHECK(a.prefill_chunks[1].tokens == 32u);
    CHECK(a.prefill_chunks[2].tokens == 6u);
    CHECK(a.prefill_tokens_total == 70u);
    CHECK(a.prefill_chunk_tokens == 32u);
    CHECK(a.prefill_chunks_dispatched == 3u);
    CHECK(s2.get_session("prefill_b", &snap));
    CHECK(snap.prefilled_tokens == 70u);
    CHECK(snap.state == SessionState::Decoding);
    CHECK(snap.decoded_tokens == 0u);

    // Tick 2 decodes prefill_b once.
    PlanTickResult b = s2.plan_tick(2u);
    CHECK(b.prefill_chunks.empty());
    CHECK(b.prefill_chunk_tokens == 0u);
    CHECK(b.prefill_chunk_req_id.empty());
    CHECK(b.decode_req_ids.size() == 1u);
    CHECK(b.decode_req_ids[0] == "prefill_b");
    CHECK(s2.get_session("prefill_b", &snap));
    CHECK(snap.decoded_tokens == 1u);
    CHECK(snap.state == SessionState::Decoding);

    // Tick 3 completes the decode budget and reports completion.
    PlanTickResult c = s2.plan_tick(3u);
    CHECK(c.decode_req_ids.size() == 1u);
    CHECK(contains(c.completed_ids, "prefill_b"));
    CHECK(s2.get_session("prefill_b", &snap));
    CHECK(snap.state == SessionState::Completed);
    CHECK(!snap.holds_slot);
    CHECK(s2.metrics().total_completed == 1ULL);
    CHECK(s2.metrics().active_sessions == 0u);

    // Prefill token budget respected with two sessions and chunk bound.
    SessionFabricConfig cfg3 = base_cfg();
    cfg3.max_prefill_chunks_per_tick = 4u;
    cfg3.prefill_token_budget = 50u;
    cfg3.max_prefill_chunk_tokens = 20u;
    cfg3.decode_token_budget_per_tick = 1u;
    SessionFabricScheduler s3(cfg3);
    SessionRequest x = make_req("x", 60u, 2u);
    SessionRequest y = make_req("y", 60u, 2u);
    CHECK(s3.enqueue(x, &reason) == Status::Ok);
    CHECK(s3.enqueue(y, &reason) == Status::Ok);
    PlanTickResult t3 = s3.plan_tick(1u);
    CHECK(t3.status == Status::Ok);
    CHECK(t3.prefill_chunks_dispatched <= cfg3.max_prefill_chunks_per_tick);
    CHECK(t3.prefill_tokens_total <= cfg3.prefill_token_budget);
    uint32_t sum = 0u;
    for (const auto & ch : t3.prefill_chunks) {
        CHECK(ch.tokens <= cfg3.max_prefill_chunk_tokens);
        CHECK(ch.tokens > 0u);
        sum += ch.tokens;
    }
    CHECK(sum == t3.prefill_tokens_total);
    CHECK(t3.prefill_tokens_total == 50u); // 20 + 20 + 10 or interleaved
    CHECK(t3.fair_share_served.normal_prefill == 50u);
    CHECK(t3.fair_share_served.normal_decode == 0u);

    // Decode budget cap limits decode dispatches deterministically.
    SessionFabricScheduler s4(cfg3);
    SessionRequest d1 = make_req("d1", 4u, 3u);
    d1.prefilled_tokens = 4u;
    SessionRequest d2 = make_req("d2", 4u, 3u);
    d2.prefilled_tokens = 4u;
    d2.priority = PriorityClass::Interactive;
    CHECK(s4.enqueue(d1, &reason) == Status::Ok);
    CHECK(s4.enqueue(d2, &reason) == Status::Ok);
    PlanTickResult t4 = s4.plan_tick(1u);
    CHECK(t4.decode_req_ids.size() == 1u);
    CHECK(t4.decode_req_ids[0] == "d2"); // interactive favored under tight budget
    CHECK(t4.decode_tokens_total == 1u);

    // Decode token overflow mark checks.
    CHECK(s4.mark_decode_step("d1", 1u, &reason) == Status::Ok);
    CHECK(s4.mark_decode_step("d1", 5u, &reason) == Status::Overflow);
    CHECK(reason == "RED:decode-overflow");
    CHECK(s4.mark_decode_step("d1", 0u, &reason) == Status::InvalidArgument);
    CHECK(s4.mark_prefill_done("d1", 3u, &reason) == Status::InvalidArgument);
    CHECK(reason == "RED:prefill-regression");
    CHECK(s4.mark_prefill_done("d1", 9u, &reason) == Status::Overflow);
    CHECK(s4.mark_prefill_done("d1", 4u, &reason) == Status::Ok);
}

void test_priority_aging_starvation() {
    std::printf("[TEST] priority_aging_starvation\n");
    std::string reason;

    // Weighted fair-share among concurrent active sessions: interactive gets
    // more tokens than background, but background is never starved.
    SessionFabricConfig cfg = base_cfg();
    cfg.max_active_sessions = 2u;
    cfg.prefill_token_budget = 16u;
    cfg.max_prefill_chunk_tokens = 16u;
    cfg.max_prefill_chunks_per_tick = 1u;
    cfg.default_max_wait_ticks = 4ULL;
    SessionFabricScheduler s(cfg);
    SessionRequest hi = make_req("hi", 1000u, 0u);
    hi.priority = PriorityClass::Interactive;
    SessionRequest lo = make_req("lo", 1000u, 0u);
    lo.priority = PriorityClass::Background;
    CHECK(s.enqueue(hi, &reason) == Status::Ok);
    CHECK(s.enqueue(lo, &reason) == Status::Ok);
    uint64_t hi_tokens = 0ULL;
    uint64_t lo_tokens = 0ULL;
    for (uint64_t t = 1u; t <= 12u; ++t) {
        PlanTickResult r = s.plan_tick(t);
        CHECK(r.status == Status::Ok);
        CHECK(r.prefill_chunks.size() == 1u);
        CHECK(r.prefill_tokens_total == 16u);
        if (!r.prefill_chunks.empty()) {
            if (r.prefill_chunks[0].req_id == "hi") hi_tokens += r.prefill_chunks[0].tokens;
            if (r.prefill_chunks[0].req_id == "lo") lo_tokens += r.prefill_chunks[0].tokens;
        }
    }
    CHECK(hi_tokens > 0ULL);
    CHECK(lo_tokens > 0ULL);
    CHECK(hi_tokens >= lo_tokens);
    CHECK(hi_tokens + lo_tokens == 12u * 16u);

    // Hard starvation bound with a single slot: background must preempt
    // interactive after max_wait_ticks, then interactive resumes preserving
    // progress.
    SessionFabricConfig sc = base_cfg();
    sc.max_active_sessions = 1u;
    sc.max_prefill_chunks_per_tick = 1u;
    sc.prefill_token_budget = 8u;
    sc.max_prefill_chunk_tokens = 8u;
    sc.default_max_wait_ticks = 3ULL;
    SessionFabricScheduler ss(sc);
    SessionRequest inter = make_req("inter", 1000u, 0u);
    inter.priority = PriorityClass::Interactive;
    SessionRequest bg = make_req("bg", 8u, 0u);
    bg.priority = PriorityClass::Background;
    CHECK(ss.enqueue(inter, &reason) == Status::Ok);
    CHECK(ss.enqueue(bg, &reason) == Status::Ok);

    PlanTickResult t1 = ss.plan_tick(1u);
    CHECK(contains(t1.admitted_ids, "inter"));
    CHECK(!contains(t1.admitted_ids, "bg"));
    CHECK(t1.preempted_ids.empty());
    CHECK(t1.refusal_reason == "NODATA:slots-exhausted");

    PlanTickResult t2 = ss.plan_tick(2u);
    CHECK(contains(t2.admitted_ids, "inter") == false); // already active
    CHECK(t2.preempted_ids.empty());
    SessionSnapshot snap;
    CHECK(ss.get_session("inter", &snap));
    CHECK(snap.prefilled_tokens == 16u); // 8 tick1 + 8 tick2
    CHECK(ss.get_session("bg", &snap));
    CHECK(snap.state == SessionState::Queued);
    CHECK(snap.wait_ticks == 2u);

    // Tick 3: bg wait reaches hard bound (3), preempts inter and completes.
    PlanTickResult t3 = ss.plan_tick(3u);
    CHECK(contains(t3.preempted_ids, "inter"));
    CHECK(contains(t3.parked_ids, "inter"));
    CHECK(contains(t3.admitted_ids, "bg"));
    CHECK(contains(t3.completed_ids, "bg"));
    CHECK(t3.preemptions_tick == 1u);
    CHECK(ss.get_session("inter", &snap));
    CHECK(snap.state == SessionState::Preempted);
    CHECK(snap.prefilled_tokens == 16u); // progress preserved
    CHECK(!snap.holds_slot);
    CHECK(snap.preemption_count == 1u);
    CHECK(ss.get_session("bg", &snap));
    CHECK(snap.state == SessionState::Completed);

    // Tick 4: preempted interactive auto-resumes and continues from 16.
    PlanTickResult t4 = ss.plan_tick(4u);
    CHECK(contains(t4.resumed_ids, "inter"));
    CHECK(contains(t4.admitted_ids, "inter"));
    CHECK(t4.prefill_tokens_total == 8u);
    CHECK(t4.prefill_chunks.size() == 1u);
    CHECK(t4.prefill_chunks[0].start_offset == 16u);
    CHECK(t4.prefill_chunks[0].end_offset == 24u);
    CHECK(ss.get_session("inter", &snap));
    CHECK(snap.prefilled_tokens == 24u);
    CHECK(snap.state == SessionState::Prefill);

    // Tenant fairness / per-tenant quota.
    SessionFabricConfig tc = base_cfg();
    tc.max_active_sessions = 4u;
    tc.max_sessions_per_tenant = 1u;
    SessionFabricScheduler st(tc);
    SessionRequest a1 = make_req("a1", 100u, 0u);
    a1.tenant = "tenantA";
    SessionRequest a2 = make_req("a2", 100u, 0u);
    a2.tenant = "tenantA";
    SessionRequest b1 = make_req("b1", 100u, 0u);
    b1.tenant = "tenantB";
    CHECK(st.enqueue(a1, &reason) == Status::Ok);
    CHECK(st.enqueue(a2, &reason) == Status::Ok);
    CHECK(st.enqueue(b1, &reason) == Status::Ok);
    PlanTickResult tr = st.plan_tick(1u);
    CHECK(st.get_session("a1", &snap));
    CHECK(st.get_session("a2", &snap));
    CHECK(st.get_session("b1", &snap));
    CHECK((snap.state == SessionState::Prefill || snap.state == SessionState::Decoding));
    uint32_t tenant_active_a = (st.active("a1") ? 1u : 0u) + (st.active("a2") ? 1u : 0u);
    uint32_t tenant_active_b = st.active("b1") ? 1u : 0u;
    CHECK(tenant_active_a <= 1u);
    CHECK(tenant_active_b == 1u);
    CHECK(tr.metrics.active_sessions == 2u);
}

void test_prefix_affinity_quota_reuse() {
    std::printf("[TEST] prefix_affinity_quota_reuse\n");
    std::string reason;
    SessionFabricConfig cfg = base_cfg();
    cfg.max_active_sessions = 4u;
    cfg.max_sessions_per_prefix_group = 2u;
    cfg.max_prefill_chunks_per_tick = 4u;
    cfg.prefill_token_budget = 64u;
    cfg.max_prefill_chunk_tokens = 32u;
    SessionFabricScheduler s(cfg);

    // Affinity test: 2 slots, three sessions share prefix P, one has Q.
    SessionFabricConfig ac = cfg;
    ac.max_active_sessions = 2u;
    ac.max_sessions_per_prefix_group = 2u;
    SessionFabricScheduler sa(ac);
    SessionRequest q = make_req("q1", 10u, 1u);
    q.prefix_hash = "Q";
    SessionRequest p1 = make_req("p1", 10u, 1u);
    p1.prefix_hash = "P";
    SessionRequest p2 = make_req("p2", 10u, 1u);
    p2.prefix_hash = "P";
    CHECK(sa.enqueue(q, &reason) == Status::Ok);  // earlier arrival
    CHECK(sa.enqueue(p1, &reason) == Status::Ok);
    CHECK(sa.enqueue(p2, &reason) == Status::Ok);
    PlanTickResult ar = sa.plan_tick(1u);
    CHECK(contains(ar.admitted_ids, "p1"));
    CHECK(contains(ar.admitted_ids, "p2")); // affinity batches P together despite q earlier
    CHECK(!contains(ar.admitted_ids, "q1"));

    // Quota and reuse scenario.
    SessionRequest r1 = make_req("P1", 40u, 0u);
    r1.prefix_hash = "P";
    SessionRequest r2 = make_req("P2", 32u, 1u);
    r2.prefix_hash = "P";
    SessionRequest r3 = make_req("P3", 32u, 1u);
    r3.prefix_hash = "P";
    SessionRequest rq = make_req("Q1", 32u, 1u);
    rq.prefix_hash = "Q";
    CHECK(s.enqueue(r1, &reason) == Status::Ok);
    CHECK(s.enqueue(r2, &reason) == Status::Ok);
    CHECK(s.enqueue(r3, &reason) == Status::Ok);
    CHECK(s.enqueue(rq, &reason) == Status::Ok);
    PlanTickResult t1 = s.plan_tick(1u);
    CHECK(t1.status == Status::Ok);
    CHECK(contains(t1.admitted_ids, "P1"));
    CHECK(contains(t1.admitted_ids, "P2"));
    CHECK(contains(t1.admitted_ids, "Q1"));
    CHECK(!contains(t1.admitted_ids, "P3"));
    CHECK(t1.refusal_reason == "NODATA:prefix-group-quota");
    SessionSnapshot snap;
    CHECK(s.get_session("P3", &snap));
    CHECK(snap.state == SessionState::Queued);
    CHECK(t1.metrics.prefix_groups_active == 2u); // P and Q
    CHECK(t1.metrics.prefix_reuse_pairs_active == 1u); // P1/P2
    SessionSnapshot p1s, p2s, qs;
    CHECK(s.get_session("P1", &p1s));
    CHECK(s.get_session("P2", &p2s));
    CHECK(s.get_session("Q1", &qs));
    CHECK(p1s.prefilled_tokens == 32u); // P1 got first 32
    CHECK(p2s.prefilled_tokens == 32u); // second chunk maybe P2 (batch affinity/fairness)
    CHECK(qs.prefilled_tokens == 0u);
    CHECK(t1.prefill_chunks.size() == 2u);
    CHECK(t1.prefill_tokens_total == 64u);
    CHECK(t1.metrics.prefix_reuse_hits == 0ULL);

    // Tick 2: Q1 and P1 prefill; P1 completes (decode budget 0) and P2
    // decodes to completion; quota still blocks P3.
    PlanTickResult t2 = s.plan_tick(2u);
    CHECK(contains(t2.completed_ids, "P1"));
    CHECK(!contains(t2.admitted_ids, "P3"));
    CHECK(t2.refusal_reason == "NODATA:prefix-group-quota");
    CHECK(t2.prefill_chunks.size() == 2u);
    CHECK(t2.prefill_tokens_total == 40u);

    // Tick 3: P3 admitted with cached prefix reuse (jumps 32 tokens).
    PlanTickResult t3 = s.plan_tick(3u);
    CHECK(contains(t3.admitted_ids, "P3"));
    CHECK(t3.prefix_reuse_hits_tick >= 1u);
    CHECK(t3.prefix_reuse_tokens_saved_tick >= 32u);
    CHECK(t3.metrics.prefix_reuse_hits >= 1u);
    CHECK(t3.metrics.prefix_reuse_tokens_saved >= 32u);
    CHECK(contains(t3.completed_ids, "P3")); // reused all 32 prefill + 1 decode
    PlanTickResult t4 = s.plan_tick(4u);
    CHECK(t4.status == Status::Ok);
    // P2/Q1 eventually complete; verify no active group exceeds quota over ticks.
    for (uint64_t t = 5u; t <= 8u; ++t) {
        PlanTickResult rt = s.plan_tick(t);
        CHECK(rt.status == Status::Ok);
        uint32_t group_p = 0u;
        for (const auto & sn : s.sessions()) {
            if (sn.holds_slot && sn.prefix_hash == "P") ++group_p;
        }
        CHECK(group_p <= cfg.max_sessions_per_prefix_group);
    }
    CHECK(s.get_session("P2", &snap));
    CHECK(snap.state == SessionState::Completed);
    CHECK(t3.metrics.prefix_reuse_pairs_active <= 2u);
}

void test_kv_preemption_resume_and_cancel() {
    std::printf("[TEST] kv_preemption_resume_and_cancel\n");
    std::string reason;
    SessionFabricConfig cfg = base_cfg();
    cfg.max_active_sessions = 4u;
    cfg.max_prefill_chunks_per_tick = 2u;
    cfg.prefill_token_budget = 16u;
    cfg.max_prefill_chunk_tokens = 8u;
    cfg.kv_memory_budget_bytes = 2500ULL;
    cfg.default_max_wait_ticks = 50ULL;
    SessionFabricScheduler s(cfg);

    // Over global KV budget is refused fail-closed at enqueue.
    SessionRequest big = make_req("big", 10u, 1u);
    big.kv_bytes = 4000ULL;
    CHECK(s.enqueue(big, &reason) == Status::KvBudgetExceeded);
    CHECK(reason == "NODATA:kv-budget-exceeded");

    SessionRequest bg1 = make_req("bg1", 200u, 0u);
    bg1.kv_bytes = 1000ULL;
    bg1.priority = PriorityClass::Background;
    SessionRequest bg2 = make_req("bg2", 200u, 0u);
    bg2.kv_bytes = 1000ULL;
    bg2.priority = PriorityClass::Background;
    CHECK(s.enqueue(bg1, &reason) == Status::Ok);
    CHECK(s.enqueue(bg2, &reason) == Status::Ok);
    PlanTickResult t1 = s.plan_tick(1u);
    CHECK(t1.status == Status::Ok);
    CHECK(contains(t1.admitted_ids, "bg1"));
    CHECK(contains(t1.admitted_ids, "bg2"));
    CHECK(t1.metrics.active_sessions == 2u);
    CHECK(t1.metrics.kv_used_bytes == 2000ULL);
    CHECK(t1.metrics.kv_free_bytes == 500ULL);
    CHECK(t1.metrics.kv_budget_bytes == 2500ULL);
    CHECK(t1.metrics.slot_utilization_bps == 5000u); // 2 of 4 slots

    // Interactive session wants 1000 KV; only 500 free -> preempt one background.
    SessionRequest inter = make_req("inter", 100u, 1u);
    inter.kv_bytes = 1000ULL;
    inter.priority = PriorityClass::Interactive;
    CHECK(s.enqueue(inter, &reason) == Status::Ok);
    PlanTickResult t2 = s.plan_tick(2u);
    CHECK(t2.status == Status::Ok);
    CHECK(contains(t2.admitted_ids, "inter"));
    CHECK(t2.preempted_ids.size() == 1u);
    CHECK(t2.parked_ids.size() == 1u);
    CHECK(t2.preemptions_tick == 1u);
    CHECK(t2.metrics.kv_used_bytes <= cfg.kv_memory_budget_bytes);
    CHECK(t2.metrics.kv_used_bytes == 2000ULL); // remaining bg + inter
    std::string victim = t2.preempted_ids.empty() ? "" : t2.preempted_ids[0];
    CHECK(victim == "bg1" || victim == "bg2");
    SessionSnapshot vsnap;
    CHECK(s.get_session(victim, &vsnap));
    CHECK(vsnap.state == SessionState::Preempted);
    CHECK(!vsnap.holds_slot);
    CHECK(vsnap.prefilled_tokens > 0u); // progress preserved
    uint32_t victim_progress = vsnap.prefilled_tokens;
    CHECK(vsnap.preemption_count == 1u);
    CHECK(s.metrics().preemptions_total == 1ULL);
    // Preempted session did not accidentally resume this tick.
    CHECK(!contains(t2.resumed_ids, victim));

    // Fill remaining scheduling with a background session that cannot fit
    // without preempting interactive -> refused with KV reason, not thrash.
    SessionRequest bg3 = make_req("bg3", 100u, 1u);
    bg3.kv_bytes = 600ULL;
    bg3.priority = PriorityClass::Background;
    CHECK(s.enqueue(bg3, &reason) == Status::Ok);
    PlanTickResult t3 = s.plan_tick(3u);
    CHECK(t3.status == Status::Ok);
    CHECK(!contains(t3.admitted_ids, "bg3"));
    CHECK(contains(t3.preempted_ids, "bg3") == false);
    CHECK(!t3.refusal_reason.empty());
    CHECK(starts_with(t3.refusal_reason, "NODATA:"));
    CHECK(s.cancel("bg3", &reason) == Status::Ok);
    CHECK(s.get_session("bg3", &vsnap));
    CHECK(vsnap.state == SessionState::Cancelled);

    // Pause/resume explicit: pause active inter, observe KV release and state.
    CHECK(s.pause("inter", &reason) == Status::Ok);
    CHECK(s.get_session("inter", &vsnap));
    CHECK(vsnap.state == SessionState::Paused);
    CHECK(!vsnap.holds_slot);
    CHECK(s.metrics().kv_used_bytes == 1000ULL);
    CHECK(s.pause("inter", &reason) == Status::InvalidState);
    CHECK(reason == "RED:session-not-active");
    CHECK(s.pause("does_not_exist", &reason) == Status::NotFound);
    CHECK(s.resume("inter", &reason) == Status::Ok);
    CHECK(s.get_session("inter", &vsnap));
    CHECK(vsnap.state == SessionState::Queued);
    CHECK(vsnap.resume_pending);
    CHECK(s.resume("inter", &reason) == Status::InvalidState);

    // Complete the remaining active background to free KV, then queued
    // sessions resume/admit preserving progress.
    std::string remaining_bg = (victim == "bg1") ? "bg2" : "bg1";
    CHECK(s.complete(remaining_bg, &reason) == Status::Ok);
    CHECK(s.complete(remaining_bg, &reason) == Status::InvalidState);
    CHECK(s.metrics().kv_used_bytes == 0ULL);
    PlanTickResult t4 = s.plan_tick(4u);
    CHECK(t4.status == Status::Ok);
    CHECK(contains(t4.resumed_ids, victim));
    CHECK(contains(t4.resumed_ids, "inter"));
    CHECK(s.get_session(victim, &vsnap));
    CHECK(vsnap.state == SessionState::Prefill || vsnap.state == SessionState::Decoding);
    CHECK(vsnap.prefilled_tokens >= victim_progress);
    CHECK(s.get_session("inter", &vsnap));
    CHECK(vsnap.state == SessionState::Prefill || vsnap.state == SessionState::Decoding);

    // Cancel releases KV and slot; terminal sessions reject operations.
    CHECK(s.cancel("inter", &reason) == Status::Ok);
    CHECK(s.get_session("inter", &vsnap));
    CHECK(vsnap.state == SessionState::Cancelled);
    CHECK(!vsnap.holds_slot);
    CHECK(!s.pending("inter"));
    CHECK(s.cancel("inter", &reason) == Status::InvalidState);
    CHECK(s.complete("inter", &reason) == Status::InvalidState);
    CHECK(s.pause("inter", &reason) == Status::InvalidState);
    CHECK(s.cancel("missing", &reason) == Status::NotFound);
    CHECK(starts_with(reason, "NODATA:session-not-found"));
    CHECK(s.cancel(999999ULL, &reason) == Status::NotFound);

    // Deadline expiration.
    SessionFabricConfig dc = base_cfg();
    dc.max_active_sessions = 2u;
    dc.prefill_token_budget = 8u;
    dc.max_prefill_chunk_tokens = 8u;
    SessionFabricScheduler ds(dc);
    SessionRequest exp = make_req("exp", 100u, 2u);
    exp.deadline_ticks = 3u;
    CHECK(ds.enqueue(exp, &reason) == Status::Ok);
    PlanTickResult d1 = ds.plan_tick(1u);
    CHECK(contains(d1.admitted_ids, "exp"));
    PlanTickResult d2 = ds.plan_tick(2u);
    CHECK(d2.expired_ids.empty());
    SessionSnapshot esnap;
    CHECK(ds.get_session("exp", &esnap));
    CHECK(esnap.state == SessionState::Prefill);
    CHECK(esnap.prefilled_tokens == 16u);
    PlanTickResult d3 = ds.plan_tick(3u);
    CHECK(contains(d3.expired_ids, "exp"));
    CHECK(d3.deadline_expirations_tick == 1u);
    CHECK(ds.get_session("exp", &esnap));
    CHECK(esnap.state == SessionState::Expired);
    CHECK(!esnap.holds_slot);
    CHECK(d3.metrics.deadline_expirations == 1ULL);
    CHECK(d3.metrics.kv_used_bytes == 0ULL);
    PlanTickResult d4 = ds.plan_tick(4u);
    CHECK(d4.expired_ids.empty());
    CHECK(d4.status == Status::Ok);

    // mark_prefill_done / complete external paths.
    SessionRequest m = make_req("mark", 20u, 2u);
    CHECK(ds.enqueue(m, &reason) == Status::Ok);
    CHECK(ds.mark_prefill_done("mark", 20u, &reason) == Status::Ok);
    CHECK(ds.get_session("mark", &esnap));
    CHECK(esnap.prefilled_tokens == 20u);
    CHECK(ds.mark_decode_step("mark", 1u, &reason) == Status::Ok);
    CHECK(ds.get_session("mark", &esnap));
    CHECK(esnap.decoded_tokens == 1u);
    CHECK(ds.complete("mark", &reason) == Status::Ok);
    CHECK(ds.get_session("mark", &esnap));
    CHECK(esnap.state == SessionState::Completed);
    CHECK(ds.mark_prefill_done("mark", 20u, &reason) == Status::InvalidState);
}

void test_multi_model() {
    std::printf("[TEST] multi_model\n");
    std::string reason;
    SessionFabricConfig cfg = base_cfg();
    cfg.max_active_sessions = 3u;
    cfg.prefill_token_budget = 64u;
    cfg.max_prefill_chunk_tokens = 16u;
    cfg.max_prefill_chunks_per_tick = 4u;
    cfg.kv_memory_budget_bytes = 20000ULL;
    cfg.default_kv_bytes_per_token = 100ULL;
    SessionFabricScheduler s(cfg);
    SessionSnapshot snap;

    CHECK(s.register_model(ModelDescriptor{""}, &reason) == Status::InvalidArgument);
    CHECK(reason == "RED:empty-model-id");

    ModelDescriptor ma;
    ma.model_id = "model_a";
    ma.resident = true;
    ma.weight_bytes = 1000000ULL;
    ma.max_slots = 1u;
    ma.load_priority = 5u;
    CHECK(s.register_model(ma, &reason) == Status::Ok);

    ModelDescriptor mb;
    mb.model_id = "model_b";
    mb.resident = false;
    mb.weight_bytes = 2000000ULL;
    mb.max_slots = 2u;
    mb.load_priority = 9u;
    CHECK(s.register_model(mb, &reason) == Status::Ok);

    ModelDescriptor mc;
    mc.model_id = "model_c";
    mc.resident = true;
    mc.weight_bytes = 3000000ULL;
    mc.max_slots = 2u;
    mc.kv_memory_budget_bytes = 2500ULL;
    CHECK(s.register_model(mc, &reason) == Status::Ok);

    CHECK(s.set_model_resident("unknown_model", true, &reason) == Status::ModelUnknown);
    CHECK(starts_with(reason, "NODATA:model-not-registered"));

    SessionRequest a1 = make_req("a1", 32u, 2u);
    a1.model_id = "model_a";
    a1.kv_bytes = 500ULL;
    a1.kv_bytes_per_token = 0ULL;
    SessionRequest a2 = make_req("a2", 32u, 2u);
    a2.model_id = "model_a";
    a2.kv_bytes = 500ULL;
    a2.kv_bytes_per_token = 0ULL;
    SessionRequest b1 = make_req("b1", 32u, 2u);
    b1.model_id = "model_b";
    b1.kv_bytes = 500ULL;
    b1.kv_bytes_per_token = 0ULL;
    SessionRequest c1 = make_req("c1", 32u, 2u);
    c1.model_id = "model_c";
    c1.kv_bytes = 800ULL;
    c1.kv_bytes_per_token = 0ULL;
    SessionRequest c2 = make_req("c2", 32u, 2u);
    c2.model_id = "model_c";
    c2.prefilled_tokens = 32u;
    c2.kv_bytes = 800ULL;
    c2.kv_bytes_per_token = 0ULL;
    SessionRequest c3 = make_req("c3", 32u, 2u);
    c3.model_id = "model_c";
    c3.kv_bytes = 800ULL;
    c3.kv_bytes_per_token = 0ULL;
    SessionRequest c_ov = make_req("c_over", 10u, 1u);
    c_ov.model_id = "model_c";
    c_ov.kv_bytes = 3000ULL;
    c_ov.kv_bytes_per_token = 0ULL;

    CHECK(s.enqueue(a1, &reason) == Status::Ok);
    CHECK(s.enqueue(a2, &reason) == Status::Ok);
    CHECK(s.enqueue(b1, &reason) == Status::Ok);
    CHECK(s.enqueue(c1, &reason) == Status::Ok);
    CHECK(s.enqueue(c2, &reason) == Status::Ok);
    CHECK(s.enqueue(c3, &reason) == Status::Ok);
    CHECK(s.enqueue(c_ov, &reason) == Status::KvBudgetExceeded);
    CHECK(starts_with(reason, "NODATA:model-kv-budget-exceeded"));

    // Hints/recommendations expose non-resident model load need before tick.
    auto hints0 = s.load_hints();
    bool found_b_hint = false;
    for (const auto & h : hints0) {
        if (h.model_id == "model_b") {
            found_b_hint = true;
            CHECK(h.queued_sessions == 1u);
            CHECK(h.recommended_resident);
            CHECK(h.reason == "NODATA:model-not-resident:model_b");
            CHECK(h.queued_prefill_tokens == 32ULL);
        }
    }
    CHECK(found_b_hint);
    auto recs0 = s.residency_recommendations();
    CHECK(recs0.size() == 1u);
    CHECK(recs0[0].model_id == "model_b");
    CHECK(recs0[0].recommended_resident);
    CHECK(recs0[0].weight_bytes == 2000000ULL);

    PlanTickResult t1 = s.plan_tick(1u);
    CHECK(t1.status == Status::Ok);
    CHECK(contains(t1.admitted_ids, "a1"));
    CHECK(!contains(t1.admitted_ids, "a2")); // model_a max_slots = 1
    CHECK(!contains(t1.admitted_ids, "b1")); // non-resident
    CHECK(contains(t1.admitted_ids, "c1"));
    CHECK(contains(t1.admitted_ids, "c2"));
    // Global slots 3: a1 + c1 + c2 fill the budget.
    CHECK(t1.metrics.active_sessions == 3u);
    CHECK(starts_with(t1.refusal_reason, "NODATA:"));
    // Memory: a1 500 + c1 800 + c2 800 = 2100 <= 20000; model_c 1600 <= 2500.
    CHECK(t1.metrics.kv_used_bytes == 2100ULL);
    CHECK(t1.models.size() == 4u); // default + a + b + c
    bool saw_a = false, saw_b = false, saw_c = false;
    for (const auto & mm : t1.models) {
        if (mm.model_id == "model_a") {
            saw_a = true;
            CHECK(mm.resident);
            CHECK(mm.active_sessions == 1u);
            CHECK(mm.queued_sessions == 1u); // a2 waiting on model slot
            CHECK(mm.max_slots == 1u);
            CHECK(mm.prefill_tokens_dispatched > 0ULL);
            CHECK(mm.slots_cap == 1u);
        }
        if (mm.model_id == "model_b") {
            saw_b = true;
            CHECK(!mm.resident);
            CHECK(mm.active_sessions == 0u);
            CHECK(mm.queued_sessions == 1u);
            CHECK(mm.refused_nonresident >= 1ULL);
        }
        if (mm.model_id == "model_c") {
            saw_c = true;
            CHECK(mm.resident);
            CHECK(mm.active_sessions == 2u);
            CHECK(mm.kv_used_bytes == 1600ULL);
            CHECK(mm.kv_memory_budget_bytes == 2500ULL);
            CHECK(mm.queued_sessions >= 1u);
        }
    }
    CHECK(saw_a && saw_b && saw_c);
    // Prefill chunks carry model ids and are grouped per model.
    CHECK(t1.prefill_chunks.size() >= 2u);
    for (const auto & ch : t1.prefill_chunks) {
        CHECK(!ch.model_id.empty());
        CHECK(ch.model_id == "model_a" || ch.model_id == "model_c");
    }
    CHECK(!t1.load_hints.empty());
    CHECK(t1.residency_recommendations.size() == 1u);

    // Decode grouping across models on next tick (c2 pre-filled full prompt).
    PlanTickResult t2 = s.plan_tick(2u);
    CHECK(t2.status == Status::Ok);
    bool decode_has_c2 = false;
    for (const auto & dm : t2.decode_by_model) {
        for (const auto & rid : dm.req_ids) {
            if (rid == "c2") decode_has_c2 = true;
            if (rid == "c2") CHECK(dm.model_id == "model_c");
        }
    }
    CHECK(decode_has_c2);

    // Model KV budget: after freeing slots, c3 alone (800) can fit c's budget
    // only after existing model_c sessions release KV.
    CHECK(s.complete("c1", &reason) == Status::Ok);
    // c2 auto-completed on tick 2 after exhausting its decode budget.
    CHECK(s.get_session("c2", &snap));
    CHECK(snap.state == SessionState::Completed);
    PlanTickResult t3 = s.plan_tick(3u);
    CHECK(t3.status == Status::Ok);
    CHECK(contains(t3.admitted_ids, "c3"));
    CHECK(t3.metrics.kv_used_bytes <= cfg.kv_memory_budget_bytes);

    // Make model_b resident; it gets dispatched while model_c is unloaded.
    CHECK(s.set_model_resident("model_b", true, &reason) == Status::Ok);
    CHECK(s.set_model_resident("model_c", false, &reason) == Status::Ok);
    PlanTickResult t4 = s.plan_tick(4u);
    CHECK(t4.status == Status::Ok);
    // Active c3 is parked because its model became non-resident.
    CHECK(contains(t4.preempted_ids, "c3"));
    CHECK(contains(t4.parked_ids, "c3"));
    CHECK(s.get_session("c3", &snap));
    CHECK(snap.state == SessionState::Preempted);
    bool c_hint = false;
    for (const auto & h : t4.load_hints) {
        if (h.model_id == "model_c") {
            c_hint = true;
            CHECK(h.reason == "NODATA:model-not-resident:model_c");
            CHECK(h.recommended_resident);
        }
    }
    CHECK(c_hint);
    CHECK(t4.residency_recommendations.size() == 1u);
    CHECK(t4.residency_recommendations[0].model_id == "model_c");

    // Reload model_c and free model_a slot; c3 resumes preserving progress.
    CHECK(s.set_model_resident("model_c", true, &reason) == Status::Ok);
    SessionSnapshot c3_before;
    CHECK(s.get_session("c3", &c3_before));
    PlanTickResult t5 = s.plan_tick(5u);
    CHECK(t5.status == Status::Ok);
    CHECK(contains(t5.resumed_ids, "c3"));
    CHECK(s.get_session("c3", &snap));
    CHECK(snap.state == SessionState::Prefill || snap.state == SessionState::Decoding);
    CHECK(snap.prefilled_tokens >= c3_before.prefilled_tokens);

    // Default model still exists for empty model_id sessions.
    SessionRequest def = make_req("def_sess", 8u, 1u);
    def.model_id = "";
    // Free a slot if needed by completing b1 if active.
    CHECK(s.enqueue(def, &reason) == Status::Ok);
    CHECK(s.get_session("def_sess", &snap));
    CHECK(snap.model_id == "default");
}

void test_adaptive_controller() {
    std::printf("[TEST] adaptive_controller\n");
    std::string reason;

    // Disabled by default: biasing telemetry must not change config behavior.
    SessionFabricConfig off = base_cfg();
    off.max_active_sessions = 2u;
    off.max_prefill_chunk_tokens = 64u;
    off.prefill_token_budget = 128u;
    off.max_prefill_chunks_per_tick = 2u;
    off.adaptive.enabled = false;
    off.adaptive.min_prefill_chunk_tokens = 16u;
    off.adaptive.max_prefill_chunk_tokens = 128u;
    off.adaptive.min_active_slots = 1u;
    off.adaptive.max_active_slots = 4u;
    SessionFabricScheduler s_off(off);
    SessionRequest req = make_req("r", 500u, 1u);
    CHECK(s_off.enqueue(req, &reason) == Status::Ok);
    for (uint64_t t = 1u; t <= 6u; ++t) {
        PlanTickInput in;
        in.tick = t;
        in.telemetry.valid = true;
        in.telemetry.vram_free_bytes = 0ULL;
        in.telemetry.observed_cost_micros = 9999999ULL;
        PlanTickResult r = s_off.plan_tick(in);
        CHECK(r.status == Status::Ok);
        CHECK(!r.adaptive.enabled);
        CHECK(r.adaptive.effective_prefill_chunk_tokens == 64u);
        CHECK(r.adaptive.effective_active_slots == 2u);
        CHECK(r.adaptive.adjustments == 0u);
        CHECK(r.adaptive.reason == "NODATA:adaptive-disabled");
    }
    // Cutwire: config digest changes when adaptive enabled toggles.
    SessionFabricConfig on = off;
    on.adaptive.enabled = true;
    CHECK(SessionFabricScheduler(on).config_digest() != SessionFabricScheduler(off).config_digest());

    SessionFabricConfig cfg = base_cfg();
    cfg.max_active_sessions = 4u;
    cfg.max_prefill_chunk_tokens = 128u;
    cfg.prefill_token_budget = 512u;
    cfg.max_prefill_chunks_per_tick = 4u;
    cfg.kv_memory_budget_bytes = 1000000ULL;
    cfg.default_kv_bytes_per_token = 1ULL;
    cfg.adaptive.enabled = true;
    cfg.adaptive.min_prefill_chunk_tokens = 32u;
    cfg.adaptive.max_prefill_chunk_tokens = 128u;
    cfg.adaptive.step_prefill_chunk_tokens = 32u;
    cfg.adaptive.min_active_slots = 1u;
    cfg.adaptive.max_active_slots = 4u;
    cfg.adaptive.step_active_slots = 1u;
    cfg.adaptive.hysteresis_ticks = 2u;
    cfg.adaptive.high_kv_pressure_bps = 8500ULL;
    cfg.adaptive.low_kv_pressure_bps = 5000ULL;
    cfg.adaptive.high_queue_wait_ticks = 4ULL;
    cfg.adaptive.low_queue_wait_ticks = 1ULL;
    cfg.adaptive.low_vram_free_bytes = 64ULL * 1024ULL * 1024ULL;
    cfg.adaptive.high_vram_free_bytes = 512ULL * 1024ULL * 1024ULL;
    cfg.adaptive.high_cost_micros = 1000000ULL;
    cfg.adaptive.low_cost_micros = 250000ULL;
    SessionFabricScheduler s(cfg);
    AdaptiveState init = s.adaptive_state();
    CHECK(init.enabled);
    CHECK(init.effective_prefill_chunk_tokens == 128u);
    CHECK(init.effective_active_slots == 4u);
    CHECK(init.state_digest.size() == 64u);

    // High pressure telemetry: first tick only arms hysteresis, second adjusts.
    PlanTickInput high;
    high.telemetry.valid = true;
    high.telemetry.vram_free_bytes = 0ULL;
    high.telemetry.observed_cost_micros = 2000000ULL;
    high.telemetry.queue_wait_ticks = 0ULL;
    high.telemetry.prefill_tokens = 0ULL;
    high.telemetry.decode_tokens = 0ULL;
    high.tick = 1u;
    PlanTickResult r1 = s.plan_tick(high);
    CHECK(r1.status == Status::Ok);
    CHECK(r1.adaptive.effective_prefill_chunk_tokens == 128u);
    CHECK(r1.adaptive.effective_active_slots == 4u);
    CHECK(r1.adaptive.adjustments == 0u);
    CHECK(r1.adaptive.high_pressure_streak == 1u);
    CHECK(r1.adaptive.telemetry_valid);
    high.tick = 2u;
    PlanTickResult r2 = s.plan_tick(high);
    CHECK(r2.adaptive.effective_prefill_chunk_tokens == 96u);
    CHECK(r2.adaptive.effective_active_slots == 3u);
    CHECK(r2.adaptive.adjustments == 1u);
    high.tick = 3u;
    PlanTickResult r3 = s.plan_tick(high);
    CHECK(r3.adaptive.effective_prefill_chunk_tokens == 96u); // hysteresis hold
    CHECK(r3.adaptive.effective_active_slots == 3u);
    CHECK(r3.adaptive.adjustments == 1u);
    CHECK(r3.adaptive.reason == "adaptive:hysteresis-high");
    high.tick = 4u;
    PlanTickResult r4 = s.plan_tick(high);
    CHECK(r4.adaptive.effective_prefill_chunk_tokens == 64u);
    CHECK(r4.adaptive.effective_active_slots == 2u);
    CHECK(r4.adaptive.adjustments == 2u);
    high.tick = 5u;
    PlanTickResult r4b = s.plan_tick(high);
    CHECK(r4b.adaptive.effective_prefill_chunk_tokens == 64u);
    CHECK(r4b.adaptive.effective_active_slots == 2u);
    CHECK(r4b.adaptive.adjustments == 2u);
    high.tick = 6u;
    PlanTickResult r5 = s.plan_tick(high);
    CHECK(r5.adaptive.effective_prefill_chunk_tokens == 32u);
    CHECK(r5.adaptive.effective_active_slots == 1u);
    CHECK(r5.adaptive.adjustments == 3u);
    // Bounded at min despite continued high pressure.
    high.tick = 7u;
    PlanTickResult r5b = s.plan_tick(high);
    CHECK(r5b.adaptive.effective_prefill_chunk_tokens == 32u);
    CHECK(r5b.adaptive.effective_active_slots == 1u);
    CHECK(r5b.adaptive.adjustments == 3u);
    high.tick = 8u;
    PlanTickResult r5c = s.plan_tick(high);
    CHECK(r5c.adaptive.effective_prefill_chunk_tokens == 32u);
    CHECK(r5c.adaptive.effective_active_slots == 1u);
    CHECK(r5c.adaptive.adjustments == 3u);
    CHECK(r5c.adaptive.reason == "adaptive:at-min-bound");
    CHECK(r5c.adaptive.effective_prefill_chunk_tokens >= cfg.adaptive.min_prefill_chunk_tokens);
    CHECK(r5c.adaptive.effective_active_slots >= cfg.adaptive.min_active_slots);

    // Telemetry missing: fail-closed, no adjustment, typed reason.
    PlanTickInput missing;
    missing.tick = 9u;
    missing.telemetry.valid = false;
    PlanTickResult r6 = s.plan_tick(missing);
    CHECK(r6.adaptive.telemetry_valid == false);
    CHECK(r6.adaptive.reason == "NODATA:telemetry-missing");
    CHECK(r6.adaptive.effective_prefill_chunk_tokens == 32u);
    CHECK(r6.adaptive.effective_active_slots == 1u);
    CHECK(r6.adaptive.adjustments == 3u);
    CHECK(r6.adaptive.high_pressure_streak == 0u);

    // Enqueue demand; headroom telemetry raises chunk/slots with hysteresis.
    SessionRequest adapt_req = make_req("adapt_req", 2000u, 1u);
    adapt_req.kv_bytes_per_token = 1ULL;
    CHECK(s.enqueue(adapt_req, &reason) == Status::Ok);
    PlanTickInput head;
    head.telemetry.valid = true;
    head.telemetry.vram_free_bytes = 4096ULL * 1024ULL * 1024ULL;
    head.telemetry.observed_cost_micros = 1000ULL;
    head.telemetry.queue_wait_ticks = 0ULL;
    head.tick = 10u;
    PlanTickResult h1 = s.plan_tick(head);
    CHECK(h1.adaptive.headroom_streak == 1u);
    CHECK(h1.adaptive.effective_prefill_chunk_tokens == 32u);
    CHECK(h1.adaptive.effective_active_slots == 1u);
    CHECK(h1.adaptive.adjustments == 3u);
    head.tick = 11u;
    PlanTickResult h2 = s.plan_tick(head);
    CHECK(h2.adaptive.effective_prefill_chunk_tokens == 64u);
    CHECK(h2.adaptive.effective_active_slots == 2u);
    CHECK(h2.adaptive.adjustments == 4u);
    CHECK(h2.prefill_tokens_total > 0u);
    CHECK(h2.prefill_chunks.size() <= cfg.max_prefill_chunks_per_tick);
    for (const auto & ch : h2.prefill_chunks) {
        CHECK(ch.tokens <= 64u);
    }
    for (uint64_t t = 12u; t <= 19u; ++t) {
        head.tick = t;
        PlanTickResult rr = s.plan_tick(head);
        CHECK(rr.adaptive.effective_prefill_chunk_tokens <= cfg.adaptive.max_prefill_chunk_tokens);
        CHECK(rr.adaptive.effective_prefill_chunk_tokens >= cfg.adaptive.min_prefill_chunk_tokens);
        CHECK(rr.adaptive.effective_active_slots <= cfg.adaptive.max_active_slots);
        CHECK(rr.adaptive.effective_active_slots >= cfg.adaptive.min_active_slots);
    }
    AdaptiveState end = s.adaptive_state();
    CHECK(end.effective_prefill_chunk_tokens == 128u);
    CHECK(end.effective_active_slots == 4u);
    CHECK(end.adjustments > 3u);
    CHECK(end.state_digest != init.state_digest);
}

void test_receipts_and_fail_closed() {
    std::printf("[TEST] receipts_and_fail_closed\n");
    std::string reason;
    auto build_run = []() {
        SessionFabricConfig cfg = base_cfg();
        cfg.max_active_sessions = 2u;
        cfg.max_prefill_chunks_per_tick = 2u;
        cfg.prefill_token_budget = 64u;
        cfg.max_prefill_chunk_tokens = 32u;
        SessionFabricScheduler s(cfg);
        std::string rsn;
        SessionRequest a = make_req("a", 80u, 2u);
        a.prefix_hash = "PX";
        SessionRequest b = make_req("b", 20u, 2u);
        b.priority = PriorityClass::Interactive;
        b.prefix_hash = "PX";
        s.enqueue(a, &rsn);
        s.enqueue(b, &rsn);
        std::vector<PlanTickResult> plans;
        for (uint64_t t = 1u; t <= 4u; ++t) {
            plans.push_back(s.plan_tick(t));
        }
        return plans;
    };
    auto run1 = build_run();
    auto run2 = build_run();
    CHECK(run1.size() == 4u);
    for (size_t i = 0; i < run1.size(); ++i) {
        CHECK(run1[i].status == Status::Ok);
        CHECK(run1[i].receipt_sha256.size() == 64u);
        CHECK(run1[i].receipt_sha256 == run2[i].receipt_sha256);
        CHECK(run1[i].metrics.kv_used_bytes == run2[i].metrics.kv_used_bytes);
        CHECK(run1[i].adaptive.state_digest == run2[i].adaptive.state_digest);
        CHECK(run1[i].state_digest == run2[i].state_digest);
        CHECK(run1[i].config_digest == run2[i].config_digest);
        ReceiptVerification okv = SessionFabricScheduler::verify_receipt(run1[i]);
        CHECK(okv.ok);
        CHECK(okv.status == Status::Ok);
        CHECK(okv.expected_sha256 == run1[i].receipt_sha256);
    }
    CHECK(run1[0].receipt_sha256 != run1[1].receipt_sha256);
    // Config digest deterministic and sensitive.
    SessionFabricConfig c1 = base_cfg();
    SessionFabricConfig c2 = base_cfg();
    SessionFabricConfig c3 = base_cfg();
    c3.max_active_sessions = 5u;
    CHECK(SessionFabricScheduler(c1).config_digest() == SessionFabricScheduler(c2).config_digest());
    CHECK(SessionFabricScheduler(c1).config_digest() != SessionFabricScheduler(c3).config_digest());
    CHECK(SessionFabricScheduler(c1).config_digest().size() == 64u);

    PlanTickResult base = run1[0];
    {
        PlanTickResult t = base;
        t.receipt_sha256.clear();
        ReceiptVerification v = SessionFabricScheduler::verify_receipt(t);
        CHECK(!v.ok);
        CHECK(v.status == Status::ReceiptMissing);
        CHECK(v.reason == "NODATA:receipt-missing");
    }
    {
        PlanTickResult t = base;
        t.receipt_sha256 = "deadbeef";
        ReceiptVerification v = SessionFabricScheduler::verify_receipt(t);
        CHECK(!v.ok);
        CHECK(v.status == Status::ReceiptMalformed);
        CHECK(v.reason == "RED:receipt-malformed");
    }
    {
        PlanTickResult t = base;
        std::string upper = t.receipt_sha256;
        for (char & c : upper) {
            if (c >= 'a' && c <= 'f') c = static_cast<char>(c - 'a' + 'A');
        }
        t.receipt_sha256 = upper;
        ReceiptVerification v = SessionFabricScheduler::verify_receipt(t);
        CHECK(!v.ok);
        CHECK(v.status == Status::ReceiptMalformed);
    }
    {
        PlanTickResult t = base;
        t.receipt_sha256[0] = (t.receipt_sha256[0] == '0') ? '1' : '0';
        ReceiptVerification v = SessionFabricScheduler::verify_receipt(t);
        CHECK(!v.ok);
        CHECK(v.status == Status::ReceiptTampered);
        CHECK(v.reason == "RED:receipt-tampered");
    }
    auto tamper = [&](const char * label, void (*mut)(PlanTickResult &)) {
        PlanTickResult t = base;
        mut(t);
        ReceiptVerification v = SessionFabricScheduler::verify_receipt(t);
        CHECK_MSG(!v.ok && v.status == Status::ReceiptTampered, label);
    };
    tamper("tick", [](PlanTickResult & t) { t.tick += 1u; });
    tamper("cycle", [](PlanTickResult & t) { t.cycle += 1u; });
    tamper("status", [](PlanTickResult & t) { t.status = Status::InvalidArgument; });
    tamper("admitted", [](PlanTickResult & t) { t.admitted = !t.admitted; });
    tamper("refusal", [](PlanTickResult & t) { t.refusal_reason = "NODATA:tampered"; });
    tamper("config_digest", [](PlanTickResult & t) { t.config_digest[0] = 'x'; });
    tamper("state_digest", [](PlanTickResult & t) { t.state_digest[0] = 'x'; });
    tamper("prefill_total", [](PlanTickResult & t) { t.prefill_tokens_total += 1u; });
    tamper("decode_total", [](PlanTickResult & t) { t.decode_tokens_total += 1u; });
    tamper("chunks", [](PlanTickResult & t) { t.prefill_chunks_dispatched += 1u; });
    tamper("legacy_prefill", [](PlanTickResult & t) { t.prefill_chunk_tokens += 1u; });
    tamper("chunk_field", [](PlanTickResult & t) {
        if (!t.prefill_chunks.empty()) t.prefill_chunks[0].tokens += 1u;
        else t.prefill_chunk_tokens += 1u;
    });
    tamper("decode_ids", [](PlanTickResult & t) { t.decode_req_ids.push_back("evil"); });
    tamper("decode_model", [](PlanTickResult & t) {
        if (!t.decode_by_model.empty()) t.decode_by_model[0].model_id = "evil";
        else t.decode_req_ids.push_back("evil");
    });
    tamper("admitted_ids", [](PlanTickResult & t) { t.admitted_ids.push_back("evil"); });
    tamper("resumed_ids", [](PlanTickResult & t) { t.resumed_ids.push_back("evil"); });
    tamper("preempted_ids", [](PlanTickResult & t) { t.preempted_ids.push_back("evil"); });
    tamper("completed_ids", [](PlanTickResult & t) { t.completed_ids.push_back("evil"); });
    tamper("expired_ids", [](PlanTickResult & t) { t.expired_ids.push_back("evil"); });
    tamper("metrics_kv", [](PlanTickResult & t) { t.metrics.kv_used_bytes += 1u; });
    tamper("metrics_prefill", [](PlanTickResult & t) { t.metrics.total_prefill_tokens += 1u; });
    tamper("metrics_queue", [](PlanTickResult & t) { t.metrics.queue_depth += 1u; });
    tamper("fair_share", [](PlanTickResult & t) { t.fair_share_served.normal_tokens += 1u; });
    tamper("prefix_hits", [](PlanTickResult & t) { t.prefix_reuse_hits_tick += 1u; });
    tamper("prefix_groups", [](PlanTickResult & t) { t.prefix_groups_active += 1u; });
    tamper("models", [](PlanTickResult & t) {
        if (!t.models.empty()) t.models[0].active_sessions += 1u;
    });
    tamper("load_hints", [](PlanTickResult & t) {
        if (!t.load_hints.empty()) t.load_hints[0].reason = "tampered";
        else t.load_hints.push_back(ModelLoadHint{});
    });
    tamper("adaptive_chunk", [](PlanTickResult & t) { t.adaptive.effective_prefill_chunk_tokens += 1u; });
    tamper("adaptive_digest", [](PlanTickResult & t) { t.adaptive.state_digest[0] = 'x'; });
    tamper("active_sessions", [](PlanTickResult & t) { t.active_sessions += 1u; });

    // Invalid configuration fails closed but still emits a verifiable receipt.
    SessionFabricConfig bad_cfg = base_cfg();
    bad_cfg.max_active_sessions = 0u;
    SessionFabricScheduler bad(bad_cfg);
    CHECK(bad.enqueue(make_req("x", 4u, 1u), &reason) == Status::InvalidConfig);
    CHECK(reason == "RED:invalid-max-active-sessions");
    PlanTickResult br = bad.plan_tick(1u);
    CHECK(br.status == Status::InvalidConfig);
    CHECK(br.refusal_reason == "RED:invalid-max-active-sessions");
    CHECK(!br.admitted);
    ReceiptVerification bv = SessionFabricScheduler::verify_receipt(br);
    CHECK(bv.ok);
    PlanTickResult brt = br;
    brt.status = Status::Ok;
    CHECK(!SessionFabricScheduler::verify_receipt(brt).ok);

    // Invalid tick (non-monotonic) fails closed without mutating counters.
    SessionFabricScheduler sm(base_cfg());
    CHECK(sm.enqueue(make_req("m", 10u, 1u), &reason) == Status::Ok);
    PlanTickResult m0 = sm.plan_tick(0u);
    CHECK(m0.status == Status::Ok);
    PlanTickResult m1 = sm.plan_tick(1u);
    CHECK(m1.status == Status::Ok);
    Metrics before = sm.metrics();
    PlanTickResult mb = sm.plan_tick(1u);
    CHECK(mb.status == Status::InvalidTick);
    CHECK(mb.refusal_reason == "NODATA:tick-not-monotonic");
    CHECK(!mb.admitted);
    CHECK(SessionFabricScheduler::verify_receipt(mb).ok);
    Metrics after = sm.metrics();
    CHECK(after.ticks == before.ticks);
    CHECK(after.total_prefill_tokens == before.total_prefill_tokens);
    PlanTickResult ml = sm.plan_tick(1u);
    CHECK(ml.status == Status::InvalidTick);
    PlanTickResult back = sm.plan_tick(0u);
    CHECK(back.status == Status::InvalidTick);

    // Diagnostic dump contains stable sections.
    std::string dump = sm.diagnostic_dump();
    CHECK(dump.find("session_fabric config_digest=") != std::string::npos);
    CHECK(dump.find("state_digest=") != std::string::npos);
    CHECK(dump.find("session id=m") != std::string::npos);
    CHECK(dump.find("model id=default") != std::string::npos);
    CHECK(dump.find("adaptive enabled=0") != std::string::npos);
    CHECK(!sm.state_digest().empty());
    CHECK(sm.state_digest().size() == 64u);
}

} // namespace

int main() {
    test_enqueue_validation();
    test_mixed_prefill_decode_chunks();
    test_priority_aging_starvation();
    test_prefix_affinity_quota_reuse();
    test_kv_preemption_resume_and_cancel();
    test_multi_model();
    test_adaptive_controller();
    test_receipts_and_fail_closed();
    std::printf("session_fabric tests: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
