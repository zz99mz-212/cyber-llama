// Standalone C++17 unit test for cyber_llama::expert.
// No external framework, no network, no secrets, no shared build. All experts,
// tasks and quality labels below are SYNTHETIC. Passing these tests is not a
// live model accuracy or production-path claim.
//
// Covers: validation and typed NODATA guards, finite/normalization guards,
// deterministic top-k gate routing, specialization vs matched Uniform/
// RoundRobin/Static controls, feedback-driven specialization history,
// per-expert capacity/queue and FailClosed/Drop/Reassign overflow policies,
// load balance / no starvation, determinism and receipt tamper detection,
// and a small synthetic timing sanity check.

#include "cyber_llama/expert_router.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;
#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::expert;

bool near(double a, double b, double eps = 1e-9) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= eps;
}

bool has_nodata(const std::string & reason) {
    return reason.compare(0, 7, "NODATA:") == 0;
}

bool all_finite(const RouteResult & r) {
    for (const auto & c : r.candidates) {
        if (!std::isfinite(c.base_gate) || !std::isfinite(c.specialization_bonus) ||
            !std::isfinite(c.load_penalty) || !std::isfinite(c.cost_penalty) ||
            !std::isfinite(c.adjusted_score)) {
            return false;
        }
    }
    for (const auto & a : r.assignments) {
        if (!std::isfinite(a.weight) || !std::isfinite(a.gate_score) ||
            !std::isfinite(a.adjusted_score)) {
            return false;
        }
    }
    return true;
}

double weight_sum(const RouteResult & r) {
    double s = 0.0;
    for (const auto & a : r.assignments) s += a.weight;
    return s;
}

ExpertDescriptor make_expert(const std::string & id,
                             std::vector<double> key,
                             uint32_t capacity = 8u,
                             double cost = 1.0,
                             uint32_t static_rank = 0u,
                             uint32_t output_dim = 4u) {
    ExpertDescriptor e;
    e.id = id;
    e.input_dim = static_cast<uint32_t>(key.size());
    e.output_dim = output_dim;
    e.capacity = capacity;
    e.cost = cost;
    e.route_key = std::move(key);
    e.static_rank = static_rank;
    e.enabled = true;
    return e;
}

std::vector<double> one_hot(uint32_t dim, uint32_t idx) {
    std::vector<double> v(dim, 0.0);
    if (idx < dim) v[idx] = 1.0;
    return v;
}

RouterConfig base_config() {
    RouterConfig c;
    c.policy = Policy::Specialized;
    c.overflow = OverflowPolicy::FailClosed;
    c.top_k = 1u;
    c.min_selected_experts = 1u;
    c.require_top_k = false;
    c.gate_weight = 1.0;
    c.specialization_weight = 0.5;
    c.load_balance_weight = 0.1;
    c.cost_weight = 0.0;
    c.temperature = 1.0;
    c.specialization_alpha = 0.2;
    c.affinity_alpha = 0.2;
    c.specialization_init = 0.5;
    c.min_norm = 1e-12;
    return c;
}

void test_validation_and_degenerate_guards() {
    std::printf("[TEST] validation_and_degenerate_guards\n");

    // Claim boundary is explicit and classical.
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(claim_notice()).find("no quantum speedup claim") != std::string::npos);
    CHECK(std::string(claim_notice()).find("synthetic") != std::string::npos);

    // Config guards.
    {
        RouterConfig c = base_config();
        c.top_k = 0u;
        CHECK(validate_config(c) == RouterStatus::InvalidConfig);
        c = base_config();
        c.top_k = kHardMaxTopK + 1u;
        CHECK(validate_config(c) == RouterStatus::InvalidConfig);
        c = base_config();
        c.min_selected_experts = 0u;
        CHECK(validate_config(c) == RouterStatus::InvalidConfig);
        c = base_config();
        c.top_k = 2u;
        c.min_selected_experts = 3u;
        CHECK(validate_config(c) == RouterStatus::InvalidConfig);
        c = base_config();
        c.gate_weight = std::numeric_limits<double>::quiet_NaN();
        CHECK(validate_config(c) == RouterStatus::InvalidConfig);
        c = base_config();
        c.load_balance_weight = std::numeric_limits<double>::infinity();
        CHECK(validate_config(c) == RouterStatus::InvalidConfig);
        c = base_config();
        c.temperature = 0.0;
        CHECK(validate_config(c) == RouterStatus::InvalidConfig);
        c = base_config();
        c.specialization_alpha = 0.0;
        CHECK(validate_config(c) == RouterStatus::InvalidConfig);
        c = base_config();
        c.affinity_alpha = 1.5;
        CHECK(validate_config(c) == RouterStatus::InvalidConfig);
        c = base_config();
        c.min_norm = 0.0;
        CHECK(validate_config(c) == RouterStatus::InvalidConfig);
        c = base_config();
        c.policy = static_cast<Policy>(99u);
        CHECK(validate_config(c) == RouterStatus::InvalidConfig);
        c = base_config();
        c.overflow = static_cast<OverflowPolicy>(99u);
        CHECK(validate_config(c) == RouterStatus::InvalidConfig);
        std::string reason;
        CHECK(validate_config(c, &reason) == RouterStatus::InvalidConfig);
        CHECK(has_nodata(reason));
    }

    // Expert descriptor guards.
    {
        std::string reason;
        std::vector<ExpertDescriptor> none;
        CHECK(validate_experts(none, 1e-12, &reason) == RouterStatus::NoExperts);
        CHECK(reason == "NODATA:no-experts");

        std::vector<ExpertDescriptor> dup = {
            make_expert("a", {1.0, 0.0}),
            make_expert("a", {0.0, 1.0}),
        };
        CHECK(validate_experts(dup) == RouterStatus::DuplicateExpertId);

        std::vector<ExpertDescriptor> badid = {make_expert("", {1.0, 0.0})};
        CHECK(validate_experts(badid) == RouterStatus::MalformedExpert);

        std::vector<ExpertDescriptor> badkey = {make_expert("a", {1.0, 0.0})};
        badkey[0].route_key.resize(3u);
        CHECK(validate_experts(badkey) == RouterStatus::MalformedExpert);

        std::vector<ExpertDescriptor> zerokey = {make_expert("a", {0.0, 0.0})};
        CHECK(validate_experts(zerokey) == RouterStatus::ZeroNormRouteKey);

        std::vector<ExpertDescriptor> nankey = {make_expert("a", {1.0, 0.0})};
        nankey[0].route_key[1] = std::numeric_limits<double>::quiet_NaN();
        CHECK(validate_experts(nankey) == RouterStatus::NonFiniteExpert);

        std::vector<ExpertDescriptor> badcap = {make_expert("a", {1.0, 0.0}, 0u)};
        CHECK(validate_experts(badcap) == RouterStatus::MalformedExpert);

        std::vector<ExpertDescriptor> badcost = {make_expert("a", {1.0, 0.0}, 4u, 0.0)};
        CHECK(validate_experts(badcost) == RouterStatus::MalformedExpert);

        std::vector<ExpertDescriptor> infcost = {make_expert("a", {1.0, 0.0})};
        infcost[0].cost = std::numeric_limits<double>::infinity();
        CHECK(validate_experts(infcost) == RouterStatus::NonFiniteExpert);

        std::vector<ExpertDescriptor> mismatch = {
            make_expert("a", {1.0, 0.0}),
            make_expert("b", {1.0, 0.0, 0.0}),
        };
        CHECK(validate_experts(mismatch) == RouterStatus::MalformedExpert);

        std::vector<ExpertDescriptor> badshape = {make_expert("a", {1.0, 0.0})};
        badshape[0].output_dim = 0u;
        CHECK(validate_experts(badshape) == RouterStatus::MalformedExpert);
    }

    // Route guards, fail-closed, no queue/load mutation on refusal.
    {
        std::vector<ExpertDescriptor> experts = {
            make_expert("e0", {1.0, 0.0, 0.0}),
            make_expert("e1", {0.0, 1.0, 0.0}),
        };
        RouterConfig cfg = base_config();
        cfg.top_k = 1u;
        ExpertRouter router(experts, cfg);

        RouteRequest req;
        req.request_id = 1u;
        req.query = {};

        RouteResult r = router.route(req);
        CHECK(r.status == RouterStatus::EmptyInput);
        CHECK(r.reason == "NODATA:empty-input");
        CHECK(r.assignments.empty());
        CHECK(verify_route_digest(r));

        req.query = {1.0, 0.0}; // dimension mismatch
        r = router.route(req);
        CHECK(r.status == RouterStatus::DimensionMismatch);
        CHECK(r.reason == "NODATA:dimension-mismatch");

        req.query = {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0};
        r = router.route(req);
        CHECK(r.status == RouterStatus::NonFiniteInput);
        CHECK(r.reason == "NODATA:nonfinite-input");

        req.query = {std::numeric_limits<double>::infinity(), 0.0, 0.0};
        r = router.route(req);
        CHECK(r.status == RouterStatus::NonFiniteInput);

        req.query = {0.0, 0.0, 0.0};
        r = router.route(req);
        CHECK(r.status == RouterStatus::ZeroNormInput);
        CHECK(r.reason == "NODATA:zero-norm-input");

        req.query = {1e-300, 0.0, 0.0};
        r = router.route(req);
        CHECK(r.status == RouterStatus::ZeroNormInput);

        req.query = {1.0, 0.0, 0.0};
        req.request_id = 0u;
        r = router.route(req);
        CHECK(r.status == RouterStatus::InvalidArgument);
        CHECK(has_nodata(r.reason));

        req.request_id = 2u;
        req.demand = 0u;
        r = router.route(req);
        CHECK(r.status == RouterStatus::InvalidArgument);

        req.demand = 1u;
        // All refusals above must not have moved queues/counters.
        CHECK(router.successful_routes() == 0u);
        CHECK(router.pending_request_count() == 0u);
        CHECK(router.total_queued_units() == 0u);
        for (const auto & st : router.expert_states()) {
            CHECK(st.queued_units == 0u);
            CHECK(st.assigned_total == 0u);
            CHECK(near(st.specialization_ema, 0.5));
        }

        // Duplicate experts in constructor fail closed with typed NODATA.
        ExpertRouter dup_router({make_expert("x", {1.0, 0.0}),
                                 make_expert("x", {0.0, 1.0})}, cfg);
        req.query = {1.0, 0.0};
        r = dup_router.route(req);
        CHECK(r.status == RouterStatus::DuplicateExpertId);
        CHECK(has_nodata(r.reason));

        // All experts disabled -> insufficient experts.
        req.query = {1.0, 0.0, 0.0};
        experts[0].enabled = false;
        experts[1].enabled = false;
        ExpertRouter disabled(experts, cfg);
        r = disabled.route(req);
        CHECK(r.status == RouterStatus::InsufficientExperts);
        CHECK(has_nodata(r.reason));

        // Huge finite vectors normalize safely (no overflow to Inf).
        experts[0].enabled = true;
        experts[1].enabled = true;
        ExpertRouter huge(experts, cfg);
        RouteRequest hq;
        hq.request_id = 9u;
        hq.query = {1e308, 1e308, 0.0};
        r = huge.route(hq);
        CHECK(r.status == RouterStatus::Ok);
        CHECK(r.assignments.size() == 1u);
        CHECK(all_finite(r));
        CHECK(near(weight_sum(r), 1.0));
        CHECK(verify_route_digest(r));
    }

    // configure/set_config preserve previous state on failure.
    {
        std::vector<ExpertDescriptor> experts = {
            make_expert("e0", {1.0, 0.0}, 4u),
        };
        RouterConfig cfg = base_config();
        ExpertRouter router(experts, cfg);
        RouteRequest req;
        req.request_id = 4u;
        req.query = {1.0, 0.0};
        RouteResult r = router.route(req);
        CHECK(r.status == RouterStatus::Ok);
        CHECK(router.total_queued_units() == 1u);

        std::vector<ExpertDescriptor> dup = {
            make_expert("d", {1.0, 0.0}),
            make_expert("d", {0.0, 1.0}),
        };
        std::string reason;
        CHECK(router.configure(dup, cfg, &reason) == RouterStatus::DuplicateExpertId);
        CHECK(has_nodata(reason));
        CHECK(router.experts().size() == 1u);
        CHECK(router.total_queued_units() == 1u);

        RouterConfig bad = cfg;
        bad.top_k = 0u;
        CHECK(router.set_config(bad) == RouterStatus::InvalidConfig);
        CHECK(router.config().top_k == 1u);
        CHECK(router.set_policy(Policy::Uniform) == RouterStatus::Ok);
        CHECK(router.config().policy == Policy::Uniform);
        CHECK(router.complete(4u) == RouterStatus::Ok);
        CHECK(router.total_queued_units() == 0u);
    }
}

void test_gate_routing_and_controls() {
    std::printf("[TEST] gate_routing_and_specialization_vs_controls\n");
    const uint32_t kDim = 4u;
    const uint32_t kClasses = 4u;
    std::vector<ExpertDescriptor> experts;
    for (uint32_t i = 0u; i < kClasses; ++i) {
        experts.push_back(make_expert("e" + std::to_string(i), one_hot(kDim, i), 64u));
    }
    const uint32_t task_class[12] = {0, 0, 1, 1, 2, 2, 3, 3, 0, 1, 2, 3};

    auto query_for = [&](uint32_t i, uint32_t cls) {
        std::vector<double> q = one_hot(kDim, cls);
        for (uint32_t j = 0u; j < kDim; ++j) {
            const int noise = static_cast<int>((i * 13u + j * 7u) % 5u) - 2;
            q[j] += 0.03 * static_cast<double>(noise); // deterministic small noise
        }
        return q;
    };

    auto run_policy = [&](Policy policy) {
        RouterConfig cfg = base_config();
        cfg.policy = policy;
        cfg.top_k = 1u;
        cfg.load_balance_weight = 0.0;
        cfg.specialization_weight = 0.0;
        ExpertRouter router(experts, cfg);
        uint32_t correct = 0u;
        for (uint32_t i = 0u; i < 12u; ++i) {
            RouteRequest req;
            req.request_id = i + 1u;
            req.query = query_for(i, task_class[i]);
            RouteResult r = router.route(req);
            CHECK(r.status == RouterStatus::Ok);
            CHECK(r.assignments.size() == 1u);
            CHECK(verify_route_digest(r));
            CHECK(all_finite(r));
            const std::string & picked = r.assignments[0].expert_id;
            if (picked == ("e" + std::to_string(task_class[i]))) ++correct;
            if (policy == Policy::Specialized) {
                CHECK(r.query_influenced);
                CHECK(near(r.assignments[0].weight, 1.0));
            } else {
                CHECK(!r.query_influenced);
            }
            CHECK(router.complete(req.request_id) == RouterStatus::Ok);
        }
        return static_cast<double>(correct) / 12.0;
    };

    const double acc_specialized = run_policy(Policy::Specialized);
    const double acc_uniform = run_policy(Policy::Uniform);
    const double acc_round_robin = run_policy(Policy::RoundRobin);
    const double acc_static = run_policy(Policy::Static);

    // Synthetic toy task: query-aware specialized gate succeeds; matched
    // query-blind controls are clearly worse on the same workload.
    CHECK(near(acc_specialized, 1.0));
    CHECK(acc_specialized > acc_uniform);
    CHECK(acc_specialized > acc_round_robin);
    CHECK(acc_specialized > acc_static);
    CHECK(acc_uniform < 1.0);
    std::printf("  [synthetic] accuracy specialized=%.3f uniform=%.3f "
                "round_robin=%.3f static=%.3f\n",
                acc_specialized, acc_uniform, acc_round_robin, acc_static);

    // top_k=2 deterministic softmax gating + weights sum to 1.
    {
        RouterConfig cfg = base_config();
        cfg.top_k = 2u;
        cfg.min_selected_experts = 1u;
        cfg.load_balance_weight = 0.0;
        cfg.specialization_weight = 0.0;
        ExpertRouter router(experts, cfg);
        RouteRequest req;
        req.request_id = 77u;
        req.query = query_for(3u, 1u);
        RouteResult r = router.route(req);
        CHECK(r.status == RouterStatus::Ok);
        CHECK(r.assignments.size() == 2u);
        CHECK(r.assignments[0].expert_id == "e1");
        CHECK(r.candidates.size() == 4u);
        CHECK(r.candidates[0].rank == 1u);
        CHECK(r.candidates[1].rank == 2u);
        CHECK(r.candidates[0].selected);
        CHECK(r.candidates[1].selected);
        CHECK(r.assignments[0].weight >= r.assignments[1].weight);
        CHECK(near(weight_sum(r), 1.0));
        CHECK(all_finite(r));
        CHECK(verify_route_digest(r));
        // Equal-key tie break is deterministic (id lexicographic).
        std::vector<ExpertDescriptor> ties = {
            make_expert("b", {1.0, 0.0}),
            make_expert("a", {1.0, 0.0}),
        };
        RouterConfig tcfg = base_config();
        tcfg.load_balance_weight = 0.0;
        tcfg.specialization_weight = 0.0;
        ExpertRouter tie_router(ties, tcfg);
        RouteRequest treq;
        treq.request_id = 1u;
        treq.query = {1.0, 0.0};
        RouteResult tr = tie_router.route(treq);
        CHECK(tr.status == RouterStatus::Ok);
        CHECK(tr.assignments.size() == 1u);
        CHECK(tr.assignments[0].expert_id == "a");
        CHECK(tr.candidates.size() == 2u);
        CHECK(tr.candidates[0].expert_id == "a");
        CHECK(tr.candidates[1].expert_id == "b");
    }
}

void test_feedback_specialization_history() {
    std::printf("[TEST] feedback_specialization_history\n");
    // Both experts have identical keys: only learned specialization history
    // can break the tie. All quality labels are synthetic oracle feedback.
    std::vector<ExpertDescriptor> experts = {
        make_expert("a", {1.0, 0.0}, 16u),
        make_expert("b", {1.0, 0.0}, 16u),
    };
    RouterConfig cfg = base_config();
    cfg.policy = Policy::Specialized;
    cfg.top_k = 1u;
    cfg.load_balance_weight = 0.0;
    cfg.specialization_weight = 1.0;
    cfg.specialization_alpha = 0.5;
    cfg.affinity_alpha = 0.25;
    cfg.specialization_init = 0.5;
    ExpertRouter router(experts, cfg);

    RouteRequest req;
    req.request_id = 1u;
    req.query = {1.0, 0.0};
    RouteResult r = router.route(req);
    CHECK(r.status == RouterStatus::Ok);
    CHECK(r.assignments.size() == 1u);
    CHECK(r.assignments[0].expert_id == "a"); // deterministic neutral tie break
    CHECK(router.complete(req.request_id) == RouterStatus::Ok);

    // Synthetic oracle: "a" is bad (0.0), "b" is good (1.0).
    CHECK(router.observe_outcome("a", 0.0) == RouterStatus::Ok);
    auto states = router.expert_states();
    CHECK(states.size() == 2u);
    CHECK(near(states[0].specialization_ema, 0.25));
    CHECK(states[0].feedback_count == 1u);
    CHECK(states[0].affinity_ema >= 0.0 && states[0].affinity_ema <= 1.0);
    // Unknown / malformed feedback is typed.
    CHECK(router.observe_outcome("nope", 0.5) == RouterStatus::UnknownExpert);
    CHECK(router.observe_outcome("a", std::numeric_limits<double>::quiet_NaN()) ==
          RouterStatus::NonFiniteInput);
    CHECK(router.observe_outcome("a", -0.1) == RouterStatus::InvalidArgument);
    CHECK(router.observe_outcome("a", 1.1) == RouterStatus::InvalidArgument);
    CHECK(router.observe_outcome_at(99u, 0.5) == RouterStatus::UnknownExpert);

    // History now selects b; synthetic feedback reinforces b.
    uint32_t correct = 0u;
    for (uint32_t i = 0u; i < 12u; ++i) {
        req.request_id = 10u + i;
        r = router.route(req);
        CHECK(r.status == RouterStatus::Ok);
        CHECK(r.assignments.size() == 1u);
        const std::string picked = r.assignments[0].expert_id;
        if (picked == "b") ++correct;
        const double quality = (picked == "b") ? 1.0 : 0.0;
        CHECK(router.observe_outcome(picked, quality) == RouterStatus::Ok);
        CHECK(router.complete(req.request_id) == RouterStatus::Ok);
    }
    const double acc_history = static_cast<double>(correct) / 12.0;

    // Matched Uniform control ignores history and stays on first expert "a".
    RouterConfig ucfg = cfg;
    ucfg.policy = Policy::Uniform;
    ExpertRouter control(experts, ucfg);
    uint32_t c_correct = 0u;
    for (uint32_t i = 0u; i < 12u; ++i) {
        RouteRequest creq;
        creq.request_id = 100u + i;
        creq.query = {1.0, 0.0};
        RouteResult cr = control.route(creq);
        CHECK(cr.status == RouterStatus::Ok);
        CHECK(cr.assignments.size() == 1u);
        if (cr.assignments[0].expert_id == "b") ++c_correct;
        CHECK(control.complete(creq.request_id) == RouterStatus::Ok);
    }
    const double acc_uniform = static_cast<double>(c_correct) / 12.0;
    CHECK(near(acc_history, 1.0));
    CHECK(acc_history > acc_uniform);
    std::printf("  [synthetic] history accuracy=%.3f uniform_control=%.3f\n",
                acc_history, acc_uniform);

    states = router.expert_states();
    CHECK(states[1].specialization_ema > 0.5);
    CHECK(states[0].specialization_ema < 0.5);
    CHECK(states[1].feedback_count >= 12u);
    for (const auto & st : states) {
        CHECK(std::isfinite(st.specialization_ema));
        CHECK(st.specialization_ema >= 0.0 && st.specialization_ema <= 1.0);
        CHECK(std::isfinite(st.affinity_ema));
        CHECK(st.affinity_ema >= 0.0 && st.affinity_ema <= 1.0);
    }
}

void test_capacity_queue_and_overflow() {
    std::printf("[TEST] capacity_queue_and_overflow_policies\n");
    std::vector<ExpertDescriptor> experts = {
        make_expert("e0", {1.0, 0.0}, 1u),
        make_expert("e1", {0.0, 1.0}, 2u),
    };
    auto req_for = [](uint64_t id) {
        RouteRequest req;
        req.request_id = id;
        req.query = {1.0, 0.0}; // strongly prefers e0
        req.demand = 1u;
        return req;
    };

    // FailClosed: any top-k overflow rejects whole route atomically.
    {
        RouterConfig cfg = base_config();
        cfg.overflow = OverflowPolicy::FailClosed;
        cfg.top_k = 2u;
        cfg.min_selected_experts = 1u;
        cfg.load_balance_weight = 0.0;
        cfg.specialization_weight = 0.0;
        ExpertRouter router(experts, cfg);
        RouteResult r1 = router.route(req_for(1u));
        CHECK(r1.status == RouterStatus::Ok);
        CHECK(r1.assignments.size() == 2u);
        CHECK(r1.dropped == 0u && r1.reassigned == 0u);
        CHECK(router.total_queued_units() == 2u);
        CHECK(router.pending_request_count() == 1u);

        RouteResult r2 = router.route(req_for(2u));
        CHECK(r2.status == RouterStatus::InsufficientCapacity);
        CHECK(r2.reason == "NODATA:insufficient-capacity");
        CHECK(r2.assignments.empty());
        CHECK(!r2.candidates.empty());
        CHECK(r2.candidates[0].capacity_blocked);
        CHECK(verify_route_digest(r2));
        CHECK(router.successful_routes() == 1u);
        CHECK(router.failed_routes() == 1u);
        CHECK(router.total_queued_units() == 2u);
        CHECK(router.pending_request_count() == 1u);
        for (const auto & st : router.expert_states()) {
            CHECK(st.assigned_total == 1u);
            CHECK(st.completed_units == 0u);
        }

        CHECK(router.complete(1u) == RouterStatus::Ok);
        CHECK(router.total_queued_units() == 0u);
        CHECK(router.complete(1u) == RouterStatus::UnknownRequest);
        CHECK(router.complete(0u) == RouterStatus::InvalidArgument);
        RouteResult r3 = router.route(req_for(2u));
        CHECK(r3.status == RouterStatus::Ok);
        CHECK(router.expert_states()[0].completed_units == 1u);
        CHECK(router.expert_states()[1].completed_units == 1u);
    }

    // Drop: overflowed top-k assignment is dropped; partial route succeeds.
    {
        RouterConfig cfg = base_config();
        cfg.overflow = OverflowPolicy::Drop;
        cfg.top_k = 2u;
        cfg.min_selected_experts = 1u;
        cfg.require_top_k = false;
        cfg.load_balance_weight = 0.0;
        cfg.specialization_weight = 0.0;
        ExpertRouter router(experts, cfg);
        RouteResult r1 = router.route(req_for(1u));
        CHECK(r1.status == RouterStatus::Ok);
        CHECK(r1.assignments.size() == 2u);

        RouteResult r2 = router.route(req_for(2u)); // e0 full, e1 has room
        CHECK(r2.status == RouterStatus::Ok);
        CHECK(r2.assignments.size() == 1u);
        CHECK(r2.assignments[0].expert_id == "e1");
        CHECK(r2.dropped == 1u);
        CHECK(r2.reassigned == 0u);
        CHECK(r2.candidates[0].dropped);
        CHECK(r2.candidates[0].capacity_blocked);
        CHECK(near(weight_sum(r2), 1.0));
        CHECK(verify_route_digest(r2));
        auto states = router.expert_states();
        CHECK(states[0].dropped_total == 1u);
        CHECK(states[0].queued_units == 1u);
        CHECK(states[1].queued_units == 2u);
        CHECK(router.pending_request_count() == 2u);
        CHECK(router.total_queued_units() == 3u);

        // Duplicate pending id is rejected without mutation.
        RouteResult dup = router.route(req_for(2u));
        CHECK(dup.status == RouterStatus::DuplicateRequest);
        CHECK(dup.reason == "NODATA:duplicate-request");
        CHECK(router.total_queued_units() == 3u);

        // Now both full -> zero admitted below minimum -> typed fail-closed.
        RouteResult r3 = router.route(req_for(3u));
        CHECK(r3.status == RouterStatus::InsufficientCapacity);
        CHECK(r3.assignments.empty());
        CHECK(router.total_queued_units() == 3u);
        CHECK(router.successful_routes() == 2u);

        CHECK(router.complete(1u) == RouterStatus::Ok);
        CHECK(router.expert_states()[0].queued_units == 0u);
        CHECK(router.expert_states()[1].queued_units == 1u);
        CHECK(router.complete(2u) == RouterStatus::Ok);
        CHECK(router.total_queued_units() == 0u);
        CHECK(router.pending_request_count() == 0u);
    }

    // Drop with require_top_k=true fails when any top-k slot is missing.
    {
        RouterConfig cfg = base_config();
        cfg.overflow = OverflowPolicy::Drop;
        cfg.top_k = 2u;
        cfg.min_selected_experts = 1u;
        cfg.require_top_k = true;
        cfg.load_balance_weight = 0.0;
        cfg.specialization_weight = 0.0;
        ExpertRouter router(experts, cfg);
        CHECK(router.route(req_for(1u)).status == RouterStatus::Ok);
        RouteResult r2 = router.route(req_for(2u));
        CHECK(r2.status == RouterStatus::InsufficientCapacity);
        CHECK(r2.assignments.empty());
        CHECK(router.total_queued_units() == 2u);
        CHECK(router.expert_states()[0].dropped_total == 0u);
    }

    // Reassign: overflow substitutes next-ranked expert with capacity.
    {
        RouterConfig cfg = base_config();
        cfg.overflow = OverflowPolicy::Reassign;
        cfg.top_k = 1u;
        cfg.min_selected_experts = 1u;
        cfg.load_balance_weight = 0.0;
        cfg.specialization_weight = 0.0;
        ExpertRouter router(experts, cfg);
        RouteResult r1 = router.route(req_for(1u));
        CHECK(r1.status == RouterStatus::Ok);
        CHECK(r1.assignments[0].expert_id == "e0");
        CHECK(!r1.assignments[0].reassigned);

        RouteResult r2 = router.route(req_for(2u));
        CHECK(r2.status == RouterStatus::Ok);
        CHECK(r2.assignments.size() == 1u);
        CHECK(r2.assignments[0].expert_id == "e1");
        CHECK(r2.assignments[0].reassigned);
        CHECK(r2.assignments[0].gate_rank == 2u);
        CHECK(r2.reassigned == 1u);
        CHECK(r2.dropped == 0u);
        CHECK(r2.candidates[0].capacity_blocked);
        CHECK(!r2.candidates[0].selected);
        CHECK(r2.candidates[1].selected && r2.candidates[1].reassigned);
        CHECK(verify_route_digest(r2));
        CHECK(router.expert_states()[1].reassigned_total == 1u);

        RouteResult r3 = router.route(req_for(3u));
        CHECK(r3.status == RouterStatus::Ok);
        CHECK(r3.assignments[0].expert_id == "e1"); // fills second e1 unit
        RouteResult r4 = router.route(req_for(4u));
        CHECK(r4.status == RouterStatus::InsufficientCapacity);

        CHECK(router.complete(1u) == RouterStatus::Ok);
        RouteResult r5 = router.route(req_for(4u));
        CHECK(r5.status == RouterStatus::Ok);
        CHECK(r5.assignments[0].expert_id == "e0");
    }

    // Demand exceeding expert capacity is typed insufficient capacity.
    {
        std::vector<ExpertDescriptor> tiny = {
            make_expert("t0", {1.0, 0.0}, 3u),
        };
        RouterConfig cfg = base_config();
        cfg.overflow = OverflowPolicy::FailClosed;
        ExpertRouter router(tiny, cfg);
        RouteRequest req;
        req.request_id = 1u;
        req.query = {1.0, 0.0};
        req.demand = 4u;
        RouteResult r = router.route(req);
        CHECK(r.status == RouterStatus::InsufficientCapacity);
        CHECK(has_nodata(r.reason));
        req.demand = 2u;
        r = router.route(req);
        CHECK(r.status == RouterStatus::Ok);
        req.request_id = 2u;
        r = router.route(req); // only 1 unit remains < demand 2
        CHECK(r.status == RouterStatus::InsufficientCapacity);
        CHECK(router.total_queued_units() == 2u);
    }
}

void test_load_balance_no_starvation() {
    std::printf("[TEST] load_balance_no_starvation\n");
    // RoundRobin control cycles deterministically with top_k=1.
    {
        std::vector<ExpertDescriptor> experts;
        for (uint32_t i = 0u; i < 4u; ++i) {
            experts.push_back(make_expert("e" + std::to_string(i),
                                          one_hot(4u, i), 8u));
        }
        RouterConfig cfg = base_config();
        cfg.policy = Policy::RoundRobin;
        cfg.top_k = 1u;
        ExpertRouter router(experts, cfg);
        for (uint32_t i = 0u; i < 16u; ++i) {
            RouteRequest req;
            req.request_id = i + 1u;
            req.query = one_hot(4u, (i * 3u) % 4u); // query is ignored by control
            RouteResult r = router.route(req);
            CHECK(r.status == RouterStatus::Ok);
            CHECK(r.assignments.size() == 1u);
            const std::string expected = "e" + std::to_string(i % 4u);
            CHECK(r.assignments[0].expert_id == expected);
            CHECK(!r.query_influenced);
            CHECK(router.complete(req.request_id) == RouterStatus::Ok);
        }
        const auto states = router.expert_states();
        for (const auto & st : states) {
            CHECK(st.assigned_total == 4u);
            CHECK(st.queued_units == 0u);
            CHECK(std::isfinite(st.affinity_ema));
        }
    }

    // Specialized + load balancing + Reassign spreads hot-expert traffic.
    {
        std::vector<ExpertDescriptor> experts;
        for (uint32_t i = 0u; i < 4u; ++i) {
            experts.push_back(make_expert("e" + std::to_string(i),
                                          {1.0, 0.0}, 1u));
        }
        RouterConfig cfg = base_config();
        cfg.policy = Policy::Specialized;
        cfg.overflow = OverflowPolicy::Reassign;
        cfg.top_k = 1u;
        cfg.min_selected_experts = 1u;
        cfg.load_balance_weight = 1.0;
        cfg.specialization_weight = 0.0;
        cfg.gate_weight = 1.0;
        ExpertRouter router(experts, cfg);
        std::vector<std::string> picked;
        for (uint32_t i = 0u; i < 4u; ++i) {
            RouteRequest req;
            req.request_id = i + 1u;
            req.query = {1.0, 0.0}; // every query prefers the same direction
            RouteResult r = router.route(req);
            CHECK(r.status == RouterStatus::Ok);
            CHECK(r.assignments.size() == 1u);
            picked.push_back(r.assignments[0].expert_id);
        }
        std::sort(picked.begin(), picked.end());
        picked.erase(std::unique(picked.begin(), picked.end()), picked.end());
        CHECK(picked.size() == 4u); // all four experts used, none starved
        const auto states = router.expert_states();
        for (const auto & st : states) {
            CHECK(st.assigned_total == 1u);
            CHECK(st.queued_units == 1u);
        }
        RouteRequest full;
        full.request_id = 99u;
        full.query = {1.0, 0.0};
        RouteResult refused = router.route(full);
        CHECK(refused.status == RouterStatus::InsufficientCapacity);

        // Release the first request's reservation; that expert becomes eligible.
        CHECK(router.complete(1u) == RouterStatus::Ok);
        RouteResult again = router.route(full);
        CHECK(again.status == RouterStatus::Ok);
        CHECK(again.assignments.size() == 1u);
        CHECK(again.assignments[0].expert_id == "e0");
        CHECK(router.expert_states()[0].queued_units == 1u);
    }
}

void test_determinism_and_tamper() {
    std::printf("[TEST] determinism_and_tamper\n");
    std::vector<ExpertDescriptor> experts = {
        make_expert("e0", {1.0, 0.0, 0.0}, 4u, 1.0, 0u),
        make_expert("e1", {0.0, 1.0, 0.0}, 4u, 2.0, 1u),
        make_expert("e2", {0.5, 0.5, 0.0}, 4u, 0.5, 2u),
    };
    RouterConfig cfg = base_config();
    cfg.top_k = 2u;
    cfg.min_selected_experts = 1u;
    cfg.overflow = OverflowPolicy::Reassign;
    cfg.load_balance_weight = 0.25;
    cfg.cost_weight = 0.05;
    cfg.specialization_weight = 0.5;

    auto run_sequence = [&](ExpertRouter & router) {
        std::vector<std::string> out;
        for (uint32_t i = 0u; i < 6u; ++i) {
            RouteRequest req;
            req.request_id = i + 1u;
            req.query = {1.0, 0.25 * static_cast<double>(i % 3u),
                         0.1 * static_cast<double>(i)};
            RouteResult r = router.route(req);
            CHECK(r.status == RouterStatus::Ok);
            CHECK(verify_route_digest(r));
            out.push_back(r.receipt_digest);
            if (!r.assignments.empty()) {
                CHECK(router.observe_outcome(r.assignments[0].expert_id,
                                             (i % 2u == 0u) ? 1.0 : 0.25) ==
                      RouterStatus::Ok);
            }
            if (i % 2u == 0u) {
                CHECK(router.complete(req.request_id) == RouterStatus::Ok);
            }
        }
        return out;
    };

    ExpertRouter r1(experts, cfg);
    ExpertRouter r2(experts, cfg);
    const auto d1 = run_sequence(r1);
    const auto d2 = run_sequence(r2);
    CHECK(d1 == d2);
    CHECK(r1.successful_routes() == r2.successful_routes());
    for (const auto & d : d1) CHECK(d.size() == 64u);

    // Recompute is stable and verification accepts the genuine receipt.
    RouteRequest req;
    req.request_id = 101u;
    req.query = {0.9, 0.2, 0.1};
    RouteResult good = r1.route(req);
    CHECK(good.status == RouterStatus::Ok);
    CHECK(verify_route_digest(good));
    CHECK(compute_route_digest(good) == good.receipt_digest);
    CHECK(compute_config_digest(cfg) == good.config_sha256);
    CHECK(compute_experts_digest(experts) == good.experts_sha256);
    // Sha256 sanity ("abc" FIPS 180-4 test vector).
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    // Single-field tampering invalidates the receipt.
    {
        auto t = good;
        t.receipt_digest[0] = (t.receipt_digest[0] == '0') ? '1' : '0';
        CHECK(!verify_route_digest(t));
    }
    {
        auto t = good;
        t.receipt_digest.resize(32u);
        CHECK(!verify_route_digest(t));
    }
    {
        auto t = good;
        t.assignments[0].weight += 0.01;
        CHECK(!verify_route_digest(t));
    }
    {
        auto t = good;
        t.assignments[0].expert_id = "tampered";
        CHECK(!verify_route_digest(t));
    }
    {
        auto t = good;
        t.assignments[0].queue_after += 1u;
        CHECK(!verify_route_digest(t));
    }
    {
        auto t = good;
        t.candidates[0].base_gate += 1e-9;
        CHECK(!verify_route_digest(t));
    }
    {
        auto t = good;
        t.candidates[0].selected = !t.candidates[0].selected;
        CHECK(!verify_route_digest(t));
    }
    {
        auto t = good;
        t.request_id += 1u;
        CHECK(!verify_route_digest(t));
    }
    {
        auto t = good;
        t.dropped += 1u;
        CHECK(!verify_route_digest(t));
    }
    {
        auto t = good;
        t.reassigned += 1u;
        CHECK(!verify_route_digest(t));
    }
    {
        auto t = good;
        t.policy = Policy::Uniform;
        CHECK(!verify_route_digest(t));
    }
    {
        auto t = good;
        t.status = RouterStatus::InvalidConfig;
        CHECK(!verify_route_digest(t));
    }
    {
        auto t = good;
        t.reason = "tampered";
        CHECK(!verify_route_digest(t));
    }
    {
        auto t = good;
        t.execution_class = "quantum";
        CHECK(!verify_route_digest(t));
    }
    {
        auto t = good;
        t.input_sha256 = std::string(64u, '0');
        CHECK(!verify_route_digest(t));
    }
    {
        auto t = good;
        t.config_sha256 = std::string(64u, '0');
        CHECK(!verify_route_digest(t));
    }
    {
        auto t = good;
        t.experts_sha256 = std::string(64u, '0');
        CHECK(!verify_route_digest(t));
    }

    // Query / config / expert changes move the digest.
    RouteRequest q2 = req;
    q2.request_id = 102u;
    q2.query = {0.8, 0.3, 0.1};
    RouteResult diff_query = r1.route(q2);
    CHECK(diff_query.status == RouterStatus::Ok);
    CHECK(diff_query.input_sha256 != good.input_sha256);
    CHECK(diff_query.receipt_digest != good.receipt_digest);

    RouterConfig cfg2 = cfg;
    cfg2.temperature = 0.5;
    CHECK(compute_config_digest(cfg2) != compute_config_digest(cfg));
    std::vector<ExpertDescriptor> experts2 = experts;
    experts2[0].cost = 1.5;
    CHECK(compute_experts_digest(experts2) != compute_experts_digest(experts));

    // Failure receipts are also deterministically verifiable and tamper-evident.
    RouteRequest bad;
    bad.request_id = 500u;
    bad.query = {0.0, 0.0, 0.0};
    RouteResult refused = r1.route(bad);
    CHECK(refused.status == RouterStatus::ZeroNormInput);
    CHECK(verify_route_digest(refused));
    CHECK(compute_route_digest(refused) == refused.receipt_digest);
    auto tampered_refusal = refused;
    tampered_refusal.status = RouterStatus::Ok;
    CHECK(!verify_route_digest(tampered_refusal));
}

void test_small_perf_synthetic() {
    std::printf("[TEST] small_perf_synthetic\n");
    const uint32_t kDim = 32u;
    const uint32_t kExperts = 8u;
    std::vector<ExpertDescriptor> experts;
    for (uint32_t e = 0u; e < kExperts; ++e) {
        std::vector<double> key(kDim, 0.0);
        for (uint32_t j = 0u; j < kDim; ++j) {
            const uint32_t idx = (j + e * 3u) % kDim;
            key[j] = (idx < 4u) ? 1.0 : 0.01 * static_cast<double>((e + j) % 5u);
        }
        key[e % kDim] += 2.0; // deterministic distinct prototype
        experts.push_back(make_expert("e" + std::to_string(e), key, 1024u));
    }
    RouterConfig cfg = base_config();
    cfg.top_k = 2u;
    cfg.min_selected_experts = 1u;
    cfg.overflow = OverflowPolicy::FailClosed;
    cfg.load_balance_weight = 0.1;
    cfg.specialization_weight = 0.5;
    ExpertRouter router(experts, cfg);

    const uint32_t kN = 2000u;
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t ok = 0u;
    for (uint32_t i = 0u; i < kN; ++i) {
        RouteRequest req;
        req.request_id = i + 1u;
        req.query.resize(kDim);
        for (uint32_t j = 0u; j < kDim; ++j) {
            req.query[j] = (j == (i % kDim))
                               ? 1.0
                               : 0.01 * static_cast<double>((i + j) % 7u);
        }
        RouteResult r = router.route(req);
        if (r.status == RouterStatus::Ok &&
            r.assignments.size() == 2u &&
            near(weight_sum(r), 1.0, 1e-9) &&
            all_finite(r) &&
            verify_route_digest(r)) {
            ++ok;
        }
        CHECK(router.complete(req.request_id) == RouterStatus::Ok);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_s =
        std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0).count();
    CHECK(ok == kN);
    CHECK(router.successful_routes() == kN);
    CHECK(router.failed_routes() == 0u);
    CHECK(router.total_queued_units() == 0u);
    CHECK(router.pending_request_count() == 0u);
    CHECK(elapsed_s < 5.0); // generous sanity bound; synthetic, not a benchmark
    std::printf("  [synthetic perf] %u routes in %.3f ms (%.1f us/route); "
                "label=SYNTHETIC-SANITY-NOT-BENCHMARK\n",
                kN, elapsed_s * 1000.0, (elapsed_s * 1e6) / static_cast<double>(kN));
}

} // namespace

int main() {
    test_validation_and_degenerate_guards();
    test_gate_routing_and_controls();
    test_feedback_specialization_history();
    test_capacity_queue_and_overflow();
    test_load_balance_no_starvation();
    test_determinism_and_tamper();
    test_small_perf_synthetic();

    std::printf("test_expert_router: %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
