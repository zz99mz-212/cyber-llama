// P2-MR3 unit tests/cutwires: EndpointSetDp gate, budget-pruned search,
// clean-path scoring, provenance-conflict gate, temporal as-of, same-gate
// random-path/edge policies, hints exactness. Deterministic classical CPU.

#include "cyber_llama/context_selector.hpp"
#include "cyber_llama/memory_chain_router.hpp"

#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

namespace {
using namespace cyber_llama::memory_chain;

struct Runner {
    int passed = 0, failed = 0;
    void check(bool cond, const char * expr, const char * file, int line) {
        if (cond) ++passed;
        else { ++failed; std::fprintf(stderr, "  [FAIL] %s:%d: %s\n", file, line, expr); }
    }
};
Runner g;
#define CHECK(expr) g.check((expr), #expr, __FILE__, __LINE__)

Record rec(const std::string & id, const std::string & text, uint64_t ts = 100,
           double importance = 0.5) {
    Record r;
    r.id = id; r.text = text;
    r.tokens = cyber_llama::context_selector::estimate_tokens(text, 4);
    r.embedding = features_from_tokens(tokenize(text));
    r.timestamp = ts; r.importance = importance;
    return r;
}

Config base_config(uint32_t hops, GraphCandidateMode mode = GraphCandidateMode::BfsRelation) {
    Config c;
    c.max_hops = hops;
    c.verify_chain = true;
    c.use_structural_selection = true;
    c.use_chain_connectivity = true;
    c.frontier_focus = true;
    c.stale_policy = StalePolicy::ExcludeSuperseded;
    c.graph_candidates = mode;
    c.graph_gate = GraphGateMode::EndpointSetDp;
    c.second_verifier = true;
    c.graph_filter_relation = true;
    c.graph_infer_relation = true;
    c.graph_seed_resolution = true;
    c.graph_abstain_with_hint = true;
    c.graph_beam_width = 8;
    c.graph_max_paths = 128;
    c.graph_gate_max_paths = 128;
    c.graph_display_path_bonus = 0.25;
    c.graph_conflict_gate = true;
    c.graph_clean_path = true;
    c.graph_conflict_penalty = 2.0;
    c.graph_budget_prune = true;
    c.graph_honor_as_of = true;
    c.selector.relevance_weight = 1.0;
    c.selector.coverage_weight = 2.0;
    c.selector.importance_weight = 0.05;
    c.selector.freshness_weight = 0.0;
    c.selector.redundancy_penalty = 0.5;
    c.selector.near_dup_threshold = 0.95;
    return c;
}

Query make_query(const std::string & seed, const std::string & question,
                 uint32_t hops, uint64_t budget, uint32_t items) {
    Query q;
    q.id = "q"; q.seed_entity = seed; q.question = question;
    q.embedding = features_from_weighted({{seed, 2.0}, {"includes", 1.0}});
    q.hops = hops; q.token_budget = budget; q.item_budget = items;
    return q;
}

std::string prov_line(int n) {
    return " . include line " + std::to_string(n) +
           " of include/cyber/x" + std::to_string(n) + ".hpp provenance sha256 aa";
}

std::vector<Record> dense_unique_fixture(int W) {
    std::vector<Record> v;
    int ln = 1;
    for (int i = 0; i < W; ++i)
        v.push_back(rec("s->a" + std::to_string(i),
                        "FACT s includes a" + std::to_string(i) + prov_line(ln++)));
    for (int i = 0; i < W; ++i)
        for (int j = 0; j < W; ++j)
            v.push_back(rec("a" + std::to_string(i) + "->b" + std::to_string(j),
                            "FACT a" + std::to_string(i) + " includes b" +
                                std::to_string(j) + prov_line(ln++)));
    for (int j = 0; j < W; ++j)
        v.push_back(rec("b" + std::to_string(j) + "->e",
                        "FACT b" + std::to_string(j) + " includes e" + prov_line(ln++)));
    return v;
}

std::vector<Record> dense_ambiguous_fixture(int W) {
    std::vector<Record> v;
    int ln = 1;
    for (int i = 0; i < W; ++i)
        v.push_back(rec("s->a" + std::to_string(i),
                        "FACT s includes a" + std::to_string(i) + prov_line(ln++)));
    for (int i = 0; i < W; ++i)
        for (int j = 0; j < W; ++j)
            v.push_back(rec("a" + std::to_string(i) + "->b" + std::to_string(j),
                            "FACT a" + std::to_string(i) + " includes b" +
                                std::to_string(j) + prov_line(ln++)));
    for (int j = 0; j < W; ++j) {
        v.push_back(rec("b" + std::to_string(j) + "->e1",
                        "FACT b" + std::to_string(j) + " includes e1" + prov_line(ln++)));
        v.push_back(rec("b" + std::to_string(j) + "->e2",
                        "FACT b" + std::to_string(j) + " includes e2" + prov_line(ln++)));
    }
    return v;
}

void test_dp_unique_dense_and_enum_cutwire() {
    auto recs = dense_unique_fixture(4);
    const Query q = make_query(
        "s",
        "Starting from file include/cyber/s.hpp (s), follow the includes relation for 3 hops.",
        3, 2000, 5);
    Config dp = base_config(3);
    dp.graph_max_paths = 4;
    dp.graph_gate_max_paths = 4;
    dp.graph_budget_prune = false;
    const RouteResult r = route(recs, q, dp);
    CHECK(r.endpoint_dp_used);
    CHECK(r.endpoint_dp_exact);
    CHECK(r.ok);
    CHECK(r.answer == "e");
    CHECK(r.endpoints == 1);
    CHECK(!r.path_claim_conflict);
    CHECK(r.frontier_complete);
    // Cutwire: old bounded enumeration gate with tiny cap must truncate.
    Config en = dp;
    en.graph_gate = GraphGateMode::EndpointAmbiguity;
    const RouteResult er = route(recs, q, en);
    CHECK(!er.ok);
    CHECK(er.status == "NODATA:incomplete-graph-search");
    CHECK(!er.frontier_complete);
    // Reuse bug guard: budget-pruned BFS still enumerates exact endpoint DP.
    Config pr = dp;
    pr.graph_budget_prune = true;
    const RouteResult prr = route(recs, q, pr);
    CHECK(prr.ok && prr.answer == "e");
}

void test_dp_ambiguous_hints_and_enum_cutwire() {
    auto recs = dense_ambiguous_fixture(3);
    const Query q = make_query(
        "s",
        "Starting from file include/cyber/s.hpp (s), follow the includes relation for 3 hops.",
        3, 3000, 5);
    Config dp = base_config(3);
    dp.graph_max_paths = 4;
    dp.graph_gate_max_paths = 4;
    dp.graph_budget_prune = false;
    const RouteResult r = route(recs, q, dp);
    CHECK(r.endpoint_dp_used);
    CHECK(r.endpoint_dp_exact);
    CHECK(!r.ok);
    CHECK(r.status == "NODATA:ambiguous-chain");
    CHECK(r.endpoints == 2);
    CHECK(r.abstain_hints.size() == 2);
    CHECK(r.abstain_hints[0] == "e1" && r.abstain_hints[1] == "e2");
    CHECK(r.frontier_complete);
    Config en = dp;
    en.graph_gate = GraphGateMode::EndpointAmbiguity;
    const RouteResult er = route(recs, q, en);
    CHECK(!er.ok);
    CHECK(er.status == "NODATA:incomplete-graph-search");
    CHECK(er.abstain_hints.empty());
}

void test_budget_prune_dense_budget() {
    auto recs = dense_unique_fixture(4);
    // Make alternative first hop expensive; only s->a0 route fits tight budget.
    // Add padding tokens to records s->a1.. and a0->b1.. by appending words.
    for (auto & r : recs) {
        if (r.id == "s->a1" || r.id == "s->a2" || r.id == "s->a3" ||
            r.id == "a0->b1" || r.id == "a0->b2" || r.id == "a0->b3") {
            r.text += " padding padding padding padding padding padding padding padding";
            r.tokens = cyber_llama::context_selector::estimate_tokens(r.text, 4);
        }
    }
    uint64_t cheap = 0;
    for (const auto & r : recs)
        if (r.id == "s->a0" || r.id == "a0->b0" || r.id == "b0->e") cheap += r.tokens;
    const Query q = make_query(
        "s",
        "Starting from file include/cyber/s.hpp (s), follow the includes relation for 3 hops.",
        3, cheap, 5);
    Config cfg = base_config(3);
    cfg.graph_max_paths = 8;
    cfg.graph_gate_max_paths = 8;
    cfg.graph_budget_prune = true;
    const RouteResult r = route(recs, q, cfg);
    CHECK(r.ok);
    CHECK(r.answer == "e");
    CHECK(r.tokens <= cheap);
    CHECK(r.selected_ids.size() == 3);
    // Chosen path must be the cheap prefix (a0/b0), not an expensive branch.
    auto has = [&](const std::string & s) {
        for (const auto & id : r.selected_ids) if (id.find(s) != std::string::npos) return true;
        return false;
    };
    CHECK(has("a0"));
    // Deterministic repeat.
    const RouteResult r2 = route(recs, q, cfg);
    CHECK(r2.receipt_sha256 == r.receipt_sha256);
    CHECK(r2.selected_ids == r.selected_ids);
}

std::vector<Record> poison_fixture() {
    std::vector<Record> v;
    const std::string filler =
        " architecture history paragraph module registry schema protocol "
        "boundary scheduler teardown manifest inventory telemetry snapshot "
        "compatibility documentation commentary revision baseline overview "
        "distinction annotation explanation configuration observation";
    v.push_back(rec("clean1", "FACT s includes mid . include line 1 of include/cyber/s.hpp provenance sha256 cc" + filler));
    v.push_back(rec("clean2", "FACT mid includes e . include line 2 of include/cyber/s.hpp provenance sha256 cc" + filler));
    // Poisoned path lexically boosted (short query-focused text) but
    // internally claims many objects for (s, includes).
    v.push_back(rec("poison1",
                    "FACT s includes p1 . FACT s includes p2 . FACT s includes p3 . "
                    "FACT s includes p4 . FACT s includes p5 . FACT s includes p6 . "
                    "s includes s includes includes s s s p1 p2 p3 p4 p5 p6 "
                    "include line 3 of include/cyber/poison.hpp provenance sha256 pp"));
    v.push_back(rec("poison2",
                    "FACT p1 includes e . FACT p2 includes e . FACT p3 includes e . "
                    "FACT p4 includes e . FACT p5 includes e . FACT p6 includes e . "
                    "include line 4 of include/cyber/poison.hpp provenance sha256 pp"));
    return v;
}

void test_clean_path_scoring_and_poison_cutwire() {
    auto recs = poison_fixture();
    const Query q = make_query(
        "s",
        "Starting from file include/cyber/s.hpp (s), follow the includes relation for 2 hops.",
        2, 1000, 4);
    Config clean = base_config(2);
    const RouteResult r = route(recs, q, clean);
    CHECK(r.ok);
    CHECK(r.answer == "e");
    CHECK(r.selected_ids.size() == 2);
    CHECK(r.selected_ids[0] == "clean1" && r.selected_ids[1] == "clean2");
    // Cutwire: without clean scoring the boosted poisoned path is chosen and
    // the conflict gate / second verifier abstains.
    Config noclean = clean;
    noclean.graph_clean_path = false;
    const RouteResult nr = route(recs, q, noclean);
    CHECK(!nr.ok);
    CHECK(nr.status == "NODATA:conflicting-evidence" ||
          nr.status == "NODATA:cross-evidence-conflict");
    // Without conflict gate but clean scoring still chooses clean path.
    Config nocg = clean;
    nocg.graph_conflict_gate = false;
    const RouteResult ncr = route(recs, q, nocg);
    CHECK(ncr.ok && ncr.answer == "e");
    // Without clean scoring and without conflict gate/second verifier, the
    // poisoned path can answer (verifier_chain ignores unrelated extra
    // conflict claims; both poisoned edges still converge to e).
    Config bare = noclean;
    bare.graph_conflict_gate = false;
    bare.second_verifier = false;
    const RouteResult br = route(recs, q, bare);
    CHECK(br.ok);
    CHECK(br.selected_ids[0] == "poison1");
}

void test_provenance_conflict_gate_cutwire() {
    std::vector<Record> recs;
    const char * prov = "include line 9 of include/cyber/conflict.hpp provenance sha256 ab";
    recs.push_back(rec("main", std::string("FACT s includes mid . ") + prov));
    recs.push_back(rec("decoy", std::string("FACT s includes dead . ") + prov));
    recs.push_back(rec("mid->e", "FACT mid includes e . include line 10 of include/cyber/conflict.hpp provenance sha256 ab"));
    const Query q = make_query(
        "s",
        "Starting from file include/cyber/conflict.hpp (s), follow the includes relation for 2 hops.",
        2, 1000, 4);
    Config gate = base_config(2);
    const RouteResult r = route(recs, q, gate);
    CHECK(!r.ok);
    CHECK(r.status == "NODATA:conflicting-evidence");
    CHECK(r.path_claim_conflict);
    CHECK(r.gate_reason == "path-claim-conflict");
    CHECK(r.abstain_hints.size() == 1 && r.abstain_hints[0] == "e");
    // Cutwire: without conflict gate, second verifier only inspects selected
    // clean evidence and answers uniquely (unsafe on provenance conflict).
    Config nog = gate;
    nog.graph_conflict_gate = false;
    const RouteResult nr = route(recs, q, nog);
    CHECK(nr.ok);
    CHECK(nr.answer == "e");
    CHECK(nr.second_verifier_ok);
    CHECK(!nr.path_claim_conflict);
    // Even with second verifier disabled, conflict gate still catches it.
    Config nosec = gate;
    nosec.second_verifier = false;
    const RouteResult ns = route(recs, q, nosec);
    CHECK(!ns.ok);
    CHECK(ns.path_claim_conflict);
}

void test_temporal_as_of_rollback() {
    std::vector<Record> recs;
    recs.push_back(rec("lc_old", "FACT f last_change old . commit old touched include/cyber/f.hpp date 100", 100));
    recs.push_back(rec("lc_new", "FACT f last_change new . commit new touched include/cyber/f.hpp date 200", 200));
    recs.push_back(rec("p_old", "FACT old parent oldp . commit old date 100", 100));
    recs.push_back(rec("p_new", "FACT new parent newp . commit new date 200", 200));
    Query q;
    q.id = "asof"; q.seed_entity = "f";
    q.question = "As of timestamp 150, starting from file include/cyber/f.hpp (f), follow the "
                 "last_change relation to the commit and then the parent relation for 1 more "
                 "hop (2 hops total). Which commit hash is reached?";
    q.embedding = features_from_weighted({{"f", 2.0}, {"last_change", 1.0}, {"parent", 1.0}});
    q.hops = 2; q.token_budget = 2000; q.item_budget = 4; q.as_of = 150;
    Config cfg = base_config(2);
    const RouteResult r = route(recs, q, cfg);
    CHECK(r.ok);
    CHECK(r.answer == "oldp");
    // Current state answer differs.
    Query cur = q; cur.as_of = 0;
    const RouteResult cr = route(recs, cur, cfg);
    CHECK(cr.ok && cr.answer == "newp");
    // NoTemporal ablation ignores as_of -> answers current state (wrong).
    Config nt = cfg; nt.graph_honor_as_of = false;
    const RouteResult nr = route(recs, q, nt);
    CHECK(nr.ok && nr.answer == "newp");
    // Parse as-of from question when Query.as_of is 0.
    Config parse = cfg; parse.graph_parse_as_of = true;
    Query qp = q; qp.as_of = 0;
    const RouteResult pr = route(recs, qp, parse);
    CHECK(pr.ok && pr.answer == "oldp");
}

void test_same_gate_random_policies() {
    auto u = dense_unique_fixture(3);
    const Query q = make_query(
        "s",
        "Starting from file include/cyber/s.hpp (s), follow the includes relation for 3 hops.",
        3, 2000, 5);
    for (GraphCandidateMode m : {GraphCandidateMode::RandomPathRelation,
                                 GraphCandidateMode::RandomEdgeRelation}) {
        Config c = base_config(3, m);
        c.graph_clean_path = false;
        c.graph_conflict_penalty = 0.0;
        const RouteResult a = route(u, q, c);
        const RouteResult b = route(u, q, c);
        CHECK(a.ok && a.answer == "e");
        CHECK(a.receipt_sha256 == b.receipt_sha256);
        CHECK(a.selected_ids == b.selected_ids);
        CHECK(a.endpoint_dp_used && a.endpoint_dp_exact);
    }
    auto amb = dense_ambiguous_fixture(3);
    const Query qa = make_query(
        "s",
        "Starting from file include/cyber/s.hpp (s), follow the includes relation for 3 hops.",
        3, 3000, 5);
    Config rc = base_config(3, GraphCandidateMode::RandomPathRelation);
    rc.graph_clean_path = false;
    const RouteResult r = route(amb, qa, rc);
    CHECK(!r.ok);
    CHECK(r.status == "NODATA:ambiguous-chain");
    CHECK(r.abstain_hints.size() == 2);
}

} // namespace

int main() {
    test_dp_unique_dense_and_enum_cutwire();
    test_dp_ambiguous_hints_and_enum_cutwire();
    test_budget_prune_dense_budget();
    test_clean_path_scoring_and_poison_cutwire();
    test_provenance_conflict_gate_cutwire();
    test_temporal_as_of_rollback();
    test_same_gate_random_policies();
    std::printf("test_memory_chain_router_mr3: %d passed, %d failed\n", g.passed, g.failed);
    return g.failed == 0 ? 0 : 1;
}
