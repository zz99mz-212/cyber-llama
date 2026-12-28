// P2-MR2 unit tests/cutwires for relation-aware graph search, query
// decomposition, seed resolution, ambiguity gate, second verifier, soft margin.
// Classical CPU only; synthetic-shaped real-slug fixtures.

#include "cyber_llama/context_selector.hpp"
#include "cyber_llama/memory_chain_router.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::memory_chain;

struct Runner {
    int passed = 0;
    int failed = 0;
    void check(bool cond, const char * expr, const char * file, int line) {
        if (cond) ++passed;
        else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s\n", file, line, expr);
        }
    }
};
Runner g;
#define CHECK(expr) g.check((expr), #expr, __FILE__, __LINE__)

Record rec(const std::string & id, const std::string & text, uint64_t ts = 100,
           double importance = 0.5, bool quarantine = false) {
    Record r;
    r.id = id;
    r.text = text;
    r.tokens = cyber_llama::context_selector::estimate_tokens(text, 4);
    r.embedding = features_from_tokens(tokenize(text));
    r.timestamp = ts;
    r.importance = importance;
    r.quarantine = quarantine;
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
    c.graph_gate = GraphGateMode::EndpointAmbiguity;
    c.second_verifier = true;
    c.graph_filter_relation = true;
    c.graph_infer_relation = true;
    c.graph_seed_resolution = true;
    c.graph_abstain_with_hint = true;
    c.graph_beam_width = 8;
    c.graph_max_paths = 1024;
    c.graph_gate_max_paths = 4096;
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
    q.id = "q";
    q.seed_entity = seed;
    q.question = question;
    q.embedding = features_from_weighted({{seed, 2.0}, {"includes", 1.0}});
    q.hops = hops;
    q.token_budget = budget;
    q.item_budget = items;
    return q;
}

std::vector<Record> dense_converging_fixture() {
    // Seed has multiple outgoing edges; dead branches exist; incoming decoys
    // are numerous and lexically identical-ish. Unique depth-2 endpoint = z.
    std::vector<Record> v;
    v.push_back(rec("e0", "FACT include_cyber_root_hpp includes include_cyber_a_hpp . "
                          "include line 1 of include/cyber/root.hpp provenance sha256 aa", 100));
    v.push_back(rec("e1", "FACT include_cyber_root_hpp includes include_cyber_dead_hpp . "
                          "include line 2 of include/cyber/root.hpp provenance sha256 ab", 100));
    v.push_back(rec("e2", "FACT include_cyber_a_hpp includes include_cyber_z_hpp . "
                          "include line 3 of include/cyber/a.hpp provenance sha256 ac", 100));
    for (int i = 0; i < 8; ++i) {
        v.push_back(rec("in" + std::to_string(i),
                        "FACT include_cyber_other" + std::to_string(i) +
                            "_hpp includes include_cyber_root_hpp . include line 9 of "
                            "include/cyber/other.hpp provenance sha256 in" + std::to_string(i), 100));
    }
    v.push_back(rec("prose", "A prose paragraph about architecture and modules with no facts.", 5, 0.2));
    return v;
}

std::vector<Record> ambiguous_fixture() {
    std::vector<Record> v;
    v.push_back(rec("a0", "FACT include_cyber_root_hpp includes include_cyber_left_hpp . "
                          "include line 1 of include/cyber/root.hpp provenance sha256 a0", 100));
    v.push_back(rec("a1", "FACT include_cyber_root_hpp includes include_cyber_right_hpp . "
                          "include line 2 of include/cyber/root.hpp provenance sha256 a1", 100));
    v.push_back(rec("b0", "FACT include_cyber_left_hpp includes include_cyber_end1_hpp . "
                          "include line 3 of include/cyber/left.hpp provenance sha256 b0", 100));
    v.push_back(rec("b1", "FACT include_cyber_right_hpp includes include_cyber_end2_hpp . "
                          "include line 4 of include/cyber/right.hpp provenance sha256 b1", 100));
    return v;
}

std::vector<Record> stale_chain_fixture() {
    std::vector<Record> v;
    v.push_back(rec("cur", "FACT include_cyber_file_hpp last_change commitnew . commit commitnew "
                           "touched include/cyber/file.hpp at 200 provenance git log", 200));
    v.push_back(rec("old", "FACT include_cyber_file_hpp last_change commitold . commit commitold "
                           "touched include/cyber/file.hpp at 100 provenance git log", 100));
    v.push_back(rec("pnew", "FACT commitnew parent parentnew . subject new date 200 provenance git", 200));
    v.push_back(rec("pold", "FACT commitold parent parentold . subject old date 100 provenance git", 100));
    return v;
}

void test_relation_decomposition() {
    const std::vector<std::string> known = {"includes", "last_change", "parent"};
    auto a = infer_relation_sequence(
        "follow the includes relation for 2 hops in the current repository", known, 2);
    CHECK(a.size() == 2 && a[0] == "includes" && a[1] == "includes");
    auto b = infer_relation_sequence(
        "follow the current last_change relation to the commit and then its parent relation for 2 hops",
        known, 2);
    CHECK(b.size() == 2 && b[0] == "last_change" && b[1] == "parent");
    auto c = infer_relation_sequence(
        "follow the current last_change relation to the commit and then the parent relation for 2 more hops (3 hops total)",
        known, 3);
    CHECK(c.size() == 3 && c[0] == "last_change" && c[1] == "parent" && c[2] == "parent");
    auto d = infer_relation_sequence("Starting from commit abc, follow the parent relation for 3 hops.", known, 3);
    CHECK(d.size() == 3 && d[0] == "parent" && d[2] == "parent");
    auto e = infer_relation_sequence("no relation vocabulary words in this sentence", known, 2);
    CHECK(e.empty());
}

void test_second_verifier_and_conflict() {
    const auto clean = dense_converging_fixture();
    ChainVerdict v2 = verify_chain_second(clean, {"e0", "e2"}, "include_cyber_root_hpp", 2);
    CHECK(v2.unique);
    CHECK(v2.answer == "include_cyber_z_hpp");
    CHECK(v2.reason == "OK");
    // Conflict: selected evidence has two claims for same (subject,relation)
    // with different objects, even though only one reaches exact depth-2.
    const auto amb = ambiguous_fixture();
    ChainVerdict vconf = verify_chain_second(amb, {"a0", "a1", "b0"}, "include_cyber_root_hpp", 2);
    CHECK(!vconf.unique);
    CHECK(vconf.reason == "NODATA:conflicting-evidence");
    // First verifier sees a unique depth-2 endpoint (a1->b1 absent), showing
    // second verifier conflict check is a genuine independent cutwire.
    ChainVerdict v1 = verify_chain(amb, {"a0", "a1", "b0"}, "include_cyber_root_hpp", 2);
    CHECK(v1.unique);
    CHECK(v1.answer == "include_cyber_end1_hpp");
    // Ambiguous evidence for second verifier too.
    ChainVerdict vamb = verify_chain_second(amb, {"a0", "a1", "b0", "b1"},
                                            "include_cyber_root_hpp", 2);
    CHECK(!vamb.unique);
    CHECK(vamb.reason == "NODATA:conflicting-evidence");
    // Quarantined records ignored by second verifier.
    auto q = clean;
    q[0].quarantine = true;
    ChainVerdict vq = verify_chain_second(q, {"e0", "e2"}, "include_cyber_root_hpp", 2);
    CHECK(!vq.unique);
    CHECK(vq.reason == "NODATA:chain-unverified");
}

void test_bfs_graph_wins_dense_converging() {
    const auto recs = dense_converging_fixture();
    const Query q = make_query(
        "include_cyber_root_hpp",
        "Starting from file include/cyber/root.hpp (include_cyber_root_hpp), follow the includes "
        "relation for 2 hops in the current repository. Which file is reached?",
        2, 400, 4);
    Config cfg = base_config(2);
    const RouteResult r = route(recs, q, cfg);
    CHECK(r.graph_used);
    CHECK(r.resolved_seed == "include_cyber_root_hpp");
    CHECK(r.relation_sequence == "includes>includes");
    CHECK(r.ok);
    CHECK(r.answer == "include_cyber_z_hpp");
    CHECK(r.second_verifier_ok);
    CHECK(r.endpoints == 1);
    CHECK(r.confidence >= 0.99);
    CHECK(r.tokens <= q.token_budget);
    CHECK(r.selected_ids.size() == 2);
    const RouteResult r2 = route(recs, q, cfg);
    CHECK(r2.receipt_sha256 == r.receipt_sha256);
    CHECK(r2.selected_ids == r.selected_ids);
    // Beam and PPR modes also solve this fixture.
    for (GraphCandidateMode mode : {GraphCandidateMode::BeamRelation,
                                    GraphCandidateMode::PprRelation}) {
        Config cm = cfg;
        cm.graph_candidates = mode;
        const RouteResult rm = route(recs, q, cm);
        CHECK(rm.ok);
        CHECK(rm.answer == "include_cyber_z_hpp");
    }
    // Legacy lexical path still available and is untouched by graph fields.
    Config legacy = cfg;
    legacy.graph_candidates = GraphCandidateMode::Off;
    legacy.second_verifier = false;
    const RouteResult lr = route(recs, q, legacy);
    CHECK(!lr.graph_used);
    CHECK(lr.receipt_sha256.size() == 64);
}

void test_ambiguity_gate_and_hints() {
    const auto recs = ambiguous_fixture();
    const Query q = make_query(
        "include_cyber_root_hpp",
        "Starting from file include/cyber/root.hpp (include_cyber_root_hpp), follow the includes "
        "relation for 2 hops. Which file is reached?",
        2, 400, 4);
    Config gate = base_config(2);
    const RouteResult gr = route(recs, q, gate);
    CHECK(!gr.ok);
    CHECK(gr.status == "NODATA:ambiguous-chain");
    CHECK(gr.answer.empty());
    CHECK(gr.endpoints == 2);
    CHECK(gr.abstain_hints.size() == 2);
    // Gate ablation: no ambiguity gate, selected single path verifies unique
    // (wrong when the task expects abstention) -> proves gate cutwire.
    Config nogate = gate;
    nogate.graph_gate = GraphGateMode::None;
    const RouteResult nr = route(recs, q, nogate);
    CHECK(nr.ok);
    CHECK(nr.answer == "include_cyber_end1_hpp" || nr.answer == "include_cyber_end2_hpp");
    // Local window gate also catches the alternate branch.
    Config local = gate;
    local.graph_gate = GraphGateMode::LocalAmbiguity;
    local.graph_local_context = true;
    const RouteResult lr = route(recs, q, local);
    CHECK(!lr.ok);
    CHECK(lr.status == "NODATA:ambiguous-chain");
    // No second verifier still abstains via gate (ablation attribution).
    Config nosecond = gate;
    nosecond.second_verifier = false;
    const RouteResult nsr = route(recs, q, nosecond);
    CHECK(!nsr.ok);
    CHECK(nsr.status == "NODATA:ambiguous-chain");
    CHECK(!nsr.second_verifier_ok);
}

void test_soft_margin_calibration_gate() {
    auto recs = ambiguous_fixture();
    // Boost lexical score of left path relative to right path by duplicating
    // root/include tokens in a0/b0 text so margin becomes positive.
    recs[0].text += " include_cyber_root_hpp includes include_cyber_root_hpp includes";
    recs[0].embedding = features_from_tokens(tokenize(recs[0].text));
    recs[2].text += " include_cyber_root_hpp includes include_cyber_root_hpp includes";
    recs[2].embedding = features_from_tokens(tokenize(recs[2].text));
    const Query q = make_query(
        "include_cyber_root_hpp",
        "Starting from file include/cyber/root.hpp (include_cyber_root_hpp), follow the includes "
        "relation for 2 hops. Which file is reached?",
        2, 500, 4);
    Config hard = base_config(2);
    hard.graph_gate = GraphGateMode::SoftMargin;
    hard.graph_min_margin = 2.0;
    const RouteResult hr = route(recs, q, hard);
    CHECK(!hr.ok);
    CHECK(hr.status == "NODATA:ambiguous-chain");
    CHECK(hr.endpoints == 2);
    CHECK(hr.endpoint_margin >= 0.0 && hr.endpoint_margin <= 1.0);
    Config soft = hard;
    soft.graph_min_margin = 0.0;
    const RouteResult sr = route(recs, q, soft);
    if (sr.ok) {
        CHECK(sr.answer == "include_cyber_end1_hpp");
        CHECK(sr.gate_reason == "soft-margin-accepted");
    } else {
        // If the boosted path is the top endpoint and selection matches, it
        // must accept; otherwise gate mismatch abstains (safe).
        CHECK(sr.status == "NODATA:cross-evidence-conflict" ||
              sr.status == "NODATA:ambiguous-chain");
    }
}

void test_stale_graph_resolution() {
    const auto recs = stale_chain_fixture();
    Query q;
    q.id = "stale";
    q.seed_entity = "include_cyber_file_hpp";
    q.question = "Starting from file include/cyber/file.hpp (include_cyber_file_hpp), follow the "
                 "current last_change relation to the commit and then its parent relation for 2 hops.";
    q.embedding = features_from_weighted({{"include_cyber_file_hpp", 2.0}, {"last_change", 1.0}});
    q.hops = 2;
    q.token_budget = recs[0].tokens + recs[2].tokens;
    q.item_budget = 4;
    Config cfg = base_config(2);
    const RouteResult r = route(recs, q, cfg);
    CHECK(r.ok);
    CHECK(r.answer == "parentnew");
    CHECK(r.relation_sequence == "last_change>parent");
    // Stale off: multiple endpoints -> gate abstains, no fabricated answer.
    Config off = cfg;
    off.stale_policy = StalePolicy::Off;
    const RouteResult ro = route(recs, q, off);
    CHECK(!ro.ok);
    CHECK(ro.status == "NODATA:ambiguous-chain" || ro.status == "NODATA:cross-evidence-conflict");
    // Without gate, stale off can still pick one (unsafe) path; gate is load-bearing.
    Config offnogate = off;
    offnogate.graph_gate = GraphGateMode::None;
    const RouteResult ron = route(recs, q, offnogate);
    CHECK(ron.ok);
}

void test_seed_resolution_and_no_relation() {
    const auto recs = dense_converging_fixture();
    Query q;
    q.id = "resolve";
    q.seed_entity = "include/cyber/root.hpp"; // path alias instead of slug
    q.question = "Starting from file include/cyber/root.hpp, follow the includes relation for 2 hops.";
    q.embedding = features_from_weighted({{"include_cyber_root_hpp", 2.0}, {"includes", 1.0}});
    q.hops = 2;
    q.token_budget = 400;
    q.item_budget = 4;
    Config cfg = base_config(2);
    const RouteResult r = route(recs, q, cfg);
    CHECK(r.ok);
    CHECK(r.resolved_seed == "include_cyber_root_hpp");
    CHECK(r.answer == "include_cyber_z_hpp");
    // Relation-uninferred fails closed when filter is on.
    Query q2 = q;
    q2.question = "Starting from file include/cyber/root.hpp, follow the unlabeled link for 2 hops.";
    Config cfgun = base_config(2);
    const RouteResult ru = route(recs, q2, cfgun);
    CHECK(!ru.ok);
    CHECK(ru.status == "NODATA:relation-uninferred");
    // Untyped wildcard mode works without relation words.
    Config wild = base_config(2);
    wild.graph_filter_relation = false;
    wild.graph_infer_relation = false;
    const RouteResult rw = route(recs, q2, wild);
    CHECK(rw.ok);
    CHECK(rw.answer == "include_cyber_z_hpp");
}

void test_quarantine_budget_and_determinism() {
    auto recs = dense_converging_fixture();
    const Query q = make_query(
        "include_cyber_root_hpp",
        "Starting from file include/cyber/root.hpp (include_cyber_root_hpp), follow the includes "
        "relation for 2 hops.",
        2, 400, 4);
    Config cfg = base_config(2);
    auto qrecs = recs;
    qrecs[0].quarantine = true; // bridge edge quarantined
    const RouteResult qr = route(qrecs, q, cfg);
    CHECK(!qr.ok);
    CHECK(qr.answer.empty());
    // Budget too small: must abstain within budget, never exceed.
    Query qb = q;
    qb.token_budget = 1;
    const RouteResult br = route(recs, qb, cfg);
    CHECK(!br.ok);
    CHECK(br.status == "NODATA:budget-exceeded");
    CHECK(br.tokens == 0);
    // Determinism across all graph modes and gates.
    for (GraphCandidateMode m : {GraphCandidateMode::BfsRelation,
                                 GraphCandidateMode::BeamRelation,
                                 GraphCandidateMode::PprRelation}) {
        Config c = cfg;
        c.graph_candidates = m;
        const RouteResult a = route(recs, q, c);
        const RouteResult b = route(recs, q, c);
        CHECK(a.receipt_sha256 == b.receipt_sha256);
        CHECK(a.selected_ids == b.selected_ids);
        CHECK(a.status == b.status);
    }
}

} // namespace

int main() {
    test_relation_decomposition();
    test_second_verifier_and_conflict();
    test_bfs_graph_wins_dense_converging();
    test_ambiguity_gate_and_hints();
    test_soft_margin_calibration_gate();
    test_stale_graph_resolution();
    test_seed_resolution_and_no_relation();
    test_quarantine_budget_and_determinism();
    std::printf("test_memory_chain_router_mr2: %d passed, %d failed\n", g.passed, g.failed);
    return g.failed == 0 ? 0 : 1;
}
