// P2-MR1 unit tests for real-corpus memory_chain_router extensions/cutwires.
// Self-contained synthetic-shaped fixtures with REAL-style path slug entities.
// No network, no live weights, classical CPU only.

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
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s\n", file, line, expr);
        }
    }
};
Runner g;

#define CHECK(expr) g.check((expr), #expr, __FILE__, __LINE__)

Record rec(const std::string & id, const std::string & text, uint64_t ts,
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

Config base_config(uint32_t hops) {
    Config c;
    c.max_hops = hops;
    c.beam_per_hop = 3;
    c.expansion_candidates = 2;
    c.expansion_max_terms = 6;
    c.expansion_weight = 1.0;
    c.hop_decay = 0.7;
    c.use_hop_expansion = true;
    c.verify_chain = true;
    c.use_structural_selection = true;
    c.use_chain_connectivity = true;
    c.frontier_focus = true;
    c.stale_policy = StalePolicy::ExcludeSuperseded;
    c.selector.relevance_weight = 1.0;
    c.selector.coverage_weight = 2.0;
    c.selector.importance_weight = 0.05;
    c.selector.freshness_weight = 0.0;
    c.selector.redundancy_penalty = 0.5;
    c.selector.near_dup_threshold = 0.95;
    return c;
}

Query make_query(const std::string & seed, const std::string & rel,
                 uint32_t hops, uint64_t budget, uint32_t items) {
    Query q;
    q.id = "q";
    q.seed_entity = seed;
    q.question = "Follow " + rel + " from " + seed;
    q.embedding = features_from_weighted({{seed, 2.0}, {rel, 1.0}});
    q.hops = hops;
    q.token_budget = budget;
    q.item_budget = items;
    return q;
}

// Real-path-slug include fixture with one real stale historical edge.
std::vector<Record> stale_fixture() {
    std::vector<Record> v;
    v.push_back(rec("r0", "FACT include_cyber_alpha_hpp includes include_cyber_beta_hpp . "
                          "include line 4 of include/cyber/alpha.hpp provenance sha256 aaa",
                    100));
    v.push_back(rec("r1", "FACT include_cyber_beta_hpp includes include_cyber_gamma_hpp . "
                          "include line 7 of include/cyber/beta.hpp provenance sha256 bbb",
                    100));
    // Real historical (stale) edge superseded at ts=100.
    v.push_back(rec("r_old", "FACT include_cyber_alpha_hpp includes include_cyber_stale_hpp . "
                             "historical include line 2 of include/cyber/alpha.hpp provenance sha256 old",
                    50));
    v.push_back(rec("r_old2", "FACT include_cyber_stale_hpp includes include_cyber_dead_hpp . "
                              "historical include line 9 of include/cyber/stale.hpp provenance sha256 old2",
                    50));
    // Real incoming edge decoy (wrong direction).
    v.push_back(rec("r_in", "FACT include_cyber_unrelated_hpp includes include_cyber_beta_hpp . "
                            "include line 1 of include/cyber/unrelated.hpp provenance sha256 ccc",
                    100));
    v.push_back(rec("p0", "This document paragraph discusses the module layering and the "
                          "experimental protocol at length without any canonical fact triple.",
                    10, 0.2));
    return v;
}

uint64_t chain_budget(const std::vector<Record> & r) {
    return r[0].tokens + r[1].tokens;
}

void test_entities_and_parse() {
    const std::string t =
        "FACT include_cyber_alpha_hpp includes include_cyber_beta_hpp . include line 4";
    const auto tr = parse_triples(t);
    CHECK(tr.size() == 1);
    CHECK(tr[0].subject == "include_cyber_alpha_hpp");
    CHECK(tr[0].relation == "includes");
    CHECK(tr[0].object == "include_cyber_beta_hpp");
    const auto ents = extract_entities(t);
    CHECK(ents.size() == 2);
    CHECK(ents[0] == "include_cyber_alpha_hpp");
    CHECK(ents[1] == "include_cyber_beta_hpp");
    // Legacy E-token extraction order preserved.
    const auto leg = extract_entities("FACT E0 R1 E1 . E2 E0");
    CHECK(leg.size() == 3);
    CHECK(leg[0] == "E0");
    CHECK(leg[1] == "E1");
    CHECK(leg[2] == "E2");
    // Prose with no FACT line yields no triples/entities.
    CHECK(parse_triples("a prose paragraph about modules").empty());
    CHECK(extract_entities("module layering prose only").empty());
}

void test_real_slug_two_hop() {
    const auto recs = stale_fixture();
    const Query q = make_query("include_cyber_alpha_hpp", "includes", 2,
                               chain_budget(recs), 4);
    const Config cfg = base_config(2);
    const RouteResult r = route(recs, q, cfg);
    CHECK(r.ok);
    CHECK(r.verified);
    CHECK(r.status == "OK");
    CHECK(r.answer == "include_cyber_gamma_hpp");
    CHECK(r.tokens <= q.token_budget);
    CHECK(r.selected_ids.size() <= q.item_budget);
    CHECK(r.receipt_sha256.size() == 64);
    const RouteResult r2 = route(recs, q, cfg);
    CHECK(r2.receipt_sha256 == r.receipt_sha256);
    CHECK(r2.selected_ids == r.selected_ids);
    CHECK(r2.answer == r.answer);
    // Stale record must be excluded from pool under ExcludeSuperseded.
    bool stale_in_pool = false, stale_selected = false;
    for (const auto & id : r.pool_ids) if (id == "r_old") stale_in_pool = true;
    for (const auto & id : r.selected_ids) if (id == "r_old") stale_selected = true;
    CHECK(!stale_in_pool);
    CHECK(!stale_selected);
}

void test_stale_cutwire() {
    const auto recs = stale_fixture();
    const Query q = make_query("include_cyber_alpha_hpp", "includes", 2,
                               chain_budget(recs), 4);
    // Direct reader over all non-quarantined records sees two depth-2 endpoints.
    std::vector<std::string> all_ids;
    for (const auto & r : recs) if (!r.quarantine) all_ids.push_back(r.id);
    const ChainVerdict v = verify_chain(recs, all_ids, "include_cyber_alpha_hpp", 2);
    CHECK(!v.unique);
    CHECK(v.reason == "NODATA:ambiguous-chain");

    Config cfg = base_config(2);
    cfg.stale_policy = StalePolicy::Off;
    const RouteResult off = route(recs, q, cfg);
    bool stale_in_pool_off = false;
    for (const auto & id : off.pool_ids) if (id == "r_old") stale_in_pool_off = true;
    CHECK(stale_in_pool_off);

    cfg.stale_policy = StalePolicy::ExcludeSuperseded;
    const RouteResult on = route(recs, q, cfg);
    CHECK(on.ok);
    CHECK(on.answer == "include_cyber_gamma_hpp");
    bool stale_in_pool_on = false;
    for (const auto & id : on.pool_ids) if (id == "r_old") stale_in_pool_on = true;
    CHECK(!stale_in_pool_on);
}

void test_verifier_cutwire() {
    std::vector<Record> v;
    v.push_back(rec("a0", "FACT include_cyber_root_hpp includes include_cyber_left_hpp . provenance s1", 10));
    v.push_back(rec("a1", "FACT include_cyber_root_hpp includes include_cyber_right_hpp . provenance s2", 10));
    v.push_back(rec("b0", "FACT include_cyber_left_hpp includes include_cyber_end1_hpp . provenance s3", 10));
    v.push_back(rec("b1", "FACT include_cyber_right_hpp includes include_cyber_end2_hpp . provenance s4", 10));
    Query q = make_query("include_cyber_root_hpp", "includes", 2, 800, 6);
    Config cfg = base_config(2);
    cfg.beam_per_hop = 6;
    cfg.expansion_candidates = 4;
    cfg.selector.coverage_weight = 0.0;
    cfg.selector.redundancy_penalty = 0.0;
    cfg.selector.importance_weight = 0.0;
    cfg.selector.source_penalty = 0.0;
    cfg.selector.date_penalty = 0.0;
    const RouteResult gated = route(v, q, cfg);
    CHECK(!gated.ok);
    CHECK(gated.status == "NODATA:ambiguous-chain");
    CHECK(gated.answer.empty());

    cfg.verify_chain = false;
    const RouteResult ungated = route(v, q, cfg);
    CHECK(ungated.ok);
    CHECK(!ungated.verified);
    CHECK(ungated.answer == "include_cyber_end1_hpp" ||
          ungated.answer == "include_cyber_end2_hpp");
}

void test_quarantine_and_no_chain() {
    auto recs = stale_fixture();
    recs[0].quarantine = true; // right-default-deny bridge
    const Query q = make_query("include_cyber_alpha_hpp", "includes", 2, 400, 4);
    const Config cfg = base_config(2);
    const RouteResult r = route(recs, q, cfg);
    CHECK(!r.ok);
    CHECK(!r.verified);
    CHECK(r.answer.empty());
    CHECK(r.status == "NODATA:chain-unverified" || r.status == "NODATA:selector:no_candidates");
    // Leaf seed / no depth-2 path must abstain, not fabricate.
    const std::vector<Record> leaf = {rec("z0", "FACT include_cyber_leaf_hpp includes include_cyber_only_hpp . provenance s", 10)};
    const RouteResult lr = route(leaf, make_query("include_cyber_leaf_hpp", "includes", 2, 120, 4),
                                 cfg);
    CHECK(!lr.ok);
    CHECK(lr.answer.empty());
}

void test_ablation_flags_compile_and_track() {
    const auto recs = stale_fixture();
    const Query q = make_query("include_cyber_alpha_hpp", "includes", 2,
                               chain_budget(recs), 4);
    Config cfg = base_config(2);
    // Total tokens/bytes must respect budget under each flag combination.
    for (int mode = 0; mode < 4; ++mode) {
        Config c = cfg;
        if (mode == 0) c.use_structural_selection = false;
        if (mode == 1) c.use_chain_connectivity = false;
        if (mode == 2) c.frontier_focus = false;
        if (mode == 3) c.use_hop_expansion = false;
        const RouteResult r = route(recs, q, c);
        CHECK(r.tokens <= q.token_budget);
        const RouteResult r2 = route(recs, q, c);
        CHECK(r.receipt_sha256 == r2.receipt_sha256);
    }
    // Disabling hop expansion uses one pass only and stays budget-bounded.
    Config nop = cfg;
    nop.use_hop_expansion = false;
    const RouteResult nr = route(recs, q, nop);
    CHECK(nr.pool_ids.size() <= nop.beam_per_hop);
    CHECK(nr.tokens <= q.token_budget);
}

} // namespace

int main() {
    test_entities_and_parse();
    test_real_slug_two_hop();
    test_stale_cutwire();
    test_verifier_cutwire();
    test_quarantine_and_no_chain();
    test_ablation_flags_compile_and_track();
    std::printf("test_memory_chain_router_real_corpus: %d passed, %d failed\n",
                g.passed, g.failed);
    return g.failed == 0 ? 0 : 1;
}
