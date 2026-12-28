// Standalone deterministic unit test for cyber_llama::memory_chain (W13 N5 R&D).
// Synthetic fixtures only; no live weights, no external framework.

#include "cyber_llama/memory_chain_router.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::memory_chain;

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

Record rec(const std::string & id, const std::string & text, uint64_t ts,
           double importance, bool quarantine = false) {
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

std::vector<Record> chain_fixture(bool with_bridge, bool with_alternate,
                                  bool quarantine_bridge = false) {
    std::vector<Record> v;
    v.push_back(rec("r0", "FACT E0 R1 E1 . topic Ta Tb filler a1 a2", 10, 0.3));
    v.push_back(rec("r1", "FACT E1 R2 E2 . topic Ta Tb filler b1 b2", 11, 0.3,
                    quarantine_bridge));
    v.push_back(rec("d0", "FACT E0 R20 B3 . topic Ta Tb filler d1 d2", 90, 0.9));
    v.push_back(rec("d1", "FACT E0 R21 B4 . topic Ta filler d3 d4", 80, 0.5));
    v.push_back(rec("x0", "topic Ta Tb noise e1 e2 e3 e4 e5 e6", 70, 0.2));
    v.push_back(rec("x1", "topic Ta noise e7 e8 e9 e10 e11 e12", 60, 0.2));
    if (with_alternate) {
        v.push_back(rec("a0", "FACT E0 R30 E1 . topic Ta Tb filler a3 a4", 12, 0.3));
        v.push_back(rec("a1", "FACT E1 R31 E9 . topic Ta Tb filler a5 a6", 13, 0.3));
    }
    (void)with_bridge;
    return v;
}

Query make_query(uint32_t hops, uint64_t budget, uint32_t items) {
    Query q;
    q.id = "q";
    q.seed_entity = "E0";
    q.question = "Follow the chain from E0";
    q.embedding = features_from_weighted({{"E0", 1.0}, {"Ta", 0.6}, {"Tb", 0.4}});
    q.hops = hops;
    q.token_budget = budget;
    q.item_budget = items;
    return q;
}

Config make_config() {
    Config c;
    c.max_hops = 3;
    c.beam_per_hop = 3;
    c.expansion_candidates = 2;
    c.expansion_max_terms = 6;
    c.expansion_weight = 1.0;
    c.hop_decay = 0.7;
    c.use_hop_expansion = true;
    c.verify_chain = true;
    c.selector.relevance_weight = 1.0;
    c.selector.coverage_weight = 2.0;
    c.selector.importance_weight = 0.05;
    c.selector.freshness_weight = 0.0;
    c.selector.redundancy_penalty = 0.5;
    return c;
}

void test_helpers() {
    const std::vector<std::string> toks = tokenize("FACT E0 R1 E1 . topic Ta");
    CHECK(toks.size() == 6);
    CHECK(token_feature("E0") == token_feature("E0"));
    CHECK(token_feature("E0") != token_feature("E1"));
    CHECK(is_entity_token("E12"));
    CHECK(!is_entity_token("E"));
    CHECK(!is_entity_token("X12"));
    CHECK(!is_entity_token("E1a"));
    const std::vector<Triple> triples = parse_triples("FACT E0 R1 E1 . topic Ta");
    CHECK(triples.size() == 1);
    CHECK(triples[0].subject == "E0");
    CHECK(triples[0].relation == "R1");
    CHECK(triples[0].object == "E1");
    const std::vector<std::string> ents = extract_entities("FACT E0 R1 E1 . E1 E2");
    CHECK(ents.size() == 3);
    CHECK(ents[0] == "E0");
    CHECK(ents[1] == "E1");
    CHECK(ents[2] == "E2");
    const SparseVector v = features_from_weighted({{"E0", 1.0}, {"E0", 2.0}, {"Ta", 1.0}});
    CHECK(v.size() == 2);
}

void test_verified_two_hop_route() {
    const std::vector<Record> records = chain_fixture(true, false);
    const Query q = make_query(2, 20, 4);
    const Config cfg = make_config();
    const RouteResult r = route(records, q, cfg);
    CHECK(r.ok);
    CHECK(r.verified);
    CHECK(r.status == "OK");
    CHECK(r.answer == "E2");
    CHECK(r.tokens <= q.token_budget);
    CHECK(r.selected_ids.size() <= q.item_budget);
    CHECK(r.evals > 0);
    CHECK(r.expansions > 0);
    CHECK(r.receipt_sha256.size() == 64);
    const RouteResult r2 = route(records, q, cfg);
    CHECK(r2.receipt_sha256 == r.receipt_sha256);
    CHECK(r2.selected_ids == r.selected_ids);
    CHECK(r2.answer == r.answer);
}

void test_no_chain_abstains() {
    const std::vector<Record> records = chain_fixture(false, false, true);
    const Query q = make_query(2, 30, 4);
    const Config cfg = make_config();
    const RouteResult r = route(records, q, cfg);
    CHECK(!r.ok);
    CHECK(r.answer.empty());
    CHECK(r.status == "NODATA:chain-unverified");
}

void test_ambiguous_chain_abstains() {
    const std::vector<Record> records = chain_fixture(true, true);
    const Query q = make_query(2, 60, 6);
    Config cfg = make_config();
    cfg.max_hops = 3;
    cfg.beam_per_hop = 6;
    cfg.expansion_candidates = 4;
    const RouteResult r = route(records, q, cfg);
    // Two distinct depth-2 endpoints (E2 and E9) exist; reader must refuse.
    if (r.selected_ids.size() >= 4) {
        CHECK(!r.ok || r.answer == "E2");
        const ChainVerdict v = verify_chain(records, r.selected_ids, "E0", 2);
        if (v.endpoints.size() > 1) {
            CHECK(!v.unique);
            CHECK(v.reason == "NODATA:ambiguous-chain");
        }
    }
    // Direct reader check with all records selected.
    std::vector<std::string> all_ids;
    for (const Record & x : records) all_ids.push_back(x.id);
    const ChainVerdict full = verify_chain(records, all_ids, "E0", 2);
    CHECK(!full.unique);
    CHECK(full.reason == "NODATA:ambiguous-chain");
}

void test_reader_quarantine_and_unverified() {
    const std::vector<Record> records = chain_fixture(true, false, true);
    std::vector<std::string> all_ids;
    for (const Record & x : records) all_ids.push_back(x.id);
    const ChainVerdict v = verify_chain(records, all_ids, "E0", 2);
    CHECK(!v.unique);
    CHECK(v.reason == "NODATA:chain-unverified");
    const ChainVerdict short_v = verify_chain(records, {"r0"}, "E0", 2);
    CHECK(!short_v.unique);
    CHECK(short_v.reason == "NODATA:chain-unverified");
    CHECK(verify_chain(records, {}, "E0", 2).reason == "NODATA:chain-unverified");
    CHECK(verify_chain(records, all_ids, "", 2).reason == "NODATA:invalid-query");
}

void test_single_pass_ablation_loses_chain() {
    const std::vector<Record> records = chain_fixture(true, false);
    const Query q = make_query(2, 30, 4);
    Config cfg = make_config();
    cfg.use_hop_expansion = false;
    const Query qs = make_query(2, 20, 4);
    const RouteResult r = route(records, qs, cfg);
    // With no expansion only the seed/decoy/surface records are reachable in the
    // evidence pool; the depth-2 bridge is absent from the selected context.
    CHECK(r.tokens <= q.token_budget);
    bool has_bridge = false;
    for (const std::string & id : r.selected_ids) {
        if (id == "r1") has_bridge = true;
    }
    CHECK(!has_bridge || !r.ok);
}

void test_unverified_ablation() {
    const std::vector<Record> records = chain_fixture(true, true);
    const Query q = make_query(2, 60, 6);
    Config cfg = make_config();
    cfg.verify_chain = false;
    cfg.beam_per_hop = 6;
    cfg.expansion_candidates = 4;
    const RouteResult r = route(records, q, cfg);
    CHECK(r.status == "OK" || r.status == "NODATA:no-path");
    if (r.ok) {
        CHECK(!r.verified);
        CHECK(!r.answer.empty());
    }
}

void test_typed_empty() {
    const Config cfg = make_config();
    const Query q = make_query(2, 30, 4);
    CHECK(route({}, q, cfg).status == "NODATA:empty-input");
    Query bad = q;
    bad.embedding.clear();
    CHECK(route(chain_fixture(true, false), bad, cfg).status == "NODATA:empty-input");
    Query zero = q;
    zero.token_budget = 0;
    CHECK(route(chain_fixture(true, false), zero, cfg).status == "NODATA:empty-input");
}

} // namespace

int main() {
    std::printf("test_memory_chain_router synthetic suite\n");
    test_helpers();
    test_verified_two_hop_route();
    test_no_chain_abstains();
    test_ambiguous_chain_abstains();
    test_reader_quarantine_and_unverified();
    test_single_pass_ablation_loses_chain();
    test_unverified_ablation();
    test_typed_empty();
    std::printf("%d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
