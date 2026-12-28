// Clean-room C++17 unit test for cyber_llama::context_selector (R194).
// Synthetic fixtures only: no live weights, no external framework. The
// cluster/duplicate/cream-skimming fixture is explicitly SYNTHETIC.

#include "cyber_llama/context_selector.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace cyber_llama::context_selector;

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

SparseVector sv(std::initializer_list<std::pair<uint32_t, double>> terms) {
    SparseVector v;
    v.reserve(terms.size());
    for (const auto & term : terms) {
        v.push_back({term.first, term.second});
    }
    return v;
}

Candidate make_candidate(const std::string & id, const std::string & content,
                         SparseVector embedding) {
    Candidate c;
    c.id = id;
    c.content = content;
    c.embedding = std::move(embedding);
    c.importance = 0.5;
    c.freshness = 0.5;
    c.tokens = 10;
    return c;
}

// SYNTHETIC fixture: five topical clusters, five redundant candidates each.
// The query favors cluster 0, so pure top-k cream-skims one cluster.
SelectRequest cluster_fixture() {
    SelectRequest req;
    req.config.token_budget = 50;
    req.config.item_budget = 5;
    req.config.relevance_weight = 1.0;
    req.config.coverage_weight = 2.0;
    req.config.importance_weight = 0.1;
    req.config.freshness_weight = 0.0;
    req.config.redundancy_penalty = 1.0;
    req.query = sv({{100, 1.0}, {101, 0.3}, {102, 0.3}, {103, 0.3}, {104, 0.3}});
    for (uint32_t cluster = 0; cluster < 5; ++cluster) {
        for (int d = 0; d < 5; ++d) {
            Candidate c;
            c.id = "c" + std::to_string(cluster) + "_" + std::to_string(d);
            c.content = "synthetic content " + c.id; // unique -> no exact dup
            c.embedding = sv({{100 + cluster, 1.0}});
            c.fact_id = "fact" + std::to_string(cluster);
            c.source = "src" + std::to_string(cluster);
            c.importance = 0.5;
            c.freshness = 0.5;
            c.tokens = 10;
            req.candidates.push_back(std::move(c));
        }
    }
    return req;
}

void test_typed_guards() {
    SelectRequest req;
    req.config.token_budget = 100;
    req.config.item_budget = 4;

    CHECK(select(req).status == Status::EmptyInput);

    req.candidates.push_back(make_candidate("a", "alpha", sv({{1, 1.0}})));

    req.config.token_budget = 0;
    CHECK(select(req).status == Status::BudgetImpossible);
    req.config.token_budget = 100;

    req.config.item_budget = 0;
    CHECK(select(req).status == Status::BudgetImpossible);
    req.config.item_budget = 4;

    req.candidates[0].importance = std::numeric_limits<double>::quiet_NaN();
    SelectionResult nonfinite = select(req);
    CHECK(nonfinite.status == Status::NonFinite);
    CHECK(reason_is_nodata(nonfinite.status));
    req.candidates[0].importance = 0.5;

    req.config.require_embedding = true;
    req.candidates[0].embedding.clear();
    CHECK(select(req).status == Status::MissingEmbedding);
    req.config.require_embedding = false;
    req.candidates[0].embedding = sv({{1, 1.0}});

    req.candidates.push_back(make_candidate("a", "beta", sv({{2, 1.0}})));
    CHECK(select(req).status == Status::InvalidCandidate);
    req.candidates.pop_back();

    req.candidates[0].expected_hash = 12345;
    SelectionResult tampered = select(req);
    CHECK(tampered.status == Status::Tampered);
    CHECK(std::string(status_reason(tampered.status)) == "RED:tampered");
    CHECK(!reason_is_nodata(tampered.status));
    req.candidates[0].expected_hash = 0;

    req.candidates[0].pinned = true;
    req.candidates[0].tokens = 200;
    CHECK(select(req).status == Status::BudgetImpossible);
    req.candidates[0].pinned = false;
    req.candidates[0].tokens = 10;

    req.config.item_budget = 1;
    for (int i = 1; i < 4; ++i) {
        req.candidates.push_back(
            make_candidate("b" + std::to_string(i), "x" + std::to_string(i),
                           sv({{static_cast<uint32_t>(10 + i), 1.0}})));
    }
    SelectionResult capped = select(req);
    CHECK(capped.status == Status::Ok);
    CHECK(capped.selected.size() == 1);
}

void test_diverse_beats_topk() {
    const SelectRequest req = cluster_fixture();

    const SelectionResult diverse = select(req);
    const SelectionResult topk = select_control(req, Control::TopK);
    const SelectionResult random = select_control(req, Control::Random);
    const SelectionResult full = select_control(req, Control::Full);

    CHECK(diverse.status == Status::Ok);
    CHECK(topk.status == Status::Ok);
    CHECK(diverse.stats.tokens == topk.stats.tokens); // equal-token comparison
    CHECK(diverse.stats.tokens == req.config.token_budget);
    CHECK(diverse.stats.distinct_facts == 5);
    CHECK(topk.stats.distinct_facts == 1); // cream-skimming control
    CHECK(diverse.stats.distinct_facts > topk.stats.distinct_facts);
    CHECK(diverse.stats.support_dims > topk.stats.support_dims);
    CHECK(full.stats.distinct_facts == 5);
    CHECK(random.status == Status::Ok);

    const ControlReport report = compare_controls(req);
    CHECK(report.diverse_covers_at_least_top_k);
    CHECK(report.diverse_covers_more_than_top_k);
    CHECK(report.full.coverage_ratio > 0.999 && report.full.coverage_ratio < 1.001);
    CHECK(report.diverse.coverage_ratio > report.top_k.coverage_ratio);
}

void test_pinned_duplicate_quarantine() {
    SelectRequest req;
    req.config.token_budget = 100;
    req.config.item_budget = 8;
    req.query = sv({{1, 1.0}});

    Candidate pin = make_candidate("pin", "shared text", sv({{9, 1.0}}));
    pin.pinned = true;
    pin.tokens = 5;
    pin.importance = 0.1;
    Candidate dup = make_candidate("dup", "shared text", sv({{1, 1.0}}));
    dup.tokens = 5;
    Candidate quar = make_candidate("quar", "quarantined", sv({{1, 1.0}}));
    quar.quarantine = true;
    Candidate good = make_candidate("good", "good", sv({{1, 1.0}}));

    req.candidates = {good, quar, dup, pin}; // pin deliberately not first
    const SelectionResult r = select(req);

    CHECK(r.status == Status::Ok);
    CHECK(!r.selected.empty());
    CHECK(r.selected[0].id == "pin");
    CHECK(r.selected[0].reason == PickReason::Pinned);
    CHECK(r.stats.pinned_kept == 1);

    bool dup_dropped = false;
    bool quar_dropped = false;
    for (const DroppedItem & d : r.dropped) {
        if (d.id == "dup" && d.reason == DropReason::ExactDuplicate) dup_dropped = true;
        if (d.id == "quar" && d.reason == DropReason::Quarantine) quar_dropped = true;
    }
    CHECK(dup_dropped);
    CHECK(quar_dropped);
    for (const SelectionItem & item : r.selected) {
        CHECK(item.id != "quar");
        CHECK(item.id != "dup");
    }
}

void test_near_dup_and_source_cap() {
    SelectRequest req;
    req.config.token_budget = 1000;
    req.config.item_budget = 10;
    req.config.hard_dedup = true;
    req.config.near_dup_threshold = 0.95;
    req.query = sv({{1, 1.0}});
    req.candidates = {make_candidate("a", "alpha", sv({{1, 1.0}})),
                      make_candidate("b", "beta", sv({{1, 1.0}}))}; // cosine 1 with a
    const SelectionResult r = select(req);
    CHECK(r.selected.size() == 1);
    CHECK(r.selected[0].id == "a");
    bool near = false;
    for (const DroppedItem & d : r.dropped) {
        if (d.id == "b" && d.reason == DropReason::NearDuplicate) near = true;
    }
    CHECK(near);

    SelectRequest req2;
    req2.config.token_budget = 1000;
    req2.config.item_budget = 10;
    req2.config.max_per_source = 1;
    req2.query = sv({{1, 1.0}});
    Candidate s1 = make_candidate("s1", "one", sv({{1, 1.0}}));
    s1.source = "s";
    Candidate s2 = make_candidate("s2", "two", sv({{2, 1.0}}));
    s2.source = "s";
    req2.candidates = {s1, s2};
    const SelectionResult r2 = select(req2);
    CHECK(r2.selected.size() == 1);
    bool cap = false;
    for (const DroppedItem & d : r2.dropped) {
        if (d.id == "s2" && d.reason == DropReason::SourceCap) cap = true;
    }
    CHECK(cap);
}

void test_conflicts() {
    SelectRequest req;
    req.config.token_budget = 100;
    req.config.item_budget = 5;
    req.config.conflict_penalty = 0.1;
    req.query = sv({{1, 1.0}});
    Candidate x = make_candidate("x", "x", sv({{1, 1.0}}));
    x.conflict_group = "g";
    x.stance = 1;
    Candidate y = make_candidate("y", "y", sv({{2, 1.0}}));
    y.conflict_group = "g";
    y.stance = -1;
    req.candidates = {x, y};

    const SelectionResult soft = select(req);
    CHECK(soft.selected.size() == 2);
    CHECK(soft.conflicts.size() == 1);
    CHECK(soft.status == Status::Ok);

    req.config.require_conflict_free = true;
    CHECK(select(req).status == Status::ConflictUnresolved);

    req.config.require_conflict_free = false;
    req.config.drop_conflicting = true;
    const SelectionResult hard = select(req);
    CHECK(hard.selected.size() == 1);
    CHECK(hard.selected[0].id == "x");
    bool dropped = false;
    for (const DroppedItem & d : hard.dropped) {
        if (d.id == "y" && d.reason == DropReason::Conflict) dropped = true;
    }
    CHECK(dropped);
}

void test_determinism_and_tamper() {
    const SelectRequest req = cluster_fixture();
    const SelectionResult a = select(req);
    const SelectionResult b = select(req);

    CHECK(a.receipt_sha256 == b.receipt_sha256);
    CHECK(a.selection_digest == b.selection_digest);
    CHECK(a.selected.size() == b.selected.size());
    for (size_t i = 0; i < a.selected.size(); ++i) {
        CHECK(a.selected[i].id == b.selected[i].id);
    }
    CHECK(verify_receipt(a));
    CHECK(a.receipt_sha256.size() == 64);

    SelectionResult t = a;
    t.receipt_sha256 = "deadbeef";
    CHECK(!verify_receipt(t));

    SelectionResult u = a;
    if (!u.selected.empty()) u.selected[0].id = "tampered";
    CHECK(!verify_receipt(u));

    SelectionResult v = a;
    v.stats.items += 1;
    CHECK(!verify_receipt(v));
}

void test_lazy_matches_linear() {
    SelectRequest req = cluster_fixture();
    req.config.lazy_greedy = true;
    const SelectionResult lazy = select(req);
    req.config.lazy_greedy = false;
    const SelectionResult linear = select(req);

    CHECK(lazy.selected.size() == linear.selected.size());
    for (size_t i = 0; i < lazy.selected.size(); ++i) {
        CHECK(lazy.selected[i].id == linear.selected[i].id);
    }
    CHECK(lazy.receipt_sha256 == linear.receipt_sha256);
}

void test_date_diversity() {
    SelectRequest req;
    req.config.token_budget = 1000;
    req.config.item_budget = 2;
    req.config.date_penalty = 10.0;
    req.config.coverage_weight = 0.0;
    req.config.importance_weight = 0.0;
    req.config.freshness_weight = 0.0;
    req.config.redundancy_penalty = 0.0;
    req.config.source_penalty = 0.0;

    Candidate a = make_candidate("a", "a", {});
    a.relevance = 0.5;
    a.timestamp = 0;
    Candidate b = make_candidate("b", "b", {});
    b.relevance = 0.5;
    b.timestamp = 0;
    Candidate c = make_candidate("c", "c", {});
    c.relevance = 0.5;
    c.timestamp = 86400ull * 3ull;
    req.candidates = {a, b, c};

    const SelectionResult r = select(req);
    CHECK(r.status == Status::Ok);
    CHECK(r.selected.size() == 2);
    CHECK(r.selected[0].id == "a");
    CHECK(r.selected[1].id == "c");
}

void test_helpers() {
    const SparseVector messy = sv({{2, 1.0}, {1, 2.0}, {2, 0.5}, {3, 0.0}});
    const SparseVector canon = canonicalize_sparse(messy);
    CHECK(canon.size() == 2);
    CHECK(canon[0].dim == 1);
    CHECK(canon[1].dim == 2);
    CHECK(std::abs(canon[1].weight - 1.5) < 1e-12);

    CHECK(estimate_tokens("", 4) == 0);
    CHECK(estimate_tokens("abcd", 4) == 1);
    CHECK(estimate_tokens("abcde", 4) == 2);
    CHECK(estimate_tokens("abcde", 0) == 5);

    CHECK(content_hash("x") == content_hash("x"));
    CHECK(content_hash("x") != content_hash("y"));

    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    CHECK(sparse_cosine(sv({{1, 1.0}}), sv({{1, 2.0}})) > 0.999);
    CHECK(sparse_cosine(sv({{1, 1.0}}), sv({{2, 1.0}})) == 0.0);
    CHECK(sparse_cosine({}, sv({{1, 1.0}})) == 0.0);
}

} // namespace

int main() {
    std::printf("context_selector: typed guards\n");
    test_typed_guards();
    std::printf("context_selector: diverse vs top-k (synthetic clusters)\n");
    test_diverse_beats_topk();
    std::printf("context_selector: pinned/duplicate/quarantine\n");
    test_pinned_duplicate_quarantine();
    std::printf("context_selector: near-dup/source cap\n");
    test_near_dup_and_source_cap();
    std::printf("context_selector: conflicts\n");
    test_conflicts();
    std::printf("context_selector: determinism/receipt tamper\n");
    test_determinism_and_tamper();
    std::printf("context_selector: lazy == linear\n");
    test_lazy_matches_linear();
    std::printf("context_selector: date diversity\n");
    test_date_diversity();
    std::printf("context_selector: helpers\n");
    test_helpers();

    std::printf("context_selector: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
