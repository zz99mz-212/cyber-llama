// Clean-room C++17 unit test for cyber_llama::reason_core (classical CPU only).
// Synthetic fixture graph: no external data, no model, no llama/ggml link.
// No quantum/plasma/physical claims are made or implied.

#include "cyber_llama/reason_core.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::reason_core;

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char* expr, const char* file, int line,
               const std::string& msg = "") {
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

EvidenceAnchor evidence(const char* anchor_text = "kb#1") {
    EvidenceAnchor out;
    out.source = "synthetic-fixture";
    out.anchor = anchor_text;
    return out;
}

bool add_edge(ReasonGraph& graph, const char* from, const char* to, Relation relation,
              int32_t confidence_ppm, const char* anchor_text = "kb#1",
              bool defeasible = false) {
    const uint32_t a = graph.add_node(from);
    const uint32_t b = graph.add_node(to);
    return graph.add_edge(a, b, relation, confidence_ppm, evidence(anchor_text),
                          defeasible);
}

void require_edge(ReasonGraph& graph, const char* from, const char* to,
                  Relation relation, int32_t confidence_ppm,
                  const char* anchor_text = "kb#1", bool defeasible = false) {
    CHECK_MSG(add_edge(graph, from, to, relation, confidence_ppm, anchor_text,
                       defeasible),
              std::string("failed to add edge ") + from + " -> " + to);
}

std::string recompute_digest(const std::string& certificate) {
    const size_t pos = certificate.rfind("cert_digest=");
    if (pos == std::string::npos) return certificate;
    const std::string body = certificate.substr(0, pos);
    return body + "cert_digest=" + sha256_hex(body) + "\n";
}

std::string body_of(const std::string& certificate) {
    const size_t pos = certificate.rfind("cert_digest=");
    return pos == std::string::npos ? std::string() : certificate.substr(0, pos);
}

bool replace_field(std::string* certificate, const std::string& key,
                   const std::string& value) {
    const std::string needle = "\n" + key + "=";
    size_t start = certificate->find(needle);
    if (start == std::string::npos) return false;
    start += 1;
    const size_t line_end = certificate->find('\n', start);
    if (line_end == std::string::npos) return false;
    certificate->replace(start, line_end - start, key + "=" + value);
    return true;
}

// ---------------------------------------------------------------------------
// Vocabulary + composition
// ---------------------------------------------------------------------------

void test_relation_vocabulary() {
    CHECK(relation_valid(Relation::Causes));
    CHECK(relation_valid(Relation::SameAs));
    CHECK(!relation_valid(Relation::Unknown));
    CHECK(!relation_valid(Relation::Count));
    CHECK(relation_from_name("Causes") == Relation::Causes);
    CHECK(relation_from_name("PartOf") == Relation::PartOf);
    CHECK(relation_from_name("NotARelation") == Relation::Unknown);
    CHECK(std::string(relation_name(Relation::IsA)) == "IsA");
    CHECK(std::string(relation_name(Relation::Unknown)) == "Unknown");

    const RelationSpec* causes = relation_spec(Relation::Causes);
    CHECK(causes != nullptr);
    if (causes != nullptr) {
        CHECK(causes->family == RelFamily::Causal);
        CHECK(causes->sign == 1);
        CHECK(causes->transitive);
        CHECK(!causes->symmetric);
    }
    const RelationSpec* prevents = relation_spec(Relation::Prevents);
    CHECK(prevents != nullptr);
    if (prevents != nullptr) {
        CHECK(prevents->family == RelFamily::Causal);
        CHECK(prevents->sign == -1);
    }
    const RelationSpec* contradicts = relation_spec(Relation::Contradicts);
    CHECK(contradicts != nullptr);
    if (contradicts != nullptr) {
        CHECK(contradicts->family == RelFamily::Conflict);
        CHECK(contradicts->sign == -1);
        CHECK(contradicts->symmetric);
        CHECK(contradicts->inverse == Relation::Contradicts);
    }
    const RelationSpec* part_of = relation_spec(Relation::PartOf);
    CHECK(part_of != nullptr);
    if (part_of != nullptr) {
        CHECK(part_of->family == RelFamily::Mereological);
        CHECK(part_of->inverse == Relation::HasPart);
        CHECK(part_of->transitive);
    }

    // Every required family is represented by at least one relation.
    const int family_count = static_cast<int>(RelFamily::Conflict) + 1;
    std::vector<bool> seen(static_cast<size_t>(family_count), false);
    for (uint16_t i = 1; i < static_cast<uint16_t>(Relation::Count); ++i) {
        const RelationSpec* spec = relation_spec(static_cast<Relation>(i));
        if (spec != nullptr) seen[static_cast<size_t>(spec->family)] = true;
    }
    CHECK(seen[static_cast<size_t>(RelFamily::Causal)]);
    CHECK(seen[static_cast<size_t>(RelFamily::Temporal)]);
    CHECK(seen[static_cast<size_t>(RelFamily::Mereological)]);
    CHECK(seen[static_cast<size_t>(RelFamily::Taxonomic)]);
    CHECK(seen[static_cast<size_t>(RelFamily::Functional)]);
    CHECK(seen[static_cast<size_t>(RelFamily::Evidential)]);
    CHECK(seen[static_cast<size_t>(RelFamily::Conflict)]);
}

void test_composition() {
    ComposeResult r = compose_relations(Relation::Causes, Relation::Causes);
    CHECK(r.status == ComposeStatus::Ok);
    CHECK(r.relation == Relation::Causes);

    CHECK(compose_relations(Relation::SameAs, Relation::Before).relation ==
          Relation::Before);
    CHECK(compose_relations(Relation::Before, Relation::SameAs).relation ==
          Relation::Before);

    r = compose_relations(Relation::Contradicts, Relation::Contradicts);
    CHECK(r.status == ComposeStatus::Unknown);
    CHECK(r.relation == Relation::Unknown);

    CHECK(compose_relations(Relation::Prevents, Relation::Prevents).status ==
          ComposeStatus::Unknown);
    CHECK(compose_relations(Relation::PartOf, Relation::HasPart).status ==
          ComposeStatus::Unknown);
    CHECK(compose_relations(Relation::PartOf, Relation::PartOf).relation ==
          Relation::PartOf);
    CHECK(compose_relations(Relation::HasPart, Relation::HasPart).relation ==
          Relation::HasPart);
    CHECK(compose_relations(Relation::IsA, Relation::IsA).relation ==
          Relation::IsA);
    CHECK(compose_relations(Relation::Before, Relation::Before).relation ==
          Relation::Before);
    CHECK(compose_relations(Relation::EvidenceFor, Relation::Contradicts).relation ==
          Relation::EvidenceAgainst);
    CHECK(compose_relations(Relation::Unknown, Relation::Causes).status ==
          ComposeStatus::Unknown);
}

// ---------------------------------------------------------------------------
// Deduction
// ---------------------------------------------------------------------------

void test_transitivity() {
    ReasonGraph graph;
    require_edge(graph, "alpha", "beta", Relation::Causes, 1000000);
    require_edge(graph, "beta", "gamma", Relation::Causes, 1000000);

    const ReasonVerdict verdict = reason_deduce(graph, "alpha", "gamma");
    CHECK(verdict.status == ReasonStatus::Supported);
    CHECK(verdict.reason == "OK:supported");
    CHECK(verdict.hops == 2u);
    CHECK(verdict.relation == Relation::Causes);
    CHECK(verdict.confidence_ppm == 722500);
    CHECK(verdict.path.size() == 2u);
    CHECK(verdict.digest.size() == 64u);
    CHECK(!verdict.certificate.empty());

    const VerifyResult verified = reason_verify(graph, verdict);
    CHECK(verified.ok);
    CHECK(verified.code == "ok");

    const std::string receipt = reason_receipt(graph, verdict);
    CHECK(receipt.find("reason_receipt/v1") != std::string::npos);
    CHECK(receipt.find(graph.digest()) != std::string::npos);
    CHECK(receipt.find(verdict.digest) != std::string::npos);
}

void test_causal_negative() {
    ReasonGraph graph;
    require_edge(graph, "alpha", "beta", Relation::Causes, 1000000);
    require_edge(graph, "beta", "gamma", Relation::Prevents, 1000000);

    const ReasonVerdict verdict = reason_deduce(graph, "alpha", "gamma");
    CHECK(verdict.status == ReasonStatus::Contradicted);
    CHECK(verdict.reason == "RED:contradicted");
    CHECK(verdict.relation == Relation::Prevents);
    CHECK(verdict.confidence_ppm == 722500);
    CHECK(reason_verify(graph, verdict).ok);
}

void test_contradiction() {
    ReasonGraph graph;
    require_edge(graph, "alpha", "gamma", Relation::Causes, 900000);
    require_edge(graph, "alpha", "beta", Relation::Causes, 800000);
    require_edge(graph, "beta", "gamma", Relation::Prevents, 800000);

    ReasonKnobs knobs;
    ReasonVerdict verdict = reason_deduce(graph, "alpha", "gamma", knobs);
    CHECK(verdict.status == ReasonStatus::Conflict);
    CHECK(verdict.reason == "RED:conflict");
    CHECK(verdict.has_conflict);
    CHECK(verdict.relation == Relation::Causes);       // stronger path, 765000
    CHECK(verdict.confidence_ppm == 765000);
    CHECK(verdict.conflict_relation == Relation::Prevents);
    CHECK(verdict.conflict_confidence_ppm == 462400);
    CHECK(reason_verify(graph, verdict).ok);

    knobs.conflict_policy = ConflictPolicy::PreferStronger;
    verdict = reason_deduce(graph, "alpha", "gamma", knobs);
    CHECK(verdict.status == ReasonStatus::Supported);
    CHECK(verdict.reason == "OK:supported-preferred");
    CHECK(verdict.has_conflict);
    CHECK(verdict.relation == Relation::Causes);
    CHECK(verdict.conflict_relation == Relation::Prevents);
    CHECK(reason_verify(graph, verdict).ok);

    // When the opposing path is stronger, PreferStronger must yield CONFLICT
    // with the negative path primary -- deterministically, not by insertion.
    ReasonGraph stronger_negative;
    require_edge(stronger_negative, "alpha", "gamma", Relation::Causes, 300000);
    require_edge(stronger_negative, "alpha", "beta", Relation::Causes, 900000);
    require_edge(stronger_negative, "beta", "gamma", Relation::Prevents, 900000);
    const ReasonVerdict neg = reason_deduce(stronger_negative, "alpha", "gamma", knobs);
    CHECK(neg.status == ReasonStatus::Conflict);
    CHECK(neg.relation == Relation::Prevents);
    CHECK(neg.confidence_ppm == 585225);
    CHECK(neg.conflict_relation == Relation::Causes);
    CHECK(neg.conflict_confidence_ppm == 255000);
    CHECK(reason_verify(stronger_negative, neg).ok);
}

void test_hop_budget() {
    ReasonGraph graph;
    require_edge(graph, "a", "b", Relation::Causes, 1000000);
    require_edge(graph, "b", "c", Relation::Causes, 1000000);
    require_edge(graph, "c", "d", Relation::Causes, 1000000);
    require_edge(graph, "d", "e", Relation::Causes, 1000000);

    ReasonKnobs knobs;
    knobs.hop_budget = 2;
    ReasonVerdict verdict = reason_deduce(graph, "a", "e", knobs);
    CHECK(verdict.status == ReasonStatus::NoData);
    CHECK(verdict.reason == "NODATA:hop-budget");
    CHECK(verdict.path.empty());
    CHECK(verdict.confidence_ppm == 0);
    CHECK(verdict.relation == Relation::Unknown);
    CHECK(reason_verify(graph, verdict).ok);

    knobs.hop_budget = 3;
    verdict = reason_deduce(graph, "a", "e", knobs);
    CHECK(verdict.status == ReasonStatus::NoData);
    CHECK(verdict.reason == "NODATA:hop-budget");

    knobs.hop_budget = 4;
    verdict = reason_deduce(graph, "a", "e", knobs);
    CHECK(verdict.status == ReasonStatus::Supported);
    CHECK(verdict.hops == 4u);
    CHECK(verdict.confidence_ppm == 522006);
    CHECK(reason_verify(graph, verdict).ok);
}

void test_decay_monotonic() {
    ReasonGraph graph;
    require_edge(graph, "a", "b", Relation::Causes, 1000000);
    require_edge(graph, "b", "c", Relation::Causes, 1000000);

    ReasonKnobs knobs;
    knobs.decay_ppm = 900000;
    const ReasonVerdict high = reason_deduce(graph, "a", "c", knobs);
    knobs.decay_ppm = 500000;
    const ReasonVerdict low = reason_deduce(graph, "a", "c", knobs);
    knobs.decay_ppm = 1000000;
    const ReasonVerdict none = reason_deduce(graph, "a", "c", knobs);
    knobs.decay_ppm = 850000;
    const ReasonVerdict one_hop = reason_deduce(graph, "a", "b", knobs);
    const ReasonVerdict two_hop = reason_deduce(graph, "a", "c", knobs);

    CHECK(high.status == ReasonStatus::Supported);
    CHECK(low.status == ReasonStatus::Supported);
    CHECK(high.confidence_ppm == 810000);
    CHECK(low.confidence_ppm == 250000);
    CHECK(none.confidence_ppm == 1000000);
    CHECK(high.confidence_ppm >= low.confidence_ppm);
    CHECK(one_hop.confidence_ppm > two_hop.confidence_ppm);
    CHECK(reason_verify(graph, high).ok);
    CHECK(reason_verify(graph, low).ok);
}

void test_evidence_missing() {
    ReasonGraph graph;
    const uint32_t a = graph.add_node("a");
    const uint32_t b = graph.add_node("b");
    CHECK(graph.add_edge(a, b, Relation::Causes, 1000000, EvidenceAnchor{}));

    ReasonVerdict verdict = reason_deduce(graph, "a", "b");
    CHECK(verdict.status == ReasonStatus::NoData);
    CHECK(verdict.reason == "NODATA:evidence-missing");
    CHECK(verdict.missing_evidence == 1u);
    CHECK(verdict.path.empty());
    CHECK(reason_verify(graph, verdict).ok);

    ReasonKnobs knobs;
    knobs.require_evidence = false;
    verdict = reason_deduce(graph, "a", "b", knobs);
    CHECK(verdict.status == ReasonStatus::Supported);
    CHECK(verdict.hops == 1u);
    CHECK(reason_verify(graph, verdict).ok);
}

void test_unknown_composition() {
    ReasonGraph graph;
    require_edge(graph, "a", "b", Relation::Contradicts, 1000000);
    require_edge(graph, "b", "c", Relation::Contradicts, 1000000);

    const ReasonVerdict verdict = reason_deduce(graph, "a", "c");
    CHECK(verdict.status == ReasonStatus::NoData);
    CHECK(verdict.reason == "NODATA:unknown-composition");
    CHECK(verdict.unknown_compositions == 1u);
    CHECK(verdict.path.empty());
    CHECK(reason_verify(graph, verdict).ok);
}

void test_cycle_handling() {
    ReasonGraph graph;
    require_edge(graph, "a", "b", Relation::Causes, 1000000);
    require_edge(graph, "b", "a", Relation::Causes, 1000000);
    require_edge(graph, "b", "c", Relation::Causes, 1000000);

    const ReasonVerdict verdict = reason_deduce(graph, "a", "c");
    CHECK(verdict.status == ReasonStatus::Supported);
    CHECK(verdict.hops == 2u);
    CHECK(verdict.cycles_pruned >= 1u);
    CHECK(reason_verify(graph, verdict).ok);
}

void test_self_identity() {
    ReasonGraph graph;
    graph.add_node("solo");
    const ReasonVerdict verdict = reason_deduce(graph, "solo", "solo");
    CHECK(verdict.status == ReasonStatus::Supported);
    CHECK(verdict.reason == "OK:identity");
    CHECK(verdict.hops == 0u);
    CHECK(verdict.relation == Relation::SameAs);
    CHECK(verdict.confidence_ppm == 1000000);
    CHECK(verdict.path.empty());
    CHECK(reason_verify(graph, verdict).ok);
}

void test_no_path() {
    ReasonGraph graph;
    graph.add_node("island_a");
    graph.add_node("island_b");
    const ReasonVerdict verdict = reason_deduce(graph, "island_a", "island_b");
    CHECK(verdict.status == ReasonStatus::Unknown);
    CHECK(verdict.reason == "UNKNOWN:no-path");
    CHECK(verdict.path.empty());
    CHECK(verdict.relation == Relation::Unknown);
    CHECK(verdict.confidence_ppm == 0);
    CHECK(reason_verify(graph, verdict).ok);
}

void test_below_floor() {
    ReasonGraph graph;
    require_edge(graph, "a", "b", Relation::Causes, 100000);
    ReasonKnobs knobs;
    knobs.min_conf_ppm = 100000;
    const ReasonVerdict verdict = reason_deduce(graph, "a", "b", knobs);
    CHECK(verdict.status == ReasonStatus::NoData);
    CHECK(verdict.reason == "NODATA:below-confidence-floor");
    CHECK(verdict.confidence_ppm == 85000);
    CHECK(reason_verify(graph, verdict).ok);
}

void test_defeasible_policy() {
    ReasonGraph graph;
    require_edge(graph, "a", "b", Relation::Causes, 1000000, "kb#d", true);
    ReasonKnobs knobs;
    ReasonVerdict verdict = reason_deduce(graph, "a", "b", knobs);
    CHECK(verdict.status == ReasonStatus::Supported);
    CHECK(verdict.path.size() == 1u);
    CHECK(verdict.path[0].defeasible);

    knobs.allow_defeasible = false;
    verdict = reason_deduce(graph, "a", "b", knobs);
    CHECK(verdict.status == ReasonStatus::Unknown);
    CHECK(verdict.paths_pruned >= 1u);
    CHECK(reason_verify(graph, verdict).ok);
}

void test_invalid_inputs() {
    ReasonGraph graph;
    const uint32_t a = graph.add_node("a");
    const uint32_t b = graph.add_node("b");
    CHECK(a != kInvalidNode);
    CHECK(graph.add_node("") == kInvalidNode);
    CHECK(graph.add_edge(a, b, Relation::Unknown, 1000000, evidence()) == false);
    CHECK(graph.add_edge(a, b, Relation::Causes, -1, evidence()) == false);
    CHECK(graph.add_edge(a, b, Relation::Causes, 1000001, evidence()) == false);
    CHECK(graph.add_edge(a, 99, Relation::Causes, 1000000, evidence()) == false);

    ReasonKnobs knobs;
    knobs.hop_budget = 65;
    ReasonVerdict verdict = reason_deduce(graph, a, b, knobs);
    CHECK(verdict.status == ReasonStatus::Refused);
    CHECK(verdict.reason == "REFUSED:invalid-knobs");
    CHECK(reason_verify(graph, verdict).ok); // a refusal is still a valid receipt

    knobs = ReasonKnobs{};
    knobs.decay_ppm = -1;
    verdict = reason_deduce(graph, a, b, knobs);
    CHECK(verdict.status == ReasonStatus::Refused);

    knobs = ReasonKnobs{};
    knobs.frontier_cap = 0;
    verdict = reason_deduce(graph, a, b, knobs);
    CHECK(verdict.status == ReasonStatus::Refused);

    knobs = ReasonKnobs{};
    verdict = reason_deduce(graph, "missing", "b", knobs);
    CHECK(verdict.status == ReasonStatus::Refused);
    CHECK(verdict.reason == "REFUSED:node-not-found");
}

// ---------------------------------------------------------------------------
// Canonicalisation, determinism, tamper
// ---------------------------------------------------------------------------

void test_graph_canonical_determinism() {
    ReasonGraph first;
    const uint32_t a1 = first.add_node("a");
    const uint32_t b1 = first.add_node("b");
    const uint32_t c1 = first.add_node("c");
    CHECK(first.add_edge(a1, b1, Relation::Causes, 900000, evidence("kb#1")));
    CHECK(first.add_edge(b1, c1, Relation::IsA, 800000, evidence("kb#2")));
    CHECK(first.add_edge(a1, c1, Relation::Before, 700000, evidence("kb#3")));
    CHECK(!first.add_edge(a1, b1, Relation::Causes, 900000, evidence("kb#1")));

    ReasonGraph second;
    const uint32_t c2 = second.add_node("c");
    const uint32_t b2 = second.add_node("b");
    const uint32_t a2 = second.add_node("a");
    CHECK(second.add_edge(a2, c2, Relation::Before, 700000, evidence("kb#3")));
    CHECK(second.add_edge(b2, c2, Relation::IsA, 800000, evidence("kb#2")));
    CHECK(second.add_edge(a2, b2, Relation::Causes, 900000, evidence("kb#1")));

    CHECK(first.canonical() == second.canonical());
    CHECK(first.digest() == second.digest());
    CHECK(first.digest().size() == 64u);
    CHECK(first.find_node("b") != kInvalidNode);
    CHECK(first.find_node("nope") == kInvalidNode);
    CHECK(first.canonical().find("reason_graph/v1") != std::string::npos);

    // Insertion order must not change the deduced certificate either.
    const ReasonVerdict v1 = reason_deduce(first, "a", "c");
    const ReasonVerdict v2 = reason_deduce(second, "a", "c");
    CHECK(v1.status == ReasonStatus::Supported);
    CHECK(v1.certificate == v2.certificate);
    CHECK(v1.digest == v2.digest);
}

void test_family_chains() {
    ReasonGraph mereological;
    require_edge(mereological, "wheel", "car", Relation::PartOf, 1000000);
    require_edge(mereological, "car", "fleet", Relation::PartOf, 1000000);
    const ReasonVerdict part = reason_deduce(mereological, "wheel", "fleet");
    CHECK(part.status == ReasonStatus::Supported);
    CHECK(part.relation == Relation::PartOf);
    CHECK(part.confidence_ppm == 722500);
    CHECK(reason_verify(mereological, part).ok);

    ReasonGraph temporal;
    require_edge(temporal, "dawn", "noon", Relation::Before, 1000000);
    require_edge(temporal, "noon", "dusk", Relation::Before, 1000000);
    const ReasonVerdict time = reason_deduce(temporal, "dawn", "dusk");
    CHECK(time.status == ReasonStatus::Supported);
    CHECK(time.relation == Relation::Before);
    CHECK(reason_verify(temporal, time).ok);

    ReasonGraph taxonomic;
    require_edge(taxonomic, "sparrow", "bird", Relation::IsA, 1000000);
    require_edge(taxonomic, "bird", "animal", Relation::IsA, 1000000);
    const ReasonVerdict kind = reason_deduce(taxonomic, "sparrow", "animal");
    CHECK(kind.status == ReasonStatus::Supported);
    CHECK(kind.relation == Relation::IsA);
    CHECK(reason_verify(taxonomic, kind).ok);
}

void test_determinism() {
    ReasonGraph graph;
    require_edge(graph, "a", "b", Relation::Causes, 900000);
    require_edge(graph, "b", "c", Relation::Causes, 800000);
    require_edge(graph, "a", "c", Relation::Prevents, 700000);

    const ReasonVerdict baseline = reason_deduce(graph, "a", "c");
    bool certificate_stable = true;
    bool digest_stable = true;
    bool receipt_stable = true;
    const std::string baseline_receipt = reason_receipt(graph, baseline);
    for (int i = 0; i < 100; ++i) {
        const ReasonVerdict run = reason_deduce(graph, "a", "c");
        certificate_stable = certificate_stable && run.certificate == baseline.certificate;
        digest_stable = digest_stable && run.digest == baseline.digest;
        receipt_stable = receipt_stable && reason_receipt(graph, run) == baseline_receipt;
    }
    CHECK(certificate_stable);
    CHECK(digest_stable);
    CHECK(receipt_stable);
    CHECK(reason_verify(graph, baseline).ok);
}

void test_certificate_tamper() {
    ReasonGraph graph;
    require_edge(graph, "alpha", "beta", Relation::Causes, 1000000);
    require_edge(graph, "beta", "gamma", Relation::Causes, 1000000);
    const ReasonVerdict verdict = reason_deduce(graph, "alpha", "gamma");
    CHECK(reason_verify(graph, verdict).ok);

    // 1. Raw byte flip: digest no longer matches.
    std::string bad = verdict.certificate;
    const size_t conf_pos = bad.find("confidence_ppm=");
    CHECK(conf_pos != std::string::npos);
    if (conf_pos != std::string::npos) {
        const size_t value_pos = conf_pos + std::strlen("confidence_ppm=");
        bad[value_pos] = bad[value_pos] == '9' ? '8' : '9';
    }
    ReasonVerdict tampered = verdict;
    tampered.certificate = bad;
    VerifyResult result = reason_verify(graph, tampered);
    CHECK(!result.ok);
    CHECK(result.code == "digest");

    // 2. Tampered field with a recomputed digest: re-derivation must reject.
    std::string forged = verdict.certificate;
    CHECK(replace_field(&forged, "confidence_ppm", "999999"));
    forged = recompute_digest(forged);
    tampered = verdict;
    tampered.certificate = forged;
    tampered.digest = sha256_hex(body_of(forged));
    result = reason_verify(graph, tampered);
    CHECK(!result.ok);
    CHECK_MSG(result.code == "confidence" || result.code == "canonical",
              "unexpected code: " + result.code);

    // 3. Edge id tamper with a recomputed digest.
    std::string forged_edge = verdict.certificate;
    CHECK(replace_field(&forged_edge, "edge_ids", "999"));
    forged_edge = recompute_digest(forged_edge);
    tampered = verdict;
    tampered.certificate = forged_edge;
    tampered.digest = sha256_hex(body_of(forged_edge));
    result = reason_verify(graph, tampered);
    CHECK(!result.ok);

    // 4. Step line tamper with a recomputed digest.
    std::string forged_step = verdict.certificate;
    const size_t step_pos = forged_step.find("step=");
    CHECK(step_pos != std::string::npos);
    if (step_pos != std::string::npos) {
        const size_t conf = forged_step.find("|1000000|", step_pos);
        CHECK(conf != std::string::npos);
        if (conf != std::string::npos) forged_step.replace(conf, 9, "|999999|");
    }
    forged_step = recompute_digest(forged_step);
    tampered = verdict;
    tampered.certificate = forged_step;
    tampered.digest = sha256_hex(body_of(forged_step));
    result = reason_verify(graph, tampered);
    CHECK(!result.ok);

    // 5. Tampered verdict struct with an intact certificate.
    ReasonVerdict path_tampered = verdict;
    CHECK(!path_tampered.path.empty());
    if (!path_tampered.path.empty()) {
        path_tampered.path[0].path_confidence_ppm += 1;
    }
    result = reason_verify(graph, path_tampered);
    CHECK(!result.ok);
    CHECK(result.code == "path");

    // 6. Graph changed after the verdict: graph binding must fail.
    require_edge(graph, "gamma", "delta", Relation::Causes, 1000000);
    result = reason_verify(graph, verdict);
    CHECK(!result.ok);
    CHECK(result.code == "graph");
}

// ---------------------------------------------------------------------------
// Numeric guards + SHA
// ---------------------------------------------------------------------------

void test_sha256() {
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

void test_nonfinite_guards() {
    int32_t out = -1;
    CHECK(!sanitize_ppm(std::numeric_limits<double>::quiet_NaN(), &out));
    CHECK(out == -1);
    CHECK(!sanitize_ppm(std::numeric_limits<double>::infinity(), &out));
    CHECK(out == -1);
    CHECK(!sanitize_ppm(-std::numeric_limits<double>::infinity(), &out));
    CHECK(out == -1);
    CHECK(!sanitize_ppm(0.5, nullptr));

    CHECK(sanitize_ppm(500000.5, &out));
    CHECK(out == 500000);
    CHECK(sanitize_ppm(-3.0, &out));
    CHECK(out == 0);
    CHECK(sanitize_ppm(2.5e6, &out));
    CHECK(out == 1000000);

    CHECK(mul_ppm(1000000, 1000000) == 1000000);
    CHECK(mul_ppm(500000, 500000) == 250000);
    CHECK(mul_ppm(-1, 1000000) == 0);
    CHECK(mul_ppm(2000000, 2000000) == 1000000); // saturates, never wraps
}

} // namespace

int main() {
    test_relation_vocabulary();
    test_composition();
    test_transitivity();
    test_causal_negative();
    test_contradiction();
    test_hop_budget();
    test_decay_monotonic();
    test_evidence_missing();
    test_unknown_composition();
    test_cycle_handling();
    test_self_identity();
    test_no_path();
    test_below_floor();
    test_defeasible_policy();
    test_invalid_inputs();
    test_graph_canonical_determinism();
    test_family_chains();
    test_determinism();
    test_certificate_tamper();
    test_sha256();
    test_nonfinite_guards();

    std::printf("[reason_core] %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
