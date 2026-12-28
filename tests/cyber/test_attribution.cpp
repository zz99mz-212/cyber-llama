// Standalone C++17 unit test for cyber_llama::attribution (R208).
// Zero external test framework dependencies.
//
// SYNTHETIC / MODEL FIXTURE ONLY: every claim, evidence text, citation and
// masking score below is hand-written synthetic data. This is NOT a live model
// evaluation, NOT a benchmark, and NOT evidence of production LLM
// faithfulness. It exercises deterministic claim-to-evidence classification,
// citation metrics, influence proxies, matched controls, guards and receipt
// tamper detection.
//
// Classical CPU scalar prototype only: no quantum algorithm or speedup.

#include "cyber_llama/attribution.hpp"

#include <algorithm>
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

    void check(bool condition, const char * expression, const char * file,
               int line, const std::string & message = "") {
        if (condition) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line,
                         expression, message.empty() ? "" : " -- ",
                         message.c_str());
        }
    }
};

TestRunner g_runner;

#define CHECK(expr) g_runner.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) \
    g_runner.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::attribution;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

bool approximately(double a, double b, double tolerance = 1e-12) {
    if (!std::isfinite(a) || !std::isfinite(b)) return false;
    return std::fabs(a - b) <= tolerance;
}

Evidence make_evidence(const std::string & id, const std::string & text,
                       EvidenceKind kind = EvidenceKind::Retrieved,
                       const std::string & provenance = "",
                       double reliability = 1.0) {
    Evidence item;
    item.id = id;
    item.text = text;
    item.kind = kind;
    item.provenance = provenance.empty() ? ("https://example.org/" + id)
                                        : provenance;
    item.reliability = reliability;
    return item;
}

Claim make_claim(const std::string & id, const std::string & text,
                 const std::vector<std::string> & citations = {},
                 const std::string & span = "") {
    Claim claim;
    claim.id = id;
    claim.text = text;
    claim.citations = citations;
    claim.span = span;
    return claim;
}

const ClaimAttribution * find_claim(const Report & report,
                                    const std::string & id) {
    for (const ClaimAttribution & attr : report.claims) {
        if (attr.claim_id == id) return &attr;
    }
    return nullptr;
}

const Influence * find_influence(const Report & report,
                                 const std::string & id) {
    for (const Influence & influence : report.influence) {
        if (influence.evidence_id == id) return &influence;
    }
    return nullptr;
}

// ---------------------------------------------------------------------------

void test_all_supported_and_cited() {
    const std::vector<Evidence> evidence = {
        make_evidence("e1", "The Eiffel Tower is located in Paris France."),
        make_evidence("e2", "Water boils at 100 degrees Celsius at sea level.",
                      EvidenceKind::Parametric, "parametric:model-weights"),
    };
    const std::vector<Claim> claims = {
        make_claim("c1", "The Eiffel Tower is located in Paris.", {"e1"}),
        make_claim("c2", "Water boils at 100 degrees Celsius at sea level.",
                   {"e2"}),
    };
    const Report report = evaluate(claims, evidence);
    CHECK(report.status == Status::Ok);
    CHECK(report.reason == "evaluated");
    CHECK(approximately(report.metrics.faithfulness_fraction, 1.0));
    CHECK(approximately(report.metrics.support_fraction, 1.0));
    CHECK(approximately(report.metrics.citation_precision, 1.0));
    CHECK(approximately(report.metrics.citation_recall, 1.0));
    CHECK(approximately(report.metrics.citation_coverage, 1.0));
    CHECK(approximately(report.metrics.contradiction_fraction, 0.0));
    CHECK(report.metrics.missing_citation_claims == 0u);
    CHECK(report.metrics.hallucinated_claims == 0u);
    CHECK(report.metrics.conflicts == 0u);
    CHECK(report.metrics.citations == 2u);
    CHECK(report.metrics.precise_citations == 2u);
    const ClaimAttribution * c1 = find_claim(report, "c1");
    const ClaimAttribution * c2 = find_claim(report, "c2");
    CHECK(c1 != nullptr && c1->cls == ClaimClass::Supported);
    CHECK(c2 != nullptr && c2->cls == ClaimClass::Supported);
    CHECK(c1 != nullptr && approximately(c1->best_support, 1.0));
    CHECK(verify_receipt(report.receipt));
    CHECK(is_sha256_hex(report.receipt.sha256));
    CHECK(report.receipt.canonical_json.find(
              "\"schema\":\"cyber-llama.attribution.receipt\"") !=
          std::string::npos);
}

void test_missing_citation_flagged() {
    const std::vector<Evidence> evidence = {
        make_evidence("e5", "The capital of France is Paris."),
    };
    const std::vector<Claim> claims = {
        make_claim("c4", "The capital of France is Paris."),
    };
    const Report report = evaluate(claims, evidence);
    CHECK(report.status == Status::Ok);
    const ClaimAttribution * c4 = find_claim(report, "c4");
    CHECK(c4 != nullptr);
    CHECK(c4 != nullptr && c4->cls == ClaimClass::Unattributed);
    CHECK(c4 != nullptr && c4->cited == false);
    CHECK(c4 != nullptr && c4->has_supporting_evidence);
    CHECK(c4 != nullptr && c4->missing_citation);
    CHECK(c4 != nullptr && c4->supporting_evidence.size() == 1u);
    CHECK(approximately(report.metrics.faithfulness_fraction, 0.0));
    CHECK(approximately(report.metrics.citation_coverage, 0.0));
    CHECK(approximately(report.metrics.citation_recall, 0.0));
    CHECK(report.metrics.missing_citation_claims == 1u);
    CHECK(report.metrics.hallucinated_claims == 0u);
}

void test_contradictory_evidence() {
    const std::vector<Evidence> evidence = {
        make_evidence("e3", "The Eiffel Tower is not located in Paris."),
    };
    const std::vector<Claim> claims = {
        make_claim("c3", "The Eiffel Tower is located in Paris.", {"e3"}),
    };
    const Report report = evaluate(claims, evidence);
    CHECK(report.status == Status::Ok);
    const ClaimAttribution * c3 = find_claim(report, "c3");
    CHECK(c3 != nullptr && c3->cls == ClaimClass::Contradicted);
    CHECK(c3 != nullptr && c3->best_cited_contradiction > 0.0);
    CHECK(c3 != nullptr && c3->conflict == false);
    CHECK(approximately(report.metrics.contradiction_fraction, 1.0));
    CHECK(approximately(report.metrics.faithfulness_fraction, 0.0));
    CHECK(approximately(report.metrics.citation_precision, 0.0));
    CHECK(std::isnan(report.metrics.citation_recall));
    CHECK(report.metrics.precise_citations == 0u);
}

void test_conflicting_evidence() {
    const std::vector<Evidence> evidence = {
        make_evidence("e1", "The Eiffel Tower is located in Paris."),
        make_evidence("e3", "The Eiffel Tower is not located in Paris."),
    };
    const std::vector<Claim> claims = {
        make_claim("c1", "The Eiffel Tower is located in Paris.", {"e1", "e3"}),
    };
    const Report report = evaluate(claims, evidence);
    CHECK(report.status == Status::Ok);
    const ClaimAttribution * c1 = find_claim(report, "c1");
    CHECK(c1 != nullptr && c1->conflict);
    // Equal support and contradiction strength: ties fail closed to
    // Contradicted.
    CHECK(c1 != nullptr && c1->cls == ClaimClass::Contradicted);
    CHECK(report.metrics.conflicts == 1u);
    CHECK(approximately(report.metrics.citation_precision, 0.5));
    // Equal support/contradiction strength -> margin zero -> max ambiguity.
    CHECK(c1 != nullptr && approximately(c1->margin, 0.0));
    CHECK(approximately(report.metrics.uncertainty, 1.0));
}

void test_hallucinated_claim_detected() {
    const std::vector<Evidence> evidence = {
        make_evidence("e1", "The Eiffel Tower is located in Paris France."),
    };
    const std::vector<Claim> claims = {
        make_claim("c5", "The moon is made of green cheese."),
    };
    const Report report = evaluate(claims, evidence);
    CHECK(report.status == Status::Ok);
    const ClaimAttribution * c5 = find_claim(report, "c5");
    CHECK(c5 != nullptr && c5->cls == ClaimClass::Unattributed);
    CHECK(c5 != nullptr && !c5->has_supporting_evidence);
    CHECK(c5 != nullptr && !c5->missing_citation);
    CHECK(report.metrics.hallucinated_claims == 1u);
    CHECK(approximately(report.metrics.faithfulness_fraction, 0.0));
}

void test_counterfactual_masking_delta() {
    const std::vector<Evidence> evidence = {
        make_evidence("e1", "The Eiffel Tower is located in Paris."),
        make_evidence("e2", "Water boils at 100 degrees Celsius.", EvidenceKind::Parametric,
                      "parametric:model-weights"),
    };
    const std::vector<Claim> claims = {
        make_claim("c1", "The Eiffel Tower is located in Paris.", {"e1"}),
    };
    MaskObservation mask;
    mask.evidence_id = "e1";
    mask.baseline_score = 0.9;
    mask.masked_score = 0.2;
    const Report report = evaluate(claims, evidence, {mask});
    CHECK(report.status == Status::Ok);
    const Influence * e1 = find_influence(report, "e1");
    const Influence * e2 = find_influence(report, "e2");
    CHECK(e1 != nullptr && e1->observed);
    CHECK(e1 != nullptr && approximately(e1->delta, 0.7));
    CHECK(e2 != nullptr && !e2->observed);
    CHECK(e2 != nullptr && approximately(e2->delta, 0.0));
}

void test_leave_one_out_proxy() {
    const std::vector<Evidence> evidence = {
        make_evidence("e1", "The Eiffel Tower is located in Paris."),
        make_evidence("e2", "The Eiffel Tower is located in Paris."),
    };
    // Sole support: removing e1 drops best support from 1 to 0.
    {
        const std::vector<Claim> claims = {
            make_claim("c1", "The Eiffel Tower is located in Paris.", {"e1"}),
        };
        const Report report = evaluate(claims, evidence);
        const Influence * e1 = find_influence(report, "e1");
        const Influence * e2 = find_influence(report, "e2");
        CHECK(e1 != nullptr && approximately(e1->delta, 1.0));
        CHECK(e2 != nullptr && approximately(e2->delta, 0.0));
    }
    // Redundant support: removing either leaves the other at 1.
    {
        const std::vector<Claim> claims = {
            make_claim("c1", "The Eiffel Tower is located in Paris.",
                       {"e1", "e2"}),
        };
        const Report report = evaluate(claims, evidence);
        const Influence * e1 = find_influence(report, "e1");
        const Influence * e2 = find_influence(report, "e2");
        CHECK(e1 != nullptr && approximately(e1->delta, 0.0));
        CHECK(e2 != nullptr && approximately(e2->delta, 0.0));
    }
}

void test_deterministic_order_and_ties() {
    const std::vector<Evidence> evidence_a = {
        make_evidence("eb", "The Eiffel Tower is located in Paris."),
        make_evidence("ea", "The Eiffel Tower is located in Paris."),
    };
    const std::vector<Evidence> evidence_b = {evidence_a[1], evidence_a[0]};
    const std::vector<Claim> claims_a = {
        make_claim("c2", "Water boils at 100 degrees Celsius.",
                   {"e2"}, "span-2"),
        make_claim("c1", "The Eiffel Tower is located in Paris.", {"e1"}),
    };
    const std::vector<Claim> claims_b = {claims_a[1], claims_a[0]};
    const std::vector<Evidence> evidence = {
        make_evidence("e1", "The Eiffel Tower is located in Paris."),
        make_evidence("e2", "Water boils at 100 degrees Celsius."),
        make_evidence("ea", "The Eiffel Tower is located in Paris."),
        make_evidence("eb", "The Eiffel Tower is located in Paris."),
    };
    const Report first = evaluate(claims_a, evidence);
    const Report second = evaluate(claims_b, evidence);
    CHECK(first.status == Status::Ok);
    CHECK(first.receipt.sha256 == second.receipt.sha256);
    CHECK(first.receipt.canonical_json == second.receipt.canonical_json);

    // Citation list order is normalised too.
    const Report citation_one =
        evaluate({make_claim("c1", "The Eiffel Tower is located in Paris.",
                             {"e1", "ea"})},
                 evidence);
    const Report citation_two =
        evaluate({make_claim("c1", "The Eiffel Tower is located in Paris.",
                             {"ea", "e1"})},
                 evidence);
    CHECK(citation_one.receipt.sha256 == citation_two.receipt.sha256);

    // Equal-strength support: the lexicographically smaller id wins the pair,
    // and the full evidence list is sorted.
    const Report tied = evaluate(
        {make_claim("c1", "The Eiffel Tower is located in Paris.")},
        evidence_b);
    const ClaimAttribution * c1 = find_claim(tied, "c1");
    CHECK(c1 != nullptr);
    CHECK(c1 != nullptr && c1->supporting_evidence.size() == 2u);
    CHECK(c1 != nullptr && c1->supporting_evidence[0] == "ea");
    CHECK(c1 != nullptr && c1->supporting_evidence[1] == "eb");
    bool best_pair_is_ea = false;
    for (const PairAttribution & pair : tied.pairs) {
        if (pair.claim_id == "c1" && pair.relation == Relation::Support &&
            pair.evidence_id == "ea") {
            best_pair_is_ea = true;
        }
    }
    CHECK(best_pair_is_ea);
}

void test_reliability_weighting() {
    const std::vector<Evidence> evidence = {
        make_evidence("e1", "The Eiffel Tower is located in Paris.", EvidenceKind::Retrieved,
                      "https://example.org/e1", 0.5),
    };
    const std::vector<Claim> claims = {
        make_claim("c1", "The Eiffel Tower is located in Paris.", {"e1"}),
    };
    const Report report = evaluate(claims, evidence);
    const ClaimAttribution * c1 = find_claim(report, "c1");
    CHECK(c1 != nullptr && c1->cls == ClaimClass::Supported);
    CHECK(c1 != nullptr && approximately(c1->best_support, 0.5));
    CHECK(approximately(report.metrics.citation_precision, 1.0));
}

void test_guards_and_typed_absence() {
    const std::vector<Evidence> evidence = {
        make_evidence("e1", "The Eiffel Tower is located in Paris."),
    };
    const std::vector<Claim> claims = {
        make_claim("c1", "The Eiffel Tower is located in Paris.", {"e1"}),
    };

    // Empty input is typed absence, never a zero or a pass.
    {
        const Report report = evaluate({}, evidence);
        CHECK(report.status == Status::NoData);
        CHECK(report.reason == "no-claims");
        CHECK(status_token(report.status, report.reason) == "NODATA:no-claims");
        CHECK(verify_receipt(report.receipt));
    }
    {
        const Report report = evaluate(claims, {});
        CHECK(report.status == Status::NoData);
        CHECK(report.reason == "no-evidence");
    }

    // Malformed / unmatched / non-finite / tamper are typed RED.
    {
        Evidence bad = evidence[0];
        bad.content_sha256 = sha256_hex("different text");
        const Report report = evaluate(claims, {bad});
        CHECK(report.status == Status::Rejected);
        CHECK(report.reason == "tamper");
        CHECK(status_token(report.status, report.reason) == "RED:tamper");
        CHECK(verify_receipt(report.receipt));
    }
    {
        const Report report =
            evaluate({make_claim("c1", "The Eiffel Tower is located in Paris.",
                                 {"missing"})},
                     evidence);
        CHECK(report.status == Status::Rejected);
        CHECK(report.reason == "unmatched-citation");
    }
    {
        const Report report = evaluate(claims, {evidence[0], evidence[0]});
        CHECK(report.status == Status::Rejected);
        CHECK(report.reason == "duplicate-evidence-id");
    }
    {
        Evidence bad = evidence[0];
        bad.reliability = kNaN;
        const Report report = evaluate(claims, {bad});
        CHECK(report.status == Status::Rejected);
        CHECK(report.reason == "nonfinite-reliability");
    }
    {
        Evidence bad = evidence[0];
        bad.reliability = 1.5;
        const Report report = evaluate(claims, {bad});
        CHECK(report.status == Status::Rejected);
        CHECK(report.reason == "reliability-range");
    }
    {
        Evidence bad = evidence[0];
        bad.provenance.clear();
        const Report report = evaluate(claims, {bad});
        CHECK(report.status == Status::Rejected);
        CHECK(report.reason == "missing-provenance");
    }
    {
        MaskObservation mask;
        mask.evidence_id = "e1";
        mask.baseline_score = kNaN;
        mask.masked_score = 0.1;
        const Report report = evaluate(claims, evidence, {mask});
        CHECK(report.status == Status::Rejected);
        CHECK(report.reason == "nonfinite-mask-score");
    }
    {
        MaskObservation mask;
        mask.evidence_id = "missing";
        mask.baseline_score = 0.5;
        mask.masked_score = 0.1;
        const Report report = evaluate(claims, evidence, {mask});
        CHECK(report.status == Status::Rejected);
        CHECK(report.reason == "unmatched-mask-evidence");
    }
    {
        const Report report =
            evaluate({make_claim("c1", "The Eiffel Tower is located in Paris.",
                                 {"e1", "e1"})},
                     evidence);
        CHECK(report.status == Status::Rejected);
        CHECK(report.reason == "duplicate-citation");
    }
    {
        const Report report =
            evaluate({make_claim("c1", "It is the.")}, evidence);
        CHECK(report.status == Status::Rejected);
        CHECK(report.reason == "empty-claim-content");
    }
    {
        Config bad;
        bad.support_threshold = 0.2;
        bad.conflict_threshold = 0.8;
        const Report report = evaluate(claims, evidence, {}, bad);
        CHECK(report.status == Status::Rejected);
        CHECK(report.reason == "invalid-config-threshold-range");
    }
}

void test_receipt_tamper_detection() {
    const std::vector<Evidence> evidence = {
        make_evidence("e1", "The Eiffel Tower is located in Paris."),
    };
    const std::vector<Claim> claims = {
        make_claim("c1", "The Eiffel Tower is located in Paris.", {"e1"}),
    };
    const Report report = evaluate(claims, evidence);
    CHECK(verify_receipt(report.receipt));

    Receipt tampered_payload = report.receipt;
    tampered_payload.canonical_json.push_back(' ');
    CHECK(!verify_receipt(tampered_payload));

    Receipt tampered_digest = report.receipt;
    tampered_digest.sha256.back() =
        tampered_digest.sha256.back() == '0' ? '1' : '0';
    CHECK(!verify_receipt(tampered_digest));

    Receipt wrong_version = report.receipt;
    wrong_version.version = 999u;
    CHECK(!verify_receipt(wrong_version));

    Receipt malformed_digest = report.receipt;
    malformed_digest.sha256 = "not-a-digest";
    CHECK(!verify_receipt(malformed_digest));

    Receipt no_schema = report.receipt;
    no_schema.canonical_json = "{}";
    CHECK(!verify_receipt(no_schema));
}

void test_matched_controls() {
    const std::vector<Evidence> evidence = {
        make_evidence("e1", "The Eiffel Tower is located in Paris."),
        make_evidence("e2", "Water boils at 100 degrees Celsius."),
        make_evidence("e3", "The capital of France is Paris."),
    };
    const std::vector<Claim> claims = {
        make_claim("c1", "The Eiffel Tower is located in Paris.", {"e1"}),
        make_claim("c2", "Water boils at 100 degrees Celsius.", {"e2"}),
        make_claim("c3", "The capital of France is Paris.", {"e3"}),
    };
    const Report report = evaluate(claims, evidence);
    CHECK(report.status == Status::Ok);
    CHECK(approximately(report.metrics.faithfulness_fraction, 1.0));
    CHECK(approximately(report.controls.no_citation.faithfulness_fraction, 0.0));
    CHECK(report.controls.no_citation.cited_claims == 0u);
    CHECK(report.controls.random_citation.claims == report.metrics.claims);
    CHECK(report.controls.random_citation.citations ==
          report.metrics.citations);
    CHECK(approximately(report.controls.faithfulness_delta,
                        report.metrics.faithfulness_fraction -
                            report.controls.random_citation.faithfulness_fraction));
    CHECK(report.controls.random_citation.faithfulness_fraction <
          report.metrics.faithfulness_fraction);

    // The random control is deterministic: same seed, same result.
    const Report again = evaluate(claims, evidence);
    CHECK(again.receipt.sha256 == report.receipt.sha256);
    CHECK(approximately(again.controls.random_citation.faithfulness_fraction,
                        report.controls.random_citation.faithfulness_fraction));

    // A different seed changes the random control (the no-citation control is
    // seed independent).
    Config other_seed;
    other_seed.control_seed = 12345u;
    const Report reseeded = evaluate(claims, evidence, {}, other_seed);
    CHECK(reseeded.receipt.sha256 != report.receipt.sha256);
    CHECK(approximately(reseeded.controls.no_citation.faithfulness_fraction,
                        0.0));

    // Controls can be disabled; their metrics are then typed absence.
    Config no_controls;
    no_controls.run_controls = false;
    const Report bare = evaluate(claims, evidence, {}, no_controls);
    CHECK(std::isnan(bare.controls.faithfulness_delta));
    CHECK(std::isnan(bare.controls.random_citation.faithfulness_fraction));
}

void test_labels_and_status_helpers() {
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(scope_note()).find("quantum") != std::string::npos);
    // SHA-256 known-answer test (FIPS 180-4, "abc").
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(is_sha256_hex(sha256_hex("")));
    CHECK(!is_sha256_hex("ABC"));
    CHECK(!is_sha256_hex(""));
    CHECK(std::string(evidence_kind_name(EvidenceKind::Retrieved)) ==
          "retrieved");
    CHECK(std::string(evidence_kind_name(EvidenceKind::Parametric)) ==
          "parametric");
    CHECK(std::string(relation_name(Relation::Support)) == "support");
    CHECK(std::string(claim_class_name(ClaimClass::Unattributed)) ==
          "unattributed");
    CHECK(status_token(Status::Ok, "anything") == "OBSERVED");
    CHECK(status_token(Status::NoData, "no-claims") == "NODATA:no-claims");
    CHECK(status_token(Status::Rejected, "") == "RED:unspecified");
    CHECK(std::string(status_name(Status::Ok)) == "Ok");
}

}  // namespace

int main() {
    std::fprintf(stdout,
                 "R208 attribution/faithfulness unit test (synthetic fixtures, "
                 "classical CPU, no quantum)\n");
    test_all_supported_and_cited();
    test_missing_citation_flagged();
    test_contradictory_evidence();
    test_conflicting_evidence();
    test_hallucinated_claim_detected();
    test_counterfactual_masking_delta();
    test_leave_one_out_proxy();
    test_deterministic_order_and_ties();
    test_reliability_weighting();
    test_guards_and_typed_absence();
    test_receipt_tamper_detection();
    test_matched_controls();
    test_labels_and_status_helpers();
    std::fprintf(stdout, "checks: %d passed, %d failed\n", g_runner.passed,
                 g_runner.failed);
    return g_runner.failed == 0 ? 0 : 1;
}
