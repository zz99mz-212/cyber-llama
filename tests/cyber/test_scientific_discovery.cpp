// Standalone C++17 unit test for cyber_llama::scientific_discovery (R137).
// Zero external dependencies. Every fixture below is explicitly SYNTHETIC:
// hand-built integer sequences, not measurements of any real system. Nothing
// here claims quantum behaviour or physical-spacetime structure.

#include "cyber_llama/scientific_discovery.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <string>
#include <utility>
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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n",
                         file, line, expr, msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::scientific_discovery;

std::vector<Observation> make_values(std::initializer_list<int64_t> xs) {
    std::vector<Observation> out;
    for (int64_t x : xs) {
        Observation o;
        o.value = x;
        out.push_back(o);
    }
    return out;
}

Config base_config() {
    Config c;
    c.min_train = 5;
    c.holdout = 2;
    c.preregistration = "R137 synthetic fixture: families, alpha, seed fixed";
    c.seed = 137;
    return c;
}

const Hypothesis * find_kind(const Result & r, HypothesisKind kind) {
    for (const Hypothesis & h : r.hypotheses) {
        if (h.kind == kind) {
            return &h;
        }
    }
    return nullptr;
}

bool has_note(const Result & r, const std::string & note) {
    return std::find(r.notes.begin(), r.notes.end(), note) != r.notes.end();
}

// -----------------------------------------------------------------------------

void test_sha256() {
    // Known FIPS 180-4 vectors.
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex("abc") != sha256_hex("abd"));
}

void test_api_strings() {
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(discovery_status_reason(DiscoveryStatus::InsufficientData)) ==
          "NODATA:insufficient-data");
    CHECK(std::string(discovery_status_reason(DiscoveryStatus::Ambiguous)) ==
          "NODATA:ambiguous");
    CHECK(std::string(discovery_status_reason(DiscoveryStatus::Tampered)) ==
          "NODATA:tampered");
    CHECK(std::string(discovery_status_reason(DiscoveryStatus::BudgetExhausted)) ==
          "NODATA:budget-exhausted");
    CHECK(std::string(discovery_status_reason(DiscoveryStatus::Refuted)) ==
          "RED:all-candidates-refuted");
    CHECK(std::string(evidence_status_name(EvidenceStatus::ProvenRestricted)) ==
          "PROVEN_RESTRICTED");
    CHECK(std::string(hypothesis_kind_name(HypothesisKind::LinearRecurrence)) ==
          "linear_recurrence");
    CHECK(simplicity_rank(HypothesisKind::Arithmetic) <
          simplicity_rank(HypothesisKind::LinearRecurrence));
}

void test_arithmetic() {
    const Config cfg = base_config();
    const Result r = discover(make_values({5, 8, 11, 14, 17, 20, 23, 26, 29, 32}), cfg);

    CHECK(r.status == DiscoveryStatus::Ok);
    CHECK(r.best >= 0);
    CHECK(r.train_size == 8);
    CHECK(r.holdout_size == 2);
    CHECK(r.preregistered);
    CHECK(r.preregistration_hash.size() == 64);
    CHECK(r.data_sha256.size() == 64);
    CHECK(r.config_sha256.size() == 64);
    CHECK(r.nodes_evaluated > 0);
    CHECK(r.node_budget == cfg.max_nodes);

    const Hypothesis * h = find_kind(r, HypothesisKind::Arithmetic);
    CHECK(h != nullptr);
    if (h != nullptr) {
        CHECK(h->status == EvidenceStatus::ProvenRestricted);
        CHECK(h->params == std::vector<int64_t>({5, 3}));
        CHECK(h->support == 9);
        CHECK(h->constraints == 7);
        CHECK(h->e_value > 1);
        CHECK(h->p_ppm == 0); // p < 1e-6
        CHECK(h->witnesses.empty());
        CHECK(h->description.find("arithmetic") != std::string::npos);
    }

    // Finite-domain certificate: never an unbounded proof.
    CHECK(r.certificate.scope == "finite-observed-domain");
    CHECK(r.certificate.unbounded_claim == false);
    CHECK(r.certificate.holds_on_domain);
    CHECK(r.certificate.validated_indices.size() == 10);
    CHECK(r.certificate.claim.rfind("PROVEN_RESTRICTED:", 0) == 0);
    CHECK(r.certificate.claim.find("unbounded-claim=false") != std::string::npos);

    // Receipt is canonical, sealed and reproducible.
    CHECK(verify_receipt(r.receipt));
    CHECK(r.receipt.sha256.size() == 64);
    CHECK(r.receipt.canonical_json.find(
              "\"schema\":\"cyber-llama/scientific-discovery/v1\"") != std::string::npos);
    CHECK(r.receipt.canonical_json.find(
              "\"execution_class\":\"classical-cpu-deterministic\"") != std::string::npos);
    CHECK(r.receipt.canonical_json.find("\"unbounded_claim\":false") != std::string::npos);
    CHECK(has_note(r, "no-quantum-claim"));
    CHECK(has_note(r, "no-physical-spacetime-claim"));
    CHECK(has_note(r, "preregistered"));
}

void test_geometric_and_matched_control() {
    const Config cfg = base_config();
    const Result r = discover(make_values({2, 6, 18, 54, 162, 486, 1458}), cfg);

    CHECK(r.status == DiscoveryStatus::Ok);
    const Hypothesis * g = find_kind(r, HypothesisKind::Geometric);
    CHECK(g != nullptr);
    if (g != nullptr) {
        CHECK(g->status == EvidenceStatus::ProvenRestricted);
        CHECK(g->params == std::vector<int64_t>({2, 3}));
    }

    // Matched control: a shuffled all-even sequence is still all-even, so the
    // parity "invariant" is exposed as a null artifact and demoted.
    CHECK(r.control.enabled);
    CHECK(r.control.replicates == cfg.control_replicates);
    CHECK(!r.control.clean);
    CHECK(r.control.false_discoveries > 0);
    CHECK(r.control.per_kind[static_cast<size_t>(HypothesisKind::Parity)] > 0);
    const Hypothesis * p = find_kind(r, HypothesisKind::Parity);
    CHECK(p != nullptr);
    if (p != nullptr) {
        CHECK(p->status == EvidenceStatus::RejectedFdr);
    }
    CHECK(has_note(r, "matched-control-false-discovery"));
}

void test_periodic() {
    Config cfg = base_config();
    cfg.min_train = 6;
    const Result r = discover(
        make_values({3, 1, 4, 3, 1, 4, 3, 1, 4, 3, 1, 4}), cfg);

    CHECK(r.status == DiscoveryStatus::Ok);
    const Hypothesis * h = find_kind(r, HypothesisKind::Periodic);
    CHECK(h != nullptr);
    if (h != nullptr) {
        CHECK(h->status == EvidenceStatus::ProvenRestricted);
        CHECK(h->params == std::vector<int64_t>({3}));
    }
    const Hypothesis * a = find_kind(r, HypothesisKind::Arithmetic);
    CHECK(a == nullptr || a->status != EvidenceStatus::ProvenRestricted);
    CHECK(r.control.clean);
    CHECK(r.control.false_discoveries == 0);
}

void test_fibonacci_like() {
    const Result r = discover(
        make_values({1, 1, 2, 3, 5, 8, 13, 21, 34, 55}), base_config());

    CHECK(r.status == DiscoveryStatus::Ok);
    const Hypothesis * h = find_kind(r, HypothesisKind::LinearRecurrence);
    CHECK(h != nullptr);
    if (h != nullptr) {
        CHECK(h->status == EvidenceStatus::ProvenRestricted);
        CHECK(h->params == std::vector<int64_t>({1, 1}));
        CHECK(h->constraints == 4); // support 8 - 4 free parameters
    }
}

void test_linear_recurrence_order2() {
    // a_n = 2*a_{n-1} + 1*a_{n-2}
    const Result r = discover(
        make_values({1, 2, 5, 12, 29, 70, 169, 408}), base_config());

    const Hypothesis * h = find_kind(r, HypothesisKind::LinearRecurrence);
    CHECK(h != nullptr);
    if (h != nullptr) {
        CHECK(h->params == std::vector<int64_t>({2, 1}));
        CHECK(h->status == EvidenceStatus::ProvenRestricted);
    }
}

void test_null_noise_no_false_proven() {
    const Result r = discover(
        make_values({37, 5, 91, 12, 64, 3, 88, 21, 47, 9, 73, 30, 55, 18}),
        base_config());

    CHECK(r.status != DiscoveryStatus::Ok);
    for (const Hypothesis & h : r.hypotheses) {
        CHECK(h.status != EvidenceStatus::ProvenRestricted);
    }
    CHECK(r.certificate.claim.rfind("PROVEN_RESTRICTED", 0) != 0);
}

void test_witness_refutation() {
    Config cfg = base_config();
    cfg.min_train = 5;
    cfg.holdout = 1;
    const Result r = discover(make_values({1, 2, 3, 4, 5, 9}), cfg);

    CHECK(r.status == DiscoveryStatus::Refuted);
    CHECK(std::string(discovery_status_reason(r.status)) == "RED:all-candidates-refuted");
    const Hypothesis * h = find_kind(r, HypothesisKind::Arithmetic);
    CHECK(h != nullptr);
    if (h != nullptr) {
        CHECK(h->status == EvidenceStatus::Refuted);
        CHECK(h->witnesses.size() == 1);
        if (!h->witnesses.empty()) {
            CHECK(h->witnesses[0].index == 5);
            CHECK(h->witnesses[0].expected == 6);
            CHECK(h->witnesses[0].actual == 9);
        }
    }
    CHECK(r.certificate.claim.rfind("REFUTED:", 0) == 0);
}

void test_held_out_flip() {
    // Perfect arithmetic on the training prefix, one flipped held-out point.
    const Result r = discover(
        make_values({2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 36}), base_config());

    CHECK(r.train_size == 10);
    const Hypothesis * h = find_kind(r, HypothesisKind::Arithmetic);
    CHECK(h != nullptr);
    if (h != nullptr) {
        CHECK(h->status == EvidenceStatus::Refuted);
        CHECK(!h->witnesses.empty());
        if (!h->witnesses.empty()) {
            CHECK(h->witnesses[0].index >= r.train_size); // held out, not trained on
            CHECK(h->witnesses[0].expected == 35);
            CHECK(h->witnesses[0].actual == 36);
        }
    }
}

void test_budget_exhaustion() {
    Config cfg = base_config();
    cfg.max_nodes = 4;
    const Result r = discover(
        make_values({5, 8, 11, 14, 17, 20, 23, 26, 29, 32}), cfg);

    CHECK(r.status == DiscoveryStatus::BudgetExhausted);
    CHECK(r.nodes_evaluated == 4);
    CHECK(has_note(r, "budget-exhausted"));
    CHECK(verify_receipt(r.receipt));
}

void test_tamper() {
    const std::vector<Observation> data =
        make_values({5, 8, 11, 14, 17, 20, 23, 26, 29, 32});
    const Result good = discover(data, base_config());
    CHECK(verify_receipt(good.receipt));

    Config tampered_cfg = base_config();
    tampered_cfg.expected_data_sha256 = std::string(64, '0');
    const Result bad = discover(data, tampered_cfg);
    CHECK(bad.status == DiscoveryStatus::Tampered);
    CHECK(bad.hypotheses.empty());
    CHECK(has_note(bad, "tamper:expected-data-sha256-mismatch"));
    CHECK(bad.config_sha256 == good.config_sha256); // check input is not hashed

    // Matching expected hash is accepted.
    Config matching_cfg = base_config();
    matching_cfg.expected_data_sha256 = good.data_sha256;
    CHECK(discover(data, matching_cfg).status == DiscoveryStatus::Ok);

    // A mutated canonical JSON no longer verifies.
    Receipt rc = good.receipt;
    const std::string needle = "\"status\":\"OK\"";
    const size_t pos = rc.canonical_json.find(needle);
    CHECK(pos != std::string::npos);
    if (pos != std::string::npos) {
        rc.canonical_json.replace(pos, needle.size(), "\"status\":\"RED\"");
        CHECK(!verify_receipt(rc));
    }
    CHECK(!verify_receipt(Receipt{}));
}

void test_determinism() {
    const std::vector<Observation> data =
        make_values({3, 1, 4, 3, 1, 4, 3, 1, 4, 3, 1, 4, 3, 1});
    const Result a = discover(data, base_config());
    const Result b = discover(data, base_config());

    CHECK(a.receipt.canonical_json == b.receipt.canonical_json);
    CHECK(a.receipt.sha256 == b.receipt.sha256);
    CHECK(a.status == b.status);
    CHECK(a.best == b.best);
    CHECK(a.hypotheses.size() == b.hypotheses.size());
    for (size_t i = 0; i < a.hypotheses.size() && i < b.hypotheses.size(); ++i) {
        CHECK(a.hypotheses[i].kind == b.hypotheses[i].kind);
        CHECK(a.hypotheses[i].params == b.hypotheses[i].params);
        CHECK(a.hypotheses[i].status == b.hypotheses[i].status);
    }
    // A different seed changes the preregistration hash (seed is preregistered).
    Config other = base_config();
    other.seed = 138;
    CHECK(discover(data, other).preregistration_hash != a.preregistration_hash);
}

void test_insufficient_data() {
    const Result r = discover(make_values({1, 2, 3, 4, 5}), base_config());
    CHECK(r.status == DiscoveryStatus::InsufficientData);
    CHECK(r.hypotheses.empty());
    CHECK(r.best == -1);
    CHECK(verify_receipt(r.receipt));
}

void test_ambiguous_without_holdout() {
    Config cfg = base_config();
    cfg.holdout = 0;
    cfg.matched_control = true;
    const Result r = discover(make_values({1, 2, 3, 4, 5, 6, 7}), cfg);

    CHECK(r.status == DiscoveryStatus::Ambiguous);
    CHECK(r.holdout_size == 0);
    CHECK(has_note(r, "held-out-absent"));
    CHECK(!r.control.enabled); // matched control needs a held-out split
    for (const Hypothesis & h : r.hypotheses) {
        CHECK(h.status != EvidenceStatus::ProvenRestricted);
    }
    if (r.best >= 0) {
        CHECK(r.hypotheses[static_cast<size_t>(r.best)].status == EvidenceStatus::Model);
        CHECK(r.certificate.claim.rfind("MODEL:", 0) == 0);
    }
    CHECK(r.certificate.unbounded_claim == false);
}

void test_invalid_config() {
    Config bad = base_config();
    bad.min_train = 1;
    CHECK(discover(make_values({1, 2, 3, 4, 5, 6, 7}), bad).status ==
          DiscoveryStatus::InvalidArgument);

    Config tiny_alpha = base_config();
    tiny_alpha.alpha = 0.0;
    CHECK(discover(make_values({1, 2, 3, 4, 5, 6, 7}), tiny_alpha).status ==
          DiscoveryStatus::InvalidArgument);

    CHECK(discover({}, base_config()).status == DiscoveryStatus::InvalidArgument);
}

void test_multiplicity_guard() {
    // Three points: the arithmetic fit has zero constraints, the parity fit has
    // one. Neither reaches the Bonferroni threshold -> no discovery.
    Config cfg;
    cfg.min_train = 2;
    cfg.holdout = 1;
    cfg.max_period = 2;
    cfg.seed = 7;
    cfg.preregistration = "R137 weak-evidence fixture";
    const Result r = discover(make_values({2, 4, 6}), cfg);

    CHECK(r.status == DiscoveryStatus::NoInvariant);
    const Hypothesis * a = find_kind(r, HypothesisKind::Arithmetic);
    CHECK(a != nullptr);
    if (a != nullptr) {
        CHECK(a->status == EvidenceStatus::RejectedFdr);
        CHECK(a->constraints == 0);
        CHECK(a->e_value == 1);
        CHECK(a->p_ppm == 1000000);
    }
    CHECK(has_note(r, "multiplicity-guard-rejected"));
}

void test_symbolic_periodic() {
    std::vector<Observation> data;
    const int64_t vals[3] = {1, 5, 2};
    const char * syms[3] = {"a", "b", "c"};
    for (int rep = 0; rep < 4; ++rep) {
        for (int i = 0; i < 3; ++i) {
            Observation o;
            o.value = vals[i];
            o.symbol = syms[i];
            data.push_back(o);
        }
    }

    const Result r = discover(data, base_config());
    CHECK(r.status == DiscoveryStatus::Ok);
    const Hypothesis * h = find_kind(r, HypothesisKind::Periodic);
    CHECK(h != nullptr);
    if (h != nullptr) {
        CHECK(h->status == EvidenceStatus::ProvenRestricted);
        CHECK(h->params == std::vector<int64_t>({3}));
    }

    // Symbol mismatch in the held-out suffix refutes the invariant.
    data.back().symbol = "x";
    const Result bad = discover(data, base_config());
    const Hypothesis * bh = find_kind(bad, HypothesisKind::Periodic);
    CHECK(bh != nullptr);
    if (bh != nullptr) {
        CHECK(bh->status == EvidenceStatus::Refuted);
        CHECK(!bh->witnesses.empty());
        if (!bh->witnesses.empty()) {
            CHECK(bh->witnesses[0].index == 11);
        }
    }
}

void run_all() {
    test_sha256();
    test_api_strings();
    test_arithmetic();
    test_geometric_and_matched_control();
    test_periodic();
    test_fibonacci_like();
    test_linear_recurrence_order2();
    test_null_noise_no_false_proven();
    test_witness_refutation();
    test_held_out_flip();
    test_budget_exhaustion();
    test_tamper();
    test_determinism();
    test_insufficient_data();
    test_ambiguous_without_holdout();
    test_invalid_config();
    test_multiplicity_guard();
    test_symbolic_periodic();
}

} // namespace

int main() {
    run_all();
    std::printf("scientific_discovery: %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
