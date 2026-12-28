// SYNTHETIC unit tests for cyber_llama::reason_modes (R248 prototype).
// Clean-room C++17; classical CPU only; no model, no llama/ggml link, no
// external data. All fixtures below are hand-authored synthetic examples used
// to exercise bounded contracts, not open-domain competence claims.

#include "cyber_llama/reason_modes.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::reason_modes;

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

template <typename T>
bool has_string(const std::vector<T> & values, const std::string & needle) {
    for (const auto & v : values)
        if (v == needle) return true;
    return false;
}

bool has_witness_kind(const std::vector<Witness> & ws, const std::string & kind) {
    for (const auto & w : ws)
        if (w.kind == kind) return true;
    return false;
}

Provenance prov(const std::string & source, const std::string & anchor) {
    Provenance p;
    p.source = source;
    p.anchor = anchor;
    return p;
}

// ---------------------------------------------------------------------------
// Shared contract
// ---------------------------------------------------------------------------

void test_shared_contract() {
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(status_reason(Status::Ok)) == "OK");
    CHECK(std::string(status_reason(Status::Underdetermined)) ==
          "NODATA:underdetermined");
    CHECK(std::string(status_reason(Status::Conflict)) ==
          "RED:unresolved-conflict");
    CHECK(std::string(status_reason(Status::InsufficientEvidence)) ==
          "NODATA:insufficient-structural-evidence");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(literal_key({"p", false}) == "p");
    CHECK(literal_key({"p", true}) == "!p");

    Receipt r;
    r.canonical_json = "{\"x\":1}";
    r.sha256 = sha256_hex(r.canonical_json);
    CHECK(verify_receipt(r));
    r.canonical_json = "{\"x\":2}";
    CHECK(!verify_receipt(r));
    Receipt empty;
    CHECK(!verify_receipt(empty));
}

// ---------------------------------------------------------------------------
// Abduction
// ---------------------------------------------------------------------------

void test_abduction_ranking_and_control() {
    AbductionProblem p;
    p.observations.push_back({"street_wet", prov("sensor", "rain#1")});
    p.abducibles.push_back({"a_low", 1, 100000, prov("prior", "a_low#p")});
    p.abducibles.push_back({"z_high", 1, 900000, prov("prior", "z_high#p")});
    AbductionRule ra;
    ra.id = "r_low";
    ra.premises = {"a_low"};
    ra.conclusion = "street_wet";
    ra.strength_ppm = 800000;
    ra.provenance = prov("rule-store", "r_low#1");
    p.rules.push_back(ra);
    AbductionRule rz;
    rz.id = "r_high";
    rz.premises = {"z_high"};
    rz.conclusion = "street_wet";
    rz.strength_ppm = 700000;
    rz.provenance = prov("rule-store", "r_high#1");
    p.rules.push_back(rz);

    AbductionConfig cfg;
    cfg.max_assumptions = 2;
    cfg.matched_control = true;
    AbductionResult r = abduce(p, cfg);
    CHECK(r.status == Status::Ok);
    CHECK(r.best == 0);
    CHECK(!r.explanations.empty());
    CHECK(r.explanations[0].assumptions == std::vector<std::string>{"z_high"});
    CHECK(r.explanations[0].parsimony_cost == 1);
    CHECK(r.explanations[0].prior_support_ppm == 900000);
    CHECK(r.explanations[0].rule_support_ppm == 700000);
    CHECK(has_string(r.explanations[0].fired_rules, std::string("r_high")));
    CHECK(has_string(r.explanations[0].closure, std::string("street_wet")));
    CHECK(!r.explanations[0].assumption_provenance.empty());
    CHECK(r.explanations[0].assumption_provenance[0].anchor == "z_high#p");
    CHECK(r.certificate.mode == "abduction");
    CHECK(r.certificate.finite_domain_only);
    CHECK(!r.certificate.unbounded_claim);
    CHECK(verify_abduction_result(r));
    CHECK(verify_receipt(r.receipt));

    // Matched naive baseline picks lexicographically first consistent subset
    // (a_low) ignoring prior evidence, so it must disagree with the engine.
    CHECK(r.control.enabled);
    CHECK(r.control.baseline_ran);
    CHECK(r.control.baseline_would_accept);
    CHECK(!r.control.baseline_agrees);
    CHECK(r.control.baseline_name.find("ignores-parsimony-prior") !=
          std::string::npos);

    // Determinism + digest tamper checks.
    AbductionResult r2 = abduce(p, cfg);
    CHECK(r.receipt.sha256 == r2.receipt.sha256);
    CHECK(canonical_abduction_result(r) == canonical_abduction_result(r2));

    AbductionConfig good_digest = cfg;
    good_digest.expected_input_sha256 = r.input_sha256;
    AbductionResult r3 = abduce(p, good_digest);
    CHECK(r3.status == Status::Ok);
    CHECK(r3.input_sha256 == r.input_sha256);

    AbductionConfig bad_digest = cfg;
    bad_digest.expected_input_sha256 = "deadbeef";
    AbductionResult r4 = abduce(p, bad_digest);
    CHECK(r4.status == Status::Tampered);
    CHECK(std::string(status_reason(r4.status)) == "NODATA:tampered");
    CHECK(verify_abduction_result(r4));
    CHECK(has_witness_kind(r4.certificate.witnesses, "tamper"));

    AbductionResult r_tamper = r;
    r_tamper.best = 7;
    CHECK(!verify_abduction_result(r_tamper));
    AbductionResult r_tamper2 = r;
    r_tamper2.receipt.sha256[0] =
        (r_tamper2.receipt.sha256[0] == 'a') ? 'b' : 'a';
    CHECK(!verify_abduction_result(r_tamper2));
}

void test_abduction_consistency_and_absence() {
    AbductionProblem p;
    p.observations.push_back({"p", prov("obs", "p#1")});
    p.known_facts.push_back("bad");
    p.abducibles.push_back({"a", 1, 900000, prov("prior", "a")});
    p.abducibles.push_back({"z", 2, 100000, prov("prior", "z")});
    p.exclusions.push_back({"a", "bad", prov("constraint", "excl#1")});
    AbductionRule ra{"r_a", {"a"}, "p", 1000000, prov("rule", "r_a")};
    AbductionRule rz{"r_z", {"z"}, "p", 1000000, prov("rule", "r_z")};
    p.rules.push_back(ra);
    p.rules.push_back(rz);
    AbductionConfig cfg;
    cfg.max_assumptions = 2;
    AbductionResult r = abduce(p, cfg);
    CHECK(r.status == Status::Ok);
    CHECK(r.best == 0);
    CHECK(r.rejected_inconsistent >= 1);
    CHECK(r.explanations[0].assumptions == std::vector<std::string>{"z"});

    // Underdetermined: two equal-rank explanations.
    AbductionProblem u;
    u.observations.push_back({"q", prov("obs", "q#1")});
    u.abducibles.push_back({"x", 1, 500000, prov("prior", "x")});
    u.abducibles.push_back({"y", 1, 500000, prov("prior", "y")});
    u.rules.push_back({"r_x", {"x"}, "q", 1000000, prov("rule", "r_x")});
    u.rules.push_back({"r_y", {"y"}, "q", 1000000, prov("rule", "r_y")});
    AbductionConfig cfg_u;
    cfg_u.max_assumptions = 1;
    AbductionResult ru = abduce(u, cfg_u);
    CHECK(ru.status == Status::Underdetermined);
    CHECK(std::string(status_reason(ru.status)) == "NODATA:underdetermined");
    CHECK(ru.best == -1);
    CHECK(ru.explanations.size() == 2u);
    CHECK(has_witness_kind(ru.certificate.witnesses, "ambiguous-best"));
    CHECK(ru.control.baseline_would_accept);
    CHECK(!ru.control.baseline_agrees);
    CHECK(verify_abduction_result(ru));

    // No consistent explanation.
    AbductionProblem n;
    n.observations.push_back({"missing", prov("obs", "missing#1")});
    n.abducibles.push_back({"x", 1, 500000, prov("prior", "x")});
    AbductionResult rn = abduce(n, cfg);
    CHECK(rn.status == Status::NoExplanation);
    CHECK(std::string(status_reason(rn.status)) ==
          "NODATA:no-consistent-explanation");
    CHECK(rn.best == -1);
    CHECK(verify_abduction_result(rn));

    // Search budget guard.
    AbductionConfig small = cfg;
    small.max_search_nodes = 1;
    AbductionResult rb = abduce(n, small);
    CHECK(rb.status == Status::BudgetExhausted);
    CHECK(std::string(status_reason(rb.status)) == "NODATA:budget-exhausted");
    CHECK(verify_abduction_result(rb));

    // Invalid input.
    AbductionProblem dup = p;
    dup.abducibles.push_back({"a", 1, 500000, prov("prior", "dup")});
    AbductionResult ri = abduce(dup, cfg);
    CHECK(ri.status == Status::InvalidArgument);
    CHECK(verify_abduction_result(ri));
}

// ---------------------------------------------------------------------------
// Counterfactual
// ---------------------------------------------------------------------------

CausalModel chain_model() {
    CausalModel m;
    m.nodes.push_back({"Z", true, 2, prov("exo", "Z#1")});
    m.nodes.push_back({"K", true, 1, prov("exo", "K#1")});
    m.nodes.push_back({"X", false, 0, {}});
    m.nodes.push_back({"Y", false, 0, {}});
    CausalMechanism mx;
    mx.target = "X";
    mx.op = CausalOp::Sum;
    mx.inputs = {"Z", "K"};
    mx.provenance = prov("eq", "eq_X#1");
    CausalMechanism my;
    my.target = "Y";
    my.op = CausalOp::Product;
    my.inputs = {"X", "Z"};
    my.provenance = prov("eq", "eq_Y#1");
    m.mechanisms.push_back(mx);
    m.mechanisms.push_back(my);
    return m;
}

void test_counterfactual_chain_and_control() {
    CausalModel m = chain_model();
    std::vector<Intervention> iv = {
        {"X", 5, prov("policy", "do_X#1")}};
    CounterfactualConfig cfg;
    CounterfactualResult r = evaluate_counterfactual(m, iv, cfg);
    CHECK(r.status == Status::Ok);
    CHECK(r.incoming_edges_removed == 2u);
    CHECK(r.values.size() == 4u);
    auto find_val = [&](const std::string & name) -> const CausalValue * {
        for (const auto & v : r.values)
            if (v.variable == name) return &v;
        return nullptr;
    };
    const CausalValue * vx = find_val("X");
    const CausalValue * vy = find_val("Y");
    const CausalValue * vz = find_val("Z");
    CHECK(vx != nullptr && vy != nullptr && vz != nullptr);
    if (vx && vy && vz) {
        CHECK(vx->factual == 3 && vx->counterfactual == 5);
        CHECK(vy->factual == 6 && vy->counterfactual == 10);
        CHECK(vz->factual == 2 && vz->counterfactual == 2);
        CHECK(vx->provenance.anchor == "eq_X#1");
    }
    CHECK(r.changes.size() == 2u);
    CHECK(has_witness_kind(r.changes, "change"));
    CHECK(r.certificate.mode == "counterfactual");
    CHECK(has_witness_kind(r.certificate.witnesses, "intervention"));
    CHECK(verify_counterfactual_result(r));
    // Naive local override only changes X, missing propagated Y.
    CHECK(r.control.enabled && r.control.baseline_ran);
    CHECK(!r.control.baseline_agrees);
    CHECK(r.control.baseline_would_accept);

    CounterfactualResult r2 = evaluate_counterfactual(m, iv, cfg);
    CHECK(r.receipt.sha256 == r2.receipt.sha256);

    // No downstream effect: baseline agrees.
    CausalModel single;
    single.nodes.push_back({"A", false, 0, {}});
    CausalMechanism ma;
    ma.target = "A";
    ma.op = CausalOp::Constant;
    ma.constant = 1;
    ma.provenance = prov("eq", "eq_A");
    single.mechanisms.push_back(ma);
    std::vector<Intervention> iv2 = {{"A", 5, prov("policy", "do_A")}};
    CounterfactualResult r3 = evaluate_counterfactual(single, iv2, cfg);
    CHECK(r3.status == Status::Ok);
    CHECK(r3.changes.size() == 1u);
    CHECK(r3.control.baseline_ran);
    CHECK(r3.control.baseline_agrees);

    CounterfactualConfig bad = cfg;
    bad.expected_input_sha256 = "0000";
    CounterfactualResult rt = evaluate_counterfactual(m, iv, bad);
    CHECK(rt.status == Status::Tampered);
    CHECK(verify_counterfactual_result(rt));

    CounterfactualResult tampered = r;
    tampered.incoming_edges_removed = 99;
    CHECK(!verify_counterfactual_result(tampered));
}

void test_counterfactual_cycles_and_errors() {
    CounterfactualConfig cfg;
    CausalModel cyclic;
    cyclic.nodes.push_back({"A", false, 0, {}});
    cyclic.nodes.push_back({"B", false, 0, {}});
    CausalMechanism ma{"A", CausalOp::Copy, {"B"}, 0, prov("eq", "a")};
    CausalMechanism mb{"B", CausalOp::Copy, {"A"}, 0, prov("eq", "b")};
    cyclic.mechanisms.push_back(ma);
    cyclic.mechanisms.push_back(mb);
    CounterfactualResult rc = evaluate_counterfactual(cyclic, {}, cfg);
    CHECK(rc.status == Status::Unidentifiable);
    CHECK(std::string(status_reason(rc.status)) == "NODATA:unidentifiable");
    CHECK(has_witness_kind(rc.certificate.witnesses, "unidentifiable"));
    bool cycle_witness = false;
    for (const auto & w : rc.certificate.witnesses)
        if (w.kind == "unidentifiable" && w.key == "cycle") cycle_witness = true;
    CHECK(cycle_witness);
    CHECK(verify_counterfactual_result(rc));

    // Missing structural equation.
    CausalModel missing;
    missing.nodes.push_back({"A", false, 0, {}});
    CounterfactualResult rm = evaluate_counterfactual(missing, {}, cfg);
    CHECK(rm.status == Status::Unidentifiable);
    bool missing_witness = false;
    for (const auto & w : rm.certificate.witnesses)
        if (w.key == "missing-mechanism") missing_witness = true;
    CHECK(missing_witness);

    // Duplicate mechanism target is inconsistent.
    CausalModel dup = chain_model();
    dup.mechanisms.push_back(dup.mechanisms[0]);
    CounterfactualResult ri = evaluate_counterfactual(dup, {}, cfg);
    CHECK(ri.status == Status::Inconsistent);
    CHECK(std::string(status_reason(ri.status)) == "RED:inconsistent");

    // Conflicting duplicate interventions.
    std::vector<Intervention> conflict = {
        {"X", 1, {}}, {"X", 2, {}}};
    CounterfactualResult rconf = evaluate_counterfactual(chain_model(), conflict, cfg);
    CHECK(rconf.status == Status::Inconsistent);

    // Invalid argument: missing intervention variable.
    std::vector<Intervention> bad = {{"NOPE", 1, {}}};
    CounterfactualResult rbad = evaluate_counterfactual(chain_model(), bad, cfg);
    CHECK(rbad.status == Status::InvalidArgument);
}

// ---------------------------------------------------------------------------
// Analogy
// ---------------------------------------------------------------------------

AnalogyGraph two_candidate_target(bool with_edge) {
    AnalogyGraph g;
    g.nodes.push_back({"p0", "pred", prov("kb", "p0")});
    g.nodes.push_back({"p1", "pred", prov("kb", "p1")});
    g.nodes.push_back({"q0", "prey", prov("kb", "q0")});
    g.nodes.push_back({"q1", "prey", prov("kb", "q1")});
    if (with_edge)
        g.edges.push_back({"p1", "q1", "hunts", prov("kb", "edge#hunts")});
    return g;
}

AnalogyGraph source_pred_prey() {
    AnalogyGraph g;
    g.nodes.push_back({"s0", "pred", prov("base", "s0")});
    g.nodes.push_back({"s1", "prey", prov("base", "s1")});
    g.edges.push_back({"s0", "s1", "hunts", prov("base", "s_edge")});
    return g;
}

void test_analogy_mapping_and_control() {
    AnalogyGraph src = source_pred_prey();
    AnalogyGraph tgt = two_candidate_target(true);
    AnalogyConfig cfg;
    AnalogyResult r = evaluate_analogy(src, tgt, cfg);
    CHECK(r.status == Status::Ok);
    CHECK(r.best == 0);
    CHECK(r.mappings_enumerated == 4u);
    CHECK(!r.candidates.empty());
    if (!r.candidates.empty()) {
        const auto & m = r.candidates[0];
        CHECK(m.pairs.size() == 2u);
        CHECK(m.preserved_edges == 1u);
        CHECK(m.unmatched_source_edges == 0u);
        CHECK(m.relation_conflicts == 0u);
        CHECK(m.similarity_ppm == 1000000);
        bool s0_to_p1 = false;
        for (const auto & p : m.pairs)
            if (p.source == "s0" && p.target == "p1") s0_to_p1 = true;
        CHECK(s0_to_p1);
    }
    CHECK(r.certificate.mode == "analogy");
    CHECK(r.certificate.finite_domain_only);
    CHECK(verify_analogy_result(r));
    // Naive greedy picks p0/q0 (sorted order), misses the edge, is rejected.
    CHECK(r.control.enabled && r.control.baseline_ran);
    CHECK(!r.control.baseline_would_accept);
    CHECK(!r.control.baseline_agrees);

    AnalogyResult r2 = evaluate_analogy(src, tgt, cfg);
    CHECK(r.receipt.sha256 == r2.receipt.sha256);

    AnalogyConfig bad = cfg;
    bad.expected_input_sha256 = "ffff";
    AnalogyResult rt = evaluate_analogy(src, tgt, bad);
    CHECK(rt.status == Status::Tampered);
    CHECK(verify_analogy_result(rt));

    AnalogyResult tampered = r;
    tampered.best = 9;
    CHECK(!verify_analogy_result(tampered));
}

void test_analogy_insufficient_and_conflicts() {
    AnalogyConfig cfg;
    // No edges: type-compatible nodes exist but structural evidence is absent.
    AnalogyGraph src;
    src.nodes.push_back({"a", "thing", prov("base", "a")});
    AnalogyGraph tgt;
    tgt.nodes.push_back({"b", "thing", prov("kb", "b")});
    AnalogyResult r = evaluate_analogy(src, tgt, cfg);
    CHECK(r.status == Status::InsufficientEvidence);
    CHECK(std::string(status_reason(r.status)) ==
          "NODATA:insufficient-structural-evidence");
    CHECK(r.best == -1);
    CHECK(r.mappings_enumerated == 1u);
    CHECK(has_witness_kind(r.certificate.witnesses, "gate-reject"));
    CHECK(verify_analogy_result(r));

    // Relation conflict: edge exists between mapped endpoints but wrong label.
    // Distinct endpoint types force the single intended mapping.
    AnalogyGraph s2;
    s2.nodes.push_back({"a", "pred", {}});
    s2.nodes.push_back({"b", "prey", {}});
    s2.edges.push_back({"a", "b", "eats", prov("base", "e")});
    AnalogyGraph t2;
    t2.nodes.push_back({"x", "pred", {}});
    t2.nodes.push_back({"y", "prey", {}});
    t2.edges.push_back({"x", "y", "chases", prov("kb", "f")});
    AnalogyConfig loose = cfg;
    loose.min_preserved_edges = 0;
    loose.min_similarity_ppm = 0;
    loose.max_relation_conflicts = 0;
    AnalogyResult r2 = evaluate_analogy(s2, t2, loose);
    CHECK(r2.status == Status::InsufficientEvidence);
    CHECK(r2.best == -1);
    CHECK(r2.mappings_enumerated == 1u);
    bool conflict_witness = false;
    for (const auto & c : r2.candidates)
        if (has_witness_kind(c.conflicts, "relation-conflict")) conflict_witness = true;
    CHECK(conflict_witness);
    CHECK(verify_analogy_result(r2));

    // Type mismatch: no candidate mapping at all.
    AnalogyGraph s3;
    s3.nodes.push_back({"a", "pred", {}});
    AnalogyGraph t3;
    t3.nodes.push_back({"b", "prey", {}});
    AnalogyResult r3 = evaluate_analogy(s3, t3, cfg);
    CHECK(r3.status == Status::InsufficientEvidence);
    CHECK(r3.mappings_enumerated == 0u);
    CHECK(has_witness_kind(r3.certificate.witnesses, "type-mismatch"));

    // Extra target edge is reported but does not invent source facts.
    AnalogyGraph s4;
    s4.nodes.push_back({"a", "thing", {}});
    s4.nodes.push_back({"b", "thing", {}});
    s4.edges.push_back({"a", "b", "eats", {}});
    AnalogyGraph t4;
    t4.nodes.push_back({"x", "thing", {}});
    t4.nodes.push_back({"y", "thing", {}});
    t4.edges.push_back({"x", "y", "eats", {}});
    t4.edges.push_back({"x", "y", "chases", {}});
    AnalogyResult r4 = evaluate_analogy(s4, t4, cfg);
    CHECK(r4.status == Status::Ok);
    if (!r4.candidates.empty()) {
        CHECK(r4.candidates[0].preserved_edges == 1u);
        CHECK(r4.candidates[0].unmatched_target_edges == 1u);
        CHECK(r4.candidates[0].relation_conflicts == 0u);
    }
}

// ---------------------------------------------------------------------------
// Defeasible
// ---------------------------------------------------------------------------

void test_defeasible_exception_override_conflict() {
    DefeasibleProblem p;
    p.facts.push_back({"f_bird", {"bird", false}, 5, prov("kb", "bird#1")});
    p.facts.push_back({"f_peng", {"penguin", false}, 5, prov("kb", "peng#1")});
    DefeasibleRule fly;
    fly.id = "r_fly";
    fly.premises = {{"bird", false}};
    fly.exceptions = {{"penguin", false}};
    fly.conclusion = {"flies", false};
    fly.priority = 10;
    fly.provenance = prov("rules", "fly#1");
    p.rules.push_back(fly);
    DefeasibleConfig cfg;
    DefeasibleResult r = evaluate_defeasible(p, cfg);
    CHECK(r.status == Status::Ok);
    CHECK(r.converged);
    CHECK(r.accepted.size() == 2u);
    bool has_fly = false;
    for (const auto & c : r.accepted) {
        if (c.literal.atom == "flies") has_fly = true;
        CHECK(!c.support_provenance.empty());
    }
    CHECK(!has_fly);
    CHECK(has_string(r.suppressed_rules, std::string("r_fly")));
    CHECK(has_witness_kind(r.certificate.witnesses, "rule-suppressed"));
    CHECK(verify_defeasible_result(r));
    // Naive closure ignores exceptions and would accept flies.
    CHECK(r.control.enabled && r.control.baseline_ran);
    CHECK(r.control.baseline_would_accept);
    CHECK(!r.control.baseline_agrees);

    // Preference override: higher priority fact beats lower priority opposite.
    DefeasibleProblem q;
    q.facts.push_back({"f_low", {"p", false}, 1, prov("kb", "p#low")});
    q.facts.push_back({"f_high", {"p", true}, 5, prov("kb", "p#high")});
    DefeasibleResult rq = evaluate_defeasible(q, cfg);
    CHECK(rq.status == Status::Ok);
    CHECK(rq.accepted.size() == 1u);
    if (!rq.accepted.empty()) {
        CHECK(literal_key(rq.accepted[0].literal) == "!p");
        CHECK(rq.accepted[0].priority == 5);
        CHECK(rq.accepted[0].support_ids == std::vector<std::string>{"f_high"});
        CHECK(rq.accepted[0].support_provenance[0].anchor == "p#high");
    }
    CHECK(has_witness_kind(rq.certificate.witnesses, "preference-override"));
    CHECK(verify_defeasible_result(rq));

    // Equal priority unresolved conflict.
    DefeasibleProblem c;
    c.facts.push_back({"f_a", {"p", false}, 5, prov("kb", "a")});
    c.facts.push_back({"f_b", {"p", true}, 5, prov("kb", "b")});
    DefeasibleResult rc = evaluate_defeasible(c, cfg);
    CHECK(rc.status == Status::Conflict);
    CHECK(std::string(status_reason(rc.status)) == "RED:unresolved-conflict");
    CHECK(rc.accepted.empty());
    CHECK(has_witness_kind(rc.certificate.witnesses, "unresolved-conflict"));
    CHECK(verify_defeasible_result(rc));

    // Dynamic derived exception retracts an intermediate conclusion.
    DefeasibleProblem dyn;
    dyn.facts.push_back({"f_seed", {"seed", false}, 5, prov("kb", "seed")});
    dyn.rules.push_back({"r_peng", {{"seed", false}}, {}, {"penguin", false}, 5,
                         prov("rules", "peng")});
    dyn.rules.push_back({"r_fly2", {{"seed", false}}, {{"penguin", false}},
                         {"flies", false}, 10, prov("rules", "fly2")});
    DefeasibleResult rd = evaluate_defeasible(dyn, cfg);
    CHECK(rd.status == Status::Ok);
    bool rd_fly = false;
    for (const auto & ac : rd.accepted)
        if (ac.literal.atom == "flies") rd_fly = true;
    CHECK(!rd_fly);
    CHECK(has_string(rd.suppressed_rules, std::string("r_fly2")));
    CHECK(rd.rounds >= 2u);
    DefeasibleResult rd2 = evaluate_defeasible(dyn, cfg);
    CHECK(rd.receipt.sha256 == rd2.receipt.sha256);
    CHECK(canonical_defeasible_result(rd) == canonical_defeasible_result(rd2));
}

void test_defeasible_oscillation_and_guards() {
    DefeasibleProblem osc;
    osc.facts.push_back({"f_p", {"p", false}, 1, prov("kb", "p")});
    osc.rules.push_back({"r_flip", {{"p", false}}, {}, {"p", true}, 5,
                         prov("rules", "flip")});
    DefeasibleConfig cfg;
    DefeasibleResult r = evaluate_defeasible(osc, cfg);
    CHECK(r.status == Status::Conflict);
    CHECK(!r.converged);
    CHECK(r.rounds >= 2u);
    CHECK(has_witness_kind(r.certificate.witnesses, "oscillation"));
    CHECK(verify_defeasible_result(r));

    DefeasibleConfig one = cfg;
    one.max_rounds = 1;
    DefeasibleResult rb = evaluate_defeasible(osc, one);
    CHECK(rb.status == Status::BudgetExhausted);
    CHECK(!rb.converged);
    CHECK(verify_defeasible_result(rb));

    DefeasibleConfig bad = cfg;
    bad.expected_input_sha256 = "bad";
    DefeasibleResult rt = evaluate_defeasible(osc, bad);
    CHECK(rt.status == Status::Tampered);
    CHECK(verify_defeasible_result(rt));

    DefeasibleProblem dup;
    dup.facts.push_back({"same", {"p", false}, 1, {}});
    dup.rules.push_back({"same", {}, {}, {"q", false}, 1, {}});
    DefeasibleResult ri = evaluate_defeasible(dup, cfg);
    CHECK(ri.status == Status::InvalidArgument);
    CHECK(verify_defeasible_result(ri));

    DefeasibleResult tampered = r;
    tampered.rounds = 1000;
    CHECK(!verify_defeasible_result(tampered));
}

// ---------------------------------------------------------------------------
// Temporal
// ---------------------------------------------------------------------------

void test_temporal_windows_and_conflicts() {
    TemporalProblem p;
    p.claims.push_back({"c_p", {"P", false}, 5, 10, 5, prov("kb", "P#win")});
    p.claims.push_back({"c_q", {"Q", false}, 0, 5, 5, prov("kb", "Q#win")});
    TemporalConfig cfg;
    cfg.query_ticks = {9, 4, 5, 10};
    TemporalResult r = evaluate_temporal(p, cfg);
    CHECK(r.status == Status::Ok);
    CHECK(r.snapshots.size() == 4u);
    if (r.snapshots.size() == 4u) {
        CHECK(r.snapshots[0].tick == 4 && r.snapshots[0].accepted.size() == 1u);
        CHECK(literal_key(r.snapshots[0].accepted[0].literal) == "Q");
        CHECK(r.snapshots[1].tick == 5 && r.snapshots[1].accepted.size() == 1u);
        CHECK(literal_key(r.snapshots[1].accepted[0].literal) == "P");
        CHECK(r.snapshots[2].tick == 9 && r.snapshots[2].accepted.size() == 1u);
        CHECK(r.snapshots[3].tick == 10 && r.snapshots[3].accepted.empty());
        CHECK(r.snapshots[3].status == Status::Ok);
    }
    CHECK(r.certificate.mode == "temporal");
    CHECK(verify_temporal_result(r));
    CHECK(r.control.enabled && r.control.baseline_ran);

    TemporalProblem conflict;
    conflict.claims.push_back({"c1", {"P", false}, 0, 10, 5, prov("kb", "c1")});
    conflict.claims.push_back({"c2", {"P", true}, 5, 15, 5, prov("kb", "c2")});
    TemporalConfig cfg2;
    cfg2.query_ticks = {4, 7};
    TemporalResult rc = evaluate_temporal(conflict, cfg2);
    CHECK(rc.status == Status::Conflict);
    CHECK(rc.snapshots.size() == 2u);
    if (rc.snapshots.size() == 2u) {
        CHECK(rc.snapshots[0].status == Status::Ok);
        CHECK(rc.snapshots[1].status == Status::Conflict);
        CHECK(rc.snapshots[1].accepted.empty());
        CHECK(has_witness_kind(rc.snapshots[1].conflicts, "unresolved-conflict"));
    }
    CHECK(verify_temporal_result(rc));

    TemporalProblem override_p;
    override_p.claims.push_back({"c1", {"P", false}, 0, 10, 5, prov("kb", "c1")});
    override_p.claims.push_back({"c2", {"P", true}, 5, 15, 8, prov("kb", "c2")});
    TemporalConfig cfg3;
    cfg3.query_ticks = {7};
    TemporalResult ro = evaluate_temporal(override_p, cfg3);
    CHECK(ro.status == Status::Ok);
    CHECK(ro.snapshots.size() == 1u);
    if (!ro.snapshots.empty()) {
        CHECK(ro.snapshots[0].accepted.size() == 1u);
        CHECK(literal_key(ro.snapshots[0].accepted[0].literal) == "!P");
        CHECK(ro.snapshots[0].accepted[0].priority == 8);
        CHECK(has_witness_kind(ro.snapshots[0].overrides, "priority-override"));
    }
    // Naive ignores priority and sees a conflict at tick 7.
    CHECK(!ro.control.baseline_agrees);
    CHECK(verify_temporal_result(ro));
    TemporalResult ro2 = evaluate_temporal(override_p, cfg3);
    CHECK(ro.receipt.sha256 == ro2.receipt.sha256);
    CHECK(canonical_temporal_result(ro) == canonical_temporal_result(ro2));

    TemporalConfig bad = cfg3;
    bad.expected_input_sha256 = "nope";
    TemporalResult rt = evaluate_temporal(override_p, bad);
    CHECK(rt.status == Status::Tampered);
    CHECK(verify_temporal_result(rt));

    TemporalConfig empty_ticks;
    TemporalResult rie = evaluate_temporal(override_p, empty_ticks);
    CHECK(rie.status == Status::InvalidArgument);
    CHECK(verify_temporal_result(rie));

    TemporalProblem badwin;
    badwin.claims.push_back({"bad", {"P", false}, 5, 5, 1, {}});
    TemporalResult riw = evaluate_temporal(badwin, cfg3);
    CHECK(riw.status == Status::InvalidArgument);

    TemporalResult tampered = ro;
    tampered.status = Status::Ok;
    tampered.receipt.sha256 = std::string(64, '0');
    CHECK(!verify_temporal_result(tampered));
}

void test_temporal_event_precedence() {
    TemporalProblem p;
    p.claims.push_back({"c_p", {"P", false}, 0, 10, 1, prov("kb", "P")});
    p.events.push_back({"e1", {"P", false}, 2, 5, prov("log", "e1")});
    p.events.push_back({"e2", {"P", true}, 4, 5, prov("log", "e2")});
    TemporalConfig cfg;
    cfg.query_ticks = {3, 5};
    TemporalResult r = evaluate_temporal(p, cfg);
    CHECK(r.status == Status::Ok);
    CHECK(r.snapshots.size() == 2u);
    if (r.snapshots.size() == 2u) {
        CHECK(literal_key(r.snapshots[0].accepted[0].literal) == "P");
        CHECK(r.snapshots[1].accepted.size() == 1u);
        CHECK(literal_key(r.snapshots[1].accepted[0].literal) == "!P");
        CHECK(r.snapshots[1].accepted[0].priority == 5);
        CHECK(has_witness_kind(r.snapshots[1].overrides, "event-precedence"));
    }
    // Naive includes both events at tick 5 and sees a conflict.
    CHECK(!r.control.baseline_agrees);
    CHECK(verify_temporal_result(r));

    // Simultaneous equal-priority events conflict.
    TemporalProblem pc;
    pc.events.push_back({"a", {"R", false}, 7, 5, prov("log", "a")});
    pc.events.push_back({"b", {"R", true}, 7, 5, prov("log", "b")});
    TemporalConfig cfg7;
    cfg7.query_ticks = {7};
    TemporalResult rc = evaluate_temporal(pc, cfg7);
    CHECK(rc.status == Status::Conflict);
    if (!rc.snapshots.empty()) {
        CHECK(rc.snapshots[0].status == Status::Conflict);
        CHECK(has_witness_kind(rc.snapshots[0].conflicts, "unresolved-conflict"));
    }
    CHECK(verify_temporal_result(rc));
}

} // namespace

int main() {
    std::printf("reason_modes synthetic tests (classical CPU only)\n");
    test_shared_contract();
    test_abduction_ranking_and_control();
    test_abduction_consistency_and_absence();
    test_counterfactual_chain_and_control();
    test_counterfactual_cycles_and_errors();
    test_analogy_mapping_and_control();
    test_analogy_insufficient_and_conflicts();
    test_defeasible_exception_override_conflict();
    test_defeasible_oscillation_and_guards();
    test_temporal_windows_and_conflicts();
    test_temporal_event_precedence();
    std::printf("reason_modes tests: %d passed, %d failed\n", g_tr.passed,
                g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
