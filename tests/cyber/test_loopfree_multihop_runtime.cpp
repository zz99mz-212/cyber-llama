// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama R&D lane w13_nextgen_n2 addition
// (test loopfree_multihop_runtime; rights MIT-llama-fork; base LICENSE MIT,
// NOTICE.cyber.md).
#include "cyber_llama/loopfree_multihop_runtime.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace {
using namespace cyber_llama::loopfree_hop;

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char * msg) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::cerr << "[FAIL] " << msg << "\n";
    }
}

constexpr uint64_t kDevSeed = 0x4e32444556d00001ULL;
constexpr uint64_t kConfirmSeed = 0x4e3244434f4e0001ULL;

void test_relations() {
    const Relations rel = build_relations(64, 6, kDevSeed);
    check(rel.forward.size() == 6, "6 forward permutations");
    check(rel.inverse.size() == 6, "6 inverse permutations");
    for (uint32_t r = 0; r < 6; ++r) {
        std::vector<int> seen(64, 0);
        for (uint32_t e = 0; e < 64; ++e) {
            const uint32_t f = rel.forward[r][e];
            check(f < 64, "permutation image in range");
            ++seen[f];
        }
        bool bijection = true;
        for (int v : seen) if (v != 1) bijection = false;
        check(bijection, "forward is bijection");
        for (uint32_t e = 0; e < 64; ++e) {
            const uint32_t inv = rel.inverse[r][e];
            check(rel.forward[r][inv] == e, "inverse preimage property");
        }
    }
    bool non_identity = true;
    for (uint32_t r = 0; r < 6; ++r) {
        bool id = true;
        for (uint32_t e = 0; e < 64; ++e) if (rel.forward[r][e] != e) id = false;
        if (id) non_identity = false;
    }
    check(non_identity, "relations are non-identity permutations");
}

void test_tasks() {
    const Relations rel = build_relations(64, 6, kConfirmSeed);
    const std::vector<Task> dev = generate_tasks("dev", kDevSeed, 15);
    const std::vector<Task> conf = generate_tasks("confirm", kConfirmSeed, 15);
    check(dev.size() == 120, "dev has 120 tasks");
    check(conf.size() == 120, "confirm has 120 tasks");
    std::set<std::string> ids;
    std::set<std::string> types;
    for (const Task & t : conf) {
        ids.insert(t.id);
        types.insert(t.type);
        check(t.expected == reference_endpoint(rel, t.start, t.hops),
              "task ground truth matches direct reference");
        check(!t.hops.empty(), "task has at least one hop");
        if (t.type.rfind("overshadow", 0) == 0) {
            check(t.has_decoy, "overshadow task has decoy");
            check(t.decoy_expected != t.expected,
                  "decoy endpoint differs from true endpoint");
            check(t.decoy_hops.size() == t.hops.size(),
                  "decoy hop count matches true hops");
        } else {
            check(!t.has_decoy, "non-overshadow has no decoy");
        }
        if (t.type.rfind("reversal", 0) == 0) {
            bool has_inv = false;
            for (const Hop & h : t.hops) if (h.inverse) has_inv = true;
            check(has_inv, "reversal task contains inverse hop");
        }
    }
    check(ids.size() == conf.size(), "task ids unique");
    check(types.size() == 8, "8 task types");
    std::set<std::string> dev_ids;
    for (const Task & t : dev) dev_ids.insert(t.id);
    bool disjoint = true;
    for (const std::string & id : dev_ids) if (ids.count(id)) disjoint = false;
    check(disjoint, "dev/confirm task ids disjoint");
}

void test_compiled_and_loops() {
    const Relations rel = build_relations(64, 6, kConfirmSeed);
    const std::vector<Task> conf = generate_tasks("confirm", kConfirmSeed, 15);
    const std::vector<DenseMatrix> bank = build_relation_bank(rel);
    check(bank.size() == 12, "relation bank has 12 matrices (fwd+inv)");

    uint32_t compiled_ok = 0;
    uint32_t loop_ok = 0;
    uint32_t token_ok = 0;
    uint32_t single_ok = 0;
    bool parity = true;
    bool costs_ok = true;
    bool costs_loop_ok = true;
    bool token_trace_ok = true;
    for (const Task & t : conf) {
        const ArmResult c = run_compiled(rel, t, 64);
        const ArmResult l = run_runtime_hop_loop(rel, t, 64, &bank);
        const ArmResult t2 = run_runtime_hop_loop(rel, t, 64, nullptr);
        const ArmResult tok = run_token_loop(rel, t);
        const ArmResult sp = run_single_pass_first_hop(rel, t, 64);
        check(c.predicted == t.expected, "compiled exact on confirm task");
        check(c.correct, "compiled correct flag");
        check(l.predicted == c.predicted && l.correct == c.correct,
              "runtime per-hop loop matches compiled");
        check(t2.predicted == c.predicted, "runtime loop missing-bank path matches");
        check(tok.correct && tok.predicted == t.expected, "token tool loop exact");
        if (tok.trace.find("ANS=" + std::to_string(t.expected)) == std::string::npos)
            token_trace_ok = false;
        if (tok.cost.steps != t.hops.size()) token_trace_ok = false;
        if (tok.cost.emitted_tokens == 0 || tok.cost.emitted_bytes == 0)
            token_trace_ok = false;

        compiled_ok += c.correct ? 1u : 0u;
        loop_ok += l.correct ? 1u : 0u;
        token_ok += tok.correct ? 1u : 0u;
        single_ok += sp.correct ? 1u : 0u;
        if (c.predicted != l.predicted) parity = false;

        const uint64_t k = t.hops.size();
        if (c.cost.compile_flops != k * 64u + 64u * 64u ||
            c.cost.compile_bytes != 64u * 64u * sizeof(double) ||
            c.cost.inference_flops != 2u * 64u * 64u ||
            c.cost.inference_bytes != 64u * 64u * sizeof(double)) {
            costs_ok = false;
        }
        if (l.cost.inference_flops != k * 2u * 64u * 64u ||
            l.cost.inference_bytes != k * 64u * 64u * sizeof(double)) {
            costs_loop_ok = false;
        }
    }
    check(compiled_ok == conf.size(), "compiled 120/120");
    check(loop_ok == conf.size(), "runtime loop 120/120");
    check(token_ok == conf.size(), "token loop 120/120");
    check(parity, "compiled vs runtime loop parity on all tasks");
    check(single_ok < conf.size() / 2, "single-hop baseline is weak overall");
    check(costs_ok, "compiled logical cost formulas exact");
    check(costs_loop_ok, "runtime loop logical cost formulas exact");
    check(token_trace_ok, "token trace contains final answer and costs");
}

void test_negatives() {
    const Relations rel = build_relations(64, 6, kConfirmSeed);
    const std::vector<Task> conf = generate_tasks("confirm", kConfirmSeed, 15);
    uint32_t non_single = 0;
    uint32_t shuffled_ok = 0;
    uint32_t random_ok = 0;
    uint32_t decoy_tasks = 0;
    uint32_t decoy_correct = 0;
    bool decoy_match = true;
    for (const Task & t : conf) {
        const ArmResult sh = run_shuffled_compile(rel, t, 64, 0x1234ULL);
        const ArmResult rnd = run_random_operator(t, 64, 0x5678ULL);
        if (t.type != "single_hop") {
            ++non_single;
            shuffled_ok += sh.correct ? 1u : 0u;
            random_ok += rnd.correct ? 1u : 0u;
        }
        if (t.has_decoy) {
            ++decoy_tasks;
            const ArmResult d = run_decoy_branch(rel, t, 64);
            decoy_correct += d.correct ? 1u : 0u;
            if (d.predicted != t.decoy_expected) decoy_match = false;
        }
    }
    check(non_single > 0, "non-single tasks present");
    check(shuffled_ok * 10 <= non_single, "shuffled compile <= 10% on non-single");
    check(random_ok * 10 <= non_single, "random operator <= 10% on non-single");
    check(decoy_tasks > 0 && decoy_correct == 0, "decoy branch 0% exact");
    check(decoy_match, "decoy branch applies decoy hops exactly");

    // Determinism cutwire: two runs produce identical predictions/costs.
    const Task & t = conf.back();
    const ArmResult a = run_compiled(rel, t, 64);
    const ArmResult b = run_compiled(rel, t, 64);
    check(a.predicted == b.predicted && a.cost.compile_flops == b.cost.compile_flops,
          "compiled run deterministic");
    const ArmResult ta = run_token_loop(rel, t);
    const ArmResult tb = run_token_loop(rel, t);
    check(ta.trace == tb.trace && ta.predicted == tb.predicted,
          "token trace deterministic");
}

void test_ridge_and_recurrent() {
    // Fit on tiny identity data: W should reproduce the identity mapping.
    const uint32_t dim = 4;
    std::vector<std::vector<double>> X;
    std::vector<std::vector<double>> Y;
    for (uint32_t i = 0; i < dim; ++i) {
        X.push_back(one_hot(dim, i));
        Y.push_back(one_hot(dim, i));
    }
    const DenseMatrix w = fit_ridge(X, Y, dim, 1e-6);
    const DenseMatrix w2 = fit_ridge(X, Y, dim, 1e-6);
    check(w.w == w2.w, "ridge fit deterministic");
    bool diag = true;
    for (uint32_t r = 0; r < dim; ++r) {
        for (uint32_t c = 0; c < dim; ++c) {
            const double expect = (r == c) ? 1.0 : 0.0;
            if (std::fabs(w.w[static_cast<size_t>(r) * dim + c] - expect) > 1e-3)
                diag = false;
        }
    }
    check(diag, "ridge identity fit recovers identity");
    Task t;
    t.start = 2;
    t.expected = 2;
    t.hops = {{0, false}};
    const ArmResult pred = run_ridge_single_pass(w, t, dim);
    check(pred.predicted == 2 && pred.correct, "ridge single-pass identity prediction");

    // Tamper sensitivity: change compiled weight and verify output changes for
    // some task.
    const Relations rel = build_relations(64, 6, kConfirmSeed);
    const std::vector<Task> conf = generate_tasks("confirm", kConfirmSeed, 15);
    const Task & task = conf[30];
    const ArmResult clean = run_compiled(rel, task, 64);
    Cost c;
    DenseMatrix m = dense_from_hops(rel, task.hops, &c);
    std::vector<double> x = one_hot(64, task.start);
    std::vector<double> y = matvec(m, x, nullptr);
    // Move the single 1.0 in the start column to another row.
    for (uint32_t row = 0; row < 64; ++row) m.w[static_cast<size_t>(row) * 64 + task.start] = 0.0;
    m.w[static_cast<size_t>((task.expected + 1u) % 64u) * 64 + task.start] = 1.0;
    const uint32_t tampered = argmax(matvec(m, x, nullptr));
    check(clean.predicted == task.expected, "clean compiled exact before tamper");
    check(tampered != clean.predicted, "tampered operator changes prediction");
    (void)y;
}

} // namespace

int main() {
    test_relations();
    test_tasks();
    test_compiled_and_loops();
    test_negatives();
    test_ridge_and_recurrent();
    std::cout << "test_loopfree_multihop_runtime: passed=" << g_passed
              << " failed=" << g_failed << "\n";
    return g_failed == 0 ? 0 : 1;
}
