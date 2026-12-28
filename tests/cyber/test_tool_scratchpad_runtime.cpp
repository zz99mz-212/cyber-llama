// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama R&D lane w13_nextgen_p2t1 addition
// (test tool_scratchpad_runtime; rights MIT-llama-fork; base LICENSE MIT,
// NOTICE.cyber.md).
#include "cyber_llama/tool_scratchpad_runtime.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {
using namespace cyber_llama::tool_scratchpad;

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

constexpr uint64_t kDev = 0x5032543144455601ULL;
constexpr uint64_t kConf = 0x50325431434f4e01ULL;

bool correct_result(const Task & t, const ArmResult & r) {
    if (r.truncated) return false;
    if (t.family == "planning") {
        if (t.planning_sat) return !r.abstain && is_valid_topological_order(t, r.answer);
        return !r.abstain && r.answer == "INFEASIBLE";
    }
    if (t.expects_abstain) return r.abstain;
    return !r.abstain && r.answer == t.expected;
}

void test_lexical_and_rng() {
    check(lexical_token_units("ANS 17") == 2, "lex ANS 17");
    check(lexical_token_units("CALL k3 RET v7") == 4, "lex call");
    check(lexical_token_units(" k3? ") == 2, "lex punct");
    check(lexical_token_units("") == 0, "lex empty");
    Rng a(123), b(123);
    check(a.next() == b.next(), "rng deterministic");
}

void test_relations_and_tasks() {
    const Relations rel = build_relations(kN, kRelations, kConf);
    for (uint32_t r = 0; r < kRelations; ++r) {
        std::vector<int> seen(kN, 0);
        for (uint32_t e = 0; e < kN; ++e) {
            check(rel.forward[r][e] < kN, "rel image range");
            ++seen[rel.forward[r][e]];
            check(rel.forward[r][rel.inverse[r][e]] == e, "inverse property");
        }
        bool bij = true;
        for (int v : seen) if (v != 1) bij = false;
        check(bij, "relation bijection");
    }
    const SplitKB kb = build_split_kb(kConf);
    std::vector<int> kbseen(kN, 0);
    for (uint32_t i = 0; i < kN; ++i) ++kbseen[kb.next[i]];
    bool kb_ok = true;
    for (int v : kbseen) if (v != 1) kb_ok = false;
    check(kb_ok, "kb permutation");

    const auto dev = generate_tasks("dev", kDev, 20);
    const auto conf = generate_tasks("confirm", kConf, 20);
    check(dev.size() == 140, "dev 140 tasks");
    check(conf.size() == 140, "confirm 140 tasks");
    std::set<std::string> ids;
    std::map<std::string, int> fam_count;
    int ret_malformed = 0, plan_malformed = 0, amb_abstain = 0;
    for (const Task & t : conf) {
        check(t.split.size() > 0, "split set");
        ids.insert(t.id);
        ++fam_count[t.family];
        if (t.family == "multi_hop") {
            uint32_t cur = t.start;
            for (const Hop & h : t.hops)
                cur = apply_relation(build_relations(kN, kRelations, kConf), cur,
                                     h.relation, h.inverse);
            check(std::to_string(cur) == t.expected, "multi_hop truth");
        } else if (t.family == "arithmetic") {
            uint32_t cur = t.arith_x0;
            for (auto & op : t.arith_ops)
                cur = (op.first * cur + op.second) % kN;
            check(std::to_string(cur) == t.expected, "arithmetic truth");
        } else if (t.family == "stateful_perm") {
            uint32_t pos = t.perm_item;
            for (const PermOp & op : t.perm_ops) pos = apply_perm_op(pos, op);
            check(std::to_string(pos) == t.expected, "perm truth");
        } else if (t.family == "stateful_stack") {
            check(std::to_string(reference_stack_answer(t.stack_ops)) ==
                          t.expected,
                  "stack truth");
        } else if (t.family == "retrieval") {
            if (t.malformed) ++ret_malformed;
            check(t.kb_facts.size() == t.k, "retrieval facts count");
            check(!t.kb_facts.empty() && t.kb_facts.back().second == t.expected,
                  "retrieval expected is final fact value");
        } else if (t.family == "planning") {
            if (t.malformed) ++plan_malformed;
            const std::string ref = reference_topological_order(t);
            if (t.planning_sat) {
                check(is_valid_topological_order(t, ref), "plan ref valid");
            } else {
                check(ref == "INFEASIBLE", "plan unsat infeasible");
            }
        } else if (t.family == "ambiguity") {
            if (t.expects_abstain) ++amb_abstain;
            if (t.expects_abstain)
                check(t.expected == "ABSTAIN", "amb expected abstain");
            else
                check(!t.kb_facts.empty() &&
                              t.kb_facts[0].second == t.expected,
                      "amb unique expected");
        }
    }
    check(ids.size() == 140, "unique ids");
    check(fam_count.size() == 7, "7 families");
    for (auto & kv : fam_count) check(kv.second == 20, "20 per family");
    check(ret_malformed == 4, "retrieval malformed count");
    check(plan_malformed == 4, "planning malformed count");
    check(amb_abstain == 15, "ambiguity abstain count");

    // Shared prefixes for variant B pairs.
    const std::map<std::string, std::vector<Task>> fams = [&] {
        std::map<std::string, std::vector<Task>> m;
        for (const Task & t : conf) m[t.family].push_back(t);
        return m;
    }();
    for (const Task & t : fams.at("multi_hop")) {
        if (t.variant == 1 && t.shared_prefix) {
            const Task & a = fams.at("multi_hop")[(t.family_index / 2) * 2];
            check(t.hops.size() == a.hops.size(), "mh pair same k");
            for (size_t i = 0; i + 1 < t.hops.size(); ++i) {
                check(t.hops[i].relation == a.hops[i].relation &&
                              t.hops[i].inverse == a.hops[i].inverse,
                      "mh shared prefix");
            }
        }
    }
    for (const Task & t : fams.at("arithmetic")) {
        if (t.variant == 1 && t.shared_prefix) {
            const Task & a = fams.at("arithmetic")[(t.family_index / 2) * 2];
            for (size_t i = 0; i + 1 < t.arith_ops.size(); ++i)
                check(t.arith_ops[i] == a.arith_ops[i], "arith shared prefix");
        }
    }
    // Publication-relevant relation table identical to confirm tasks.
    const Relations rel_conf = build_relations(kN, kRelations, kConf);
    check(rel_conf.forward == rel.forward, "relation build stable");
}

void test_dense_and_ridge() {
    const Relations rel = build_relations(kN, kRelations, kConf);
    const auto conf = generate_tasks("confirm", kConf, 20);
    for (const Task & t : conf) {
        if (t.family == "multi_hop") {
            auto m = dense_from_multi_hop(rel, t.hops);
            auto y = matvec(m, one_hot(kDim, t.start));
            check(std::to_string(argmax(y)) == t.expected, "dense mh exact");
        } else if (t.family == "arithmetic") {
            auto m = dense_from_arith(t.arith_ops);
            auto y = matvec(m, one_hot(kDim, t.arith_x0));
            check(std::to_string(argmax(y)) == t.expected, "dense ar exact");
        } else if (t.family == "stateful_perm") {
            auto m = dense_from_perm_ops(t.perm_ops);
            auto y = matvec(m, one_hot(kDim, t.perm_item));
            check(std::to_string(argmax(y)) == t.expected, "dense perm exact");
        }
    }
    // Ridge recovers an exact shift mapping.
    std::vector<std::vector<double>> X, Y;
    for (uint32_t i = 0; i < kDim; ++i) {
        X.push_back(one_hot(kDim, i));
        Y.push_back(one_hot(kDim, (i + 3) % kDim));
    }
    auto W = fit_ridge(X, Y, kDim, 0.01);
    for (uint32_t i = 0; i < kDim; ++i) {
        auto y = matvec(W, one_hot(kDim, i));
        check(argmax(y) == (i + 3) % kDim, "ridge shift recovery");
    }
}

void test_planning_validation_and_context() {
    const auto conf = generate_tasks("confirm", kConf, 20);
    int sat = 0, unsat = 0;
    for (const Task & t : conf) {
        if (t.family != "planning") continue;
        const std::string ref = reference_topological_order(t);
        if (t.planning_sat) {
            ++sat;
            check(is_valid_topological_order(t, ref), "plan valid ref");
            // Reverse of a valid linear extension violates chain edges.
            std::vector<int> items;
            std::stringstream ss(ref);
            std::string tok;
            while (std::getline(ss, tok, ',')) items.push_back(std::stoi(tok));
            std::string rev;
            for (size_t i = 0; i < items.size(); ++i) {
                if (i) rev += ",";
                rev += std::to_string(items[items.size() - 1 - i]);
            }
            check(!is_valid_topological_order(t, rev), "reversed ref invalid");
        } else {
            ++unsat;
            check(ref == "INFEASIBLE", "unsat ref infeasible");
        }
    }
    check(sat + unsat == 20 && unsat > 0, "planning sat/unsat mix");
    SplitContext ctx = build_dev_context(kDev);
    for (const std::string & fam : all_families()) {
        auto it = ctx.models.find(fam);
        check(it != ctx.models.end(), "model exists for family");
        if (it != ctx.models.end())
            check(it->second.best_safe_T >= 1 && it->second.best_safe_T <= 8,
                  "best safe T in range");
    }
}

void test_rows_invariants() {
    SplitContext dev_ctx = build_dev_context(kDev);
    SplitContext ctx = dev_ctx;
    ctx.split = "confirm";
    ctx.seed = kConf;
    ctx.relations = build_relations(kN, kRelations, kConf);
    ctx.kb = build_split_kb(kConf);
    const auto tasks = generate_tasks("confirm", kConf, 20);
    std::map<std::string, int> exact_count;
    std::map<std::string, int> wrong_count;
    for (const Task & t : tasks) {
        for (const std::string & arm : arm_names_for_family(t.family)) {
            for (uint32_t L : {8u, 128u}) {
                CacheState cache;
                ArmResult r = evaluate_arm(ctx, t, arm, L,
                                           (arm == "scratchpad_cached" || arm == "tool_cached")
                                                   ? &cache
                                                   : nullptr);
                check(r.cost.token_units == lexical_token_units(r.trace),
                      "token units match trace");
                check(r.cost.trace_bytes == r.trace.size(), "trace bytes match");
                check(r.cost.token_units <= L, "budget respected");
                // tool_calls must equal CALL token occurrences in trace.
                uint64_t calls = 0;
                {
                    std::stringstream ss(r.trace);
                    std::string tok;
                    while (ss >> tok)
                        if (tok == "CALL") ++calls;
                }
                check(calls == r.cost.tool_calls, "tool calls match trace");
                check(r.cost.tool_bytes ==
                              r.cost.tool_calls *
                                      tool_call_bytes_for(t),
                      "tool bytes formula");
                check(r.cost.cache_bytes ==
                              kCacheWriteBytes * r.cost.cache_writes +
                                      kCacheReadBytes * r.cost.cache_hits,
                      "cache bytes formula");
                bool has_ans = (r.trace == "ANS" ||
                                r.trace.rfind("ANS ", 0) == 0 ||
                                r.trace.find(" ANS ") != std::string::npos);
                check(has_ans != r.truncated,
                      "ANS token presence matches truncation");
                if (!r.truncated && !r.abstain)
                    check(r.trace.find(r.answer) != std::string::npos,
                          "answer present in trace");
                if (!r.truncated && r.abstain)
                    check(r.answer == "ABSTAIN", "abstain answer");
                const bool corr = correct_result(t, r);
                if (L == 128 && arm == "compiled_operator" &&
                    (t.family == "multi_hop" || t.family == "arithmetic" ||
                     t.family == "stateful_perm"))
                    check(corr, "compiled exact dense");
                if (L == 128 && arm == "loop_perhop_runtime" &&
                    t.family != "retrieval" && t.family != "ambiguity")
                    check(corr, "perhop runtime exact non-tool families");
                if (L == 128 && arm == "scratchpad" &&
                    t.family != "retrieval" && t.family != "ambiguity")
                    check(corr, "scratchpad exact non-tool families");
                if (arm == "oracle" && L == 128) check(corr, "oracle exact");
                if (L == 128 && arm == "decoy_control") check(!corr, "decoy wrong");
                if (L == 128 && arm == "compiled_operator" &&
                    (t.family == "multi_hop" || t.family == "arithmetic" ||
                     t.family == "stateful_perm")) {
                    const uint64_t passes_k = t.k;
                    check(r.cost.compile_flops ==
                                  static_cast<uint64_t>(t.k) * kDim +
                                          kCompileBaseFlops,
                          "compile flops formula");
                    check(r.cost.compile_bytes == kPassBytes,
                          "compile bytes formula");
                    const uint64_t inf_flops =
                            r.cost.dense_flops - r.cost.compile_flops;
                    const uint64_t inf_bytes =
                            r.cost.dense_bytes - r.cost.compile_bytes;
                    check(inf_flops == kPassFlops && inf_bytes == kPassBytes,
                          "inference 1 pass");
                    if (passes_k >= 2) {
                        check(inf_flops * 2 <= passes_k * kPassFlops,
                              "H2 flops <= 0.5x perhop");
                        check(inf_bytes * 2 <= passes_k * kPassBytes,
                              "H2 bytes <= 0.5x perhop");
                    }
                }
                if (arm == "abstain_always")
                    check(r.abstain && !r.truncated, "abstain always");
            }
        }
        // Specific mechanism checks.
        if (t.family == "stateful_stack") {
            auto full = evaluate_arm(ctx, t, "scratchpad", 128, nullptr);
            auto comp =
                    evaluate_arm(ctx, t, "scratchpad_compressed", 128, nullptr);
            check(full.cost.token_units > comp.cost.token_units,
                  "stack compressed fewer tokens");
        }
        if (t.family == "ambiguity") {
            auto ver = evaluate_arm(ctx, t, "tool_verifier", 128, nullptr);
            check(correct_result(t, ver), "ambiguity verifier correct");
            auto dir = evaluate_arm(ctx, t, "tool_direct", 128, nullptr);
            if (t.expects_abstain && t.amb_kind != "missing")
                check(!correct_result(t, dir), "ambiguity direct false answer");
        }
        if (t.family == "retrieval") {
            auto sr = evaluate_arm(ctx, t, "tool_schema_retry", 128, nullptr);
            check(correct_result(t, sr), "retrieval schema retry correct");
            auto no = evaluate_arm(ctx, t, "no_tool_control", 128, nullptr);
            check(!correct_result(t, no), "retrieval no tool wrong");
            if (t.malformed) {
                auto dir = evaluate_arm(ctx, t, "tool_direct", 128, nullptr);
                check(!correct_result(t, dir), "malformed direct fails");
            }
        }
        if (t.family == "planning") {
            auto sr = evaluate_arm(ctx, t, "tool_schema_retry", 128, nullptr);
            check(correct_result(t, sr), "planning schema retry correct");
        }
    }
    // Planning compressed greedy is strictly worse than full scratchpad.
    {
        int full_c = 0, comp_c = 0, n = 0;
        for (const Task & t : tasks) {
            if (t.family != "planning") continue;
            ++n;
            if (correct_result(t, evaluate_arm(ctx, t, "scratchpad", 128, nullptr)))
                ++full_c;
            if (correct_result(
                        t, evaluate_arm(ctx, t, "scratchpad_compressed", 128,
                                        nullptr)))
                ++comp_c;
        }
        check(n == 20 && full_c == 20 && comp_c < full_c,
              "planning greedy worse than full scratchpad");
    }
    // Truncation at tight budget.
    for (const Task & t : tasks) {
        if (t.family == "multi_hop" && t.k == 6) {
            auto sp = evaluate_arm(ctx, t, "scratchpad", 8, nullptr);
            check(sp.truncated && sp.abstain, "scratchpad truncates at L8");
            check(!correct_result(t, sp), "truncation counts incorrect");
            auto cp = evaluate_arm(ctx, t, "compiled_operator", 8, nullptr);
            check(!cp.truncated && correct_result(t, cp),
                  "compiled unaffected at L8");
        }
        if (t.family == "multi_hop" && t.variant == 1 && t.k >= 4) {
            // Persistent cache across the scenario pair (A then B).
            const Task & pair_a = tasks[t.index - 1];
            CacheState cache;
            auto ra = evaluate_arm(ctx, pair_a, "scratchpad_cached", 128, &cache);
            check(!ra.truncated, "cached A complete");
            auto with_cache =
                    evaluate_arm(ctx, t, "scratchpad_cached", 128, &cache);
            check(with_cache.cost.cache_hits == 1, "cache hit on B prefix");
            auto no_cache =
                    evaluate_arm(ctx, t, "scratchpad_cached", 128, nullptr);
            check(no_cache.cost.cache_hits == 0, "disabled cache no hits");
            auto plain = evaluate_arm(ctx, t, "scratchpad", 128, nullptr);
            check(with_cache.cost.token_units < plain.cost.token_units,
                  "cached fewer tokens on B");
            check(with_cache.answer == plain.answer, "cached answer parity");
        }
    }
    // Cutwire: tampering the compiled dense operator changes prediction.
    for (const Task & t : tasks) {
        if (t.family == "multi_hop" && t.k >= 2) {
            auto m = dense_from_multi_hop(ctx.relations, t.hops);
            auto clean = matvec(m, one_hot(kDim, t.start));
            const uint32_t pred = argmax(clean);
            for (uint32_t r = 0; r < kDim; ++r)
                m.w[static_cast<size_t>(r) * kDim + t.start] = 0.0;
            m.w[static_cast<size_t>((pred + 1) % kDim) * kDim + t.start] = 1.0;
            check(argmax(matvec(m, one_hot(kDim, t.start))) != pred,
                  "tampered dense operator detected");
            break;
        }
    }
    // Unknown arm fails closed to typed abstain.
    auto unk = evaluate_arm(ctx, tasks[0], "does_not_exist", 128, nullptr);
    check(unk.abstain && !unk.truncated && unk.answer == "ABSTAIN",
          "unknown arm abstains");
    // Noise arms deterministic and ordering.
    for (const Task & t : tasks) {
        if (t.family != "multi_hop") continue;
        auto k1a = evaluate_arm(ctx, t, "noise_model_k1", 128, nullptr);
        auto k1b = evaluate_arm(ctx, t, "noise_model_k1", 128, nullptr);
        check(k1a.trace == k1b.trace && k1a.answer == k1b.answer,
              "noise arm deterministic");
        auto sc3 = evaluate_arm(ctx, t, "noise_model_sc3", 128, nullptr);
        check(sc3.cost.token_units > k1a.cost.token_units,
              "sc3 costs more tokens than k1");
        auto vr = evaluate_arm(ctx, t, "noise_model_verifier_retry", 128,
                               nullptr);
        check(vr.cost.token_units > k1a.cost.token_units,
              "verifier retry costs more tokens than k1");
    }
    // Token budget sweep monotonicity for scratchpad accuracy on confirm.
    for (const char * fam_c : {"multi_hop", "arithmetic", "stateful_stack"}) {
        const std::string fam = fam_c;
        int prev = -1;
        bool mono = true;
        for (uint32_t L : {8u, 16u, 32u, 64u, 128u}) {
            int c = 0;
            for (const Task & t : tasks) {
                if (t.family != fam) continue;
                auto r = evaluate_arm(ctx, t, "scratchpad", L, nullptr);
                if (correct_result(t, r)) ++c;
            }
            if (c < prev) mono = false;
            prev = c;
        }
        check(mono, "scratchpad accuracy monotone in budget");
    }
}

} // namespace

int main() {
    test_lexical_and_rng();
    test_relations_and_tasks();
    test_dense_and_ridge();
    test_planning_validation_and_context();
    test_rows_invariants();
    std::cout << "test_tool_scratchpad_runtime: passed=" << g_passed
              << " failed=" << g_failed << "\n";
    return g_failed == 0 ? 0 : 1;
}
