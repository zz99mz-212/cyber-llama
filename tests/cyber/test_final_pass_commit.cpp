// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module final_pass_commit; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for the Plan 42 loop-state safety seams:
//   - final-pass-only ShortConv/SSM commit (INV-42-3 / REQ-42-03)
//   - bounded loop KV ratio telemetry (INV-42-4 / REQ-42-04)
//   - RMS/L2 norm-matched anchored blend (REQ-42-02)
// Zero external test framework dependencies; links only
// src/cyber/looped_transformer.cpp.

#include "cyber_llama/looped_transformer.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using namespace cyber_llama::loop;

namespace {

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

bool near(float a, float b, float tol = 1e-5f) {
    return std::fabs(a - b) <= tol;
}

bool vec_equal(const float * a, const float * b, int n) {
    return std::memcmp(a, b, sizeof(float) * static_cast<size_t>(n)) == 0;
}

double rms(const float * v, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += static_cast<double>(v[i]) * static_cast<double>(v[i]);
    }
    return std::sqrt(sum / static_cast<double>(n));
}

// Reference rolling shift used by the shadow-state tests.
void shift_ref(const float * state, const float * tok, int n, float * out) {
    out[0] = tok[0];
    for (int i = 1; i < n; ++i) {
        out[i] = state[i - 1];
    }
}

void test_commit_decision() {
    std::printf("[SECTION] final-pass-only commit decision\n");

    // P=1 parity: the single pass is always the final/committing evaluation.
    for (int mode = 1; mode <= 2; ++mode) {
        if (mode == 1) {
            CHECK(loop_should_commit_state(mode, 1, 0, 0));
        } else {
            CHECK(!loop_should_commit_state(mode, 1, 0, 0)); // midpoint is shadow
            CHECK(loop_should_commit_state(mode, 1, 0, 1));  // final eval commits
        }
    }

    // Mode 1 (Banach): only the last pass commits.
    CHECK(!loop_should_commit_state(1, 3, 0, 0));
    CHECK(!loop_should_commit_state(1, 3, 1, 0));
    CHECK(loop_should_commit_state(1, 3, 2, 0));
    CHECK(!loop_should_commit_state(1, 3, 3, 0)); // out of range

    // Mode 2 (Heun): stage 0 never commits; stage 1 only on the last pass.
    CHECK(!loop_should_commit_state(2, 3, 0, 0));
    CHECK(!loop_should_commit_state(2, 3, 0, 1));
    CHECK(!loop_should_commit_state(2, 3, 1, 0));
    CHECK(!loop_should_commit_state(2, 3, 1, 1));
    CHECK(!loop_should_commit_state(2, 3, 2, 0));
    CHECK(loop_should_commit_state(2, 3, 2, 1));

    // OFF: ordinary single traversal commits.
    CHECK(loop_should_commit_state(0, 1, 0, 0));
    // Invalid mode fails closed.
    CHECK(!loop_should_commit_state(7, 3, 2, 1));
    // Out-of-range loop counts are clamped, never trusted.
    CHECK(loop_should_commit_state(1, 99, 7, 0));
    CHECK(loop_should_commit_state(1, 0, 0, 0));  // clamped to 1 -> final pass
    CHECK(!loop_should_commit_state(1, 0, 1, 0));
}

void test_commit_plan() {
    std::printf("[SECTION] deterministic commit plan\n");

    LoopCommitStep plan[16];

    // OFF: exactly one committing step.
    int n = loop_commit_plan(0, 1, plan, 16);
    CHECK(n == 1);
    CHECK(plan[0].commit_state && plan[0].final_pass);

    // Banach P=1: exact single-pass parity, one commit.
    n = loop_commit_plan(1, 1, plan, 16);
    CHECK(n == 1);
    CHECK(plan[0].commit_state);

    // Banach P=3: three steps, exactly one commit at the final pass.
    n = loop_commit_plan(1, 3, plan, 16);
    CHECK(n == 3);
    int commits = 0;
    for (int i = 0; i < n; ++i) {
        commits += plan[i].commit_state ? 1 : 0;
        CHECK(plan[i].final_pass == (i == n - 1));
    }
    CHECK(commits == 1);
    CHECK(plan[2].commit_state);

    // Heun P=1: two evaluations, only the final one commits.
    n = loop_commit_plan(2, 1, plan, 16);
    CHECK(n == 2);
    CHECK(!plan[0].commit_state);
    CHECK(plan[1].commit_state);
    CHECK(plan[1].stage == 1);

    // Heun P=3: 2*P evaluations, exactly one commit (last).
    n = loop_commit_plan(2, 3, plan, 16);
    CHECK(n == 6);
    commits = 0;
    for (int i = 0; i < n; ++i) {
        commits += plan[i].commit_state ? 1 : 0;
    }
    CHECK(commits == 1);
    CHECK(plan[5].commit_state && plan[5].pass == 2 && plan[5].stage == 1);

    // Invalid mode / short buffer fail closed without writing.
    CHECK(loop_commit_plan(7, 3, plan, 16) == 0);
    LoopCommitStep sentinel;
    sentinel.pass = -123;
    plan[0] = sentinel;
    CHECK(loop_commit_plan(1, 3, plan, 2) == 0);
    CHECK(plan[0].pass == -123);
    CHECK(loop_commit_plan(1, 3, nullptr, 16) == 0);
}

void test_shadow_state_commit() {
    std::printf("[SECTION] final-pass-only shadow state commit\n");

    const int state_len = 4;
    const float initial[4]  = {1.0f, 2.0f, 3.0f, 4.0f};
    const float tok0[4]     = {10.0f, 0.0f, 0.0f, 0.0f};
    const float tok2[4]     = {30.0f, 0.0f, 0.0f, 0.0f};
    const float all_tokens[3 * 4] = {
        10.0f, 0.0f, 0.0f, 0.0f,
        20.0f, 0.0f, 0.0f, 0.0f,
        30.0f, 0.0f, 0.0f, 0.0f,
    };

    // P=1 parity against the reference shift, bit-exact.
    {
        float committed[4] = {0};
        float ref[4] = {0};
        shift_ref(initial, tok0, state_len, ref);
        CHECK(simulate_shadow_state_commit(initial, tok0, 1, state_len, committed, nullptr) ==
              LoopStateStatus::OK);
        CHECK(vec_equal(committed, ref, state_len));
    }

    // P>1: intermediate evaluations are non-mutating shadows of the INITIAL
    // state; only the last evaluation is committed.
    {
        float committed[4] = {0};
        float shadow[3 * 4] = {0};
        CHECK(simulate_shadow_state_commit(initial, all_tokens, 3, state_len, committed, shadow) ==
              LoopStateStatus::OK);

        float expected_commit[4] = {0};
        shift_ref(initial, tok2, state_len, expected_commit);
        CHECK(vec_equal(committed, expected_commit, state_len));

        // Every shadow row derives from initial, never from the previous row:
        // shadow[1][1] == initial[0] == 1, not shadow[0][0] == 10.
        float expected_shadow[4] = {0};
        for (int e = 0; e < 3; ++e) {
            shift_ref(initial, all_tokens + e * state_len, state_len, expected_shadow);
            CHECK(vec_equal(shadow + e * state_len, expected_shadow, state_len));
        }
        CHECK(shadow[1 * state_len + 1] == initial[0]);
        CHECK(shadow[1 * state_len + 1] != shadow[0]);

        // Naive per-pass drift (what an ungated in-place commit would do) is
        // observably different: the guard is not a no-op.
        float drift[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        float tmp[4] = {0};
        for (int e = 0; e < 3; ++e) {
            shift_ref(drift, all_tokens + e * state_len, state_len, tmp);
            std::memcpy(drift, tmp, sizeof(drift));
        }
        CHECK(!vec_equal(committed, drift, state_len));

        // Same final token => identical committed state regardless of how many
        // intermediate passes ran (exact final-pass-only semantics).
        float committed_p1[4] = {0};
        CHECK(simulate_shadow_state_commit(initial, tok2, 1, state_len, committed_p1, nullptr) ==
              LoopStateStatus::OK);
        CHECK(vec_equal(committed_p1, committed, state_len));
    }

    // Non-finite state fails closed BEFORE any write.
    {
        float bad_initial[4] = {1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f, 4.0f};
        float committed[4] = {-7.0f, -7.0f, -7.0f, -7.0f};
        CHECK(simulate_shadow_state_commit(bad_initial, tok0, 1, state_len, committed, nullptr) ==
              LoopStateStatus::NON_FINITE_STATE);
        CHECK(committed[0] == -7.0f && committed[3] == -7.0f);

        float bad_tokens[2 * 4] = {
            1.0f, 2.0f, 3.0f, 4.0f,
            5.0f, 6.0f, std::numeric_limits<float>::infinity(), 8.0f,
        };
        float committed2[4] = {-9.0f, -9.0f, -9.0f, -9.0f};
        CHECK(simulate_shadow_state_commit(initial, bad_tokens, 2, state_len, committed2, nullptr) ==
              LoopStateStatus::NON_FINITE_STATE);
        CHECK(committed2[0] == -9.0f);
    }

    // Invalid arguments.
    {
        float committed[4] = {0};
        CHECK(simulate_shadow_state_commit(nullptr, tok0, 1, state_len, committed, nullptr) ==
              LoopStateStatus::INVALID_ARGS);
        CHECK(simulate_shadow_state_commit(initial, tok0, 0, state_len, committed, nullptr) ==
              LoopStateStatus::INVALID_ARGS);
        CHECK(simulate_shadow_state_commit(initial, tok0, 1, state_len, nullptr, nullptr) ==
              LoopStateStatus::INVALID_ARGS);
    }
}

void test_kv_budget() {
    std::printf("[SECTION] bounded loop KV ratio\n");

    // Exact boundary: ratio == 1.25 is inside the budget (inclusive).
    {
        const LoopKvBudget b = evaluate_loop_kv_budget(400, 500);
        CHECK(b.within_budget);
        CHECK(b.status == LoopStateStatus::OK);
        CHECK(near(static_cast<float>(b.ratio), 1.25f));
        CHECK(std::strcmp(b.reason, "OK") == 0);
    }
    // One byte over trips the typed RED gate.
    {
        const LoopKvBudget b = evaluate_loop_kv_budget(400, 501);
        CHECK(!b.within_budget);
        CHECK(b.status == LoopStateStatus::KV_BUDGET_EXCEEDED);
        CHECK(std::strcmp(b.reason, "RED:kv-budget-exceeded") == 0);
    }
    // Small exact boundary and a clear violation.
    CHECK(evaluate_loop_kv_budget(4, 5).within_budget);
    CHECK(!evaluate_loop_kv_budget(4, 6).within_budget);

    // Zero-base definitions: no bytes is OK; bytes without a base is a RED.
    {
        const LoopKvBudget zero = evaluate_loop_kv_budget(0, 0);
        CHECK(zero.within_budget && zero.status == LoopStateStatus::OK);
        CHECK(zero.ratio == 1.0);
        const LoopKvBudget bad = evaluate_loop_kv_budget(0, 1);
        CHECK(!bad.within_budget);
        CHECK(bad.status == LoopStateStatus::KV_BUDGET_EXCEEDED);
    }
    // Invalid max ratio is typed NODATA, never a silent pass.
    {
        const LoopKvBudget b = evaluate_loop_kv_budget(100, 100,
                std::numeric_limits<double>::quiet_NaN());
        CHECK(!b.within_budget);
        CHECK(b.status == LoopStateStatus::INVALID_ARGS);
        CHECK(std::strcmp(b.reason, "NODATA:kv-max-ratio-invalid") == 0);
        CHECK(!evaluate_loop_kv_budget(100, 100, 0.0).within_budget);
    }

    // Sharing policy model: shared is O(1); unshared reproduces the fake K x.
    CHECK(modelled_looped_kv_bytes(1000, 3, true) == 1000);
    CHECK(modelled_looped_kv_bytes(1000, 3, false) == 3000);
    CHECK(modelled_looped_kv_bytes(1000, 0, false) == 1000);  // clamped to 1
    CHECK(modelled_looped_kv_bytes(1000, 99, false) == 8000); // clamped to 8
    CHECK(!evaluate_loop_kv_budget(1000, modelled_looped_kv_bytes(1000, 3, false)).within_budget);
    // Saturation instead of uint64 wrap-around.
    const uint64_t huge = std::numeric_limits<uint64_t>::max() / 2 + 1;
    CHECK(modelled_looped_kv_bytes(huge, 8, false) == std::numeric_limits<uint64_t>::max());
}

void test_norm_matched_blend() {
    std::printf("[SECTION] norm-matched anchored blend\n");

    const int n = 8;
    std::vector<float> anchor(n, 2.0f);
    std::vector<float> src(n, 1.0f);
    std::vector<float> out(n, 0.0f);

    // norm_match ON: output RMS is projected onto the anchor RMS.
    CHECK(norm_matched_blend(anchor.data(), src.data(), n, 1.0f, true, 1e-6f, 0.5f, 2.0f,
                             out.data()) == LoopStateStatus::OK);
    CHECK(near(static_cast<float>(rms(out.data(), n)), static_cast<float>(rms(anchor.data(), n)), 1e-4f));
    CHECK(near(out[0], 2.0f));

    // norm_match OFF: plain convex blend, observably different.
    CHECK(norm_matched_blend(anchor.data(), src.data(), n, 0.5f, false, 1e-6f, 0.5f, 2.0f,
                             out.data()) == LoopStateStatus::OK);
    CHECK(near(out[0], 1.5f));

    // Clamp bounds the correction: 10x ratio is clamped to max_scale = 2.
    std::vector<float> big_anchor(n, 10.0f);
    CHECK(norm_matched_blend(big_anchor.data(), src.data(), n, 1.0f, true, 1e-6f, 0.5f, 2.0f,
                             out.data()) == LoopStateStatus::OK);
    CHECK(near(out[0], 2.0f));

    // Non-finite source fails closed: status typed and src copied verbatim.
    std::vector<float> bad_src = src;
    bad_src[3] = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> fallback(n, -5.0f);
    CHECK(norm_matched_blend(anchor.data(), bad_src.data(), n, 1.0f, true, 1e-6f, 0.5f, 2.0f,
                             fallback.data()) == LoopStateStatus::NON_FINITE_STATE);
    CHECK(std::isnan(fallback[3]));
    CHECK(fallback[0] == 1.0f);

    // Non-finite anchor also fails closed, no NaN leaks into unrelated rows.
    std::vector<float> bad_anchor = anchor;
    bad_anchor[0] = std::numeric_limits<float>::infinity();
    CHECK(norm_matched_blend(bad_anchor.data(), src.data(), n, 1.0f, true, 1e-6f, 0.5f, 2.0f,
                             fallback.data()) == LoopStateStatus::NON_FINITE_STATE);
    CHECK(fallback[0] == 1.0f);

    // Invalid arguments and alpha clamping.
    CHECK(norm_matched_blend(nullptr, src.data(), n, 1.0f, true, 1e-6f, 0.5f, 2.0f,
                             out.data()) == LoopStateStatus::INVALID_ARGS);
    CHECK(norm_matched_blend(anchor.data(), src.data(), 0, 1.0f, true, 1e-6f, 0.5f, 2.0f,
                             out.data()) == LoopStateStatus::INVALID_ARGS);
    CHECK(norm_matched_blend(anchor.data(), src.data(), n, 5.0f, false, 1e-6f, 0.5f, 2.0f,
                             out.data()) == LoopStateStatus::OK);
    CHECK(near(out[0], 1.0f)); // alpha clamped to 1

    // Typed status reasons are never bare assertions.
    CHECK(std::strcmp(loop_state_status_reason(LoopStateStatus::OK), "OK") == 0);
    CHECK(std::strcmp(loop_state_status_reason(LoopStateStatus::NON_FINITE_STATE),
                      "NODATA:loop-state-non-finite") == 0);
    CHECK(std::strcmp(loop_state_status_reason(LoopStateStatus::KV_BUDGET_EXCEEDED),
                      "RED:kv-budget-exceeded") == 0);
}

void test_hybrid_loop_eval_plan() {
    std::printf("[SECTION] hybrid loop evaluation plan (no layer skipping)\n");

    // Regression: under hybrid_attn_only, recurrent layers used to be skipped
    // after pass 0, so the iterated map changed between passes (attention-only
    // after pass 0) and quality collapsed even in the alpha -> 0 limit.
    // Computation must participate in every evaluation; only state writes are
    // gated to the committing evaluation.
    for (int mode = 1; mode <= 4; ++mode) {
        const int32_t stages = core_evaluations_per_step(mode);
        CHECK(stages >= 1);
        for (int n_loops = 1; n_loops <= 4; ++n_loops) {
            for (int pass = 0; pass < n_loops; ++pass) {
                for (int stage = 0; stage < stages; ++stage) {
                    for (int recurrent = 0; recurrent <= 1; ++recurrent) {
                        for (int hybrid_attn_only = 0; hybrid_attn_only <= 1; ++hybrid_attn_only) {
                            const HybridLoopEvalPlan plan = hybrid_loop_eval_plan(
                                    hybrid_attn_only != 0, recurrent != 0,
                                    mode, n_loops, pass, stage);
                            CHECK(plan.evaluate);
                            CHECK(plan.write_state ==
                                  loop_should_commit_state(mode, n_loops, pass, stage));
                        }
                    }
                }
            }
        }
    }

    // Exactly one committing evaluation per graph for every native mode.
    for (int mode = 1; mode <= 4; ++mode) {
        for (int n_loops = 2; n_loops <= 4; ++n_loops) {
            const int32_t stages = core_evaluations_per_step(mode);
            int commits = 0;
            for (int pass = 0; pass < n_loops; ++pass) {
                for (int stage = 0; stage < stages; ++stage) {
                    commits += hybrid_loop_eval_plan(true, true, mode, n_loops, pass, stage)
                                      .write_state ? 1 : 0;
                }
            }
            CHECK(commits == 1);
        }
    }

    // Invalid mode fails closed: no state write, but the evaluation still runs
    // (the graph validity check rejects the mode before execution).
    const HybridLoopEvalPlan bad = hybrid_loop_eval_plan(true, true, 99, 2, 1, 0);
    CHECK(bad.evaluate);
    CHECK(!bad.write_state);
}

void test_loop_output_contract() {
    std::printf("[SECTION] loop output == committing evaluation\n");

    // The hidden state returned by the loop is the committing evaluation, so
    // the persisted recurrent/SSM state and the returned hidden state always
    // come from the same evaluation.
    CHECK(loop_output_stage(0) == 0);
    CHECK(loop_output_stage(1) == 0);
    CHECK(loop_output_stage(2) == 1);
    CHECK(loop_output_stage(3) == 0);
    CHECK(loop_output_stage(4) == kRk4FinalStage);
    CHECK(loop_output_stage(-3) == 0);
    CHECK(loop_output_stage(99) == 0);

    for (int mode = 1; mode <= 4; ++mode) {
        const int32_t stages = core_evaluations_per_step(mode);
        CHECK(loop_output_stage(mode) >= 0 && loop_output_stage(mode) < stages);
        for (int n_loops = 1; n_loops <= 8; ++n_loops) {
            int commits = 0;
            for (int pass = 0; pass < n_loops; ++pass) {
                for (int stage = 0; stage < stages; ++stage) {
                    commits += loop_should_commit_state(mode, n_loops, pass, stage) ? 1 : 0;
                }
            }
            CHECK(commits == 1);
            CHECK(loop_should_commit_state(mode, n_loops, n_loops - 1, loop_output_stage(mode)));
            for (int stage = 0; stage < stages; ++stage) {
                if (stage != loop_output_stage(mode)) {
                    CHECK(!loop_should_commit_state(mode, n_loops, n_loops - 1, stage));
                }
            }
        }
    }

    // Norm match applies from pass 1 onward only: pass 0 is the baseline
    // evaluation of the anchor and is never rescaled.
    CHECK(!loop_norm_match_applies(0));
    CHECK(!loop_norm_match_applies(-1));
    CHECK(loop_norm_match_applies(1));
    CHECK(loop_norm_match_applies(7));
}

} // namespace

int main() {
    std::printf("test_final_pass_commit: Plan 42 loop-state safety seams\n");
    test_commit_decision();
    test_commit_plan();
    test_shadow_state_commit();
    test_kv_budget();
    test_norm_matched_blend();
    test_hybrid_loop_eval_plan();
    test_loop_output_contract();
    std::printf("[SUMMARY] passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
