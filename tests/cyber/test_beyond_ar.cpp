// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module beyond_ar; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for pure-numerical beyond-AR primitives:
// n-gram prompt lookup drafting, KL-budgeted basin escape, contrastive
// mobilization, guarded loop contrast, orthogonal and subspace cvec builders.
// Synthetic tokens/logits only; no live model or llama context is required.
#include "cyber_llama/beyond_ar.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

// Internal pure helpers exported by beyond_ar.cpp for the server seam and tests.
namespace cyber_llama {
namespace beyond_ar {
int32_t orthogonal_cvec_build_dense(
        const float        * specialist_vec,
        const float        * base_hidden,
        size_t               len,
        int32_t              n_embd,
        int32_t              il_start,
        int32_t              il_end,
        double               max_norm_ratio,
        std::vector<float> & dense,
        double             * out_ortho_cosine,
        double             * out_applied_norm);
int32_t apply_loop_contrast_guarded(
        const float * logits_deep,
        const float * logits_shallow,
        int32_t       n_vocab,
        double        contrast_beta,
        double        plausibility_alpha,
        double        kl_max,
        float       * out_logits,
        double      * out_kl,
        double      * out_entropy_after,
        int32_t     * out_top_changed);
} // namespace beyond_ar
} // namespace cyber_llama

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

using namespace cyber_llama::beyond_ar;

bool is_finite_double(double v) { return std::isfinite(v); }

void test_prompt_lookup_drafter() {
    // Config sanitation clamps max_draft to [2, 8].
    PromptLookupDrafter::Config cfg;
    cfg.min_ngram = 3;
    cfg.max_ngram = 5;
    cfg.max_draft = 4;
    PromptLookupDrafter drafter(cfg);
    CHECK(drafter.config().min_ngram == 3);
    CHECK(drafter.config().max_draft == 4);

    PromptLookupDrafter::Config wild;
    wild.min_ngram = -2;
    wild.max_ngram = -3;
    wild.max_draft = 100;
    PromptLookupDrafter clamped(wild);
    CHECK(clamped.config().min_ngram == 1);
    CHECK(clamped.config().max_ngram == 1);
    CHECK(clamped.config().max_draft == 8);
    PromptLookupDrafter::Config tiny = cfg;
    tiny.max_draft = 0;
    PromptLookupDrafter clamped_low(tiny);
    CHECK(clamped_low.config().max_draft == 2);
    PromptLookupDrafter defaults;
    CHECK(defaults.config().max_draft == 8);

    // Basic repeated n-gram match and miss.
    const llama_token hit[]  = {10, 20, 30, 40, 50, 60, 70, 20, 30, 40};
    const llama_token miss[] = {10, 20, 30, 40, 50, 99, 88, 77};
    llama_token draft[8] = {};
    const int32_t n_hit = drafter.propose(hit, 10, draft, 8);
    CHECK(n_hit >= 2);
    CHECK(draft[0] == 50);
    CHECK(draft[1] == 60);
    CHECK(draft[n_hit - 1] >= 0);

    llama_token draft_miss[8] = {};
    CHECK(drafter.propose(miss, 8, draft_miss, 8) == 0);
    for (llama_token t : draft_miss) {
        CHECK(t == 0);
    }

    // Deterministic tie-break toward the most recent earlier occurrence.
    const llama_token tie[] = {1, 2, 3, 4, 5, 1, 2, 3, 7, 8, 1, 2, 3};
    llama_token tie_draft[8] = {};
    const int32_t n_tie = drafter.propose(tie, 13, tie_draft, 8);
    CHECK(n_tie >= 2);
    CHECK(tie_draft[0] == 7);
    CHECK(tie_draft[1] == 8);
    CHECK(n_tie <= drafter.config().max_draft);

    // out_cap truncates drafts deterministically.
    llama_token cap_draft[8] = {};
    const int32_t n_cap = drafter.propose(hit, 10, cap_draft, 1);
    CHECK(n_cap == 1);
    CHECK(cap_draft[0] == 50);
    CHECK(cap_draft[1] == 0);

    // Invalid arguments and short histories return zero drafts.
    CHECK(drafter.propose(nullptr, 10, draft, 8) == 0);
    CHECK(drafter.propose(hit, 10, nullptr, 8) == 0);
    CHECK(drafter.propose(hit, 10, draft, 0) == 0);
    CHECK(drafter.propose(hit, 3, draft, 8) == 0); // <= min_ngram
    CHECK(drafter.propose(hit, -1, draft, 8) == 0);
}

void test_basin_escape_v2() {
    constexpr int32_t kVocab = 16;
    std::vector<float> base(kVocab, 0.0f);
    base[1] = 6.0f;  // dominant prompt echo
    base[2] = 5.5f;  // secondary echo
    base[5] = 0.5f;  // bridge token
    base[6] = 0.2f;  // bridge token
    base[15] = -std::numeric_limits<float>::infinity();
    const llama_token prompt[] = {1, 2};
    const llama_token bridge[] = {5, 6};
    const float weights[] = {1.0f, 0.8f};

    // kl_budget == 0: exact identity, including -inf masks.
    {
        std::vector<float> logits = base;
        double hb = 0.0, ha = 0.0, wf = 0.0, kl = -1.0;
        int32_t trapped = 0;
        CHECK(sample_basin_escape_v2(logits.data(), kVocab, prompt, 2, bridge, weights, 2,
                                     2.0, 1.5, 0.0, &hb, &ha, &wf, &kl, &trapped) == 0);
        for (int32_t i = 0; i < kVocab; ++i) {
            if (i == 15) {
                CHECK(std::isinf(logits[i]) && logits[i] < 0.0f);
            } else {
                CHECK(logits[i] == base[i]);
            }
        }
        CHECK(kl == 0.0);
        CHECK(ha == hb);
    }

    // Positive KL budget: echo suppressed, bridge lifted, KL within budget.
    {
        std::vector<float> logits = base;
        const double budget = 0.25;
        double hb = 0.0, ha = 0.0, wf = 0.0, kl = -1.0;
        int32_t trapped = 0;
        CHECK(sample_basin_escape_v2(logits.data(), kVocab, prompt, 2, bridge, weights, 2,
                                     2.5, 1.5, budget, &hb, &ha, &wf, &kl, &trapped) == 0);
        CHECK(is_finite_double(hb) && is_finite_double(ha));
        CHECK(is_finite_double(wf) && wf >= 0.0 && wf <= 1.0);
        CHECK(is_finite_double(kl) && kl >= 0.0 && kl <= budget + 1e-6);
        CHECK(trapped == 1);
        CHECK(logits[1] < base[1]);
        CHECK(logits[2] < base[2]);
        CHECK(logits[5] > base[5]);
        CHECK(std::isinf(logits[15]) && logits[15] < 0.0f);
    }

    // Empty prompt/bridge: no sparse deltas, no error.
    {
        std::vector<float> logits = base;
        double hb = 0.0, ha = 0.0, wf = 0.0, kl = -1.0;
        int32_t trapped = 0;
        CHECK(sample_basin_escape_v2(logits.data(), kVocab, nullptr, 0, nullptr, nullptr, 0,
                                     1.0, 1.0, 0.3, &hb, &ha, &wf, &kl, &trapped) == 0);
        CHECK(kl == 0.0);
        CHECK(logits == base);
    }

    // Null optional outputs are allowed.
    {
        std::vector<float> logits = base;
        CHECK(sample_basin_escape_v2(logits.data(), kVocab, prompt, 2, bridge, weights, 2,
                                     1.0, 1.0, 0.1, nullptr, nullptr, nullptr, nullptr, nullptr) == 0);
    }

    // Fail-closed validation.
    {
        std::vector<float> logits = base;
        double hb = 0.0, ha = 0.0, wf = 0.0, kl = 0.0;
        int32_t trapped = 0;
        CHECK(sample_basin_escape_v2(nullptr, kVocab, prompt, 2, bridge, weights, 2,
                                     1.0, 1.0, 0.2, &hb, &ha, &wf, &kl, &trapped) < 0);
        CHECK(sample_basin_escape_v2(logits.data(), 0, prompt, 2, bridge, weights, 2,
                                     1.0, 1.0, 0.2, &hb, &ha, &wf, &kl, &trapped) < 0);
        CHECK(sample_basin_escape_v2(logits.data(), kVocab, prompt, 2, bridge, weights, 2,
                                     1.0, 1.0, -0.1, &hb, &ha, &wf, &kl, &trapped) < 0);
        CHECK(sample_basin_escape_v2(logits.data(), kVocab, prompt, 2, bridge, weights, 2,
                                     std::numeric_limits<double>::quiet_NaN(), 1.0, 0.2,
                                     &hb, &ha, &wf, &kl, &trapped) < 0);
        CHECK(sample_basin_escape_v2(logits.data(), kVocab, prompt, 2, bridge, weights, 2,
                                     1.0, 1.0, 0.2, &hb, &ha, &wf, &kl, &trapped) == 0);
        logits[3] = std::numeric_limits<float>::quiet_NaN();
        CHECK(sample_basin_escape_v2(logits.data(), kVocab, prompt, 2, bridge, weights, 2,
                                     1.0, 1.0, 0.2, &hb, &ha, &wf, &kl, &trapped) < 0);
    }
}

void test_contrastive_mobilize() {
    constexpr int32_t kVocab = 16;
    std::vector<float> main_logits(kVocab, 0.0f);
    std::vector<float> basin_logits(kVocab, 0.0f);
    main_logits[2] = 6.0f;
    main_logits[5] = 4.5f;
    main_logits[6] = 4.5f;
    main_logits[15] = -std::numeric_limits<float>::infinity();
    basin_logits[2] = 6.0f;
    basin_logits[5] = 1.0f;
    basin_logits[6] = 5.5f;
    basin_logits[15] = -std::numeric_limits<float>::infinity();

    // Differential lift of main-favored token, KL budget respected.
    {
        std::vector<float> logits = main_logits;
        double kl = -1.0, ent = -1.0;
        int32_t masked = -1;
        const double budget = 0.5;
        CHECK(sample_contrastive_mobilize(logits.data(), basin_logits.data(), kVocab,
                                          nullptr, 0, 1.5, 0.01, budget,
                                          &kl, &ent, &masked) == 0);
        CHECK(is_finite_double(kl) && kl >= 0.0 && kl <= budget + 1e-6);
        CHECK(is_finite_double(ent) && ent >= 0.0);
        CHECK(masked == 0);
        CHECK((logits[5] - main_logits[5]) > (logits[6] - main_logits[6]));
        CHECK(std::isinf(logits[15]) && logits[15] < 0.0f);
    }

    // Bans mask finite tokens and preserve pre-existing -inf.
    {
        std::vector<float> logits = main_logits;
        const llama_token banned[] = {2, 3};
        double kl = -1.0, ent = -1.0;
        int32_t masked = 0;
        CHECK(sample_contrastive_mobilize(logits.data(), basin_logits.data(), kVocab,
                                          banned, 2, 1.5, 0.01, 0.5,
                                          &kl, &ent, &masked) == 0);
        CHECK(masked >= 1);
        CHECK(std::isinf(logits[2]) && logits[2] < 0.0f);
        CHECK(std::isinf(logits[3]) && logits[3] < 0.0f);
        CHECK(std::isinf(logits[15]) && logits[15] < 0.0f);
        CHECK(is_finite_double(kl) && kl >= 0.0);
        CHECK(is_finite_double(ent) && ent >= 0.0);
    }

    // Banning all finite support fails closed with -4 without mutation.
    {
        std::vector<float> logits = {1.0f, 2.0f, 3.0f, 4.0f};
        std::vector<float> basin = {1.0f, 1.0f, 1.0f, 1.0f};
        const llama_token all[] = {0, 1, 2, 3};
        double kl = 0.0, ent = 0.0;
        int32_t masked = 0;
        CHECK(sample_contrastive_mobilize(logits.data(), basin.data(), 4, all, 4,
                                          1.5, 0.01, 0.5, &kl, &ent, &masked) == -4);
        CHECK(logits[0] == 1.0f && logits[1] == 2.0f && logits[2] == 3.0f && logits[3] == 4.0f);
    }

    // Zero budget leaves logits bit-identical (except banned masks still applied).
    {
        std::vector<float> logits = main_logits;
        double kl = -1.0, ent = -1.0;
        int32_t masked = -1;
        CHECK(sample_contrastive_mobilize(logits.data(), basin_logits.data(), kVocab,
                                          nullptr, 0, 1.5, 0.01, 0.0,
                                          &kl, &ent, &masked) == 0);
        for (int32_t i = 0; i < kVocab; ++i) {
            if (i == 15) {
                CHECK(std::isinf(logits[i]) && logits[i] < 0.0f);
            } else {
                CHECK(logits[i] == main_logits[i]);
            }
        }
        CHECK(kl == 0.0);
    }

    // Fail-closed validation.
    {
        std::vector<float> logits = main_logits;
        std::vector<float> basin = basin_logits;
        double kl = 0.0, ent = 0.0;
        int32_t masked = 0;
        CHECK(sample_contrastive_mobilize(nullptr, basin.data(), kVocab, nullptr, 0,
                                          1.5, 0.01, 0.5, &kl, &ent, &masked) < 0);
        CHECK(sample_contrastive_mobilize(logits.data(), nullptr, kVocab, nullptr, 0,
                                          1.5, 0.01, 0.5, &kl, &ent, &masked) < 0);
        CHECK(sample_contrastive_mobilize(logits.data(), basin.data(), 0, nullptr, 0,
                                          1.5, 0.01, 0.5, &kl, &ent, &masked) < 0);
        CHECK(sample_contrastive_mobilize(logits.data(), basin.data(), kVocab, nullptr, 0,
                                          -0.1, 0.01, 0.5, &kl, &ent, &masked) < 0);
        CHECK(sample_contrastive_mobilize(logits.data(), basin.data(), kVocab, nullptr, 0,
                                          1.5, 1.5, 0.5, &kl, &ent, &masked) < 0);
        CHECK(sample_contrastive_mobilize(logits.data(), basin.data(), kVocab, nullptr, 0,
                                          1.5, 0.01, -0.5, &kl, &ent, &masked) < 0);
        logits[1] = std::numeric_limits<float>::quiet_NaN();
        CHECK(sample_contrastive_mobilize(logits.data(), basin.data(), kVocab, nullptr, 0,
                                          1.5, 0.01, 0.5, &kl, &ent, &masked) < 0);
        logits = main_logits;
        basin[1] = std::numeric_limits<float>::quiet_NaN();
        CHECK(sample_contrastive_mobilize(logits.data(), basin.data(), kVocab, nullptr, 0,
                                          1.5, 0.01, 0.5, &kl, &ent, &masked) < 0);
    }
}

void test_loop_contrast_guarded() {
    const float inf = std::numeric_limits<float>::infinity();
    const float deep[4] = {4.0f, 3.0f, 1.0f, -inf};
    const float shallow[4] = {2.0f, 1.0f, 1.0f, 0.0f};
    const float sentinel = 12345.0f;
    float out[4] = {sentinel, sentinel, sentinel, sentinel};
    double kl = -1.0, ent = -1.0;
    int32_t changed = -1;

    // Invalid args/config fail closed with -1; missing shallow is typed -2.
    CHECK(apply_loop_contrast_guarded(nullptr, shallow, 4, 0.5, 0.1, 0.35,
                                      out, &kl, &ent, &changed) == -1);
    CHECK(apply_loop_contrast_guarded(deep, shallow, 0, 0.5, 0.1, 0.35,
                                      out, &kl, &ent, &changed) == -1);
    CHECK(apply_loop_contrast_guarded(deep, shallow, 4, -0.1, 0.1, 0.35,
                                      out, &kl, &ent, &changed) == -1);
    CHECK(apply_loop_contrast_guarded(deep, shallow, 4, 0.5, 1.5, 0.35,
                                      out, &kl, &ent, &changed) == -1);
    CHECK(apply_loop_contrast_guarded(deep, shallow, 4, 0.5, 0.1, -0.2,
                                      out, &kl, &ent, &changed) == -1);
    CHECK(apply_loop_contrast_guarded(deep, nullptr, 4, 0.5, 0.1, 0.35,
                                      out, &kl, &ent, &changed) == -2);
    CHECK(out[0] == sentinel && out[1] == sentinel);

    // beta == 0 is exact identity with -inf preserved.
    CHECK(apply_loop_contrast_guarded(deep, shallow, 4, 0.0, 0.1, 0.35,
                                      out, &kl, &ent, &changed) == 0);
    CHECK(out[0] == deep[0] && out[1] == deep[1] && out[2] == deep[2]);
    CHECK(std::isinf(out[3]) && out[3] < 0.0f);
    CHECK(kl == 0.0 && changed == 0 && is_finite_double(ent) && ent >= 0.0);

    // Positive beta: finite, KL within cap, mask preserved, deterministic.
    float out2[4] = {};
    double kl2 = -1.0, ent2 = -1.0;
    int32_t changed2 = -1;
    CHECK(apply_loop_contrast_guarded(deep, shallow, 4, 1.0, 0.1, 0.35,
                                      out, &kl, &ent, &changed) == 0);
    CHECK(is_finite_double(kl) && kl >= 0.0 && kl <= 0.35 + 1e-5);
    CHECK(is_finite_double(ent) && ent >= 0.0);
    CHECK(out[1] > deep[1]);
    CHECK(std::isinf(out[3]) && out[3] < 0.0f);
    CHECK(changed == 0 || changed == 1);
    CHECK(apply_loop_contrast_guarded(deep, shallow, 4, 1.0, 0.1, 0.35,
                                      out2, &kl2, &ent2, &changed2) == 0);
    CHECK(std::memcmp(out, out2, sizeof(out)) == 0);
    CHECK(kl == kl2 && changed == changed2);

    // kl_max == 0 falls back to exact deep logits.
    CHECK(apply_loop_contrast_guarded(deep, shallow, 4, 1.0, 0.1, 0.0,
                                      out, &kl, &ent, &changed) == 0);
    CHECK(std::memcmp(out, deep, sizeof(deep)) == 0);
    CHECK(kl == 0.0 && changed == 0);

    // NaN / +Inf deep logits rejected.
    float bad_nan[4] = {4.0f, 3.0f, 1.0f, std::numeric_limits<float>::quiet_NaN()};
    CHECK(apply_loop_contrast_guarded(bad_nan, shallow, 4, 1.0, 0.1, 0.35,
                                      out, &kl, &ent, &changed) == -3);
    float bad_inf[4] = {inf, 3.0f, 1.0f, 0.0f};
    CHECK(apply_loop_contrast_guarded(bad_inf, shallow, 4, 1.0, 0.1, 0.35,
                                      out, &kl, &ent, &changed) == -3);
}

void test_orthogonal_cvec_dense_builder() {
    constexpr int32_t W = 8;
    constexpr int32_t il_start = 4;
    constexpr int32_t il_end = 8;
    constexpr double kMaxRatio = 0.15;
    const std::vector<float> base = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    double h_sq = 0.0;
    for (float v : base) {
        h_sq += static_cast<double>(v) * v;
    }
    const double h_norm = std::sqrt(h_sq);
    const double cap = kMaxRatio * h_norm;

    // Single slice is broadcast to every layer in [il_start, il_end].
    std::vector<float> spec(W);
    for (int32_t i = 0; i < W; ++i) {
        spec[i] = base[i] + 0.3f * std::sin(0.5f * static_cast<float>(i) + 1.0f);
    }
    std::vector<float> dense;
    double cos = -1.0, applied = -1.0;
    CHECK(orthogonal_cvec_build_dense(spec.data(), base.data(), spec.size(), W,
                                      il_start, il_end, kMaxRatio, dense, &cos, &applied) == 0);
    CHECK(dense.size() == static_cast<size_t>(il_end) * W);
    CHECK(applied > 0.0 && applied <= cap + 1e-4);
    CHECK(std::isfinite(cos) && std::fabs(cos) <= 1e-6);
    for (int32_t il = 1; il < il_start; ++il) {
        for (int32_t i = 0; i < W; ++i) {
            CHECK(dense[static_cast<size_t>(il - 1) * W + i] == 0.0f);
        }
    }
    for (int32_t il = il_start; il <= il_end; ++il) {
        double n_sq = 0.0, dot = 0.0;
        for (int32_t i = 0; i < W; ++i) {
            const double v = dense[static_cast<size_t>(il - 1) * W + i];
            n_sq += v * v;
            dot += v * static_cast<double>(base[i]);
        }
        const double n = std::sqrt(n_sq);
        CHECK(n > 1e-4 && n <= cap + 1e-4);
        CHECK(std::fabs(dot) / (std::max(n, 1e-12) * h_norm) <= 1e-6);
        for (int32_t i = 0; i < W; ++i) {
            CHECK(dense[static_cast<size_t>(il - 1) * W + i] ==
                  dense[static_cast<size_t>(il_start - 1) * W + i]);
        }
    }

    // One slice per layer maps to layers il_start..il_end.
    const int32_t n_slices = il_end - il_start + 1;
    std::vector<float> base_multi(static_cast<size_t>(n_slices) * W);
    std::vector<float> spec_multi(static_cast<size_t>(n_slices) * W);
    for (int32_t s = 0; s < n_slices; ++s) {
        for (int32_t i = 0; i < W; ++i) {
            const size_t idx = static_cast<size_t>(s) * W + i;
            base_multi[idx] = base[i];
            spec_multi[idx] = base[i] + static_cast<float>(0.1 * (s + 1)) *
                    std::sin(0.4f * static_cast<float>(i) + static_cast<float>(s));
        }
    }
    std::vector<float> dense_multi;
    double cos_m = -1.0, applied_m = -1.0;
    CHECK(orthogonal_cvec_build_dense(spec_multi.data(), base_multi.data(), spec_multi.size(), W,
                                      il_start, il_end, kMaxRatio, dense_multi, &cos_m, &applied_m) == 0);
    CHECK(dense_multi.size() == static_cast<size_t>(il_end) * W);
    CHECK(std::isfinite(cos_m) && std::fabs(cos_m) <= 1e-6);
    CHECK(applied_m > 0.0 && applied_m <= cap + 1e-4);
    double layer_norm[5] = {};
    for (int32_t s = 0; s < n_slices; ++s) {
        double n_sq = 0.0;
        for (int32_t i = 0; i < W; ++i) {
            const double v = dense_multi[static_cast<size_t>(il_start + s - 1) * W + i];
            n_sq += v * v;
        }
        layer_norm[s] = std::sqrt(n_sq);
        CHECK(layer_norm[s] > 1e-4);
    }
    CHECK(layer_norm[4] > layer_norm[0]);

    // Invalid slice count, degenerate inputs and NaN fail closed.
    std::vector<float> two(static_cast<size_t>(2) * W, 0.5f);
    CHECK(orthogonal_cvec_build_dense(two.data(), base_multi.data(), two.size(), W,
                                      il_start, il_end, kMaxRatio, dense_multi, &cos_m, &applied_m) == -2);
    CHECK(orthogonal_cvec_build_dense(base.data(), base.data(), base.size(), W,
                                      il_start, il_end, kMaxRatio, dense_multi, &cos_m, &applied_m) == -4);
    std::vector<float> zero(W, 0.0f);
    CHECK(orthogonal_cvec_build_dense(spec.data(), zero.data(), W, W,
                                      il_start, il_end, kMaxRatio, dense_multi, &cos_m, &applied_m) == -4);
    std::vector<float> nan_spec = spec;
    nan_spec[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(orthogonal_cvec_build_dense(nan_spec.data(), base.data(), W, W,
                                      il_start, il_end, kMaxRatio, dense_multi, &cos_m, &applied_m) == -2);
    CHECK(orthogonal_cvec_build_dense(nullptr, base.data(), W, W,
                                      il_start, il_end, kMaxRatio, dense_multi, &cos_m, &applied_m) == -1);
    // Layer 0 has no cvec tensor in llama_adapter_cvec.
    CHECK(orthogonal_cvec_build_dense(spec.data(), base.data(), W, W,
                                      0, 0, kMaxRatio, dense_multi, &cos_m, &applied_m) == -2);
}

void test_subspace_cvec_dense_builder() {
    constexpr int32_t n_embd = 8;
    constexpr int32_t il_start = 1;
    constexpr int32_t il_end = 2;
    constexpr size_t len = 2u * static_cast<size_t>(n_embd);

    std::vector<float> basis(2u * n_embd, 0.0f);
    basis[0] = 1.0f;
    basis[n_embd + 1] = 1.0f;

    std::vector<float> direction(len, 0.0f);
    direction[0] = 3.0f;
    direction[1] = 4.0f;
    direction[n_embd + 0] = 1.0f;

    std::vector<float> hidden(len, 0.0f);
    hidden[0] = 1.0f;
    hidden[1] = 2.0f;
    hidden[n_embd + 1] = 2.0f;

    std::vector<float> dense;
    SubspaceCvecResult out;
    CHECK(subspace_cvec_build_dense(basis.data(), 2u, direction.data(), hidden.data(), len,
                                    n_embd, il_start, il_end, 0.1, dense, &out) == 0);
    CHECK(dense.size() == static_cast<size_t>(il_end) * n_embd);
    CHECK(out.effective_rank == 2u);
    CHECK(out.clamped);
    CHECK(out.max_hidden_cosine < 1e-6);
    CHECK(dense[0] > 0.0f && dense[1] < 0.0f);
    CHECK(dense[static_cast<size_t>(n_embd)] > 0.0f);
    double n0 = 0.0;
    for (int32_t i = 0; i < n_embd; ++i) {
        n0 += static_cast<double>(dense[i]) * static_cast<double>(dense[i]);
    }
    CHECK(std::sqrt(n0) <= 0.1 * std::sqrt(5.0) + 1e-6);
    double n1 = 0.0;
    for (int32_t i = 0; i < n_embd; ++i) {
        const double f = static_cast<double>(dense[static_cast<size_t>(n_embd) + i]);
        n1 += f * f;
    }
    CHECK(std::fabs(std::sqrt(n1) - 0.2) < 1e-6);

    // Deterministic with null result pointer.
    std::vector<float> dense2;
    CHECK(subspace_cvec_build_dense(basis.data(), 2u, direction.data(), hidden.data(), len,
                                    n_embd, il_start, il_end, 0.1, dense2, nullptr) == 0);
    CHECK(dense == dense2);

    // Broadcast single slice to both layers.
    std::vector<float> single_dir(n_embd, 0.0f);
    single_dir[0] = 1.0f;
    single_dir[1] = 1.0f;
    std::vector<float> single_hidden(n_embd, 0.0f);
    single_hidden[1] = 2.0f;
    std::vector<float> dense_b;
    SubspaceCvecResult out_b;
    CHECK(subspace_cvec_build_dense(basis.data(), 2u, single_dir.data(), single_hidden.data(),
                                    single_dir.size(), n_embd, il_start, il_end, 0.1,
                                    dense_b, &out_b) == 0);
    CHECK(dense_b.size() == static_cast<size_t>(il_end) * n_embd);
    CHECK(out_b.max_hidden_cosine < 1e-6);
    for (int32_t i = 0; i < n_embd; ++i) {
        CHECK(dense_b[i] == dense_b[static_cast<size_t>(n_embd) + i]);
    }

    // Fully orthogonalized-away direction fails closed with -4 and clears dense.
    std::vector<float> orth(len, 0.0f);
    orth[5] = 1.0f;
    orth[n_embd + 5] = 1.0f;
    CHECK(subspace_cvec_build_dense(basis.data(), 2u, orth.data(), hidden.data(), len,
                                    n_embd, il_start, il_end, 0.1, dense, &out) == -4);
    CHECK(dense.empty());

    // Invalid shapes/config.
    CHECK(subspace_cvec_build_dense(basis.data(), 0u, direction.data(), hidden.data(), len,
                                    n_embd, il_start, il_end, 0.1, dense, &out) == -2);
    CHECK(subspace_cvec_build_dense(basis.data(), 65u, direction.data(), hidden.data(), len,
                                    n_embd, il_start, il_end, 0.1, dense, &out) == -2);
    CHECK(subspace_cvec_build_dense(basis.data(), 2u, direction.data(), hidden.data(), len,
                                    n_embd, il_start, 0, 0.1, dense, &out) == -2);
    CHECK(subspace_cvec_build_dense(nullptr, 2u, direction.data(), hidden.data(), len,
                                    n_embd, il_start, il_end, 0.1, dense, &out) == -1);
    std::vector<float> nan_dir = direction;
    nan_dir[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(subspace_cvec_build_dense(basis.data(), 2u, nan_dir.data(), hidden.data(), len,
                                    n_embd, il_start, il_end, 0.1, dense, &out) == -2);
}

} // namespace

int main() {
    test_prompt_lookup_drafter();
    test_basin_escape_v2();
    test_contrastive_mobilize();
    test_loop_contrast_guarded();
    test_orthogonal_cvec_dense_builder();
    test_subspace_cvec_dense_builder();
    std::printf("beyond_ar: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
