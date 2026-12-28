// Standalone C++17 unit test for cyber_llama::sampling_policy (R149).
// Zero external test framework dependencies.
//
// SYNTHETIC / FIXTURE ONLY: every logit vector and history below is hand
// constructed. This is not a live model evaluation or a benchmark. It checks
// deterministic filter supports, mask preservation, greedy/temperature=0,
// penalty behavior, seeded draws, typed failures and receipt tamper checks.
//
// Classical CPU numerical prototype only: no quantum algorithm or speedup.

#include "cyber_llama/sampling_policy.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::sampling_policy;

const float kNegInf = -std::numeric_limits<float>::infinity();
const float kPosInf = std::numeric_limits<float>::infinity();
const float kNaN = std::numeric_limits<float>::quiet_NaN();

const StageTrace * find_stage(const SampleResult & r, const char * name) {
    for (const StageTrace & s : r.trace.stages) {
        if (s.name == name) {
            return &s;
        }
    }
    return nullptr;
}

bool all_stages_monotonic(const SampleResult & r) {
    for (const StageTrace & s : r.trace.stages) {
        if (s.support_after > s.support_before) {
            return false;
        }
    }
    return true;
}

SampleResult run(const PolicyConfig & cfg, const std::vector<float> & logits,
                 const std::vector<int32_t> & history = {},
                 const TokenMask * mask = nullptr) {
    HistoryView hv;
    hv.tokens = history.empty() ? nullptr : history.data();
    hv.n_tokens = static_cast<int32_t>(history.size());
    SampleResult res;
    (void)sample_logits(cfg, logits.data(),
                        static_cast<int32_t>(logits.size()), hv, mask, &res);
    return res;
}

std::vector<float> probs_to_logits(const std::vector<float> & p) {
    std::vector<float> z;
    z.reserve(p.size());
    for (float v : p) {
        z.push_back(std::log(v));
    }
    return z;
}

void test_typed_status_and_sha() {
    CHECK(std::string(status_text(PolicyStatus::Ok)) == "OK");
    CHECK(std::string(status_text(PolicyStatus::EmptySupport)) ==
          "NODATA:empty-support");
    CHECK(std::string(status_text(PolicyStatus::LogitNaN)) ==
          "RED:logit-nan");
    CHECK(std::string(status_text(PolicyStatus::LogitPosInf)) ==
          "RED:logit-posinf");
    CHECK(std::string(status_text(PolicyStatus::TamperDetected)) ==
          "RED:tamper-detected");
    CHECK(status_is_nodata(PolicyStatus::EmptySupport));
    CHECK(!status_is_red(PolicyStatus::EmptySupport));
    CHECK(status_is_red(PolicyStatus::InvalidConfig));
    CHECK(status_is_red(PolicyStatus::TamperDetected));
    CHECK(!status_is_nodata(PolicyStatus::Ok));

    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    const std::string bytes("abc");
    CHECK(sha256_hex(bytes.data(), bytes.size()) == sha256_hex(bytes));
}

void test_token_mask_bitset() {
    TokenMask m(66, true);
    CHECK(m.size() == 66u);
    CHECK(m.words().size() == 2u);
    CHECK(m.words().back() == 3ull); // only bits 64,65 set
    CHECK(m.get(0));
    CHECK(m.get(65));
    CHECK(!m.get(66));
    CHECK(m.any());

    m.set(0, false);
    CHECK(!m.get(0));
    CHECK(m.any());
    m.set(65, false);
    CHECK(!m.get(65));
    CHECK(m.any()); // bits 1..64 still set
    m.set(65, true);
    CHECK(m.get(65));
    m.set(999, false); // out of range no-op
    m.set_all(false);
    CHECK(!m.any());
    m.set_all(true);
    CHECK(m.any());
    CHECK(m.words().back() == 3ull);
    CHECK(m.words().front() == ~0ull);
    m.reset(70, false);
    CHECK(m.size() == 70u);
    CHECK(m.words().size() == 2u);
    CHECK(!m.any());
    TokenMask empty;
    CHECK(empty.size() == 0u);
    CHECK(!empty.any());
    CHECK(!empty.get(0));
}

void test_config_validation_and_digest() {
    PolicyConfig c;
    CHECK(validate_config(c) == PolicyStatus::Ok);
    const uint64_t base = config_digest(c);
    CHECK(base != 0);

    {
        PolicyConfig x = c;
        x.seed = 1;
        CHECK(config_digest(x) != base);
    }
    {
        PolicyConfig x = c;
        x.top_k = 4;
        CHECK(config_digest(x) != base);
    }
    {
        PolicyConfig x = c;
        x.draw_mode = DrawMode::InverseCdf;
        CHECK(config_digest(x) != base);
    }
    {
        PolicyConfig x = c;
        x.greedy = true;
        CHECK(config_digest(x) != base);
    }

    auto invalid = [&](PolicyConfig x) {
        CHECK(validate_config(x) == PolicyStatus::InvalidConfig);
        const std::vector<float> logits{1.0f, 0.0f};
        SampleResult r = run(x, logits);
        CHECK(r.status == PolicyStatus::InvalidConfig);
        CHECK(r.reason == "RED:invalid-config");
        CHECK(r.token == -1);
        CHECK(r.trace.status == PolicyStatus::InvalidConfig);
        CHECK(verify_receipt(r.trace, r.receipt) == PolicyStatus::Ok);
    };

    { PolicyConfig x = c; x.temperature = -1.0; invalid(x); }
    { PolicyConfig x = c; x.temperature = kNaN; invalid(x); }
    { PolicyConfig x = c; x.temperature = kPosInf; invalid(x); }
    { PolicyConfig x = c; x.top_k = -1; invalid(x); }
    { PolicyConfig x = c; x.top_k = kMaxVocab + 1; invalid(x); }
    { PolicyConfig x = c; x.top_p = 0.0; invalid(x); }
    { PolicyConfig x = c; x.top_p = 1.01; invalid(x); }
    { PolicyConfig x = c; x.top_p = kNaN; invalid(x); }
    { PolicyConfig x = c; x.min_p = -0.01; invalid(x); }
    { PolicyConfig x = c; x.min_p = 1.01; invalid(x); }
    { PolicyConfig x = c; x.typical_p = -0.01; invalid(x); }
    { PolicyConfig x = c; x.typical_p = 1.01; invalid(x); }
    { PolicyConfig x = c; x.repetition_penalty = 0.0; invalid(x); }
    { PolicyConfig x = c; x.frequency_penalty = -0.1; invalid(x); }
    { PolicyConfig x = c; x.presence_penalty = -0.1; invalid(x); }
    { PolicyConfig x = c; x.history_window = -1; invalid(x); }
    { PolicyConfig x = c; x.dry_multiplier = -1.0; invalid(x); }
    { PolicyConfig x = c; x.dry_base = 1.0; invalid(x); }
    { PolicyConfig x = c; x.dry_allowed_length = 0; invalid(x); }
    { PolicyConfig x = c; x.dry_allowed_length = kMaxDryOrder + 1; invalid(x); }
    { PolicyConfig x = c; x.dry_window = -1; invalid(x); }
    {
        PolicyConfig x = c;
        x.draw_mode = static_cast<DrawMode>(99);
        invalid(x);
    }

    PolicyConfig ok = c;
    ok.temperature = 0.0;
    ok.greedy = true;
    ok.top_k = 1;
    ok.top_p = 1.0;
    ok.min_p = 1.0;
    ok.typical_p = 0.0;
    ok.repetition_penalty = 1.0;
    ok.dry_multiplier = 0.0;
    ok.dry_base = 2.0;
    ok.dry_allowed_length = kMaxDryOrder;
    CHECK(validate_config(ok) == PolicyStatus::Ok);
}

void test_greedy_and_temperature_zero() {
    const std::vector<float> tie_logits{1.0f, 3.0f, 3.0f, 2.0f};

    PolicyConfig greedy_cfg;
    greedy_cfg.greedy = true;
    greedy_cfg.seed = 111;
    SampleResult g1 = run(greedy_cfg, tie_logits);
    CHECK(g1.status == PolicyStatus::Ok);
    CHECK(g1.token == 1); // lowest-id tie break
    CHECK(g1.probability == 1.0);
    CHECK(g1.entropy == 0.0);
    CHECK(g1.trace.rng_draws == 0);
    CHECK(g1.trace.support_final == 4);
    const StageTrace * gstage = find_stage(g1, "greedy");
    CHECK(gstage != nullptr);
    CHECK(gstage != nullptr && gstage->enabled);
    CHECK(gstage != nullptr && gstage->aux == 1);
    CHECK(verify_receipt(g1.trace, g1.receipt) == PolicyStatus::Ok);

    PolicyConfig zero_cfg;
    zero_cfg.temperature = 0.0;
    zero_cfg.seed = 111;
    SampleResult g2 = run(zero_cfg, tie_logits);
    CHECK(g2.status == PolicyStatus::Ok);
    CHECK(g2.token == 1);
    CHECK(g2.probability == 1.0);
    CHECK(g2.entropy == 0.0);
    CHECK(g2.trace.rng_draws == 0);
    CHECK(find_stage(g2, "temperature") == nullptr);
    CHECK(find_stage(g2, "top_p") == nullptr);

    // Same config repeated is bitwise deterministic.
    SampleResult g3 = run(zero_cfg, tie_logits);
    CHECK(g3.token == g2.token);
    CHECK(g3.trace.serialize() == g2.trace.serialize());
    CHECK(g3.receipt.receipt_sha256 == g2.receipt.receipt_sha256);

    // Changing seed does not alter a greedy draw.
    PolicyConfig zero_seed2 = zero_cfg;
    zero_seed2.seed = 999;
    SampleResult g4 = run(zero_seed2, tie_logits);
    CHECK(g4.token == 1);
    CHECK(g4.trace.uniform == 0.0);

    // Greedy bypasses probabilistic filters even if one would pick otherwise.
    const std::vector<float> skew = probs_to_logits({0.5f, 0.4f, 0.1f});
    PolicyConfig filter_cfg;
    filter_cfg.typical_p = 0.1;
    filter_cfg.greedy = true;
    SampleResult gs = run(filter_cfg, skew);
    CHECK(gs.status == PolicyStatus::Ok);
    CHECK(gs.token == 0); // argmax, not typical's token 1
    CHECK(find_stage(gs, "typical") == nullptr);

    // Grammar mask removes the top token; next highest wins, -inf preserved.
    TokenMask mask(4, true);
    mask.set(1, false);
    PolicyConfig mask_cfg;
    mask_cfg.temperature = 0.0;
    SampleResult gm = run(mask_cfg, tie_logits, {}, &mask);
    CHECK(gm.status == PolicyStatus::Ok);
    CHECK(gm.token == 2);
    CHECK(gm.trace.support_initial == 4);
    CHECK(gm.trace.support_final == 3);
    CHECK(all_stages_monotonic(gm));
}

void test_mask_preservation() {
    const std::vector<float> logits{5.0f, kNegInf, 4.0f, kNegInf, 1.0f};
    PolicyConfig cfg;
    cfg.temperature = 0.7;
    cfg.top_k = 2;
    cfg.top_p = 0.9;
    cfg.min_p = 0.1;
    cfg.typical_p = 0.9;
    cfg.seed = 42;

    SampleResult r = run(cfg, logits);
    CHECK(r.status == PolicyStatus::Ok);
    CHECK(r.token != 1);
    CHECK(r.token != 3);
    CHECK(r.trace.support_initial == 3);
    CHECK(r.trace.support_final <= 3);
    CHECK(all_stages_monotonic(r));

    TokenMask mask(5, true);
    mask.set(0, false);
    mask.set(4, false);
    SampleResult rm = run(cfg, logits, {}, &mask);
    CHECK(rm.status == PolicyStatus::Ok);
    CHECK(rm.token == 2); // only finite unmasked token left
    CHECK(rm.probability == 1.0);
    CHECK(rm.entropy == 0.0);
    CHECK_MSG(std::fabs(rm.entropy) < 1e-12, "single-support entropy zero");
    CHECK(rm.trace.support_initial == 3);
    CHECK(rm.trace.support_final == 1);
    const StageTrace * gs = find_stage(rm, "grammar_mask");
    CHECK(gs != nullptr && gs->enabled && gs->support_before == 3 &&
          gs->support_after == 1);
    CHECK(all_stages_monotonic(rm));

    // Tight filters over a single finite entry keep that entry.
    const std::vector<float> single{ kNegInf, kNegInf, 2.5f, kNegInf };
    PolicyConfig tight;
    tight.temperature = 0.3;
    tight.top_p = 0.0001;
    tight.min_p = 1.0;
    tight.typical_p = 0.0001;
    tight.seed = 7;
    SampleResult rt = run(tight, single);
    CHECK(rt.status == PolicyStatus::Ok);
    CHECK(rt.token == 2);
    CHECK(rt.trace.support_initial == 1);
    CHECK(rt.trace.support_final == 1);
}

void test_top_k_support() {
    const std::vector<float> logits{3.0f, 2.0f, 1.0f, 0.0f};

    PolicyConfig c;
    c.top_k = 2;
    SampleResult r = run(c, logits);
    CHECK(r.status == PolicyStatus::Ok);
    const StageTrace * s = find_stage(r, "top_k");
    CHECK(s != nullptr && s->enabled);
    CHECK(s != nullptr && s->support_before == 4 && s->support_after == 2);
    CHECK(r.trace.support_final == 2);
    CHECK(all_stages_monotonic(r));
    CHECK(r.token == 0 || r.token == 1);

    c.top_k = 10;
    r = run(c, logits);
    s = find_stage(r, "top_k");
    CHECK(s != nullptr && s->enabled && s->support_after == 4);
    CHECK(r.trace.support_final == 4);

    c.top_k = 0;
    r = run(c, logits);
    s = find_stage(r, "top_k");
    CHECK(s != nullptr && !s->enabled && s->support_after == 4);

    c.top_k = 1;
    r = run(c, logits);
    CHECK(r.trace.support_final == 1);
    CHECK(r.token == 0);
    CHECK_MSG(std::fabs(r.probability - 1.0) < 1e-12,
              "top-1 probability normalized to 1");
}

void test_top_p_boundaries_and_tails() {
    const std::vector<float> uniform{0.0f, 0.0f, 0.0f, 0.0f};

    struct Case {
        double top_p;
        int32_t expect_support;
        bool enabled;
    };
    const Case cases[] = {
        {0.24, 1, true}, {0.25, 1, true}, {0.26, 2, true},
        {0.50, 2, true}, {0.51, 3, true}, {0.75, 3, true},
        {0.76, 4, true}, {1.00, 4, false},
    };
    for (const Case & tc : cases) {
        PolicyConfig c;
        c.top_p = tc.top_p;
        SampleResult r = run(c, uniform);
        CHECK(r.status == PolicyStatus::Ok);
        const StageTrace * s = find_stage(r, "top_p");
        CHECK(s != nullptr);
        if (s != nullptr) {
            CHECK(s->enabled == tc.enabled);
            CHECK(s->support_after == tc.expect_support);
        }
        CHECK(r.trace.support_final == tc.expect_support);
        CHECK(all_stages_monotonic(r));
    }

    // Tails are cut once cumulative probability crosses top_p.
    const std::vector<float> skew = probs_to_logits({0.9f, 0.06f, 0.04f});
    {
        PolicyConfig c;
        c.top_p = 0.5;
        SampleResult r = run(c, skew);
        CHECK(r.trace.support_final == 1);
        CHECK(r.token == 0);
        const StageTrace * s = find_stage(r, "top_p");
        CHECK(s != nullptr && s->support_after == 1);
    }
    {
        PolicyConfig c;
        c.top_p = 0.95;
        SampleResult r = run(c, skew);
        CHECK(r.trace.support_final == 2);
        const StageTrace * s = find_stage(r, "top_p");
        CHECK(s != nullptr && s->support_after == 2);
    }
}

void test_min_p_edges() {
    const std::vector<float> skew = probs_to_logits({0.6f, 0.3f, 0.1f});

    struct Case {
        double min_p;
        int32_t expect_support;
        bool enabled;
    };
    const Case cases[] = {
        {0.0, 3, false}, {0.1, 3, true}, {0.4, 2, true},
        {0.6, 1, true}, {0.99, 1, true}, {1.0, 1, true},
    };
    for (const Case & tc : cases) {
        PolicyConfig c;
        c.min_p = tc.min_p;
        SampleResult r = run(c, skew);
        CHECK(r.status == PolicyStatus::Ok);
        const StageTrace * s = find_stage(r, "min_p");
        CHECK(s != nullptr);
        if (s != nullptr) {
            CHECK(s->enabled == tc.enabled);
            CHECK(s->support_after == tc.expect_support);
        }
        CHECK(r.trace.support_final == tc.expect_support);
    }

    // min_p == 1 keeps tied maxima.
    const std::vector<float> ties{0.0f, 0.0f, -1.0f};
    PolicyConfig c;
    c.min_p = 1.0;
    SampleResult r = run(c, ties);
    CHECK(r.status == PolicyStatus::Ok);
    CHECK(r.trace.support_final == 2);
}

void test_typical_edges() {
    const std::vector<float> uniform{0.0f, 0.0f, 0.0f, 0.0f};

    {
        PolicyConfig c;
        c.typical_p = 1.0;
        SampleResult r = run(c, uniform);
        CHECK(r.trace.support_final == 4);
        const StageTrace * s = find_stage(r, "typical");
        CHECK(s != nullptr && !s->enabled && s->support_after == 4);
    }
    {
        PolicyConfig c;
        c.typical_p = 0.0;
        c.seed = 3;
        SampleResult r = run(c, uniform);
        CHECK(r.status == PolicyStatus::Ok);
        CHECK(r.trace.support_final == 1);
        CHECK(r.token == 0); // ties by token id; at least one retained
        CHECK_MSG(std::fabs(r.probability - 1.0) < 1e-12,
                  "single support renormalizes to 1");
        CHECK_MSG(std::fabs(r.entropy) < 1e-12,
                  "single support entropy is 0");
    }
    {
        PolicyConfig c;
        c.typical_p = 0.3;
        c.seed = 3;
        SampleResult r = run(c, uniform);
        CHECK(r.trace.support_final == 2);
        const StageTrace * s = find_stage(r, "typical");
        CHECK(s != nullptr && s->enabled && s->support_after == 2);
    }

    // Classical typical can select the token closest to entropy, not argmax.
    const std::vector<float> skew = probs_to_logits({0.5f, 0.4f, 0.1f});
    {
        PolicyConfig c;
        c.typical_p = 0.1;
        c.seed = 9;
        SampleResult r = run(c, skew);
        CHECK(r.status == PolicyStatus::Ok);
        CHECK(r.trace.support_final == 1);
        CHECK(r.token == 1);
        CHECK_MSG(std::fabs(r.probability - 1.0) < 1e-12,
                  "single retained support renormalizes to 1");
    }
}

void test_temperature_effect() {
    const std::vector<float> logits{2.0f, 1.0f, 0.0f};

    PolicyConfig cold;
    cold.temperature = 0.5;
    SampleResult rc = run(cold, logits);
    CHECK(rc.status == PolicyStatus::Ok);
    CHECK(rc.trace.support_final == 3);
    CHECK(find_stage(rc, "temperature") != nullptr &&
          find_stage(rc, "temperature")->enabled);

    PolicyConfig hot;
    hot.temperature = 2.0;
    SampleResult rh = run(hot, logits);
    CHECK(rh.status == PolicyStatus::Ok);
    CHECK(rh.trace.support_final == 3);
    CHECK(rc.entropy < rh.entropy);
    CHECK(rc.trace.support_initial == 3 && rc.trace.support_final == 3);

    PolicyConfig unit;
    SampleResult ru = run(unit, logits);
    const StageTrace * ts = find_stage(ru, "temperature");
    CHECK(ts != nullptr && !ts->enabled);
    CHECK(ru.entropy > rc.entropy && ru.entropy < rh.entropy);
}

void test_repetition_frequency_presence() {
    // Positive logit repetition: 2.0 / 4 -> 0.5, loses to 1.5.
    {
        PolicyConfig c;
        c.repetition_penalty = 4.0;
        c.greedy = true;
        SampleResult r0 = run(c, {2.0f, 1.5f});
        CHECK(r0.token == 0);
        SampleResult r1 = run(c, {2.0f, 1.5f}, {0});
        CHECK(r1.status == PolicyStatus::Ok);
        CHECK(r1.token == 1);
        CHECK(r1.trace.support_initial == 2);
        CHECK(r1.trace.support_final == 2);
        const StageTrace * s = find_stage(r1, "repetition");
        CHECK(s != nullptr && s->enabled);
    }
    // Negative logit repetition: -0.5 * 4 -> -2.0, loses to -1.0.
    {
        PolicyConfig c;
        c.repetition_penalty = 4.0;
        c.greedy = true;
        SampleResult r0 = run(c, {-0.5f, -1.0f});
        CHECK(r0.token == 0);
        SampleResult r1 = run(c, {-0.5f, -1.0f}, {0});
        CHECK(r1.token == 1);
    }
    // penalty == 1.0 is an exact identity control.
    {
        PolicyConfig c;
        c.repetition_penalty = 1.0;
        c.greedy = true;
        SampleResult r = run(c, {2.0f, 1.5f}, {0, 0, 0});
        CHECK(r.token == 0);
        const StageTrace * s = find_stage(r, "repetition");
        CHECK(s != nullptr && !s->enabled);
    }
    // Frequency penalty scales by count; presence applies once.
    {
        PolicyConfig freq;
        freq.frequency_penalty = 0.5;
        freq.greedy = true;
        SampleResult rf = run(freq, {2.0f, 1.2f}, {0, 0, 0});
        CHECK(rf.token == 1); // 2.0 - 1.5 = 0.5 < 1.2

        PolicyConfig pres;
        pres.presence_penalty = 0.5;
        pres.greedy = true;
        SampleResult rp = run(pres, {2.0f, 1.2f}, {0, 0, 0});
        CHECK(rp.token == 0); // 2.0 - 0.5 = 1.5 > 1.2
    }
    // history_window restricts which history tokens penalties inspect.
    {
        const std::vector<int32_t> hist{0, 1, 1};
        PolicyConfig win1;
        win1.repetition_penalty = 2.0;
        win1.history_window = 1;
        win1.greedy = true;
        SampleResult r1 = run(win1, {2.0f, 2.9f}, hist);
        CHECK(r1.token == 0); // only token 1 penalized: 1.45 < 2.0

        PolicyConfig full;
        full.repetition_penalty = 2.0;
        full.history_window = 0;
        full.greedy = true;
        SampleResult rf = run(full, {2.0f, 2.9f}, hist);
        CHECK(rf.token == 1); // 1.0 vs 1.45
    }
    // Penalties never unmask -infinity entries.
    {
        PolicyConfig c;
        c.repetition_penalty = 3.0;
        c.frequency_penalty = 0.4;
        c.presence_penalty = 0.4;
        c.greedy = true;
        SampleResult r = run(c, {1.0f, kNegInf, 0.5f}, {1});
        CHECK(r.status == PolicyStatus::Ok);
        CHECK(r.token == 0);
        CHECK(r.trace.support_initial == 2);
        CHECK(r.trace.support_final == 2);
    }
}

void test_dry_ngram_penalty() {
    // Longest suffix match length 2: suffix [1,2] matched at pos 0, followed
    // by token 3. Penalty 2.0 flips token 3 below token 4.
    const std::vector<int32_t> hist{1, 2, 3, 1, 2};
    const std::vector<float> logits{0.1f, 0.1f, 0.1f, 2.0f, 1.5f, 0.0f};
    {
        PolicyConfig c;
        c.greedy = true;
        SampleResult r0 = run(c, logits, hist);
        CHECK(r0.token == 3);
    }
    {
        PolicyConfig c;
        c.greedy = true;
        c.dry_multiplier = 2.0;
        c.dry_base = 2.0;
        c.dry_allowed_length = 2;
        SampleResult r = run(c, logits, hist);
        CHECK(r.status == PolicyStatus::Ok);
        CHECK(r.token == 4);
        const StageTrace * s = find_stage(r, "dry");
        CHECK(s != nullptr && s->enabled);
        CHECK(s != nullptr && s->aux == 2);
        CHECK(r.trace.support_initial == 6);
        CHECK(r.trace.support_final == 6);
    }
    // allowed_length above the match disables the penalty.
    {
        PolicyConfig c;
        c.greedy = true;
        c.dry_multiplier = 2.0;
        c.dry_base = 2.0;
        c.dry_allowed_length = 3;
        SampleResult r = run(c, logits, hist);
        CHECK(r.token == 3);
        const StageTrace * s = find_stage(r, "dry");
        CHECK(s != nullptr && s->aux == 0);
    }
    // Longer match length 3 scales penalty by dry_base^(L - allowed_length).
    const std::vector<int32_t> hist3{1, 2, 3, 9, 1, 2, 3};
    const std::vector<float> logits3{0.1f, 0.1f, 0.1f, 0.1f, 2.0f,
                                     0.1f, 0.1f, 0.1f, 0.1f, 3.0f};
    {
        PolicyConfig c;
        c.greedy = true;
        c.dry_multiplier = 1.0;
        c.dry_base = 2.0;
        c.dry_allowed_length = 2;
        SampleResult r = run(c, logits3, hist3);
        CHECK(r.status == PolicyStatus::Ok);
        CHECK(r.token == 4); // token 9: 3.0 - 1*2^(1) = 1.0 < 2.0
        const StageTrace * s = find_stage(r, "dry");
        CHECK(s != nullptr && s->aux == 3);
    }
    {
        PolicyConfig c;
        c.greedy = true;
        c.dry_multiplier = 1.0;
        c.dry_base = 2.0;
        c.dry_allowed_length = 4;
        SampleResult r = run(c, logits3, hist3);
        CHECK(r.token == 9);
    }
}

void test_seeded_draws() {
    const std::vector<float> logits{0.0f, 0.0f};

    PolicyConfig g;
    g.seed = 12345;
    g.draw_mode = DrawMode::GumbelMax;
    SampleResult a = run(g, logits);
    SampleResult b = run(g, logits);
    CHECK(a.status == PolicyStatus::Ok);
    CHECK(a.token == b.token);
    CHECK(a.trace.serialize() == b.trace.serialize());
    CHECK(a.receipt.receipt_sha256 == b.receipt.receipt_sha256);
    CHECK(a.trace.rng_draws == 2);
    CHECK(verify_receipt(a.trace, a.receipt) == PolicyStatus::Ok);

    PolicyConfig g2 = g;
    g2.seed = 54321;
    SampleResult c = run(g2, logits);
    CHECK(c.trace.sha256() != a.trace.sha256());
    CHECK(c.receipt.receipt_sha256 != a.receipt.receipt_sha256);

    bool gumbel_varies = false;
    int32_t first_g = -1;
    for (uint64_t seed = 0; seed < 32; ++seed) {
        PolicyConfig s = g;
        s.seed = seed;
        SampleResult r = run(s, logits);
        CHECK(r.status == PolicyStatus::Ok);
        if (seed == 0) {
            first_g = r.token;
        } else if (r.token != first_g) {
            gumbel_varies = true;
        }
        if (seed == 7) {
            SampleResult r2 = run(s, logits);
            CHECK(r2.token == r.token);
            CHECK(r2.trace.serialize() == r.trace.serialize());
        }
    }
    CHECK_MSG(gumbel_varies, "Gumbel draws should vary across seeds");

    PolicyConfig inv;
    inv.seed = 12345;
    inv.draw_mode = DrawMode::InverseCdf;
    SampleResult ia = run(inv, logits);
    SampleResult ib = run(inv, logits);
    CHECK(ia.status == PolicyStatus::Ok);
    CHECK(ia.token == ib.token);
    CHECK(ia.trace.serialize() == ib.trace.serialize());
    CHECK(ia.trace.rng_draws == 1);
    CHECK(ia.trace.uniform > 0.0 && ia.trace.uniform < 1.0);
    CHECK(ia.trace.sha256() != a.trace.sha256());

    bool cdf_varies = false;
    int32_t first_i = -1;
    for (uint64_t seed = 0; seed < 32; ++seed) {
        PolicyConfig s = inv;
        s.seed = seed;
        SampleResult r = run(s, logits);
        if (seed == 0) {
            first_i = r.token;
        } else if (r.token != first_i) {
            cdf_varies = true;
        }
        if (seed == 11) {
            SampleResult r2 = run(s, logits);
            CHECK(r2.token == r.token);
            CHECK(r2.receipt.receipt_sha256 == r.receipt.receipt_sha256);
        }
    }
    CHECK_MSG(cdf_varies, "inverse-CDF draws should vary across seeds");
}

void test_invalid_logits_and_support() {
    PolicyConfig c;
    const std::vector<float> base{1.0f, 0.5f, 0.0f};

    {
        std::vector<float> z = base;
        z[1] = kNaN;
        SampleResult r = run(c, z);
        CHECK(r.status == PolicyStatus::LogitNaN);
        CHECK(r.reason == "RED:logit-nan");
        CHECK(status_is_red(r.status));
        CHECK(r.token == -1);
        CHECK(r.trace.status == PolicyStatus::LogitNaN);
        CHECK(verify_receipt(r.trace, r.receipt) == PolicyStatus::Ok);
    }
    {
        std::vector<float> z = base;
        z[2] = kPosInf;
        SampleResult r = run(c, z);
        CHECK(r.status == PolicyStatus::LogitPosInf);
        CHECK(r.reason == "RED:logit-posinf");
        CHECK(r.token == -1);
    }
    {
        const std::vector<float> z{kNegInf, kNegInf, kNegInf};
        SampleResult r = run(c, z);
        CHECK(r.status == PolicyStatus::EmptySupport);
        CHECK(r.reason == "NODATA:empty-support");
        CHECK(status_is_nodata(r.status));
        CHECK(r.token == -1);
        CHECK(r.trace.support_initial == 0);
        CHECK(verify_receipt(r.trace, r.receipt) == PolicyStatus::Ok);
    }
    {
        TokenMask mask(3, false);
        SampleResult r = run(c, base, {}, &mask);
        CHECK(r.status == PolicyStatus::EmptySupport);
        CHECK(r.reason == "NODATA:empty-support");
        CHECK(r.trace.support_initial == 3);
        CHECK(r.trace.support_final == 0);
        CHECK(verify_receipt(r.trace, r.receipt) == PolicyStatus::Ok);
    }
    {
        SampleResult r;
        PolicyStatus s = sample_logits(c, nullptr, 3, HistoryView(), nullptr,
                                       &r);
        CHECK(s == PolicyStatus::InvalidLogits);
        CHECK(r.status == PolicyStatus::InvalidLogits);
        CHECK(r.reason == "RED:invalid-logits");
    }
    {
        SampleResult r;
        PolicyStatus s = sample_logits(c, base.data(), 0, HistoryView(),
                                       nullptr, &r);
        CHECK(s == PolicyStatus::InvalidLogits);
        CHECK(r.reason == "RED:invalid-logits");
    }
    {
        const float dummy = 0.0f;
        SampleResult r;
        PolicyStatus s = sample_logits(c, &dummy, kMaxVocab + 1,
                                       HistoryView(), nullptr, &r);
        CHECK(s == PolicyStatus::LimitExceeded);
        CHECK(r.reason == "RED:limit-exceeded");
    }
    {
        PolicyConfig x;
        const std::vector<int32_t> bad{-1};
        SampleResult r = run(x, base, bad);
        CHECK(r.status == PolicyStatus::HistoryInvalid);
        CHECK(r.reason == "RED:invalid-history");
    }
    {
        PolicyConfig x;
        const std::vector<int32_t> bad{3};
        SampleResult r = run(x, base, bad);
        CHECK(r.status == PolicyStatus::HistoryInvalid);
    }
    {
        PolicyConfig x;
        SampleResult r;
        HistoryView hv;
        hv.tokens = nullptr;
        hv.n_tokens = 1;
        PolicyStatus s = sample_logits(x, base.data(), 3, hv, nullptr, &r);
        CHECK(s == PolicyStatus::HistoryInvalid);
        CHECK(r.reason == "RED:invalid-history");
    }
    {
        PolicyConfig x;
        SampleResult r;
        const int32_t dummy = 0;
        HistoryView hv;
        hv.tokens = &dummy;
        hv.n_tokens = kMaxHistory + 1;
        PolicyStatus s = sample_logits(x, base.data(), 3, hv, nullptr, &r);
        CHECK(s == PolicyStatus::LimitExceeded);
        CHECK(r.reason == "RED:limit-exceeded");
    }
    {
        TokenMask mask(2, true);
        SampleResult r = run(c, base, {}, &mask);
        CHECK(r.status == PolicyStatus::MaskSizeMismatch);
        CHECK(r.reason == "RED:mask-size-mismatch");
    }
    {
        PolicyConfig x;
        x.temperature = 1e-300;
        const std::vector<float> extreme{std::numeric_limits<float>::max(),
                                         0.0f};
        SampleResult r = run(x, extreme);
        CHECK(r.status == PolicyStatus::NumericOverflow);
        CHECK(r.reason == "RED:numeric-overflow");
        CHECK(r.token == -1);
        CHECK(verify_receipt(r.trace, r.receipt) == PolicyStatus::Ok);
    }
}

void test_determinism_tamper_and_policy_class() {
    PolicyConfig c;
    c.temperature = 0.8;
    c.top_k = 4;
    c.top_p = 0.95;
    c.min_p = 0.05;
    c.typical_p = 0.95;
    c.repetition_penalty = 1.2;
    c.frequency_penalty = 0.1;
    c.presence_penalty = 0.1;
    c.dry_multiplier = 0.5;
    c.dry_base = 1.75;
    c.dry_allowed_length = 2;
    c.seed = 0xABCDEF12345ull;
    c.draw_mode = DrawMode::GumbelMax;

    const std::vector<float> logits{2.0f, 1.5f, 0.5f, -1.0f, kNegInf, 0.2f};
    const std::vector<int32_t> hist{0, 1, 0, 2};
    TokenMask mask(6, true);
    mask.set(3, false);

    SampleResult r1 = run(c, logits, hist, &mask);
    SampleResult r2 = run(c, logits, hist, &mask);
    CHECK(r1.status == PolicyStatus::Ok);
    CHECK(r1.token == r2.token);
    CHECK(r1.probability == r2.probability);
    CHECK(r1.trace.serialize() == r2.trace.serialize());
    CHECK(r1.trace.sha256() == r2.trace.sha256());
    CHECK(r1.receipt.receipt_sha256 == r2.receipt.receipt_sha256);
    CHECK(verify_receipt(r1.trace, r1.receipt) == PolicyStatus::Ok);
    CHECK(all_stages_monotonic(r1));
    CHECK(!r1.trace.input_sha256.empty() &&
          r1.trace.input_sha256.size() == 64);
    CHECK(!r1.trace.history_sha256.empty() &&
          r1.trace.history_sha256.size() == 64);
    CHECK(!r1.trace.grammar_mask_sha256.empty() &&
          r1.trace.grammar_mask_sha256.size() == 64);

    // Tampering with trace fields invalidates the receipt.
    {
        SampleTrace t = r1.trace;
        t.token = (t.token == 0) ? 1 : 0;
        CHECK(verify_receipt(t, r1.receipt) == PolicyStatus::TamperDetected);
        CHECK(std::string(status_text(PolicyStatus::TamperDetected)) ==
              "RED:tamper-detected");
    }
    {
        SampleTrace t = r1.trace;
        t.probability += 1e-6;
        CHECK(verify_receipt(t, r1.receipt) == PolicyStatus::TamperDetected);
    }
    {
        SampleTrace t = r1.trace;
        t.reason = "RED:forged";
        CHECK(verify_receipt(t, r1.receipt) == PolicyStatus::TamperDetected);
    }
    {
        SampleTrace t = r1.trace;
        t.stages[0].support_after += 1;
        CHECK(verify_receipt(t, r1.receipt) == PolicyStatus::TamperDetected);
    }
    {
        SampleTrace t = r1.trace;
        t.seed ^= 1u;
        CHECK(verify_receipt(t, r1.receipt) == PolicyStatus::TamperDetected);
    }
    // Tampering with the receipt itself invalidates verification.
    {
        SampleReceipt rc = r1.receipt;
        rc.receipt_sha256[0] = (rc.receipt_sha256[0] == '0') ? '1' : '0';
        CHECK(verify_receipt(r1.trace, rc) == PolicyStatus::TamperDetected);
    }
    {
        SampleReceipt rc = r1.receipt;
        rc.trace_sha256[3] = (rc.trace_sha256[3] == 'a') ? 'b' : 'a';
        CHECK(verify_receipt(r1.trace, rc) == PolicyStatus::TamperDetected);
    }
    {
        SampleReceipt rc = r1.receipt;
        rc.version = 99;
        CHECK(verify_receipt(r1.trace, rc) == PolicyStatus::TamperDetected);
    }

    // Input/history/mask changes alter the trace digest.
    {
        std::vector<float> z2 = logits;
        z2[0] = 2.0001f;
        SampleResult r3 = run(c, z2, hist, &mask);
        CHECK(r3.trace.sha256() != r1.trace.sha256());
        CHECK(r3.trace.input_sha256 != r1.trace.input_sha256);
    }
    {
        std::vector<int32_t> h2 = hist;
        h2[0] = 1;
        SampleResult r3 = run(c, logits, h2, &mask);
        CHECK(r3.trace.history_sha256 != r1.trace.history_sha256);
    }
    {
        TokenMask m2 = mask;
        m2.set(3, true);
        SampleResult r3 = run(c, logits, hist, &m2);
        CHECK(r3.trace.grammar_mask_sha256 != r1.trace.grammar_mask_sha256);
    }

    // SamplingPolicy convenience wrapper mirrors the free function.
    SamplingPolicy policy(c);
    CHECK(policy.valid());
    CHECK(policy.digest() == config_digest(c));
    SampleResult rp;
    HistoryView hv;
    hv.tokens = hist.data();
    hv.n_tokens = static_cast<int32_t>(hist.size());
    policy.sample(logits.data(), static_cast<int32_t>(logits.size()), hv,
                  &mask, &rp);
    CHECK(rp.status == PolicyStatus::Ok);
    CHECK(rp.trace.serialize() == r1.trace.serialize());
    CHECK(rp.receipt.receipt_sha256 == r1.receipt.receipt_sha256);

    PolicyConfig bad;
    bad.top_p = 0.0;
    SamplingPolicy bad_policy(bad);
    CHECK(!bad_policy.valid());
    SampleResult rb;
    PolicyStatus bs =
        bad_policy.sample(logits.data(), static_cast<int32_t>(logits.size()),
                          hv, &mask, &rb);
    CHECK(bs == PolicyStatus::InvalidConfig);
    CHECK(rb.reason == "RED:invalid-config");
    CHECK(verify_receipt(rb.trace, rb.receipt) == PolicyStatus::Ok);
}

} // namespace

int main() {
    test_typed_status_and_sha();
    test_token_mask_bitset();
    test_config_validation_and_digest();
    test_greedy_and_temperature_zero();
    test_mask_preservation();
    test_top_k_support();
    test_top_p_boundaries_and_tails();
    test_min_p_edges();
    test_typical_edges();
    test_temperature_effect();
    test_repetition_frequency_presence();
    test_dry_ngram_penalty();
    test_seeded_draws();
    test_invalid_logits_and_support();
    test_determinism_tamper_and_policy_class();

    std::printf("test_sampling_policy: %d passed, %d failed\n", g_tr.passed,
                g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
