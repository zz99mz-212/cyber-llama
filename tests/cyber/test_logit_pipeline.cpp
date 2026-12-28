// Standalone C++17 unit test for cyber_llama::logit_pipeline (R141).
// Zero external test framework dependencies.
//
// SYNTHETIC / FIXTURE ONLY: every logit vector below is written by hand or by
// a deterministic LCG. This is NOT a live model evaluation, NOT a benchmark,
// and NOT evidence of production LLM accuracy. It exercises deterministic
// ordering, exact identity controls, KL trust regions, mask preservation,
// typed NODATA failures, receipt determinism/tamper sensitivity and bounded
// work.
//
// Classical CPU numerical prototype only: no quantum algorithm or speedup.

#include "cyber_llama/logit_pipeline.hpp"

#include <algorithm>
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

using namespace cyber_llama::logit_pipeline;

const float kNegInf = -std::numeric_limits<float>::infinity();
const float kPosInf = std::numeric_limits<float>::infinity();
const float kNaN = std::numeric_limits<float>::quiet_NaN();

bool bits_equal(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    if (a.empty()) {
        return true;
    }
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

bool is_neg_inf(float v) {
    return std::isinf(v) && v < 0.0f;
}

int32_t argmax_finite(const std::vector<float> & z) {
    int32_t best = -1;
    double best_v = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < z.size(); ++i) {
        if (!std::isfinite(z[i])) {
            continue;
        }
        if (static_cast<double>(z[i]) > best_v) {
            best_v = static_cast<double>(z[i]);
            best = static_cast<int32_t>(i);
        }
    }
    return best;
}

bool is_hex64(const std::string & s) {
    if (s.size() != 64) {
        return false;
    }
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

std::vector<float> sentinel(size_t n, float v = 777.0f) {
    return std::vector<float>(n, v);
}

struct Lcg {
    uint64_t state;
    explicit Lcg(uint64_t seed) : state(seed != 0 ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t next() {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return state;
    }
    double u01() {
        next();
        return static_cast<double>(state >> 11) * (1.0 / 9007199254740992.0);
    }
};

// ---------------------------------------------------------------------------

void test_sha256_known_vectors() {
    std::printf("[SECTION] sha256_known_vectors\n");
    CHECK(sha256_hex(std::string("abc")) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex(std::string()) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    const char data[] = "abc";
    CHECK(sha256_hex(data, 3) == sha256_hex(std::string("abc")));
}

void test_empty_pipeline_identity() {
    std::printf("[SECTION] empty_pipeline_identity\n");
    const std::vector<float> in = {1.5f, -2.0f, 0.0f, kNegInf, 3.25f, -0.5f};
    std::vector<float> out = sentinel(in.size());
    StageContext ctx;
    ProcessResult r;
    CHECK(process_logits({}, in.data(), static_cast<int32_t>(in.size()), ctx,
                         out.data(), &r) == 0);
    CHECK(bits_equal(in, out));
    CHECK(r.status == 0);
    CHECK(r.typed_status == "OK");
    CHECK(r.telemetry.kl_divergence == 0.0);
    CHECK(r.telemetry.top_changed == 0);
    CHECK(r.telemetry.masked_inf_preserved == 1);
    CHECK(r.telemetry.n_stages_requested == 0);
    CHECK(is_hex64(r.receipt_sha256));

    // Determinism of the empty pipeline receipt.
    std::vector<float> out2 = sentinel(in.size());
    ProcessResult r2;
    CHECK(process_logits({}, in.data(), static_cast<int32_t>(in.size()), ctx,
                         out2.data(), &r2) == 0);
    CHECK(bits_equal(out, out2));
    CHECK(r.receipt_sha256 == r2.receipt_sha256);
}

void test_identity_controls() {
    std::printf("[SECTION] identity_controls\n");
    const std::vector<float> in = {1.0f, 0.5f, -0.5f, kNegInf, 2.0f};
    const std::vector<float> other = {0.0f, 1.0f, -1.0f, kNegInf, 0.5f};
    const int32_t prompt_ids[] = {0, 1};
    const int32_t bridge_ids[] = {2, 4};
    const float bridge_w[] = {1.0f, 0.5f};

    struct Case {
        const char * name;
        std::vector<StageConfig> stages;
        StageContext ctx;
    };
    std::vector<Case> cases;
    {
        StageConfig c;
        c.kind = StageKind::PlausibilityMask;
        c.strength = 0.0;
        cases.push_back({"plausibility alpha=0", {c}, {}});
    }
    {
        StageConfig c;
        c.kind = StageKind::Contrastive;
        c.strength = 0.0;
        c.kl_budget_nats = 1.0;
        StageContext ctx;
        ctx.contrast_logits = other.data();
        cases.push_back({"contrastive beta=0", {c}, ctx});
    }
    {
        StageConfig c;
        c.kind = StageKind::Contrastive;
        c.strength = 1.0;
        c.kl_budget_nats = 0.0;
        StageContext ctx;
        ctx.contrast_logits = other.data();
        cases.push_back({"contrastive KL=0", {c}, ctx});
    }
    {
        StageConfig c;
        c.kind = StageKind::Guidance;
        c.strength = 0.0;
        c.kl_budget_nats = 1.0;
        StageContext ctx;
        ctx.guidance_logits = other.data();
        cases.push_back({"guidance weight=0", {c}, ctx});
    }
    {
        StageConfig c;
        c.kind = StageKind::Guidance;
        c.strength = 2.0;
        c.kl_budget_nats = 0.0;
        StageContext ctx;
        ctx.guidance_logits = other.data();
        cases.push_back({"guidance KL=0", {c}, ctx});
    }
    {
        StageConfig c;
        c.kind = StageKind::BasinEscape;
        c.strength = 2.0;
        c.bridge_gain = 1.0;
        c.kl_budget_nats = 0.0;
        StageContext ctx;
        ctx.prompt_tokens = prompt_ids;
        ctx.n_prompt = 2;
        ctx.bridge_tokens = bridge_ids;
        ctx.bridge_weights = bridge_w;
        ctx.n_bridge = 2;
        cases.push_back({"basin KL=0", {c}, ctx});
    }
    {
        StageConfig c;
        c.kind = StageKind::TokenBan;
        cases.push_back({"empty ban list", {c}, {}});
    }
    {
        StageConfig c;
        c.kind = StageKind::TemperatureShift;
        c.strength = 1.0;
        cases.push_back({"temperature T=1", {c}, {}});
    }

    for (const Case & cs : cases) {
        std::vector<float> out = sentinel(in.size());
        ProcessResult r;
        const int32_t rc = process_logits(cs.stages, in.data(),
                                          static_cast<int32_t>(in.size()),
                                          cs.ctx, out.data(), &r);
        CHECK_MSG(rc == 0, cs.name);
        CHECK_MSG(bits_equal(in, out), cs.name);
        CHECK_MSG(r.telemetry.kl_divergence == 0.0, cs.name);
        CHECK_MSG(r.telemetry.top_changed == 0, cs.name);
        CHECK_MSG(r.telemetry.masked_inf_preserved == 1, cs.name);
    }
}

void test_plausibility_mask_preserves_inf() {
    std::printf("[SECTION] plausibility_mask_preserves_inf\n");
    const std::vector<float> in = {4.0f, 3.0f, 0.0f, kNegInf, -2.0f};
    StageConfig c;
    c.kind = StageKind::PlausibilityMask;
    c.strength = 0.5;
    std::vector<float> out = sentinel(in.size());
    ProcessResult r;
    CHECK(process_logits({c}, in.data(), static_cast<int32_t>(in.size()), {},
                         out.data(), &r) == 0);
    CHECK(out[0] == 4.0f);          // p ~ 0.72 >= 0.36 threshold
    CHECK(is_neg_inf(out[3]));      // original mask preserved bitwise
    CHECK(r.telemetry.n_masked >= 1);
    CHECK(r.telemetry.masked_inf_preserved == 1);
    CHECK(r.telemetry.support_size >= 1);

    // alpha = 1 keeps only the argmax support.
    c.strength = 1.0;
    std::vector<float> out2 = sentinel(in.size());
    ProcessResult r2;
    CHECK(process_logits({c}, in.data(), static_cast<int32_t>(in.size()), {},
                         out2.data(), &r2) == 0);
    CHECK(out2[0] == 4.0f);
    CHECK(r2.telemetry.support_size == 1);
    CHECK(is_neg_inf(out2[3]));
}

void test_contrastive_shifts_top_within_kl() {
    std::printf("[SECTION] contrastive_shifts_top_within_kl\n");
    const std::vector<float> main = {1.0f, 0.95f, 0.5f, 0.4f, 0.3f, 0.2f, -1.0f, kNegInf};
    const std::vector<float> other = {5.0f, -5.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    CHECK(argmax_finite(main) == 0);

    StageConfig c;
    c.kind = StageKind::Contrastive;
    c.strength = 1.0;
    c.kl_budget_nats = 0.5;
    StageContext ctx;
    ctx.contrast_logits = other.data();
    std::vector<float> out = sentinel(main.size());
    ProcessResult r;
    CHECK(process_logits({c}, main.data(), static_cast<int32_t>(main.size()),
                         ctx, out.data(), &r) == 0);
    CHECK(argmax_finite(out) == 1);
    CHECK(r.telemetry.top_changed == 1);
    CHECK(r.telemetry.kl_divergence > 0.0);
    CHECK(r.telemetry.kl_divergence <= 0.5 + 1e-5);
    CHECK(is_neg_inf(out[7]));
    CHECK(r.telemetry.masked_inf_preserved == 1);

    // Deterministic repeat.
    std::vector<float> out2 = sentinel(main.size());
    ProcessResult r2;
    CHECK(process_logits({c}, main.data(), static_cast<int32_t>(main.size()),
                         ctx, out2.data(), &r2) == 0);
    CHECK(bits_equal(out, out2));
    CHECK(r.receipt_sha256 == r2.receipt_sha256);
}

void test_guidance_shifts_top_within_kl() {
    std::printf("[SECTION] guidance_shifts_top_within_kl\n");
    const std::vector<float> main = {1.0f, 0.9f, 0.4f, 0.3f, 0.2f, -0.5f};
    const std::vector<float> guide = {4.0f, -4.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    StageConfig c;
    c.kind = StageKind::Guidance;
    c.strength = 2.0;
    c.kl_budget_nats = 0.75;
    StageContext ctx;
    ctx.guidance_logits = guide.data();
    std::vector<float> out = sentinel(main.size());
    ProcessResult r;
    CHECK(process_logits({c}, main.data(), static_cast<int32_t>(main.size()),
                         ctx, out.data(), &r) == 0);
    CHECK(argmax_finite(out) == 1);
    CHECK(r.telemetry.top_changed == 1);
    CHECK(r.telemetry.kl_divergence > 0.0);
    CHECK(r.telemetry.kl_divergence <= 0.75 + 1e-5);
}

void test_basin_trap_detect_and_escape() {
    std::printf("[SECTION] basin_trap_detect_and_escape\n");
    const std::vector<float> trapped = {8.0f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
    const int32_t prompt[] = {0, 0, 0}; // duplicates must not inflate echo mass
    const int32_t bridge[] = {3, 4};
    const float bridge_w[] = {1.0f, 0.5f};

    StageConfig c;
    c.kind = StageKind::BasinEscape;
    c.strength = 2.0;
    c.bridge_gain = 1.5;
    c.kl_budget_nats = 0.4;
    StageContext ctx;
    ctx.prompt_tokens = prompt;
    ctx.n_prompt = 3;
    ctx.bridge_tokens = bridge;
    ctx.bridge_weights = bridge_w;
    ctx.n_bridge = 2;

    std::vector<float> out = sentinel(trapped.size());
    ProcessResult r;
    CHECK(process_logits({c}, trapped.data(), static_cast<int32_t>(trapped.size()),
                         ctx, out.data(), &r) == 0);
    CHECK(r.telemetry.basin_trap_detected == 1);
    CHECK(r.telemetry.kl_divergence > 0.0);
    CHECK(r.telemetry.kl_divergence <= 0.4 + 1e-5);
    CHECK(r.telemetry.entropy_after >= r.telemetry.entropy_before - 1e-12);
    CHECK(out[0] < trapped[0]);

    // Flat distribution with no prompt echo is not a trap -> exact identity.
    const std::vector<float> flat = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int32_t prompt1[] = {0};
    StageContext ctx_flat;
    ctx_flat.prompt_tokens = prompt1;
    ctx_flat.n_prompt = 1;
    std::vector<float> out_flat = sentinel(flat.size());
    ProcessResult r_flat;
    CHECK(process_logits({c}, flat.data(), static_cast<int32_t>(flat.size()),
                         ctx_flat, out_flat.data(), &r_flat) == 0);
    CHECK(r_flat.telemetry.basin_trap_detected == 0);
    CHECK(bits_equal(flat, out_flat));
}

void test_banned_support_empty_typed_nodata() {
    std::printf("[SECTION] banned_support_empty_typed_nodata\n");
    const std::vector<float> in = {1.0f, 2.0f, 3.0f};
    const int32_t all[] = {0, 1, 2};
    StageConfig c;
    c.kind = StageKind::TokenBan;
    StageContext ctx;
    ctx.banned_tokens = all;
    ctx.n_banned = 3;
    std::vector<float> out = sentinel(in.size());
    ProcessResult r;
    CHECK(process_logits({c}, in.data(), static_cast<int32_t>(in.size()), ctx,
                         out.data(), &r) == -4);
    CHECK(r.typed_status == "NODATA:empty-support");
    CHECK(bits_equal(out, sentinel(in.size()))); // fail-closed: no mutation
    CHECK(is_hex64(r.receipt_sha256));

    // Partial ban succeeds and keeps the mask invariant.
    const int32_t one[] = {1};
    StageContext ctx1;
    ctx1.banned_tokens = one;
    ctx1.n_banned = 1;
    std::vector<float> out1 = sentinel(in.size());
    ProcessResult r1;
    CHECK(process_logits({c}, in.data(), static_cast<int32_t>(in.size()), ctx1,
                         out1.data(), &r1) == 0);
    CHECK(is_neg_inf(out1[1]));
    CHECK(out1[0] == 1.0f);
    CHECK(out1[2] == 3.0f);
    CHECK(r1.telemetry.n_banned == 1);

    // Out-of-range ban id fails closed.
    const int32_t bad[] = {3};
    StageContext ctx_bad;
    ctx_bad.banned_tokens = bad;
    ctx_bad.n_banned = 1;
    std::vector<float> out_bad = sentinel(in.size());
    CHECK(process_logits({c}, in.data(), static_cast<int32_t>(in.size()), ctx_bad,
                         out_bad.data(), nullptr) == -1);
    CHECK(bits_equal(out_bad, sentinel(in.size())));

    // All -INFINITY input is typed empty support, even with no stages.
    const std::vector<float> dead = {kNegInf, kNegInf, kNegInf};
    std::vector<float> out_dead = sentinel(dead.size());
    ProcessResult r_dead;
    CHECK(process_logits({}, dead.data(), static_cast<int32_t>(dead.size()), {},
                         out_dead.data(), &r_dead) == -4);
    CHECK(r_dead.typed_status == "NODATA:empty-support");
}

void test_config_rejection() {
    std::printf("[SECTION] config_rejection\n");
    StageConfig ban;
    ban.kind = StageKind::TokenBan;

    CHECK(validate_stages({ban, ban}) == -2); // duplicate kind

    StageConfig unsupported;
    unsupported.kind = static_cast<StageKind>(200);
    CHECK(validate_stages({unsupported}) == -2);

    StageConfig bad_alpha;
    bad_alpha.kind = StageKind::PlausibilityMask;
    bad_alpha.strength = 1.5;
    CHECK(validate_stages({bad_alpha}) == -2);

    StageConfig bad_kl;
    bad_kl.kind = StageKind::Contrastive;
    bad_kl.strength = 1.0;
    bad_kl.kl_budget_nats = -1.0;
    CHECK(validate_stages({bad_kl}) == -2);

    StageConfig bad_beta;
    bad_beta.kind = StageKind::Contrastive;
    bad_beta.strength = -1.0;
    CHECK(validate_stages({bad_beta}) == -2);

    StageConfig bad_temp;
    bad_temp.kind = StageKind::TemperatureShift;
    bad_temp.strength = 0.0;
    CHECK(validate_stages({bad_temp}) == -2);

    StageConfig bad_weight;
    bad_weight.kind = StageKind::Guidance;
    bad_weight.strength = 4.0;
    CHECK(validate_stages({bad_weight}) == -2);

    StageConfig bad_iters;
    bad_iters.kind = StageKind::Guidance;
    bad_iters.bisection_iters = 0;
    CHECK(validate_stages({bad_iters}) == -2);
    bad_iters.bisection_iters = kMaxBisectionIters + 1;
    CHECK(validate_stages({bad_iters}) == -2);

    std::vector<StageConfig> too_many(static_cast<size_t>(kMaxStages) + 1, ban);
    CHECK(validate_stages(too_many) == -6);

    // configure() rejects without clobbering a previously valid pipeline.
    LogitPipeline p({ban});
    const uint64_t d0 = p.digest();
    CHECK(p.configure({ban, ban}) == -2);
    CHECK(p.stages().size() == 1);
    CHECK(p.digest() == d0);
}

void test_determinism_order_and_tamper() {
    std::printf("[SECTION] determinism_order_and_tamper\n");
    StageConfig mask;
    mask.kind = StageKind::PlausibilityMask;
    mask.strength = 0.5;
    StageConfig temp;
    temp.kind = StageKind::TemperatureShift;
    temp.strength = 1.5;

    const std::vector<float> in = {1.0f, 0.5f, 0.25f, -0.25f, 0.0f, kNegInf};

    ProcessResult r1;
    ProcessResult r2;
    std::vector<float> o1 = sentinel(in.size());
    std::vector<float> o2 = sentinel(in.size());
    CHECK(process_logits({mask, temp}, in.data(), static_cast<int32_t>(in.size()),
                         {}, o1.data(), &r1) == 0);
    CHECK(process_logits({mask, temp}, in.data(), static_cast<int32_t>(in.size()),
                         {}, o2.data(), &r2) == 0);
    CHECK(bits_equal(o1, o2));
    CHECK(r1.receipt_sha256 == r2.receipt_sha256);
    CHECK(r1.pipeline_digest == r2.pipeline_digest);
    CHECK(is_hex64(r1.receipt_sha256));

    // In-place processing is bit-identical to the out-of-place path.
    std::vector<float> in_place = in;
    ProcessResult r3;
    CHECK(process_logits({mask, temp}, in_place.data(),
                         static_cast<int32_t>(in_place.size()), {},
                         in_place.data(), &r3) == 0);
    CHECK(bits_equal(o1, in_place));
    CHECK(r1.receipt_sha256 == r3.receipt_sha256);

    // Tampered input -> different receipt.
    std::vector<float> tampered = in;
    tampered[2] += 0.25f;
    ProcessResult r4;
    std::vector<float> o4 = sentinel(in.size());
    CHECK(process_logits({mask, temp}, tampered.data(),
                         static_cast<int32_t>(tampered.size()), {},
                         o4.data(), &r4) == 0);
    CHECK(r4.receipt_sha256 != r1.receipt_sha256);

    // Tampered config -> different digest and receipt.
    StageConfig temp2 = temp;
    temp2.strength = 1.5000001;
    ProcessResult r5;
    std::vector<float> o5 = sentinel(in.size());
    CHECK(process_logits({mask, temp2}, in.data(), static_cast<int32_t>(in.size()),
                         {}, o5.data(), &r5) == 0);
    CHECK(r5.pipeline_digest != r1.pipeline_digest);
    CHECK(r5.receipt_sha256 != r1.receipt_sha256);

    // Order dependence of the canonical digest.
    CHECK(pipeline_digest({mask, temp}) != pipeline_digest({temp, mask}));
    CHECK(pipeline_digest({mask, temp}) == pipeline_digest({mask, temp}));

    // Canonicalization: -0.0 and +0.0 encode identically.
    StageConfig z0;
    z0.kind = StageKind::TokenBan;
    z0.strength = 0.0;
    StageConfig zn0;
    zn0.kind = StageKind::TokenBan;
    zn0.strength = -0.0;
    CHECK(pipeline_digest({z0}) == pipeline_digest({zn0}));
}

void test_fail_closed_non_finite() {
    std::printf("[SECTION] fail_closed_non_finite\n");
    StageConfig any;
    any.kind = StageKind::TokenBan;

    const std::vector<std::vector<float>> bad_inputs = {
        {1.0f, kNaN, 2.0f},
        {1.0f, kPosInf, 2.0f},
    };
    for (const std::vector<float> & in : bad_inputs) {
        std::vector<float> out = sentinel(in.size());
        ProcessResult r;
        CHECK(process_logits({}, in.data(), static_cast<int32_t>(in.size()), {},
                             out.data(), &r) == -3);
        CHECK(r.typed_status == "NODATA:non-finite-logits");
        CHECK(bits_equal(out, sentinel(in.size())));
        CHECK(is_hex64(r.receipt_sha256));
    }

    const std::vector<float> main = {1.0f, 0.5f, 0.0f};
    {
        const std::vector<float> other = {0.0f, kNaN, 0.0f};
        StageConfig c;
        c.kind = StageKind::Contrastive;
        c.strength = 1.0;
        c.kl_budget_nats = 1.0;
        StageContext ctx;
        ctx.contrast_logits = other.data();
        std::vector<float> out = sentinel(main.size());
        CHECK(process_logits({c}, main.data(), static_cast<int32_t>(main.size()),
                             ctx, out.data(), nullptr) == -3);
        CHECK(bits_equal(out, sentinel(main.size())));
    }
    {
        const std::vector<float> other = {0.0f, kPosInf, 0.0f};
        StageConfig c;
        c.kind = StageKind::Guidance;
        c.strength = 1.0;
        c.kl_budget_nats = 1.0;
        StageContext ctx;
        ctx.guidance_logits = other.data();
        std::vector<float> out = sentinel(main.size());
        CHECK(process_logits({c}, main.data(), static_cast<int32_t>(main.size()),
                             ctx, out.data(), nullptr) == -3);
        CHECK(bits_equal(out, sentinel(main.size())));
    }
    {
        const int32_t bridge[] = {0};
        const float w[] = {kNaN};
        StageConfig c;
        c.kind = StageKind::BasinEscape;
        c.strength = 1.0;
        c.kl_budget_nats = 1.0;
        StageContext ctx;
        ctx.bridge_tokens = bridge;
        ctx.bridge_weights = w;
        ctx.n_bridge = 1;
        std::vector<float> out = sentinel(main.size());
        CHECK(process_logits({c}, main.data(), static_cast<int32_t>(main.size()),
                             ctx, out.data(), nullptr) == -3);
        CHECK(bits_equal(out, sentinel(main.size())));
    }
}

void test_bounds_and_stress() {
    std::printf("[SECTION] bounds_and_stress\n");
    const float tiny[4] = {0.0f, 1.0f, 2.0f, 3.0f};
    float out_tiny[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    CHECK(process_logits({}, tiny, 0, {}, out_tiny, nullptr) == -1);
    CHECK(process_logits({}, nullptr, 4, {}, out_tiny, nullptr) == -1);
    CHECK(process_logits({}, tiny, 4, {}, nullptr, nullptr) == -1);
    // n_vocab bound is checked before any read of the logits buffer.
    CHECK(process_logits({}, tiny, kMaxVocab + 1, {}, out_tiny, nullptr) == -6);

    // Bounded synthetic stress: 65536 logits through six stages.
    const int32_t n = 65536;
    std::vector<float> in(static_cast<size_t>(n));
    Lcg rng(0xC0FFEEull);
    for (int32_t i = 0; i < n; ++i) {
        in[static_cast<size_t>(i)] = static_cast<float>((rng.u01() - 0.5) * 8.0);
    }
    in[0] = kNegInf;
    in[17] = kNegInf;
    std::vector<float> other(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        other[static_cast<size_t>(i)] = std::isfinite(in[static_cast<size_t>(i)])
                ? -in[static_cast<size_t>(i)] * 0.5f
                : in[static_cast<size_t>(i)];
    }
    const int32_t prompt[] = {1, 2, 3};
    const int32_t bridge[] = {4, 5};
    const float bw[] = {1.0f, 0.5f};
    const int32_t banned[] = {6, 7, 8};

    StageConfig plaus;
    plaus.kind = StageKind::PlausibilityMask;
    plaus.strength = 0.5;
    StageConfig contra;
    contra.kind = StageKind::Contrastive;
    contra.strength = 0.5;
    contra.kl_budget_nats = 0.3;
    StageConfig basin;
    basin.kind = StageKind::BasinEscape;
    basin.strength = 1.0;
    basin.bridge_gain = 1.0;
    basin.kl_budget_nats = 0.2;
    StageConfig guide;
    guide.kind = StageKind::Guidance;
    guide.strength = 1.0;
    guide.kl_budget_nats = 0.3;
    StageConfig ban;
    ban.kind = StageKind::TokenBan;
    StageConfig temp;
    temp.kind = StageKind::TemperatureShift;
    temp.strength = 1.0;
    temp.entropy_target = 5.0;
    temp.bisection_iters = 32;

    StageContext ctx;
    ctx.contrast_logits = other.data();
    ctx.guidance_logits = other.data();
    ctx.prompt_tokens = prompt;
    ctx.n_prompt = 3;
    ctx.bridge_tokens = bridge;
    ctx.bridge_weights = bw;
    ctx.n_bridge = 2;
    ctx.banned_tokens = banned;
    ctx.n_banned = 3;

    std::vector<float> out(static_cast<size_t>(n), 0.0f);
    ProcessResult r;
    const int32_t rc = process_logits({plaus, contra, basin, guide, ban, temp},
                                      in.data(), n, ctx, out.data(), &r);
    CHECK_MSG(rc == 0, r.typed_status + " rc=" + std::to_string(rc));
    if (rc == 0) {
        CHECK(r.telemetry.support_size > 0);
        CHECK(std::isfinite(r.telemetry.kl_divergence));
        CHECK(r.telemetry.kl_divergence >= 0.0);
        CHECK(std::isfinite(r.telemetry.entropy_after));
        CHECK(r.telemetry.masked_inf_preserved == 1);
        CHECK(is_neg_inf(out[0]));
        CHECK(is_neg_inf(out[17]));
        CHECK(is_hex64(r.receipt_sha256));
    }
}

void test_temperature_entropy_target() {
    std::printf("[SECTION] temperature_entropy_target\n");
    const std::vector<float> in = {3.0f, 0.0f, 0.0f, 0.0f, 0.0f, kNegInf};
    StageConfig c;
    c.kind = StageKind::TemperatureShift;
    c.strength = 1.0;
    c.entropy_target = 1.5;
    c.bisection_iters = 40;
    std::vector<float> out = sentinel(in.size());
    ProcessResult r;
    CHECK(process_logits({c}, in.data(), static_cast<int32_t>(in.size()), {},
                         out.data(), &r) == 0);
    CHECK(std::fabs(r.telemetry.entropy_after - 1.5) < 0.05);
    CHECK(r.telemetry.entropy_after > r.telemetry.entropy_before);
    CHECK(is_neg_inf(out[5]));

    // Fixed temperature: exact scaling of finite entries.
    const std::vector<float> pow2 = {4.0f, 2.0f, -2.0f};
    StageConfig t2;
    t2.kind = StageKind::TemperatureShift;
    t2.strength = 2.0;
    std::vector<float> out2 = sentinel(pow2.size());
    CHECK(process_logits({t2}, pow2.data(), static_cast<int32_t>(pow2.size()), {},
                         out2.data(), nullptr) == 0);
    CHECK(out2[0] == 2.0f);
    CHECK(out2[1] == 1.0f);
    CHECK(out2[2] == -1.0f);
}

void test_all_stages_mask_preservation() {
    std::printf("[SECTION] all_stages_mask_preservation\n");
    const std::vector<float> in = {kNegInf, 1.0f, 0.5f, 0.25f, 0.0f, kNegInf, -0.5f, 2.0f};
    const std::vector<float> other = {kNegInf, 0.0f, 1.0f, -1.0f, 0.0f, kNegInf, 1.0f, -2.0f};
    const int32_t prompt[] = {1};
    const int32_t bridge[] = {2};
    const float bw[] = {1.0f};
    const int32_t banned[] = {3};

    StageConfig plaus;
    plaus.kind = StageKind::PlausibilityMask;
    plaus.strength = 0.2;
    StageConfig contra;
    contra.kind = StageKind::Contrastive;
    contra.strength = 0.5;
    contra.kl_budget_nats = 0.4;
    StageConfig basin;
    basin.kind = StageKind::BasinEscape;
    basin.strength = 1.0;
    basin.bridge_gain = 1.0;
    basin.kl_budget_nats = 0.3;
    StageConfig guide;
    guide.kind = StageKind::Guidance;
    guide.strength = 1.0;
    guide.kl_budget_nats = 0.4;
    StageConfig ban;
    ban.kind = StageKind::TokenBan;
    StageConfig temp;
    temp.kind = StageKind::TemperatureShift;
    temp.strength = 1.2;

    StageContext ctx;
    ctx.contrast_logits = other.data();
    ctx.guidance_logits = other.data();
    ctx.prompt_tokens = prompt;
    ctx.n_prompt = 1;
    ctx.bridge_tokens = bridge;
    ctx.bridge_weights = bw;
    ctx.n_bridge = 1;
    ctx.banned_tokens = banned;
    ctx.n_banned = 1;

    std::vector<float> out = sentinel(in.size());
    ProcessResult r;
    const int32_t rc = process_logits({plaus, contra, basin, guide, ban, temp},
                                      in.data(), static_cast<int32_t>(in.size()),
                                      ctx, out.data(), &r);
    CHECK(rc == 0);
    if (rc == 0) {
        CHECK(is_neg_inf(out[0]));
        CHECK(is_neg_inf(out[5]));
        CHECK(is_neg_inf(out[3])); // banned
        CHECK(r.telemetry.masked_inf_preserved == 1);
        CHECK(r.telemetry.n_stages_applied + r.telemetry.n_stages_skipped == 6);
    }
}

void test_status_text() {
    std::printf("[SECTION] status_text\n");
    CHECK(std::string(status_text(0)) == "OK");
    CHECK(std::string(status_text(-2)) == "NODATA:invalid-config");
    CHECK(std::string(status_text(-4)) == "NODATA:empty-support");
    CHECK(std::string(status_text(-123)) == "NODATA:unknown");
}

} // namespace

int main() {
    test_sha256_known_vectors();
    test_empty_pipeline_identity();
    test_identity_controls();
    test_plausibility_mask_preserves_inf();
    test_contrastive_shifts_top_within_kl();
    test_guidance_shifts_top_within_kl();
    test_basin_trap_detect_and_escape();
    test_banned_support_empty_typed_nodata();
    test_config_rejection();
    test_determinism_order_and_tamper();
    test_fail_closed_non_finite();
    test_bounds_and_stress();
    test_temperature_entropy_target();
    test_all_stages_mask_preservation();
    test_status_text();

    std::printf("\n%d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
