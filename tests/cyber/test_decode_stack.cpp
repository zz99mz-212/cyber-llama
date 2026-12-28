// Standalone C++17 unit test for cyber_llama::decode_stack (R183).
// Zero external test framework dependencies.
//
// SYNTHETIC FIXTURES ONLY: every logit vector, vocabulary, schema and history
// below is hand-constructed. This is not a live model evaluation, not a
// benchmark and not evidence of production LLM quality. It checks composition
// of grammar_guard + logit_pipeline + sampling_policy, deterministic controls,
// typed NODATA/RED failures, receipts and tamper detection.
//
// Classical CPU numerical prototype only: no quantum algorithm or speedup.

#include "cyber_llama/decode_stack.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::decode_stack;
using cyber_llama::grammar_guard::Schema;
using cyber_llama::grammar_guard::SchemaType;
using cyber_llama::logit_pipeline::StageConfig;
using cyber_llama::logit_pipeline::StageContext;
using cyber_llama::logit_pipeline::StageKind;
using cyber_llama::sampling_policy::DrawMode;
using cyber_llama::sampling_policy::PolicyConfig;
using cyber_llama::sampling_policy::TokenMask;

const float kNegInf = -std::numeric_limits<float>::infinity();
const float kPosInf = std::numeric_limits<float>::infinity();
const float kNaN = std::numeric_limits<float>::quiet_NaN();

bool is_hex64(const std::string & s) {
    if (s.size() != 64) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

bool is_neg_inf(float v) {
    return std::isinf(v) && v < 0.0f;
}

bool bits_equal(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return false;
    if (a.empty()) return true;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

int32_t argmax_finite(const std::vector<float> & z) {
    int32_t best = -1;
    double best_v = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < z.size(); ++i) {
        if (!std::isfinite(z[i])) continue;
        if (static_cast<double>(z[i]) > best_v) {
            best_v = static_cast<double>(z[i]);
            best = static_cast<int32_t>(i);
        }
    }
    return best;
}

DecodeConfig greedy_config() {
    DecodeConfig cfg;
    cfg.sampling.greedy = true;
    cfg.sampling.temperature = 1.0;
    cfg.max_steps = 16;
    return cfg;
}

Schema integer_field_schema() {
    Schema obj = Schema::object();
    obj.add_field("a", Schema::integer(), true);
    return obj;
}

Schema two_optional_fields_schema() {
    Schema obj = Schema::object();
    obj.add_field("a", Schema::integer(), false);
    obj.add_field("b", Schema::integer(), false);
    return obj;
}

std::vector<std::string> integer_object_vocab() {
    return std::vector<std::string>{
            "{", "\"a\"", ":", "1", "}", "x", "2", ","};
}

std::vector<std::string> two_field_vocab() {
    return std::vector<std::string>{
            "{", "\"", "a", "b", ":", "1", "2", ",", "}", "x"};
}

const cyber_llama::sampling_policy::StageTrace * find_sampling_stage(
        const DecodeResult & r, const char * name) {
    for (const auto & stage : r.sampling.trace.stages) {
        if (stage.name == name) return &stage;
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

void test_status_tokens_and_sha() {
    std::printf("[SECTION] status_tokens_and_sha\n");
    CHECK(std::string(status_text(Status::Ok)) == "OK");
    CHECK(std::string(status_text(Status::NoDataEmptySupport)) ==
          "NODATA:empty-support");
    CHECK(std::string(status_text(Status::NoDataCancelled)) ==
          "NODATA:cancelled");
    CHECK(std::string(status_text(Status::NoDataStepBudget)) ==
          "NODATA:step-budget-exhausted");
    CHECK(std::string(status_text(Status::NoDataMissingContext)) ==
          "NODATA:missing-context");
    CHECK(std::string(status_text(Status::NoDataMissingVocabulary)) ==
          "NODATA:missing-vocabulary");
    CHECK(std::string(status_text(Status::NoDataGrammarIncomplete)) ==
          "NODATA:grammar-incomplete");
    CHECK(std::string(status_text(Status::InvalidConfig)) ==
          "RED:invalid-config");
    CHECK(std::string(status_text(Status::DuplicateStage)) ==
          "RED:duplicate-stage");
    CHECK(std::string(status_text(Status::InvalidStage)) ==
          "RED:invalid-stage");
    CHECK(std::string(status_text(Status::InvalidLogits)) ==
          "RED:invalid-logits");
    CHECK(std::string(status_text(Status::NonFiniteLogits)) ==
          "RED:non-finite-logits");
    CHECK(std::string(status_text(Status::ShapeMismatch)) ==
          "RED:shape-mismatch");
    CHECK(std::string(status_text(Status::InvalidHistory)) ==
          "RED:invalid-history");
    CHECK(std::string(status_text(Status::GrammarRejected)) ==
          "RED:grammar-rejected");
    CHECK(std::string(status_text(Status::GrammarStateError)) ==
          "RED:grammar-state-error");
    CHECK(std::string(status_text(Status::PipelineRejected)) ==
          "RED:pipeline-rejected");
    CHECK(std::string(status_text(Status::SamplerRejected)) ==
          "RED:sampler-rejected");
    CHECK(std::string(status_text(Status::NumericOverflow)) ==
          "RED:numeric-overflow");
    CHECK(std::string(status_text(Status::MaskViolation)) ==
          "RED:mask-violation");
    CHECK(std::string(status_text(Status::LimitExceeded)) ==
          "RED:limit-exceeded");
    CHECK(std::string(status_text(Status::TamperDetected)) ==
          "RED:tamper-detected");
    CHECK(std::string(status_text(Status::InvalidArgument)) ==
          "RED:invalid-argument");

    CHECK(status_is_nodata(Status::NoDataEmptySupport));
    CHECK(status_is_nodata(Status::NoDataCancelled));
    CHECK(!status_is_red(Status::NoDataEmptySupport));
    CHECK(!status_is_nodata(Status::Ok));
    CHECK(status_is_red(Status::InvalidConfig));
    CHECK(status_is_red(Status::TamperDetected));
    CHECK(!status_is_nodata(Status::InvalidConfig));

    CHECK(sha256_hex(std::string("")) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex(std::string("abc")) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(is_hex64(sha256_hex("decode-stack-test")));
}

void test_config_validation_and_canonical_stages() {
    std::printf("[SECTION] config_validation_and_canonical_stages\n");
    DecodeConfig cfg = greedy_config();
    std::string detail;
    CHECK(validate_config(cfg, &detail) == Status::Ok);
    CHECK(detail.empty());

    cfg = greedy_config();
    cfg.max_steps = 0;
    CHECK(validate_config(cfg, &detail) == Status::InvalidConfig);
    CHECK(!detail.empty());

    cfg = greedy_config();
    cfg.max_steps = kMaxSteps + 1;
    CHECK(validate_config(cfg, &detail) == Status::LimitExceeded);

    cfg = greedy_config();
    cfg.sampling.temperature = -1.0;
    CHECK(validate_config(cfg, &detail) == Status::InvalidConfig);

    StageConfig ban;
    ban.kind = StageKind::TokenBan;
    cfg = greedy_config();
    cfg.logit_stages = {ban, ban};
    CHECK(validate_config(cfg, &detail) == Status::DuplicateStage);
    CHECK(std::string(status_text(Status::DuplicateStage)) ==
          "RED:duplicate-stage");

    cfg = greedy_config();
    StageConfig bad_kind;
    bad_kind.kind = static_cast<StageKind>(200);
    cfg.logit_stages = {bad_kind};
    CHECK(validate_config(cfg, &detail) == Status::InvalidStage);

    StageConfig bad_alpha;
    bad_alpha.kind = StageKind::PlausibilityMask;
    bad_alpha.strength = 1.5;
    cfg = greedy_config();
    cfg.logit_stages = {bad_alpha};
    CHECK(validate_config(cfg, &detail) == Status::InvalidStage);

    StageConfig bad_contrast;
    bad_contrast.kind = StageKind::Contrastive;
    bad_contrast.strength = -1.0;
    cfg = greedy_config();
    cfg.logit_stages = {bad_contrast};
    CHECK(validate_config(cfg, &detail) == Status::InvalidStage);

    StageConfig bad_temp;
    bad_temp.kind = StageKind::TemperatureShift;
    bad_temp.strength = 0.0;
    cfg = greedy_config();
    cfg.logit_stages = {bad_temp};
    CHECK(validate_config(cfg, &detail) == Status::InvalidStage);

    StageConfig bad_iters;
    bad_iters.kind = StageKind::Guidance;
    bad_iters.bisection_iters = 0;
    cfg = greedy_config();
    cfg.logit_stages = {bad_iters};
    CHECK(validate_config(cfg, &detail) == Status::InvalidStage);

    cfg = greedy_config();
    cfg.logit_stages.assign(static_cast<size_t>(kMaxStages) + 1, ban);
    CHECK(validate_config(cfg, &detail) == Status::LimitExceeded);

    Schema malformed;
    malformed.type = SchemaType::Object;
    malformed.children.push_back(Schema::any()); // no field name
    cfg = greedy_config();
    cfg.grammar_schema = malformed;
    cfg.vocab = {"a"};
    CHECK(validate_config(cfg, &detail) == Status::InvalidConfig);

    cfg = greedy_config();
    cfg.grammar_schema = Schema::integer();
    CHECK(validate_config(cfg, &detail) == Status::NoDataMissingVocabulary);
    CHECK(std::string(status_text(Status::NoDataMissingVocabulary)) ==
          "NODATA:missing-vocabulary");

    // Stage declaration order is canonicalized; resulting config digest,
    // stage list and decode behavior match the canonical declaration.
    StageConfig shifted;
    shifted.kind = StageKind::TemperatureShift;
    shifted.strength = 0.5;
    StageConfig banned_stage;
    banned_stage.kind = StageKind::TokenBan;

    DecodeConfig canonical_cfg = greedy_config();
    canonical_cfg.logit_stages = {banned_stage, shifted};
    DecodeConfig reversed_cfg = greedy_config();
    reversed_cfg.logit_stages = {shifted, banned_stage};
    CHECK(validate_config(canonical_cfg, &detail) == Status::Ok);
    CHECK(validate_config(reversed_cfg, &detail) == Status::Ok);
    CHECK(decode_config_sha256(canonical_cfg) ==
          decode_config_sha256(reversed_cfg));

    DecodeStack canonical_stack;
    DecodeStack reversed_stack;
    CHECK(canonical_stack.configure(canonical_cfg) == Status::Ok);
    CHECK(reversed_stack.configure(reversed_cfg) == Status::Ok);
    CHECK(canonical_stack.config_sha256() ==
          reversed_stack.config_sha256());
    CHECK(canonical_stack.config_sha256() ==
          decode_config_sha256(canonical_cfg));
    CHECK(canonical_stack.stages().size() == 2);
    CHECK(reversed_stack.stages().size() == 2);
    CHECK(reversed_stack.stages()[0].kind == StageKind::TokenBan);
    CHECK(reversed_stack.stages()[1].kind == StageKind::TemperatureShift);
    CHECK(canonical_stack.stage_digest() == reversed_stack.stage_digest());

    const int32_t banned[] = {0};
    StageContext ctx;
    ctx.banned_tokens = banned;
    ctx.n_banned = 1;
    const std::vector<float> logits = {2.0f, 1.5f, 0.5f};
    DecodeResult rc;
    DecodeResult rr;
    std::vector<float> out_c(logits.size(), 0.0f);
    std::vector<float> out_r(logits.size(), 0.0f);
    CHECK(canonical_stack.decode_step(logits.data(), 3, nullptr, 0, ctx, false,
                                      &rc, out_c.data()) == Status::Ok);
    CHECK(reversed_stack.decode_step(logits.data(), 3, nullptr, 0, ctx, false,
                                     &rr, out_r.data()) == Status::Ok);
    CHECK(canonical_stack.steps_used() == 1);
    CHECK(reversed_stack.steps_used() == 1);
    CHECK(rc.token == rr.token);
    CHECK(rc.probability == rr.probability);
    CHECK(rc.pipeline_result.receipt_sha256 ==
          rr.pipeline_result.receipt_sha256);
    CHECK(rc.sampling.receipt.receipt_sha256 ==
          rr.sampling.receipt.receipt_sha256);
    CHECK(bits_equal(out_c, out_r));
    CHECK(is_neg_inf(out_r[0])); // banned token
    CHECK(rc.telemetry.stages_reordered == 0);
    CHECK(rr.telemetry.stages_reordered == 1);
    CHECK(verify_result(rc) == Status::Ok);
    CHECK(verify_result(rr) == Status::Ok);

    // Invalid reconfigure is atomic: old config/state remain usable.
    const std::string old_sha = reversed_stack.config_sha256();
    DecodeConfig bad = greedy_config();
    bad.logit_stages = {ban, ban};
    CHECK(reversed_stack.configure(bad) == Status::DuplicateStage);
    CHECK(reversed_stack.configured());
    CHECK(reversed_stack.config_sha256() == old_sha);
    CHECK(reversed_stack.steps_used() == 1);
    DecodeResult again;
    CHECK(reversed_stack.decode_step(logits.data(), 3, nullptr, 0, ctx, false,
                                     &again) == Status::Ok);
    CHECK(again.status == Status::Ok);
}

void test_grammar_mask_and_rejection() {
    std::printf("[SECTION] grammar_mask_and_rejection\n");
    DecodeConfig cfg = greedy_config();
    cfg.grammar_schema = integer_field_schema();
    cfg.vocab = integer_object_vocab();
    cfg.max_steps = 16;

    DecodeStack stack;
    CHECK(stack.configure(cfg) == Status::Ok);
    CHECK(stack.finish() == Status::NoDataGrammarIncomplete);

    // Step 1: only "{" is grammar-valid; high logits on invalid tokens lose.
    std::vector<float> logits = {1.0f, 2.0f, 2.0f, 9.0f, 8.0f, 10.0f, 2.0f, 2.0f};
    std::vector<float> out(logits.size(), 777.0f);
    DecodeResult r1;
    CHECK(stack.decode_step(logits.data(), 8, nullptr, 0, StageContext(), false,
                            &r1, out.data()) == Status::Ok);
    CHECK(r1.status == Status::Ok);
    CHECK(r1.reason == "OK");
    CHECK(r1.token == 0); // "{"
    CHECK(r1.telemetry.grammar_mask_allowed == 1);
    CHECK(r1.telemetry.grammar_mask_rejected == 7);
    CHECK(r1.telemetry.combined_mask_present == 1);
    CHECK(r1.telemetry.combined_mask_allowed == 1);
    CHECK(r1.telemetry.support_after_mask == 1);
    CHECK(r1.telemetry.support_final == 1);
    CHECK(r1.telemetry.masked_inf_preserved == 1);
    CHECK(out[0] == 1.0f);
    for (size_t i = 1; i < out.size(); ++i) {
        CHECK(is_neg_inf(out[i]));
    }
    CHECK(is_hex64(r1.trace.telemetry.grammar_mask_sha256));
    CHECK(r1.trace.telemetry.grammar_state_sha256_before !=
          r1.trace.telemetry.grammar_state_sha256_after);
    CHECK(r1.trace.telemetry.grammar_state_sha256_after ==
          stack.grammar_state_sha256());
    CHECK(verify_result(r1) == Status::Ok);

    std::vector<int32_t> history;
    history.push_back(r1.token);

    // Step 2: object key "a" is the only valid candidate.
    logits = {0.0f, 1.0f, 5.0f, 5.0f, 10.0f, 9.0f, 5.0f, 5.0f};
    DecodeResult r2;
    CHECK(stack.decode_step(logits.data(), 8, history.data(),
                            static_cast<int32_t>(history.size()), StageContext(),
                            false, &r2) == Status::Ok);
    CHECK(r2.token == 1); // "\"a\""
    CHECK(r2.telemetry.grammar_mask_allowed == 1);
    CHECK(verify_result(r2) == Status::Ok);
    CHECK(r2.trace.prev_receipt_sha256 == r1.receipt.receipt_sha256);
    history.push_back(r2.token);

    // Step 3: colon.
    logits = {5.0f, 5.0f, 1.0f, 5.0f, 9.0f, 10.0f, 5.0f, 5.0f};
    DecodeResult r3;
    CHECK(stack.decode_step(logits.data(), 8, history.data(),
                            static_cast<int32_t>(history.size()), StageContext(),
                            false, &r3) == Status::Ok);
    CHECK(r3.token == 2); // ":"
    CHECK(r3.telemetry.grammar_mask_allowed == 1);
    CHECK(verify_result(r3) == Status::Ok);
    history.push_back(r3.token);

    // Step 4: integer value; "2" (id 6) has higher logit than "1" (id 3).
    logits = {0.0f, 0.0f, 0.0f, 2.0f, 9.0f, 10.0f, 4.0f, 0.0f};
    DecodeResult r4;
    CHECK(stack.decode_step(logits.data(), 8, history.data(),
                            static_cast<int32_t>(history.size()), StageContext(),
                            false, &r4) == Status::Ok);
    CHECK(r4.token == 6); // "2"
    CHECK(verify_result(r4) == Status::Ok);
    history.push_back(r4.token);

    // Step 5: close object.
    logits = {0.0f, 0.0f, 0.0f, 0.0f, 5.0f, 10.0f, 0.0f, 0.0f};
    DecodeResult r5;
    CHECK(stack.decode_step(logits.data(), 8, history.data(),
                            static_cast<int32_t>(history.size()), StageContext(),
                            false, &r5) == Status::Ok);
    CHECK(r5.token == 4); // "}"
    CHECK(verify_result(r5) == Status::Ok);
    history.push_back(r5.token);
    CHECK(stack.steps_used() == 5);
    CHECK(stack.finish() == Status::Ok);
    CHECK(stack.generated() == std::vector<int32_t>({0, 1, 2, 6, 4}));

    // Complete root rejects every trailing non-whitespace token.
    DecodeResult r6;
    logits = {5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 10.0f, 5.0f, 5.0f};
    CHECK(stack.decode_step(logits.data(), 8, history.data(),
                            static_cast<int32_t>(history.size()), StageContext(),
                            false, &r6) == Status::NoDataEmptySupport);
    CHECK(r6.reason == "NODATA:empty-support");
    CHECK(r6.token == -1);
    CHECK(r6.probability == 0.0);
    CHECK(r6.telemetry.combined_mask_present == 1);
    CHECK(r6.telemetry.combined_mask_allowed == 0);
    CHECK(r6.telemetry.sampler_ran == 0);
    CHECK(stack.steps_used() == 5);
    CHECK(verify_result(r6) == Status::Ok);
}

void test_greedy_control_and_identity() {
    std::printf("[SECTION] greedy_control_and_identity\n");
    const std::vector<float> logits = {1.5f, 3.25f, 3.25f, kNegInf, 0.0f, -2.0f};

    // Empty stages, greedy matched control: exact argmax tie -> lowest id.
    DecodeConfig cfg = greedy_config();
    DecodeStack stack;
    CHECK(stack.configure(cfg) == Status::Ok);
    CHECK(stack.config_sha256() == decode_config_sha256(cfg));
    DecodeResult r;
    std::vector<float> out(logits.size(), 777.0f);
    CHECK(stack.decode_step(logits.data(), static_cast<int32_t>(logits.size()),
                            nullptr, 0, StageContext(), false, &r,
                            out.data()) == Status::Ok);
    CHECK(r.token == 1);
    CHECK(r.probability == 1.0);
    CHECK(r.entropy == 0.0);
    CHECK(r.uniform == 0.0);
    CHECK(r.rng_draws == 0);
    CHECK(r.telemetry.greedy_control == 1);
    CHECK(r.telemetry.logits_identity == 1);
    CHECK(r.telemetry.masked_inf_preserved == 1);
    CHECK(r.telemetry.input_masked_neg_inf == 1);
    CHECK(r.telemetry.support_after_logit_stages == 5);
    CHECK(r.telemetry.stages_requested == 0);
    CHECK(r.telemetry.stages_applied == 0);
    CHECK(bits_equal(logits, out));
    CHECK(is_neg_inf(out[3]));
    CHECK(verify_result(r) == Status::Ok);

    // temperature == 0 is also greedy, with no RNG draws.
    cfg = greedy_config();
    cfg.sampling.greedy = false;
    cfg.sampling.temperature = 0.0;
    cfg.sampling.top_k = 2;
    cfg.sampling.top_p = 0.5;
    stack = DecodeStack();
    CHECK(stack.configure(cfg) == Status::Ok);
    DecodeResult gtz;
    CHECK(stack.decode_step(logits.data(), static_cast<int32_t>(logits.size()),
                            nullptr, 0, StageContext(), false, &gtz) == Status::Ok);
    CHECK(gtz.token == 1);
    CHECK(gtz.probability == 1.0);
    CHECK(gtz.entropy == 0.0);
    CHECK(gtz.rng_draws == 0);
    CHECK(gtz.telemetry.greedy_control == 1);
    CHECK(verify_result(gtz) == Status::Ok);

    // beta == 0 contrastive stage is bitwise identity when context is valid.
    StageConfig zero_beta;
    zero_beta.kind = StageKind::Contrastive;
    zero_beta.strength = 0.0;
    zero_beta.kl_budget_nats = 0.5;
    cfg = greedy_config();
    cfg.logit_stages = {zero_beta};
    const std::vector<float> contrast = {-1.0f, 5.0f, 2.0f, 0.0f, 1.0f, 0.25f};
    StageContext ctx;
    ctx.contrast_logits = contrast.data();
    DecodeStack beta0;
    CHECK(beta0.configure(cfg) == Status::Ok);
    DecodeResult rb;
    std::vector<float> out_b(logits.size(), 777.0f);
    CHECK(beta0.decode_step(logits.data(), static_cast<int32_t>(logits.size()),
                            nullptr, 0, ctx, false, &rb,
                            out_b.data()) == Status::Ok);
    CHECK(rb.token == 1);
    CHECK(rb.telemetry.logits_identity == 1);
    CHECK(rb.telemetry.masked_inf_preserved == 1);
    CHECK(rb.telemetry.stages_requested == 1);
    CHECK(rb.telemetry.stages_applied == 0);
    CHECK(rb.telemetry.stages_skipped == 1);
    CHECK(rb.telemetry.pipeline_kl_divergence == 0.0);
    CHECK(bits_equal(logits, out_b));
    CHECK(verify_result(rb) == Status::Ok);

    // out_logits is fail-closed (untouched) on a nonfinite input.
    std::vector<float> bad = {0.0f, kNaN, 1.0f};
    std::vector<float> sentinel(bad.size(), 123.0f);
    DecodeResult rbad;
    CHECK(stack.decode_step(bad.data(), 3, nullptr, 0, StageContext(), false,
                            &rbad, sentinel.data()) == Status::NonFiniteLogits);
    CHECK(bits_equal(sentinel, std::vector<float>(bad.size(), 123.0f)));
    CHECK(rbad.reason == "RED:non-finite-logits");
    CHECK(stack.steps_used() == 1); // prior gtz succeeded
    CHECK(verify_result(rbad) == Status::Ok);
}

void test_logit_intervention_integration() {
    std::printf("[SECTION] logit_intervention_integration\n");
    StageConfig contrast;
    contrast.kind = StageKind::Contrastive;
    contrast.strength = 1.0;
    contrast.kl_budget_nats = 0.5;
    StageConfig guidance;
    guidance.kind = StageKind::Guidance;
    guidance.strength = 2.0;
    guidance.kl_budget_nats = 0.75;

    DecodeConfig cfg = greedy_config();
    cfg.logit_stages = {guidance, contrast}; // canonicalized to contrast, guidance
    cfg.max_steps = 4;
    DecodeStack stack;
    CHECK(stack.configure(cfg) == Status::Ok);

    const std::vector<float> main = {1.0f, 0.9f, 0.4f, 0.3f, 0.2f, -0.5f, kNegInf};
    const std::vector<float> other = {5.0f, -5.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> guide = {4.0f, -4.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    StageContext ctx;
    ctx.contrast_logits = other.data();
    ctx.guidance_logits = guide.data();

    DecodeResult r;
    std::vector<float> out(main.size(), 777.0f);
    CHECK(stack.decode_step(main.data(), static_cast<int32_t>(main.size()),
                            nullptr, 0, ctx, false, &r,
                            out.data()) == Status::Ok);
    CHECK(r.telemetry.stages_requested == 2);
    CHECK(r.telemetry.stages_applied == 2);
    CHECK(r.telemetry.masked_inf_preserved == 1);
    CHECK(r.telemetry.logits_identity == 0);
    CHECK(r.telemetry.pipeline_kl_divergence > 0.0);
    CHECK(is_neg_inf(out[6]));
    CHECK(r.token == argmax_finite(out));
    CHECK(verify_result(r) == Status::Ok);

    // Missing required stage context is typed NODATA and does not mutate state.
    DecodeResult missing;
    const int32_t before_steps = stack.steps_used();
    const std::string before_grammar = stack.grammar_state_sha256();
    CHECK(stack.decode_step(main.data(), static_cast<int32_t>(main.size()),
                            nullptr, 0, StageContext(), false,
                            &missing) == Status::NoDataMissingContext);
    CHECK(missing.reason == "NODATA:missing-context");
    CHECK(stack.steps_used() == before_steps);
    CHECK(stack.grammar_state_sha256() == before_grammar);
    CHECK(missing.pipeline_ran);
    CHECK(!missing.sampler_ran);
    CHECK(verify_result(missing) == Status::Ok);
}

void test_filters_grammar_sampling_integration() {
    std::printf("[SECTION] filters_grammar_sampling_integration\n");
    DecodeConfig cfg = greedy_config();
    cfg.grammar_schema = two_optional_fields_schema();
    cfg.vocab = two_field_vocab();
    StageConfig ban;
    ban.kind = StageKind::TokenBan;
    cfg.logit_stages = {ban};
    cfg.sampling.greedy = false;
    cfg.sampling.temperature = 0.65;
    cfg.sampling.top_k = 3;
    cfg.sampling.top_p = 0.95;
    cfg.sampling.repetition_penalty = 1.05;
    cfg.sampling.frequency_penalty = 0.05;
    cfg.sampling.presence_penalty = 0.02;
    cfg.sampling.seed = 4242;
    cfg.sampling.draw_mode = DrawMode::GumbelMax;
    cfg.max_steps = 16;

    DecodeStack stack;
    CHECK(stack.configure(cfg) == Status::Ok);

    const int32_t banned[] = {3, 9}; // "b" and raw key char "x"
    StageContext ctx;
    ctx.banned_tokens = banned;
    ctx.n_banned = 2;
    std::vector<int32_t> history;
    auto run = [&](std::vector<float> logits, DecodeResult & out) {
        DecodeInput in;
        in.logits = logits.data();
        in.n_vocab = static_cast<int32_t>(logits.size());
        in.history = history.empty() ? nullptr : history.data();
        in.n_history = static_cast<int32_t>(history.size());
        in.stage_context = ctx;
        std::vector<float> out_logits(logits.size(), 0.0f);
        const Status st = stack.decode_step(in, &out, out_logits.data());
        if (st == Status::Ok) {
            history.push_back(out.token);
        }
        return std::make_pair(st, out_logits);
    };

    // Step 1: grammar forces "{" even with high invalid/other logits; sampling
    // filters are exercised in non-greedy mode.
    std::vector<float> logits(10, 0.0f);
    logits[9] = 12.0f; // x invalid
    logits[8] = 6.0f;  // }
    logits[0] = 4.0f;  // {
    DecodeResult r1;
    auto s1 = run(logits, r1);
    CHECK(s1.first == Status::Ok);
    CHECK(r1.token == 0);
    CHECK(!r1.telemetry.greedy_control);
    CHECK(r1.sampling.trace.grammar_mask_sha256 != "none");
    const auto * grammar_stage = find_sampling_stage(r1, "grammar_mask");
    CHECK(grammar_stage != nullptr && grammar_stage->enabled);
    CHECK(find_sampling_stage(r1, "top_k") != nullptr);
    CHECK(find_sampling_stage(r1, "top_p") != nullptr);
    CHECK(find_sampling_stage(r1, "dry") != nullptr);
    CHECK(r1.telemetry.masked_inf_preserved == 1);
    CHECK(r1.telemetry.support_final == 1);
    CHECK(verify_result(r1) == Status::Ok);

    // Step 2: after "{", both quote (id 1) and close brace (id 8) are valid.
    logits.assign(10, 0.0f);
    logits[9] = 15.0f; // x invalid
    logits[1] = 8.0f;  // quote
    logits[8] = 1.0f;  // }
    DecodeResult r2;
    auto s2 = run(logits, r2);
    CHECK(s2.first == Status::Ok);
    CHECK(r2.token == 1); // quote opens key
    CHECK(r2.telemetry.grammar_mask_allowed >= 2);
    CHECK(verify_result(r2) == Status::Ok);

    // Step 3: key chars "a" (id 2) and "b" (id 3) are grammar-valid, but the
    // logit TokenBan stage bans "b"; grammar mask + intervention combine.
    logits.assign(10, 0.0f);
    logits[9] = 20.0f; // x invalid
    logits[3] = 7.0f;  // b (banned by stage)
    logits[2] = 2.0f;  // a
    DecodeResult r3;
    auto s3 = run(logits, r3);
    CHECK(s3.first == Status::Ok);
    CHECK(r3.token == 2); // a
    CHECK(is_neg_inf(s3.second[3]));
    CHECK(is_neg_inf(s3.second[9]));
    CHECK(r3.telemetry.masked_inf_preserved == 1);
    CHECK(r3.telemetry.stages_requested == 1);
    CHECK(r3.telemetry.grammar_mask_allowed >= 2);
    CHECK(r3.telemetry.combined_mask_allowed == r3.telemetry.grammar_mask_allowed);
    CHECK(verify_result(r3) == Status::Ok);

    // Step 4: close key quote.
    logits.assign(10, 0.0f);
    logits[9] = 20.0f;
    logits[1] = 10.0f; // quote closes "a"
    logits[2] = 0.0f;
    logits[3] = 0.0f;
    DecodeResult r4;
    auto s4 = run(logits, r4);
    CHECK(s4.first == Status::Ok);
    CHECK(r4.token == 1);
    CHECK(verify_result(r4) == Status::Ok);

    // Step 5: colon forced.
    logits.assign(10, 0.0f);
    logits[9] = 20.0f;
    logits[4] = 5.0f; // ":"
    DecodeResult r5;
    auto s5 = run(logits, r5);
    CHECK(s5.first == Status::Ok);
    CHECK(r5.token == 4);
    CHECK(verify_result(r5) == Status::Ok);

    // Step 6: integer value chooses between "1" and "2" via seeded sampling.
    logits.assign(10, 0.0f);
    logits[9] = 20.0f;
    logits[5] = 1.5f; // "1"
    logits[6] = 2.0f; // "2"
    DecodeResult r6;
    auto s6 = run(logits, r6);
    CHECK(s6.first == Status::Ok);
    CHECK(r6.token == 5 || r6.token == 6);
    CHECK(r6.probability > 0.0 && r6.probability <= 1.0);
    CHECK(verify_result(r6) == Status::Ok);

    // Step 7: close object.
    logits.assign(10, 0.0f);
    logits[9] = 20.0f;
    logits[8] = 10.0f; // "}"
    logits[5] = 0.0f;
    logits[6] = 0.0f;
    logits[7] = 0.0f; // ","
    DecodeResult r7;
    auto s7 = run(logits, r7);
    CHECK(s7.first == Status::Ok);
    CHECK(r7.token == 8);
    CHECK(is_neg_inf(s7.second[9]));
    CHECK(verify_result(r7) == Status::Ok);
    CHECK(stack.steps_used() == 7);
    CHECK(stack.finish() == Status::Ok);

    // Replaying the exact synthetic sequence is bit-identical.
    DecodeStack replay;
    CHECK(replay.configure(cfg) == Status::Ok);
    // Reset this stack and replay quickly through the same lambda path by
    // checking the first step receipt is identical after reset.
    CHECK(stack.reset() == Status::Ok);
    history.clear();
    DecodeResult r1b;
    logits.assign(10, 0.0f);
    logits[9] = 12.0f;
    logits[8] = 6.0f;
    logits[0] = 4.0f;
    auto s1b = run(logits, r1b);
    CHECK(s1b.first == Status::Ok);
    CHECK(r1b.token == r1.token);
    CHECK(r1b.receipt.receipt_sha256 == r1.receipt.receipt_sha256);
    CHECK(r1b.trace.prev_receipt_sha256 == "none");
    CHECK(verify_result(r1b) == Status::Ok);
}

void test_empty_support_and_typed_errors() {
    std::printf("[SECTION] empty_support_and_typed_errors\n");
    DecodeConfig cfg = greedy_config();
    cfg.max_steps = 2;

    // Unconfigured decoder fails closed with a valid receipt.
    DecodeStack fresh;
    DecodeResult unconf;
    const std::vector<float> ok_logits = {1.0f, 2.0f, 0.5f};
    CHECK(fresh.decode_step(ok_logits.data(), 3, nullptr, 0, StageContext(),
                            false, &unconf) == Status::InvalidConfig);
    CHECK(unconf.reason == "RED:invalid-config");
    CHECK(fresh.reset() == Status::InvalidConfig);
    CHECK(verify_result(unconf) == Status::Ok);

    DecodeStack stack;
    CHECK(stack.configure(cfg) == Status::Ok);

    // Null pointer / non-positive n_vocab.
    DecodeResult r;
    CHECK(stack.decode_step(nullptr, 3, nullptr, 0, StageContext(), false,
                            &r) == Status::InvalidLogits);
    CHECK(r.reason == "RED:invalid-logits");
    CHECK(verify_result(r) == Status::Ok);
    CHECK(stack.decode_step(ok_logits.data(), 0, nullptr, 0, StageContext(),
                            false, &r) == Status::InvalidLogits);

    // Limit exceeded before reading logits.
    const float dummy = 0.0f;
    CHECK(stack.decode_step(&dummy, kMaxVocab + 1, nullptr, 0, StageContext(),
                            false, &r) == Status::LimitExceeded);
    CHECK(r.reason == "RED:limit-exceeded");

    // Empty finite support: all -INFINITY.
    const std::vector<float> dead = {kNegInf, kNegInf, kNegInf};
    CHECK(stack.decode_step(dead.data(), 3, nullptr, 0, StageContext(), false,
                            &r) == Status::NoDataEmptySupport);
    CHECK(r.reason == "NODATA:empty-support");
    CHECK(r.token == -1);
    CHECK(verify_result(r) == Status::Ok);
    CHECK(stack.steps_used() == 0);

    // NaN and +INFINITY typed RED.
    const std::vector<float> nan_logits = {0.0f, kNaN, 1.0f};
    CHECK(stack.decode_step(nan_logits.data(), 3, nullptr, 0, StageContext(),
                            false, &r) == Status::NonFiniteLogits);
    CHECK(r.reason == "RED:non-finite-logits");
    CHECK(verify_result(r) == Status::Ok);
    const std::vector<float> pinf_logits = {0.0f, kPosInf, 1.0f};
    CHECK(stack.decode_step(pinf_logits.data(), 3, nullptr, 0, StageContext(),
                            false, &r) == Status::NonFiniteLogits);
    CHECK(verify_result(r) == Status::Ok);

    // History validation.
    const int32_t bad_hist[] = {0, 99};
    CHECK(stack.decode_step(ok_logits.data(), 3, bad_hist, 2, StageContext(),
                            false, &r) == Status::InvalidHistory);
    CHECK(r.reason == "RED:invalid-history");
    CHECK(stack.decode_step(ok_logits.data(), 3, nullptr, 1, StageContext(),
                            false, &r) == Status::InvalidHistory);
    CHECK(stack.decode_step(ok_logits.data(), 3, nullptr, -1, StageContext(),
                            false, &r) == Status::InvalidHistory);
    CHECK(stack.decode_step(ok_logits.data(), 3, nullptr,
                            cyber_llama::sampling_policy::kMaxHistory + 1,
                            StageContext(), false, &r) == Status::LimitExceeded);
    CHECK(stack.reset() == Status::Ok);

    // External mask shape mismatch and all-false empty support.
    TokenMask wrong_size(2, true);
    DecodeInput in;
    in.logits = ok_logits.data();
    in.n_vocab = 3;
    in.candidate_mask = &wrong_size;
    CHECK(stack.decode_step(in, &r) == Status::ShapeMismatch);
    CHECK(r.reason == "RED:shape-mismatch");
    CHECK(verify_result(r) == Status::Ok);
    TokenMask zero_mask(3, false);
    in.candidate_mask = &zero_mask;
    CHECK(stack.decode_step(in, &r) == Status::NoDataEmptySupport);
    CHECK(r.reason == "NODATA:empty-support");
    CHECK(r.telemetry.combined_mask_present == 1);
    CHECK(r.telemetry.combined_mask_allowed == 0);
    CHECK(verify_result(r) == Status::Ok);
    in.candidate_mask = nullptr;

    // Grammar schema + all-invalid vocabulary => typed empty support.
    DecodeConfig grammar_cfg = greedy_config();
    grammar_cfg.grammar_schema = Schema::string();
    grammar_cfg.vocab = {"x", "1", "{"};
    DecodeStack grammar_stack;
    CHECK(grammar_stack.configure(grammar_cfg) == Status::Ok);
    const std::vector<float> g_logits = {1.0f, 2.0f, 3.0f};
    CHECK(grammar_stack.decode_step(g_logits.data(), 3, nullptr, 0,
                                    StageContext(), false, &r) ==
          Status::NoDataEmptySupport);
    CHECK(r.reason == "NODATA:empty-support");
    CHECK(r.telemetry.grammar_mask_rejected == 3);
    CHECK(verify_result(r) == Status::Ok);

    // TokenBan all tokens => pipeline empty support, no sampler run.
    DecodeConfig ban_cfg = greedy_config();
    StageConfig ban;
    ban.kind = StageKind::TokenBan;
    ban_cfg.logit_stages = {ban};
    DecodeStack ban_stack;
    CHECK(ban_stack.configure(ban_cfg) == Status::Ok);
    const int32_t all_banned[] = {0, 1, 2};
    StageContext ban_ctx;
    ban_ctx.banned_tokens = all_banned;
    ban_ctx.n_banned = 3;
    CHECK(ban_stack.decode_step(ok_logits.data(), 3, nullptr, 0, ban_ctx,
                                false, &r) == Status::NoDataEmptySupport);
    CHECK(r.telemetry.pipeline_ran);
    CHECK(!r.telemetry.sampler_ran);
    CHECK(r.telemetry.pipeline_status_code == -4);
    CHECK(verify_result(r) == Status::Ok);

    // Grammar-configured without vocabulary rejected at configure time.
    DecodeConfig no_vocab = greedy_config();
    no_vocab.grammar_schema = Schema::integer();
    DecodeStack nv;
    CHECK(nv.configure(no_vocab) == Status::NoDataMissingVocabulary);
    CHECK(!nv.configured());

    // Cancellation: config-level and per-step; state untouched.
    cfg = greedy_config();
    cfg.cancelled = true;
    DecodeStack cancelled;
    CHECK(cancelled.configure(cfg) == Status::Ok);
    CHECK(cancelled.decode_step(ok_logits.data(), 3, nullptr, 0, StageContext(),
                                false, &r) == Status::NoDataCancelled);
    CHECK(r.reason == "NODATA:cancelled");
    CHECK(cancelled.steps_used() == 0);
    CHECK(verify_result(r) == Status::Ok);

    cfg = greedy_config();
    cfg.max_steps = 2;
    DecodeStack budget;
    CHECK(budget.configure(cfg) == Status::Ok);
    CHECK(budget.decode_step(ok_logits.data(), 3, nullptr, 0, StageContext(),
                             true, &r) == Status::NoDataCancelled);
    CHECK(budget.steps_used() == 0);
    CHECK(verify_result(r) == Status::Ok);
    CHECK(budget.decode_step(ok_logits.data(), 3, nullptr, 0, StageContext(),
                             false, &r) == Status::Ok);
    CHECK(r.token == 1);
    CHECK(budget.steps_used() == 1);
    CHECK(budget.steps_remaining() == 1);
    CHECK(budget.decode_step(ok_logits.data(), 3, nullptr, 0, StageContext(),
                             false, &r) == Status::Ok);
    CHECK(r.token == 1);
    CHECK(budget.steps_used() == 2);
    CHECK(budget.steps_remaining() == 0);
    CHECK(budget.decode_step(ok_logits.data(), 3, nullptr, 0, StageContext(),
                             false, &r) == Status::NoDataStepBudget);
    CHECK(r.reason == "NODATA:step-budget-exhausted");
    CHECK(r.telemetry.sampler_ran == 0);
    CHECK(budget.steps_used() == 2);
    CHECK(verify_result(r) == Status::Ok);
    CHECK(budget.reset() == Status::Ok);
    CHECK(budget.steps_used() == 0);
    CHECK(budget.generated().empty());
    CHECK(budget.decode_step(ok_logits.data(), 3, nullptr, 0, StageContext(),
                             false, &r) == Status::Ok);
    // Convenience overload also works.
    CHECK(budget.reset() == Status::Ok);
    CHECK(budget.decode_step(ok_logits.data(), 3, nullptr, 0, StageContext(),
                             false, &r) == Status::Ok);
}

void test_determinism_tamper_and_multistep() {
    std::printf("[SECTION] determinism_tamper_and_multistep\n");
    DecodeConfig cfg = greedy_config();
    cfg.sampling = PolicyConfig();
    cfg.sampling.temperature = 0.8;
    cfg.sampling.seed = 987654321ULL;
    cfg.sampling.top_k = 3;
    cfg.sampling.top_p = 0.9;
    cfg.sampling.min_p = 0.0;
    cfg.sampling.repetition_penalty = 1.05;
    cfg.sampling.frequency_penalty = 0.03;
    cfg.sampling.draw_mode = DrawMode::InverseCdf;
    cfg.max_steps = 8;

    std::vector<float> logits = {1.1f, 2.2f, 0.7f, 3.4f, -0.3f, kNegInf};
    std::vector<int32_t> history;

    auto run_sequence = [&](DecodeStack & stack, std::vector<DecodeResult> & outs) {
        for (int step = 0; step < 4; ++step) {
            DecodeResult r;
            const Status st = stack.decode_step(
                    logits.data(), static_cast<int32_t>(logits.size()),
                    history.empty() ? nullptr : history.data(),
                    static_cast<int32_t>(history.size()), StageContext(), false,
                    &r);
            CHECK(st == Status::Ok);
            CHECK(verify_result(r) == Status::Ok);
            history.push_back(r.token);
            outs.push_back(r);
        }
    };

    DecodeStack s1;
    DecodeStack s2;
    CHECK(s1.configure(cfg) == Status::Ok);
    CHECK(s2.configure(cfg) == Status::Ok);
    std::vector<DecodeResult> o1;
    std::vector<DecodeResult> o2;
    run_sequence(s1, o1);
    history.clear();
    run_sequence(s2, o2);
    CHECK(o1.size() == 4 && o2.size() == 4);
    for (size_t i = 0; i < o1.size(); ++i) {
        CHECK(o1[i].token == o2[i].token);
        CHECK(o1[i].probability == o2[i].probability);
        CHECK(o1[i].entropy == o2[i].entropy);
        CHECK(o1[i].receipt.receipt_sha256 ==
              o2[i].receipt.receipt_sha256);
        CHECK(o1[i].trace.sha256() == o2[i].trace.sha256());
        CHECK(is_hex64(o1[i].receipt.receipt_sha256));
        CHECK(is_hex64(o1[i].receipt.trace_sha256));
        if (i == 0) {
            CHECK(o1[i].trace.prev_receipt_sha256 == "none");
        } else {
            CHECK(o1[i].trace.prev_receipt_sha256 ==
                  o1[i - 1].receipt.receipt_sha256);
            CHECK(o1[i].receipt.receipt_sha256 !=
                  o1[i - 1].receipt.receipt_sha256);
        }
    }
    CHECK(s1.generated() == s2.generated());

    // Reset replays identical sequence/receipts from the start.
    CHECK(s1.reset() == Status::Ok);
    history.clear();
    std::vector<DecodeResult> replay;
    run_sequence(s1, replay);
    for (size_t i = 0; i < replay.size(); ++i) {
        CHECK(replay[i].token == o1[i].token);
        CHECK(replay[i].receipt.receipt_sha256 ==
              o1[i].receipt.receipt_sha256);
    }

    // Tamper detection on trace, receipt and top-level/nested result fields.
    DecodeResult base = o1[1];
    CHECK(verify_result(base) == Status::Ok);
    CHECK(verify_receipt(base.trace, base.receipt) == Status::Ok);
    CHECK(std::string(status_text(Status::TamperDetected)) ==
          "RED:tamper-detected");

    {
        DecodeTrace t = base.trace;
        t.token += 1;
        CHECK(verify_receipt(t, base.receipt) == Status::TamperDetected);
    }
    {
        DecodeTrace t = base.trace;
        t.probability += 0.01;
        CHECK(verify_receipt(t, base.receipt) == Status::TamperDetected);
    }
    {
        DecodeTrace t = base.trace;
        t.telemetry.rng_draws += 1;
        CHECK(verify_receipt(t, base.receipt) == Status::TamperDetected);
    }
    {
        DecodeTrace t = base.trace;
        t.detail += "tampered";
        CHECK(verify_receipt(t, base.receipt) == Status::TamperDetected);
    }
    {
        DecodeTrace t = base.trace;
        t.status = Status::NoDataCancelled;
        CHECK(verify_receipt(t, base.receipt) == Status::TamperDetected);
    }
    {
        DecodeReceipt rec = base.receipt;
        rec.trace_sha256[0] = (rec.trace_sha256[0] == 'a') ? 'b' : 'a';
        CHECK(verify_receipt(base.trace, rec) == Status::TamperDetected);
    }
    {
        DecodeReceipt rec = base.receipt;
        rec.receipt_sha256[0] = (rec.receipt_sha256[0] == 'a') ? 'b' : 'a';
        CHECK(verify_receipt(base.trace, rec) == Status::TamperDetected);
    }
    {
        DecodeReceipt rec = base.receipt;
        rec.version = 2;
        CHECK(verify_receipt(base.trace, rec) == Status::TamperDetected);
    }
    {
        DecodeResult x = base;
        x.token += 1;
        CHECK(verify_result(x) == Status::TamperDetected);
        CHECK(verify_receipt(x.trace, x.receipt) == Status::Ok);
    }
    {
        DecodeResult x = base;
        x.status = Status::NoDataCancelled;
        CHECK(verify_result(x) == Status::TamperDetected);
    }
    {
        DecodeResult x = base;
        x.probability += 0.01;
        CHECK(verify_result(x) == Status::TamperDetected);
    }
    {
        DecodeResult x = base;
        x.telemetry.rng_draws += 1;
        CHECK(verify_result(x) == Status::TamperDetected);
    }
    {
        DecodeResult x = base;
        x.pipeline_ran = !x.pipeline_ran;
        CHECK(verify_result(x) == Status::TamperDetected);
    }
    {
        DecodeResult x = base;
        x.pipeline_result.receipt_sha256 = "0" + x.pipeline_result.receipt_sha256.substr(0, 63);
        CHECK(verify_result(x) == Status::TamperDetected);
    }
    {
        DecodeResult x = base;
        x.sampling.trace.token += 1;
        CHECK(verify_result(x) == Status::TamperDetected);
    }
    {
        DecodeResult x = base;
        x.sampling.receipt.receipt_sha256[0] = 'f';
        CHECK(verify_result(x) == Status::TamperDetected);
    }

    // Failure receipts are deterministic and verifiable.
    const std::vector<float> bad = {0.0f, kNaN, 1.0f};
    DecodeResult f1;
    DecodeResult f2;
    CHECK(s1.decode_step(bad.data(), 3, nullptr, 0, StageContext(), false,
                         &f1) == Status::NonFiniteLogits);
    CHECK(s2.decode_step(bad.data(), 3, nullptr, 0, StageContext(), false,
                         &f2) == Status::NonFiniteLogits);
    CHECK(f1.receipt.receipt_sha256 == f2.receipt.receipt_sha256);
    CHECK(verify_result(f1) == Status::Ok);
    CHECK(f1.trace.prev_receipt_sha256 ==
          s1.last_receipt_sha256());
}

} // namespace

int main() {
    test_status_tokens_and_sha();
    test_config_validation_and_canonical_stages();
    test_grammar_mask_and_rejection();
    test_greedy_control_and_identity();
    test_logit_intervention_integration();
    test_filters_grammar_sampling_integration();
    test_empty_support_and_typed_errors();
    test_determinism_tamper_and_multistep();

    std::printf("decode_stack tests: %d passed, %d failed\n", g_tr.passed,
                g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
