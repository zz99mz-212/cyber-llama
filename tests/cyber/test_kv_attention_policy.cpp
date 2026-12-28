// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_attention_policy; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// R281 tests for the attention-aware per-layer/per-head KV codec selection
// planner.
//
// Synthetic fixtures are labelled SYNTHETIC. The optional captured-KV run is
// labelled OBSERVED-CAPTURED only when the bounded read-only KVEX0001 parse
// succeeds; its queries stay SYNTHETIC seeded. Classical CPU only; no quantum
// claim.

#include "cyber_llama/kv_attention_policy.hpp"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace cyber_llama::kvap;
using cyber_llama::kvae::AttentionInput;

static int g_failures = 0;
static int g_checks = 0;

#define CHECK_TRUE(cond)                                                     \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(cond)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__,     \
                         #cond);                                             \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

#define CHECK_NEAR(a, b, eps)                                                \
    do {                                                                     \
        ++g_checks;                                                          \
        const double va = (a);                                               \
        const double vb = (b);                                               \
        const double ve = (eps);                                             \
        if (!(std::fabs(va - vb) <= ve)) {                                    \
            std::fprintf(stderr,                                             \
                         "FAIL %s:%d: |%.17g - %.17g| > %.17g\n", __FILE__,  \
                         __LINE__, va, vb, ve);                              \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

#define CHECK_PREFIX(value, prefix)                                          \
    CHECK_TRUE(std::string(value).rfind(prefix, 0) == 0)

namespace {

// -----------------------------------------------------------------------------
// Fixture builders
// -----------------------------------------------------------------------------

KvPolicyCandidateMetrics cand(const std::string & id, uint64_t bytes,
                              double kl, double out = 0.0,
                              double logits = 0.0, double retention = 1.0,
                              bool lossless = false, uint64_t raw = 800) {
    KvPolicyCandidateMetrics c;
    c.codec_id = id;
    c.family = lossless ? "control" : "quant";
    c.lossless = lossless;
    c.status = KvApStatus::Ok;
    c.encoded_bytes = bytes;
    c.raw_bytes = raw;
    c.compression_ratio = bytes > 0 ? double(raw) / double(bytes) : 0.0;
    c.softmax_kl = kl;
    c.output_relative_error = out;
    c.logits_relative_error = logits;
    c.topk_retention = retention;
    c.topk_overlap = retention;
    return c;
}

KvPolicyWeights kl_only_weights() {
    KvPolicyWeights w;
    w.softmax_kl = 1.0;
    w.output_error = 0.0;
    w.logits_error = 0.0;
    w.topk_deficit = 0.0;
    return w;
}

// Four heads with genuinely different attention sensitivity: two critical
// heads whose error collapses only at the high rung, two smooth heads already
// near-saturated at the low rung.
std::vector<KvPolicyUnitMetrics> structured_table() {
    std::vector<KvPolicyUnitMetrics> table;
    const double base_kl[4] = {0.40, 0.30, 0.010, 0.012};
    for (uint32_t h = 0; h < 4; ++h) {
        KvPolicyUnitMetrics unit;
        unit.id = KvPolicyUnitId{0, h};
        unit.raw_bytes = 800;
        const double b = base_kl[h];
        unit.candidates.push_back(cand("lo", 100, b));
        unit.candidates.push_back(cand("mid", 200, b * 0.25));
        unit.candidates.push_back(cand("hi", 400, b * 0.02));
        unit.candidates.push_back(
            cand("exact", 800, 0.0, 0.0, 0.0, 1.0, true));
        table.push_back(std::move(unit));
    }
    return table;
}

// Every unit is identical: no differential attention signal.
std::vector<KvPolicyUnitMetrics> isotropic_table() {
    std::vector<KvPolicyUnitMetrics> table;
    for (uint32_t h = 0; h < 4; ++h) {
        KvPolicyUnitMetrics unit;
        unit.id = KvPolicyUnitId{0, h};
        unit.raw_bytes = 800;
        unit.candidates.push_back(cand("lo", 100, 0.05));
        unit.candidates.push_back(cand("mid", 200, 0.02));
        unit.candidates.push_back(cand("hi", 400, 0.01));
        unit.candidates.push_back(
            cand("exact", 800, 0.0, 0.0, 0.0, 1.0, true));
        table.push_back(std::move(unit));
    }
    return table;
}

const KvPolicyControl * control_by_id(const KvPolicyPlan & plan,
                                      const char * id) {
    for (const KvPolicyControl & c : plan.controls) {
        if (c.id == id) {
            return &c;
        }
    }
    return nullptr;
}

// One layer, four heads. Heads 0-1 are sharp "needle" attention (sensitive),
// heads 2-3 are smooth low-rank blocks (compressible).
AttentionInput make_structured_attention_input() {
    const uint32_t tokens = 32;
    const uint32_t dim = 8;
    const uint32_t queries = 8;
    const uint32_t heads = 4;
    AttentionInput combined;
    combined.shape.layers = 1;
    combined.shape.heads = heads;
    combined.shape.tokens = tokens;
    combined.shape.dim = dim;
    combined.queries = queries;
    combined.query_seed = 0x5232383153514E31ULL; // "R281SQN1"
    combined.causal = true;
    combined.data_provenance = "SYNTHETIC:r281-structured";
    combined.query_provenance = "SYNTHETIC:seeded-query";
    const size_t block = size_t(tokens) * dim;
    for (uint32_t h = 0; h < heads; ++h) {
        cyber_llama::kvae::SyntheticAttentionSpec spec;
        spec.layers = 1;
        spec.heads = 1;
        spec.tokens = tokens;
        spec.queries = queries;
        spec.dim = dim;
        spec.seed = 0x5232383153465831ULL + h; // "R281SFX1" + h
        if (h < 2) {
            spec.pattern = cyber_llama::kvae::AttentionPattern::Needle;
            spec.needles = 3;
            spec.needle_scale = 30.0;
        } else {
            spec.pattern = cyber_llama::kvae::AttentionPattern::LowRank;
            spec.low_rank = 2;
            spec.noise = 0.005;
        }
        const AttentionInput one =
            cyber_llama::kvae::make_synthetic_attention_input(spec);
        if (one.keys.size() != block) {
            continue;
        }
        combined.keys.insert(combined.keys.end(), one.keys.begin(),
                             one.keys.end());
        combined.values.insert(combined.values.end(), one.values.begin(),
                               one.values.end());
    }
    return combined;
}

// One layer, four heads that are bit-identical (K, V and queries): the honest
// isotropic parity fixture.
AttentionInput make_isotropic_attention_input() {
    cyber_llama::kvae::SyntheticAttentionSpec spec;
    spec.layers = 1;
    spec.heads = 1;
    spec.tokens = 16;
    spec.queries = 4;
    spec.dim = 8;
    spec.seed = 0x52323831534F4631ULL; // "R281SOF1"
    spec.pattern = cyber_llama::kvae::AttentionPattern::Clustered;
    AttentionInput base =
        cyber_llama::kvae::make_synthetic_attention_input(spec);
    base.queries = 4;
    (void)cyber_llama::kvae::resolve_attention_queries(base);

    AttentionInput combined;
    combined.shape = base.shape;
    combined.shape.heads = 4;
    combined.queries = base.queries;
    combined.query_seed = base.query_seed;
    combined.query_positions = base.query_positions;
    combined.causal = true;
    combined.data_provenance = "SYNTHETIC:r281-isotropic";
    combined.query_provenance = "SYNTHETIC:seeded-query";
    const size_t block = size_t(base.shape.tokens) * base.shape.dim;
    const size_t qblock = size_t(base.queries) * base.shape.dim;
    for (uint32_t h = 0; h < 4; ++h) {
        combined.keys.insert(combined.keys.end(), base.keys.begin(),
                             base.keys.end());
        combined.values.insert(combined.values.end(), base.values.begin(),
                               base.values.end());
        combined.query.insert(combined.query.end(), base.query.begin(),
                              base.query.end());
    }
    CHECK_TRUE(combined.keys.size() == block * 4);
    CHECK_TRUE(combined.query.size() == qblock * 4);
    return combined;
}

std::string file_sha256(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return std::string();
    }
    const std::string bytes((std::istreambuf_iterator<char>(f)),
                            std::istreambuf_iterator<char>());
    return cyber_llama::kvae::sha256_hex(bytes);
}

// -----------------------------------------------------------------------------
// Metadata / status
// -----------------------------------------------------------------------------

void test_metadata_and_status() {
    CHECK_TRUE(std::string(kvap_execution_class()) ==
               "classical-cpu-deterministic");
    CHECK_PREFIX(std::string(kvap_module_version()), "R281");
    CHECK_TRUE(std::string(kvap_scope_note()).find("no-quantum") !=
               std::string::npos);
    CHECK_TRUE(kvap_status_token(KvApStatus::Ok) == "OBSERVED");
    CHECK_TRUE(kvap_status_token(KvApStatus::NoData, "x") == "NODATA:x");
    CHECK_TRUE(kvap_status_token(KvApStatus::Rejected, "y") == "RED:y");
    CHECK_TRUE(kvap_status_token(KvApStatus::NoData) ==
               "NODATA:unspecified");
    CHECK_TRUE(std::string(kvap_status_code_name(KvApStatus::Rejected)) ==
               "RED");
    CHECK_TRUE(kvap_ok(KvApStatus::Ok));
    CHECK_TRUE(!kvap_ok(KvApStatus::NoData));
    CHECK_TRUE(std::string(kKvApSyntheticLabel) == "SYNTHETIC");
    CHECK_TRUE(std::string(kKvApCapturedLabel) == "OBSERVED-CAPTURED");
    CHECK_TRUE(kvap_module_version() != nullptr);
}

void test_unit_ids() {
    const KvPolicyUnitId a{2, 3};
    const KvPolicyUnitId b{2, 4};
    const KvPolicyUnitId c{2, 3};
    CHECK_TRUE(a == c);
    CHECK_TRUE(a != b);
    CHECK_TRUE(a < b);
    CHECK_TRUE(kv_policy_unit_id_string(a) == "L2.H3");
    CHECK_TRUE(!(b < a));
}

void test_weights_and_error() {
    KvPolicyWeights w;
    w.softmax_kl = 1.0;
    w.output_error = 2.0;
    w.logits_error = 3.0;
    w.topk_deficit = 4.0;
    CHECK_TRUE(w.valid());
    CHECK_NEAR(kv_policy_weight_sum(w), 10.0, 0.0);
    const KvPolicyCandidateMetrics c =
        cand("x", 100, 0.5, 0.2, 0.1, 0.6);
    CHECK_NEAR(kv_policy_candidate_error(c, w), 0.5 + 0.4 + 0.3 + 4.0 * 0.4,
               1e-15);

    KvPolicyWeights zero;
    zero.softmax_kl = 0.0;
    zero.output_error = 0.0;
    zero.logits_error = 0.0;
    zero.topk_deficit = 0.0;
    CHECK_TRUE(!zero.valid());
    KvPolicyWeights negative = w;
    negative.softmax_kl = -1.0;
    CHECK_TRUE(!negative.valid());
    KvPolicyWeights nan = w;
    nan.softmax_kl = std::nan("");
    CHECK_TRUE(!nan.valid());
}

void test_candidate_validation() {
    const char * reason = nullptr;
    CHECK_TRUE(kv_policy_candidate_valid(cand("a", 100, 0.1), &reason));
    CHECK_TRUE(std::string(reason) == "OBSERVED");

    KvPolicyCandidateMetrics bad = cand("a", 100, 0.1);
    bad.status = KvApStatus::NoData;
    CHECK_TRUE(!kv_policy_candidate_valid(bad, &reason));
    CHECK_TRUE(std::string(reason) == "NODATA:candidate-status");

    bad = cand("a", 0, 0.1);
    CHECK_TRUE(!kv_policy_candidate_valid(bad, &reason));
    CHECK_TRUE(std::string(reason) == "NODATA:zero-encoded-bytes");

    bad = cand("a", 100, 0.1);
    bad.raw_bytes = 0;
    CHECK_TRUE(!kv_policy_candidate_valid(bad, &reason));
    CHECK_TRUE(std::string(reason) == "RED:zero-raw-bytes");

    bad = cand("a", 100, 0.1);
    bad.softmax_kl = std::nan("");
    CHECK_TRUE(!kv_policy_candidate_valid(bad, &reason));
    CHECK_TRUE(std::string(reason) == "RED:non-finite-metric");
}

void test_budget_resolution() {
    std::vector<KvPolicyUnitMetrics> table(2);
    table[0].raw_bytes = 1000;
    table[1].raw_bytes = 1000;
    std::string reason;
    KvPolicyConstraints cons;
    cons.byte_budget = 500;
    CHECK_TRUE(kv_policy_resolve_budget(table, cons, &reason) == 500);
    cons = KvPolicyConstraints{};
    cons.global_byte_ratio = 4.0;
    CHECK_TRUE(kv_policy_resolve_budget(table, cons, &reason) == 500);
    cons = KvPolicyConstraints{};
    CHECK_TRUE(kv_policy_resolve_budget(table, cons, &reason) == 0);
    CHECK_TRUE(reason == "NODATA:no-budget");
    cons.global_byte_ratio = 1e30;
    CHECK_TRUE(kv_policy_resolve_budget(table, cons, &reason) == 0);
    CHECK_TRUE(reason == "RED:zero-budget");
    cons.global_byte_ratio = -1.0;
    CHECK_TRUE(kv_policy_resolve_budget(table, cons, &reason) == 0);
    CHECK_TRUE(reason == "NODATA:no-budget");
}

// -----------------------------------------------------------------------------
// Pure planner: structured win
// -----------------------------------------------------------------------------

KvPolicyPlan plan_structured(KvPolicyConfig cfg) {
    KvPolicyConstraints cons;
    cons.byte_budget = 1000;
    cfg.weights = kl_only_weights();
    return kv_policy_plan_units(structured_table(), 1, 4, cons, cfg);
}

void test_planner_structured_win() {
    KvPolicyPlan plan = plan_structured(KvPolicyConfig{});
    CHECK_TRUE(plan.status == KvApStatus::Ok);
    CHECK_TRUE(plan.token == "OBSERVED");
    CHECK_TRUE(plan.units == 4);
    CHECK_TRUE(plan.raw_bytes == 3200);
    CHECK_TRUE(plan.budget_bytes == 1000);
    CHECK_TRUE(plan.budget_satisfied);
    CHECK_TRUE(plan.planned_bytes <= 1000);
    CHECK_TRUE(!plan.symmetric_table);
    CHECK_TRUE(!plan.degraded_to_uniform);
    CHECK_TRUE(plan.informative);
    CHECK_TRUE(plan.win_claimed);

    const KvPolicyControl * uniform = control_by_id(plan, "uniform");
    const KvPolicyControl * stat = control_by_id(plan, "static");
    const KvPolicyControl * single = control_by_id(plan, "best-single");
    CHECK_TRUE(uniform != nullptr);
    CHECK_TRUE(stat != nullptr);
    CHECK_TRUE(single != nullptr);
    CHECK_TRUE(uniform->status == KvApStatus::Ok);
    CHECK_TRUE(uniform->under_budget);
    CHECK_TRUE(stat->under_budget);

    std::printf("[structured] plan bytes=%" PRIu64 " err=%.6g | uniform "
                "bytes=%" PRIu64 " err=%.6g | static bytes=%" PRIu64
                " err=%.6g | best-single bytes=%" PRIu64 " err=%.6g\n",
                plan.planned_bytes, plan.mean_error, uniform->bytes,
                uniform->error, stat->bytes, stat->error, single->bytes,
                single->error);

    CHECK_TRUE(plan.mean_error < uniform->error);
    CHECK_TRUE(plan.mean_error < stat->error);
    CHECK_TRUE(plan.mean_error < single->error);
    CHECK_TRUE(uniform->dominates_plan == false);

    // The DP must be at least as good as the other allocators.
    KvPolicyConfig greedy_cfg;
    greedy_cfg.allocator = KvPolicyAllocator::Greedy;
    const KvPolicyPlan greedy = plan_structured(greedy_cfg);
    CHECK_TRUE(greedy.status == KvApStatus::Ok);
    CHECK_TRUE(greedy.budget_satisfied);
    CHECK_TRUE(plan.mean_error <= greedy.mean_error + 1e-15);

    KvPolicyConfig wf_cfg;
    wf_cfg.allocator = KvPolicyAllocator::WaterFilling;
    const KvPolicyPlan wf = plan_structured(wf_cfg);
    CHECK_TRUE(wf.status == KvApStatus::Ok);
    CHECK_TRUE(wf.budget_satisfied);
    CHECK_TRUE(plan.mean_error <= wf.mean_error + 1e-15);

    // Determinism: identical inputs produce identical canonical plans.
    const KvPolicyPlan again = plan_structured(KvPolicyConfig{});
    CHECK_TRUE(again.plan_canonical_json == plan.plan_canonical_json);
    CHECK_TRUE(again.plan_sha256 == plan.plan_sha256);
    CHECK_TRUE(again.receipt_sha256 == plan.receipt_sha256);
    CHECK_TRUE(again.assignments.size() == plan.assignments.size());
    for (size_t i = 0; i < plan.assignments.size(); ++i) {
        CHECK_TRUE(again.assignments[i].codec_id ==
                   plan.assignments[i].codec_id);
        CHECK_TRUE(again.assignments[i].id == plan.assignments[i].id);
    }

    // Receipt verifies, then tamper is detected.
    CHECK_TRUE(kv_policy_verify_receipt(plan));
    std::string reason;
    CHECK_TRUE(kv_policy_integrity_status(plan, &reason) == KvApStatus::Ok);
    KvPolicyPlan tampered = plan;
    tampered.assignments[0].codec_id += "-tampered";
    CHECK_TRUE(!kv_policy_verify_receipt(tampered));
    CHECK_TRUE(kv_policy_integrity_status(tampered, &reason) ==
               KvApStatus::NoData);
    CHECK_TRUE(reason == "tampered-receipt");
    KvPolicyPlan tampered2 = plan;
    tampered2.receipt_sha256[0] = tampered2.receipt_sha256[0] == '0' ? '1' : '0';
    CHECK_TRUE(!kv_policy_verify_receipt(tampered2));
}

// -----------------------------------------------------------------------------
// Pure planner: isotropic honest parity
// -----------------------------------------------------------------------------

void test_planner_isotropic_parity() {
    KvPolicyConstraints cons;
    cons.byte_budget = 800;
    KvPolicyConfig cfg;
    cfg.weights = kl_only_weights();
    const KvPolicyPlan plan =
        kv_policy_plan_units(isotropic_table(), 1, 4, cons, cfg);
    CHECK_TRUE(plan.status == KvApStatus::Ok);
    CHECK_TRUE(plan.symmetric_table);
    CHECK_TRUE(plan.degraded_to_uniform);
    CHECK_TRUE(!plan.informative);
    CHECK_TRUE(!plan.win_claimed);
    const KvPolicyControl * uniform = control_by_id(plan, "uniform");
    CHECK_TRUE(uniform != nullptr);
    CHECK_TRUE(uniform->status == KvApStatus::Ok);
    CHECK_NEAR(plan.mean_error, uniform->error, 0.0);
    CHECK_NEAR(plan.mean_softmax_kl, uniform->softmax_kl, 0.0);
    CHECK_TRUE(plan.planned_bytes == uniform->bytes);
    CHECK_TRUE(plan.assignments.size() == 4);
    for (const KvPolicyAssignment & a : plan.assignments) {
        CHECK_TRUE(a.codec_id == plan.assignments[0].codec_id);
    }
    CHECK_TRUE(kv_policy_verify_receipt(plan));
}

// -----------------------------------------------------------------------------
// Guards
// -----------------------------------------------------------------------------

void test_guards() {
    KvPolicyConfig cfg;
    cfg.weights = kl_only_weights();
    KvPolicyConstraints cons;
    cons.byte_budget = 1000;

    KvPolicyPlan plan = kv_policy_plan_units({}, 1, 1, cons, cfg);
    CHECK_PREFIX(plan.token, "NODATA:no-units");
    CHECK_TRUE(kv_policy_verify_receipt(plan)); // failed plans are still sealed

    plan = kv_policy_plan_units(structured_table(), 0, 0, cons, cfg);
    CHECK_PREFIX(plan.token, "NODATA:no-units");

    KvPolicyConstraints no_budget;
    plan = kv_policy_plan_units(structured_table(), 1, 4, no_budget, cfg);
    CHECK_PREFIX(plan.token, "NODATA:no-budget");

    KvPolicyConstraints zero;
    zero.global_byte_ratio = 1e30;
    plan = kv_policy_plan_units(structured_table(), 1, 4, zero, cfg);
    CHECK_PREFIX(plan.token, "RED:zero-budget");

    KvPolicyConstraints tight;
    tight.byte_budget = 50;
    plan = kv_policy_plan_units(structured_table(), 1, 4, tight, cfg);
    CHECK_PREFIX(plan.token, "RED:budget-infeasible");

    std::vector<KvPolicyUnitMetrics> missing = structured_table();
    missing.pop_back();
    plan = kv_policy_plan_units(missing, 1, 4, cons, cfg);
    CHECK_PREFIX(plan.token, "RED:missing-unit");

    std::vector<KvPolicyUnitMetrics> duplicate = structured_table();
    duplicate[1].id = duplicate[0].id;
    plan = kv_policy_plan_units(duplicate, 1, 4, cons, cfg);
    CHECK_PREFIX(plan.token, "RED:duplicate-unit");

    std::vector<KvPolicyUnitMetrics> out_of_range = structured_table();
    out_of_range[0].id = KvPolicyUnitId{5, 0};
    plan = kv_policy_plan_units(out_of_range, 1, 4, cons, cfg);
    CHECK_PREFIX(plan.token, "RED:unit-out-of-range");

    KvPolicyConstraints pin;
    pin.byte_budget = 4000;
    pin.pinned_lossless = {KvPolicyUnitId{9, 9}};
    plan = kv_policy_plan_units(structured_table(), 1, 4, pin, cfg);
    CHECK_PREFIX(plan.token, "RED:unknown-pinned-unit");

    std::vector<KvPolicyUnitMetrics> no_lossless = structured_table();
    for (KvPolicyUnitMetrics & unit : no_lossless) {
        unit.candidates.pop_back();
    }
    KvPolicyConstraints pin2;
    pin2.byte_budget = 4000;
    pin2.pinned_lossless = {KvPolicyUnitId{0, 0}};
    plan = kv_policy_plan_units(no_lossless, 1, 4, pin2, cfg);
    CHECK_PREFIX(plan.token, "RED:no-lossless-candidate");

    KvPolicyConstraints min_bytes;
    min_bytes.byte_budget = 4000;
    min_bytes.min_unit_bytes = 1000;
    plan = kv_policy_plan_units(structured_table(), 1, 4, min_bytes, cfg);
    CHECK_PREFIX(plan.token, "RED:no-feasible-candidate");

    std::vector<KvPolicyUnitMetrics> capped(1);
    capped[0].id = KvPolicyUnitId{0, 0};
    capped[0].raw_bytes = 800;
    capped[0].candidates.push_back(cand("a", 100, 0.5));
    capped[0].candidates.push_back(cand("b", 200, 0.2));
    KvPolicyConstraints cap;
    cap.byte_budget = 4000;
    cap.max_softmax_kl = 0.1;
    plan = kv_policy_plan_units(capped, 1, 1, cap, cfg);
    CHECK_PREFIX(plan.token, "RED:no-feasible-candidate");

    KvPolicyConfig bad;
    bad.weights = KvPolicyWeights{0.0, 0.0, 0.0, 0.0};
    plan = kv_policy_plan_units(structured_table(), 1, 4, cons, bad);
    CHECK_PREFIX(plan.token, "RED:invalid-weights");

    KvPolicyConfig cap_cfg;
    cap_cfg.weights = kl_only_weights();
    cap_cfg.max_frontier_states = 0;
    plan = kv_policy_plan_units(structured_table(), 1, 4, cons, cap_cfg);
    CHECK_PREFIX(plan.token, "RED:invalid-frontier-cap");

    // Aggregate KL cap: infeasible at 1000 bytes, satisfiable with lossless room.
    KvPolicyConstraints agg;
    agg.byte_budget = 1000;
    agg.mean_max_softmax_kl = 0.001;
    plan = kv_policy_plan_units(structured_table(), 1, 4, agg, cfg);
    CHECK_PREFIX(plan.token, "RED:aggregate-budget-infeasible");
    agg.byte_budget = 4000;
    plan = kv_policy_plan_units(structured_table(), 1, 4, agg, cfg);
    CHECK_TRUE(plan.status == KvApStatus::Ok);
    CHECK_TRUE(plan.mean_softmax_kl <= 0.001 + 1e-15);

    // Pinned lossless head is honoured when a lossless rung exists.
    KvPolicyConstraints pin3;
    pin3.byte_budget = 2000;
    pin3.pinned_lossless = {KvPolicyUnitId{0, 0}};
    plan = kv_policy_plan_units(structured_table(), 1, 4, pin3, cfg);
    CHECK_TRUE(plan.status == KvApStatus::Ok);
    CHECK_TRUE(plan.pinned_lossless_units == 1);
    CHECK_TRUE(plan.assignments[0].pinned_lossless);
    CHECK_TRUE(plan.assignments[0].lossless);
}

// -----------------------------------------------------------------------------
// Attention end-to-end (R240 evaluator per head)
// -----------------------------------------------------------------------------

void test_attention_structured() {
    const AttentionInput input = make_structured_attention_input();
    const std::vector<std::string> ids = {
        "identity_fp32", "rotate_int8",  "rotate_int4", "kvql_rot8",
        "kvql_rot4",     "kvre_fixed8",  "kvre_fixed4"};
    KvPolicyConfig cfg;
    cfg.top_k = 4;
    KvPolicyConstraints cons;
    cons.global_byte_ratio = 2.0;
    const KvPolicyPlan plan = kv_policy_plan_attention(input, ids, cons, cfg);
    CHECK_TRUE(plan.status == KvApStatus::Ok);
    CHECK_TRUE(plan.fixture_label == "SYNTHETIC");
    CHECK_TRUE(plan.query_provenance.rfind("SYNTHETIC", 0) == 0);
    CHECK_TRUE(plan.units == 4);
    CHECK_TRUE(plan.budget_satisfied);
    CHECK_TRUE(plan.informative);
    CHECK_TRUE(plan.win_claimed);
    CHECK_TRUE(kv_policy_verify_receipt(plan));
    const KvPolicyControl * uniform = control_by_id(plan, "uniform");
    CHECK_TRUE(uniform != nullptr);
    CHECK_TRUE(uniform->status == KvApStatus::Ok);
    CHECK_TRUE(plan.mean_error < uniform->error);
    CHECK_TRUE(plan.mean_error < control_by_id(plan, "static")->error);
    CHECK_TRUE(plan.mean_softmax_kl < uniform->softmax_kl);
    CHECK_TRUE(plan.mean_softmax_kl < control_by_id(plan, "static")->softmax_kl);
    std::printf("[attention-structured] seal=%.16s receipt=%.16s\n",
                plan.plan_sha256.c_str(), plan.receipt_sha256.c_str());

    std::printf("[attention-structured] units=%u bytes=%" PRIu64
                " budget=%" PRIu64 " ratio=%.3f kl=%.6g out=%.6g "
                "topk=%.4f | uniform kl=%.6g | static kl=%.6g | "
                "informative=%d\n",
                plan.units, plan.planned_bytes, plan.budget_bytes,
                plan.byte_ratio, plan.mean_softmax_kl,
                plan.mean_output_relative_error, plan.mean_topk_retention,
                uniform->softmax_kl, control_by_id(plan, "static")->softmax_kl,
                int(plan.informative));

    // Per-head metrics must be exposed through the R240 adapter.
    AttentionInput resolved_input = input;
    CHECK_TRUE(cyber_llama::kvae::resolve_attention_queries(resolved_input).ok());
    KvPolicyUnitMetrics unit;
    std::string reason;
    const KvApStatus st = kv_policy_eval_unit(
        resolved_input, 0, 0, {"identity_fp32", "rotate_int4"}, 4, unit, &reason);
    CHECK_TRUE(st == KvApStatus::Ok);
    CHECK_TRUE(unit.id == (KvPolicyUnitId{0, 0}));
    CHECK_TRUE(unit.raw_bytes == uint64_t(32) * 8 * 8);
    CHECK_TRUE(unit.candidates.size() == 2);
    if (unit.candidates.size() == 2) {
        CHECK_TRUE(unit.candidates[0].codec_id == "identity_fp32");
        CHECK_TRUE(unit.candidates[0].lossless);
        CHECK_NEAR(unit.candidates[0].softmax_kl, 0.0, 1e-12);
        CHECK_TRUE(!unit.candidates[0].metrics_sha256.empty());
    }
}

void test_attention_isotropic() {
    const AttentionInput input = make_isotropic_attention_input();
    const std::vector<std::string> ids = {"identity_fp32", "rotate_int8",
                                         "rotate_int4", "kvql_rot8",
                                         "kvql_rot4"};
    KvPolicyConstraints cons;
    cons.global_byte_ratio = 3.0;
    KvPolicyConfig cfg;
    cfg.top_k = 4;
    const KvPolicyPlan plan = kv_policy_plan_attention(input, ids, cons, cfg);
    CHECK_TRUE(plan.status == KvApStatus::Ok);
    CHECK_TRUE(plan.symmetric_table);
    CHECK_TRUE(plan.degraded_to_uniform);
    CHECK_TRUE(!plan.informative);
    CHECK_TRUE(!plan.win_claimed);
    const KvPolicyControl * uniform = control_by_id(plan, "uniform");
    CHECK_TRUE(uniform != nullptr);
    CHECK_TRUE(uniform->status == KvApStatus::Ok);
    CHECK_NEAR(plan.mean_error, uniform->error, 0.0);
    CHECK_TRUE(plan.planned_bytes == uniform->bytes);
    for (const KvPolicyAssignment & a : plan.assignments) {
        CHECK_TRUE(a.codec_id == plan.assignments[0].codec_id);
    }
    CHECK_TRUE(kv_policy_verify_receipt(plan));
    std::printf("[attention-isotropic] bytes=%" PRIu64 " err=%.6g "
                "uniform err=%.6g informative=%d seal=%.16s\n",
                plan.planned_bytes, plan.mean_error, uniform->error,
                int(plan.informative), plan.plan_sha256.c_str());
}

void test_captured_readonly() {
    const std::string path = cyber_llama::kvae::default_capture_path();
    const std::string before = file_sha256(path);
    const cyber_llama::kvae::CapturedKvResult loaded =
        cyber_llama::kvae::load_captured_kv_file(path);
    if (!loaded.status.ok()) {
        std::printf("[captured] typed %s - read-only capture unavailable, "
                    "skipped\n", loaded.status.token().c_str());
        CHECK_TRUE(!loaded.status.reason.empty());
        return;
    }
    const cyber_llama::kvae::CapturedKvBundle & bundle = loaded.bundle;
    CHECK_TRUE(bundle.slots > 0);
    CHECK_TRUE(bundle.n_head_kv > 0);
    CHECK_TRUE(bundle.head_dim > 0);
    std::printf("[captured] OBSERVED slots=%u heads=%u head_dim=%u "
                "cells=%u sha256=%.16s...\n",
                bundle.slots, bundle.n_head_kv, bundle.head_dim, bundle.cells,
                bundle.sha256.c_str());

    const std::vector<std::string> ids = {
        "identity_fp32", "rotate_int8", "rotate_int4",
        "kvql_rot8",     "kvql_rot4",   "kvre_fixed4"};
    for (uint32_t slot = 0; slot < bundle.slots; ++slot) {
        AttentionInput in;
        cyber_llama::kvae::CaptureQuerySpec spec;
        spec.queries = 1;
        spec.seed = 0x5232383143415031ULL; // "R281CAP1"
        const auto st = cyber_llama::kvae::make_capture_attention_input(
            bundle, slot, spec, in);
        CHECK_TRUE(st.ok());
        CHECK_TRUE(in.data_provenance.rfind("OBSERVED", 0) == 0);
        CHECK_TRUE(in.query_provenance.rfind("SYNTHETIC", 0) == 0);

        KvPolicyConstraints cons;
        cons.global_byte_ratio = 4.0;
        KvPolicyConfig cfg;
        cfg.top_k = 4;
        const KvPolicyPlan plan =
            kv_policy_plan_attention(in, ids, cons, cfg);
        if (slot == 0) {
            const KvPolicyPlan again =
                kv_policy_plan_attention(in, ids, cons, cfg);
            CHECK_TRUE(again.plan_sha256 == plan.plan_sha256);
            CHECK_TRUE(again.receipt_sha256 == plan.receipt_sha256);
        }
        CHECK_TRUE(plan.status == KvApStatus::Ok);
        CHECK_TRUE(plan.fixture_label == "OBSERVED-CAPTURED");
        CHECK_TRUE(plan.data_provenance.rfind("OBSERVED", 0) == 0);
        CHECK_TRUE(plan.query_provenance.rfind("SYNTHETIC", 0) == 0);
        CHECK_TRUE(plan.budget_satisfied);
        CHECK_TRUE(kv_policy_verify_receipt(plan));
        std::printf("[captured] slot=%u units=%u bytes=%" PRIu64
                    " budget=%" PRIu64 " ratio=%.3f kl=%.6g topk=%.4f "
                    "informative=%d seal=%.16s\n",
                    slot, plan.units, plan.planned_bytes, plan.budget_bytes,
                    plan.byte_ratio, plan.mean_softmax_kl,
                    plan.mean_topk_retention, int(plan.informative),
                    plan.plan_sha256.c_str());
    }
    CHECK_TRUE(file_sha256(path) == before);
}

} // namespace

int main() {
    test_metadata_and_status();
    test_unit_ids();
    test_weights_and_error();
    test_candidate_validation();
    test_budget_resolution();
    test_planner_structured_win();
    test_planner_isotropic_parity();
    test_guards();
    test_attention_structured();
    test_attention_isotropic();
    test_captured_readonly();
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
