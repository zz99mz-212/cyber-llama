// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module long_context_eval; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (deterministic long-context/retrieval evaluation harness).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for cyber_llama::lce (R252).
// Zero external test framework dependencies.
//
// ALL FIXTURES BELOW ARE SYNTHETIC. This is not a live model evaluation and
// does not claim live LLM retrieval accuracy. Classical scalar CPU prototype
// only.

#include "cyber_llama/long_context_eval.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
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

using namespace cyber_llama::lce;

bool near(double a, double b, double eps = 1.0e-9) {
    return std::fabs(a - b) <= eps;
}

bool contains(const std::string & s, const std::string & needle) {
    return s.find(needle) != std::string::npos;
}

const PolicyAggregate * find_agg(const EvalReport & rep,
                                 const std::string & id) {
    for (const PolicyAggregate & p : rep.policies) {
        if (p.policy_id == id) {
            return &p;
        }
    }
    return nullptr;
}

const TaskPolicyResult * find_row(const EvalReport & rep,
                                  const std::string & task_id,
                                  const std::string & policy_id) {
    for (const TaskPolicyResult & r : rep.task_results) {
        if (r.task_id == task_id && r.policy_id == policy_id) {
            return &r;
        }
    }
    return nullptr;
}

ContextTask hand_task() {
    ContextTask t;
    t.task_id = "hand:mini";
    t.provenance = "SYNTHETIC";
    t.fixture_label = "SYNTHETIC";
    t.context_length = 4;
    t.depth = 0.5;
    t.needle_position = 1;
    t.needle_token_count = 3;
    t.entity_id = 0;
    t.paraphrase_id = 0;
    t.query_text = "what is the passcode for entity_0";
    t.query_key = {1.0f};
    t.expected_answer = "answer_x";
    t.answer_token_index = 3;
    t.evidence_token_indices = {1, 2, 3};

    auto add = [&](const std::string & text, float key, bool evidence,
                   bool answer) {
        ContextToken tok;
        tok.text = text;
        tok.key = {key};
        tok.value = {1.0f};
        tok.is_evidence = evidence;
        tok.is_answer = answer;
        t.tokens.push_back(tok);
    };
    add("noise", 0.0f, false, false);
    add("entity_mini", 1.0f, true, false);
    add("passcode", 1.0f, true, false);
    add("answer_x", 2.0f, true, true);
    return t;
}

CompressedContext identity_codec(const KvCache & kv, uint64_t encoded_bytes) {
    CompressedContext cc;
    cc.status = make_ok();
    cc.encoded_bytes = encoded_bytes;
    cc.token_indices.resize(kv.token_count);
    for (uint32_t i = 0; i < kv.token_count; ++i) {
        cc.token_indices[i] = i;
    }
    cc.keys = kv.keys;
    cc.values = kv.values;
    return cc;
}

CompressedContext drop_high_norm_codec(const KvCache & kv) {
    CompressedContext cc;
    const uint32_t n = kv.token_count;
    const size_t dim = kv.key_dim;
    const size_t keep = n / 2u;
    if (keep == 0) {
        cc.status = make_nodata("empty-codec");
        return cc;
    }
    struct Item {
        double norm;
        uint32_t idx;
    };
    std::vector<Item> items;
    items.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        double sq = 0.0;
        for (size_t d = 0; d < dim; ++d) {
            const double v =
                static_cast<double>(kv.keys[static_cast<size_t>(i) * dim + d]);
            sq += v * v;
        }
        items.push_back(Item{std::sqrt(sq), i});
    }
    std::sort(items.begin(), items.end(), [](const Item & a, const Item & b) {
        if (a.norm != b.norm) {
            return a.norm < b.norm;
        }
        return a.idx < b.idx;
    });
    std::vector<uint32_t> kept;
    kept.reserve(keep);
    for (size_t i = 0; i < keep; ++i) {
        kept.push_back(items[i].idx);
    }
    std::sort(kept.begin(), kept.end());

    cc.status = make_ok();
    cc.token_indices = kept;
    cc.keys.resize(kept.size() * dim);
    cc.values.resize(kept.size() * kv.value_dim);
    for (size_t r = 0; r < kept.size(); ++r) {
        const size_t src = static_cast<size_t>(kept[r]);
        for (size_t d = 0; d < dim; ++d) {
            cc.keys[r * dim + d] = kv.keys[src * dim + d];
        }
        for (size_t d = 0; d < kv.value_dim; ++d) {
            cc.values[r * kv.value_dim + d] =
                kv.values[src * kv.value_dim + d];
        }
    }
    cc.encoded_bytes =
        static_cast<uint64_t>(kept.size()) *
        static_cast<uint64_t>(kv.key_dim + kv.value_dim) * sizeof(float);
    return cc;
}

CompressedContext keep_answer_only_transform(const ContextTask & task) {
    CompressedContext cc;
    const uint32_t a = task.answer_token_index;
    cc.status = make_ok();
    cc.encoded_bytes = raw_token_bytes(task);
    cc.token_indices = {a};
    cc.keys = task.tokens[a].key;
    cc.values = task.tokens[a].value;
    return cc;
}

void test_hand_checked_retrieval() {
    const ContextTask task = hand_task();
    CHECK(validate_task(task).ok());
    CHECK(validate_task(task).code == StatusCode::Ok);

    EvalRequest req;
    req.tasks = {task};
    req.answer_probability_threshold = 0.5;
    req.policies.push_back(make_lossless_policy("lossless"));
    req.policies.push_back(make_truncation_policy(
        "trunc_prefix_2", 2, TruncationSide::KeepPrefix));

    Policy kv_policy;
    kv_policy.id = "kv_identity_20bytes";
    kv_policy.kind = PolicyKind::KvCodec;
    kv_policy.kv_codec = [](const KvCache & kv) {
        return identity_codec(kv, 20);
    };
    req.policies.push_back(kv_policy);
    req.include_matched_truncation = true;
    req.matched_truncation_side = TruncationSide::KeepPrefix;

    const EvalReport rep = evaluate_long_context(req);
    CHECK_MSG(rep.status.code == StatusCode::Ok, rep.status.token());
    CHECK(rep.status.token() == "OBSERVED");
    CHECK(verify_report_seal(rep));
    CHECK(rep.synthetic);
    CHECK(rep.provenance_label == "SYNTHETIC");
    CHECK(rep.execution_class == "classical-cpu-deterministic");
    CHECK(contains(rep.scope, "no live model accuracy"));
    CHECK(!contains(rep.scope, "quantum speedup claimed"));

    // Hand-computed softmax for logits [0, 1, 1, 2].
    const double e = std::exp(1.0);
    const double e2 = std::exp(2.0);
    const double sum = 1.0 + 2.0 * e + e2;
    const double p3 = e2 / sum;
    const double ref_evidence_mass = (2.0 * e + e2) / sum;
    const double ref_lift = ref_evidence_mass / 0.75;
    CHECK(p3 > 0.53 && p3 < 0.54);

    const TaskPolicyResult * base =
        find_row(rep, "hand:mini", "lossless");
    CHECK(base != nullptr);
    if (base != nullptr) {
        CHECK(base->status.ok());
        CHECK(base->metrics_defined);
        CHECK(base->bytes_valid);
        CHECK(base->retained_tokens == 4);
        CHECK(base->raw_bytes == 32);
        CHECK(base->encoded_bytes == 32);
        CHECK(near(base->compression_ratio, 1.0));
        CHECK(near(base->retained_fraction, 1.0));
        CHECK(near(base->answer_probability, p3, 1.0e-12));
        CHECK(near(base->top1_probability, p3, 1.0e-12));
        CHECK(near(base->reference_evidence_mass, ref_evidence_mass,
                   1.0e-12));
        CHECK(near(base->reference_evidence_lift, ref_lift, 1.0e-12));
        CHECK(near(base->compressed_evidence_mass, ref_evidence_mass,
                   1.0e-12));
        CHECK(near(base->evidence_attention_preservation, 1.0, 1.0e-12));
        CHECK(near(base->evidence_recall, 1.0));
        CHECK(base->evidence_retained == 3);
        CHECK(base->answer_token_retained);
        CHECK(base->answer_extracted);
        CHECK(base->retrieval_correct);
        CHECK(base->extracted_answer == "answer_x");
        CHECK(near(base->answer_reciprocal_rank, 1.0));
    }

    // Prefix truncation keeps tokens 0 and 1: answer dropped, top-1 is
    // "entity_mini". Bytes 16, ratio 2.0, evidence recall 1/3.
    const TaskPolicyResult * tp =
        find_row(rep, "hand:mini", "trunc_prefix_2");
    CHECK(tp != nullptr);
    if (tp != nullptr) {
        CHECK(tp->status.ok());
        CHECK(tp->metrics_defined);
        CHECK(tp->retained_tokens == 2);
        CHECK(tp->encoded_bytes == 16);
        CHECK(near(tp->compression_ratio, 2.0));
        CHECK(near(tp->retained_fraction, 0.5));
        CHECK(!tp->answer_token_retained);
        CHECK(tp->evidence_retained == 1);
        CHECK(near(tp->evidence_recall, 1.0 / 3.0));
        const double p_entity = e / (1.0 + e);
        CHECK(near(tp->compressed_evidence_mass, p_entity, 1.0e-12));
        CHECK(near(tp->evidence_attention_preservation,
                   p_entity / ref_evidence_mass, 1.0e-12));
        CHECK(near(tp->answer_probability, 0.0));
        CHECK(near(tp->top1_probability, p_entity, 1.0e-12));
        CHECK(tp->answer_extracted);
        CHECK(tp->extracted_answer == "entity_mini");
        CHECK(!tp->retrieval_correct);
        CHECK(near(tp->answer_reciprocal_rank, 0.0));
    }

    // Non-control KV codec with an honest 20-byte claim: raw/encoded = 1.6;
    // matched truncation floor(20/8)=2 tokens -> 16 bytes, <= 20 < 24.
    const TaskPolicyResult * kvrow =
        find_row(rep, "hand:mini", "kv_identity_20bytes");
    CHECK(kvrow != nullptr);
    if (kvrow != nullptr) {
        CHECK(kvrow->status.ok());
        CHECK(kvrow->encoded_bytes == 20);
        CHECK(near(kvrow->compression_ratio, 32.0 / 20.0));
        CHECK(kvrow->retrieval_correct);
    }
    const TaskPolicyResult * mrow =
        find_row(rep, "hand:mini", "matched_truncation:kv_identity_20bytes");
    CHECK(mrow != nullptr);
    if (mrow != nullptr) {
        CHECK(mrow->is_control);
        CHECK(mrow->is_matched_control);
        CHECK(mrow->matched_policy_id == "kv_identity_20bytes");
        CHECK(mrow->status.ok());
        CHECK(mrow->encoded_bytes == 16);
        CHECK(mrow->encoded_bytes <= 20);
        CHECK(20 < mrow->encoded_bytes + 8);
        CHECK(mrow->retained_tokens == 2);
        CHECK(!mrow->retrieval_correct);
    }

    const PolicyAggregate * agg_base = find_agg(rep, "lossless");
    CHECK(agg_base != nullptr);
    if (agg_base != nullptr) {
        CHECK(agg_base->metrics_defined);
        CHECK(agg_base->tasks_total == 1);
        CHECK(agg_base->tasks_defined == 1);
        CHECK(near(agg_base->retrieval_accuracy, 1.0));
        CHECK(near(agg_base->evidence_recall, 1.0));
        CHECK(near(agg_base->evidence_attention_preservation, 1.0));
        CHECK(near(agg_base->evidence_recall, 1.0));
        CHECK(near(agg_base->overall_compression_ratio, 1.0));
        CHECK(agg_base->total_raw_bytes == 32);
        CHECK(agg_base->total_encoded_bytes == 32);
        CHECK(agg_base->by_depth.size() == 1);
        if (!agg_base->by_depth.empty()) {
            CHECK(near(agg_base->by_depth[0].depth, 0.5));
            CHECK(agg_base->by_depth[0].tasks == 1);
            CHECK(near(agg_base->by_depth[0].retrieval_accuracy, 1.0));
        }
        CHECK(agg_base->by_length.size() == 1);
        if (!agg_base->by_length.empty()) {
            CHECK(agg_base->by_length[0].context_length == 4);
            CHECK(agg_base->by_length[0].tasks == 1);
        }
    }
    const PolicyAggregate * agg_trunc =
        find_agg(rep, "trunc_prefix_2");
    CHECK(agg_trunc != nullptr);
    if (agg_trunc != nullptr) {
        CHECK(agg_trunc->is_control);
        CHECK(!agg_trunc->is_matched_control);
        CHECK(near(agg_trunc->retrieval_accuracy, 0.0));
        CHECK(near(agg_trunc->evidence_recall, 1.0 / 3.0));
        CHECK(near(agg_trunc->overall_compression_ratio, 2.0));
    }
    const PolicyAggregate * agg_matched =
        find_agg(rep, "matched_truncation:kv_identity_20bytes");
    CHECK(agg_matched != nullptr);
    if (agg_matched != nullptr) {
        CHECK(agg_matched->is_control);
        CHECK(agg_matched->is_matched_control);
        CHECK(agg_matched->matched_policy_id == "kv_identity_20bytes");
        CHECK(agg_matched->total_raw_bytes == 32);
        CHECK(agg_matched->total_encoded_bytes == 16);
        CHECK(near(agg_matched->overall_compression_ratio, 2.0));
    }
}

void test_synthetic_fixtures_and_matrix() {
    SyntheticTaskSpec ts;
    ts.context_length = 64;
    ts.depth = 0.5;
    ts.entity_id = 7;
    ts.paraphrase_id = 2;
    ts.key_dim = 8;
    const TaskResult tr = make_synthetic_task(ts);
    CHECK_MSG(tr.status.ok(), tr.status.token());
    if (tr.status.ok()) {
        const ContextTask & task = tr.task;
        CHECK(validate_task(task).ok());
        CHECK(task.provenance == "SYNTHETIC");
        CHECK(task.fixture_label == "SYNTHETIC");
        CHECK(task.context_length == 64);
        CHECK(task.tokens.size() == 64);
        CHECK(task.needle_position == 31u);
        CHECK(task.needle_token_count == 3u);
        CHECK(task.answer_token_index == 33u);
        CHECK(task.evidence_token_indices.size() == 3u);
        CHECK(task.evidence_token_indices[0] == 31u);
        CHECK(task.evidence_token_indices[2] == 33u);
        CHECK(task.tokens[31].text == "entity_7");
        CHECK(task.tokens[32].text == "passcode");
        CHECK(task.tokens[33].text == "answer_e7");
        CHECK(task.expected_answer == "answer_e7");
        CHECK(task.query_key.size() == 8u);
        CHECK(near(task.depth, 0.5, 1.0e-15));
        CHECK(contains(task.query_text, "entity_7"));
        CHECK(task.tokens[31].is_evidence);
        CHECK(task.tokens[33].is_answer);
        CHECK(!task.tokens[0].is_answer);
        CHECK(contains(task.task_id, "synthetic:L64"));

        const TaskResult tr2 = make_synthetic_task(ts);
        CHECK(tr2.status.ok());
        CHECK(task_canonical_json(tr.task) == task_canonical_json(tr2.task));
        CHECK(task_sha256(tr.task) == task_sha256(tr2.task));

        // Paraphrase changes query wording but not the semantic query key.
        SyntheticTaskSpec ts_para = ts;
        ts_para.paraphrase_id = 3;
        const TaskResult tr_para = make_synthetic_task(ts_para);
        CHECK(tr_para.status.ok());
        if (tr_para.status.ok()) {
            CHECK(tr_para.task.query_text != task.query_text);
            CHECK(tr_para.task.query_key == task.query_key);
            CHECK(tr_para.task.expected_answer == task.expected_answer);
        }

        SyntheticTaskSpec ts_ent = ts;
        ts_ent.entity_id = 8;
        const TaskResult tr_ent = make_synthetic_task(ts_ent);
        CHECK(tr_ent.status.ok());
        if (tr_ent.status.ok()) {
            CHECK(tr_ent.task.expected_answer != task.expected_answer);
            CHECK(tr_ent.task.query_key != task.query_key);
            CHECK(tr_ent.task.tokens[31].text != task.tokens[31].text);
        }
    }

    // Explicit position overrides depth-derived placement.
    SyntheticTaskSpec explicit_pos;
    explicit_pos.context_length = 64;
    explicit_pos.needle_position = 10;
    const TaskResult tr_pos = make_synthetic_task(explicit_pos);
    CHECK(tr_pos.status.ok());
    if (tr_pos.status.ok()) {
        CHECK(tr_pos.task.needle_position == 10u);
        CHECK(tr_pos.task.answer_token_index == 12u);
        CHECK(near(tr_pos.task.depth, 10.0 / 61.0, 1.0e-15));
    }

    // Invalid synthetic specs fail closed.
    SyntheticTaskSpec bad = ts;
    bad.context_length = 4;
    CHECK(make_synthetic_task(bad).status.code == StatusCode::Rejected);
    bad = ts;
    bad.depth = 1.5;
    CHECK(make_synthetic_task(bad).status.code == StatusCode::Rejected);
    bad = ts;
    bad.key_dim = 0;
    CHECK(make_synthetic_task(bad).status.code == StatusCode::Rejected);
    bad = ts;
    bad.needle_position = 62;
    CHECK(make_synthetic_task(bad).status.code == StatusCode::Rejected);

    SyntheticSuiteSpec empty_suite;
    empty_suite.lengths.clear();
    const SuiteResult empty_res = make_synthetic_suite(empty_suite);
    CHECK(empty_res.status.code == StatusCode::NoData);
    CHECK(empty_res.status.reason == "empty-suite-dimension");

    SyntheticSuiteSpec suite_spec;
    suite_spec.lengths = {64, 32, 64};
    suite_spec.depths = {1.0, 0.0};
    suite_spec.entities = {1, 0};
    suite_spec.paraphrases = {1, 0};
    suite_spec.key_dim = 8;
    const SuiteResult s1 = make_synthetic_suite(suite_spec);
    const SuiteResult s2 = make_synthetic_suite(suite_spec);
    CHECK(s1.status.ok());
    CHECK(s2.status.ok());
    CHECK(s1.tasks.size() == 16u);
    CHECK(s2.tasks.size() == 16u);
    if (s1.tasks.size() == 16u) {
        // Sorted ascending dimensions: first task is len 32, depth 0, ent 0, p0.
        CHECK(s1.tasks[0].context_length == 32u);
        CHECK(near(s1.tasks[0].depth, 0.0));
        CHECK(s1.tasks[0].entity_id == 0u);
        CHECK(s1.tasks[0].paraphrase_id == 0u);
        CHECK(s1.tasks[15].context_length == 64u);
        CHECK(near(s1.tasks[15].depth, 1.0));
        CHECK(s1.tasks[15].entity_id == 1u);
        CHECK(s1.tasks[15].paraphrase_id == 1u);
        for (size_t i = 0; i < s1.tasks.size(); ++i) {
            CHECK(validate_task(s1.tasks[i]).ok());
            CHECK(task_canonical_json(s1.tasks[i]) ==
                  task_canonical_json(s2.tasks[i]));
            for (size_t j = 0; j < i; ++j) {
                CHECK(s1.tasks[i].task_id != s1.tasks[j].task_id);
            }
        }
    }

    // Lossless evaluation of the synthetic matrix: all depths/lengths/
    // entities/paraphrases retrieve and preserve evidence.
    EvalRequest req;
    req.tasks = s1.tasks;
    req.policies.push_back(make_lossless_policy("lossless"));
    req.include_matched_truncation = false;
    const EvalReport rep = evaluate_long_context(req);
    CHECK_MSG(rep.status.code == StatusCode::Ok, rep.status.token());
    CHECK(rep.synthetic);
    CHECK(rep.provenance_label == "SYNTHETIC");
    CHECK(verify_report_seal(rep));
    const PolicyAggregate * base = find_agg(rep, "lossless");
    CHECK(base != nullptr);
    if (base != nullptr) {
        CHECK(base->metrics_defined);
        CHECK(base->tasks_total == 16u);
        CHECK(base->tasks_defined == 16u);
        CHECK(near(base->retrieval_accuracy, 1.0));
        CHECK(near(base->evidence_recall, 1.0));
        CHECK(near(base->evidence_attention_preservation, 1.0, 1.0e-12));
        CHECK(near(base->overall_compression_ratio, 1.0));
        CHECK(base->by_depth.size() == 2u);
        CHECK(base->by_length.size() == 2u);
        for (const DepthBucketMetrics & b : base->by_depth) {
            CHECK(b.tasks == 8u);
            CHECK(near(b.retrieval_accuracy, 1.0));
        }
        for (const LengthBucketMetrics & b : base->by_length) {
            CHECK(b.tasks == 8u);
            CHECK(near(b.retrieval_accuracy, 1.0));
        }
    }
}

void test_depth_and_length_monotonicity() {
    // Fixed prefix truncation (keep 20 tokens) on a 64-token context:
    // needle depth 0.0 and 0.25 survive, deeper needles are evicted.
    SyntheticSuiteSpec depth_spec;
    depth_spec.lengths = {64};
    depth_spec.depths = {0.0, 0.25, 0.5, 0.75, 1.0};
    depth_spec.entities = {0};
    depth_spec.paraphrases = {0};
    const SuiteResult depth_suite = make_synthetic_suite(depth_spec);
    CHECK(depth_suite.status.ok());
    CHECK(depth_suite.tasks.size() == 5u);

    EvalRequest depth_req;
    depth_req.tasks = depth_suite.tasks;
    depth_req.policies.push_back(make_lossless_policy("lossless"));
    depth_req.policies.push_back(make_truncation_policy(
        "trunc_prefix_20", 20, TruncationSide::KeepPrefix));
    depth_req.include_matched_truncation = false;
    const EvalReport depth_rep = evaluate_long_context(depth_req);
    CHECK_MSG(depth_rep.status.code == StatusCode::Ok,
              depth_rep.status.token());
    const PolicyAggregate * trunc =
        find_agg(depth_rep, "trunc_prefix_20");
    CHECK(trunc != nullptr);
    if (trunc != nullptr) {
        CHECK(trunc->by_depth.size() == 5u);
        CHECK(trunc->tasks_defined == 5u);
        const std::vector<double> expected = {1.0, 1.0, 0.0, 0.0, 0.0};
        for (size_t i = 0; i < trunc->by_depth.size() && i < expected.size();
             ++i) {
            CHECK(near(trunc->by_depth[i].depth,
                       depth_suite.tasks[i].depth, 1.0e-15));
            CHECK(near(trunc->by_depth[i].retrieval_accuracy,
                       expected[i]));
            CHECK(near(trunc->by_depth[i].evidence_recall, expected[i]));
            if (i > 0) {
                CHECK(trunc->by_depth[i].retrieval_accuracy <=
                      trunc->by_depth[i - 1].retrieval_accuracy + 1.0e-12);
                CHECK(trunc->by_depth[i].evidence_recall <=
                      trunc->by_depth[i - 1].evidence_recall + 1.0e-12);
            }
        }
        CHECK(near(trunc->retrieval_accuracy, 0.4));
    }
    const PolicyAggregate * base =
        find_agg(depth_rep, "lossless");
    CHECK(base != nullptr);
    if (base != nullptr) {
        CHECK(near(base->retrieval_accuracy, 1.0));
        CHECK(near(base->min_evidence_attention_preservation, 1.0,
                   1.0e-12));
    }

    // Fixed prefix truncation (keep 10 tokens) at depth 0.25:
    // length 32 survives; lengths 64 and 128 evict the needle.
    SyntheticSuiteSpec length_spec;
    length_spec.lengths = {32, 64, 128};
    length_spec.depths = {0.25};
    length_spec.entities = {0};
    length_spec.paraphrases = {0};
    const SuiteResult length_suite = make_synthetic_suite(length_spec);
    CHECK(length_suite.status.ok());
    CHECK(length_suite.tasks.size() == 3u);

    EvalRequest length_req;
    length_req.tasks = length_suite.tasks;
    length_req.policies.push_back(make_lossless_policy("lossless"));
    length_req.policies.push_back(make_truncation_policy(
        "trunc_prefix_10", 10, TruncationSide::KeepPrefix));
    length_req.include_matched_truncation = false;
    const EvalReport length_rep = evaluate_long_context(length_req);
    CHECK_MSG(length_rep.status.code == StatusCode::Ok,
              length_rep.status.token());
    const PolicyAggregate * ltrunc =
        find_agg(length_rep, "trunc_prefix_10");
    CHECK(ltrunc != nullptr);
    if (ltrunc != nullptr) {
        CHECK(ltrunc->by_length.size() == 3u);
        const std::vector<uint32_t> lengths = {32u, 64u, 128u};
        const std::vector<double> expected = {1.0, 0.0, 0.0};
        for (size_t i = 0; i < ltrunc->by_length.size() &&
                          i < lengths.size();
             ++i) {
            CHECK(ltrunc->by_length[i].context_length == lengths[i]);
            CHECK(near(ltrunc->by_length[i].retrieval_accuracy,
                       expected[i]));
            CHECK(near(ltrunc->by_length[i].evidence_recall, expected[i]));
            if (i > 0) {
                CHECK(ltrunc->by_length[i].retrieval_accuracy <=
                      ltrunc->by_length[i - 1].retrieval_accuracy + 1.0e-12);
                CHECK(ltrunc->by_length[i].evidence_recall <=
                      ltrunc->by_length[i - 1].evidence_recall + 1.0e-12);
            }
        }
        CHECK(near(ltrunc->retrieval_accuracy, 1.0 / 3.0));
    }
}

void test_codec_degradation_and_control_ordering() {
    SyntheticSuiteSpec spec;
    spec.lengths = {32, 64};
    spec.depths = {0.0, 0.5, 1.0};
    spec.entities = {0};
    spec.paraphrases = {0};
    const SuiteResult suite = make_synthetic_suite(spec);
    CHECK(suite.status.ok());
    CHECK(suite.tasks.size() == 6u);

    EvalRequest req;
    req.tasks = suite.tasks;
    req.policies.push_back(make_lossless_policy("lossless"));

    Policy lossless_codec;
    lossless_codec.id = "lossless_codec";
    lossless_codec.kind = PolicyKind::KvCodec;
    lossless_codec.kv_codec = [](const KvCache & kv) {
        const uint64_t bytes =
            static_cast<uint64_t>(kv.token_count) *
            static_cast<uint64_t>(kv.key_dim + kv.value_dim) * sizeof(float);
        return identity_codec(kv, bytes);
    };
    req.policies.push_back(lossless_codec);

    Policy drop_codec;
    drop_codec.id = "drop_high_norm";
    drop_codec.kind = PolicyKind::KvCodec;
    drop_codec.kv_codec = drop_high_norm_codec;
    req.policies.push_back(drop_codec);

    Policy transform;
    transform.id = "answer_only_transform";
    transform.kind = PolicyKind::ContextTransform;
    transform.context_transform = keep_answer_only_transform;
    req.policies.push_back(transform);

    req.include_matched_truncation = true;
    req.matched_truncation_side = TruncationSide::KeepPrefix;

    const EvalReport rep = evaluate_long_context(req);
    CHECK_MSG(rep.status.code == StatusCode::Ok, rep.status.token());
    CHECK(verify_report_seal(rep));

    const PolicyAggregate * base = find_agg(rep, "lossless");
    const PolicyAggregate * lc = find_agg(rep, "lossless_codec");
    const PolicyAggregate * drop = find_agg(rep, "drop_high_norm");
    const PolicyAggregate * xform = find_agg(rep, "answer_only_transform");
    const PolicyAggregate * m_lc =
        find_agg(rep, "matched_truncation:lossless_codec");
    const PolicyAggregate * m_drop =
        find_agg(rep, "matched_truncation:drop_high_norm");
    const PolicyAggregate * m_xform =
        find_agg(rep, "matched_truncation:answer_only_transform");
    CHECK(base != nullptr);
    CHECK(lc != nullptr);
    CHECK(drop != nullptr);
    CHECK(xform != nullptr);
    CHECK(m_lc != nullptr);
    CHECK(m_drop != nullptr);
    CHECK(m_xform != nullptr);

    if (base != nullptr) {
        CHECK(base->tasks_total == 6u);
        CHECK(near(base->retrieval_accuracy, 1.0));
        CHECK(near(base->evidence_recall, 1.0));
        CHECK(near(base->evidence_attention_preservation, 1.0, 1.0e-12));
    }
    if (lc != nullptr) {
        CHECK(lc->tasks_defined == 6u);
        CHECK(near(lc->retrieval_accuracy, 1.0));
        CHECK(near(lc->evidence_recall, 1.0));
        CHECK(near(lc->evidence_attention_preservation, 1.0, 1.0e-12));
        CHECK(near(lc->overall_compression_ratio, 1.0));
        CHECK(lc->by_depth.size() == 3u);
        CHECK(lc->by_length.size() == 2u);
    }
    if (m_lc != nullptr) {
        CHECK(m_lc->is_control);
        CHECK(m_lc->is_matched_control);
        CHECK(m_lc->tasks_defined == 6u);
        CHECK(near(m_lc->retrieval_accuracy, 1.0));
    }
    if (drop != nullptr) {
        CHECK(drop->tasks_defined == 6u);
        CHECK(near(drop->retrieval_accuracy, 0.0));
        CHECK(near(drop->evidence_recall, 0.0));
        CHECK(near(drop->evidence_attention_preservation, 0.0));
        CHECK(near(drop->mean_retained_fraction, 0.5));
        CHECK(near(drop->overall_compression_ratio, 2.0));
        CHECK(near(drop->mean_compression_ratio, 2.0));
        CHECK(drop->bytes_defined);
        CHECK(drop->total_raw_bytes == drop->total_encoded_bytes * 2u);
        CHECK(drop->retrieval_accuracy <= base->retrieval_accuracy);
    }
    if (m_drop != nullptr) {
        CHECK(m_drop->is_control);
        CHECK(m_drop->tasks_defined == 6u);
        CHECK(near(m_drop->overall_compression_ratio, 2.0));
        // At depth 0 the prefix truncation retains the needle; deeper
        // positions evict it. 2 of 6 tasks retrieve.
        CHECK(near(m_drop->retrieval_accuracy, 2.0 / 6.0));
        // Matched truncation control at the same byte budget beats the codec
        // that threw away high-norm evidence rows.
        if (drop != nullptr) {
            CHECK(m_drop->retrieval_accuracy > drop->retrieval_accuracy);
            CHECK(m_drop->retrieval_accuracy <= base->retrieval_accuracy);
        }
    }
    if (xform != nullptr) {
        CHECK(xform->tasks_defined == 6u);
        CHECK(near(xform->retrieval_accuracy, 1.0));
        CHECK(near(xform->evidence_recall, 1.0 / 3.0));
        CHECK(xform->mean_retained_fraction < 0.1);
        CHECK(xform->evidence_attention_preservation > 1.0);
    }
    if (m_xform != nullptr) {
        CHECK(m_xform->is_control);
        CHECK(m_xform->tasks_defined == 6u);
        CHECK(near(m_xform->retrieval_accuracy, 0.0));
    }

    // Per-task bytes must be matched by the implied truncation control.
    for (const ContextTask & task : suite.tasks) {
        const TaskPolicyResult * prow =
            find_row(rep, task.task_id, "drop_high_norm");
        const TaskPolicyResult * mrow =
            find_row(rep, task.task_id,
                     "matched_truncation:drop_high_norm");
        CHECK(prow != nullptr);
        CHECK(mrow != nullptr);
        if (prow != nullptr && mrow != nullptr) {
            const uint64_t token_bytes = raw_token_bytes(task);
            const uint64_t keep = prow->encoded_bytes / token_bytes;
            CHECK(keep * token_bytes == mrow->encoded_bytes);
            CHECK(mrow->encoded_bytes <= prow->encoded_bytes);
            CHECK(prow->encoded_bytes - mrow->encoded_bytes < token_bytes);
            CHECK(near(prow->compression_ratio, 2.0));
        }
    }
}

void test_nodata_paths() {
    const ContextTask base = hand_task();

    // No tasks / no policies.
    {
        EvalRequest req;
        req.policies.push_back(make_lossless_policy("lossless"));
        const EvalReport rep = evaluate_long_context(req);
        CHECK(rep.status.code == StatusCode::NoData);
        CHECK(rep.status.reason == "no-tasks");
        CHECK(verify_report_seal(rep));
    }
    {
        EvalRequest req;
        req.tasks = {base};
        const EvalReport rep = evaluate_long_context(req);
        CHECK(rep.status.code == StatusCode::NoData);
        CHECK(rep.status.reason == "no-policies");
        CHECK(verify_report_seal(rep));
    }

    // No evidence signal: all keys zero -> uniform attention, lift == 1.0.
    {
        ContextTask flat = base;
        flat.task_id = "hand:flat";
        for (ContextToken & tok : flat.tokens) {
            tok.key[0] = 0.0f;
        }
        EvalRequest req;
        req.tasks = {flat};
        req.policies.push_back(make_lossless_policy("lossless"));
        const EvalReport rep = evaluate_long_context(req);
        CHECK(rep.status.code == StatusCode::NoData);
        CHECK(rep.status.reason == "no-evidence-signal");
        CHECK(verify_report_seal(rep));
        const TaskPolicyResult * row =
            find_row(rep, "hand:flat", "lossless");
        CHECK(row != nullptr);
        if (row != nullptr) {
            CHECK(row->status.code == StatusCode::NoData);
            CHECK(row->status.token() == "NODATA:no-evidence-signal");
            CHECK(!row->metrics_defined);
        }
        const PolicyAggregate * agg = find_agg(rep, "lossless");
        CHECK(agg != nullptr);
        if (agg != nullptr) {
            CHECK(!agg->metrics_defined);
            CHECK(agg->tasks_nodata == 1u);
            CHECK(agg->tasks_defined == 0u);
        }
    }

    // Codec returning NODATA propagates per-policy, baseline still observed.
    {
        Policy nodata_codec;
        nodata_codec.id = "unavailable_codec";
        nodata_codec.kind = PolicyKind::KvCodec;
        nodata_codec.kv_codec = [](const KvCache &) {
            CompressedContext cc;
            cc.status = make_nodata("codec-unavailable");
            return cc;
        };
        EvalRequest req;
        req.tasks = {base};
        req.policies.push_back(make_lossless_policy("lossless"));
        req.policies.push_back(nodata_codec);
        const EvalReport rep = evaluate_long_context(req);
        CHECK(rep.status.code == StatusCode::Ok);
        CHECK(verify_report_seal(rep));
        const TaskPolicyResult * row =
            find_row(rep, "hand:mini", "unavailable_codec");
        CHECK(row != nullptr);
        if (row != nullptr) {
            CHECK(row->status.code == StatusCode::NoData);
            CHECK(row->status.token() == "NODATA:codec-unavailable");
            CHECK(!row->metrics_defined);
        }
        const PolicyAggregate * agg =
            find_agg(rep, "unavailable_codec");
        CHECK(agg != nullptr);
        if (agg != nullptr) {
            CHECK(!agg->metrics_defined);
            CHECK(agg->tasks_nodata == 1u);
        }
    }

    // Empty retained set (truncation keep 0) is typed NODATA.
    {
        EvalRequest req;
        req.tasks = {base};
        req.policies.push_back(make_lossless_policy("lossless"));
        req.policies.push_back(make_truncation_policy(
            "trunc_zero", 0, TruncationSide::KeepPrefix));
        req.include_matched_truncation = false;
        const EvalReport rep = evaluate_long_context(req);
        CHECK(rep.status.code == StatusCode::Ok);
        const TaskPolicyResult * row =
            find_row(rep, "hand:mini", "trunc_zero");
        CHECK(row != nullptr);
        if (row != nullptr) {
            CHECK(row->status.code == StatusCode::NoData);
            CHECK(row->status.reason == "no-retained-tokens");
            CHECK(!row->metrics_defined);
        }
    }

    // Validated task with empty token list is a structural RED guard.
    {
        ContextTask bad = base;
        bad.tokens.clear();
        bad.context_length = 0;
        const Status st = validate_task(bad);
        CHECK(st.code == StatusCode::Rejected);
        CHECK(contains(st.token(), "empty-tokens"));
    }
}

void test_guards_tamper_determinism() {
    const ContextTask base = hand_task();
    EvalRequest good;
    good.tasks = {base};
    good.policies.push_back(make_lossless_policy("lossless"));
    good.policies.push_back(make_truncation_policy(
        "trunc_prefix_2", 2, TruncationSide::KeepPrefix));
    good.include_matched_truncation = true;
    good.matched_truncation_side = TruncationSide::KeepPrefix;

    const EvalReport r1 = evaluate_long_context(good);
    const EvalReport r2 = evaluate_long_context(good);
    CHECK(r1.status.code == StatusCode::Ok);
    CHECK(r1.receipt_json == r2.receipt_json);
    CHECK(r1.receipt_sha256 == r2.receipt_sha256);
    CHECK(r1.receipt_sha256.size() == 64u);
    CHECK(verify_report_seal(r1));
    CHECK(report_seal_sha256(r1) == r1.receipt_sha256);

    // Tamper checks.
    {
        EvalReport t = r1;
        if (!t.policies.empty()) {
            t.policies[0].retrieval_accuracy += 0.01;
        }
        CHECK(!verify_report_seal(t));
    }
    {
        EvalReport t = r1;
        if (!t.task_results.empty()) {
            t.task_results[0].retrieval_correct =
                !t.task_results[0].retrieval_correct;
        }
        CHECK(!verify_report_seal(t));
    }
    {
        EvalReport t = r1;
        t.receipt_json.push_back(' ');
        CHECK(!verify_report_seal(t));
    }
    {
        EvalReport t = r1;
        t.receipt_sha256[0] = (t.receipt_sha256[0] == 'a') ? 'b' : 'a';
        CHECK(!verify_report_seal(t));
    }
    {
        EvalReport t = r1;
        t.tasks_sha256[0] = (t.tasks_sha256[0] == '0') ? '1' : '0';
        CHECK(!verify_report_seal(t));
    }
    {
        EvalReport t = r1;
        t.status = make_nodata("tampered");
        CHECK(!verify_report_seal(t));
    }

    auto expect_reason = [&](const EvalRequest & req,
                             const std::string & fragment) {
        const EvalReport rep = evaluate_long_context(req);
        CHECK(rep.status.code == StatusCode::Rejected);
        CHECK_MSG(contains(rep.status.reason, fragment), rep.status.token());
        CHECK(verify_report_seal(rep));
    };

    // Duplicate policy id.
    {
        EvalRequest req = good;
        req.policies.push_back(make_lossless_policy("lossless"));
        expect_reason(req, "duplicate-policy-id");
    }
    // Missing required lossless baseline.
    {
        EvalRequest req = good;
        req.policies.erase(req.policies.begin());
        expect_reason(req, "missing-lossless-baseline");
    }
    // Missing callbacks.
    {
        EvalRequest req;
        req.tasks = {base};
        req.policies.push_back(make_lossless_policy("lossless"));
        Policy p;
        p.id = "missing_kv";
        p.kind = PolicyKind::KvCodec;
        req.policies.push_back(p);
        expect_reason(req, "missing-kv-codec-callback");
    }
    {
        EvalRequest req;
        req.tasks = {base};
        req.policies.push_back(make_lossless_policy("lossless"));
        Policy p;
        p.id = "missing_transform";
        p.kind = PolicyKind::ContextTransform;
        req.policies.push_back(p);
        expect_reason(req, "missing-context-transform-callback");
    }
    // Misbehaving lossless baseline callback.
    {
        EvalRequest req;
        req.tasks = {base};
        Policy p = make_lossless_policy("lossless");
        p.kv_codec = [](const KvCache & kv) {
            return identity_codec(kv, 31);
        };
        req.policies.push_back(p);
        expect_reason(req, "lossless-baseline-not-lossless");
    }
    {
        EvalRequest req;
        req.tasks = {base};
        Policy p = make_lossless_policy("lossless");
        p.context_transform = keep_answer_only_transform;
        req.policies.push_back(p);
        expect_reason(req, "lossless-baseline-context-transform-not-allowed");
    }
    // Zero encoded bytes.
    {
        EvalRequest req;
        req.tasks = {base};
        req.policies.push_back(make_lossless_policy("lossless"));
        Policy p;
        p.id = "zero_bytes";
        p.kind = PolicyKind::KvCodec;
        p.kv_codec = [](const KvCache & kv) {
            return identity_codec(kv, 0);
        };
        req.policies.push_back(p);
        expect_reason(req, "invalid-encoded-bytes");
    }
    // Unsorted / duplicate token indices.
    {
        EvalRequest req;
        req.tasks = {base};
        req.policies.push_back(make_lossless_policy("lossless"));
        Policy p;
        p.id = "bad_indices";
        p.kind = PolicyKind::KvCodec;
        p.kv_codec = [](const KvCache & kv) {
            CompressedContext cc = identity_codec(kv, 32);
            std::swap(cc.token_indices[0], cc.token_indices[1]);
            return cc;
        };
        req.policies.push_back(p);
        expect_reason(req, "compressed-token-indices-not-strictly-increasing");
    }
    // Non-finite reconstructed key.
    {
        EvalRequest req;
        req.tasks = {base};
        req.policies.push_back(make_lossless_policy("lossless"));
        Policy p;
        p.id = "nan_key";
        p.kind = PolicyKind::KvCodec;
        p.kv_codec = [](const KvCache & kv) {
            CompressedContext cc = identity_codec(kv, 32);
            cc.keys[0] = std::numeric_limits<float>::quiet_NaN();
            return cc;
        };
        req.policies.push_back(p);
        expect_reason(req, "nonfinite-compressed-key");
    }
    // Throwing callback is caught and rejected.
    {
        EvalRequest req;
        req.tasks = {base};
        req.policies.push_back(make_lossless_policy("lossless"));
        Policy p;
        p.id = "thrower";
        p.kind = PolicyKind::KvCodec;
        p.kv_codec = [](const KvCache &) -> CompressedContext {
            throw std::runtime_error("boom");
        };
        req.policies.push_back(p);
        expect_reason(req, "codec-exception");
    }
    // Threshold and truncation side guards.
    {
        EvalRequest req = good;
        req.answer_probability_threshold = 1.5;
        expect_reason(req, "invalid-answer-probability-threshold");
    }
    {
        EvalRequest req = good;
        req.matched_truncation_side = static_cast<TruncationSide>(99);
        expect_reason(req, "invalid-matched-truncation-side");
    }
    // Matched control id collision.
    {
        EvalRequest req;
        req.tasks = {base};
        req.policies.push_back(make_lossless_policy("lossless"));
        Policy p;
        p.id = "codec_x";
        p.kind = PolicyKind::KvCodec;
        p.kv_codec = [](const KvCache & kv) {
            return identity_codec(kv, 32);
        };
        req.policies.push_back(p);
        Policy collision = p;
        collision.id = "matched_truncation:codec_x";
        req.policies.push_back(collision);
        expect_reason(req, "matched-control-id-collision");
    }
    // Invalid task and duplicate task id.
    {
        EvalRequest req = good;
        ContextTask bad = base;
        bad.expected_answer = "wrong";
        req.tasks = {bad};
        expect_reason(req, "answer-text-mismatch");
    }
    {
        EvalRequest req = good;
        req.tasks = {base, base};
        expect_reason(req, "duplicate-task-id");
    }
    // Non-finite key in hand-built task.
    {
        ContextTask bad = base;
        bad.tokens[1].key[0] = std::numeric_limits<float>::infinity();
        CHECK(validate_task(bad).code == StatusCode::Rejected);
        CHECK(contains(validate_task(bad).token(), "nonfinite-token-key"));
    }
}

} // namespace

int main() {
    test_hand_checked_retrieval();
    test_synthetic_fixtures_and_matrix();
    test_depth_and_length_monotonicity();
    test_codec_degradation_and_control_ordering();
    test_nodata_paths();
    test_guards_tamper_determinism();

    std::printf("long_context_eval (R252): %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    if (g_tr.failed != 0) {
        return 1;
    }
    return 0;
}
