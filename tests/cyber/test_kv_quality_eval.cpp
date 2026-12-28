// Standalone C++17 unit test for cyber_llama::kvqe (R188).
// Zero external test framework dependencies.
//
// ALL FIXTURES BELOW ARE SYNTHETIC. This is not a live model evaluation and
// does not claim live LLM quality. Classical scalar CPU prototype only.

#include "cyber_llama/kv_quality_eval.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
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

using namespace cyber_llama::kvqe;

bool near(double a, double b, double eps = 1.0e-9) {
    return std::fabs(a - b) <= eps;
}

bool starts_with(const std::string & s, const std::string & prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

const CodecEvalRow * find_row(const EvalReport & rep, const std::string & id) {
    for (const CodecEvalRow & row : rep.rows) {
        if (row.codec_id == id) {
            return &row;
        }
    }
    return nullptr;
}

bool has_string(const std::vector<std::string> & v, const std::string & s) {
    return std::find(v.begin(), v.end(), s) != v.end();
}

bool has_dominance(const ParetoAnalysis & a, const std::string & dom,
                   const std::string & sub) {
    for (const DominanceRelation & r : a.dominance) {
        if (r.dominator == dom && r.dominated == sub) {
            return true;
        }
    }
    return false;
}

const ParetoRankEntry * find_rank(const ParetoAnalysis & a,
                                  const std::string & id) {
    for (const ParetoRankEntry & e : a.ranking) {
        if (e.id == id) {
            return &e;
        }
    }
    return nullptr;
}

CodecEntry make_none_entry() {
    CodecEntry e;
    e.id = "none";
    e.family = "control";
    e.description = "test lossless control";
    e.synthetic_baseline = true;
    e.lossless_control = true;
    e.callback = [](const KvTensor & k) { return codec_none(k); };
    return e;
}

void test_status_and_sha() {
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    const std::string scope = scope_note();
    CHECK(scope.find("synthetic") != std::string::npos);
    CHECK(scope.find("no-live-model-quality-claim") != std::string::npos);
    CHECK(scope.find("classical-cpu-no-quantum") != std::string::npos);
    CHECK(std::string(module_version()) == "R188-kvqe-1");

    CHECK(make_ok().ok());
    CHECK(make_ok().token() == "OBSERVED");
    Status nd = make_nodata("missing-thing");
    CHECK(!nd.ok());
    CHECK(nd.code == StatusCode::NoData);
    CHECK(nd.token() == "NODATA:missing-thing");
    Status rj = make_rejected("bad-shape");
    CHECK(!rj.ok());
    CHECK(rj.code == StatusCode::Rejected);
    CHECK(rj.token() == "RED:bad-shape");
    CHECK(std::string(status_code_name(StatusCode::Ok)) == "OK");

    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    // Cross the 55/56-byte padding boundary.
    CHECK(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
}

void test_tensor_quality_hand() {
    KvTensor ref;
    ref.heads = 1;
    ref.tokens = 1;
    ref.dim = 4;
    ref.data = {1.0f, 0.0f, 0.0f, 0.0f};

    KvTensor same = ref;
    TensorQuality tq;
    Status st = compute_tensor_quality(ref, same, tq);
    CHECK(st.ok());
    CHECK(tq.defined);
    CHECK(near(tq.relative_frobenius, 0.0, 1e-12));
    CHECK(near(tq.mae, 0.0, 1e-12));
    CHECK(near(tq.cosine_similarity, 1.0, 1e-12));
    CHECK(near(tq.max_abs, 0.0, 1e-12));

    KvTensor orth;
    orth.heads = 1;
    orth.tokens = 1;
    orth.dim = 4;
    orth.data = {0.0f, 1.0f, 0.0f, 0.0f};
    st = compute_tensor_quality(ref, orth, tq);
    CHECK(st.ok());
    CHECK(near(tq.relative_frobenius, std::sqrt(2.0), 1e-12));
    CHECK(near(tq.mae, 0.5, 1e-12));
    CHECK(near(tq.cosine_similarity, 0.0, 1e-12));
    CHECK(near(tq.max_abs, 1.0, 1e-12));

    st = compute_tensor_quality(ref, orth, tq);
    CHECK(st.ok());
    // Shape / nonfinite guards at metric level.
    KvTensor bad = ref;
    bad.data.resize(3);
    st = compute_tensor_quality(ref, bad, tq);
    CHECK(st.code == StatusCode::Rejected);
    CHECK(st.token() == "RED:shape-mismatch:rec");
    KvTensor nan_ref = ref;
    nan_ref.data[0] = std::nanf("");
    st = compute_tensor_quality(nan_ref, same, tq);
    CHECK(st.code == StatusCode::Rejected);
    CHECK(starts_with(st.token(), "RED:nonfinite-input"));
}

void test_attention_quality_hand() {
    // One head, one query, dim=1, two keys. Ref logits [1,0], rec [0,1].
    KvTensor queries;
    queries.heads = 1;
    queries.tokens = 1;
    queries.dim = 1;
    queries.data = {1.0f};

    KvTensor keys_ref;
    keys_ref.heads = 1;
    keys_ref.tokens = 2;
    keys_ref.dim = 1;
    keys_ref.data = {1.0f, 0.0f};

    KvTensor keys_rec;
    keys_rec.heads = 1;
    keys_rec.tokens = 2;
    keys_rec.dim = 1;
    keys_rec.data = {0.0f, 1.0f};

    AttentionQuality aq;
    Status st = compute_attention_quality(queries, keys_ref, keys_ref, 1, aq);
    CHECK(st.ok());
    CHECK(aq.defined);
    CHECK(near(aq.logit_mae, 0.0, 1e-12));
    CHECK(near(aq.logit_max_abs, 0.0, 1e-12));
    CHECK(near(aq.logit_rel_frobenius, 0.0, 1e-12));
    CHECK(near(aq.softmax_kl, 0.0, 1e-12));
    CHECK(near(aq.softmax_js, 0.0, 1e-12));
    CHECK(near(aq.topk_overlap, 1.0, 1e-12));
    CHECK(near(aq.topk_retention, 1.0, 1e-12));

    st = compute_attention_quality(queries, keys_ref, keys_rec, 1, aq);
    CHECK(st.ok());
    const double p0 = 1.0 / (1.0 + std::exp(-1.0));
    const double p1 = 1.0 - p0;
    const double expected_kl = p0 * std::log(p0 / p1) + p1 * std::log(p1 / p0);
    const double m = 0.5;
    const double expected_js = 0.5 * (p0 * std::log(p0 / m) + p1 * std::log(p1 / m)) +
                               0.5 * (p1 * std::log(p1 / m) + p0 * std::log(p0 / m));
    CHECK(near(aq.logit_mae, 1.0, 1e-12));
    CHECK(near(aq.logit_max_abs, 1.0, 1e-12));
    CHECK(near(aq.logit_rel_frobenius, std::sqrt(2.0), 1e-12));
    CHECK_MSG(near(aq.softmax_kl, expected_kl, 1e-12),
              "KL=" + std::to_string(aq.softmax_kl) +
                      " expected=" + std::to_string(expected_kl));
    CHECK_MSG(near(aq.softmax_js, expected_js, 1e-12),
              "JS=" + std::to_string(aq.softmax_js) +
                      " expected=" + std::to_string(expected_js));
    CHECK(near(aq.softmax_kl, 0.4621171572600098, 1e-12));
    CHECK(near(aq.topk_overlap, 0.0, 1e-12));
    CHECK(near(aq.topk_retention, std::exp(-1.0), 1e-12));

    st = compute_attention_quality(queries, keys_ref, keys_rec, 2, aq);
    CHECK(st.ok());
    CHECK(near(aq.topk_overlap, 1.0, 1e-12));
    CHECK(near(aq.topk_retention, 1.0, 1e-12));

    st = compute_attention_quality(queries, keys_ref, keys_rec, 0, aq);
    CHECK(st.code == StatusCode::Rejected);
    CHECK(st.token() == "RED:invalid-topk");
    st = compute_attention_quality(queries, keys_ref, keys_rec, 3, aq);
    CHECK(st.code == StatusCode::Rejected);
    CHECK(st.token() == "RED:invalid-topk");

    KvTensor wrong_rec = keys_rec;
    wrong_rec.tokens = 3;
    wrong_rec.data.resize(3, 0.0f);
    st = compute_attention_quality(queries, keys_ref, wrong_rec, 1, aq);
    CHECK(st.code == StatusCode::Rejected);
    CHECK(st.token() == "RED:shape-mismatch:keys-ref-vs-rec");
}

void test_pareto_hand() {
    std::vector<ParetoPoint> pts = {
        {"a", 0.1, 4.0},
        {"b", 0.2, 2.0},
        {"c", 0.05, 1.0},
        {"d", 0.1, 4.0},
        {"e", 0.2, 8.0},
    };
    ParetoAnalysis a = analyze_pareto(pts);
    CHECK(has_dominance(a, "a", "b"));
    CHECK(has_dominance(a, "d", "b"));
    CHECK(has_dominance(a, "e", "b"));
    CHECK(!has_dominance(a, "a", "d"));
    CHECK(!has_dominance(a, "c", "a"));
    CHECK(!has_dominance(a, "a", "c"));
    CHECK(a.dominance.size() == 3);

    // Frontier sorted by error asc then ratio desc then id.
    const std::vector<std::string> expected_frontier = {"c", "a", "d", "e"};
    CHECK(a.frontier_ids == expected_frontier);
    CHECK(!has_string(a.frontier_ids, "b"));

    const ParetoRankEntry * rb = find_rank(a, "b");
    CHECK(rb != nullptr);
    if (rb != nullptr) {
        CHECK(rb->on_frontier == false);
        CHECK(rb->dominated_by == 3);
        CHECK(rb->pareto_rank == 2);
        CHECK(rb->error_rank == 5);
    }
    const ParetoRankEntry * ra = find_rank(a, "a");
    CHECK(ra != nullptr);
    if (ra != nullptr) {
        CHECK(ra->on_frontier);
        CHECK(ra->dominated_by == 0);
        CHECK(ra->pareto_rank == 1);
        CHECK(ra->error_rank == 2);
    }
    const ParetoRankEntry * rc = find_rank(a, "c");
    CHECK(rc != nullptr);
    if (rc != nullptr) {
        CHECK(rc->error_rank == 1);
        CHECK(rc->pareto_rank == 1);
    }
    const ParetoRankEntry * re = find_rank(a, "e");
    CHECK(re != nullptr);
    if (re != nullptr) {
        CHECK(re->error_rank == 4);
        CHECK(re->pareto_rank == 1);
    }

    // Trade-off pair: both nondominated.
    ParetoAnalysis t = analyze_pareto({{"fast", 0.5, 8.0}, {"accurate", 0.1, 2.0}});
    CHECK(t.frontier_ids.size() == 2);
    CHECK(t.dominance.empty());
    CHECK(find_rank(t, "fast")->on_frontier);
    CHECK(find_rank(t, "accurate")->on_frontier);

    // Strictly identical points do not dominate each other.
    ParetoAnalysis eq = analyze_pareto({{"x", 0.1, 2.0}, {"y", 0.1, 2.0}});
    CHECK(eq.frontier_ids.size() == 2);
    CHECK(eq.dominance.empty());
    CHECK(find_rank(eq, "x")->error_rank == 1);
    CHECK(find_rank(eq, "y")->error_rank == 2);
    CHECK(analyze_pareto({}).frontier_ids.empty());
}

void test_generators() {
    const KvPattern patterns[] = {
            KvPattern::Clustered, KvPattern::LowRank, KvPattern::Outlier,
            KvPattern::Periodic, KvPattern::HighEntropy,
            KvPattern::NeedleInHaystack};
    for (KvPattern p : patterns) {
        SyntheticSpec spec;
        spec.pattern = p;
        spec.heads = 2;
        spec.tokens = 12;
        spec.queries = 3;
        spec.dim = 8;
        spec.seed = 12345ull + static_cast<uint64_t>(p);
        FixtureResult a = make_synthetic_fixture(spec);
        CHECK_MSG(a.status.ok(), std::string("pattern ") + pattern_name(p));
        CHECK(a.fixture.fixture_label == "SYNTHETIC");
        CHECK(a.fixture.pattern == pattern_name(p));
        CHECK(validate_tensor(a.fixture.keys, "keys").ok());
        CHECK(validate_tensor(a.fixture.queries, "queries").ok());
        CHECK(validate_queries_keys(a.fixture.queries, a.fixture.keys).ok());
        FixtureResult b = make_synthetic_fixture(spec);
        CHECK(b.status.ok());
        CHECK(a.fixture.keys.data == b.fixture.keys.data);
        CHECK(a.fixture.queries.data == b.fixture.queries.data);
        CHECK(tensor_sha256(a.fixture.keys) == tensor_sha256(b.fixture.keys));
        CHECK(tensor_sha256(a.fixture.queries) ==
              tensor_sha256(b.fixture.queries));
        spec.seed += 99;
        FixtureResult c = make_synthetic_fixture(spec);
        CHECK(c.status.ok());
        CHECK(tensor_sha256(a.fixture.keys) != tensor_sha256(c.fixture.keys));
        if (p == KvPattern::NeedleInHaystack) {
            CHECK(!a.fixture.needles.empty());
            CHECK(a.fixture.needles.size() == 4); // 2 heads x 2 needles
        } else {
            CHECK(a.fixture.needles.empty());
        }
    }

    SyntheticSpec bad;
    bad.dim = 0;
    FixtureResult br = make_synthetic_fixture(bad);
    CHECK(br.status.code == StatusCode::NoData);
    CHECK(br.status.token() == "NODATA:invalid-spec");

    bad = SyntheticSpec{};
    bad.noise = -1.0;
    br = make_synthetic_fixture(bad);
    CHECK(br.status.code == StatusCode::Rejected);
    CHECK(br.status.token() == "RED:invalid-parameter");

    bad = SyntheticSpec{};
    bad.heads = 512;
    bad.tokens = 2048;
    bad.queries = 16;
    bad.dim = 16;
    br = make_synthetic_fixture(bad);
    CHECK(br.status.code == StatusCode::NoData);
    CHECK(br.status.token() == "NODATA:fixture-too-large");
}

void test_needle_proxy() {
    SyntheticSpec spec;
    spec.pattern = KvPattern::NeedleInHaystack;
    spec.heads = 2;
    spec.tokens = 10;
    spec.queries = 2;
    spec.dim = 8;
    spec.needles = 2;
    spec.seed = 777ull;
    FixtureResult fr = make_synthetic_fixture(spec);
    CHECK(fr.status.ok());
    CHECK(fr.fixture.needles.size() == 4);

    CodecRegistry reg = make_baseline_registry();
    EvalReport rep = evaluate_fixture(fr.fixture, reg);
    CHECK(rep.status.ok());
    const CodecEvalRow * none = find_row(rep, "none");
    CHECK(none != nullptr);
    if (none != nullptr) {
        CHECK(none->status.ok());
        CHECK(none->metrics.needle.defined);
        CHECK(none->metrics.needle.total == 4);
        CHECK(none->metrics.needle.hits == 4);
        CHECK(near(none->metrics.needle.recall, 1.0, 1e-12));
        CHECK(near(none->metrics.needle.mean_mass_ratio, 1.0, 1e-9));
    }

    // Hand needle probe: ref picks token 0; rec picks token 1.
    KvTensor q;
    q.heads = 1;
    q.tokens = 1;
    q.dim = 1;
    q.data = {1.0f};
    KvTensor kref;
    kref.heads = 1;
    kref.tokens = 2;
    kref.dim = 1;
    kref.data = {1.0f, 0.0f};
    KvTensor krec;
    krec.heads = 1;
    krec.tokens = 2;
    krec.dim = 1;
    krec.data = {0.0f, 1.0f};
    std::vector<NeedleProbe> probes;
    probes.push_back(NeedleProbe{0, 0, 0, 1});
    NeedleQuality nq;
    Status st = compute_needle_quality(q, kref, krec, probes, nq);
    CHECK(st.ok());
    CHECK(nq.defined);
    CHECK(nq.total == 1);
    CHECK(nq.hits == 0);
    CHECK(near(nq.recall, 0.0, 1e-12));
    st = compute_needle_quality(q, kref, kref, probes, nq);
    CHECK(st.ok());
    CHECK(nq.hits == 1);
    CHECK(near(nq.recall, 1.0, 1e-12));
    CHECK(near(nq.mean_mass_ratio, 1.0, 1e-12));

    std::vector<NeedleProbe> empty;
    st = compute_needle_quality(q, kref, kref, empty, nq);
    CHECK(st.ok());
    CHECK(!nq.defined);
    CHECK(nq.status.code == StatusCode::NoData);
    CHECK(nq.status.token() == "NODATA:no-needle-probes");

    probes[0].token = 5;
    st = compute_needle_quality(q, kref, kref, probes, nq);
    CHECK(st.code == StatusCode::Rejected);
    CHECK(st.token() == "RED:needle-probe-out-of-range");
}

void test_invalid_guards_and_bad_codecs() {
    SyntheticSpec spec;
    spec.heads = 1;
    spec.tokens = 8;
    spec.queries = 2;
    spec.dim = 8;
    spec.seed = 555ull;
    FixtureResult fr = make_synthetic_fixture(spec);
    CHECK(fr.status.ok());
    CodecRegistry reg = make_baseline_registry();

    EvalRequest req;
    req.keys = fr.fixture.keys;
    req.queries = fr.fixture.queries;

    EvalRequest r1 = req;
    r1.keys = KvTensor{};
    EvalReport rep = evaluate_kv_compression(r1, reg);
    CHECK(rep.status.code == StatusCode::NoData);
    CHECK(starts_with(rep.status.token(), "NODATA:empty-tensor"));

    EvalRequest r2 = req;
    r2.keys.data.resize(r2.keys.data.size() + 1);
    rep = evaluate_kv_compression(r2, reg);
    CHECK(rep.status.code == StatusCode::Rejected);
    CHECK(starts_with(rep.status.token(), "RED:shape-mismatch"));

    EvalRequest r3 = req;
    r3.keys.data[0] = std::numeric_limits<float>::infinity();
    rep = evaluate_kv_compression(r3, reg);
    CHECK(rep.status.code == StatusCode::Rejected);
    CHECK(starts_with(rep.status.token(), "RED:nonfinite-input:keys"));

    EvalRequest r4 = req;
    r4.queries.heads = 2;
    r4.queries.data.resize(r4.queries.elements());
    rep = evaluate_kv_compression(r4, reg);
    CHECK(rep.status.code == StatusCode::Rejected);
    CHECK(rep.status.token() == "RED:shape-mismatch:queries-vs-keys");

    EvalRequest r5 = req;
    r5.config.top_k = 0;
    rep = evaluate_kv_compression(r5, reg);
    CHECK(rep.status.code == StatusCode::Rejected);
    CHECK(rep.status.token() == "RED:invalid-topk");

    EvalRequest r6 = req;
    r6.config.top_k = 9;
    rep = evaluate_kv_compression(r6, reg);
    CHECK(rep.status.code == StatusCode::Rejected);
    CHECK(rep.status.token() == "RED:invalid-topk");

    EvalRequest r7 = req;
    r7.fixture_label = "SYNTHETIC";
    r7.config.control_id = "missing_control";
    rep = evaluate_kv_compression(r7, reg);
    CHECK(rep.status.code == StatusCode::NoData);
    CHECK(rep.status.token() == "NODATA:missing-control");

    // Registry validation.
    CodecRegistry tiny;
    CHECK(tiny.add(make_none_entry()).ok());
    CHECK(tiny.add(make_none_entry()).code == StatusCode::Rejected);
    CHECK(tiny.add(make_none_entry()).token() == "RED:duplicate-codec");
    CodecEntry empty_id = make_none_entry();
    empty_id.id.clear();
    CHECK(tiny.add(empty_id).token() == "RED:invalid-codec");
    CodecEntry no_fn = make_none_entry();
    no_fn.id = "nofn";
    no_fn.callback = CodecCallback();
    CHECK(tiny.add(no_fn).token() == "RED:invalid-codec");

    CodecRegistry no_control;
    CodecEntry only_fp16;
    only_fp16.id = "fp16";
    only_fp16.family = "fp16";
    only_fp16.callback = [](const KvTensor & k) { return codec_fp16(k); };
    CHECK(no_control.add(only_fp16).ok());
    rep = evaluate_kv_compression(req, no_control);
    CHECK(rep.status.code == StatusCode::NoData);
    CHECK(rep.status.token() == "NODATA:missing-control");

    // Bad codec callbacks fail closed per row and overall.
    auto registry_with = [&](const std::string & id, CodecCallback cb) {
        CodecRegistry r;
        (void)r.add(make_none_entry());
        CodecEntry e;
        e.id = id;
        e.family = "bad";
        e.callback = std::move(cb);
        (void)r.add(e);
        return r;
    };

    CodecRegistry r_shape = registry_with("bad_shape", [](const KvTensor & k) {
        CodecResult r;
        r.reconstruction = k;
        r.reconstruction.dim += 1;
        r.encoded_bytes = 10;
        return r;
    });
    rep = evaluate_kv_compression(req, r_shape);
    CHECK(rep.status.code == StatusCode::Rejected);
    CHECK(starts_with(rep.status.token(), "RED:codec:bad_shape:shape-mismatch"));
    if (const CodecEvalRow * row = find_row(rep, "bad_shape")) {
        CHECK(row->status.token() == "RED:shape-mismatch:codec-output");
        CHECK(near(row->metrics.tensor.relative_frobenius, 0.0, 0.0));
        CHECK(near(row->metrics.compression_ratio, 0.0, 0.0));
    }

    CodecRegistry r_nan = registry_with("bad_nan", [](const KvTensor & k) {
        CodecResult r;
        r.reconstruction = k;
        r.reconstruction.data[0] = std::numeric_limits<float>::quiet_NaN();
        r.encoded_bytes = 10;
        return r;
    });
    rep = evaluate_kv_compression(req, r_nan);
    CHECK(rep.status.code == StatusCode::Rejected);
    CHECK(starts_with(rep.status.token(), "RED:codec:bad_nan:codec-nonfinite"));

    CodecRegistry r_zero = registry_with("zero_bytes", [](const KvTensor & k) {
        CodecResult r;
        r.reconstruction = k;
        r.encoded_bytes = 0;
        return r;
    });
    rep = evaluate_kv_compression(req, r_zero);
    CHECK(rep.status.code == StatusCode::Rejected);
    CHECK(starts_with(rep.status.token(), "RED:codec:zero_bytes:codec-bytes-zero"));

    CodecRegistry r_nodata = registry_with("nodata_codec", [](const KvTensor &) {
        CodecResult r;
        r.status = make_nodata("unsupported");
        return r;
    });
    rep = evaluate_kv_compression(req, r_nodata);
    CHECK(rep.status.code == StatusCode::NoData);
    CHECK(starts_with(rep.status.token(), "NODATA:codec:nodata_codec:unsupported"));

    CodecRegistry r_throw = registry_with("throws", [](const KvTensor &) -> CodecResult {
        throw std::runtime_error("boom");
    });
    rep = evaluate_kv_compression(req, r_throw);
    CHECK(rep.status.code == StatusCode::Rejected);
    CHECK(starts_with(rep.status.token(), "RED:codec:throws:codec-exception"));

    // Codec direct invalid argument guards.
    CHECK(codec_naive_quant(req.keys, 3).status.token() == "RED:invalid-bits");
    CHECK(codec_rotate_quant(req.keys, 16).status.token() == "RED:invalid-bits");
    CHECK(codec_mps_truncation(req.keys, 0).status.token() == "RED:invalid-rank");
}

void test_baseline_ordering_and_report() {
    SyntheticSpec spec;
    spec.pattern = KvPattern::Outlier;
    spec.heads = 2;
    spec.tokens = 32;
    spec.queries = 4;
    spec.dim = 16;
    spec.seed = 20261222ull;
    FixtureResult fr = make_synthetic_fixture(spec);
    CHECK(fr.status.ok());
    CodecRegistry reg = make_baseline_registry();
    CHECK(reg.size() == 8);
    EvalConfig cfg;
    cfg.top_k = 4;
    EvalReport rep = evaluate_fixture(fr.fixture, reg, cfg);
    CHECK_MSG(rep.status.ok(), rep.status.token());
    CHECK(rep.execution_class == "classical-cpu-deterministic");
    CHECK(rep.fixture_label == "SYNTHETIC");
    CHECK(rep.control_defined);
    CHECK(rep.control_matched);
    CHECK(rep.rows.size() == 8);
    CHECK(!rep.receipt_json.empty());
    CHECK(rep.receipt_sha256.size() == 64);
    CHECK(verify_report_seal(rep));

    const CodecEvalRow * none = find_row(rep, "none");
    const CodecEvalRow * fp16 = find_row(rep, "fp16");
    const CodecEvalRow * n8 = find_row(rep, "naive_int8");
    const CodecEvalRow * n4 = find_row(rep, "naive_int4");
    const CodecEvalRow * r8 = find_row(rep, "rotate_int8");
    const CodecEvalRow * r4 = find_row(rep, "rotate_int4");
    CHECK(none && fp16 && n8 && n4 && r8 && r4);
    if (none && fp16 && n8 && n4 && r8 && r4) {
        CHECK(none->is_control);
        CHECK(none->status.ok());
        CHECK(none->metrics.tensor.defined);
        CHECK(near(none->metrics.tensor.relative_frobenius, 0.0, 1e-12));
        CHECK(near(none->metrics.tensor.mae, 0.0, 1e-12));
        CHECK(near(none->metrics.tensor.cosine_similarity, 1.0, 1e-12));
        CHECK(near(none->metrics.compression_ratio, 1.0, 1e-12));
        CHECK(none->metrics.encoded_bytes == none->metrics.raw_bytes);
        CHECK(near(none->metrics.attention.softmax_kl, 0.0, 1e-12));
        CHECK(near(none->metrics.attention.softmax_js, 0.0, 1e-12));
        CHECK(near(none->metrics.attention.topk_overlap, 1.0, 1e-12));
        CHECK(near(none->metrics.attention.topk_retention, 1.0, 1e-12));
        CHECK(none->metrics.attention.logit_max_abs <= 1e-12);

        CHECK(fp16->status.ok());
        CHECK(near(fp16->metrics.compression_ratio, 2.0, 1e-12));
        CHECK(fp16->metrics.tensor.relative_frobenius > 0.0);
        CHECK(fp16->metrics.tensor.relative_frobenius < 1.0e-2);
        CHECK(fp16->metrics.tensor.relative_frobenius >
              none->metrics.tensor.relative_frobenius);

        CHECK(n8->status.ok());
        CHECK(n4->status.ok());
        CHECK(n8->metrics.compression_ratio > 2.0);
        CHECK(n8->metrics.compression_ratio < 4.0);
        CHECK(n4->metrics.compression_ratio > n8->metrics.compression_ratio);
        CHECK(n4->metrics.compression_ratio < 8.0);
        // Known ordering on the synthetic outlier fixture.
        CHECK_MSG(fp16->metrics.tensor.relative_frobenius <
                          n8->metrics.tensor.relative_frobenius,
                  "fp16=" + std::to_string(fp16->metrics.tensor.relative_frobenius) +
                          " n8=" + std::to_string(n8->metrics.tensor.relative_frobenius));
        CHECK_MSG(n8->metrics.tensor.relative_frobenius <
                          n4->metrics.tensor.relative_frobenius,
                  "n8=" + std::to_string(n8->metrics.tensor.relative_frobenius) +
                          " n4=" + std::to_string(n4->metrics.tensor.relative_frobenius));
        CHECK_MSG(r8->metrics.tensor.relative_frobenius <
                          n8->metrics.tensor.relative_frobenius,
                  "r8=" + std::to_string(r8->metrics.tensor.relative_frobenius) +
                          " n8=" + std::to_string(n8->metrics.tensor.relative_frobenius));
        CHECK_MSG(r4->metrics.tensor.relative_frobenius <
                          n4->metrics.tensor.relative_frobenius,
                  "r4=" + std::to_string(r4->metrics.tensor.relative_frobenius) +
                          " n4=" + std::to_string(n4->metrics.tensor.relative_frobenius));
        CHECK(n8->metrics.attention.logit_mae > 0.0);
        CHECK(r8->metrics.attention.logit_mae > 0.0);
        CHECK(n8->metrics.tensor.cosine_similarity < 1.0);
        CHECK(n8->metrics.needle.status.code == StatusCode::NoData);
        CHECK(n8->metrics.needle.status.token() == "NODATA:no-needle-probes");
        CHECK(n8->metrics_sha256 == metrics_sha256(n8->metrics));
    }

    CHECK(has_string(rep.pareto.frontier_ids, "none"));
    for (const ParetoRankEntry & e : rep.pareto.ranking) {
        const CodecEvalRow * row = find_row(rep, e.id);
        if (row != nullptr && row->status.ok()) {
            CHECK(e.on_frontier == (e.dominated_by == 0));
            if (e.id == "none") {
                CHECK(e.error_rank == 1);
                CHECK(e.pareto_rank == 1);
            }
        }
    }
    for (const DominanceRelation & d : rep.pareto.dominance) {
        const CodecEvalRow * a = find_row(rep, d.dominator);
        const CodecEvalRow * b = find_row(rep, d.dominated);
        CHECK(a && b);
        if (a && b) {
            CHECK(a->metrics.tensor.relative_frobenius <=
                  b->metrics.tensor.relative_frobenius);
            CHECK(a->metrics.compression_ratio >= b->metrics.compression_ratio);
        }
    }

    // Low-rank synthetic fixture: MPS rank-2 truncation should be accurate.
    SyntheticSpec lr_spec;
    lr_spec.pattern = KvPattern::LowRank;
    lr_spec.heads = 1;
    lr_spec.tokens = 24;
    lr_spec.queries = 3;
    lr_spec.dim = 12;
    lr_spec.low_rank = 2;
    lr_spec.noise = 0.01;
    lr_spec.seed = 4242ull;
    FixtureResult lr = make_synthetic_fixture(lr_spec);
    CHECK(lr.status.ok());
    EvalReport lr_rep = evaluate_fixture(lr.fixture, reg);
    CHECK_MSG(lr_rep.status.ok(), lr_rep.status.token());
    const CodecEvalRow * mps = find_row(lr_rep, "mps_rank2");
    const CodecEvalRow * mps4 = find_row(lr_rep, "mps_rank4");
    CHECK(mps && mps4);
    if (mps && mps4) {
        CHECK(mps->status.ok());
        CHECK(mps->metrics.compression_ratio > 1.0);
        CHECK_MSG(mps->metrics.tensor.relative_frobenius < 0.05,
                  "mps=" + std::to_string(mps->metrics.tensor.relative_frobenius));
        CHECK(mps4->status.ok());
        CHECK(mps4->metrics.tensor.relative_frobenius <=
              mps->metrics.tensor.relative_frobenius + 1e-9);
    }

    // Determinism and tamper detection.
    EvalReport rep2 = evaluate_fixture(fr.fixture, reg, cfg);
    CHECK(rep2.status.ok());
    CHECK(rep2.receipt_sha256 == rep.receipt_sha256);
    CHECK(rep2.receipt_json == rep.receipt_json);
    CHECK(verify_report_seal(rep2));

    EvalReport tampered_metric = rep;
    tampered_metric.rows[0].metrics.tensor.relative_frobenius += 0.25;
    CHECK(!verify_report_seal(tampered_metric));
    EvalReport tampered_sha = rep;
    tampered_sha.receipt_sha256[0] =
            tampered_sha.receipt_sha256[0] == 'a' ? 'b' : 'a';
    CHECK(!verify_report_seal(tampered_sha));
    EvalReport tampered_json = rep;
    tampered_json.receipt_json += " ";
    CHECK(!verify_report_seal(tampered_json));
    EvalReport tampered_row_sha = rep;
    tampered_row_sha.rows[0].metrics_sha256[0] =
            tampered_row_sha.rows[0].metrics_sha256[0] == 'a' ? 'b' : 'a';
    CHECK(!verify_report_seal(tampered_row_sha));
    EvalReport no_seal = rep;
    no_seal.receipt_sha256.clear();
    CHECK(!verify_report_seal(no_seal));
}

void test_snapshot_io_and_bounds() {
    SyntheticSpec spec;
    spec.heads = 2;
    spec.tokens = 8;
    spec.queries = 2;
    spec.dim = 4;
    spec.seed = 8181ull;
    FixtureResult fr = make_synthetic_fixture(spec);
    CHECK(fr.status.ok());

    Status ser_st;
    std::vector<uint8_t> bytes =
            serialize_kv_snapshot(fr.fixture.keys, fr.fixture.queries, &ser_st);
    CHECK(ser_st.ok());
    CHECK(!bytes.empty());
    CHECK(bytes.size() >= kSnapshotHeaderBytes);

    SnapshotResult parsed =
            parse_kv_snapshot(bytes.data(), bytes.size(), {},
                              "unit-memory");
    CHECK_MSG(parsed.status.ok(), parsed.status.token());
    CHECK(parsed.snapshot.keys.data == fr.fixture.keys.data);
    CHECK(parsed.snapshot.queries.data == fr.fixture.queries.data);
    CHECK(parsed.snapshot.keys.heads == 2);
    CHECK(parsed.snapshot.keys.tokens == 8);
    CHECK(parsed.snapshot.keys.dim == 4);
    CHECK(parsed.snapshot.queries.tokens == 2);
    CHECK(parsed.snapshot.source == "unit-memory");
    CHECK(parsed.snapshot.file_bytes == bytes.size());
    CHECK(parsed.snapshot.snapshot_sha256 ==
          sha256_hex(reinterpret_cast<const char *>(bytes.data()), bytes.size()));

    // File + env loaders.
    const std::string dir = "/tmp/opencode/r188";
    (void)::mkdir("/tmp/opencode", 0755);
    (void)::mkdir("/tmp/opencode/r188", 0755);
    const std::string path = dir + "/test_snapshot.kvqn";
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        CHECK(out.is_open());
        out.write(reinterpret_cast<const char *>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        CHECK(out.good());
    }
    SnapshotResult file_res = load_kv_snapshot_file(path);
    CHECK_MSG(file_res.status.ok(), file_res.status.token());
    CHECK(file_res.snapshot.source == path);
    CHECK(file_res.snapshot.file_bytes == bytes.size());
    CHECK(file_res.snapshot.keys.data == fr.fixture.keys.data);

    ::setenv("KVQE_R188_TEST_SNAPSHOT", path.c_str(), 1);
    SnapshotResult env_res = load_kv_snapshot_from_env("KVQE_R188_TEST_SNAPSHOT");
    CHECK_MSG(env_res.status.ok(), env_res.status.token());
    CHECK(starts_with(env_res.snapshot.source, "env:KVQE_R188_TEST_SNAPSHOT:"));
    CHECK(env_res.snapshot.keys.data == fr.fixture.keys.data);
    ::unsetenv("KVQE_R188_TEST_SNAPSHOT");
    SnapshotResult env_missing = load_kv_snapshot_from_env("KVQE_R188_TEST_SNAPSHOT");
    CHECK(env_missing.status.code == StatusCode::NoData);
    CHECK(env_missing.status.token() == "NODATA:env-missing");

    SnapshotResult missing = load_kv_snapshot_file(dir + "/no_such_file.kvqn");
    CHECK(missing.status.code == StatusCode::NoData);
    CHECK(missing.status.token() == "NODATA:file-missing");
    SnapshotResult empty_env = load_kv_snapshot_from_env("");
    CHECK(empty_env.status.token() == "NODATA:env-missing");

    EvalConfig cfg;
    cfg.top_k = 2;
    EvalRequest sreq;
    sreq.keys = env_res.snapshot.keys;
    sreq.queries = env_res.snapshot.queries;
    sreq.fixture_label = "SYNTHETIC";
    sreq.config = cfg;
    CodecRegistry reg = make_baseline_registry();
    EvalReport snapped = evaluate_kv_compression(sreq, reg);
    CHECK_MSG(snapped.status.ok(), snapped.status.token());
    CHECK(snapped.control_matched);
    CHECK(verify_report_seal(snapped));

    // Malformed / guard cases.
    SnapshotLoadLimits tiny_elem;
    tiny_elem.max_elements = 8;
    SnapshotResult too_many =
            parse_kv_snapshot(bytes.data(), bytes.size(), tiny_elem);
    CHECK(too_many.status.code == StatusCode::NoData);
    CHECK(too_many.status.token() == "NODATA:snapshot-too-large");

    SnapshotLoadLimits tiny_file;
    tiny_file.max_file_bytes = 16;
    SnapshotResult file_too_small =
            parse_kv_snapshot(bytes.data(), bytes.size(), tiny_file);
    CHECK(file_too_small.status.token() == "NODATA:snapshot-too-large");
    SnapshotResult file_limit = load_kv_snapshot_file(path, tiny_file);
    CHECK(file_limit.status.token() == "NODATA:file-too-large");

    std::vector<uint8_t> bad_magic = bytes;
    bad_magic[0] = 'X';
    SnapshotResult r = parse_kv_snapshot(bad_magic.data(), bad_magic.size());
    CHECK(r.status.code == StatusCode::NoData);
    CHECK(r.status.token() == "NODATA:malformed-snapshot");

    SnapshotResult truncated = parse_kv_snapshot(bytes.data(), bytes.size() - 4);
    CHECK(truncated.status.code == StatusCode::NoData);
    CHECK(truncated.status.token() == "NODATA:truncated-snapshot");

    std::vector<uint8_t> extra = bytes;
    extra.push_back(0u);
    SnapshotResult extra_res = parse_kv_snapshot(extra.data(), extra.size());
    CHECK(extra_res.status.token() == "NODATA:malformed-snapshot");

    std::vector<uint8_t> tampered = bytes;
    tampered[kSnapshotHeaderBytes] ^= 0x01u;
    SnapshotResult tamper_res =
            parse_kv_snapshot(tampered.data(), tampered.size());
    CHECK(tamper_res.status.code == StatusCode::Rejected);
    CHECK(tamper_res.status.token() == "RED:tamper-snapshot-checksum");

    // Zero dims -> RED shape mismatch.
    std::vector<uint8_t> zero_dims = bytes;
    zero_dims[12] = zero_dims[13] = zero_dims[14] = zero_dims[15] = 0;
    SnapshotResult zero_res = parse_kv_snapshot(zero_dims.data(), zero_dims.size());
    CHECK(zero_res.status.code == StatusCode::Rejected);
    CHECK(zero_res.status.token() == "RED:shape-mismatch:snapshot-dims");

    // Nonfinite payload with a recomputed valid checksum -> RED nonfinite.
    std::vector<uint8_t> nan_bytes = bytes;
    const uint32_t nan_bits = 0x7fc00000u;
    nan_bytes[kSnapshotHeaderBytes + 0] = static_cast<uint8_t>(nan_bits & 0xffu);
    nan_bytes[kSnapshotHeaderBytes + 1] = static_cast<uint8_t>((nan_bits >> 8) & 0xffu);
    nan_bytes[kSnapshotHeaderBytes + 2] = static_cast<uint8_t>((nan_bits >> 16) & 0xffu);
    nan_bytes[kSnapshotHeaderBytes + 3] = static_cast<uint8_t>((nan_bits >> 24) & 0xffu);
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < 32; ++i) {
        h ^= static_cast<uint64_t>(nan_bytes[i]);
        h *= 1099511628211ULL;
    }
    for (size_t i = kSnapshotHeaderBytes; i < nan_bytes.size(); ++i) {
        h ^= static_cast<uint64_t>(nan_bytes[i]);
        h *= 1099511628211ULL;
    }
    for (int i = 0; i < 8; ++i) {
        nan_bytes[32 + i] = static_cast<uint8_t>((h >> (8 * i)) & 0xffu);
    }
    SnapshotResult nan_res =
            parse_kv_snapshot(nan_bytes.data(), nan_bytes.size());
    CHECK(nan_res.status.code == StatusCode::Rejected);
    CHECK(nan_res.status.token() == "RED:nonfinite-input:snapshot");

    // Writer rejects nonfinite inputs.
    KvTensor bad_keys = fr.fixture.keys;
    bad_keys.data[0] = std::numeric_limits<float>::quiet_NaN();
    Status bad_ser;
    std::vector<uint8_t> none =
            serialize_kv_snapshot(bad_keys, fr.fixture.queries, &bad_ser);
    CHECK(none.empty());
    CHECK(bad_ser.code == StatusCode::Rejected);
    CHECK(starts_with(bad_ser.token(), "RED:nonfinite-input"));

    // Empty file through file loader.
    const std::string empty_path = dir + "/empty.kvqn";
    {
        std::ofstream out(empty_path, std::ios::binary | std::ios::trunc);
        CHECK(out.is_open());
    }
    SnapshotResult empty_file = load_kv_snapshot_file(empty_path);
    CHECK(empty_file.status.code == StatusCode::NoData);
    CHECK(empty_file.status.token() == "NODATA:malformed-snapshot");

    (void)std::remove(path.c_str());
    (void)std::remove(empty_path.c_str());
}

} // namespace

int main() {
    test_status_and_sha();
    test_tensor_quality_hand();
    test_attention_quality_hand();
    test_pareto_hand();
    test_generators();
    test_needle_proxy();
    test_invalid_guards_and_bad_codecs();
    test_baseline_ordering_and_report();
    test_snapshot_io_and_bounds();

    std::printf("test_kv_quality_eval (R188): %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
