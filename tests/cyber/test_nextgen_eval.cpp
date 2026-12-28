// Standalone C++17 unit test for cyber_llama::nextgen_eval (R133).
// Zero external test framework dependencies.
//
// SYNTHETIC FIXTURE LABELS ONLY: every observation, category, item digest and
// outcome below is generated deterministically from strings/indices. This is
// NOT a live model evaluation, NOT a benchmark, and NOT evidence of production
// LLM accuracy. Classical scalar CPU prototype only.

#include "cyber_llama/nextgen_eval.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n",
                         file, line, expr, msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::nextgen_eval;

bool near(double a, double b, double eps = 1.0e-9) {
    return std::fabs(a - b) <= eps;
}

bool has_token(const std::vector<std::string> & toks, const std::string & t) {
    return std::find(toks.begin(), toks.end(), t) != toks.end();
}

std::string content_digest(const std::string & item_id) {
    return sha256_hex("synthetic-content:" + item_id);
}

std::string item_id(size_t i) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "item-%02zu", i);
    return std::string(buf);
}

HeldOutManifest make_manifest(size_t n, const std::string & split = "heldout") {
    HeldOutManifest m;
    m.manifest_id = "synthetic-manifest-r133";
    for (size_t i = 0; i < n; ++i) {
        ManifestEntry e;
        e.item_id = item_id(i);
        e.split = split;
        e.contaminated = false;
        e.item_sha256 = content_digest(e.item_id);
        m.entries.push_back(e);
    }
    m.manifest_sha256 = manifest_seal_sha256(m);
    return m;
}

Preregistration valid_prereg() {
    Preregistration p;
    p.protocol_id = "r133-synthetic-protocol";
    p.prereg_sha256 = sha256_hex("r133-synthetic-preregistration");
    p.primary_metric = "binary_accuracy";
    p.alpha = 0.05;
    p.equivalence_margin = 0.10;
    p.min_pairs = 10;
    p.target_power = 0.80;
    p.bootstrap_resamples = 400;
    p.bootstrap_seed = 0x123456789abcdef0ULL;
    p.planned_p01 = 0.20;
    p.planned_p10 = 0.05;
    p.planned_continuous_delta = 0.20;
    p.planned_continuous_sd = 0.50;
    return p;
}

void add_obs(EvalRequest & req, const std::string & item, Arm arm,
             OutcomeKind kind, bool correct, const std::string & category,
             double value) {
    PairedObservation o;
    o.task_id = "task-synth";
    o.model_id = "model-synth";
    o.feature_id = "feature-synth";
    o.item_id = item;
    o.arm = arm;
    o.kind = kind;
    o.correct = correct;
    o.category = category;
    o.value = value;
    o.item_sha256 = content_digest(item);
    req.observations.push_back(o);
}

EvalRequest make_binary_request() {
    EvalRequest req;
    req.prereg = valid_prereg();
    req.separation.producer_id = "synthetic-producer";
    req.separation.judge_id = "synthetic-independent-judge";
    req.manifest = make_manifest(20u);
    for (size_t i = 0; i < 20u; ++i) {
        bool ctrl = false;
        bool trt = false;
        if (i < 6u) {
            ctrl = false;
            trt = true; // 6 gains
        } else if (i == 6u) {
            ctrl = true;
            trt = false; // 1 loss
        } else if (i < 15u) {
            ctrl = true;
            trt = true; // 8 both success
        } else {
            ctrl = false;
            trt = false; // 5 both failure
        }
        add_obs(req, item_id(i), Arm::Control, OutcomeKind::Binary, ctrl, "", 0.0);
        add_obs(req, item_id(i), Arm::Treatment, OutcomeKind::Binary, trt, "", 0.0);
    }
    return req;
}

void test_sha256_and_manifest_seal() {
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    HeldOutManifest m = make_manifest(3u);
    std::string seal = manifest_seal_sha256(m);
    CHECK(seal.size() == 64u);
    CHECK(seal == m.manifest_sha256);
    CHECK(manifest_seal_sha256(m) == seal);
}

void test_mcnemar_exact() {
    CHECK(near(mcnemar_exact_two_sided(7u, 3u), 0.34375, 1e-12));
    CHECK(near(mcnemar_exact_one_sided_greater(7u, 3u), 0.171875, 1e-12));
    CHECK(near(mcnemar_exact_one_sided_less(7u, 3u), 0.9453125, 1e-12));
    CHECK(near(mcnemar_exact_two_sided(9u, 3u), 0.14599609375, 1e-12));
    CHECK(near(mcnemar_exact_one_sided_greater(9u, 3u), 0.072998046875, 1e-12));
    CHECK(near(mcnemar_exact_two_sided(6u, 1u), 0.125, 1e-12));
    CHECK(near(mcnemar_exact_one_sided_greater(6u, 1u), 0.0625, 1e-12));
    CHECK(near(mcnemar_exact_two_sided(7u, 3u), mcnemar_exact_two_sided(3u, 7u), 1e-12));
    CHECK(near(mcnemar_exact_two_sided(0u, 0u), 1.0, 1e-12));
    CHECK(near(mcnemar_exact_one_sided_greater(0u, 0u), 1.0, 1e-12));
    CHECK(near(mcnemar_exact_one_sided_less(0u, 0u), 1.0, 1e-12));
    // p-values stay in [0,1].
    for (uint64_t g = 0; g <= 20u; g += 5u) {
        double p = mcnemar_exact_two_sided(g, 20u - g);
        CHECK(p >= 0.0 && p <= 1.0);
    }
}

void test_intervals() {
    IntervalResult w = wilson_interval(50u, 100u, 0.05);
    CHECK(w.defined);
    CHECK(near(w.point, 0.5, 1e-12));
    CHECK(near(w.lower, 0.4038315303659956, 1e-9));
    CHECK(near(w.upper, 0.5961684696340044, 1e-9));

    IntervalResult w0 = wilson_interval(0u, 10u, 0.05);
    CHECK(w0.defined);
    CHECK(near(w0.lower, 0.0, 1e-12));
    CHECK(near(w0.upper, 0.2775327998628892, 1e-9));

    IntervalResult wn = wilson_interval(0u, 0u, 0.05);
    CHECK(!wn.defined);
    CHECK(wn.nodata == "NODATA:empty-sample");

    IntervalResult wbad = wilson_interval(1u, 10u, 0.0);
    CHECK(!wbad.defined);
    CHECK(wbad.nodata == "NODATA:invalid-alpha");

    IntervalResult cp0 = clopper_pearson_interval(0u, 10u, 0.05);
    CHECK(cp0.defined);
    CHECK(near(cp0.lower, 0.0, 1e-12));
    CHECK(near(cp0.upper, 0.308497, 1e-5));

    IntervalResult cp10 = clopper_pearson_interval(10u, 10u, 0.05);
    CHECK(cp10.defined);
    CHECK(near(cp10.lower, 0.691503, 1e-5));
    CHECK(near(cp10.upper, 1.0, 1e-12));

    IntervalResult cp5 = clopper_pearson_interval(5u, 10u, 0.05);
    CHECK(cp5.defined);
    CHECK(near(cp5.lower, 0.187086, 1e-5));
    CHECK(near(cp5.upper, 0.812914, 1e-5));
    CHECK(cp5.lower <= cp5.point && cp5.point <= cp5.upper);

    IntervalResult cpn = clopper_pearson_interval(0u, 0u, 0.05);
    CHECK(!cpn.defined);
    CHECK(cpn.nodata == "NODATA:empty-sample");
}

void test_bootstrap_determinism() {
    std::vector<double> diffs = {1.0, -1.0, 1.0, 1.0, 0.0, 0.0, -1.0, 1.0};
    BootstrapResult a = paired_bootstrap_ci(diffs, 0xabcdef01ULL, 600u, 0.05);
    BootstrapResult b = paired_bootstrap_ci(diffs, 0xabcdef01ULL, 600u, 0.05);
    BootstrapResult c = paired_bootstrap_ci(diffs, 0xabcdef02ULL, 600u, 0.05);
    CHECK(a.defined && b.defined && c.defined);
    CHECK(a.point == b.point && a.lower == b.lower && a.upper == b.upper);
    CHECK(near(a.point, 0.25, 1e-12));
    CHECK(a.lower <= a.upper);
    CHECK(a.lower >= -1.0 && a.upper <= 1.0);
    CHECK(a.seed == 0xabcdef01ULL && a.resamples == 600u && a.n == diffs.size());
    CHECK(c.point == a.point);
    CHECK(c.seed == 0xabcdef02ULL);

    std::vector<double> constant = {0.5, 0.5, 0.5, 0.5};
    BootstrapResult k = paired_bootstrap_ci(constant, 7u, 50u, 0.05);
    CHECK(k.defined);
    CHECK(near(k.lower, 0.5, 1e-12));
    CHECK(near(k.upper, 0.5, 1e-12));

    BootstrapResult e = paired_bootstrap_ci({}, 7u, 50u, 0.05);
    CHECK(!e.defined);
    CHECK(e.nodata == "NODATA:empty-sample");
    BootstrapResult z = paired_bootstrap_ci(diffs, 7u, 0u, 0.05);
    CHECK(!z.defined);
    CHECK(z.nodata == "NODATA:zero-resamples");
}

void test_power_and_t() {
    PowerResult m = required_sample_size_mcnemar(0.25, 0.05, 0.05, 0.80);
    CHECK(m.defined);
    CHECK(m.required_pairs == 57u);
    CHECK(m.assumed_delta == 0.20);
    CHECK(m.method == "mcnemar-normal-approx");

    PowerResult mn = required_sample_size_paired_means(0.5, 1.0, 0.05, 0.80);
    CHECK(mn.defined);
    CHECK(mn.required_pairs == 32u);

    PowerResult zero = required_sample_size_mcnemar(0.10, 0.10, 0.05, 0.80);
    CHECK(!zero.defined);
    CHECK(zero.nodata == "NODATA:zero-effect");
    PowerResult badsd = required_sample_size_paired_means(0.2, 0.0, 0.05, 0.80);
    CHECK(!badsd.defined);
    CHECK(badsd.nodata == "NODATA:invalid-power-assumptions");

    CHECK(near(student_t_cdf(0.0, 9.0), 0.5, 1e-12));
    CHECK(near(student_t_cdf(-2.262157, 9.0), 0.025, 1e-4));
    CHECK(near(student_t_cdf(2.262157, 9.0), 0.975, 1e-4));
}

void test_binary_receipt_and_determinism() {
    EvalRequest req = make_binary_request();
    EvalReceipt r = evaluate_paired(req);
    CHECK(r.status == EvalStatus::Ok);
    CHECK(r.status_token == "OBSERVED");
    CHECK(r.comparisons.size() == 1u);
    CHECK(verify_receipt(r));
    CHECK(r.receipt_sha256 == sha256_hex(r.canonical_json));
    CHECK(r.receipt_sha256.size() == 64u);
    CHECK(r.dataset_sha256.size() == 64u);
    CHECK(r.manifest_sha256 == manifest_seal_sha256(req.manifest));
    CHECK(r.execution_class == "classical-cpu-deterministic");
    if (r.comparisons.size() == 1u) {
        const ComparisonResult & c = r.comparisons[0];
        CHECK(c.status == EvalStatus::Ok);
        CHECK(c.status_token == "OBSERVED");
        CHECK(c.paired_count == 20u);
        CHECK(c.unpaired_control == 0u && c.unpaired_treatment == 0u);
        CHECK(c.n00 == 5u && c.n01 == 6u && c.n10 == 1u && c.n11 == 8u);
        CHECK(near(c.control_success_rate, 0.45, 1e-12));
        CHECK(near(c.treatment_success_rate, 0.70, 1e-12));
        CHECK(near(c.mcnemar.p_two_sided, 0.125, 1e-12));
        CHECK(near(c.mcnemar.p_one_sided_greater, 0.0625, 1e-12));
        CHECK(near(c.mcnemar.p_one_sided_less, 0.9921875, 1e-12));
        CHECK(c.control_wilson.defined && c.treatment_wilson.defined);
        CHECK(c.control_clopper_pearson.defined && c.treatment_clopper_pearson.defined);
        CHECK(c.bootstrap_ci.defined);
        CHECK(c.bootstrap_ci.seed == req.prereg.bootstrap_seed);
        CHECK(c.bootstrap_ci.resamples == req.prereg.bootstrap_resamples);
        CHECK(c.bootstrap_metric == "risk_difference");
        CHECK(c.effect.defined && c.effect.risk_difference_defined);
        CHECK(near(c.effect.risk_difference, 0.25, 1e-12));
        CHECK(c.effect.cohens_h_defined);
        CHECK(c.effect.matched_odds_ratio_defined);
        CHECK(near(c.effect.matched_odds_ratio, 6.5 / 1.5, 1e-12));
        CHECK(c.effect.odds_ratio_haldane_corrected);
        CHECK(c.tost.defined);
        CHECK(!c.tost.equivalent);
        CHECK(c.power.defined);
        CHECK(c.power.required_pairs > 0u);
    }
    CHECK(r.canonical_json.find("\"status_token\":\"OBSERVED\"") != std::string::npos);
    CHECK(r.canonical_json.find("\"receipt_sha256\"") == std::string::npos);

    // Same input -> byte-identical canonical JSON and SHA.
    EvalReceipt r2 = evaluate_paired(req);
    CHECK(r2.canonical_json == r.canonical_json);
    CHECK(r2.receipt_sha256 == r.receipt_sha256);
    CHECK(verify_receipt(r2));

    // Input observation ordering must not change the canonical receipt.
    EvalRequest reordered = req;
    std::reverse(reordered.observations.begin(), reordered.observations.end());
    EvalReceipt rr = evaluate_paired(reordered);
    CHECK(rr.receipt_sha256 == r.receipt_sha256);

    // Tamper detection: field mutation, canonical JSON mutation, SHA mutation.
    EvalReceipt t1 = r;
    t1.status_token = "OBSERVED-X";
    CHECK(!verify_receipt(t1));
    EvalReceipt t2 = r;
    t2.canonical_json.push_back(' ');
    CHECK(!verify_receipt(t2));
    EvalReceipt t3 = r;
    t3.receipt_sha256 = sha256_hex("wrong");
    CHECK(!verify_receipt(t3));
    EvalReceipt t4 = r;
    if (!t4.comparisons.empty()) {
        t4.comparisons[0].mcnemar.p_two_sided = 0.0001;
    }
    CHECK(!verify_receipt(t4));
}

void test_nodata_paths() {
    EvalRequest base = make_binary_request();

    EvalRequest missing_prereg = base;
    missing_prereg.prereg.protocol_id.clear();
    EvalReceipt r = evaluate_paired(missing_prereg);
    CHECK(r.status == EvalStatus::NoData);
    CHECK(r.status_token == "NODATA:missing-prereg");
    CHECK(has_token(r.nodata, "NODATA:missing-prereg"));
    CHECK(r.comparisons.empty());
    CHECK(verify_receipt(r));
    CHECK(r.status_token.rfind("NODATA:", 0) == 0);

    EvalRequest bad_prereg = base;
    bad_prereg.prereg.prereg_sha256 = "not-a-sha";
    EvalReceipt rb = evaluate_paired(bad_prereg);
    CHECK(rb.status == EvalStatus::NoData);
    CHECK(rb.status_token == "NODATA:invalid-prereg");
    CHECK(verify_receipt(rb));

    // Absent pair: drop treatment arm for one item.
    EvalRequest absent = base;
    for (size_t i = 0; i < absent.observations.size(); ++i) {
        if (absent.observations[i].item_id == item_id(19u) &&
            absent.observations[i].arm == Arm::Treatment) {
            absent.observations.erase(absent.observations.begin() + static_cast<long>(i));
            break;
        }
    }
    EvalReceipt ra = evaluate_paired(absent);
    CHECK(ra.status == EvalStatus::NoData);
    CHECK(ra.status_token == "NODATA:absent-pairs");
    CHECK(ra.comparisons.size() == 1u);
    if (ra.comparisons.size() == 1u) {
        CHECK(ra.comparisons[0].paired_count == 19u);
        CHECK(ra.comparisons[0].unpaired_control == 1u);
        CHECK(ra.comparisons[0].status_token == "NODATA:absent-pairs");
        CHECK(!ra.comparisons[0].mcnemar.defined);
    }
    CHECK(verify_receipt(ra));

    // Insufficient pairs: only 5 held-out items vs min_pairs=10.
    EvalRequest insufficient;
    insufficient.prereg = valid_prereg();
    insufficient.separation = base.separation;
    insufficient.manifest = make_manifest(5u);
    for (size_t i = 0; i < 5u; ++i) {
        add_obs(insufficient, item_id(i), Arm::Control, OutcomeKind::Binary,
                i < 2u, "", 0.0);
        add_obs(insufficient, item_id(i), Arm::Treatment, OutcomeKind::Binary,
                i < 3u, "", 0.0);
    }
    EvalReceipt ri = evaluate_paired(insufficient);
    CHECK(ri.status == EvalStatus::NoData);
    CHECK(ri.status_token == "NODATA:insufficient-pairs");
    CHECK(ri.comparisons.size() == 1u);
    if (ri.comparisons.size() == 1u) {
        CHECK(ri.comparisons[0].paired_count == 5u);
        CHECK(ri.comparisons[0].status_token == "NODATA:insufficient-pairs");
    }
    CHECK(verify_receipt(ri));

    // Missing manifest entry (manifest seal itself is valid).
    EvalRequest missing_entry = base;
    missing_entry.manifest.entries.pop_back();
    missing_entry.manifest.manifest_sha256 = manifest_seal_sha256(missing_entry.manifest);
    EvalReceipt rm = evaluate_paired(missing_entry);
    CHECK(rm.status == EvalStatus::NoData);
    CHECK(rm.status_token == "NODATA:missing-manifest-entry");
    CHECK(verify_receipt(rm));

    // Unsealed manifest.
    EvalRequest unsealed = base;
    unsealed.manifest.manifest_sha256.clear();
    EvalReceipt ru = evaluate_paired(unsealed);
    CHECK(ru.status == EvalStatus::NoData);
    CHECK(ru.status_token == "NODATA:manifest-unsealed");
    CHECK(verify_receipt(ru));
}

void test_rejected_paths() {
    EvalRequest base = make_binary_request();

    EvalRequest contam = base;
    contam.manifest.entries[0].contaminated = true;
    contam.manifest.manifest_sha256 = manifest_seal_sha256(contam.manifest);
    EvalReceipt rc = evaluate_paired(contam);
    CHECK(rc.status == EvalStatus::Rejected);
    CHECK(rc.status_token == "RED:contaminated-item");
    CHECK(has_token(rc.rejected, "RED:contaminated-item"));
    CHECK(rc.comparisons.empty());
    CHECK(verify_receipt(rc));

    EvalRequest leak = base;
    leak.manifest.entries[1].split = "train";
    leak.manifest.manifest_sha256 = manifest_seal_sha256(leak.manifest);
    EvalReceipt rl = evaluate_paired(leak);
    CHECK(rl.status == EvalStatus::Rejected);
    CHECK(rl.status_token == "RED:heldout-leakage");
    CHECK(verify_receipt(rl));

    EvalRequest tamper = base;
    tamper.manifest.manifest_sha256 = sha256_hex("tampered-manifest");
    EvalReceipt rt = evaluate_paired(tamper);
    CHECK(rt.status == EvalStatus::Rejected);
    CHECK(rt.status_token == "RED:manifest-tamper");
    CHECK(verify_receipt(rt));

    EvalRequest same = base;
    same.separation.judge_id = same.separation.producer_id;
    EvalReceipt rs = evaluate_paired(same);
    CHECK(rs.status == EvalStatus::Rejected);
    CHECK(rs.status_token == "RED:producer-equals-judge");
    CHECK(verify_receipt(rs));

    EvalRequest digest = base;
    digest.observations[0].item_sha256 = sha256_hex("wrong-content-digest");
    EvalReceipt rd = evaluate_paired(digest);
    CHECK(rd.status == EvalStatus::Rejected);
    CHECK(rd.status_token == "RED:item-digest-mismatch");
    CHECK(verify_receipt(rd));

    EvalRequest dup = base;
    dup.observations.push_back(dup.observations[0]);
    EvalReceipt rdup = evaluate_paired(dup);
    CHECK(rdup.status == EvalStatus::Rejected);
    CHECK(rdup.status_token == "RED:duplicate-observation");
    CHECK(verify_receipt(rdup));

    EvalRequest nonfinite = base;
    nonfinite.observations[0].kind = OutcomeKind::Continuous;
    nonfinite.observations[0].value = std::nan("");
    EvalReceipt rnf = evaluate_paired(nonfinite);
    CHECK(rnf.status == EvalStatus::Rejected);
    CHECK(rnf.status_token == "RED:nonfinite-value");
    CHECK(verify_receipt(rnf));
}

void test_categorical() {
    EvalRequest req;
    req.prereg = valid_prereg();
    req.prereg.min_pairs = 5u;
    req.separation.producer_id = "synthetic-producer";
    req.separation.judge_id = "synthetic-judge";
    req.manifest = make_manifest(10u);
    const char * control_labels[10] = {"A", "B", "A", "B", "A", "B", "A", "B", "A", "B"};
    const char * treatment_labels[10] = {"A", "B", "C", "B", "A", "B", "A", "A", "A", "B"};
    for (size_t i = 0; i < 10u; ++i) {
        add_obs(req, item_id(i), Arm::Control, OutcomeKind::Categorical, false,
                control_labels[i], 0.0);
        add_obs(req, item_id(i), Arm::Treatment, OutcomeKind::Categorical, false,
                treatment_labels[i], 0.0);
    }
    EvalReceipt r = evaluate_paired(req);
    CHECK(r.status == EvalStatus::Ok);
    CHECK(r.status_token == "OBSERVED");
    CHECK(r.comparisons.size() == 1u);
    if (r.comparisons.size() == 1u) {
        const ComparisonResult & c = r.comparisons[0];
        CHECK(c.kind == OutcomeKind::Categorical);
        CHECK(c.paired_count == 10u);
        CHECK(c.effect.defined && c.effect.categorical_defined);
        CHECK(near(c.effect.categorical_agreement, 0.8, 1e-12));
        CHECK(near(c.effect.categorical_change_rate, 0.2, 1e-12));
        CHECK(c.bootstrap_ci.defined);
        CHECK(c.bootstrap_metric == "categorical_disagreement_rate");
        CHECK(!c.mcnemar.defined);
        CHECK(c.category_counts.size() == 3u);
        if (c.category_counts.size() == 3u) {
            CHECK(c.category_counts[0].label == "A");
            CHECK(c.category_counts[0].control == 5u && c.category_counts[0].treatment == 5u);
            CHECK(c.category_counts[1].label == "B");
            CHECK(c.category_counts[1].control == 5u && c.category_counts[1].treatment == 4u);
            CHECK(c.category_counts[2].label == "C");
            CHECK(c.category_counts[2].control == 0u && c.category_counts[2].treatment == 1u);
        }
        CHECK(has_token(c.nodata, "NODATA:mcnemar-not-applicable-categorical"));
        CHECK(has_token(c.nodata, "NODATA:power-not-applicable-categorical"));
        CHECK(has_token(c.nodata, "NODATA:equivalence-not-applicable-categorical"));
    }
    CHECK(verify_receipt(r));
}

void test_continuous_tost() {
    EvalRequest req;
    req.prereg = valid_prereg();
    req.prereg.min_pairs = 5u;
    req.prereg.equivalence_margin = 0.50;
    req.separation.producer_id = "synthetic-producer";
    req.separation.judge_id = "synthetic-judge";
    req.manifest = make_manifest(12u);
    for (size_t i = 0; i < 12u; ++i) {
        double control = 0.1 * static_cast<double>(i);
        double diff = (i % 2u == 0u) ? 0.04 : 0.06;
        add_obs(req, item_id(i), Arm::Control, OutcomeKind::Continuous, false, "",
                control);
        add_obs(req, item_id(i), Arm::Treatment, OutcomeKind::Continuous, false, "",
                control + diff);
    }
    EvalReceipt r = evaluate_paired(req);
    CHECK(r.status == EvalStatus::Ok);
    CHECK(r.status_token == "OBSERVED");
    CHECK(r.comparisons.size() == 1u);
    if (r.comparisons.size() == 1u) {
        const ComparisonResult & c = r.comparisons[0];
        CHECK(c.kind == OutcomeKind::Continuous);
        CHECK(c.paired_count == 12u);
        CHECK(near(c.mean_difference, 0.05, 1e-12));
        CHECK(near(c.effect.mean_difference, 0.05, 1e-12));
        CHECK(c.effect.mean_difference_defined);
        CHECK(c.effect.cohens_dz_defined);
        CHECK(c.effect.cohens_dz > 0.0);
        CHECK(c.paired_t.defined);
        CHECK(c.paired_t.p_two_sided >= 0.0 && c.paired_t.p_two_sided <= 1.0);
        CHECK(c.bootstrap_ci.defined);
        CHECK(c.bootstrap_metric == "mean_difference");
        CHECK(c.tost.defined);
        CHECK(c.tost.equivalent);
        CHECK(c.tost.method == "paired-t");
        CHECK(c.tost.p_lower < req.prereg.alpha);
        CHECK(c.tost.p_upper < req.prereg.alpha);
        CHECK(c.power.defined);
        CHECK(c.power.required_pairs > 0u);
    }
    CHECK(verify_receipt(r));

    // Tighter margin must not claim equivalence for a 0.05 shift.
    EvalRequest tight = req;
    tight.prereg.equivalence_margin = 0.01;
    EvalReceipt rt = evaluate_paired(tight);
    CHECK(rt.status == EvalStatus::Ok);
    if (rt.comparisons.size() == 1u) {
        CHECK(rt.comparisons[0].tost.defined);
        CHECK(!rt.comparisons[0].tost.equivalent);
    }
    CHECK(verify_receipt(rt));
}

} // namespace

int main() {
    test_sha256_and_manifest_seal();
    test_mcnemar_exact();
    test_intervals();
    test_bootstrap_determinism();
    test_power_and_t();
    test_binary_receipt_and_determinism();
    test_nodata_paths();
    test_rejected_paths();
    test_categorical();
    test_continuous_tost();
    std::printf("test_nextgen_eval: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
