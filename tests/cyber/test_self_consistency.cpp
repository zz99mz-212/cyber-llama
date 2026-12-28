// Clean-room standalone C++17 tests for cyber_llama::self_consistency.
// All fixtures in this file are SYNTHETIC. No external framework; links only
// the C++ standard library.

#include "cyber_llama/self_consistency.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::self_consistency;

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
#define CHECK_EQ(a, b) \
    g_tr.check((a) == (b), #a " == " #b, __FILE__, __LINE__)

bool near_eq(double a, double b, double eps = 1.0e-9) {
    return std::fabs(a - b) <= eps;
}

int g_tag = 0;
std::string unique_tag() {
    ++g_tag;
    return "u" + std::to_string(g_tag);
}

std::string make_raw(const std::string & answer, const std::string & tag) {
    return "trace " + tag + " analysis.\nAnswer: " + answer;
}

Candidate make_cand(const std::string & raw, const std::string & sample_id = "",
                    double weight = 1.0,
                    const std::vector<std::string> & citations = {},
                    uint32_t tokens = 0u, double cost = 0.0) {
    Candidate c;
    c.raw_text = raw;
    c.sample_id = sample_id;
    c.sample_weight = weight;
    c.citations = citations;
    c.tokens = tokens;
    c.cost = cost;
    return c;
}

void test_normalization_extraction() {
    Extraction ex = extract_answer(
        "Reasoning path with noise.\nAnswer: Paris.\n");
    CHECK(ex.ok);
    CHECK_EQ(ex.key, std::string("paris"));
    CHECK_EQ(ex.display, std::string("Paris."));

    ex = extract_answer("Some text\nFINAL ANSWER: 29.760\n");
    CHECK(ex.ok);
    CHECK_EQ(ex.key, std::string("29.76"));

    ex = extract_answer("final:   -0.00 ");
    CHECK(ex.ok);
    CHECK_EQ(ex.key, std::string("0"));

    ex = extract_answer("Result: +007");
    CHECK(ex.ok);
    CHECK_EQ(ex.key, std::string("7"));

    ex = extract_answer("no marker line here\n\n  The   CAT  \n");
    CHECK(ex.ok);
    CHECK_EQ(ex.key, std::string("the cat"));

    // Explicit prefix takes precedence over trailing noise line.
    ex = extract_answer("Answer: Gold\nignore: trailing chatter");
    CHECK(ex.ok);
    CHECK_EQ(ex.key, std::string("gold"));

    ex = extract_answer("   \n\t\n");
    CHECK(!ex.ok);
    CHECK_EQ(ex.reason, std::string("NODATA:empty-answer"));

    ex = extract_answer(std::string("x\0y", 3));
    CHECK(!ex.ok);
    CHECK_EQ(ex.reason, std::string("NODATA:invalid-bytes"));

    CHECK_EQ(normalize_answer("  The   CAT. "), std::string("the cat"));
    CHECK_EQ(normalize_answer("00042.5000"), std::string("42.5"));
    CHECK_EQ(normalize_answer(""), std::string(""));
    CHECK_EQ(normalize_citation("  Doc:One/ "), std::string("doc:one"));
    CHECK_EQ(normalize_citation("doc:one/"), std::string("doc:one"));
    CHECK_EQ(normalize_citation("   "), std::string(""));

    // Determinism.
    CHECK_EQ(extract_answer("Answer: 1.2500").key,
             extract_answer("Answer: 1.2500").key);

    // Self-contained SHA-256 known vector.
    CHECK_EQ(sha256_hex("abc"),
             std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9c"
                         "b410ff61f20015ad"));

    CHECK_EQ(std::string(execution_class()),
             std::string("classical-cpu-deterministic"));
    const std::string note(scope_note());
    CHECK(note.find("classical") != std::string::npos);
    CHECK(note.find("no quantum") != std::string::npos);
    CHECK(note.find("synthetic") != std::string::npos);
}

// SYNTHETIC noisy-answer fixture: 12 questions, 5 samples each, 3 correct
// samples (with distinct raw traces) and 2 wrong samples. Every third question
// leads with a correct sample so the greedy control gets a non-zero baseline;
// otherwise the first sample is wrong.
void test_consensus_improves_over_single_control() {
    const std::vector<std::string> answers = {
        "paris", "42", "gold", "yes", "7.5", "mercury",
        "18650", "true", "blue", "0.25", "north", "ozone"};
    const std::vector<std::string> wrong_pool = {
        "london", "41", "silver", "no", "9.5", "venus",
        "18651", "false", "green", "0.75", "south", "argon"};

    Config cfg;
    cfg.mode = VotingMode::Majority;
    cfg.seed = 77u;

    int consensus_correct = 0;
    int control_correct = 0;
    int receipts_verified = 0;
    for (size_t qi = 0; qi < answers.size(); ++qi) {
        const std::string & correct = answers[qi];
        const std::string & wrong = wrong_pool[qi];
        Input in;
        in.config = cfg;
        const bool lead_correct = (qi % 3u) == 0u;
        if (lead_correct) {
            in.candidates.push_back(make_cand(
                make_raw(correct, unique_tag()), "q" + std::to_string(qi) + "s0"));
        } else {
            in.candidates.push_back(make_cand(
                make_raw(wrong, unique_tag()), "q" + std::to_string(qi) + "s0"));
        }
        // Three correct samples and two wrong samples total.
        for (int k = 0; k < 3; ++k) {
            if (!lead_correct || k > 0) {
                in.candidates.push_back(make_cand(
                    make_raw(correct, unique_tag()),
                    "q" + std::to_string(qi) + "c" + std::to_string(k)));
            }
        }
        for (int k = 0; k < 2; ++k) {
            if (lead_correct) {
                in.candidates.push_back(make_cand(
                    make_raw(wrong, unique_tag()),
                    "q" + std::to_string(qi) + "w" + std::to_string(k)));
            } else if (k > 0) {
                in.candidates.push_back(make_cand(
                    make_raw(wrong, unique_tag()),
                    "q" + std::to_string(qi) + "w" + std::to_string(k)));
            }
        }

        Receipt consensus = decode(in);
        Receipt greedy = run_single_sample_greedy(in);
        CHECK(consensus.synthetic);
        CHECK_EQ(std::string(consensus.control), std::string("consensus"));
        CHECK_EQ(std::string(greedy.control),
                 std::string("single-sample-greedy"));
        CHECK(status_is_ok(consensus.status));
        CHECK(consensus.has_answer);
        CHECK_EQ(consensus.answer, std::string(correct));
        if (consensus.answer == correct) ++consensus_correct;
        if (greedy.has_answer && greedy.answer == correct) ++control_correct;

        std::string err;
        if (verify_receipt(consensus, in, &err)) ++receipts_verified;
        CHECK(verify_receipt(greedy, in, &err));
    }
    CHECK_EQ(consensus_correct, 12);
    CHECK_EQ(control_correct, 4);
    CHECK(consensus_correct > control_correct);
    CHECK_EQ(receipts_verified, 12);
}

void test_ties_and_abstention() {
    Config cfg;
    cfg.mode = VotingMode::Majority;
    Input in;
    in.config = cfg;
    in.candidates = {
        make_cand(make_raw("paris", unique_tag()), "a"),
        make_cand(make_raw("london", unique_tag()), "b")};
    Receipt r = decode(in);
    CHECK_EQ(r.status, Status::AbstainTie);
    CHECK_EQ(std::string(status_token(r.status)), std::string("ABSTAIN:tie"));
    CHECK(status_is_abstain(r.status));
    CHECK(!r.has_answer);
    CHECK(r.answer.empty());
    CHECK_EQ(r.clusters.size(), 2u);
    CHECK(verify_receipt(r));

    // Weighted exact tie.
    Config wcfg;
    wcfg.mode = VotingMode::Weighted;
    Input win;
    win.config = wcfg;
    win.candidates = {
        make_cand(make_raw("alpha", unique_tag()), "a", 2.0),
        make_cand(make_raw("beta", unique_tag()), "b", 2.0)};
    Receipt wr = decode(win);
    CHECK_EQ(wr.status, Status::AbstainTie);
    CHECK(!wr.has_answer);

    // Agreement floor.
    Config acfg = wcfg;
    acfg.min_agreement = 0.75;
    Input ain;
    ain.config = acfg;
    ain.candidates = {
        make_cand(make_raw("alpha", unique_tag()), "a", 2.0),
        make_cand(make_raw("beta", unique_tag()), "b", 1.0),
        make_cand(make_raw("gamma", unique_tag()), "c", 1.0)};
    Receipt ar = decode(ain);
    CHECK_EQ(ar.status, Status::AbstainLowAgreement);
    CHECK_EQ(std::string(status_token(ar.status)),
             std::string("ABSTAIN:low-agreement"));
    CHECK(!ar.has_answer);

    // Margin floor (0.6 vs 0.4 => margin 0.2 < 0.3).
    Config mcfg = wcfg;
    mcfg.min_margin = 0.3;
    Input minin;
    minin.config = mcfg;
    minin.candidates = {
        make_cand(make_raw("alpha", unique_tag()), "a", 6.0),
        make_cand(make_raw("beta", unique_tag()), "b", 4.0)};
    Receipt mr = decode(minin);
    CHECK_EQ(mr.status, Status::AbstainLowMargin);
    CHECK_EQ(std::string(status_token(mr.status)),
             std::string("ABSTAIN:low-margin"));

    // Empty candidates -> typed NODATA.
    Input empty;
    empty.config = cfg;
    Receipt er = decode(empty);
    CHECK_EQ(er.status, Status::NoDataEmptyCandidates);
    CHECK_EQ(std::string(er.reason),
             std::string("NODATA:empty-candidates"));
    CHECK(status_is_nodata(er.status));
    CHECK(!er.has_answer);

    // Only invalid/empty answers -> typed NODATA.
    Input bad;
    bad.config = cfg;
    bad.candidates = {make_cand("   \n", "x"), make_cand("  \t ", "y")};
    Receipt br = decode(bad);
    CHECK_EQ(br.status, Status::NoDataNoValidAnswers);
    CHECK_EQ(br.invalid, 2u);
    CHECK_EQ(br.accepted, 0u);
    CHECK(verify_receipt(br));
}

// SYNTHETIC corrupt-weight control fixture: wrong cluster has two samples with
// sample_weight 3.0; correct cluster has two samples with weight 1.0. Weighted
// voting picks wrong; independent verifier weighting picks correct.
void test_verifier_weighted_beats_corrupt_weight_control() {
    int weighted_wrong = 0;
    int weighted_correct = 0;
    int verifier_correct = 0;
    int verifier_used_total = 0;
    for (int qi = 0; qi < 8; ++qi) {
        const std::string correct = "correct" + std::to_string(qi);
        const std::string wrong = "wrong" + std::to_string(qi);

        Config cfg;
        cfg.mode = VotingMode::VerifierWeighted;
        cfg.verifier_gain = 2.0;
        cfg.seed = 11u;
        Input in;
        in.config = cfg;
        for (int k = 0; k < 2; ++k) {
            Candidate c = make_cand(make_raw(wrong, unique_tag()),
                                    "w" + std::to_string(qi) + "_" +
                                        std::to_string(k),
                                    3.0);
            c.producer_id = "model-a";
            c.verifier_id = "judge-independent";
            c.verifier_present = true;
            c.verifier_score = 0.05;
            in.candidates.push_back(c);
        }
        for (int k = 0; k < 2; ++k) {
            Candidate c = make_cand(make_raw(correct, unique_tag()),
                                    "c" + std::to_string(qi) + "_" +
                                        std::to_string(k),
                                    1.0);
            c.producer_id = "model-a";
            c.verifier_id = "judge-independent";
            c.verifier_present = true;
            c.verifier_score = 0.95;
            in.candidates.push_back(c);
        }

        // Corrupt-weight control: weighted mode trusts skewed sample weights.
        Input control = in;
        control.config = Config();
        control.config.mode = VotingMode::Weighted;
        control.config.seed = 11u;
        Receipt wr = decode(control);
        if (wr.has_answer && wr.answer == wrong) ++weighted_wrong;
        if (wr.has_answer && wr.answer == correct) ++weighted_correct;

        Receipt vr = decode(in);
        CHECK(status_is_ok(vr.status));
        CHECK_EQ(vr.answer, correct);
        CHECK_EQ(vr.verifier_used_count, 4u);
        CHECK(vr.accepted == 4u);
        CHECK(verify_receipt(vr, in));
        if (vr.answer == correct) ++verifier_correct;
        verifier_used_total += static_cast<int>(vr.verifier_used_count);

        // Non-independent verifier is rejected fail-closed.
        Input nonind = in;
        for (Candidate & c : nonind.candidates) {
            c.producer_id = "same-plane";
            c.verifier_id = "same-plane";
        }
        Receipt nr = decode(nonind);
        CHECK_EQ(nr.status, Status::NoDataVerifierNotIndependent);
        CHECK_EQ(std::string(nr.reason),
                 std::string("NODATA:verifier-not-independent"));
        CHECK(!nr.has_answer);
        CHECK(verify_receipt(nr));

        // Missing verifier is typed NODATA.
        Input absent = in;
        for (Candidate & c : absent.candidates) {
            c.verifier_present = false;
            c.verifier_id.clear();
            c.verifier_score = 0.0;
        }
        Receipt ar = decode(absent);
        CHECK_EQ(ar.status, Status::NoDataVerifierAbsent);
        CHECK_EQ(std::string(ar.reason),
                 std::string("NODATA:verifier-absent"));
        CHECK(!ar.has_answer);
        CHECK(verify_receipt(ar));
    }
    CHECK_EQ(weighted_wrong, 8);
    CHECK_EQ(weighted_correct, 0);
    CHECK_EQ(verifier_correct, 8);
    CHECK(verifier_correct > weighted_correct);
    CHECK_EQ(verifier_used_total, 32);
}

void test_duplicates_not_overcounted() {
    Config cfg;
    cfg.mode = VotingMode::Majority;
    cfg.dedup_similarity = 0.90;
    cfg.duplicate_weight_factor = 0.0;
    Input in;
    in.config = cfg;
    // Yes cluster: 1 accepted sample plus duplicate sample id and exact raw dup.
    std::string yes_raw = make_raw("yes", "dup");
    in.candidates.push_back(make_cand(yes_raw, "s1"));
    in.candidates.push_back(make_cand(yes_raw, "s2")); // exact raw duplicate
    in.candidates.push_back(make_cand("different words here\nAnswer: yes", "s1"));
    // No cluster: 2 distinct samples -> should win 2:1.
    in.candidates.push_back(make_cand(make_raw("no", unique_tag()), "n1"));
    in.candidates.push_back(make_cand(make_raw("no", unique_tag()), "n2"));
    Receipt r = decode(in);
    CHECK(status_is_ok(r.status));
    CHECK_EQ(r.answer, std::string("no"));
    CHECK_EQ(r.accepted, 3u);
    CHECK_EQ(r.duplicates_dropped, 2u);
    CHECK_EQ(r.clusters.size(), 2u);
    CHECK(near_eq(r.agreement, 2.0 / 3.0));
    CHECK(verify_receipt(r, in));

    // Near-identical raw (high token Jaccard, not byte-exact) with same answer
    // is deduplicated too.
    std::string common;
    for (int i = 0; i < 24; ++i) {
        common += "common" + std::to_string(i) + " ";
    }
    Input near;
    near.config = cfg;
    near.candidates.push_back(
        make_cand(common + "alpha\nAnswer: red", "near1"));
    near.candidates.push_back(
        make_cand(common + "beta\nAnswer: red", "near2"));
    near.candidates.push_back(
        make_cand(make_raw("blue", unique_tag()), "n1"));
    near.candidates.push_back(
        make_cand(make_raw("blue", unique_tag()), "n2"));
    Receipt nr = decode(near);
    CHECK_EQ(nr.duplicates_dropped, 1u);
    CHECK_EQ(nr.answer, std::string("blue"));

    // Diversity penalty control: nonzero duplicate_weight_factor scales
    // duplicate rather than dropping it.
    Config pen = cfg;
    pen.duplicate_weight_factor = 0.25;
    Input pin = in;
    pin.config = pen;
    Receipt pr = decode(pin);
    CHECK_EQ(pr.duplicates_dropped, 1u); // sample-id duplicate still dropped
    CHECK_EQ(pr.duplicates_penalized, 1u); // near-dup scaled by 0.25
    // yes weight 1.0 + 0.25 = 1.25 < no weight 2.0.
    CHECK_EQ(pr.answer, std::string("no"));
}

void test_citation_agreement_and_evidence_guard() {
    Config cfg;
    cfg.mode = VotingMode::Majority;
    Input shared;
    shared.config = cfg;
    shared.candidates = {
        make_cand(make_raw("gold", unique_tag()), "a", 1.0, {"Doc:One/"}),
        make_cand(make_raw("gold", unique_tag()), "b", 1.0, {"doc:one"})};
    Receipt sr = decode(shared);
    CHECK(status_is_ok(sr.status));
    CHECK(sr.has_citations);
    CHECK_EQ(sr.citations.size(), 1u);
    CHECK_EQ(sr.citations[0], std::string("doc:one"));
    CHECK(near_eq(sr.citation_agreement, 1.0));

    Input split;
    split.config = cfg;
    split.candidates = {
        make_cand(make_raw("gold", unique_tag()), "a", 1.0, {"doc:a"}),
        make_cand(make_raw("gold", unique_tag()), "b", 1.0, {"doc:b"})};
    Receipt rr = decode(split);
    CHECK(status_is_ok(rr.status));
    CHECK(rr.has_citations);
    CHECK_EQ(rr.citations.size(), 2u);
    CHECK(near_eq(rr.citation_agreement, 0.5));
    CHECK(rr.citation_agreement < sr.citation_agreement);

    Config req = cfg;
    req.require_evidence = true;
    Input no_cit;
    no_cit.config = req;
    no_cit.candidates = {
        make_cand(make_raw("gold", unique_tag()), "a"),
        make_cand(make_raw("gold", unique_tag()), "b")};
    Receipt nr = decode(no_cit);
    CHECK_EQ(nr.status, Status::NoDataEvidenceAbsent);
    CHECK_EQ(std::string(nr.reason), std::string("NODATA:evidence-absent"));
    CHECK(!nr.has_answer);
    CHECK(verify_receipt(nr));
}

void test_confidence_and_calibration() {
    Config cfg;
    cfg.mode = VotingMode::Majority;
    Input high;
    high.config = cfg;
    for (int k = 0; k < 4; ++k) {
        high.candidates.push_back(
            make_cand(make_raw("yes", unique_tag()), "h" + std::to_string(k)));
    }
    Receipt hr = decode(high);
    CHECK(status_is_ok(hr.status));
    CHECK(!hr.confidence_calibrated);
    CHECK(std::isfinite(hr.confidence));
    CHECK(hr.confidence >= 0.0 && hr.confidence <= 1.0);
    CHECK(hr.raw_confidence > 0.8);

    Config low_cfg;
    low_cfg.mode = VotingMode::Weighted;
    Input low;
    low.config = low_cfg;
    low.candidates = {
        make_cand(make_raw("yes", unique_tag()), "a", 1.1),
        make_cand(make_raw("no", unique_tag()), "b", 1.0)};
    Receipt lr = decode(low);
    CHECK(status_is_ok(lr.status));
    CHECK(hr.confidence > lr.confidence);
    CHECK(lr.confidence >= 0.0 && lr.confidence <= 1.0);

    CalibrationConfig cal;
    cal.enabled = true;
    cal.slope = 2.0;
    cal.bias = -0.5;
    CHECK(calibrate_confidence(0.8, cal) > calibrate_confidence(0.2, cal));
    CHECK(calibrate_confidence(std::nan(""), cal) == 0.0);
    CHECK(std::isfinite(calibrate_confidence(1e6, cal)));

    Config calcfg = cfg;
    calcfg.calibration = cal;
    Input calin = high;
    calin.config = calcfg;
    Receipt cr = decode(calin);
    CHECK(status_is_ok(cr.status));
    CHECK(cr.confidence_calibrated);
    CHECK(std::isfinite(cr.confidence));
    CHECK(cr.confidence >= 0.0 && cr.confidence <= 1.0);
    CHECK(near_eq(cr.confidence,
                  calibrate_confidence(cr.raw_confidence, cal), 1.0e-12));

    Config confcfg = low_cfg;
    confcfg.min_confidence = 0.8;
    Input confin = low;
    confin.config = confcfg;
    Receipt cfr = decode(confin);
    CHECK_EQ(cfr.status, Status::AbstainLowConfidence);
    CHECK(!cfr.has_answer);
    CHECK(verify_receipt(cfr));

    Config badcal = cfg;
    badcal.calibration.enabled = true;
    badcal.calibration.slope = 0.0;
    Input badin = high;
    badin.config = badcal;
    Receipt br = decode(badin);
    CHECK_EQ(br.status, Status::NoDataInvalidConfig);
}

void test_determinism_and_tamper() {
    Config cfg;
    cfg.mode = VotingMode::Majority;
    cfg.seed = 42u;
    Input in;
    in.config = cfg;
    for (int k = 0; k < 3; ++k) {
        in.candidates.push_back(
            make_cand(make_raw("paris", unique_tag()), "s" + std::to_string(k)));
    }
    in.candidates.push_back(
        make_cand(make_raw("london", unique_tag()), "w0"));
    Receipt r1 = decode(in);
    Receipt r2 = decode(in);
    CHECK(status_is_ok(r1.status));
    CHECK_EQ(r1.receipt_sha256, r2.receipt_sha256);
    CHECK_EQ(canonical_receipt_json(r1), canonical_receipt_json(r2));
    CHECK_EQ(r1.input_sha256, r2.input_sha256);
    CHECK_EQ(r1.receipt_sha256.size(), 64u);

    // Different seed changes the receipt digest (input + seed binding) while
    // the winning answer remains deterministic.
    Input seeded = in;
    seeded.config.seed = 43u;
    Receipt r3 = decode(seeded);
    CHECK_EQ(r3.answer, r1.answer);
    CHECK(r3.receipt_sha256 != r1.receipt_sha256);

    std::string err;
    CHECK(verify_receipt(r1, &err));
    CHECK(err.empty());
    CHECK(verify_receipt(r1, in, &err));

    // Receipt tamper: answer field.
    Receipt t1 = r1;
    t1.answer = "london";
    CHECK(!verify_receipt(t1, &err));
    CHECK(err.find("tamper") != std::string::npos);

    // Receipt tamper: digest byte.
    Receipt t2 = r1;
    t2.receipt_sha256[0] = (t2.receipt_sha256[0] == '0') ? '1' : '0';
    CHECK(!verify_receipt(t2, &err));

    // Input tamper: modified raw text no longer matches input digest.
    Input altered = in;
    altered.candidates[0].raw_text += " extra";
    CHECK(!verify_receipt(r1, altered, &err));
    CHECK(err.find("input-digest") != std::string::npos);
}

void test_budget_and_early_stop() {
    Config cfg;
    cfg.mode = VotingMode::Majority;
    cfg.budget.max_samples = 2u;
    Input in;
    in.config = cfg;
    for (int k = 0; k < 5; ++k) {
        Candidate c = make_cand(make_raw("ok", unique_tag()),
                                "b" + std::to_string(k), 1.0, {}, 5u, 0.25);
        in.candidates.push_back(c);
    }
    Receipt r = decode(in);
    CHECK(status_is_ok(r.status));
    CHECK_EQ(r.answer, std::string("ok"));
    CHECK_EQ(r.evaluated, 2u);
    CHECK_EQ(r.accepted, 2u);
    CHECK(r.budget_stopped);
    CHECK(!r.early_stopped);
    CHECK_EQ(r.stop_reason, std::string("OK:budget-max-samples"));
    CHECK_EQ(r.tokens_used, 10u);
    CHECK(near_eq(r.cost_used, 0.5));
    CHECK(verify_receipt(r, in));

    // Token budget: 5 tokens/sample, max 10 -> 2 evaluated then stop.
    Config tcfg;
    tcfg.budget.max_tokens = 10u;
    Input tin = in;
    tin.config = tcfg;
    Receipt tr = decode(tin);
    CHECK_EQ(tr.evaluated, 2u);
    CHECK(tr.budget_stopped);
    CHECK_EQ(tr.tokens_used, 10u);
    CHECK_EQ(tr.stop_reason, std::string("OK:budget-max-tokens"));

    // Cost budget shorter than the first sample -> typed NODATA.
    Config ccfg;
    ccfg.budget.max_cost = 0.1;
    Input cin = in;
    cin.config = ccfg;
    Receipt cr = decode(cin);
    CHECK_EQ(cr.status, Status::NoDataBudgetExhausted);
    CHECK_EQ(std::string(cr.reason), std::string("NODATA:budget-exhausted"));
    CHECK_EQ(cr.evaluated, 0u);
    CHECK(verify_receipt(cr));

    // Early stop at 3 agreeing accepted samples.
    Config ecfg;
    ecfg.budget.early_stop = true;
    ecfg.budget.early_stop_min_samples = 3u;
    ecfg.budget.early_stop_agreement = 0.8;
    ecfg.budget.early_stop_margin = 0.5;
    Input ein = in;
    ein.config = ecfg;
    Receipt er = decode(ein);
    CHECK(status_is_ok(er.status));
    CHECK_EQ(er.answer, std::string("ok"));
    CHECK_EQ(er.evaluated, 3u);
    CHECK(er.early_stopped);
    CHECK(!er.budget_stopped);
    CHECK_EQ(er.stop_reason, std::string("OK:early-stop-agreement"));
    CHECK(verify_receipt(er, ein));

    // Single-sample/greedy control stops after the first valid sample.
    Input gin;
    gin.config = Config();
    gin.candidates = {
        make_cand("  ", "bad", 1.0, {}, 4u, 0.5), // invalid -> skipped
        make_cand(make_raw("wrong", unique_tag()), "g0", 1.0, {}, 4u, 0.5),
        make_cand(make_raw("right", unique_tag()), "g1", 1.0, {}, 4u, 0.5)};
    Receipt gr = run_single_sample_greedy(gin);
    CHECK(status_is_ok(gr.status));
    CHECK_EQ(gr.answer, std::string("wrong"));
    CHECK_EQ(gr.evaluated, 2u);
    CHECK_EQ(gr.invalid, 1u);
    CHECK_EQ(gr.accepted, 1u);
    CHECK_EQ(gr.tokens_used, 8u);
    CHECK(near_eq(gr.cost_used, 1.0));
    CHECK(verify_receipt(gr, gin));
}

void test_invalid_and_nonfinite_guards() {
    Config cfg;
    Input base;
    base.config = cfg;
    base.candidates = {make_cand(make_raw("yes", unique_tag()), "a")};

    Input h;
    h.config = cfg;
    Candidate nanw = make_cand(make_raw("yes", unique_tag()), "a");
    nanw.sample_weight = std::nan("");
    h.candidates = {nanw};
    CHECK_EQ(decode(h).status, Status::NoDataNonFinite);

    h.candidates = {make_cand(make_raw("yes", unique_tag()), "a")};
    h.candidates[0].cost = std::numeric_limits<double>::infinity();
    CHECK_EQ(decode(h).status, Status::NoDataNonFinite);

    h.candidates = {make_cand(make_raw("yes", unique_tag()), "a")};
    h.candidates[0].verifier_present = true;
    h.candidates[0].verifier_id = "j";
    h.candidates[0].verifier_score = std::nan("");
    CHECK_EQ(decode(h).status, Status::NoDataNonFinite);

    h.candidates = {make_cand(make_raw("yes", unique_tag()), "a")};
    h.candidates[0].sample_weight = 0.0;
    CHECK_EQ(decode(h).status, Status::NoDataOutOfRange);

    h.candidates = {make_cand(make_raw("yes", unique_tag()), "a")};
    h.candidates[0].verifier_present = true;
    h.candidates[0].verifier_id = "j";
    h.candidates[0].verifier_score = 1.5;
    CHECK_EQ(decode(h).status, Status::NoDataOutOfRange);

    Input badcfg = base;
    badcfg.config.max_candidates = 0u;
    CHECK_EQ(decode(badcfg).status, Status::NoDataInvalidConfig);

    badcfg.config = cfg;
    badcfg.config.tie_epsilon = std::nan("");
    CHECK_EQ(decode(badcfg).status, Status::NoDataInvalidConfig);

    badcfg.config = cfg;
    badcfg.config.dedup_similarity = 0.0;
    CHECK_EQ(decode(badcfg).status, Status::NoDataInvalidConfig);

    badcfg.config = cfg;
    badcfg.config.budget.max_samples = 0u;
    CHECK_EQ(decode(badcfg).status, Status::NoDataInvalidConfig);

    // Oversized raw candidate is invalid, not counted as an answer.
    Input huge;
    huge.config = cfg;
    huge.candidates = {make_cand(std::string(9000u, 'a'), "huge")};
    Receipt hr = decode(huge);
    CHECK_EQ(hr.status, Status::NoDataNoValidAnswers);
    CHECK_EQ(hr.invalid, 1u);
}

void test_single_control_verifier_and_evidence_guards() {
    Config cfg;
    cfg.mode = VotingMode::VerifierWeighted;
    Input in;
    in.config = cfg;
    Candidate c = make_cand(make_raw("yes", unique_tag()), "a");
    c.verifier_present = true;
    c.verifier_id = "judge";
    c.verifier_score = 0.9;
    in.candidates = {c};
    Receipt r = run_single_sample_greedy(in);
    CHECK(status_is_ok(r.status));
    CHECK_EQ(r.answer, std::string("yes"));
    CHECK_EQ(r.verifier_used_count, 1u);
    CHECK(verify_receipt(r, in));

    Input req = in;
    req.config.require_evidence = true;
    Receipt er = run_single_sample_greedy(req);
    CHECK_EQ(er.status, Status::NoDataEvidenceAbsent);
    CHECK(!er.has_answer);
}

} // namespace

int main() {
    test_normalization_extraction();
    test_consensus_improves_over_single_control();
    test_ties_and_abstention();
    test_verifier_weighted_beats_corrupt_weight_control();
    test_duplicates_not_overcounted();
    test_citation_agreement_and_evidence_guard();
    test_confidence_and_calibration();
    test_determinism_and_tamper();
    test_budget_and_early_stop();
    test_invalid_and_nonfinite_guards();
    test_single_control_verifier_and_evidence_guards();
    std::printf("self_consistency tests: %d passed, %d failed\n", g_tr.passed,
                g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
