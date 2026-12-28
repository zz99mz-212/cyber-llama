// Standalone unit test for include/cyber_llama/experience_store.hpp.
// Compile:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude
//       src/cyber/experience_store.cpp tests/cyber/test_experience_store.cpp
//       -o /tmp/opencode/r122/test_experience_store
//
// All traces are synthetic. This tests the deterministic classical-CPU
// experience store, preference pairing, curriculum/plan determinism and a tiny
// honest replay-vs-no-replay toy comparison. It makes no model-quality claim
// and never updates model weights.

#include "cyber_llama/experience_store.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>
#include <unistd.h>

using namespace cyber_llama::experience;

namespace {

int g_checks = 0;
int g_failed = 0;

#define CHECK(cond) do { \
    ++g_checks; \
    if (!(cond)) { \
        ++g_failed; \
        std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    } \
} while (0)

#define CHECK_MSG(cond, msg) do { \
    ++g_checks; \
    if (!(cond)) { \
        ++g_failed; \
        std::printf("FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, #cond, (msg)); \
    } \
} while (0)

std::string read_file(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

bool write_file(const std::string & path, const std::string & content) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.good()) return false;
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    return out.good();
}

TraceRecordInput make_trace(const std::string & task,
                            const std::string & req_label,
                            const std::string & resp_label,
                            OutcomeStatus status,
                            FailureClass fc = FailureClass::None,
                            Role role = Role::Normal,
                            Split split = Split::Train,
                            std::uint64_t epoch = 100,
                            bool with_evidence = true) {
    TraceRecordInput in;
    in.request_hash = sha256_hex(req_label);
    in.response_hash = sha256_hex(resp_label);
    in.task_id = task;
    in.producer_id = "producer:p1";
    in.judge_id = "judge:j1";
    in.outcome.status = status;
    in.outcome.failure_class = fc;
    in.outcome.verifier_verified =
        (status == OutcomeStatus::VerifiedSuccess || status == OutcomeStatus::VerifiedFailure);
    in.outcome.verifier_ref = "verifier:run:" + task + ":" + resp_label;
    in.timestamp = 1700000000ULL + epoch;
    in.epoch = epoch;
    in.split = split;
    in.role = role;
    in.rights.basis = RightsBasis::OwnerAuthorized;
    in.rights.owner_authorized = true;
    in.rights.exportable = true;
    in.rights.quarantined = false;
    in.privacy.synthetic_only = true;
    if (with_evidence) {
        EvidenceRef ev;
        ev.id = "ev:" + task + ":" + resp_label;
        ev.kind = EvidenceKind::TestOutput;
        ev.content_sha256 = sha256_hex("evidence|" + task + "|" + resp_label);
        ev.source_ref = "synthetic/" + task;
        ev.verified = true;
        in.evidence.push_back(ev);

        EvidenceRef cit;
        cit.id = "cite:" + task;
        cit.kind = EvidenceKind::Citation;
        cit.content_sha256 = sha256_hex("citation|" + task);
        cit.source_ref = "synthetic/cite/" + task;
        cit.verified = true;
        in.citations.push_back(cit);
    }
    return in;
}

void test_sha_and_redaction() {
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(is_sha256_hex(sha256_hex("x")));
    CHECK(!is_sha256_hex("xyz"));
    CHECK(!is_sha256_hex(std::string(63, 'a')));
    CHECK(sha256_hex("a") != sha256_hex("b"));

    const std::string secret = "sk-ABCDEFGHIJKLMNOPQRST1234567890";
    const std::string input = "before " + secret + " after";
    const RedactionResult r = redact_string(input);
    CHECK(r.had_secret());
    CHECK(r.redacted_count == 1);
    CHECK(r.findings.size() == 1);
    CHECK(r.text.find(secret) == std::string::npos);
    CHECK(r.text.find("[REDACTED]") != std::string::npos);
    CHECK(r.findings[0].offset == 7);
    CHECK(r.findings[0].length == secret.size());
    CHECK(r.findings[0].span_sha256 == sha256_hex(secret));
    CHECK(is_sha256_hex(r.findings[0].span_sha256));

    RedactionResult clean = redact_string("ordinary synthetic identifier");
    CHECK(!clean.had_secret());
    CHECK(clean.redacted_count == 0);
    CHECK(clean.text == "ordinary synthetic identifier");

    const std::string pem =
        "x -----BEGIN RSA PRIVATE KEY----- MIIEowIBAAKCAQEA -----END RSA PRIVATE KEY----- y";
    RedactionResult pr = redact_string(pem);
    CHECK(pr.had_secret());
    CHECK(pr.text.find("MIIEowIBAAKCAQEA") == std::string::npos);
    CHECK(pr.text.find("[REDACTED]") != std::string::npos);

    CHECK(no_data("missing") == "NODATA:missing");
    CHECK(status_ok(Status::Ok));
    CHECK(!status_ok(Status::NoData));
}

void test_store_chain_and_tamper(const std::filesystem::path & dir) {
    const std::string path = (dir / "chain.jsonl").string();
    std::remove(path.c_str());

    ExperienceStore s(StoreConfig{0, 1});
    std::string detail;
    CHECK(s.open(path, &detail) == Status::Ok);
    VerifyReport vr0 = s.verify();
    CHECK(vr0.ok);
    CHECK(vr0.checked == 0);

    StoredRecord rec1;
    CHECK(s.append(make_trace("t0", "r0", "s0", OutcomeStatus::VerifiedSuccess), &rec1, &detail) ==
          Status::Ok);
    CHECK(rec1.seq == 1);
    CHECK(is_sha256_hex(rec1.record_hash));
    CHECK(is_sha256_hex(rec1.content_hash));
    CHECK(rec1.canonical_json.find("weight_update") == std::string::npos);

    StoredRecord rec2;
    CHECK(s.append(make_trace("t0", "r0", "f0", OutcomeStatus::VerifiedFailure,
                              FailureClass::WrongAnswer),
                  &rec2, &detail) == Status::Ok);
    CHECK(rec2.seq == 2);
    CHECK(rec2.prev_hash == rec1.record_hash);

    VerifyReport vr = s.verify();
    CHECK(vr.ok);
    CHECK(vr.checked == 2);
    CHECK(vr.head_seq == 2);
    CHECK(vr.head_hash == rec2.record_hash);
    CHECK(is_sha256_hex(s.state_digest()));

    // Reopen from disk and verify persisted chain + decoded fields.
    ExperienceStore reopened(StoreConfig{0, 1});
    CHECK(reopened.open(path, &detail) == Status::Ok);
    CHECK(reopened.size() == 2);
    CHECK(reopened.verify().ok);
    CHECK(reopened.records()[1].record_hash == rec2.record_hash);
    CHECK(reopened.records()[1].outcome_status == OutcomeStatus::VerifiedFailure);
    CHECK(reopened.records()[1].failure_class == FailureClass::WrongAnswer);
    CHECK(reopened.records()[1].evidence.size() == 1);
    CHECK(reopened.records()[1].evidence[0].verified);
    CHECK(reopened.records()[1].citations.size() == 1);

    StoredRecord rec3;
    CHECK(reopened.append(make_trace("t1", "r1", "s1", OutcomeStatus::VerifiedSuccess),
                          &rec3, &detail) == Status::Ok);
    CHECK(rec3.seq == 3);
    CHECK(reopened.verify().ok);

    // Tamper a response hash in the persisted log; reopen must fail closed.
    std::string raw = read_file(path);
    const std::string needle = "\"response_hash\":\"";
    const std::size_t pos = raw.find(needle);
    CHECK(pos != std::string::npos);
    CHECK(pos + needle.size() < raw.size());
    raw[pos + needle.size()] = raw[pos + needle.size()] == 'a' ? 'b' : 'a';
    const std::string tampered = (dir / "tampered.jsonl").string();
    CHECK(write_file(tampered, raw));

    ExperienceStore bad(StoreConfig{0, 1});
    std::string bad_detail;
    CHECK(bad.open(tampered, &bad_detail) == Status::Tampered);
    CHECK(bad_detail.rfind("NODATA:", 0) == 0);
    CHECK(bad.size() == 0);

    // Corrupt/truncated envelope also fails closed.
    const std::string truncated = (dir / "truncated.jsonl").string();
    CHECK(write_file(truncated, read_file(path).substr(0, read_file(path).size() - 4)));
    ExperienceStore bad2(StoreConfig{0, 1});
    CHECK(bad2.open(truncated, &detail) == Status::Tampered);

    // Wrong-chain prev tamper: swap seq 2/3 hash linkage by editing hash field.
    std::string raw2 = read_file(path);
    const std::string hneedle = "\"hash\":\"";
    const std::size_t hpos = raw2.find(hneedle);
    CHECK(hpos != std::string::npos);
    raw2[hpos + hneedle.size() + 3] = raw2[hpos + hneedle.size() + 3] == '0' ? '1' : '0';
    const std::string bad_chain = (dir / "bad_chain.jsonl").string();
    CHECK(write_file(bad_chain, raw2));
    ExperienceStore bad3(StoreConfig{0, 1});
    CHECK(bad3.open(bad_chain, &detail) == Status::Tampered);
}

void test_rights_privacy_and_outcomes() {
    ExperienceStore s;
    std::string detail;
    CHECK(s.open("", &detail) == Status::Ok);

    // Rights default-deny / quarantine / privacy rejection.
    {
        TraceRecordInput in = make_trace("rt0", "rr0", "rs0", OutcomeStatus::VerifiedSuccess);
        in.rights = RightsFlags{};
        CHECK(s.append(in, nullptr, &detail) == Status::Rejected);
        CHECK(detail.find("rights-denied") != std::string::npos);

        in = make_trace("rt1", "rr1", "rs1", OutcomeStatus::VerifiedSuccess);
        in.rights.basis = RightsBasis::OwnerAuthorized;
        in.rights.owner_authorized = true;
        in.rights.exportable = true;
        in.rights.quarantined = true;
        in.rights.quarantine_reason = "unknown provenance";
        CHECK(s.append(in, nullptr, &detail) == Status::Rejected);
        CHECK(detail.find("quarantined") != std::string::npos);

        in = make_trace("rt2", "rr2", "rs2", OutcomeStatus::VerifiedSuccess);
        in.rights.basis = RightsBasis::Proprietary;
        in.rights.exportable = true;
        CHECK(s.append(in, nullptr, &detail) == Status::Rejected);
        CHECK(detail.find("rights-denied") != std::string::npos);

        in = make_trace("rt3", "rr3", "rs3", OutcomeStatus::VerifiedSuccess);
        in.privacy.contains_personal_data = true;
        CHECK(s.append(in, nullptr, &detail) == Status::Rejected);
        CHECK(detail.find("personal-data") != std::string::npos);

        in = make_trace("rt4", "rr4", "rs4", OutcomeStatus::VerifiedSuccess);
        in.privacy.contains_secret_material = true;
        CHECK(s.append(in, nullptr, &detail) == Status::Rejected);
        CHECK(detail.find("secret-material") != std::string::npos);
    }
    CHECK(s.size() == 0);
    CHECK(!status_ok(Status::Rejected));

    // Verified outcome claims without verified evidence / judge fail closed.
    {
        TraceRecordInput in = make_trace("et0", "er0", "es0", OutcomeStatus::VerifiedSuccess,
                                         FailureClass::None, Role::Normal, Split::Train, 5, false);
        CHECK(s.append(in, nullptr, &detail) == Status::NoData);
        CHECK(detail.find("missing-evidence") != std::string::npos);

        in = make_trace("et1", "er1", "es1", OutcomeStatus::VerifiedSuccess);
        in.evidence[0].verified = false;
        CHECK(s.append(in, nullptr, &detail) == Status::NoData);
        CHECK(detail.find("unverified-evidence") != std::string::npos);

        in = make_trace("et2", "er2", "es2", OutcomeStatus::VerifiedSuccess);
        in.judge_id = in.producer_id;
        CHECK(s.append(in, nullptr, &detail) == Status::Invalid);
        CHECK(detail.find("producer-is-judge") != std::string::npos);

        in = make_trace("et3", "er3", "es3", OutcomeStatus::VerifiedSuccess);
        in.outcome.verifier_verified = false;
        CHECK(s.append(in, nullptr, &detail) == Status::Invalid);
        CHECK(detail.find("unverified-outcome-claim") != std::string::npos);

        in = make_trace("et4", "er4", "es4", OutcomeStatus::VerifiedFailure,
                        FailureClass::None);
        CHECK(s.append(in, nullptr, &detail) == Status::NoData);
        CHECK(detail.find("missing-failure-class") != std::string::npos);

        in = make_trace("et5", "er5", "es5", OutcomeStatus::VerifiedSuccess);
        in.request_hash = "not-a-sha";
        CHECK(s.append(in, nullptr, &detail) == Status::Invalid);
        CHECK(detail.find("invalid-request-hash") != std::string::npos);
    }
    CHECK(s.size() == 0);

    // Missing outcome/evidence is stored as typed NODATA, never a success.
    {
        TraceRecordInput in = make_trace("mt0", "mr0", "ms0", OutcomeStatus::Missing,
                                         FailureClass::None, Role::Normal, Split::Train, 7, false);
        StoredRecord out;
        CHECK(s.append(in, &out, &detail) == Status::Ok);
        CHECK(out.outcome_status == OutcomeStatus::Missing);
        CHECK(out.canonical_json.find("\"outcome_status\":\"NODATA:missing-outcome\"") !=
              std::string::npos);
        CHECK(out.canonical_json.find("\"evidence_status\":\"NODATA:missing-evidence\"") !=
              std::string::npos);
        CHECK(out.canonical_json.find("verified-success") == std::string::npos);
    }

    // Secret-looking free text is redacted; only span hashes are persisted.
    {
        const std::string secret = "sk-ABCDEFGHIJKLMNOPQRST1234567890";
        TraceRecordInput in = make_trace("redact0", "redact-r", "redact-s",
                                         OutcomeStatus::VerifiedSuccess);
        in.failure_detail_ref = "tool output contained token " + secret;
        in.outcome.verifier_ref = "bearer Bearer abcdefghijklmnop";
        StoredRecord out;
        CHECK(s.append(in, &out, &detail) == Status::Ok);
        CHECK(out.redaction_count >= 2);
        CHECK(out.redaction_hashes.size() >= 2);
        CHECK(out.canonical_json.find(secret) == std::string::npos);
        CHECK(out.canonical_json.find("abcdefghijklmnop") == std::string::npos);
        CHECK(out.canonical_json.find("[REDACTED]") != std::string::npos);
        CHECK(std::find(out.redaction_hashes.begin(), out.redaction_hashes.end(),
                        sha256_hex(secret)) != out.redaction_hashes.end());
        for (const auto & h : out.redaction_hashes) CHECK(is_sha256_hex(h));
    }
}

void test_dedup_contamination_and_pairs() {
    ExperienceStore s;
    std::string detail;
    CHECK(s.open("", &detail) == Status::Ok);

    // Task t1: one success, one verified failure, one Control failure.
    StoredRecord r_s, r_f, r_c;
    CHECK(s.append(make_trace("t1", "req1", "resp-success", OutcomeStatus::VerifiedSuccess,
                              FailureClass::None, Role::Normal, Split::Train, 10),
                  &r_s, &detail) == Status::Ok);
    CHECK(s.append(make_trace("t1", "req1", "resp-fail", OutcomeStatus::VerifiedFailure,
                              FailureClass::WrongAnswer, Role::Normal, Split::Train, 10),
                  &r_f, &detail) == Status::Ok);
    CHECK(s.append(make_trace("t1", "req1", "resp-control", OutcomeStatus::VerifiedFailure,
                              FailureClass::Timeout, Role::Control, Split::Train, 12),
                  &r_c, &detail) == Status::Ok);
    CHECK(s.size() == 3);

    // Exact duplicate is rejected.
    CHECK(s.append(make_trace("t1", "req1", "resp-success", OutcomeStatus::VerifiedSuccess,
                              FailureClass::None, Role::Normal, Split::Train, 10),
                  nullptr, &detail) == Status::Duplicate);
    CHECK(detail.find("duplicate") != std::string::npos);
    CHECK(s.size() == 3);

    // Same task id or request hash across splits is contamination.
    CHECK(s.append(make_trace("t1", "req1-eval", "resp-eval", OutcomeStatus::VerifiedSuccess,
                              FailureClass::None, Role::Normal, Split::Eval, 10),
                  nullptr, &detail) == Status::Contaminated);
    CHECK(detail.find("contamination") != std::string::npos);
    CHECK(s.append(make_trace("t2-eval", "req1", "resp-eval2", OutcomeStatus::VerifiedSuccess,
                              FailureClass::None, Role::Normal, Split::Eval, 10),
                  nullptr, &detail) == Status::Contaminated);

    // Task t2 has success + unverified outcome trace; only verified records can pair.
    StoredRecord r_u;
    CHECK(s.append(make_trace("t2", "req2", "resp-u", OutcomeStatus::Unverified,
                              FailureClass::None, Role::Normal, Split::Train, 11, false),
                  &r_u, &detail) == Status::Ok);
    CHECK(s.append(make_trace("t2", "req2", "resp-s2", OutcomeStatus::VerifiedSuccess,
                              FailureClass::None, Role::Normal, Split::Train, 11),
                  nullptr, &detail) == Status::Ok);

    PairConfig cfg;
    PairStats stats;
    std::vector<PreferencePair> pairs;
    CHECK(build_preference_pairs(s, cfg, pairs, &stats, &detail) == Status::Ok);
    CHECK(pairs.size() == 2);
    CHECK(stats.pairs == 2);
    CHECK(stats.candidates >= 2);
    CHECK(pairs.size() == 2);
    CHECK(pairs[0].pair_hash < pairs[1].pair_hash);

    bool saw_failure = false;
    bool saw_control = false;
    std::string ev_success = sha256_hex("evidence|t1|resp-success");
    std::string ev_fail = sha256_hex("evidence|t1|resp-fail");
    std::string ev_control = sha256_hex("evidence|t1|resp-control");
    for (const auto & p : pairs) {
        CHECK(p.request_hash == sha256_hex("req1"));
        CHECK(p.task_id == "t1");
        CHECK(p.split == Split::Train);
        CHECK(p.chosen_response_hash == sha256_hex("resp-success"));
        CHECK(p.chosen_record_hash == r_s.record_hash);
        CHECK(p.producer_id == "producer:p1");
        CHECK(p.judge_id == "judge:j1");
        CHECK(is_sha256_hex(p.pair_hash));
        CHECK(p.pair_hash == sha256_hex(p.canonical_json));
        CHECK(p.pair_id == p.pair_hash);
        CHECK(p.canonical_json.find("NODATA:weight-update-not-performed") != std::string::npos);
        CHECK(p.canonical_json.find("\"weight_update_performed\":false") != std::string::npos);
        // Pair only from verified evidence hashes.
        for (const auto & h : p.evidence_hashes) {
            CHECK(is_sha256_hex(h));
            CHECK(h != r_u.content_hash);
        }
        if (p.pair_type == PairType::SuccessVsControl) {
            saw_control = true;
            CHECK(p.rejected_record_hash == r_c.record_hash);
            CHECK(p.rejected_response_hash == sha256_hex("resp-control"));
            CHECK(p.rejected_failure_class == FailureClass::Timeout);
            CHECK(p.evidence_hashes.size() == 2);
            CHECK(std::find(p.evidence_hashes.begin(), p.evidence_hashes.end(), ev_success) !=
                  p.evidence_hashes.end());
            CHECK(std::find(p.evidence_hashes.begin(), p.evidence_hashes.end(), ev_control) !=
                  p.evidence_hashes.end());
        } else {
            saw_failure = true;
            CHECK(p.rejected_record_hash == r_f.record_hash);
            CHECK(p.rejected_response_hash == sha256_hex("resp-fail"));
            CHECK(p.rejected_failure_class == FailureClass::WrongAnswer);
            CHECK(std::find(p.evidence_hashes.begin(), p.evidence_hashes.end(), ev_fail) !=
                  p.evidence_hashes.end());
        }
    }
    CHECK(saw_failure);
    CHECK(saw_control);

    // Deterministic rebuild.
    std::vector<PreferencePair> pairs_again;
    CHECK(build_preference_pairs(s, cfg, pairs_again, nullptr, &detail) == Status::Ok);
    CHECK(pairs_again.size() == pairs.size());
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        CHECK(pairs_again[i].pair_hash == pairs[i].pair_hash);
    }

    // Controls can be excluded.
    PairConfig no_control = cfg;
    no_control.include_controls = false;
    std::vector<PreferencePair> only_failure;
    CHECK(build_preference_pairs(s, no_control, only_failure, nullptr, &detail) == Status::Ok);
    CHECK(only_failure.size() == 1);
    CHECK(only_failure[0].pair_type == PairType::SuccessVsFailure);

    // Judge/producer matching controls pairing.
    {
        ExperienceStore s2;
        CHECK(s2.open("", &detail) == Status::Ok);
        CHECK(s2.append(make_trace("tj", "reqj", "resp-s", OutcomeStatus::VerifiedSuccess),
                        nullptr, &detail) == Status::Ok);
        TraceRecordInput wrong_judge = make_trace("tj", "reqj", "resp-f", OutcomeStatus::VerifiedFailure,
                                                  FailureClass::WrongAnswer);
        wrong_judge.judge_id = "judge:other";
        CHECK(s2.append(wrong_judge, nullptr, &detail) == Status::Ok);
        std::vector<PreferencePair> p_judge;
        CHECK(build_preference_pairs(s2, cfg, p_judge, nullptr, &detail) == Status::NoData);
        CHECK(p_judge.empty());
        PairConfig relax = cfg;
        relax.require_same_judge = false;
        CHECK(build_preference_pairs(s2, relax, p_judge, nullptr, &detail) == Status::Ok);
        CHECK(p_judge.size() == 1);
    }

    // No eligible pairs is typed NODATA, not an empty success.
    {
        ExperienceStore s3;
        CHECK(s3.open("", &detail) == Status::Ok);
        CHECK(s3.append(make_trace("tu", "requ", "respu", OutcomeStatus::Unverified,
                                   FailureClass::None, Role::Normal, Split::Train, 1, false),
                        nullptr, &detail) == Status::Ok);
        std::vector<PreferencePair> empty_pairs;
        CHECK(build_preference_pairs(s3, cfg, empty_pairs, nullptr, &detail) == Status::NoData);
        CHECK(detail.find("no-eligible-pairs") != std::string::npos);
        CHECK(empty_pairs.empty());
    }
}

void test_capacity_rollback_versioning(const std::filesystem::path & dir) {
    const std::string path = (dir / "bounded.jsonl").string();
    std::remove(path.c_str());

    ExperienceStore s(StoreConfig{3, 1});
    std::string detail;
    CHECK(s.open(path, &detail) == Status::Ok);
    std::vector<StoredRecord> appended;
    for (int i = 0; i < 5; ++i) {
        StoredRecord out;
        const std::string task = "cap" + std::to_string(i);
        const std::string req = "capreq:" + std::to_string(i);
        const std::string resp = "capresp:" + std::to_string(i);
        CHECK(s.append(make_trace(task, req, resp, OutcomeStatus::VerifiedSuccess,
                                  FailureClass::None, Role::Normal, Split::Train,
                                  static_cast<std::uint64_t>(20 + i)),
                      &out, &detail) == Status::Ok);
        appended.push_back(out);
    }
    CHECK(s.size() == 3);
    CHECK(s.evicted_count() == 2);
    CHECK(s.base_seq() == 2);
    CHECK(s.records()[0].seq == 3);
    CHECK(s.records()[1].seq == 4);
    CHECK(s.records()[2].seq == 5);
    CHECK(s.verify().ok);
    CHECK(s.revision() >= 1);

    ExperienceStore reopened(StoreConfig{3, 1});
    CHECK(reopened.open(path, &detail) == Status::Ok);
    CHECK(reopened.size() == 3);
    CHECK(reopened.verify().ok);
    CHECK(reopened.evicted_count() == 2);
    CHECK(reopened.records()[0].seq == 3);

    // Rollback to checkpoint seq 4.
    Checkpoint cp4{appended[3].seq, appended[3].record_hash};
    CHECK(reopened.rollback(cp4, &detail) == Status::Ok);
    CHECK(reopened.size() == 2);
    CHECK(reopened.records().back().seq == 4);
    CHECK(reopened.verify().ok);
    CHECK(reopened.revision() >= 2);
    ExperienceStore reopened2(StoreConfig{3, 1});
    CHECK(reopened2.open(path, &detail) == Status::Ok);
    CHECK(reopened2.size() == 2);
    CHECK(reopened2.verify().ok);

    // Evicted checkpoint cannot be restored; wrong hash is tamper-mismatch.
    Checkpoint cp1{appended[0].seq, appended[0].record_hash};
    CHECK(reopened.rollback(cp1, &detail) == Status::NotFound);
    CHECK(detail.find("checkpoint-evicted") != std::string::npos);
    Checkpoint bad_cp{appended[3].seq, appended[2].record_hash};
    CHECK(reopened.rollback(bad_cp, &detail) == Status::Tampered);
    CHECK(detail.find("checkpoint-mismatch") != std::string::npos);
    CHECK(reopened.size() == 2);

    // Branch after rollback reuses seq 5 with valid chain.
    StoredRecord branched;
    CHECK(reopened.append(make_trace("cap-new", "capreq:new", "capresp:new",
                                     OutcomeStatus::VerifiedSuccess),
                          &branched, &detail) == Status::Ok);
    CHECK(branched.seq == 5);
    CHECK(branched.prev_hash == appended[3].record_hash);
    CHECK(reopened.verify().ok);
    ExperienceStore reopened3(StoreConfig{3, 1});
    CHECK(reopened3.open(path, &detail) == Status::Ok);
    CHECK(reopened3.size() == 3);
    CHECK(reopened3.verify().ok);

    // Rollback to base empties live records while keeping the evicted anchor.
    Checkpoint base_cp{reopened3.base_seq(), reopened3.base_hash()};
    CHECK(reopened3.rollback(base_cp, &detail) == Status::Ok);
    CHECK(reopened3.size() == 0);
    CHECK(reopened3.verify().ok);
    StoredRecord after_clear;
    CHECK(reopened3.append(make_trace("cap-after", "capreq:after", "capresp:after",
                                      OutcomeStatus::VerifiedSuccess),
                           &after_clear, &detail) == Status::Ok);
    CHECK(after_clear.seq == 3);
    CHECK(reopened3.verify().ok);
    CHECK(reopened3.open(path, &detail) == Status::Ok); // resets to disk state
    CHECK(reopened3.size() == 1);
    CHECK(reopened3.verify().ok);

    // Store version mismatch fails closed.
    const std::string v2path = (dir / "v2.jsonl").string();
    std::remove(v2path.c_str());
    ExperienceStore v2(StoreConfig{0, 2});
    CHECK(v2.open(v2path, &detail) == Status::Ok);
    CHECK(v2.append(make_trace("vt0", "vreq0", "vresp0", OutcomeStatus::VerifiedSuccess),
                    nullptr, &detail) == Status::Ok);
    CHECK(v2.store_version() == 2);
    ExperienceStore v1(StoreConfig{0, 1});
    CHECK(v1.open(v2path, &detail) == Status::UnsupportedVersion);
    CHECK(detail.find("unsupported-store-version") != std::string::npos);
    CHECK(v2.open(path, &detail) == Status::UnsupportedVersion);

    // Unsupported schema header fails closed.
    std::string raw = read_file(path);
    const std::string schema_needle = "\"schema\":1";
    const std::size_t spos = raw.find(schema_needle);
    CHECK(spos != std::string::npos);
    raw.replace(spos, schema_needle.size(), "\"schema\":9");
    const std::string bad_schema = (dir / "bad_schema.jsonl").string();
    CHECK(write_file(bad_schema, raw));
    ExperienceStore bs(StoreConfig{3, 1});
    CHECK(bs.open(bad_schema, &detail) == Status::UnsupportedVersion);
    CHECK(detail.find("unsupported-schema") != std::string::npos);
}

void test_curriculum_and_plan() {
    ExperienceStore s;
    std::string detail;
    CHECK(s.open("", &detail) == Status::Ok);

    const FailureClass classes[3] = {
        FailureClass::WrongAnswer, FailureClass::Timeout, FailureClass::ToolError};
    for (int i = 0; i < 6; ++i) {
        const std::string task = "cur" + std::to_string(i);
        const std::string req = "curreq:" + std::to_string(i);
        CHECK(s.append(make_trace(task, req, "curresp:s" + std::to_string(i),
                                  OutcomeStatus::VerifiedSuccess, FailureClass::None,
                                  Role::Normal, Split::Train,
                                  static_cast<std::uint64_t>(30 + i)),
                      nullptr, &detail) == Status::Ok);
        CHECK(s.append(make_trace(task, req, "curresp:f" + std::to_string(i),
                                  OutcomeStatus::VerifiedFailure, classes[i % 3],
                                  Role::Normal, Split::Train,
                                  static_cast<std::uint64_t>(30 + i)),
                      nullptr, &detail) == Status::Ok);
    }
    // Add one control pair for a seventh task.
    CHECK(s.append(make_trace("cur-control", "curreq:c", "curresp:cs",
                              OutcomeStatus::VerifiedSuccess, FailureClass::None,
                              Role::Normal, Split::Train, 50),
                  nullptr, &detail) == Status::Ok);
    CHECK(s.append(make_trace("cur-control", "curreq:c", "curresp:cf",
                              OutcomeStatus::VerifiedFailure, FailureClass::Timeout,
                              Role::Control, Split::Train, 50),
                  nullptr, &detail) == Status::Ok);

    std::vector<PreferencePair> pairs;
    CHECK(build_preference_pairs(s, PairConfig{}, pairs, nullptr, &detail) == Status::Ok);
    CHECK(pairs.size() == 7);
    CHECK(is_sha256_hex(pairs[0].pair_hash));

    CurriculumConfig cfg;
    cfg.seed = 42;
    cfg.stage = CurriculumStage::HashShuffled;
    CurriculumBatch b1, b2;
    CHECK(build_curriculum(pairs, cfg, b1, &detail) == Status::Ok);
    CHECK(build_curriculum(pairs, cfg, b2, &detail) == Status::Ok);
    CHECK(b1.pairs.size() == 7);
    CHECK(b1.batch_hash == b2.batch_hash);
    CHECK(b1.canonical_json == b2.canonical_json);
    CHECK(b1.batch_hash == sha256_hex(b1.canonical_json));
    CHECK(b1.canonical_json.find("NODATA:weight-update-not-performed") != std::string::npos);

    // Input order independence.
    std::vector<PreferencePair> reversed(pairs.rbegin(), pairs.rend());
    CurriculumBatch b_rev;
    CHECK(build_curriculum(reversed, cfg, b_rev, &detail) == Status::Ok);
    CHECK(b_rev.batch_hash == b1.batch_hash);
    for (std::size_t i = 0; i < b1.pairs.size(); ++i) {
        CHECK(b_rev.pairs[i].pair_hash == b1.pairs[i].pair_hash);
    }

    // Different seed produces a different deterministic ordering/batch.
    CurriculumConfig cfg2 = cfg;
    cfg2.seed = 43;
    CurriculumBatch b_seed;
    CHECK(build_curriculum(pairs, cfg2, b_seed, &detail) == Status::Ok);
    CHECK(b_seed.batch_hash != b1.batch_hash);

    // Offset + limit slice the deterministic order.
    CurriculumConfig cfg_slice = cfg;
    cfg_slice.offset = 2;
    cfg_slice.limit = 3;
    CurriculumBatch sliced;
    CHECK(build_curriculum(pairs, cfg_slice, sliced, &detail) == Status::Ok);
    CHECK(sliced.pairs.size() == 3);
    for (std::size_t i = 0; i < 3; ++i) {
        CHECK(sliced.pairs[i].pair_hash == b1.pairs[2 + i].pair_hash);
    }

    // Controls can be excluded from the batch.
    CurriculumConfig cfg_nc = cfg;
    cfg_nc.allow_control = false;
    CurriculumBatch no_control;
    CHECK(build_curriculum(pairs, cfg_nc, no_control, &detail) == Status::Ok);
    CHECK(no_control.pairs.size() == 6);
    for (const auto & p : no_control.pairs) {
        CHECK(p.pair_type == PairType::SuccessVsFailure);
    }

    // RecentFirst is deterministic and starts with highest epoch pairs.
    CurriculumConfig cfg_recent = cfg;
    cfg_recent.stage = CurriculumStage::RecentFirst;
    CurriculumBatch recent;
    CHECK(build_curriculum(pairs, cfg_recent, recent, &detail) == Status::Ok);
    CHECK(recent.pairs.front().epoch >= recent.pairs.back().epoch);

    // FailureBalanced is deterministic and complete.
    CurriculumConfig cfg_bal = cfg;
    cfg_bal.stage = CurriculumStage::FailureBalanced;
    CurriculumBatch bal1, bal2;
    CHECK(build_curriculum(pairs, cfg_bal, bal1, &detail) == Status::Ok);
    CHECK(build_curriculum(pairs, cfg_bal, bal2, &detail) == Status::Ok);
    CHECK(bal1.pairs.size() == 7);
    CHECK(bal1.batch_hash == bal2.batch_hash);

    // Epoch range filter + empty selection typed NODATA.
    CurriculumConfig cfg_range = cfg;
    cfg_range.use_epoch_range = true;
    cfg_range.epoch_min = 1000;
    cfg_range.epoch_max = 2000;
    CurriculumBatch none;
    CHECK(build_curriculum(pairs, cfg_range, none, &detail) == Status::NoData);
    CHECK(detail.find("empty-curriculum") != std::string::npos);
    CHECK(none.pairs.empty());

    CurriculumConfig cfg_offset = cfg;
    cfg_offset.offset = 99;
    CHECK(build_curriculum(pairs, cfg_offset, none, &detail) == Status::NoData);

    std::vector<PreferencePair> no_pairs;
    CHECK(build_curriculum(no_pairs, cfg, none, &detail) == Status::NoData);

    // Export-only plan: deterministic, sealed, explicitly no weight update.
    TrainingPlan plan1, plan2;
    CHECK(make_training_plan(pairs, 7, 1234, plan1, &detail) == Status::Ok);
    CHECK(make_training_plan(reversed, 7, 1234, plan2, &detail) == Status::Ok);
    CHECK(plan1.weight_update_performed == false);
    CHECK(plan1.pair_count == 7);
    CHECK(plan1.plan_hash == plan2.plan_hash);
    CHECK(plan1.canonical_json == plan2.canonical_json);
    CHECK(plan1.plan_hash == sha256_hex(plan1.canonical_json));
    CHECK(plan1.canonical_json.find("\"weight_update_performed\":false") != std::string::npos);
    CHECK(plan1.canonical_json.find("NODATA:weight-update-not-performed") != std::string::npos);
    CHECK(plan1.canonical_json.find("does not update model weights") != std::string::npos);
    TrainingPlan plan_empty;
    CHECK(make_training_plan({}, 7, 1234, plan_empty, &detail) == Status::NoData);
    CHECK(detail.find("no-pairs") != std::string::npos);
}

// -----------------------------------------------------------------------------
// Toy synthetic self-improvement comparison vs a no-replay control.
// The replay learner only counts which response hash is preferred by pairs.
// It is deliberately tiny and classical; any gain claim requires delta > 0.
// -----------------------------------------------------------------------------

struct ToyResult {
    double baseline_accuracy = 0.0;
    double replay_accuracy = 0.0;
    double delta = 0.0;
    bool claimed_gain = false;
};

std::string action_hash(const char * action) {
    return sha256_hex(std::string("toy-action:") + action);
}

// Pairs teach either B-over-A (informative) or balanced A/B (noise).
void build_toy_store(bool informative, ExperienceStore & s) {
    std::string detail;
    CHECK(s.open("", &detail) == Status::Ok);
    const char * a = "A";
    const char * b = "B";
    const int tasks = 4;
    for (int i = 0; i < tasks; ++i) {
        const std::string task = "toy" + std::to_string(i);
        const std::string req = "toyreq:" + std::to_string(i);
        bool prefer_b = informative ? true : (i % 2 == 0);
        const char * chosen_action = prefer_b ? b : a;
        const char * rejected_action = prefer_b ? a : b;
        TraceRecordInput good = make_trace(task, req,
                                           std::string("toy-resp:") + chosen_action,
                                           OutcomeStatus::VerifiedSuccess,
                                           FailureClass::None, Role::Normal, Split::Train,
                                           static_cast<std::uint64_t>(100 + i));
        // Use action hashes as response hashes for the toy policy.
        good.response_hash = action_hash(chosen_action);
        good.outcome.verifier_ref = "verifier:run:" + task + ":ok";
        good.evidence[0].id = "ev:" + task + ":ok";
        good.evidence[0].content_sha256 = sha256_hex("toy-evidence:" + task + ":ok");
        good.evidence[0].source_ref = "synthetic/" + task;
        good.citations.clear();

        TraceRecordInput bad = make_trace(task, req,
                                          std::string("toy-resp:") + rejected_action,
                                          OutcomeStatus::VerifiedFailure,
                                          FailureClass::WrongAnswer, Role::Normal, Split::Train,
                                          static_cast<std::uint64_t>(100 + i));
        bad.response_hash = action_hash(rejected_action);
        bad.outcome.verifier_ref = "verifier:run:" + task + ":fail";
        bad.evidence[0].id = "ev:" + task + ":fail";
        bad.evidence[0].content_sha256 = sha256_hex("toy-evidence:" + task + ":fail");
        bad.evidence[0].source_ref = "synthetic/" + task;
        bad.citations.clear();

        CHECK(s.append(good, nullptr, &detail) == Status::Ok);
        CHECK(s.append(bad, nullptr, &detail) == Status::Ok);
    }
}

ToyResult run_toy(ExperienceStore & s, bool informative_eval,
                  const std::string & eval_correct_action) {
    std::string detail;
    std::vector<PreferencePair> pairs;
    const Status st = build_preference_pairs(s, PairConfig{}, pairs, nullptr, &detail);
    CHECK(st == Status::Ok || st == Status::NoData);

    const std::string act_a = action_hash("A");
    const std::string act_b = action_hash("B");
    std::map<std::string, int> score;
    score[act_a] = 0;
    score[act_b] = 0;
    for (const auto & p : pairs) {
        if (score.count(p.chosen_response_hash)) score[p.chosen_response_hash] += 1;
        if (score.count(p.rejected_response_hash)) score[p.rejected_response_hash] -= 1;
    }
    // No-replay baseline always picks A; replay picks max score with tie -> A.
    std::string replay_choice = act_a;
    if (score[act_b] > score[act_a]) replay_choice = act_b;

    // Synthetic held-out eval cases (fresh tasks, not in the store).
    const int eval_cases = 8;
    int baseline_correct = 0;
    int replay_correct = 0;
    for (int i = 0; i < eval_cases; ++i) {
        (void)i;
        if (std::string("A") == eval_correct_action) ++baseline_correct;
        if (replay_choice == action_hash(eval_correct_action.c_str())) ++replay_correct;
    }
    (void)informative_eval;

    ToyResult res;
    res.baseline_accuracy = static_cast<double>(baseline_correct) / eval_cases;
    res.replay_accuracy = static_cast<double>(replay_correct) / eval_cases;
    res.delta = res.replay_accuracy - res.baseline_accuracy;
    res.claimed_gain = res.delta > 1e-9;
    return res;
}

void test_toy_self_improvement() {
    // Informative traces: replay learns B over A, beating the A-only baseline.
    {
        ExperienceStore s;
        build_toy_store(true, s);
        ToyResult r = run_toy(s, true, "B");
        std::printf("toy informative: baseline=%.3f replay=%.3f delta=%+.3f claimed_gain=%s\n",
                    r.baseline_accuracy, r.replay_accuracy, r.delta,
                    r.claimed_gain ? "true" : "false");
        CHECK(std::fabs(r.baseline_accuracy - 0.0) < 1e-12);
        CHECK(std::fabs(r.replay_accuracy - 1.0) < 1e-12);
        CHECK(r.delta > 0.0);
        CHECK(r.claimed_gain);
    }

    // Balanced contradictory pairs: scores tie, replay equals no-replay control.
    {
        ExperienceStore s;
        build_toy_store(false, s);
        ToyResult r = run_toy(s, false, "A");
        std::printf("toy balanced-control: baseline=%.3f replay=%.3f delta=%+.3f claimed_gain=%s\n",
                    r.baseline_accuracy, r.replay_accuracy, r.delta,
                    r.claimed_gain ? "true" : "false");
        CHECK(std::fabs(r.baseline_accuracy - 1.0) < 1e-12);
        CHECK(std::fabs(r.replay_accuracy - 1.0) < 1e-12);
        CHECK(std::fabs(r.delta) < 1e-12);
        CHECK(!r.claimed_gain);
    }

    // Empty experience store: replay falls back to baseline, honest no gain.
    {
        ExperienceStore s;
        std::string detail;
        CHECK(s.open("", &detail) == Status::Ok);
        ToyResult r = run_toy(s, false, "A");
        std::printf("toy empty-store: baseline=%.3f replay=%.3f delta=%+.3f claimed_gain=%s\n",
                    r.baseline_accuracy, r.replay_accuracy, r.delta,
                    r.claimed_gain ? "true" : "false");
        CHECK(std::fabs(r.delta) < 1e-12);
        CHECK(!r.claimed_gain);
    }
}

} // namespace

int main() {
    const std::filesystem::path dir =
        std::filesystem::path("/tmp/opencode/r122") /
        ("test_experience_store_" + std::to_string(static_cast<long>(::getpid())));
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    CHECK(!ec);

    test_sha_and_redaction();
    test_store_chain_and_tamper(dir);
    test_rights_privacy_and_outcomes();
    test_dedup_contamination_and_pairs();
    test_capacity_rollback_versioning(dir);
    test_curriculum_and_plan();
    test_toy_self_improvement();

    std::filesystem::remove_all(dir, ec);
    std::printf("experience_store checks=%d failures=%d\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
