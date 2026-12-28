// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module program_synthesis; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// R176 program synthesis prototype tests.
// All fixtures below are SYNTHETIC hand-written examples, not model output.

#include "cyber_llama/program_synthesis.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace ps = cyber_llama::program_synthesis;

namespace {

int g_failures = 0;
int g_checks = 0;

#define CHECK(condition)                                                      \
    do {                                                                      \
        ++g_checks;                                                           \
        if (!(condition)) {                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__,       \
                         #condition);                                         \
            ++g_failures;                                                     \
        }                                                                     \
    } while (false)

ps::Problem make_problem(std::vector<ps::Example> train,
                         std::vector<ps::Example> heldout) {
    ps::Problem problem;
    problem.train = std::move(train);
    problem.heldout = std::move(heldout);
    return problem;
}

ps::Example example(ps::Value input, ps::Value expected) {
    ps::Example out;
    out.input = std::move(input);
    out.expected = std::move(expected);
    return out;
}

void test_sha256_vectors() {
    CHECK(ps::sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(ps::sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

void test_value_and_status_helpers() {
    CHECK(ps::make_int(3) == ps::make_int(3));
    CHECK(ps::make_int(3) != ps::make_int(4));
    CHECK(ps::make_str("a") != ps::make_int(1));
    CHECK(ps::make_seq_int({1, 2}) == ps::make_seq_int({1, 2}));
    CHECK(ps::make_seq_int({1, 2}) != ps::make_seq_int({2, 1}));
    CHECK(ps::make_bool(true) == ps::make_bool(true));
    CHECK(std::string(ps::type_name(ps::Type::SeqInt)) == "seq<int>");
    CHECK(std::string(ps::status_token(ps::Status::RedTamper)) ==
          "RED:tamper");
    CHECK(std::string(ps::status_token(ps::Status::NoDataAmbiguous)) ==
          "NODATA:ambiguous");
    CHECK(ps::status_is_red(ps::Status::RedHoldoutFail));
    CHECK(ps::status_is_nodata(ps::Status::NoDataBudget));
    CHECK(ps::status_is_ok(ps::Status::Ok));
    CHECK(std::string(ps::execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(ps::search_mode_name(ps::SearchMode::Enumerative)) ==
          "enumerative");
}

void test_arithmetic_synthesis() {
    ps::Problem problem = make_problem(
        {example(ps::make_int(0), ps::make_int(1)),
         example(ps::make_int(1), ps::make_int(2)),
         example(ps::make_int(2), ps::make_int(3))},
        {example(ps::make_int(3), ps::make_int(4))});
    problem.options.limits.max_program_nodes = 4u;

    const ps::Certificate certificate = ps::synthesize(problem);
    CHECK(certificate.status == ps::Status::Ok);
    CHECK(certificate.found);
    CHECK(certificate.program_text == "add(x,1)");
    CHECK(certificate.program_size == 3u);
    CHECK(certificate.program_depth == 2u);
    CHECK(certificate.verified_train == 3u);
    CHECK(certificate.verified_heldout == 1u);
    CHECK(certificate.equivalent_programs >= 1u);
    CHECK(!certificate.infinite_domain_proven);
    CHECK(certificate.claim == "finite-example-domain-only");
    CHECK(certificate.stats.pruned_equivalent > 0u);
    CHECK(ps::verify_certificate(certificate) == ps::Status::Ok);
}

void test_sequence_synthesis() {
    ps::Problem problem = make_problem(
        {example(ps::make_seq_int({1, 2}), ps::make_seq_int({2, 1})),
         example(ps::make_seq_int({3, 1, 2}), ps::make_seq_int({2, 1, 3}))},
        {example(ps::make_seq_int({2, 2}), ps::make_seq_int({2, 2}))});
    problem.options.limits.max_program_nodes = 3u;

    const ps::Certificate certificate = ps::synthesize(problem);
    CHECK(certificate.status == ps::Status::Ok);
    CHECK(certificate.program_text == "reverse(x)");
}

void test_string_synthesis() {
    ps::Problem problem = make_problem(
        {example(ps::make_str("ab"), ps::make_str("ba")),
         example(ps::make_str("abc"), ps::make_str("cba"))},
        {example(ps::make_str("a"), ps::make_str("a"))});
    problem.options.limits.max_program_nodes = 2u;

    const ps::Certificate certificate = ps::synthesize(problem);
    CHECK(certificate.status == ps::Status::Ok);
    CHECK(certificate.program_text == "rev(x)");
}

void test_map_lambda_synthesis() {
    ps::Problem problem = make_problem(
        {example(ps::make_seq_int({1, 2}), ps::make_seq_int({2, 3})),
         example(ps::make_seq_int({3}), ps::make_seq_int({4}))},
        {example(ps::make_seq_int({}), ps::make_seq_int({}))});
    problem.options.limits.max_program_nodes = 5u;

    const ps::Certificate certificate = ps::synthesize(problem);
    CHECK(certificate.status == ps::Status::Ok);
    CHECK(certificate.program_size == 5u);
    CHECK(certificate.program_text.rfind("map(x,", 0u) == 0u);
    CHECK(certificate.program_text.find('$') != std::string::npos);
}

void test_overfit_candidate_rejected_by_holdout() {
    ps::Problem problem = make_problem(
        {example(ps::make_int(0), ps::make_int(0)),
         example(ps::make_int(1), ps::make_int(1))},
        {example(ps::make_int(2), ps::make_int(5))});
    problem.options.limits.max_program_nodes = 3u;

    const ps::Certificate certificate = ps::synthesize(problem);
    CHECK(certificate.status == ps::Status::RedHoldoutFail);
    CHECK(!certificate.found);
    CHECK(!certificate.refutations.empty());
    if (!certificate.refutations.empty()) {
        CHECK(certificate.refutations[0].program_text == "x");
        CHECK(certificate.refutations[0].input == ps::make_int(2));
        CHECK(certificate.refutations[0].expected == ps::make_int(5));
        CHECK(certificate.refutations[0].actual == ps::make_int(2));
        CHECK(certificate.refutations[0].reason == "mismatch");
    }
    CHECK(std::string(ps::status_token(certificate.status)) ==
          "RED:holdout-fail");
}

void test_ambiguous_examples() {
    ps::Problem problem = make_problem(
        {example(ps::make_str(""), ps::make_str("a")),
         example(ps::make_str("a"), ps::make_str("aa"))},
        {example(ps::make_str("aa"), ps::make_str("aaa"))});
    problem.options.limits.max_program_nodes = 3u;

    const ps::Certificate certificate = ps::synthesize(problem);
    CHECK(certificate.status == ps::Status::NoDataAmbiguous);
    CHECK(!certificate.found);
    CHECK(certificate.program_text == "concat(x,\"a\")");
}

void test_insufficient_examples() {
    ps::Problem one_train = make_problem(
        {example(ps::make_int(0), ps::make_int(1))},
        {example(ps::make_int(1), ps::make_int(2))});
    CHECK(ps::synthesize(one_train).status ==
          ps::Status::NoDataInsufficientExamples);

    ps::Problem no_heldout = make_problem(
        {example(ps::make_int(0), ps::make_int(1)),
         example(ps::make_int(1), ps::make_int(2))},
        {});
    CHECK(ps::synthesize(no_heldout).status ==
          ps::Status::NoDataInsufficientExamples);
}

void test_empty_examples() {
    ps::Problem problem;
    const ps::Certificate certificate = ps::synthesize(problem);
    CHECK(certificate.status == ps::Status::NoDataEmpty);
    CHECK(!certificate.types_known);
}

void test_invalid_examples() {
    ps::Problem problem = make_problem(
        {example(ps::make_int(0), ps::make_int(1)),
         example(ps::make_str("a"), ps::make_int(2))},
        {example(ps::make_int(2), ps::make_int(3))});
    CHECK(ps::synthesize(problem).status == ps::Status::NoDataInvalid);
}

void test_json_limit() {
    ps::Problem problem = make_problem(
        {example(ps::make_int(0), ps::make_int(1)),
         example(ps::make_int(1), ps::make_int(2))},
        {example(ps::make_int(2), ps::make_int(3))});
    problem.options.limits.max_program_nodes = 3u;
    problem.options.limits.max_json_bytes = 64u;
    const ps::Certificate certificate = ps::synthesize(problem);
    CHECK(certificate.status == ps::Status::NoDataInvalid);
    CHECK(certificate.reason == "json-limit");
}

void test_budget_exhausted() {
    ps::Problem problem = make_problem(
        {example(ps::make_int(0), ps::make_int(1)),
         example(ps::make_int(1), ps::make_int(2))},
        {example(ps::make_int(2), ps::make_int(3))});
    problem.options.limits.max_program_nodes = 4u;
    problem.options.limits.max_generated = 1u;

    const ps::Certificate certificate = ps::synthesize(problem);
    CHECK(certificate.status == ps::Status::NoDataBudget);
    CHECK(certificate.stats.truncated);
}

void test_depth_guard() {
    ps::Problem problem = make_problem(
        {example(ps::make_int(0), ps::make_int(1)),
         example(ps::make_int(1), ps::make_int(2))},
        {example(ps::make_int(2), ps::make_int(3))});
    problem.options.limits.max_program_nodes = 4u;
    problem.options.limits.max_depth = 1u;

    const ps::Certificate certificate = ps::synthesize(problem);
    CHECK(certificate.status == ps::Status::NoDataLimit);
    CHECK(certificate.stats.depth_limit_hit);
}

void test_tamper_and_determinism() {
    ps::Problem problem = make_problem(
        {example(ps::make_int(0), ps::make_int(1)),
         example(ps::make_int(1), ps::make_int(2)),
         example(ps::make_int(2), ps::make_int(3))},
        {example(ps::make_int(3), ps::make_int(4))});
    problem.options.limits.max_program_nodes = 4u;

    const ps::Certificate first = ps::synthesize(problem);
    const ps::Certificate second = ps::synthesize(problem);
    CHECK(first.status == ps::Status::Ok);
    CHECK(ps::certificate_json(first) == ps::certificate_json(second));
    CHECK(first.receipt_sha256 == second.receipt_sha256);

    const std::string json = ps::certificate_json(first);
    CHECK(ps::verify_certificate_json(json) == ps::Status::Ok);
    CHECK(ps::verify_certificate_json("{}") == ps::Status::NoDataInvalid);

    std::string tampered = json;
    const size_t position = tampered.find("add(x,1)");
    CHECK(position != std::string::npos);
    if (position != std::string::npos) {
        tampered.replace(position, 8u, "add(x,2)");
        CHECK(ps::verify_certificate_json(tampered) ==
              ps::Status::RedTamper);
    }

    ps::Certificate mutated = first;
    mutated.program_text = "add(x,2)";
    CHECK(ps::verify_certificate(mutated) == ps::Status::RedTamper);

    ps::Certificate unsealed = first;
    unsealed.receipt_sha256.clear();
    CHECK(ps::verify_certificate(unsealed) == ps::Status::NoDataInvalid);
}

void test_matched_control() {
    ps::Problem problem = make_problem(
        {example(ps::make_int(0), ps::make_int(1)),
         example(ps::make_int(1), ps::make_int(2)),
         example(ps::make_int(2), ps::make_int(3))},
        {example(ps::make_int(3), ps::make_int(4))});
    problem.options.limits.max_program_nodes = 4u;

    const ps::Certificate random_a =
        ps::run_control(problem, ps::SearchMode::RandomUniform, 12345u);
    const ps::Certificate random_b =
        ps::run_control(problem, ps::SearchMode::RandomUniform, 12345u);
    CHECK(random_a.mode == ps::SearchMode::RandomUniform);
    CHECK(ps::certificate_json(random_a) == ps::certificate_json(random_b));
    CHECK(random_a.receipt_sha256 == random_b.receipt_sha256);
    CHECK(random_a.status == ps::Status::Ok ||
          random_a.status == ps::Status::RedHoldoutFail ||
          random_a.status == ps::Status::NoDataBudget);
    if (random_a.status == ps::Status::Ok) {
        CHECK(random_a.verified_heldout == 1u);
    }

    const ps::Certificate enumerative =
        ps::run_control(problem, ps::SearchMode::Enumerative);
    CHECK(enumerative.status == ps::Status::Ok);
    CHECK(enumerative.program_text == "add(x,1)");
}

} // namespace

int main() {
    std::printf("SYNTHETIC program-synthesis tests (R176)\n");
    test_sha256_vectors();
    test_value_and_status_helpers();
    test_arithmetic_synthesis();
    test_sequence_synthesis();
    test_string_synthesis();
    test_map_lambda_synthesis();
    test_overfit_candidate_rejected_by_holdout();
    test_ambiguous_examples();
    test_insufficient_examples();
    test_empty_examples();
    test_invalid_examples();
    test_json_limit();
    test_budget_exhausted();
    test_depth_guard();
    test_tamper_and_determinism();
    test_matched_control();
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
