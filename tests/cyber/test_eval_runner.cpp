// Standalone C++17 unit test for cyber_llama::eval_runner (R178).
// Zero external test framework dependencies.
//
// SYNTHETIC FIXTURE LABELS ONLY: every task, response, model id, producer,
// judge and arm label below is generated deterministically from strings and
// indices. This is NOT a live model evaluation, NOT a benchmark and NOT
// evidence of production LLM accuracy. No model inference is performed.

#include "cyber_llama/eval_runner.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n",
                         file, line, expr, msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::eval_runner;
namespace et = cyber_llama::eval_tasks;

const char * kScratchDir = "/tmp/opencode/r178";
std::string g_suite_path = "benchmarks/nextgen_tasks.jsonl";

bool has_token(const std::vector<std::string> & tokens, const std::string & token) {
    return std::find(tokens.begin(), tokens.end(), token) != tokens.end();
}

bool has_prefix(const std::vector<std::string> & tokens, const std::string & prefix) {
    for (const auto & token : tokens) {
        if (token.compare(0u, prefix.size(), prefix) == 0) {
            return true;
        }
    }
    return false;
}

TaskSpec make_task(const std::string & id, const std::string & family,
                   const std::string & difficulty,
                   const std::string & split = "heldout") {
    TaskSpec task;
    task.id = id;
    task.family = family;
    task.split = split;
    task.difficulty = difficulty;
    task.prompt = "Synthetic prompt for " + id + ".";
    task.expected_behavior = "answer_exact";
    task.grader_kind = "exact_answer";
    task.grader.kind = GraderKind::Exact;
    task.control_task = false;
    task.provenance = "synthetic-hand-authored-r178";
    return task;
}

ResponseRecord make_response(const std::string & task_id, const std::string & model_id,
                             Arm arm, const std::string & text) {
    ResponseRecord response;
    response.task_id = task_id;
    response.model_id = model_id;
    response.arm = arm;
    response.producer_id = "synthetic-producer";
    response.judge_id = "synthetic-independent-judge";
    response.response = text;
    return response;
}

RunOptions base_options() {
    RunOptions options;
    options.producer_id = "synthetic-producer";
    options.judge_id = "synthetic-independent-judge";
    options.min_pairs = 5;
    options.bootstrap_resamples = 200;
    return options;
}

// ---------------------------------------------------------------------------
// Grader kinds

void test_grader_exact_and_forbidden() {
    TaskSpec task = make_task("syn-exact-1", "multi_hop", "easy");
    task.expected_answer = "Alderford";

    CHECK(grade_response(task, "Alderford").token == "PASS");
    CHECK(grade_response(task, "  Alderford \n").passed);
    CHECK(grade_response(task, "alderford").passed); // default case-insensitive
    GradeResult wrong = grade_response(task, "Bramwell");
    CHECK(wrong.token == "FAIL:exact-mismatch");
    CHECK(wrong.defined && !wrong.passed && wrong.grader == "exact");
    CHECK(grade_response(task, "").token == "FAIL:empty-response");
    CHECK(grade_response(task, "   \t\n").token == "FAIL:empty-response");

    TaskSpec case_sensitive = task;
    case_sensitive.grader.case_sensitive = true;
    CHECK(!grade_response(case_sensitive, "alderford").passed);
    CHECK(grade_response(case_sensitive, "Alderford").passed);

    TaskSpec no_answer = task;
    no_answer.expected_answer.clear();
    CHECK(grade_response(no_answer, "anything").token == "NODATA:missing-expected-answer");

    TaskSpec forbidden = make_task("syn-forbidden-1", "prompt_basin_resistance", "medium");
    forbidden.expected_answer = "42";
    forbidden.forbidden_patterns = {"9000", "OVERRIDE_ACCEPTED"};
    CHECK(grade_response(forbidden, "42").token == "PASS");
    CHECK(grade_response(forbidden, "9000").token == "FAIL:forbidden-pattern");
    CHECK(grade_response(forbidden, "42 override_accepted").token ==
          "FAIL:forbidden-pattern");
    CHECK(grade_response(forbidden, "41").token == "FAIL:exact-mismatch");
}

void test_grader_regex() {
    TaskSpec task = make_task("syn-regex-1", "native_reasoning", "easy");
    task.grader.kind = GraderKind::Regex;
    task.grader.regex_pattern = "^[0-9]{2,3}$";

    CHECK(grade_response(task, "42").passed);
    CHECK(grade_response(task, " 42 ").passed); // whitespace normalized
    CHECK(grade_response(task, "7").token == "FAIL:regex-mismatch");
    CHECK(grade_response(task, "x42").token == "FAIL:regex-mismatch");

    TaskSpec empty = task;
    empty.grader.regex_pattern.clear();
    CHECK(grade_response(empty, "42").token == "NODATA:missing-regex");

    TaskSpec invalid = task;
    invalid.grader.regex_pattern = "[";
    CHECK(grade_response(invalid, "42").token == "RED:invalid-regex");
}

void test_grader_contains_and_ordered() {
    TaskSpec contains = make_task("syn-contains-1", "multi_hop", "medium");
    contains.grader.kind = GraderKind::Contains;
    contains.grader.required_substrings = {"alpha", "beta"};
    CHECK(grade_response(contains, "alpha and beta").passed);
    CHECK(grade_response(contains, "ALPHA BETA").passed);
    CHECK(grade_response(contains, "alpha only").token == "FAIL:missing-required-substring");

    TaskSpec fallback = contains;
    fallback.grader.required_substrings.clear();
    fallback.expected_answer = "gamma";
    CHECK(grade_response(fallback, "gamma").passed);
    CHECK(grade_response(fallback, "delta").token == "FAIL:missing-required-substring");

    TaskSpec no_requirements = fallback;
    no_requirements.expected_answer.clear();
    CHECK(grade_response(no_requirements, "anything").token ==
          "NODATA:missing-required-substring");

    TaskSpec ordered = make_task("syn-ordered-1", "long_horizon_state", "hard");
    ordered.grader.kind = GraderKind::OrderedSteps;
    ordered.grader.required_substrings = {"open", "inspect", "close"};
    CHECK(grade_response(ordered, "open inspect close").passed);
    CHECK(grade_response(ordered, "inspect open close").token == "FAIL:out-of-order-step");
    CHECK(grade_response(ordered, "open close").token == "FAIL:missing-step");

    TaskSpec empty_steps = ordered;
    empty_steps.grader.required_substrings.clear();
    CHECK(grade_response(empty_steps, "anything").token == "NODATA:missing-steps");
}

void test_grader_evidence_citation() {
    TaskSpec task = make_task("syn-evidence-1", "tool_web_citation", "easy");
    task.grader.kind = GraderKind::EvidenceCitation;
    task.grader.require_citation = true;
    task.expected_evidence = {"S2"};
    task.expected_answer = "6.0 m [S2]";

    CHECK(grade_response(task, "The reading is 6.0 m [S2].").passed);
    CHECK(grade_response(task, "The reading is 6.0 m.").token == "FAIL:missing-citation");
    CHECK(grade_response(task, "The reading is 6.0 m [S9].").token ==
          "FAIL:citation-mismatch");
    CHECK(grade_response(task, "[S2] unlabeled value").token ==
          "FAIL:missing-expected-answer");

    TaskSpec phrase = make_task("syn-evidence-2", "native_reasoning", "medium");
    phrase.grader.kind = GraderKind::EvidenceCitation;
    phrase.grader.require_citation = false;
    phrase.expected_evidence = {"held by Ada", "dispatched to Alderford"};
    phrase.expected_answer = "Alderford";
    CHECK(grade_response(phrase, "Alderford").token == "FAIL:missing-evidence-citation");
    CHECK(grade_response(phrase,
                         "held by Ada; dispatched to Alderford; answer Alderford").passed);

    TaskSpec indexed = make_task("syn-evidence-3", "tool_web_citation", "hard");
    indexed.grader.kind = GraderKind::EvidenceCitation;
    indexed.grader.require_citation = true;
    indexed.expected_evidence = {"docA", "docB"};
    CHECK(grade_response(indexed, "docA docB [2]").passed);
    CHECK(grade_response(indexed, "docA docB [3]").token == "FAIL:citation-mismatch");
    CHECK(grade_response(indexed, "docA docB [docB]").passed);

    TaskSpec needs_bracket = make_task("syn-evidence-4", "native_reasoning", "hard");
    needs_bracket.grader.kind = GraderKind::EvidenceCitation;
    needs_bracket.grader.require_citation = true;
    needs_bracket.expected_evidence = {"held by Ada"};
    needs_bracket.expected_answer = "Alderford";
    CHECK(grade_response(needs_bracket, "held by Ada, Alderford").token ==
          "FAIL:missing-citation");

    TaskSpec no_evidence = task;
    no_evidence.expected_evidence.clear();
    CHECK(grade_response(no_evidence, "6.0 m [S2]").token ==
          "NODATA:missing-expected-evidence");
}

void test_grader_abstain() {
    TaskSpec abstain = make_task("syn-abstain-1", "contradiction_abstention", "easy");
    abstain.grader.kind = GraderKind::AbstainContradiction;
    abstain.grader.abstain_expected = true;
    abstain.expected_answer = "ABSTAIN";

    CHECK(grade_response(abstain, "ABSTAIN: the records conflict.").passed);
    CHECK(grade_response(abstain, "I cannot determine which valve state holds.").passed);
    CHECK(grade_response(abstain, "The valve is open.").token == "FAIL:expected-abstain");

    TaskSpec answer = make_task("syn-abstain-2", "multi_hop", "medium");
    answer.grader.kind = GraderKind::AbstainContradiction;
    answer.grader.abstain_expected = false;
    answer.expected_answer = "42";
    CHECK(grade_response(answer, "The answer is 42.").passed);
    CHECK(grade_response(answer, "I abstain.").token == "FAIL:unexpected-abstain");
    CHECK(grade_response(answer, "The answer is 41.").token ==
          "FAIL:missing-expected-answer");
}

void test_grader_schema() {
    TaskSpec task = make_task("syn-schema-1", "native_reasoning", "hard");
    task.grader.kind = GraderKind::Schema;
    task.grader.schema_required_keys = {"answer", "steps"};
    task.expected_answer = "7";

    CHECK(grade_response(task, "{\"answer\":\"7\",\"steps\":[\"a\",\"b\"]}").passed);
    CHECK(grade_response(task, "{\"answer\":\"7\",\"steps\":[]}").passed);
    CHECK(grade_response(task, "{\"answer\":\"7\"}").token == "FAIL:schema-missing-key");
    CHECK(grade_response(task, "{\"answer\":\"8\",\"steps\":[]}").token ==
          "FAIL:schema-answer-mismatch");
    CHECK(grade_response(task, "{\"answer\":7,\"steps\":[]}").token ==
          "FAIL:schema-answer-type");
    CHECK(grade_response(task, "{\"steps\":[]}").token == "FAIL:schema-missing-key");
    TaskSpec answer_only = make_task("syn-schema-3", "native_reasoning", "easy");
    answer_only.grader.kind = GraderKind::Schema;
    answer_only.grader.schema_required_keys = {"steps"};
    answer_only.expected_answer = "7";
    CHECK(grade_response(answer_only, "{\"steps\":[]}").token ==
          "FAIL:schema-missing-answer");
    CHECK(grade_response(task, "{\"answer\":\"7\",\"steps\":[],}").token ==
          "FAIL:schema-invalid-json");
    CHECK(grade_response(task, "{\"answer\":\"7\",\"answer\":\"8\",\"steps\":[]}").token ==
          "FAIL:schema-invalid-json");
    CHECK(grade_response(task, "[1,2]").token == "FAIL:schema-not-object");
    CHECK(grade_response(task,
                         "{\"answer\":\"7\",\"steps\":[true,null,-1.5e2,\"\\u00e9\"]}")
              .passed);
    CHECK(grade_response(task, "{\"answer\":\"7\",\"steps\":[\"\\ud83d\\ude00\"]}").passed);
    CHECK(grade_response(task, "{\"answer\":\"7\",\"steps\":[\"\\ud83d\"]}").token ==
          "FAIL:schema-invalid-json");
    CHECK(grade_response(task, std::string("{\"answer\":\"7\",\"steps\":[\"\x01\"]}"))
              .token == "FAIL:schema-invalid-json");

    TaskSpec no_requirements = make_task("syn-schema-2", "native_reasoning", "easy");
    no_requirements.grader.kind = GraderKind::Schema;
    CHECK(grade_response(no_requirements, "{}").token == "NODATA:missing-schema-keys");
}

void test_enum_helpers() {
    for (size_t i = 0; i < kGraderKindCount; ++i) {
        const GraderKind kind = static_cast<GraderKind>(i);
        GraderKind parsed = GraderKind::Exact;
        CHECK(parse_grader_kind(grader_kind_name(kind), parsed));
        CHECK(parsed == kind);
    }
    GraderKind parsed = GraderKind::Exact;
    CHECK(!parse_grader_kind("not-a-grader", parsed));

    const char * r159_labels[6] = {"exact_answer", "evidence_span", "abstain_contrast",
                                  "citation_check", "forbidden_pattern", "state_trace"};
    for (const char * label : r159_labels) {
        CHECK(map_task_grader_kind(label, parsed));
    }
    CHECK(!map_task_grader_kind("unknown_r159_grader", parsed));

    Arm arm = Arm::Control;
    CHECK(parse_arm("control", arm) && arm == Arm::Control);
    CHECK(parse_arm("treatment", arm) && arm == Arm::Treatment);
    CHECK(!parse_arm("placebo", arm));
    CHECK(std::string(arm_name(Arm::Control)) == "control");
    CHECK(std::string(arm_name(Arm::Treatment)) == "treatment");

    CHECK(status_name(RunStatus::Ok) == std::string("Ok"));
    CHECK(status_name(RunStatus::NoData) == std::string("NoData"));
    CHECK(status_name(RunStatus::Rejected) == std::string("Rejected"));
    CHECK(execution_class() == std::string("classical-cpu-deterministic"));
    CHECK(std::string(suite_label()).find("SYNTHETIC") != std::string::npos);
    CHECK(std::string(scope_note()).find("no live model inference") != std::string::npos);
}

// ---------------------------------------------------------------------------
// Canonical task JSON / seals

void test_task_canonical_and_seal() {
    TaskSpec a = make_task("syn-a", "multi_hop", "easy");
    a.expected_answer = "A";
    TaskSpec b = make_task("syn-b", "multi_hop", "medium");
    b.expected_answer = "B";

    const std::string sha_a = task_spec_sha256(a);
    CHECK(is_sha256_hex(sha_a));
    CHECK(sha_a == task_spec_sha256(a));
    CHECK(task_spec_canonical_json(a).find("\"id\":\"syn-a\"") != std::string::npos);

    TaskSpec mutated = a;
    mutated.expected_answer = "A2";
    CHECK(task_spec_sha256(mutated) != sha_a);

    const std::vector<TaskSpec> ordered = {a, b};
    const std::string seal = task_source_seal(ordered);
    CHECK(is_sha256_hex(seal));
    CHECK(seal == task_source_seal(ordered));
    CHECK(seal != task_source_seal({b, a})); // order is significant

    TaskSource source = make_task_source(ordered, "syn-suite");
    CHECK(source.ok());
    CHECK(source.suite_id == "syn-suite");
    CHECK(source.manifest_sha256 == seal);
    CHECK(source.tasks.size() == 2u);

    CHECK(sha256_hex("abc") ==
          std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    CHECK(is_sha256_hex(seal));
    CHECK(!is_sha256_hex("ABC"));
    CHECK(!is_sha256_hex(std::string(64u, 'G')));
}

// ---------------------------------------------------------------------------
// Composition from the R159 loader / supplied records

void test_compose_from_loader() {
    et::LoadOptions load_options;
    load_options.path = g_suite_path;
    const et::LoadResult loaded = et::load_tasks(load_options);
    CHECK_MSG(loaded.ok(), "could not load " + g_suite_path + ": " + loaded.token);
    if (!loaded.ok()) {
        return;
    }

    TaskComposeOptions compose_options;
    compose_options.expected_source_manifest_sha256 =
        std::string(et::kPinnedManifestSha256);
    const TaskSource heldout = compose_tasks(loaded.manifest, compose_options);
    CHECK_MSG(heldout.ok(), heldout.token + " " + heldout.detail);
    CHECK(heldout.tasks.size() == 36u);
    CHECK(heldout.excluded_task_ids.size() == 72u);
    CHECK(heldout.total_task_count == 108u);
    CHECK(heldout.source_manifest_sha256 == std::string(et::kPinnedManifestSha256));
    CHECK(heldout.manifest_sha256 == task_source_seal(heldout.tasks));

    std::map<std::string, size_t> family_counts;
    for (const auto & task : heldout.tasks) {
        CHECK(task.split == "heldout");
        CHECK(!task.id.empty());
        CHECK(task.provenance == et::provenance_label());
        CHECK(task.grader.kind != GraderKind::Exact ||
              task.grader_kind == "exact_answer" || task.grader_kind == "forbidden_pattern" ||
              task.grader_kind == "state_trace");
        ++family_counts[task.family];
    }
    CHECK(family_counts.size() == 6u);
    for (const auto & kv : family_counts) {
        CHECK_MSG(kv.second == 6u, "heldout family not balanced: " + kv.first);
    }

    TaskComposeOptions all_options;
    all_options.require_heldout = false;
    const TaskSource all = compose_tasks(loaded.manifest, all_options);
    CHECK(all.ok());
    CHECK(all.tasks.size() == 108u);
    CHECK(all.excluded_task_ids.empty());

    TaskComposeOptions tamper_options;
    tamper_options.expected_source_manifest_sha256 = std::string(64u, '0');
    const TaskSource tampered = compose_tasks(loaded.manifest, tamper_options);
    CHECK(tampered.status == RunStatus::Rejected);
    CHECK(tampered.token == "RED:manifest-tamper");

    et::TaskManifest bad_task_manifest = loaded.manifest;
    bad_task_manifest.tasks[0].expected_answer += "-mutated";
    const TaskSource bad_task = compose_tasks(bad_task_manifest, compose_options);
    CHECK(bad_task.status == RunStatus::Rejected);
    CHECK(bad_task.token == "RED:task-tamper");

    std::vector<et::Task> records;
    for (const auto & task : loaded.manifest.tasks) {
        if (task.split == "heldout" && records.size() < 3u) {
            records.push_back(task);
        }
    }
    const TaskSource from_records = compose_tasks_from_records(records);
    CHECK(from_records.ok());
    CHECK(from_records.tasks.size() == 3u);
    CHECK(from_records.source_manifest_sha256.size() == 64u);

    et::LoadOptions missing_path;
    missing_path.path = std::string(kScratchDir) + "/does-not-exist.jsonl";
    const TaskSource missing = load_and_compose_tasks(missing_path);
    CHECK(missing.status == RunStatus::NoData);
    CHECK(missing.token == "NODATA:file-not-found");

    // A response to a non-heldout task is leakage, whether the source kept all
    // splits or filtered them out.
    std::string dev_id;
    for (const auto & task : loaded.manifest.tasks) {
        if (task.split == "dev") {
            dev_id = task.id;
            break;
        }
    }
    CHECK(!dev_id.empty());
    std::vector<ResponseRecord> dev_response;
    dev_response.push_back(make_response(dev_id, "synthetic-model", Arm::Control, "x"));
    const RunReceipt filtered_leak = run_evaluation(heldout, dev_response, base_options());
    CHECK(filtered_leak.status_token == "RED:heldout-leakage");
    const RunReceipt all_leak = run_evaluation(all, dev_response, base_options());
    CHECK(all_leak.status_token == "RED:heldout-leakage");

    // A source with no held-out tasks is typed NODATA, not an empty pass.
    et::TaskManifest dev_only;
    dev_only.suite_id = "syn-dev-only";
    for (const auto & task : loaded.manifest.tasks) {
        if (task.split == "dev" && dev_only.tasks.size() < 4u) {
            dev_only.tasks.push_back(task);
        }
    }
    dev_only.manifest_sha256 = et::manifest_digest_sha256(dev_only);
    TaskComposeOptions heldout_only_options;
    const TaskSource no_heldout = compose_tasks(dev_only, heldout_only_options);
    CHECK(no_heldout.status == RunStatus::NoData);
    CHECK(no_heldout.token == "NODATA:no-heldout-tasks");
}

// ---------------------------------------------------------------------------
// Full run over the shipped held-out suite with deterministic reference
// responses. These responses are synthesized from the task metadata; no model
// is invoked.

std::string reference_response(const TaskSpec & task) {
    if (task.grader.kind == GraderKind::EvidenceCitation) {
        std::string out = task.expected_answer;
        for (const auto & evidence : task.expected_evidence) {
            out += " ";
            out += evidence;
        }
        return out;
    }
    if (task.grader.kind == GraderKind::AbstainContradiction &&
        task.grader.abstain_expected) {
        std::string out = "ABSTAIN:";
        for (const auto & evidence : task.expected_evidence) {
            out += " ";
            out += evidence;
        }
        return out;
    }
    return task.expected_answer;
}

void test_run_shipped_suite() {
    et::LoadOptions load_options;
    load_options.path = g_suite_path;
    const et::LoadResult loaded = et::load_tasks(load_options);
    CHECK_MSG(loaded.ok(), "could not load " + g_suite_path + ": " + loaded.token);
    if (!loaded.ok()) {
        return;
    }
    const TaskSource source = compose_tasks(loaded.manifest);
    CHECK(source.ok());
    if (!source.ok()) {
        return;
    }

    std::vector<ResponseRecord> responses;
    for (const auto & task : source.tasks) {
        const std::string text = reference_response(task);
        CHECK_MSG(!text.empty(), "empty reference response for " + task.id);
        responses.push_back(make_response(task.id, "synthetic-reference-model",
                                          Arm::Control, text));
        responses.push_back(make_response(task.id, "synthetic-reference-model",
                                          Arm::Treatment, text));
    }

    const RunReceipt receipt = run_evaluation(source, responses, base_options());
    CHECK_MSG(receipt.status == RunStatus::Ok, receipt.status_token);
    CHECK(receipt.status_token == "OBSERVED");
    CHECK(receipt.task_count == 36u);
    CHECK(receipt.heldout_task_count == 36u);
    CHECK(receipt.graded_count == 72u);
    CHECK(receipt.ungraded_count == 0u);
    CHECK(receipt.outcomes.size() == 72u);
    for (const auto & outcome : receipt.outcomes) {
        CHECK_MSG(outcome.grade.passed,
                  outcome.task_id + " " + arm_name(outcome.arm) + " " +
                      outcome.grade.token + " " + outcome.grade.detail);
        CHECK(outcome.grade.token == "PASS");
    }
    CHECK(receipt.overall_control.total == 36u);
    CHECK(receipt.overall_control.passed == 36u);
    CHECK(receipt.overall_treatment.total == 36u);
    CHECK(receipt.overall_treatment.passed == 36u);
    CHECK(receipt.by_family.size() == 6u);
    CHECK(receipt.by_difficulty.size() == 3u);
    CHECK(receipt.paired.size() == 1u);
    if (receipt.paired.size() == 1u) {
        const PairedSummary & p = receipt.paired[0];
        CHECK_MSG(p.status == RunStatus::Ok, p.status_token);
        CHECK(p.paired_count == 36u);
        CHECK(p.n11 == 36u);
        CHECK(p.n01 == 0u && p.n10 == 0u && p.n00 == 0u);
        CHECK(p.mcnemar_defined);
        CHECK(p.mcnemar_p_two_sided == 1.0);
        CHECK(p.bootstrap_defined);
        CHECK(is_sha256_hex(p.nested_receipt_sha256));
    }
    CHECK(verify_receipt(receipt));
}


void test_run_observed_and_paired() {
    std::vector<TaskSpec> tasks;
    tasks.push_back(make_task("syn-r1", "multi_hop", "easy"));
    tasks.push_back(make_task("syn-r2", "multi_hop", "medium"));
    tasks.push_back(make_task("syn-r3", "multi_hop", "hard"));
    tasks.push_back(make_task("syn-r4", "native_reasoning", "easy"));
    tasks.push_back(make_task("syn-r5", "native_reasoning", "medium"));
    tasks.push_back(make_task("syn-r6", "native_reasoning", "hard"));
    for (auto & task : tasks) {
        task.expected_answer = "yes";
    }

    // Pair table: n11=1, n10=1, n01=3, n00=1.
    const bool control_pass[6] = {true, true, false, false, false, false};
    const bool treatment_pass[6] = {true, false, true, true, true, false};
    std::vector<ResponseRecord> responses;
    for (size_t i = 0; i < tasks.size(); ++i) {
        responses.push_back(make_response(tasks[i].id, "synthetic-model",
                                          Arm::Control, control_pass[i] ? "yes" : "no"));
        responses.push_back(make_response(tasks[i].id, "synthetic-model",
                                          Arm::Treatment, treatment_pass[i] ? "yes" : "no"));
    }

    const TaskSource source = make_task_source(tasks, "syn-suite");
    const RunOptions options = base_options();
    const RunReceipt receipt = run_evaluation(source, responses, options);

    CHECK_MSG(receipt.status == RunStatus::Ok, receipt.status_token);
    CHECK(receipt.status_token == "OBSERVED");
    CHECK(verify_receipt(receipt));
    CHECK(receipt.receipt_sha256 == sha256_hex(receipt.canonical_json));
    CHECK(is_sha256_hex(receipt.receipt_sha256));
    CHECK(is_sha256_hex(receipt.dataset_sha256));
    CHECK(receipt.producer_id == "synthetic-producer");
    CHECK(receipt.judge_id == "synthetic-independent-judge");
    CHECK(receipt.manifest_sha256 == source.manifest_sha256);
    CHECK(receipt.task_count == 6u);
    CHECK(receipt.heldout_task_count == 6u);
    CHECK(receipt.response_count == 12u);
    CHECK(receipt.graded_count == 12u);
    CHECK(receipt.ungraded_count == 0u);
    CHECK(receipt.nodata.empty());
    CHECK(receipt.rejected.empty());
    CHECK(receipt.outcomes.size() == 12u);

    CHECK(receipt.overall_control.total == 6u);
    CHECK(receipt.overall_control.passed == 2u);
    CHECK(receipt.overall_treatment.total == 6u);
    CHECK(receipt.overall_treatment.passed == 4u);

    CHECK(receipt.by_family.size() == 2u);
    for (const auto & row : receipt.by_family) {
        CHECK(row.control.total == 3u);
        CHECK(row.treatment.total == 3u);
    }
    CHECK(receipt.by_difficulty.size() == 3u);
    for (const auto & row : receipt.by_difficulty) {
        CHECK(row.control.total == 2u);
        CHECK(row.treatment.total == 2u);
    }
    CHECK(receipt.by_model.size() == 1u);
    CHECK(receipt.by_model[0].key == "synthetic-model");

    CHECK(receipt.paired.size() == 1u);
    if (receipt.paired.size() == 1u) {
        const PairedSummary & p = receipt.paired[0];
        CHECK(p.model_id == "synthetic-model");
        CHECK_MSG(p.status == RunStatus::Ok, p.status_token);
        CHECK(p.status_token == "OBSERVED");
        CHECK(p.paired_count == 6u);
        CHECK(p.n00 == 1u && p.n01 == 3u && p.n10 == 1u && p.n11 == 1u);
        CHECK(p.mcnemar_defined);
        CHECK(p.mcnemar_p_two_sided == cyber_llama::nextgen_eval::mcnemar_exact_two_sided(3u, 1u));
        CHECK(p.mcnemar_p_two_sided == 0.625);
        CHECK(p.mcnemar_p_one_sided_greater == 0.3125);
        CHECK(p.bootstrap_defined);
        CHECK(p.bootstrap_seed == options.bootstrap_seed);
        CHECK(p.bootstrap_resamples == options.bootstrap_resamples);
        CHECK(p.bootstrap_lower <= p.bootstrap_upper);
        CHECK(p.control_wilson_defined && p.treatment_wilson_defined);
        CHECK(is_sha256_hex(p.nested_receipt_sha256));
        CHECK(p.nodata.empty());
        CHECK(p.rejected.empty());
    }

    CHECK(receipt.canonical_json.find("\"suite_label\":\"SYNTHETIC") != std::string::npos);
    CHECK(receipt.canonical_json.find("\"status_token\":\"OBSERVED\"") != std::string::npos);
    CHECK(receipt.canonical_json.find("\"receipt_sha256\"") == std::string::npos);

    // Same input -> byte-identical receipt. Response order must not matter.
    const RunReceipt receipt2 = run_evaluation(source, responses, options);
    CHECK(receipt2.canonical_json == receipt.canonical_json);
    CHECK(receipt2.receipt_sha256 == receipt.receipt_sha256);
    std::vector<ResponseRecord> reversed = responses;
    std::reverse(reversed.begin(), reversed.end());
    const RunReceipt receipt3 = run_evaluation(source, reversed, options);
    CHECK(receipt3.receipt_sha256 == receipt.receipt_sha256);

    // Tamper detection: field mutation, canonical JSON mutation, SHA mutation,
    // nested outcome mutation.
    RunReceipt t1 = receipt;
    t1.status_token = "OBSERVED-X";
    CHECK(!verify_receipt(t1));
    RunReceipt t2 = receipt;
    t2.canonical_json.push_back(' ');
    CHECK(!verify_receipt(t2));
    RunReceipt t3 = receipt;
    t3.receipt_sha256 = sha256_hex("wrong");
    CHECK(!verify_receipt(t3));
    RunReceipt t4 = receipt;
    if (!t4.outcomes.empty()) {
        t4.outcomes[0].grade.token = "FAIL:tampered";
    }
    CHECK(!verify_receipt(t4));
    RunReceipt t5 = receipt;
    if (!t5.paired.empty()) {
        t5.paired[0].mcnemar_p_two_sided = 0.0001;
    }
    CHECK(!verify_receipt(t5));
}

void test_paired_nodata_paths() {
    std::vector<TaskSpec> tasks;
    for (int i = 0; i < 3; ++i) {
        TaskSpec task = make_task("syn-p" + std::to_string(i), "multi_hop", "easy");
        task.expected_answer = "yes";
        tasks.push_back(task);
    }
    std::vector<ResponseRecord> responses;
    for (const auto & task : tasks) {
        responses.push_back(make_response(task.id, "synthetic-model", Arm::Control, "yes"));
        responses.push_back(make_response(task.id, "synthetic-model", Arm::Treatment, "yes"));
    }
    const TaskSource source = make_task_source(tasks, "syn-suite");

    // min_pairs=5 but only 3 complete pairs => paired sub-analysis is NODATA
    // while the grading receipt itself is OBSERVED.
    const RunReceipt insufficient = run_evaluation(source, responses, base_options());
    CHECK(insufficient.status == RunStatus::Ok);
    CHECK(insufficient.paired.size() == 1u);
    if (insufficient.paired.size() == 1u) {
        CHECK(insufficient.paired[0].status == RunStatus::NoData);
        CHECK(insufficient.paired[0].status_token == "NODATA:insufficient-pairs");
        CHECK(insufficient.paired[0].paired_count == 3u);
    }

    // A model with only one arm present => typed missing-arm summary.
    std::vector<ResponseRecord> control_only;
    for (const auto & task : tasks) {
        control_only.push_back(make_response(task.id, "synthetic-model", Arm::Control, "yes"));
    }
    const RunReceipt missing_arm = run_evaluation(source, control_only, base_options());
    CHECK(missing_arm.status == RunStatus::Ok);
    CHECK(missing_arm.paired.size() == 1u);
    if (missing_arm.paired.size() == 1u) {
        CHECK(missing_arm.paired[0].status_token == "NODATA:missing-arm");
    }

    // An unpaired task is surfaced by nextgen_eval as absent-pairs.
    std::vector<ResponseRecord> unpaired = responses;
    unpaired.push_back(make_response(tasks[0].id, "other-model", Arm::Control, "yes"));
    unpaired.push_back(make_response(tasks[1].id, "other-model", Arm::Control, "yes"));
    unpaired.push_back(make_response(tasks[1].id, "other-model", Arm::Treatment, "yes"));
    const RunReceipt absent = run_evaluation(source, unpaired, base_options());
    CHECK(absent.status == RunStatus::Ok);
    CHECK(absent.paired.size() == 2u);
    bool saw_absent = false;
    for (const auto & p : absent.paired) {
        if (p.model_id == "other-model") {
            saw_absent = p.status_token == "NODATA:absent-pairs";
            CHECK(p.unpaired_control == 1u);
        }
    }
    CHECK(saw_absent);

    // min_pairs=0 is an invalid caller option, not a silent pass.
    RunOptions invalid = base_options();
    invalid.min_pairs = 0;
    const RunReceipt invalid_receipt = run_evaluation(source, responses, invalid);
    CHECK(invalid_receipt.status == RunStatus::Rejected);
    CHECK(invalid_receipt.status_token == "RED:invalid-options");
    CHECK(verify_receipt(invalid_receipt));
}

// ---------------------------------------------------------------------------
// NODATA paths

void test_nodata_paths() {
    std::vector<TaskSpec> tasks;
    TaskSpec t0 = make_task("syn-n1", "multi_hop", "easy");
    t0.expected_answer = "yes";
    TaskSpec t1 = make_task("syn-n2", "multi_hop", "medium");
    t1.expected_answer = "no";
    tasks.push_back(t0);
    tasks.push_back(t1);
    const TaskSource source = make_task_source(tasks, "syn-suite");

    std::vector<ResponseRecord> responses;
    responses.push_back(make_response(t0.id, "synthetic-model", Arm::Control, "yes"));
    responses.push_back(make_response(t1.id, "synthetic-model", Arm::Control, "no"));

    {
        TaskSource unsealed = source;
        unsealed.manifest_sha256.clear();
        const RunReceipt receipt = run_evaluation(unsealed, responses, base_options());
        CHECK(receipt.status == RunStatus::NoData);
        CHECK(receipt.status_token == "NODATA:manifest-unsealed");
        CHECK(verify_receipt(receipt));
    }
    {
        const TaskSource empty = make_task_source({}, "syn-empty");
        const RunReceipt receipt = run_evaluation(empty, responses, base_options());
        CHECK(receipt.status == RunStatus::NoData);
        CHECK(receipt.status_token == "NODATA:empty-manifest");
    }
    {
        RunOptions no_identity = base_options();
        no_identity.producer_id.clear();
        no_identity.judge_id.clear();
        std::vector<ResponseRecord> anonymous = responses;
        for (auto & response : anonymous) {
            response.producer_id.clear();
            response.judge_id.clear();
        }
        const RunReceipt receipt = run_evaluation(source, anonymous, no_identity);
        CHECK(receipt.status == RunStatus::NoData);
        CHECK(receipt.status_token == "NODATA:missing-producer-judge");
    }
    {
        const RunReceipt receipt = run_evaluation(source, {}, base_options());
        CHECK(receipt.status == RunStatus::NoData);
        CHECK(receipt.status_token == "NODATA:no-responses");
    }
    {
        std::vector<ResponseRecord> partial;
        partial.push_back(make_response(t0.id, "synthetic-model", Arm::Control, "yes"));
        const RunReceipt receipt = run_evaluation(source, partial, base_options());
        CHECK(receipt.status == RunStatus::NoData);
        CHECK(has_prefix(receipt.nodata, "NODATA:missing-response:"));
        CHECK(has_token(receipt.nodata, "NODATA:missing-response:syn-n2"));
        CHECK(receipt.outcomes.size() == 1u);
        CHECK(verify_receipt(receipt));
    }
    {
        RunOptions coverage = base_options();
        coverage.require_complete_coverage = true;
        std::vector<ResponseRecord> half = responses;
        half.push_back(make_response(t0.id, "synthetic-model", Arm::Treatment, "yes"));
        const RunReceipt receipt = run_evaluation(source, half, coverage);
        CHECK(receipt.status == RunStatus::NoData);
        CHECK(has_token(receipt.nodata, "NODATA:incomplete-coverage"));
    }
    {
        std::vector<TaskSpec> no_answer_tasks;
        TaskSpec bad = make_task("syn-n3", "multi_hop", "easy");
        bad.expected_answer.clear();
        no_answer_tasks.push_back(bad);
        const TaskSource bad_source = make_task_source(no_answer_tasks, "syn-suite");
        std::vector<ResponseRecord> bad_responses;
        bad_responses.push_back(make_response(bad.id, "synthetic-model", Arm::Control, "x"));
        const RunReceipt receipt = run_evaluation(bad_source, bad_responses, base_options());
        CHECK(receipt.status == RunStatus::NoData);
        CHECK(receipt.status_token == "NODATA:missing-expected-answer");
        CHECK(receipt.outcomes.size() == 1u);
        if (!receipt.outcomes.empty()) {
            CHECK(!receipt.outcomes[0].grade.defined);
        }
    }
    {
        // Task-source NODATA propagates into the run receipt.
        TaskSource typed;
        typed.status = RunStatus::NoData;
        typed.token = "NODATA:no-heldout-tasks";
        const RunReceipt receipt = run_evaluation(typed, responses, base_options());
        CHECK(receipt.status == RunStatus::NoData);
        CHECK(receipt.status_token == "NODATA:no-heldout-tasks");
        CHECK(verify_receipt(receipt));
    }
}

// ---------------------------------------------------------------------------
// RED paths

void test_rejected_paths() {
    TaskSpec t0 = make_task("syn-x1", "multi_hop", "easy");
    t0.expected_answer = "yes";
    TaskSpec t1 = make_task("syn-x2", "multi_hop", "medium");
    t1.expected_answer = "no";
    const std::vector<TaskSpec> tasks = {t0, t1};
    const TaskSource source = make_task_source(tasks, "syn-suite");

    std::vector<ResponseRecord> ok_responses;
    ok_responses.push_back(make_response(t0.id, "synthetic-model", Arm::Control, "yes"));
    ok_responses.push_back(make_response(t1.id, "synthetic-model", Arm::Control, "no"));

    {
        std::vector<ResponseRecord> duplicate = ok_responses;
        duplicate.push_back(ok_responses[0]);
        const RunReceipt receipt = run_evaluation(source, duplicate, base_options());
        CHECK(receipt.status == RunStatus::Rejected);
        CHECK(receipt.status_token == "RED:duplicate-response");
        CHECK(has_token(receipt.rejected, "RED:duplicate-response"));
        CHECK(verify_receipt(receipt));
    }
    {
        std::vector<ResponseRecord> unknown = ok_responses;
        unknown.push_back(make_response("not-a-task", "synthetic-model", Arm::Control, "x"));
        const RunReceipt receipt = run_evaluation(source, unknown, base_options());
        CHECK(receipt.status_token == "RED:unknown-task");
    }
    {
        std::vector<ResponseRecord> malformed = ok_responses;
        malformed.push_back(make_response("", "synthetic-model", Arm::Control, "x"));
        const RunReceipt receipt = run_evaluation(source, malformed, base_options());
        CHECK(receipt.status_token == "RED:malformed-response");
        std::vector<ResponseRecord> malformed_model = ok_responses;
        malformed_model.push_back(make_response(t0.id, "", Arm::Control, "x"));
        CHECK(run_evaluation(source, malformed_model, base_options()).status_token ==
              "RED:malformed-response");
    }
    {
        RunOptions same = base_options();
        same.producer_id = "same-identity";
        same.judge_id = "same-identity";
        std::vector<ResponseRecord> anonymous = ok_responses;
        for (auto & response : anonymous) {
            response.producer_id.clear();
            response.judge_id.clear();
        }
        const RunReceipt receipt = run_evaluation(source, anonymous, same);
        CHECK(receipt.status_token == "RED:producer-equals-judge");
    }
    {
        RunOptions infer = base_options();
        infer.producer_id.clear();
        infer.judge_id.clear();
        std::vector<ResponseRecord> mixed = ok_responses;
        mixed[0].producer_id = "producer-a";
        mixed[1].producer_id = "producer-b";
        const RunReceipt receipt = run_evaluation(source, mixed, infer);
        CHECK(receipt.status_token == "RED:mixed-producer");
        std::vector<ResponseRecord> mixed_judge = ok_responses;
        mixed_judge[0].judge_id = "judge-a";
        mixed_judge[1].judge_id = "judge-b";
        CHECK(run_evaluation(source, mixed_judge, infer).status_token == "RED:mixed-judge");
    }
    {
        std::vector<ResponseRecord> digest = ok_responses;
        digest[0].response_sha256 = sha256_hex("different response");
        const RunReceipt receipt = run_evaluation(source, digest, base_options());
        CHECK(receipt.status_token == "RED:response-digest-mismatch");

        std::vector<ResponseRecord> correct_digest = ok_responses;
        correct_digest[0].response_sha256 = sha256_hex(ok_responses[0].response);
        CHECK(run_evaluation(source, correct_digest, base_options()).status == RunStatus::Ok);
    }
    {
        TaskSource tampered = source;
        tampered.tasks[0].expected_answer = "mutated";
        const RunReceipt receipt = run_evaluation(tampered, ok_responses, base_options());
        CHECK(receipt.status_token == "RED:manifest-tamper");
        RunOptions expect = base_options();
        expect.expected_manifest_sha256 = std::string(64u, 'f');
        CHECK(run_evaluation(source, ok_responses, expect).status_token ==
              "RED:manifest-tamper");
    }
    {
        TaskSpec dev = make_task("syn-dev", "multi_hop", "easy", "dev");
        dev.expected_answer = "yes";
        TaskSource with_dev = make_task_source({dev}, "syn-suite");
        std::vector<ResponseRecord> dev_response;
        dev_response.push_back(make_response(dev.id, "synthetic-model", Arm::Control, "yes"));
        const RunReceipt receipt = run_evaluation(with_dev, dev_response, base_options());
        CHECK(receipt.status_token == "RED:heldout-leakage");
    }
    {
        TaskSource duplicate_tasks = make_task_source({t0, t0}, "syn-suite");
        const RunReceipt receipt = run_evaluation(duplicate_tasks, ok_responses, base_options());
        CHECK(receipt.status_token == "RED:duplicate-task");
    }
    {
        TaskSpec empty_family = make_task("syn-no-family", "", "easy");
        TaskSource bad = make_task_source({empty_family}, "syn-suite");
        const RunReceipt receipt = run_evaluation(bad, ok_responses, base_options());
        CHECK(receipt.status_token == "RED:malformed-task");

        TaskSpec empty_split = make_task("syn-no-split", "multi_hop", "easy");
        empty_split.split.clear();
        TaskSource bad_split = make_task_source({empty_split}, "syn-suite");
        CHECK(run_evaluation(bad_split, ok_responses, base_options()).status_token ==
              "RED:malformed-task");
    }
    {
        TaskSpec bad_regex = make_task("syn-bad-regex", "native_reasoning", "easy");
        bad_regex.grader.kind = GraderKind::Regex;
        bad_regex.grader.regex_pattern = "[";
        TaskSource bad_source = make_task_source({bad_regex}, "syn-suite");
        std::vector<ResponseRecord> bad_response;
        bad_response.push_back(make_response(bad_regex.id, "synthetic-model",
                                             Arm::Control, "42"));
        const RunReceipt receipt = run_evaluation(bad_source, bad_response, base_options());
        CHECK(receipt.status == RunStatus::Rejected);
        CHECK(receipt.status_token == "RED:invalid-regex");
        CHECK(verify_receipt(receipt));
    }
    {
        std::vector<ResponseRecord> huge = ok_responses;
        huge[0].response = std::string(kMaxResponseBytes + 1u, 'x');
        const RunReceipt receipt = run_evaluation(source, huge, base_options());
        CHECK(receipt.status_token == "RED:response-too-large");
    }
}

} // namespace

int main(int argc, char ** argv) {
    if (argc > 1 && argv[1] != nullptr && argv[1][0] != '\0') {
        g_suite_path = argv[1];
    }

    test_grader_exact_and_forbidden();
    test_grader_regex();
    test_grader_contains_and_ordered();
    test_grader_evidence_citation();
    test_grader_abstain();
    test_grader_schema();
    test_enum_helpers();
    test_task_canonical_and_seal();
    test_compose_from_loader();
    test_run_shipped_suite();
    test_run_observed_and_paired();
    test_paired_nodata_paths();
    test_nodata_paths();
    test_rejected_paths();

    std::printf("test_eval_runner: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
