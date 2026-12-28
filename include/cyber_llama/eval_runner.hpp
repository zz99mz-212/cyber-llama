#pragma once

// -----------------------------------------------------------------------------
// R178 clean-room deterministic evaluation runner for the cyber-llama nextgen
// suite.
//
// Scope and honesty statement:
//   - This module performs classical, deterministic CPU work only: it composes
//     evaluation task manifests, grades caller-supplied model response strings
//     against task metadata, aggregates pass rates and delegates paired
//     statistics (McNemar / confidence intervals / seeded bootstrap) to
//     `cyber_llama::nextgen_eval`. It performs NO model inference, NO GPU work,
//     NO network access and reads NO clock.
//   - The evaluation suite consumed from `cyber_llama::eval_tasks` is the
//     SYNTHETIC HAND-AUTHORED R159 task suite. The runner itself is not a live
//     benchmark and any pass rate it reports is a property of the supplied
//     response strings, not evidence of production model accuracy.
//   - Fail-closed result tokens:
//       Ok       -> "OBSERVED"
//       NoData   -> "NODATA:<reason>" (missing/unsealed manifest, missing
//                   producer/judge identity, no responses, missing response,
//                   incomplete coverage, missing grader metadata)
//       Rejected -> "RED:<reason>"    (malformed/mixed/duplicate responses,
//                   unknown task, held-out leakage, manifest/digest tamper,
//                   producer==judge, invalid grader specification)
//   - Grading is deterministic and documented per grader kind. A response is
//     graded "PASS", "FAIL:<reason>", "NODATA:<reason>" or "RED:<reason>";
//     only PASS/FAIL count toward pass-rate aggregates. Forbidden patterns are
//     rejected before the grader runs. Empty responses are a typed FAIL.
//   - Evaluation is held-out only: a response targeting a task whose split is
//     not "heldout" is rejected as leakage.
//   - Receipts are canonical JSON sealed with SHA-256. The receipt body
//     excludes `receipt_sha256`; the digest is over that body.
//   - Input bounds: at most kMaxResponses responses, each at most
//     kMaxResponseBytes bytes. Violations fail closed.
// -----------------------------------------------------------------------------

#include "cyber_llama/eval_tasks.hpp"
#include "cyber_llama/nextgen_eval.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace eval_runner {

constexpr uint32_t kSchemaVersion = 1u;
constexpr size_t kMaxResponseBytes = 1024u * 1024u;
constexpr size_t kMaxResponses = 100000u;

const char * execution_class() noexcept;
const char * scope_note() noexcept;
const char * suite_label() noexcept;

enum class RunStatus : int32_t {
    Ok = 0,
    NoData = 1,
    Rejected = 2,
};

const char * status_name(RunStatus status) noexcept;

enum class Arm : int32_t {
    Control = 0,
    Treatment = 1,
};

const char * arm_name(Arm arm) noexcept;
bool parse_arm(const std::string & name, Arm & out) noexcept;

// Grader kinds supported by this runner. The R159 task suite carries its own
// family-bound grader labels; map_task_grader_kind() maps those onto this set.
enum class GraderKind : int32_t {
    Exact = 0,
    Regex = 1,
    Contains = 2,
    OrderedSteps = 3,
    EvidenceCitation = 4,
    AbstainContradiction = 5,
    Schema = 6,
};

constexpr size_t kGraderKindCount = 7u;

const char * grader_kind_name(GraderKind kind) noexcept;
bool parse_grader_kind(const std::string & name, GraderKind & out) noexcept;
bool map_task_grader_kind(const std::string & r159_name, GraderKind & out) noexcept;

// Deterministic SHA-256 helpers.
std::string sha256_hex(const std::string & bytes);
bool is_sha256_hex(const std::string & s) noexcept;

// Grader configuration. Semantics per kind are documented in the header of
// src/cyber/eval_runner.cpp; all matching is literal unless Regex is selected.
struct GraderSpec {
    GraderKind kind = GraderKind::Exact;
    bool case_sensitive = false;
    bool normalize_whitespace = true;
    std::string regex_pattern;                // Regex
    std::vector<std::string> required_substrings; // Contains / OrderedSteps
    bool require_citation = false;            // EvidenceCitation
    bool abstain_expected = false;            // AbstainContradiction
    std::vector<std::string> abstain_markers; // AbstainContradiction (defaults)
    std::vector<std::string> schema_required_keys; // Schema
};

// Composed task record. `source_content_sha256` is the R159 per-task digest
// when the task came from the sealed suite (verified during composition).
struct TaskSpec {
    std::string id;
    std::string family;
    std::string split;       // "dev" | "test" | "heldout"
    std::string difficulty;  // "easy" | "medium" | "hard"
    std::string prompt;
    std::string expected_behavior;
    std::string expected_answer;
    std::vector<std::string> expected_evidence;
    std::vector<std::string> forbidden_patterns;
    std::string grader_kind;  // original label for provenance
    GraderSpec grader;
    bool control_task = false; // R159 task-level control flag
    std::string provenance;
    std::string source_content_sha256;
};

// Canonical task JSON (fixed field order, compact, ASCII-safe escaping) and its
// SHA-256. Used for manifest seals and paired-analysis item digests.
std::string task_spec_canonical_json(const TaskSpec & task);
std::string task_spec_sha256(const TaskSpec & task);

// Ordered seal over composed tasks:
//   sha256("r178-task-source-v1\n" + for each task: id + 0x1f + spec_sha + "\n")
std::string task_source_seal(const std::vector<TaskSpec> & tasks);

struct TaskComposeOptions {
    // Only "heldout" tasks are composed; other splits are recorded as excluded
    // so responses targeting them can be rejected as leakage.
    bool require_heldout = true;
    bool verify_content_digest = true;
    // Optional expected digest of the source manifest (R159 manifest digest or
    // the digest of the supplied record list). Mismatch => RED:manifest-tamper.
    std::string expected_source_manifest_sha256;
    std::string suite_id; // override; empty keeps the source suite id
};

struct TaskSource {
    RunStatus status = RunStatus::NoData;
    std::string token = "NODATA:empty-manifest";
    std::string detail;
    std::string suite_id;
    std::string manifest_sha256;        // seal over the composed tasks
    std::string source_manifest_sha256; // original manifest digest (metadata)
    std::vector<TaskSpec> tasks;
    std::vector<std::string> excluded_task_ids; // non-heldout task ids
    size_t total_task_count = 0;                // tasks in the source manifest

    bool ok() const noexcept { return status == RunStatus::Ok; }
};

TaskSource compose_tasks(const eval_tasks::TaskManifest & manifest,
                         const TaskComposeOptions & options = TaskComposeOptions{});
TaskSource compose_tasks_from_records(const std::vector<eval_tasks::Task> & tasks,
                                      const TaskComposeOptions & options = TaskComposeOptions{});
TaskSource load_and_compose_tasks(const eval_tasks::LoadOptions & load_options,
                                  const TaskComposeOptions & compose_options = TaskComposeOptions{});

// Seal a caller-supplied task list. Does not validate duplicates; run_evaluation
// does. Returns an Ok source with manifest_sha256 set.
TaskSource make_task_source(std::vector<TaskSpec> tasks,
                            const std::string & suite_id = "r178-supplied-tasks");

// A model response. Responses are keyed by (task_id, model_id, arm); a second
// response for the same key is a duplicate. producer_id / judge_id are optional
// per record but must agree with RunOptions and with each other.
struct ResponseRecord {
    std::string task_id;
    std::string model_id;
    Arm arm = Arm::Control;
    std::string producer_id;
    std::string judge_id;
    std::string response;
    std::string response_sha256; // optional; verified against response when set
};

struct GradeResult {
    bool passed = false;
    bool defined = false; // true only for PASS / FAIL
    std::string token;    // PASS | FAIL:<reason> | NODATA:<reason> | RED:<reason>
    std::string grader;   // grader kind name
    std::string detail;   // fixed, non-secret explanation
};

// Deterministic grading of one response against one task.
GradeResult grade_response(const TaskSpec & task, const std::string & response);

struct RunOptions {
    std::string protocol_id = "r178-eval-runner";
    std::string producer_id; // inferred from responses when empty
    std::string judge_id;    // inferred from responses when empty
    std::string manifest_id; // defaults to the task source suite id
    std::string expected_manifest_sha256; // composed-seal check

    double alpha = 0.05;
    double equivalence_margin = 0.05;
    uint32_t min_pairs = 10;
    double target_power = 0.80;
    uint32_t bootstrap_resamples = 2000;
    uint64_t bootstrap_seed = 0x5231373831373831ULL; // "R1781781"
    double planned_p01 = 0.20;
    double planned_p10 = 0.10;
    double planned_continuous_delta = 0.0;
    double planned_continuous_sd = 0.0;

    // When true, every (model, arm) cell seen in responses must cover every
    // held-out task. Missing cells are NODATA:incomplete-coverage.
    bool require_complete_coverage = false;
    bool run_paired_stats = true;
};

struct ArmRate {
    uint64_t passed = 0;
    uint64_t total = 0;
    double rate = 0.0;
};

// One breakdown row (family, difficulty or model) with both arms.
struct AggregateRow {
    std::string key;
    ArmRate control;
    ArmRate treatment;
};

// Summary of the paired nextgen_eval analysis for one model. The nested
// receipt digest is over nextgen_eval's own canonical receipt.
struct PairedSummary {
    std::string model_id;
    std::string feature_id = "grader_pass";
    std::string manifest_id;
    RunStatus status = RunStatus::NoData;
    std::string status_token = "NODATA:not-run";
    uint64_t control_count = 0;
    uint64_t treatment_count = 0;
    uint64_t paired_count = 0;
    uint64_t unpaired_control = 0;
    uint64_t unpaired_treatment = 0;
    uint64_t duplicate_count = 0;
    uint64_t n00 = 0;
    uint64_t n01 = 0; // gain: control fail, treatment pass
    uint64_t n10 = 0; // loss: control pass, treatment fail
    uint64_t n11 = 0;
    double control_success_rate = 0.0;
    double treatment_success_rate = 0.0;
    double risk_difference = 0.0;
    bool mcnemar_defined = false;
    double mcnemar_p_two_sided = 1.0;
    double mcnemar_p_one_sided_greater = 1.0;
    bool bootstrap_defined = false;
    double bootstrap_point = 0.0;
    double bootstrap_lower = 0.0;
    double bootstrap_upper = 0.0;
    uint64_t bootstrap_seed = 0;
    uint32_t bootstrap_resamples = 0;
    bool control_wilson_defined = false;
    bool treatment_wilson_defined = false;
    double control_wilson_lower = 0.0;
    double control_wilson_upper = 0.0;
    double treatment_wilson_lower = 0.0;
    double treatment_wilson_upper = 0.0;
    std::vector<std::string> nodata;
    std::vector<std::string> rejected;
    std::string nested_receipt_sha256;
};

struct TaskOutcome {
    std::string task_id;
    std::string model_id;
    Arm arm = Arm::Control;
    std::string family;
    std::string difficulty;
    std::string split;
    bool task_control = false;
    std::string response_sha256;
    GradeResult grade;
};

struct RunReceipt {
    RunStatus status = RunStatus::NoData;
    std::string status_token = "NODATA:not-run";
    uint32_t schema_version = kSchemaVersion;
    std::string execution_class;
    std::string scope_note;
    std::string suite_label;
    std::string protocol_id;
    std::string producer_id;
    std::string judge_id;
    std::string suite_id;
    std::string manifest_id;
    std::string manifest_sha256;
    std::string source_manifest_sha256;
    size_t task_count = 0;
    size_t heldout_task_count = 0;
    size_t response_count = 0;
    size_t graded_count = 0;
    size_t ungraded_count = 0;
    std::string dataset_sha256;
    double alpha = 0.05;
    double equivalence_margin = 0.05;
    uint32_t min_pairs = 0;
    uint32_t bootstrap_resamples = 0;
    uint64_t bootstrap_seed = 0;
    ArmRate overall_control;
    ArmRate overall_treatment;
    std::vector<AggregateRow> by_family;
    std::vector<AggregateRow> by_difficulty;
    std::vector<AggregateRow> by_model;
    std::vector<TaskOutcome> outcomes;
    std::vector<PairedSummary> paired;
    std::vector<std::string> nodata;
    std::vector<std::string> rejected;

    std::string canonical_json;
    std::string receipt_sha256;
};

// Deterministic evaluation. The receipt is always canonical and verifiable,
// including NODATA / RED receipts.
RunReceipt run_evaluation(const TaskSource & tasks,
                          const std::vector<ResponseRecord> & responses,
                          const RunOptions & options = RunOptions{});

std::string canonical_json_for(const RunReceipt & receipt);
bool verify_receipt(const RunReceipt & receipt);

} // namespace eval_runner
} // namespace cyber_llama
