#pragma once

// -----------------------------------------------------------------------------
// R230 clean-room deterministic strategy benchmark harness (prototype).
//
// Scope and honesty statement:
//   - SYNTHETIC benchmark orchestration only. This module compares caller
//     supplied inference strategies (AR, CoT, ReAct-style, multi-hop, hop
//     compiler, native reasoner, tool, web, custom) through deterministic CPU
//     callbacks over a caller supplied task source. It performs NO model
//     inference, NO GPU work, NO network access, reads NO clock and writes NO
//     files.
//   - All fixtures/tests using this module must be labelled SYNTHETIC. A
//     strategy pass rate produced here is a property of the supplied callbacks
//     and synthetic tasks, not evidence of production model accuracy.
//   - Task sources are `eval_runner::TaskSource` values, either loaded through
//     `eval_runner::load_and_compose_tasks()` (which reuses the sealed
//     `eval_tasks` JSONL loader) or built from supplied `TaskSpec` records via
//     `eval_runner::make_task_source()`. Grading delegates to
//     `eval_runner::grade_response()` and paired statistics delegate to
//     `nextgen_eval` (exact McNemar, Wilson intervals, deterministic paired
//     bootstrap).
//   - Matched-budget enforcement: every strategy must declare exactly the same
//     token/depth/tool/latency budget as the designated control strategy
//     (`RED:budget-mismatch` otherwise), and any run whose reported usage
//     exceeds its declared budget is rejected (`RED:budget-exceeded`). All
//     strategies receive the same task suite and the same budget in their
//     request.
//   - Fail-closed tokens:
//       Ok       -> "OBSERVED"
//       NoData   -> "NODATA:<reason>" (missing judge, no strategies, empty
//                   task source, no graded outcomes)
//       Rejected -> "RED:<reason>" (malformed/duplicate/contaminated tasks,
//                   non-heldout split leakage, manifest tamper, invalid or
//                   duplicate strategies, missing control, producer==judge,
//                   budget mismatch/overrun, invalid options, oversized
//                   response, per-run RED grade/token)
//   - Per-row strategy failures are observations, not global rejects: a
//     callback may return Failed / NoData / Rejected; Failed and NoData rows
//     are counted in `failed_runs` / `nodata_rows` and in accuracy-excluded
//     rows. A per-row Rejected token or an explicit invalid/over-budget usage
//     is promoted to a global RED receipt (fail-closed).
//   - The receipt is canonical JSON sealed with SHA-256 over the receipt body
//     (which excludes `canonical_json` and `receipt_sha256`). `verify_receipt`
//     recomputes both and rejects any tamper.
// -----------------------------------------------------------------------------

#include "cyber_llama/eval_runner.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace cyber_llama {
namespace strategy_bench {

constexpr uint32_t kSchemaVersion = 1u;
constexpr size_t kMaxResponseBytes = 1024u * 1024u;
constexpr size_t kMaxEvidenceItems = 1024u;
constexpr size_t kMaxStrategies = 128u;
constexpr size_t kMaxTasks = 100000u;

const char * execution_class() noexcept;
const char * scope_note() noexcept;
const char * suite_label() noexcept;

enum class BenchStatus : int32_t {
    Ok = 0,
    NoData = 1,
    Rejected = 2,
};

const char * status_name(BenchStatus status) noexcept;

// Deterministic SHA-256 helpers.
std::string sha256_hex(const std::string & bytes);
bool is_sha256_hex(const std::string & s) noexcept;

enum class StrategyKind : int32_t {
    AR = 0,
    CoT = 1,
    ReAct = 2,
    MultiHop = 3,
    HopCompiler = 4,
    NativeReasoner = 5,
    Tool = 6,
    Web = 7,
    Custom = 8,
};

constexpr size_t kStrategyKindCount = 9u;

const char * strategy_kind_name(StrategyKind kind) noexcept;
bool parse_strategy_kind(const std::string & name, StrategyKind & out) noexcept;

enum class CallStatus : int32_t {
    Ok = 0,
    Failed = 1,
    NoData = 2,
    Rejected = 3,
};

const char * call_status_name(CallStatus status) noexcept;

// Declared and enforced budget. max_latency_ms == 0.0 means no latency cap.
struct StrategyBudget {
    uint32_t max_tokens = 512u;
    uint32_t max_depth = 1u;
    uint32_t max_tool_calls = 0u;
    double max_latency_ms = 0.0;
};

struct StrategyUsage {
    uint64_t tokens = 0;
    uint64_t depth = 0;
    uint64_t tool_calls = 0;
    double latency_ms = 0.0;
    bool fallback_used = false;
};

struct StrategyRequest {
    const eval_runner::TaskSpec * task = nullptr;
    std::string strategy_name;
    StrategyBudget budget;
    std::map<std::string, std::string> config;
};

// Return value of a strategy callback. `status_token` is optional: when empty
// it is derived from `status`; when non-empty it must carry the matching
// prefix ("FAILED:", "NODATA:", "RED:") and is otherwise sanitized.
struct StrategyResult {
    CallStatus status = CallStatus::Ok;
    std::string status_token;
    std::string response;
    std::vector<std::string> evidence;
    StrategyUsage usage;
    std::string detail;
};

using StrategyRunFn = std::function<StrategyResult(const StrategyRequest &)>;

struct StrategyDescriptor {
    std::string name;
    StrategyKind kind = StrategyKind::AR;
    std::map<std::string, std::string> config;
    StrategyBudget budget;
    StrategyRunFn run;
};

struct BenchOptions {
    std::string protocol_id = "r230-strategy-bench";
    // Independent judge identity. Must be non-empty and must not equal any
    // strategy name (producer != judge). No default is fabricated.
    std::string judge_id;
    // Control strategy name. Empty selects the first supplied strategy.
    std::string control_strategy;
    std::string manifest_id;
    std::string expected_manifest_sha256;

    // Contamination checks: task ids here are rejected as contaminated, and
    // task provenance strings containing "contaminated" or "quarantine"
    // (case-insensitive) are rejected.
    bool check_contamination = true;
    std::vector<std::string> contaminated_task_ids;

    double alpha = 0.05;
    uint32_t min_pairs = 10u;
    uint32_t bootstrap_resamples = 2000u;
    uint64_t bootstrap_seed = 0x5232333032333032ULL; // "R2302302"
    bool run_paired_stats = true;
    bool compute_pareto = true;
};

// Accuracy/cost/NODATA aggregate for one strategy or one breakdown bucket.
struct MetricCell {
    uint64_t rows = 0;          // outcome rows (tasks attempted)
    uint64_t graded = 0;        // PASS or FAIL grades
    uint64_t passed = 0;
    uint64_t failed = 0;        // graded FAIL
    uint64_t failed_runs = 0;   // callback Failed / exception
    uint64_t nodata_rows = 0;   // callback or grader NODATA
    uint64_t rejected_rows = 0; // per-row RED
    uint64_t fallback_rows = 0;
    uint64_t tokens = 0;
    uint64_t depth = 0;
    uint64_t tool_calls = 0;
    double latency_ms_total = 0.0;
    bool accuracy_defined = false;
    double accuracy = 0.0; // passed / graded when defined
    double mean_tokens = 0.0;
    double mean_tool_calls = 0.0;
    double mean_latency_ms = 0.0;
    double fallback_rate = 0.0;
};

struct KeyMetrics {
    std::string key;
    MetricCell metrics;
};

struct StrategySummary {
    std::string name;
    StrategyKind kind = StrategyKind::AR;
    bool is_control = false;
    StrategyBudget budget;
    std::map<std::string, std::string> config;
    MetricCell overall;
    std::vector<KeyMetrics> by_family;
    std::vector<KeyMetrics> by_difficulty;
    bool pareto_efficient = false;
    std::vector<std::string> dominated_by; // names strictly dominating this strategy
};

struct OutcomeRow {
    std::string strategy;
    std::string strategy_kind;
    std::string task_id;
    std::string family;
    std::string difficulty;
    std::string split;
    std::string status_token; // "OK" | "FAILED:<r>" | "NODATA:<r>" | "RED:<r>"
    bool executed = false;
    bool graded = false;
    bool passed = false;
    bool grade_defined = false;
    std::string grade_token;
    std::string grade_detail;
    std::string response_sha256;
    std::string evidence_sha256;
    size_t evidence_count = 0;
    uint64_t tokens = 0;
    uint64_t depth = 0;
    uint64_t tool_calls = 0;
    double latency_ms = 0.0;
    bool fallback_used = false;
    std::string detail;
};

// Treatment vs control paired comparison over tasks graded in both arms.
struct PairedComparison {
    std::string treatment;
    std::string control;
    bool defined = false;
    std::string status_token = "NODATA:no-pairs";
    uint64_t paired_count = 0;
    uint64_t unpaired_treatment = 0;
    uint64_t unpaired_control = 0;
    uint64_t n00 = 0;
    uint64_t n01 = 0; // gain: control fail, treatment pass
    uint64_t n10 = 0; // loss: control pass, treatment fail
    uint64_t n11 = 0;
    double control_accuracy = 0.0;
    double treatment_accuracy = 0.0;
    double risk_difference = 0.0;
    double alpha = 0.05;
    nextgen_eval::McnemarExactResult mcnemar;
    nextgen_eval::IntervalResult control_wilson;
    nextgen_eval::IntervalResult treatment_wilson;
    nextgen_eval::BootstrapResult bootstrap_ci;
};

struct BenchReceipt {
    BenchStatus status = BenchStatus::NoData;
    std::string status_token = "NODATA:not-run";
    uint32_t schema_version = kSchemaVersion;
    std::string execution_class;
    std::string scope_note;
    std::string suite_label;
    std::string protocol_id;
    std::string judge_id;
    std::string suite_id;
    std::string manifest_id;
    std::string manifest_sha256;
    std::string source_manifest_sha256;
    std::string control_strategy;
    size_t task_count = 0;
    size_t heldout_task_count = 0;
    size_t strategy_count = 0;
    double alpha = 0.05;
    uint32_t min_pairs = 0;
    uint32_t bootstrap_resamples = 0;
    uint64_t bootstrap_seed = 0;
    std::vector<StrategySummary> strategies;
    std::vector<OutcomeRow> outcomes;
    std::vector<PairedComparison> comparisons;
    std::string pareto_status = "NODATA:not-run";
    std::vector<std::string> pareto_frontier;
    std::string dataset_sha256;
    std::vector<std::string> nodata;
    std::vector<std::string> rejected;

    std::string canonical_json;
    std::string receipt_sha256;
};

// Deterministic benchmark orchestration. `tasks` may come from
// eval_runner::load_and_compose_tasks() or eval_runner::make_task_source().
// The returned receipt is always canonical and SHA-sealed, including NoData
// and Rejected receipts.
BenchReceipt run_strategy_benchmark(const eval_runner::TaskSource & tasks,
                                    const std::vector<StrategyDescriptor> & strategies,
                                    const BenchOptions & options = BenchOptions{});

// Convenience overload: load the task source via eval_runner (which reuses
// eval_tasks) and run the benchmark.
BenchReceipt run_strategy_benchmark(const eval_tasks::LoadOptions & load_options,
                                    const eval_runner::TaskComposeOptions & compose_options,
                                    const std::vector<StrategyDescriptor> & strategies,
                                    const BenchOptions & options = BenchOptions{});

std::string canonical_json_for(const BenchReceipt & receipt);
bool verify_receipt(const BenchReceipt & receipt);

} // namespace strategy_bench
} // namespace cyber_llama
