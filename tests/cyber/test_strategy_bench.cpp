// Standalone C++17 unit test for cyber_llama::strategy_bench (R230).
// Zero external test framework dependencies.
//
// SYNTHETIC FIXTURE LABELS ONLY: every task, strategy, response, judge and
// metric below is deterministically generated from strings and indices. This
// is NOT a live model evaluation, NOT a benchmark and NOT evidence of
// production LLM accuracy. No model inference is performed. All tests are
// labelled synthetic.

#include "cyber_llama/strategy_bench.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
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

using namespace cyber_llama::strategy_bench;
namespace er = cyber_llama::eval_runner;
namespace et = cyber_llama::eval_tasks;

const char * kJudge = "synthetic-independent-judge-r230";
const char * kControl = "ar-control";

er::TaskSpec make_task(const std::string & id, const std::string & family,
                       const std::string & difficulty, const std::string & answer,
                       const std::string & split = "heldout") {
    er::TaskSpec task;
    task.id = id;
    task.family = family;
    task.split = split;
    task.difficulty = difficulty;
    task.prompt = "Synthetic R230 prompt for " + id + " (not a live benchmark).";
    task.expected_behavior = "answer_exact";
    task.expected_answer = answer;
    task.grader_kind = "exact_answer";
    task.grader.kind = er::GraderKind::Exact;
    task.control_task = false;
    task.provenance = "synthetic-hand-authored-r230";
    return task;
}

std::vector<er::TaskSpec> make_suite() {
    static const char * families[] = {"multi_hop", "native_reasoning",
                                      "tool_web_citation", "long_horizon_state"};
    static const char * difficulties[] = {"easy", "medium", "hard"};
    std::vector<er::TaskSpec> tasks;
    for (int i = 0; i < 8; ++i) {
        char id[32];
        std::snprintf(id, sizeof(id), "syn-t%02d", i + 1);
        const std::string answer = "answer-" + std::to_string(i + 1);
        tasks.push_back(make_task(id, families[i % 4], difficulties[i % 3], answer));
    }
    return tasks;
}

int task_number(const er::TaskSpec & task) {
    std::string tail = task.expected_answer.substr(7u); // strip "answer-"
    return std::stoi(tail);
}

StrategyBudget base_budget() {
    StrategyBudget b;
    b.max_tokens = 512u;
    b.max_depth = 4u;
    b.max_tool_calls = 4u;
    b.max_latency_ms = 100.0;
    return b;
}

BenchOptions base_options() {
    BenchOptions o;
    o.judge_id = kJudge;
    o.control_strategy = kControl;
    o.alpha = 0.05;
    o.min_pairs = 5u;
    o.bootstrap_resamples = 200u;
    o.bootstrap_seed = 0x523230323330ULL;
    return o;
}

StrategyDescriptor make_strategy(const std::string & name, StrategyKind kind,
                                 const StrategyBudget & budget,
                                 StrategyRunFn fn) {
    StrategyDescriptor s;
    s.name = name;
    s.kind = kind;
    s.budget = budget;
    s.run = std::move(fn);
    return s;
}

// Synthetic strategy lambdas. All return static deterministic responses.

StrategyDescriptor ar_control(const StrategyBudget & budget) {
    StrategyDescriptor s = make_strategy(
        kControl, StrategyKind::AR, budget,
        [](const StrategyRequest & req) -> StrategyResult {
            StrategyResult res;
            const int n = task_number(*req.task);
            res.status = CallStatus::Ok;
            res.response = (n <= 4) ? req.task->expected_answer : "synthetic-wrong-answer";
            res.usage.tokens = 100u;
            res.usage.depth = 1u;
            res.usage.tool_calls = 0u;
            res.usage.latency_ms = 10.0;
            res.usage.fallback_used = (n <= 2);
            res.evidence = {"synthetic-evidence-control-" + req.task->id};
            return res;
        });
    s.config["role"] = "control";
    return s;
}

StrategyDescriptor hop_compiler(const StrategyBudget & budget) {
    StrategyDescriptor s = make_strategy(
        "hop-compiler", StrategyKind::HopCompiler, budget,
        [](const StrategyRequest & req) -> StrategyResult {
            StrategyResult res;
            res.status = CallStatus::Ok;
            res.response = req.task->expected_answer;
            res.evidence = {"hop-span-" + req.task->id, "compiled-hop-" + req.task->id};
            res.usage.tokens = 80u;
            res.usage.depth = 2u;
            res.usage.tool_calls = 0u;
            res.usage.latency_ms = 8.0;
            res.usage.fallback_used = false;
            return res;
        });
    s.config["role"] = "treatment";
    s.config["hops"] = "2";
    return s;
}

StrategyDescriptor tool_cheap(const StrategyBudget & budget) {
    return make_strategy(
        "tool-cheap", StrategyKind::Tool, budget,
        [](const StrategyRequest & req) -> StrategyResult {
            StrategyResult res;
            const int n = task_number(*req.task);
            res.status = CallStatus::Ok;
            res.response = (n <= 4) ? req.task->expected_answer : "synthetic-wrong-answer";
            res.evidence = {"tool-call-" + req.task->id};
            res.usage.tokens = 50u;
            res.usage.depth = 3u;
            res.usage.tool_calls = 2u;
            res.usage.latency_ms = 4.0;
            return res;
        });
}

StrategyDescriptor expensive_reasoner(const StrategyBudget & budget) {
    return make_strategy(
        "expensive-reasoner", StrategyKind::NativeReasoner, budget,
        [](const StrategyRequest & req) -> StrategyResult {
            StrategyResult res;
            res.status = CallStatus::Ok;
            res.response = req.task->expected_answer;
            res.evidence = {"native-trace-" + req.task->id};
            res.usage.tokens = 500u;
            res.usage.depth = 4u;
            res.usage.tool_calls = 0u;
            res.usage.latency_ms = 50.0;
            return res;
        });
}

std::vector<StrategyDescriptor> main_strategies() {
    const StrategyBudget b = base_budget();
    return {ar_control(b), expensive_reasoner(b), hop_compiler(b), tool_cheap(b)};
}

const StrategySummary * find_summary(const BenchReceipt & r, const std::string & name) {
    for (const auto & s : r.strategies) {
        if (s.name == name) {
            return &s;
        }
    }
    return nullptr;
}

const PairedComparison * find_comparison(const BenchReceipt & r, const std::string & treatment) {
    for (const auto & c : r.comparisons) {
        if (c.treatment == treatment) {
            return &c;
        }
    }
    return nullptr;
}

const OutcomeRow * find_outcome(const BenchReceipt & r, const std::string & strategy,
                                const std::string & task_id) {
    for (const auto & o : r.outcomes) {
        if (o.strategy == strategy && o.task_id == task_id) {
            return &o;
        }
    }
    return nullptr;
}

bool has_string(const std::vector<std::string> & items, const std::string & value) {
    return std::find(items.begin(), items.end(), value) != items.end();
}

void test_enums_and_helpers() {
    CHECK(std::string(scope_note()).find("SYNTHETIC") != std::string::npos ||
          std::string(suite_label()).find("SYNTHETIC") != std::string::npos);
    CHECK(std::string(suite_label()).find("SYNTHETIC") != std::string::npos);
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");

    StrategyKind kind = StrategyKind::Custom;
    CHECK(parse_strategy_kind("ar", kind) && kind == StrategyKind::AR);
    CHECK(parse_strategy_kind("cot", kind) && kind == StrategyKind::CoT);
    CHECK(parse_strategy_kind("react", kind) && kind == StrategyKind::ReAct);
    CHECK(parse_strategy_kind("multi_hop", kind) && kind == StrategyKind::MultiHop);
    CHECK(parse_strategy_kind("hop_compiler", kind) && kind == StrategyKind::HopCompiler);
    CHECK(parse_strategy_kind("native_reasoner", kind) &&
          kind == StrategyKind::NativeReasoner);
    CHECK(parse_strategy_kind("tool", kind) && kind == StrategyKind::Tool);
    CHECK(parse_strategy_kind("web", kind) && kind == StrategyKind::Web);
    CHECK(!parse_strategy_kind("bogus", kind));

    CHECK(std::string(strategy_kind_name(StrategyKind::HopCompiler)) == "hop_compiler");
    CHECK(std::string(call_status_name(CallStatus::NoData)) == "NoData");
    CHECK(std::string(status_name(BenchStatus::Ok)) == "Ok");

    const std::string h = sha256_hex("synthetic-r230");
    CHECK(is_sha256_hex(h));
    CHECK(!is_sha256_hex("short"));
    CHECK(!is_sha256_hex(std::string(64u, 'G')));
}

void test_improvement_cost_pareto_paired_receipt() {
    const er::TaskSource source = er::make_task_source(make_suite(), "r230-synthetic-suite");
    const BenchReceipt r = run_strategy_benchmark(source, main_strategies(), base_options());

    CHECK(r.status == BenchStatus::Ok);
    CHECK(r.status_token == "OBSERVED");
    CHECK(r.schema_version == kSchemaVersion);
    CHECK(r.task_count == 8u);
    CHECK(r.heldout_task_count == 8u);
    CHECK(r.strategy_count == 4u);
    CHECK(r.outcomes.size() == 32u);
    CHECK(r.control_strategy == kControl);
    CHECK(std::string(suite_label()).find("SYNTHETIC") != std::string::npos);
    CHECK(verify_receipt(r));
    CHECK(is_sha256_hex(r.receipt_sha256));
    CHECK(is_sha256_hex(r.dataset_sha256));

    const StrategySummary * ar = find_summary(r, kControl);
    const StrategySummary * hop = find_summary(r, "hop-compiler");
    const StrategySummary * tool = find_summary(r, "tool-cheap");
    const StrategySummary * expensive = find_summary(r, "expensive-reasoner");
    CHECK(ar != nullptr && hop != nullptr && tool != nullptr && expensive != nullptr);
    if (ar == nullptr || hop == nullptr || tool == nullptr || expensive == nullptr) {
        return;
    }

    // Accuracy improvement vs AR control (synthetic fixtures).
    CHECK(ar->is_control);
    CHECK(ar->overall.rows == 8u);
    CHECK(ar->overall.graded == 8u);
    CHECK(ar->overall.passed == 4u);
    CHECK(ar->overall.failed == 4u);
    CHECK(ar->overall.accuracy_defined);
    CHECK(std::fabs(ar->overall.accuracy - 0.5) < 1e-12);

    CHECK(!hop->is_control);
    CHECK(hop->overall.graded == 8u);
    CHECK(hop->overall.passed == 8u);
    CHECK(hop->overall.failed == 0u);
    CHECK(hop->overall.accuracy_defined);
    CHECK(std::fabs(hop->overall.accuracy - 1.0) < 1e-12);

    // Cost accounting: tokens, depth, tool calls, latency, fallback.
    CHECK(ar->overall.tokens == 800u);
    CHECK(ar->overall.depth == 8u);
    CHECK(ar->overall.tool_calls == 0u);
    CHECK(std::fabs(ar->overall.latency_ms_total - 80.0) < 1e-12);
    CHECK(std::fabs(ar->overall.mean_latency_ms - 10.0) < 1e-12);
    CHECK(ar->overall.fallback_rows == 2u);
    CHECK(std::fabs(ar->overall.fallback_rate - 0.25) < 1e-12);

    CHECK(hop->overall.tokens == 640u);
    CHECK(hop->overall.depth == 16u);
    CHECK(hop->overall.tool_calls == 0u);
    CHECK(std::fabs(hop->overall.latency_ms_total - 64.0) < 1e-12);
    CHECK(std::fabs(hop->overall.mean_tokens - 80.0) < 1e-12);

    CHECK(tool->overall.tokens == 400u);
    CHECK(tool->overall.tool_calls == 16u);
    CHECK(std::fabs(tool->overall.mean_tool_calls - 2.0) < 1e-12);
    CHECK(std::fabs(tool->overall.latency_ms_total - 32.0) < 1e-12);

    CHECK(expensive->overall.tokens == 4000u);

    // Per-family / per-difficulty aggregates sum back to overall.
    CHECK(!hop->by_family.empty());
    CHECK(!hop->by_difficulty.empty());
    uint64_t fam_rows = 0u, fam_passed = 0u, fam_tokens = 0u;
    for (const auto & km : hop->by_family) {
        fam_rows += km.metrics.rows;
        fam_passed += km.metrics.passed;
        fam_tokens += km.metrics.tokens;
    }
    CHECK(fam_rows == hop->overall.rows);
    CHECK(fam_passed == hop->overall.passed);
    CHECK(fam_tokens == hop->overall.tokens);
    uint64_t diff_rows = 0u, diff_graded = 0u;
    for (const auto & km : hop->by_difficulty) {
        diff_rows += km.metrics.rows;
        diff_graded += km.metrics.graded;
    }
    CHECK(diff_rows == 8u);
    CHECK(diff_graded == 8u);

    // Paired comparison: hop-compiler vs AR control.
    CHECK(r.comparisons.size() == 3u);
    const PairedComparison * cp = find_comparison(r, "hop-compiler");
    CHECK(cp != nullptr);
    if (cp != nullptr) {
        CHECK(cp->control == kControl);
        CHECK(cp->defined);
        CHECK(cp->status_token == "OBSERVED");
        CHECK(cp->paired_count == 8u);
        CHECK(cp->n00 == 0u);
        CHECK(cp->n01 == 4u);
        CHECK(cp->n10 == 0u);
        CHECK(cp->n11 == 4u);
        CHECK(std::fabs(cp->control_accuracy - 0.5) < 1e-12);
        CHECK(std::fabs(cp->treatment_accuracy - 1.0) < 1e-12);
        CHECK(std::fabs(cp->risk_difference - 0.5) < 1e-12);
        CHECK(cp->mcnemar.defined);
        CHECK(cp->mcnemar.gain == 4u);
        CHECK(cp->mcnemar.loss == 0u);
        CHECK(cp->mcnemar.discordant == 4u);
        CHECK(cp->mcnemar.p_two_sided > 0.0 && cp->mcnemar.p_two_sided < 0.2);
        CHECK(cp->mcnemar.p_one_sided_greater < cp->mcnemar.p_two_sided);
        CHECK(cp->control_wilson.defined);
        CHECK(cp->treatment_wilson.defined);
        CHECK(cp->treatment_wilson.lower > cp->control_wilson.lower);
        CHECK(cp->bootstrap_ci.defined);
        CHECK(cp->bootstrap_ci.seed == base_options().bootstrap_seed);
        CHECK(cp->bootstrap_ci.resamples == 200u);
        CHECK(std::fabs(cp->bootstrap_ci.point - 0.5) < 1e-12);
        CHECK(cp->bootstrap_ci.lower <= cp->bootstrap_ci.point);
        CHECK(cp->bootstrap_ci.upper >= cp->bootstrap_ci.point);
    }

    const PairedComparison * tool_cp = find_comparison(r, "tool-cheap");
    CHECK(tool_cp != nullptr);
    if (tool_cp != nullptr) {
        CHECK(tool_cp->defined);
        CHECK(tool_cp->paired_count == 8u);
        CHECK(tool_cp->n01 == 0u && tool_cp->n10 == 0u);
        CHECK(tool_cp->n00 == 4u && tool_cp->n11 == 4u);
        CHECK(std::fabs(tool_cp->mcnemar.p_two_sided - 1.0) < 1e-12);
    }

    // Pareto efficiency: hop-compiler and tool-cheap are on the frontier;
    // AR control is dominated by hop-compiler; expensive-reasoner is dominated.
    CHECK(hop->pareto_efficient);
    CHECK(tool->pareto_efficient);
    CHECK(!ar->pareto_efficient);
    CHECK(has_string(ar->dominated_by, "hop-compiler"));
    CHECK(!expensive->pareto_efficient);
    CHECK(has_string(expensive->dominated_by, "hop-compiler"));
    CHECK(r.pareto_status == "OBSERVED");
    CHECK(r.pareto_frontier.size() == 2u);
    CHECK(has_string(r.pareto_frontier, "hop-compiler"));
    CHECK(has_string(r.pareto_frontier, "tool-cheap"));

    // Outcome rows carry response/evidence digests and usage.
    const OutcomeRow * row = find_outcome(r, "hop-compiler", "syn-t01");
    CHECK(row != nullptr);
    if (row != nullptr) {
        CHECK(row->executed);
        CHECK(row->graded);
        CHECK(row->passed);
        CHECK(row->grade_token == "PASS");
        CHECK(row->grade_defined);
        CHECK(row->status_token == "OK");
        CHECK(row->tokens == 80u);
        CHECK(row->depth == 2u);
        CHECK(row->evidence_count == 2u);
        CHECK(is_sha256_hex(row->response_sha256));
        CHECK(is_sha256_hex(row->evidence_sha256));
    }
}

void test_request_budget_and_equal_budget_enforcement() {
    const std::vector<er::TaskSpec> raw = make_suite();
    const er::TaskSource source = er::make_task_source(raw, "r230-budget-suite");
    const StrategyBudget budget = base_budget();

    // Every strategy must receive the same task pointer, budget and its config.
    struct Seen {
        std::vector<StrategyBudget> budgets;
        std::vector<std::string> tasks;
        std::map<std::string, std::string> config;
    };
    Seen seen;
    StrategyDescriptor control = make_strategy(
        kControl, StrategyKind::AR, budget,
        [&seen](const StrategyRequest & req) -> StrategyResult {
            seen.budgets.push_back(req.budget);
            seen.tasks.push_back(req.task->id);
            seen.config = req.config;
            StrategyResult res;
            res.response = req.task->expected_answer;
            res.usage.tokens = 10u;
            res.usage.depth = 1u;
            res.usage.latency_ms = 1.0;
            return res;
        });
    control.config["temperature"] = "0";
    StrategyDescriptor treat = make_strategy(
        "synthetic-treatment", StrategyKind::CoT, budget,
        [](const StrategyRequest & req) -> StrategyResult {
            StrategyResult res;
            res.response = req.task->expected_answer;
            res.usage.tokens = 10u;
            res.usage.depth = 1u;
            res.usage.latency_ms = 1.0;
            return res;
        });
    const BenchReceipt ok = run_strategy_benchmark(source, {control, treat}, base_options());
    CHECK(ok.status == BenchStatus::Ok);
    CHECK(seen.budgets.size() == 8u);
    CHECK(seen.tasks.size() == 8u);
    for (const auto & b : seen.budgets) {
        CHECK(b.max_tokens == budget.max_tokens);
        CHECK(b.max_depth == budget.max_depth);
        CHECK(b.max_tool_calls == budget.max_tool_calls);
        CHECK(b.max_latency_ms == budget.max_latency_ms);
    }
    CHECK(seen.config["temperature"] == "0");

    // Declared budget mismatch => RED:budget-mismatch.
    {
        StrategyDescriptor bad = treat;
        bad.budget.max_depth = budget.max_depth - 1u;
        const BenchReceipt r =
            run_strategy_benchmark(source, {control, bad}, base_options());
        CHECK(r.status == BenchStatus::Rejected);
        CHECK(r.status_token == "RED:budget-mismatch");
        CHECK(verify_receipt(r));
    }
    {
        StrategyDescriptor bad = treat;
        bad.budget.max_tokens = budget.max_tokens + 1u;
        const BenchReceipt r =
            run_strategy_benchmark(source, {control, bad}, base_options());
        CHECK(r.status_token == "RED:budget-mismatch");
    }

    // Runtime usage overrun => per-row RED:budget-exceeded and global RED.
    for (int mode = 0; mode < 4; ++mode) {
        StrategyDescriptor over = make_strategy(
            "synthetic-overrun", StrategyKind::Custom, budget,
            [mode](const StrategyRequest & req) -> StrategyResult {
                StrategyResult res;
                res.response = req.task->expected_answer;
                res.usage.tokens = 10u;
                res.usage.depth = 1u;
                res.usage.latency_ms = 1.0;
                if (mode == 0) res.usage.tokens = 513u;
                if (mode == 1) res.usage.depth = 5u;
                if (mode == 2) res.usage.tool_calls = 5u;
                if (mode == 3) res.usage.latency_ms = 100.5;
                return res;
            });
        const BenchReceipt r =
            run_strategy_benchmark(source, {control, over}, base_options());
        CHECK(r.status == BenchStatus::Rejected);
        CHECK(r.status_token == "RED:budget-exceeded");
        CHECK(verify_receipt(r));
        const OutcomeRow * row = find_outcome(r, "synthetic-overrun", "syn-t01");
        CHECK(row != nullptr && row->status_token == "RED:budget-exceeded");
    }

    // Invalid usage (NaN latency) and oversized response fail closed.
    {
        StrategyDescriptor nan_usage = make_strategy(
            "synthetic-nan", StrategyKind::Custom, budget,
            [](const StrategyRequest & req) -> StrategyResult {
                StrategyResult res;
                res.response = req.task->expected_answer;
                res.usage.latency_ms = std::numeric_limits<double>::quiet_NaN();
                return res;
            });
        const BenchReceipt r =
            run_strategy_benchmark(source, {control, nan_usage}, base_options());
        CHECK(r.status_token == "RED:invalid-usage");
        CHECK(verify_receipt(r));
    }
    {
        StrategyDescriptor huge = make_strategy(
            "synthetic-huge", StrategyKind::Custom, budget,
            [](const StrategyRequest & req) -> StrategyResult {
                StrategyResult res;
                res.response = req.task->expected_answer;
                res.response.append(kMaxResponseBytes + 1u, 'x');
                res.usage.tokens = 10u;
                res.usage.depth = 1u;
                res.usage.latency_ms = 1.0;
                return res;
            });
        // The huge strategy string is over the response cap; only run one task
        // worth of work by using a single-task source.
        const er::TaskSource one =
            er::make_task_source({make_task("syn-t01", "multi_hop", "easy", "answer-1")},
                                 "r230-huge-suite");
        BenchOptions opt = base_options();
        opt.control_strategy = "synthetic-huge";
        const BenchReceipt r = run_strategy_benchmark(one, {huge}, opt);
        CHECK(r.status_token == "RED:response-too-large");
        CHECK(verify_receipt(r));
    }
}

void test_failed_nodata_rows_and_missing_control() {
    std::vector<er::TaskSpec> raw;
    raw.push_back(make_task("syn-t01", "multi_hop", "easy", "answer-1"));
    raw.push_back(make_task("syn-t02", "native_reasoning", "medium", "answer-2"));
    raw.push_back(make_task("syn-t03", "tool_web_citation", "hard", "answer-3"));
    raw.push_back(make_task("syn-t04", "long_horizon_state", "easy", "answer-4"));
    const er::TaskSource source = er::make_task_source(raw, "r230-failure-suite");
    const StrategyBudget budget = base_budget();

    StrategyDescriptor control = make_strategy(
        kControl, StrategyKind::AR, budget,
        [](const StrategyRequest & req) -> StrategyResult {
            StrategyResult res;
            res.response = req.task->expected_answer;
            res.usage.tokens = 20u;
            res.usage.depth = 1u;
            res.usage.latency_ms = 2.0;
            return res;
        });
    StrategyDescriptor flaky = make_strategy(
        "flaky-strategy", StrategyKind::ReAct, budget,
        [](const StrategyRequest & req) -> StrategyResult {
            StrategyResult res;
            res.usage.tokens = 5u;
            res.usage.depth = 1u;
            res.usage.latency_ms = 1.0;
            if (req.task->id == "syn-t01") {
                res.status = CallStatus::Failed;
                res.status_token = "FAILED:synthetic-timeout";
                res.usage.tokens = 7u;
            } else if (req.task->id == "syn-t02") {
                res.status = CallStatus::NoData;
                res.status_token = "NODATA:synthetic-missing-context";
                res.usage.tokens = 3u;
            } else if (req.task->id == "syn-t03") {
                throw std::runtime_error("synthetic callback failure");
            } else {
                res.status = CallStatus::Ok;
                res.response = req.task->expected_answer;
            }
            return res;
        });
    StrategyDescriptor silent = make_strategy(
        "silent-strategy", StrategyKind::Tool, budget,
        [](const StrategyRequest &) -> StrategyResult {
            StrategyResult res;
            res.status = CallStatus::NoData;
            res.status_token = "NODATA:synthetic-unavailable";
            return res;
        });

    const BenchReceipt r =
        run_strategy_benchmark(source, {control, flaky, silent}, base_options());
    CHECK(r.status == BenchStatus::Ok);
    CHECK(r.status_token == "OBSERVED");
    CHECK(verify_receipt(r));

    const StrategySummary * ar = find_summary(r, kControl);
    const StrategySummary * fl = find_summary(r, "flaky-strategy");
    const StrategySummary * si = find_summary(r, "silent-strategy");
    CHECK(ar != nullptr && fl != nullptr && si != nullptr);
    if (ar != nullptr && fl != nullptr && si != nullptr) {
        CHECK(ar->overall.graded == 4u);
        CHECK(ar->overall.passed == 4u);

        CHECK(fl->overall.rows == 4u);
        CHECK(fl->overall.graded == 1u);
        CHECK(fl->overall.passed == 1u);
        CHECK(fl->overall.failed == 0u);
        CHECK(fl->overall.failed_runs == 2u); // Failed + exception
        CHECK(fl->overall.nodata_rows == 1u);
        CHECK(fl->overall.rejected_rows == 0u);
        CHECK(fl->overall.accuracy_defined);
        CHECK(std::fabs(fl->overall.accuracy - 1.0) < 1e-12);

        CHECK(si->overall.rows == 4u);
        CHECK(si->overall.graded == 0u);
        CHECK(si->overall.nodata_rows == 4u);
        CHECK(!si->overall.accuracy_defined);
        CHECK(std::fabs(si->overall.accuracy - 0.0) < 1e-12);
    }

    const OutcomeRow * failed_row = find_outcome(r, "flaky-strategy", "syn-t01");
    CHECK(failed_row != nullptr && failed_row->status_token == "FAILED:synthetic-timeout");
    CHECK(failed_row != nullptr && failed_row->tokens == 7u);
    const OutcomeRow * nodata_row = find_outcome(r, "flaky-strategy", "syn-t02");
    CHECK(nodata_row != nullptr &&
          nodata_row->status_token == "NODATA:synthetic-missing-context");
    const OutcomeRow * throw_row = find_outcome(r, "flaky-strategy", "syn-t03");
    CHECK(throw_row != nullptr && throw_row->status_token == "FAILED:exception");
    const OutcomeRow * ok_row = find_outcome(r, "flaky-strategy", "syn-t04");
    CHECK(ok_row != nullptr && ok_row->passed && ok_row->graded);

    const PairedComparison * cp = find_comparison(r, "flaky-strategy");
    CHECK(cp != nullptr);
    if (cp != nullptr) {
        CHECK(cp->defined);
        CHECK(cp->paired_count == 1u);
        CHECK(cp->n11 == 1u);
        CHECK(cp->status_token == "NODATA:insufficient-pairs");
    }
    const PairedComparison * no_pairs = find_comparison(r, "silent-strategy");
    CHECK(no_pairs != nullptr);
    if (no_pairs != nullptr) {
        CHECK(!no_pairs->defined);
        CHECK(no_pairs->paired_count == 0u);
        CHECK(no_pairs->status_token == "NODATA:no-pairs");
    }

    // All strategies failed / NODATA => typed NoData receipt.
    {
        StrategyDescriptor all_nodata = make_strategy(
            "nodata-only", StrategyKind::Custom, budget,
            [](const StrategyRequest &) -> StrategyResult {
                StrategyResult res;
                res.status = CallStatus::NoData;
                res.status_token = "NODATA:synthetic-offline";
                return res;
            });
        BenchOptions opt = base_options();
        opt.control_strategy = "nodata-only";
        const BenchReceipt nodata =
            run_strategy_benchmark(source, {all_nodata}, opt);
        CHECK(nodata.status == BenchStatus::NoData);
        CHECK(nodata.status_token == "NODATA:no-graded-outcomes");
        CHECK(verify_receipt(nodata));
        const StrategySummary * s = find_summary(nodata, "nodata-only");
        CHECK(s != nullptr && s->overall.nodata_rows == 4u);
    }

    // Missing / invalid configuration paths.
    {
        BenchOptions opt = base_options();
        opt.judge_id.clear();
        const BenchReceipt miss_judge = run_strategy_benchmark(source, {control}, opt);
        CHECK(miss_judge.status == BenchStatus::NoData);
        CHECK(miss_judge.status_token == "NODATA:missing-judge");
        CHECK(verify_receipt(miss_judge));
    }
    {
        const BenchReceipt no_strat = run_strategy_benchmark(source, {}, base_options());
        CHECK(no_strat.status == BenchStatus::NoData);
        CHECK(no_strat.status_token == "NODATA:no-strategies");
        CHECK(verify_receipt(no_strat));
    }
    {
        BenchOptions opt = base_options();
        opt.control_strategy = "does-not-exist";
        const BenchReceipt miss_ctl =
            run_strategy_benchmark(source, {control}, opt);
        CHECK(miss_ctl.status == BenchStatus::Rejected);
        CHECK(miss_ctl.status_token == "RED:missing-control-strategy");
        CHECK(verify_receipt(miss_ctl));
    }
    {
        BenchOptions opt = base_options();
        opt.min_pairs = 0u;
        const BenchReceipt bad_opt =
            run_strategy_benchmark(source, {control}, opt);
        CHECK(bad_opt.status_token == "RED:invalid-options");
        CHECK(verify_receipt(bad_opt));
    }
    {
        const BenchReceipt dup =
            run_strategy_benchmark(source, {control, control}, base_options());
        CHECK(dup.status_token == "RED:duplicate-strategy");
        CHECK(verify_receipt(dup));
    }
    {
        StrategyDescriptor no_fn;
        no_fn.name = "broken";
        no_fn.budget = budget;
        const BenchReceipt bad =
            run_strategy_benchmark(source, {control, no_fn}, base_options());
        CHECK(bad.status_token == "RED:invalid-strategy");
        CHECK(verify_receipt(bad));
    }
    {
        StrategyDescriptor bad_budget = control;
        bad_budget.name = "bad-budget";
        bad_budget.budget.max_tokens = 0u;
        const BenchReceipt bad =
            run_strategy_benchmark(source, {control, bad_budget}, base_options());
        CHECK(bad.status_token == "RED:invalid-strategy");
    }
    {
        BenchOptions opt = base_options();
        opt.judge_id = kControl; // producer == judge
        const BenchReceipt pj = run_strategy_benchmark(source, {control}, opt);
        CHECK(pj.status_token == "RED:producer-equals-judge");
        CHECK(verify_receipt(pj));
    }
    {
        StrategyDescriptor rejected = make_strategy(
            "rejecting-strategy", StrategyKind::Web, budget,
            [](const StrategyRequest &) -> StrategyResult {
                StrategyResult res;
                res.status = CallStatus::Rejected;
                res.status_token = "RED:synthetic-policy-refusal";
                return res;
            });
        const BenchReceipt rej =
            run_strategy_benchmark(source, {control, rejected}, base_options());
        CHECK(rej.status == BenchStatus::Rejected);
        CHECK(rej.status_token == "RED:synthetic-policy-refusal");
        CHECK(verify_receipt(rej));
    }
}

void test_leakage_contamination_and_tamper() {
    const StrategyBudget budget = base_budget();
    const std::vector<StrategyDescriptor> strategies = {ar_control(budget)};
    const BenchOptions opts = base_options();

    // Non-heldout split leakage.
    {
        std::vector<er::TaskSpec> raw = make_suite();
        raw[0].split = "test";
        raw[0].prompt += " split-leak";
        const er::TaskSource source = er::make_task_source(raw, "r230-leak-suite");
        const BenchReceipt r = run_strategy_benchmark(source, strategies, opts);
        CHECK(r.status == BenchStatus::Rejected);
        CHECK(r.status_token == "RED:heldout-leakage");
        CHECK(verify_receipt(r));
    }
    // Contaminated task id list.
    {
        const er::TaskSource source =
            er::make_task_source(make_suite(), "r230-contam-suite");
        BenchOptions o = opts;
        o.contaminated_task_ids = {"syn-t03"};
        const BenchReceipt r = run_strategy_benchmark(source, strategies, o);
        CHECK(r.status_token == "RED:contamination");
        CHECK(verify_receipt(r));
    }
    // Contaminated provenance marker.
    {
        std::vector<er::TaskSpec> raw = make_suite();
        raw[1].provenance = "contaminated-synthetic-source";
        const er::TaskSource source = er::make_task_source(raw, "r230-prov-suite");
        const BenchReceipt r = run_strategy_benchmark(source, strategies, opts);
        CHECK(r.status_token == "RED:contamination");
        CHECK(verify_receipt(r));
    }
    // Duplicate task id.
    {
        std::vector<er::TaskSpec> raw;
        raw.push_back(make_task("syn-dup", "multi_hop", "easy", "answer-1"));
        er::TaskSpec second = make_task("syn-dup", "multi_hop", "easy", "answer-2");
        second.prompt += " second";
        raw.push_back(second);
        const er::TaskSource source = er::make_task_source(raw, "r230-dup-id-suite");
        const BenchReceipt r = run_strategy_benchmark(source, strategies, opts);
        CHECK(r.status_token == "RED:duplicate-task");
        CHECK(verify_receipt(r));
    }
    // Duplicate task content/prompt across different ids.
    {
        std::vector<er::TaskSpec> raw;
        er::TaskSpec first = make_task("syn-dup-a", "multi_hop", "easy", "answer-1");
        er::TaskSpec second = make_task("syn-dup-b", "multi_hop", "easy", "answer-1");
        second.prompt = first.prompt;
        raw.push_back(first);
        raw.push_back(second);
        const er::TaskSource source = er::make_task_source(raw, "r230-dup-content-suite");
        const BenchReceipt r = run_strategy_benchmark(source, strategies, opts);
        CHECK(r.status_token == "RED:duplicate-task-content");
        CHECK(verify_receipt(r));
    }
    // Manifest tamper: mutate task after sealing.
    {
        er::TaskSource source = er::make_task_source(make_suite(), "r230-tamper-suite");
        source.tasks[0].expected_answer = "tampered-answer";
        const BenchReceipt r = run_strategy_benchmark(source, strategies, opts);
        CHECK(r.status_token == "RED:manifest-tamper");
        CHECK(verify_receipt(r));
    }
    // Manifest tamper: wrong seal string.
    {
        er::TaskSource source = er::make_task_source(make_suite(), "r230-tamper-suite");
        source.manifest_sha256 = std::string(64u, '0');
        const BenchReceipt r = run_strategy_benchmark(source, strategies, opts);
        CHECK(r.status_token == "RED:manifest-tamper");
        CHECK(verify_receipt(r));
    }
    // Expected manifest digest mismatch.
    {
        const er::TaskSource source =
            er::make_task_source(make_suite(), "r230-tamper-suite");
        BenchOptions o = opts;
        o.expected_manifest_sha256 = std::string(64u, 'a');
        const BenchReceipt r = run_strategy_benchmark(source, strategies, o);
        CHECK(r.status_token == "RED:manifest-tamper");
        CHECK(verify_receipt(r));
    }
    // Malformed task metadata.
    {
        std::vector<er::TaskSpec> raw = make_suite();
        raw[0].split = "bogus";
        const er::TaskSource source = er::make_task_source(raw, "r230-malformed-suite");
        const BenchReceipt r = run_strategy_benchmark(source, strategies, opts);
        CHECK(r.status_token == "RED:malformed-task");
        CHECK(verify_receipt(r));
    }
    // Failed task source passes through as typed NoData.
    {
        er::TaskSource source;
        source.status = er::RunStatus::NoData;
        source.token = "NODATA:empty-manifest";
        const BenchReceipt r = run_strategy_benchmark(source, strategies, opts);
        CHECK(r.status == BenchStatus::NoData);
        CHECK(r.status_token == "NODATA:empty-manifest");
        CHECK(verify_receipt(r));
    }
}

void test_determinism_and_receipt_verify() {
    const er::TaskSource source = er::make_task_source(make_suite(), "r230-synth-suite");
    const BenchOptions opts = base_options();
    const std::vector<StrategyDescriptor> built = main_strategies();

    const BenchReceipt a = run_strategy_benchmark(source, built, opts);
    const BenchReceipt b = run_strategy_benchmark(source, built, opts);
    CHECK(a.status == BenchStatus::Ok);
    CHECK(a.canonical_json == b.canonical_json);
    CHECK(a.receipt_sha256 == b.receipt_sha256);
    CHECK(a.dataset_sha256 == b.dataset_sha256);
    CHECK(verify_receipt(a));
    CHECK(verify_receipt(b));

    // Input strategy order is canonicalized.
    std::vector<StrategyDescriptor> reversed(built.rbegin(), built.rend());
    const BenchReceipt c = run_strategy_benchmark(source, reversed, opts);
    CHECK(c.status == BenchStatus::Ok);
    CHECK(c.canonical_json == a.canonical_json);
    CHECK(c.receipt_sha256 == a.receipt_sha256);

    // Every receipt mutation breaks verification.
    {
        BenchReceipt t = a;
        t.strategies[0].overall.tokens += 1u;
        CHECK(!verify_receipt(t));
    }
    {
        BenchReceipt t = a;
        t.status_token = "RED:tampered";
        CHECK(!verify_receipt(t));
    }
    {
        BenchReceipt t = a;
        t.outcomes[0].passed = !t.outcomes[0].passed;
        CHECK(!verify_receipt(t));
    }
    {
        BenchReceipt t = a;
        t.strategies[0].overall.accuracy = 0.123;
        CHECK(!verify_receipt(t));
    }
    {
        BenchReceipt t = a;
        t.receipt_sha256 = std::string(64u, '0');
        CHECK(!verify_receipt(t));
    }
    {
        BenchReceipt t = a;
        t.canonical_json.push_back(' ');
        CHECK(!verify_receipt(t));
    }
    {
        BenchReceipt t = a;
        t.comparisons[0].mcnemar.p_two_sided = 0.0001;
        CHECK(!verify_receipt(t));
    }

    // NoData and Rejected receipts are also sealed and verifiable.
    BenchOptions no_judge = base_options();
    no_judge.judge_id.clear();
    const BenchReceipt nd = run_strategy_benchmark(source, built, no_judge);
    CHECK(nd.status == BenchStatus::NoData);
    CHECK(verify_receipt(nd));

    BenchOptions no_ctl = base_options();
    no_ctl.control_strategy = "absent";
    const BenchReceipt rj = run_strategy_benchmark(source, built, no_ctl);
    CHECK(rj.status == BenchStatus::Rejected);
    CHECK(verify_receipt(rj));
}

void test_loader_overload_smoke() {
    // The eval_tasks loader overload fails closed with its typed token.
    et::LoadOptions load;
    load.path = "/tmp/opencode/r230/does-not-exist-tasks.jsonl";
    load.min_tasks = 1u;
    load.max_tasks = 8u;
    er::TaskComposeOptions compose;
    const std::vector<StrategyDescriptor> strategies = {ar_control(base_budget())};
    const BenchReceipt r =
        run_strategy_benchmark(load, compose, strategies, base_options());
    CHECK(r.status == BenchStatus::NoData);
    CHECK(r.status_token == "NODATA:file-not-found");
    CHECK(verify_receipt(r));
}

} // namespace

int main() {
    test_enums_and_helpers();
    test_improvement_cost_pareto_paired_receipt();
    test_request_budget_and_equal_budget_enforcement();
    test_failed_nodata_rows_and_missing_control();
    test_leakage_contamination_and_tamper();
    test_determinism_and_receipt_verify();
    test_loader_overload_smoke();

    std::printf("test_strategy_bench (SYNTHETIC fixtures): %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
