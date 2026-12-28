// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module query_planner; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// SYNTHETIC unit test for the clean-room deterministic query/task planner
// prototype (R177). All fixtures, tool/evidence names, costs and runner
// outcomes are synthetic. No wall clock or randomness is used.

#include "cyber_llama/query_planner.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace cyber_llama::query_planner;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool condition, const char * expression, int line) {
    ++g_checks;
    if (!condition) {
        ++g_failures;
        std::cerr << "FAIL line " << line << ": " << expression << "\n";
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

const PlanStep * find_step(const Plan & plan, std::string_view id) {
    for (const PlanStep & step : plan.steps) {
        if (step.id == id) return &step;
    }
    return nullptr;
}

uint32_t index_of(const Plan & plan, std::string_view id) {
    for (uint32_t i = 0u; i < plan.steps.size(); ++i) {
        if (plan.steps[i].id == id) return i;
    }
    return static_cast<uint32_t>(plan.steps.size());
}

bool topo_valid(const Plan & plan) {
    for (uint32_t i = 0u; i < plan.steps.size(); ++i) {
        const PlanStep & step = plan.steps[i];
        for (const std::string & dep : step.depends_on) {
            const uint32_t dep_index = index_of(plan, dep);
            if (dep_index >= i) return false;
        }
    }
    return true;
}

SubgoalSpec make_goal(const std::string & id, SubgoalKind kind,
                      const std::string & description, uint32_t tie_rank,
                      uint64_t tokens, const std::string & capability) {
    SubgoalSpec goal;
    goal.id = id;
    goal.kind = kind;
    goal.description = description;
    goal.tie_rank = tie_rank;
    goal.estimated_tokens = tokens;
    goal.required_capability = capability;
    goal.verifier.kind = VerifierKind::ToolSucceeded;
    goal.verifier.condition = "tool-ok";
    goal.verifier.required = true;
    goal.provenance = "synthetic:r177:goal:" + id;
    return goal;
}

ToolSpec make_tool(const std::string & id, const std::string & capability,
                   uint64_t tokens, uint64_t latency) {
    ToolSpec tool;
    tool.id = id;
    tool.capability = capability;
    tool.available = true;
    tool.token_cost = tokens;
    tool.latency_units = latency;
    tool.priority = 5u;
    tool.provenance = "synthetic:r177:tool-registry";
    return tool;
}

QueryRequest make_fixture() {
    QueryRequest request;
    request.query_id = "q-synthetic-0177";
    request.query =
            "SYNTHETIC: retrieve two evidence shards, fetch, compute, verify "
            "and synthesize a report";
    request.provenance = "synthetic:r177:query";
    request.linear_react_overhead_tokens_per_step = 8u;
    request.budget.max_depth = 8u;
    request.budget.max_nodes = 16u;
    request.budget.max_steps = 16u;
    request.budget.max_tokens = 512u;
    request.budget.max_tools = 10u;

    ContextAnchor anchor;
    anchor.id = "anchor-query";
    anchor.source = "synthetic:context:session-0177";
    anchor.digest = sha256_hex("synthetic-context-anchor-r177");
    anchor.provenance = "synthetic:r177:anchor";
    request.anchors.push_back(anchor);

    EvidenceSpec doc_a;
    doc_a.id = "doc-a";
    doc_a.kind = "document";
    doc_a.available = true;
    doc_a.anchor_id = "anchor-query";
    doc_a.provenance = "synthetic:r177:evidence";
    request.evidence.push_back(doc_a);
    EvidenceSpec doc_b = doc_a;
    doc_b.id = "doc-b";
    request.evidence.push_back(doc_b);

    request.tools.push_back(make_tool("search-a", "search", 10u, 3u));
    request.tools.push_back(make_tool("search-b", "search", 10u, 3u));
    request.tools.push_back(make_tool("fetch-a", "fetch", 12u, 4u));
    request.tools.push_back(make_tool("fetch-b", "fetch", 12u, 4u));
    request.tools.push_back(make_tool("compute-a", "compute", 8u, 2u));
    request.tools.push_back(make_tool("verify-a", "verify", 5u, 2u));
    request.tools.push_back(make_tool("synthesize-a", "synthesize", 6u, 2u));

    SubgoalSpec retrieve_a =
            make_goal("g_retrieve_a", SubgoalKind::Retrieve,
                      "retrieve synthetic shard A", 0u, 12u, "search");
    retrieve_a.required_evidence = {"doc-a"};
    retrieve_a.context_anchor_ids = {"anchor-query"};
    request.subgoals.push_back(retrieve_a);

    SubgoalSpec retrieve_b =
            make_goal("g_retrieve_b", SubgoalKind::Retrieve,
                      "retrieve synthetic shard B", 0u, 12u, "search");
    retrieve_b.required_evidence = {"doc-b"};
    retrieve_b.context_anchor_ids = {"anchor-query"};
    request.subgoals.push_back(retrieve_b);

    SubgoalSpec fetch =
            make_goal("g_fetch", SubgoalKind::ToolCall,
                      "fetch both synthetic shards", 0u, 14u, "fetch");
    fetch.depends_on = {"g_retrieve_b", "g_retrieve_a"}; // deliberately unsorted
    fetch.required_evidence = {"doc-a", "doc-b"};
    fetch.context_anchor_ids = {"anchor-query"};
    fetch.verifier.kind = VerifierKind::EvidencePresent;
    fetch.verifier.condition = "evidence-present";
    fetch.verifier.evidence_ids = {"doc-a", "doc-b"};
    request.subgoals.push_back(fetch);

    SubgoalSpec compute =
            make_goal("g_compute", SubgoalKind::Compute,
                      "compute synthetic metric", 0u, 11u, "compute");
    compute.depends_on = {"g_fetch"};
    compute.context_anchor_ids = {"anchor-query"};
    compute.verifier.kind = VerifierKind::OutputNonEmpty;
    compute.verifier.condition = "output-nonempty";
    request.subgoals.push_back(compute);

    SubgoalSpec verify =
            make_goal("g_verify", SubgoalKind::Verify,
                      "verify synthetic result", 0u, 9u, "verify");
    verify.depends_on = {"g_compute"};
    verify.required_evidence = {"doc-a"};
    verify.context_anchor_ids = {"anchor-query"};
    verify.verifier.kind = VerifierKind::Predicate;
    verify.verifier.condition = "predicate-ok";
    request.subgoals.push_back(verify);

    SubgoalSpec synthesize =
            make_goal("g_synthesize", SubgoalKind::Synthesize,
                      "synthesize synthetic report", 0u, 15u, "synthesize");
    synthesize.depends_on = {"g_verify"};
    synthesize.verifier.kind = VerifierKind::OutputNonEmpty;
    synthesize.verifier.condition = "output-nonempty";
    request.subgoals.push_back(synthesize);
    return request;
}

StepExecution success_execution(const PlanStep & step) {
    StepExecution execution;
    execution.success = true;
    execution.verifier_passed = true;
    execution.recoverable = false;
    execution.output_nonempty = true;
    execution.tokens_used = step.tokens;
    execution.tool_calls = step.tool_calls;
    execution.evidence_ids = step.required_evidence;
    for (const std::string & id : step.verifier.evidence_ids) {
        execution.evidence_ids.push_back(id);
    }
    return execution;
}

void test_valid_plan_and_decomposition() {
    const QueryRequest request = make_fixture();
    const Decomposition decomposition = decompose_query(request);
    CHECK(decomposition.ok());
    CHECK(decomposition.reason == "OK");
    CHECK(decomposition.subgoals.size() == 6u);
    CHECK(decomposition.subgoals.front().id == "g_compute");
    CHECK(decomposition.subgoals.back().id == "g_verify");
    for (const SubgoalSpec & goal : decomposition.subgoals) {
        if (goal.id == "g_fetch") {
            CHECK(goal.depends_on ==
                  std::vector<std::string>({"g_retrieve_a", "g_retrieve_b"}));
            CHECK(goal.verifier.evidence_ids ==
                  std::vector<std::string>({"doc-a", "doc-b"}));
        }
    }

    const Plan plan = cyber_llama::query_planner::plan(request);
    CHECK(plan.status == Status::Ok);
    CHECK(plan.reason == "OK");
    CHECK(plan.feasible);
    CHECK(plan.synthetic);
    CHECK(plan.control == kHierarchicalControl);
    CHECK(plan.node_count == 6u);
    CHECK(plan.step_count == 6u);
    CHECK(plan.edge_count == 5u);
    CHECK(plan.depth == 5u);
    CHECK(plan.wave_count == 5u);
    CHECK(plan.parallel_width == 2u);
    CHECK(plan.initial_frontier ==
          std::vector<std::string>({"g_retrieve_a", "g_retrieve_b"}));
    CHECK(plan.waves.size() == 5u);
    CHECK(plan.waves[0].size() == 2u);
    CHECK(plan.waves[1] == std::vector<std::string>({"g_fetch"}));
    CHECK(plan.waves[2] == std::vector<std::string>({"g_compute"}));
    CHECK(plan.waves[3] == std::vector<std::string>({"g_verify"}));
    CHECK(plan.waves[4] == std::vector<std::string>({"g_synthesize"}));
    CHECK(topo_valid(plan));

    const PlanStep * retrieve_a = find_step(plan, "g_retrieve_a");
    const PlanStep * retrieve_b = find_step(plan, "g_retrieve_b");
    const PlanStep * fetch = find_step(plan, "g_fetch");
    CHECK(retrieve_a != nullptr);
    CHECK(retrieve_b != nullptr);
    CHECK(fetch != nullptr);
    if (fetch != nullptr) {
        CHECK(fetch->tool_id == "fetch-a");
        CHECK(fetch->capability == "fetch");
        CHECK(fetch->tool_calls == 1u);
        CHECK(fetch->required_evidence ==
              std::vector<std::string>({"doc-a", "doc-b"}));
        CHECK(fetch->verifier.kind == VerifierKind::EvidencePresent);
        CHECK(fetch->verifier.condition == "evidence-present");
        CHECK(fetch->context_anchor_ids ==
              std::vector<std::string>({"anchor-query"}));
        CHECK(fetch->tokens == 26u);
        CHECK(fetch->latency_units == 4u);
        CHECK(fetch->level == 1u);
        CHECK(fetch->provenance == "synthetic:r177:goal:g_fetch");
    }
    if (retrieve_a != nullptr) {
        CHECK(retrieve_a->tool_id == "search-a"); // deterministic id tie-break
        CHECK(retrieve_a->kind == SubgoalKind::Retrieve);
        CHECK(retrieve_a->tokens == 22u);
        CHECK(retrieve_a->latency_units == 3u);
    }
    const PlanStep * verify = find_step(plan, "g_verify");
    CHECK(verify != nullptr);
    if (verify != nullptr) CHECK(verify->verifier.kind == VerifierKind::Predicate);

    CHECK(plan.estimated_tokens == 124u);
    CHECK(plan.estimated_tool_calls == 6u);
    CHECK(plan.estimated_latency_units == 13u);
    CHECK(plan.sequential_latency_units == 16u);
    CHECK(plan.tools_used ==
          std::vector<std::string>({"compute-a", "fetch-a", "search-a",
                                    "synthesize-a", "verify-a"}));
    CHECK(plan.evidence_used ==
          std::vector<std::string>({"doc-a", "doc-b"}));
    CHECK(plan.context_anchors.size() == 1u);
    if (plan.context_anchors.size() == 1u) {
        CHECK(plan.context_anchors[0].id == "anchor-query");
        CHECK(plan.context_anchors[0].digest ==
              sha256_hex("synthetic-context-anchor-r177"));
    }
    CHECK(plan.provenance == "synthetic:r177:query");
    CHECK(plan.input_sha256 ==
          compute_input_sha256(request, kHierarchicalControl));
    CHECK(plan.plan_sha256 == compute_plan_sha256(plan));
    CHECK(is_hex_sha256(plan.plan_sha256));
    CHECK(canonical_plan_json(plan).find("\"control\":\"hierarchical-dag\"") !=
          std::string::npos);

    std::string error;
    CHECK(verify_plan(plan, &error));
    CHECK(error.empty());
    CHECK(verify_plan(plan, request, &error));
    CHECK(error.empty());
}

void test_cycle_rejected() {
    QueryRequest request = make_fixture();
    for (SubgoalSpec & goal : request.subgoals) {
        if (goal.id == "g_retrieve_a") {
            goal.depends_on.push_back("g_synthesize");
        }
    }
    const Plan plan = cyber_llama::query_planner::plan(request);
    CHECK(plan.status == Status::RedCycle);
    CHECK(plan.reason == "RED:cycle");
    CHECK(status_is_red(plan.status));
    CHECK(!plan.feasible);
    CHECK(plan.detail.find("g_retrieve_a") != std::string::npos);
    CHECK(plan.steps.empty());
    std::string error;
    CHECK(verify_plan(plan, &error)); // failed receipts are still verifiable
    CHECK(verify_plan(plan, request, &error));

    const Plan linear = plan_linear_control(request);
    CHECK(linear.status == Status::RedCycle);
    CHECK(linear.reason == "RED:cycle");
    CHECK(linear.control == kLinearControl);
    CHECK(decompose_query(request).ok()); // cycles are a planning error
}

void test_missing_capability_tool_evidence() {
    {
        QueryRequest request = make_fixture();
        SubgoalSpec missing = make_goal("g_missing_capability", SubgoalKind::ToolCall,
                                        "call a synthetic missing capability", 0u,
                                        5u, "unavailable-capability-r177");
        missing.depends_on = {"g_compute"};
        request.subgoals.push_back(missing);
        const Decomposition decomposition = decompose_query(request);
        CHECK(decomposition.status == Status::NoDataMissingCapability);
        CHECK(decomposition.reason == "NODATA:missing-capability");
        const Plan plan = cyber_llama::query_planner::plan(request);
        CHECK(plan.status == Status::NoDataMissingCapability);
        CHECK(plan.reason == "NODATA:missing-capability");
        CHECK(status_is_nodata(plan.status));
        std::string error;
        CHECK(verify_plan(plan, &error));
    }
    {
        QueryRequest request = make_fixture();
        for (SubgoalSpec & goal : request.subgoals) {
            if (goal.id == "g_compute") goal.required_tool = "missing-tool";
        }
        const Plan plan = cyber_llama::query_planner::plan(request);
        CHECK(plan.status == Status::NoDataMissingTool);
        CHECK(plan.reason == "NODATA:missing-tool");
        CHECK(status_is_nodata(plan.status));
    }
    {
        QueryRequest request = make_fixture();
        for (SubgoalSpec & goal : request.subgoals) {
            if (goal.id == "g_fetch") {
                goal.required_evidence.push_back("doc-missing");
            }
        }
        const Decomposition decomposition = decompose_query(request);
        CHECK(decomposition.status == Status::NoDataMissingEvidence);
        CHECK(decomposition.reason == "NODATA:missing-evidence");
        const Plan plan = cyber_llama::query_planner::plan(request);
        CHECK(plan.status == Status::NoDataMissingEvidence);
        CHECK(plan.reason == "NODATA:missing-evidence");
        CHECK(status_is_nodata(plan.status));
    }
    {
        QueryRequest request = make_fixture();
        request.evidence[0].available = false; // doc-a unavailable
        const Plan plan = cyber_llama::query_planner::plan(request);
        CHECK(plan.status == Status::NoDataMissingEvidence);
        CHECK(plan.reason == "NODATA:missing-evidence");
    }
    {
        QueryRequest request = make_fixture();
        for (SubgoalSpec & goal : request.subgoals) {
            if (goal.id == "g_retrieve_a") {
                goal.context_anchor_ids.push_back("anchor-missing");
            }
        }
        const Plan plan = cyber_llama::query_planner::plan(request);
        CHECK(plan.status == Status::NoDataUnknownAnchor);
        CHECK(plan.reason == "NODATA:unknown-anchor");
        CHECK(status_is_nodata(plan.status));
    }
}

void test_empty_ambiguous_invalid() {
    {
        QueryRequest request = make_fixture();
        request.query.clear();
        const Plan plan = cyber_llama::query_planner::plan(request);
        CHECK(plan.status == Status::NoDataEmptyQuery);
        CHECK(plan.reason == "NODATA:empty-query");
        CHECK(status_is_nodata(plan.status));
        CHECK(decompose_query(request).reason == "NODATA:empty-query");
    }
    {
        QueryRequest request = make_fixture();
        request.query = "  \t ";
        const Plan plan = cyber_llama::query_planner::plan(request);
        CHECK(plan.status == Status::NoDataEmptyQuery);
        CHECK(plan.reason == "NODATA:empty-query");
    }
    {
        QueryRequest request = make_fixture();
        request.subgoals.clear();
        const Plan plan = cyber_llama::query_planner::plan(request);
        CHECK(plan.status == Status::NoDataEmptyGoals);
        CHECK(plan.reason == "NODATA:empty-goals");
    }
    {
        QueryRequest request = make_fixture();
        request.subgoals.push_back(request.subgoals[0]);
        const Plan plan = cyber_llama::query_planner::plan(request);
        CHECK(plan.status == Status::NoDataAmbiguousQuery);
        CHECK(plan.reason == "NODATA:ambiguous-query");
        CHECK(status_is_nodata(plan.status));
    }
    {
        QueryRequest request = make_fixture();
        request.require_single_root = true; // two roots: retrieve_a/retrieve_b
        const Plan plan = cyber_llama::query_planner::plan(request);
        CHECK(plan.status == Status::NoDataAmbiguousQuery);
        CHECK(plan.reason == "NODATA:ambiguous-query");
        CHECK(plan.detail.find("root-count=2") != std::string::npos);
    }
    {
        QueryRequest request = make_fixture();
        request.subgoals[2].depends_on.push_back("g_ghost");
        const Plan plan = cyber_llama::query_planner::plan(request);
        CHECK(plan.status == Status::NoDataUnknownDependency);
        CHECK(plan.reason == "NODATA:unknown-dependency");
    }
    {
        QueryRequest request = make_fixture();
        for (SubgoalSpec & goal : request.subgoals) {
            if (goal.id == "g_verify") {
                goal.verifier.kind = VerifierKind::None;
                goal.verifier.required = true;
            }
        }
        const Plan plan = cyber_llama::query_planner::plan(request);
        CHECK(plan.status == Status::NoDataInvalidGoal);
        CHECK(plan.reason == "NODATA:invalid-goal");
    }
}

void test_replan_after_failed_subgoal() {
    const QueryRequest request = make_fixture();
    const Plan first = cyber_llama::query_planner::plan(request);
    CHECK(first.status == Status::Ok);

    ReplanRequest event;
    event.failed_step_id = "g_fetch";
    event.failed_tool_id = "fetch-a";
    event.completed_step_ids = {"g_retrieve_a", "g_retrieve_b"};
    const ReplanResult replanned =
            replan_after_failure(request, first, event);
    CHECK(replanned.ok());
    CHECK(replanned.status == Status::Ok);
    CHECK(replanned.reason == "OK");
    CHECK(replanned.replanned);
    CHECK(replanned.plan.status == Status::Ok);
    CHECK(replanned.plan.feasible);
    CHECK(replanned.plan.revision == 2u);
    CHECK(replanned.plan.replanned_from_sha256 == first.plan_sha256);
    CHECK(replanned.plan.replanned_step_id == "g_fetch");
    CHECK(replanned.plan.plan_sha256 != first.plan_sha256);
    CHECK(replanned.plan.excluded_tools.size() == 1u);
    if (!replanned.plan.excluded_tools.empty()) {
        CHECK(replanned.plan.excluded_tools[0].step_id == "g_fetch");
        CHECK(replanned.plan.excluded_tools[0].tool_id == "fetch-a");
    }
    const PlanStep * new_fetch = find_step(replanned.plan, "g_fetch");
    CHECK(new_fetch != nullptr);
    if (new_fetch != nullptr) CHECK(new_fetch->tool_id == "fetch-b");
    const PlanStep * old_fetch = find_step(first, "g_fetch");
    CHECK(old_fetch != nullptr);
    if (old_fetch != nullptr) CHECK(old_fetch->tool_id == "fetch-a");
    std::string error;
    CHECK(verify_plan(replanned.plan, request, &error));
    CHECK(error.empty());

    // Both fetch tools are now excluded/non-viable: typed missing capability.
    ReplanRequest second_event;
    second_event.failed_step_id = "g_fetch";
    second_event.failed_tool_id = "fetch-b";
    second_event.completed_step_ids = {"g_retrieve_a", "g_retrieve_b"};
    const ReplanResult second =
            replan_after_failure(request, replanned.plan, second_event);
    CHECK(!second.ok());
    CHECK(second.status == Status::NoDataMissingCapability);
    CHECK(second.reason == "NODATA:missing-capability");
    CHECK(!second.replanned);
    CHECK(second.plan.status == Status::NoDataMissingCapability);

    ReplanRequest unknown;
    unknown.failed_step_id = "g_not_a_step";
    const ReplanResult missing_step =
            replan_after_failure(request, first, unknown);
    CHECK(missing_step.status == Status::NoDataUnknownStep);
    CHECK(missing_step.reason == "NODATA:unknown-step");

    Plan tampered = first;
    tampered.steps[0].tokens += 1u;
    const ReplanResult tamper_result =
            replan_after_failure(request, tampered, event);
    CHECK(tamper_result.status == Status::RedTamper);
    CHECK(tamper_result.reason == "RED:tamper");
    CHECK(status_is_red(tamper_result.status));
    CHECK(verify_plan(tamper_result.plan, &error));

    const Plan linear = plan_linear_control(request);
    CHECK(linear.status == Status::Ok);
    const ReplanResult linear_result =
            replan_after_failure(request, linear, event);
    CHECK(linear_result.status == Status::NoDataInvalidConfig);
    CHECK(linear_result.reason == "NODATA:invalid-config");
}

void test_budget_checks_and_cancellation() {
    const QueryRequest base = make_fixture();
    const Plan ok = cyber_llama::query_planner::plan(base);
    CHECK(ok.status == Status::Ok);
    CHECK(ok.estimated_tokens == 124u);

    struct BudgetCase {
        const char * dimension;
        void (*mutate)(Budget &);
    };
    const BudgetCase cases[] = {
        {"max-depth", [](Budget & b) { b.max_depth = 4u; }},
        {"max-nodes", [](Budget & b) { b.max_nodes = 5u; }},
        {"max-steps", [](Budget & b) { b.max_steps = 5u; }},
        {"max-tokens", [](Budget & b) { b.max_tokens = 123u; }},
        {"max-tools", [](Budget & b) { b.max_tools = 5u; }},
    };
    for (const BudgetCase & item : cases) {
        QueryRequest request = base;
        item.mutate(request.budget);
        const Plan plan = cyber_llama::query_planner::plan(request);
        CHECK(plan.status == Status::RedBudgetExceeded);
        CHECK(plan.reason == "RED:budget-exceeded");
        CHECK(plan.detail == item.dimension);
        CHECK(!plan.feasible);
        CHECK(status_is_red(plan.status));
        std::string error;
        CHECK(verify_plan(plan, request, &error));
        if (plan.steps.empty()) {
            CHECK(false);
        } else {
            Plan metric_tamper = plan;
            metric_tamper.steps[0].tokens += 1u;
            metric_tamper.plan_sha256 = compute_plan_sha256(metric_tamper);
            CHECK(!verify_plan(metric_tamper, &error));
            CHECK(error == "metric-mismatch");
        }
    }

    // Runtime token budget: two steps at 30 tokens hit a 50-token budget.
    {
        RunConfig config;
        config.override_budget = true;
        config.budget = base.budget;
        config.budget.max_tokens = 50u;
        const StepRunner runner = [](const PlanStep & step, uint32_t) {
            StepExecution execution = success_execution(step);
            execution.tokens_used = 30u;
            return execution;
        };
        const RunReport report =
                execute_hierarchical(base, ok, runner, config, nullptr);
        CHECK(report.status == Status::RedBudgetExceeded);
        CHECK(report.reason == "RED:budget-exceeded");
        CHECK(report.detail == "max-tokens");
        CHECK(report.budget_exceeded);
        CHECK(report.cancelled);
        CHECK(!report.ok);
        CHECK(report.steps_completed == 1u);
        CHECK(report.tokens_used == 60u);
        CHECK(report.final_plan.revision == 1u);
    }

    // Runtime step budget: each attempt counts, so three attempts exceed 2.
    {
        RunConfig config;
        config.override_budget = true;
        config.budget = base.budget;
        config.budget.max_steps = 2u;
        const StepRunner runner = [](const PlanStep & step, uint32_t) {
            return success_execution(step);
        };
        const RunReport report =
                execute_hierarchical(base, ok, runner, config, nullptr);
        CHECK(report.status == Status::RedBudgetExceeded);
        CHECK(report.detail == "max-steps");
        CHECK(report.budget_exceeded);
        CHECK(report.step_attempts == 3u);
    }

    // Caller cancellation observed right after the first step.
    {
        CancelToken token;
        const StepRunner runner = [&token](const PlanStep & step, uint32_t) {
            token.cancel("operator-cancel");
            return success_execution(step);
        };
        const RunReport report =
                execute_hierarchical(base, ok, runner, RunConfig{}, &token);
        CHECK(report.status == Status::RedCancelled);
        CHECK(report.reason == "RED:cancelled");
        CHECK(report.detail == "operator-cancel");
        CHECK(report.cancelled);
        CHECK(!report.budget_exceeded);
        CHECK(!report.ok);
        CHECK(token.is_cancelled());
        CHECK(token.reason == "operator-cancel");
    }
}

void test_execute_replan_and_linear_execution() {
    const QueryRequest request = make_fixture();
    const Plan hierarchical = cyber_llama::query_planner::plan(request);
    CHECK(hierarchical.status == Status::Ok);

    uint32_t failure_calls = 0u;
    const StepRunner runner = [&failure_calls](const PlanStep & step,
                                               uint32_t attempt) {
        if (step.id == "g_retrieve_a" && step.tool_id == "search-a" &&
            attempt == 1u) {
            ++failure_calls;
            StepExecution failed;
            failed.success = false;
            failed.verifier_passed = true;
            failed.recoverable = true;
            failed.output_nonempty = false;
            failed.tokens_used = 7u;
            failed.tool_calls = 1u;
            failed.detail = "synthetic-search-a-timeout";
            return failed;
        }
        return success_execution(step);
    };
    const RunReport report =
            execute_hierarchical(request, hierarchical, runner, RunConfig{},
                                 nullptr);
    CHECK(report.ok);
    CHECK(report.status == Status::Ok);
    CHECK(report.reason == "OK");
    CHECK(report.replan_attempted);
    CHECK(report.replan_succeeded);
    CHECK(report.replans == 1u);
    CHECK(report.plan_revision == 2u);
    CHECK(report.final_plan.revision == 2u);
    CHECK(report.steps_completed == 6u);
    CHECK(report.step_attempts == 7u);
    CHECK(report.frontier_rounds == 6u);
    CHECK(report.tokens_used == 131u); // 7 failed + 124 successful
    CHECK(report.tool_calls == 7u);
    CHECK(report.attempts.size() == 7u);
    CHECK(report.execution_order.size() == 7u);
    CHECK(failure_calls == 1u);
    const PlanStep * final_retrieve =
            find_step(report.final_plan, "g_retrieve_a");
    CHECK(final_retrieve != nullptr);
    if (final_retrieve != nullptr) {
        CHECK(final_retrieve->tool_id == "search-b");
    }
    std::string error;
    CHECK(verify_plan(report.final_plan, request, &error));

    bool saw_failed_attempt = false;
    bool saw_recovery_attempt = false;
    for (const StepAttempt & attempt : report.attempts) {
        if (attempt.step_id == "g_retrieve_a" && attempt.attempt == 1u) {
            CHECK(!attempt.success);
            CHECK(attempt.recoverable);
            CHECK(attempt.tool_id == "search-a");
            saw_failed_attempt = true;
        }
        if (attempt.step_id == "g_retrieve_a" && attempt.attempt == 2u) {
            CHECK(attempt.success);
            CHECK(attempt.tool_id == "search-b");
            saw_recovery_attempt = true;
        }
    }
    CHECK(saw_failed_attempt);
    CHECK(saw_recovery_attempt);

    // No replans allowed: the same recoverable failure is a typed RED.
    {
        RunConfig config;
        config.allow_replan = false;
        const RunReport report2 =
                execute_hierarchical(request, hierarchical, runner, config,
                                     nullptr);
        CHECK(report2.status == Status::RedStepFailed);
        CHECK(report2.reason == "RED:step-failed");
        CHECK(!report2.replan_attempted);
        CHECK(report2.steps_completed == 0u);
    }

    // Linear single-pass control succeeds on its own plan with larger cost.
    const ControlComparison comparison = compare_linear_control(request);
    const StepRunner success_runner = [](const PlanStep & step, uint32_t) {
        return success_execution(step);
    };
    const RunReport linear_report =
            execute_linear_control(request, comparison.linear, success_runner,
                                   RunConfig{}, nullptr);
    CHECK(linear_report.ok);
    CHECK(linear_report.status == Status::Ok);
    CHECK(linear_report.steps_completed == 6u);
    CHECK(linear_report.step_attempts == 6u);
    CHECK(linear_report.frontier_rounds == 6u);
    CHECK(linear_report.tokens_used == 172u);
    CHECK(!linear_report.replan_attempted);
    CHECK(linear_report.plan_revision == 1u);
    CHECK(verify_plan(linear_report.final_plan, request, &error));
}

void test_deterministic_tiebreak_and_tamper() {
    const QueryRequest request = make_fixture();
    const Plan first = cyber_llama::query_planner::plan(request);
    const Plan second = cyber_llama::query_planner::plan(request);
    CHECK(first.status == Status::Ok);
    CHECK(first.plan_sha256 == second.plan_sha256);
    CHECK(first.input_sha256 == second.input_sha256);
    CHECK(canonical_plan_json(first) == canonical_plan_json(second));

    // Permuting declaration order must not change the hierarchical plan
    // (canonical input hash sorts the descriptors).
    QueryRequest reversed = request;
    std::reverse(reversed.subgoals.begin(), reversed.subgoals.end());
    std::reverse(reversed.tools.begin(), reversed.tools.end());
    std::reverse(reversed.evidence.begin(), reversed.evidence.end());
    std::reverse(reversed.anchors.begin(), reversed.anchors.end());
    const Plan permuted = cyber_llama::query_planner::plan(reversed);
    CHECK(permuted.status == Status::Ok);
    CHECK(permuted.plan_sha256 == first.plan_sha256);
    CHECK(permuted.input_sha256 == first.input_sha256);
    CHECK(permuted.initial_frontier == first.initial_frontier);
    CHECK(find_step(permuted, "g_retrieve_a") != nullptr);
    const PlanStep * permuted_a = find_step(permuted, "g_retrieve_a");
    if (permuted_a != nullptr) CHECK(permuted_a->tool_id == "search-a");

    // Explicit tie_rank has priority over lexicographic id.
    QueryRequest ranked = request;
    for (SubgoalSpec & goal : ranked.subgoals) {
        if (goal.id == "g_retrieve_a") goal.tie_rank = 3u;
        if (goal.id == "g_retrieve_b") goal.tie_rank = 1u;
    }
    const Plan ranked_plan = cyber_llama::query_planner::plan(ranked);
    CHECK(ranked_plan.status == Status::Ok);
    CHECK(ranked_plan.initial_frontier ==
          std::vector<std::string>({"g_retrieve_b", "g_retrieve_a"}));
    CHECK(topo_valid(ranked_plan));

    // SHA-256 self-check and canonical plan digest.
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(first.plan_sha256 == sha256_hex(canonical_plan_json(first)));

    // Field mutation without digest recomputation -> digest tamper.
    Plan tampered = first;
    tampered.steps[0].tokens += 1u;
    std::string error;
    CHECK(!verify_plan(tampered, &error));
    CHECK(error.find("tamper") != std::string::npos);
    CHECK(!verify_plan(tampered, request, &error));
    const RunReport tamper_report =
            execute_hierarchical(request, tampered,
                                 [](const PlanStep & step, uint32_t) {
                                     return success_execution(step);
                                 },
                                 RunConfig{}, nullptr);
    CHECK(tamper_report.status == Status::RedTamper);
    CHECK(tamper_report.reason == "RED:tamper");

    // Mutation with recomputed digest -> internal metric consistency catches it.
    Plan metric_tamper = first;
    metric_tamper.steps[0].tokens += 1u;
    metric_tamper.plan_sha256 = compute_plan_sha256(metric_tamper);
    CHECK(!verify_plan(metric_tamper, &error));
    CHECK(error == "metric-mismatch");

    // Input binding: mutate input hash and recompute plan digest; standalone
    // verify passes shape but verify against the request rejects it.
    Plan input_tamper = first;
    input_tamper.input_sha256 = std::string(64u, '0');
    input_tamper.plan_sha256 = compute_plan_sha256(input_tamper);
    CHECK(verify_plan(input_tamper, &error));
    CHECK(!verify_plan(input_tamper, request, &error));
    CHECK(error.find("input-sha256") != std::string::npos);

    Plan digest_tamper = first;
    digest_tamper.plan_sha256 = std::string(64u, '0');
    CHECK(!verify_plan(digest_tamper, &error));
    CHECK(error.find("tamper") != std::string::npos);
}

void test_linear_control_comparison() {
    const QueryRequest request = make_fixture();
    const ControlComparison comparison = compare_linear_control(request);
    CHECK(comparison.hierarchical.status == Status::Ok);
    CHECK(comparison.linear.status == Status::Ok);
    CHECK(comparison.both_feasible);
    CHECK(!comparison.hierarchical_only);
    CHECK(!comparison.linear_budget_rejected);
    CHECK(comparison.hierarchical_waves == 5u);
    CHECK(comparison.linear_waves == 6u);
    CHECK(comparison.hierarchical_tokens == 124u);
    CHECK(comparison.linear_tokens == 172u);
    CHECK(comparison.token_delta == -48);
    CHECK(comparison.hierarchical_latency_units == 13u);
    CHECK(comparison.linear_latency_units == 16u);
    CHECK(comparison.latency_delta == -3);
    CHECK(comparison.sequential_latency_units == 16u);
    CHECK(comparison.latency_improvement_pct > 18.0);
    CHECK(comparison.latency_improvement_pct < 19.0);
    CHECK(comparison.verdict == "hierarchical-cheaper");
    CHECK(comparison.linear.control == kLinearControl);
    CHECK(comparison.linear.steps.size() == 6u);
    CHECK(comparison.linear.parallel_width == 1u);
    for (const std::vector<std::string> & wave : comparison.linear.waves) {
        CHECK(wave.size() == 1u);
    }
    CHECK(comparison.linear.steps[0].tokens == 30u); // 22 + 8 scaffold
    CHECK(comparison.linear.initial_frontier ==
          std::vector<std::string>({"g_retrieve_a"}));
    std::string error;
    CHECK(verify_plan(comparison.hierarchical, request, &error));
    CHECK(verify_plan(comparison.linear, request, &error));

    // Same runner, both succeed, hierarchical cost is lower.
    const StepRunner runner = [](const PlanStep & step, uint32_t) {
        return success_execution(step);
    };
    const RunReport hierarchical_run =
            execute_hierarchical(request, comparison.hierarchical, runner,
                                 RunConfig{}, nullptr);
    const RunReport linear_run =
            execute_linear_control(request, comparison.linear, runner,
                                   RunConfig{}, nullptr);
    CHECK(hierarchical_run.ok);
    CHECK(linear_run.ok);
    CHECK(hierarchical_run.tokens_used == 124u);
    CHECK(linear_run.tokens_used == 172u);
    CHECK(hierarchical_run.tokens_used < linear_run.tokens_used);
    CHECK(hierarchical_run.frontier_rounds < linear_run.frontier_rounds);

    // Tight token budget: hierarchical (124) fits, linear (172) is RED.
    QueryRequest tight = request;
    tight.budget.max_tokens = 128u;
    const ControlComparison tight_comparison = compare_linear_control(tight);
    CHECK(tight_comparison.hierarchical.status == Status::Ok);
    CHECK(tight_comparison.linear.status == Status::RedBudgetExceeded);
    CHECK(tight_comparison.linear.reason == "RED:budget-exceeded");
    CHECK(tight_comparison.linear.detail == "max-tokens");
    CHECK(!tight_comparison.both_feasible);
    CHECK(tight_comparison.hierarchical_only);
    CHECK(tight_comparison.linear_budget_rejected);
    CHECK(tight_comparison.verdict ==
          "hierarchical-succeeds-linear-budget-rejected");

    // Declaration order that violates a dependency is rejected by the linear
    // control, while the hierarchical planner still succeeds.
    QueryRequest reordered = request;
    std::reverse(reordered.subgoals.begin(), reordered.subgoals.end());
    const Plan linear_reordered = plan_linear_control(reordered);
    CHECK(linear_reordered.status == Status::RedDependencyOrder);
    CHECK(linear_reordered.reason == "RED:dependency-order");
    const Plan hierarchical_reordered = cyber_llama::query_planner::plan(reordered);
    CHECK(hierarchical_reordered.status == Status::Ok);
    CHECK(hierarchical_reordered.plan_sha256 == comparison.hierarchical.plan_sha256);
}

void test_scope_and_status_helpers() {
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    const std::string note = scope_note();
    CHECK(note.find("synthetic") != std::string::npos);
    CHECK(note.find("classical CPU") != std::string::npos);
    CHECK(note.find("no quantum") != std::string::npos);
    CHECK(std::string(status_token(Status::Ok)) == "OK");
    CHECK(std::string(status_token(Status::RedTamper)) == "RED:tamper");
    CHECK(std::string(status_token(Status::NoDataMissingTool)) ==
          "NODATA:missing-tool");
    CHECK(status_is_red(Status::RedCycle));
    CHECK(status_is_red(Status::RedBudgetExceeded));
    CHECK(!status_is_red(Status::NoDataMissingCapability));
    CHECK(status_is_nodata(Status::NoDataEmptyQuery));
    CHECK(status_is_nodata(Status::NoDataAmbiguousQuery));
    CHECK(!status_is_nodata(Status::RedCycle));
    CHECK(is_hex_sha256(sha256_hex("synthetic")));
    CHECK(!is_hex_sha256("not-a-digest"));
    CHECK(find_step(cyber_llama::query_planner::plan(make_fixture()), "g_fetch") !=
          nullptr);
}

} // namespace

int main() {
    std::cout << "[SYNTHETIC] R177 query planner unit test\n";
    test_valid_plan_and_decomposition();
    test_cycle_rejected();
    test_missing_capability_tool_evidence();
    test_empty_ambiguous_invalid();
    test_replan_after_failed_subgoal();
    test_budget_checks_and_cancellation();
    test_execute_replan_and_linear_execution();
    test_deterministic_tiebreak_and_tamper();
    test_linear_control_comparison();
    test_scope_and_status_helpers();
    std::cout << "[SYNTHETIC] checks=" << g_checks
              << " failures=" << g_failures << "\n";
    if (g_failures != 0) {
        std::cerr << "[SYNTHETIC] FAILED\n";
        return 1;
    }
    std::cout << "[SYNTHETIC] PASS\n";
    return 0;
}
