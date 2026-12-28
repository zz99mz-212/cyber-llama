// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module loop_layer_allocator; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
//
// P2-A4 runtime adapter: consumes a validated RuntimeDepthPlan in the looped
// transformer / llama-graph per-layer loop path (opt-in, default off). Pure
// classical CPU control logic; deterministic; no wall clock, no randomness, no
// quantum/physical claim. Fail-closed: malformed / out-of-range / over-budget /
// duplicate / missing-coverage / unsupported-mode plans reject with typed
// NODATA and never alter default (env unset) execution.
#pragma once

#include "cyber_llama/loop_layer_allocator.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace loop_alloc {

// Environment variable read by the llama-graph runtime path. When unset/empty
// (default) the per-layer adapter is OFF and the graph is unchanged. Accepted
// value: either a serialized plan text (serialize_runtime_depth_plan) or
// "@<path>" to a text file containing it. An optional budget cap is read from
// CYBER_LLAMA_LOOP_DEPTH_BUDGET (integer, 0/unset = plan total_budget).
inline constexpr const char * kRuntimePlanEnvVar = "CYBER_LLAMA_LOOP_DEPTH_PLAN";
inline constexpr const char * kRuntimeBudgetEnvVar = "CYBER_LLAMA_LOOP_DEPTH_BUDGET";

enum class RuntimePlanCoverage : int32_t {
    ScheduledLayersOnly = 0, // unscheduled model layers run depth 1 (Banach)
    FullModel = 1,           // every layer 0..n_layer-1 must appear in plan
    ExplicitCoreRange = 2,   // every layer [core_start, core_end) must appear
};

struct RuntimeGraphConfig {
    int32_t n_layer = 0;                    // model layer count, [1, kHardMaxLayers]
    int32_t core_start = -1;                // optional explicit core range
    int32_t core_end = -1;
    int32_t max_total_evals = 0;            // 0 = plan.total_budget
    RuntimePlanCoverage coverage = RuntimePlanCoverage::ScheduledLayersOnly;
    double anchor_weight = 0.25;            // anchored-mode mix toward layer input
};

// Resolved per-model-layer schedule ready for graph consumption. depth/mode/
// evals/scheduled are indexed by model layer 0..n_layer-1; unscheduled layers
// get depth=1, mode=Banach, evals=1 so a partial core schedule leaves the rest
// of the model as a single traversal.
struct RuntimeLayerPlan {
    Status status = Status::NoDataInvalidConfig;
    std::string reason = "NODATA:invalid-config";
    int32_t n_layer = 0;
    int32_t n_scheduled = 0;
    int32_t scheduled_evals = 0;      // sum of plan.schedule[].evals
    int32_t graph_total_evals = 0;    // sum over all model layers (incl. depth 1)
    int32_t total_budget = 0;
    int32_t max_depth = 0;
    std::vector<int32_t> depth;
    std::vector<int32_t> mode;
    std::vector<int32_t> evals;
    std::vector<int32_t> scheduled;   // 1 if explicitly in the plan
};

// Serialize a RuntimeDepthPlan into a deterministic compact text form:
//   CRP1;n_layers=<count>;total_budget=<b>;used_budget=<u>;sched=<l>:<m>:<d>:<e>,...
// Fails to an empty string if the plan schedule is empty or exceeds hard caps.
std::string serialize_runtime_depth_plan(const RuntimeDepthPlan & plan);

// Parse the compact text back into a RuntimeDepthPlan. Strict, deterministic,
// fail-closed: duplicate/unknown/missing fields, malformed integers, duplicate
// layers, out-of-range layers/depths/modes, eval mismatch and budget overrun
// return a typed NODATA plan (status != Ok, schedule empty). Parsed plans carry
// live_runtime_supported=true, live_runtime_reason="OK:runtime-adapter-ready".
RuntimeDepthPlan parse_runtime_depth_plan_text(const std::string & text);

// Validate and resolve a RuntimeDepthPlan against model geometry/budget for
// the per-layer runtime adapter. Supports Banach (1 eval/pass) and Anchored
// (1 eval/pass) modes; Heun/Accelerated/Rk4Lite reject typed
// NODATA:runtime-mode-unsupported (fail-closed, never approximated).
RuntimeLayerPlan validate_runtime_depth_plan_for_graph(
        const RuntimeDepthPlan & plan,
        const RuntimeGraphConfig & cfg);

// Runtime environment check used by llama-context/graph (never throws).
// Env unset/empty => returns true with active=false. On parse/validation
// failure returns false and fills reason; global_loop_mode/n_loops non-OFF
// loop together with a depth plan is rejected NODATA:runtime-plan-loop-conflict.
bool runtime_env_plan_check(int32_t n_layer,
                           int32_t global_loop_mode,
                           int32_t global_loop_n_loops,
                           bool & active,
                           int32_t & graph_total_evals,
                           std::string & reason_out);

// Read + parse + validate the env plan exactly like the graph path. Unset env
// yields status=NoDataMissingLayer reason="NODATA:runtime-plan-inactive".
RuntimeLayerPlan runtime_env_layer_plan(int32_t n_layer,
                                        int32_t global_loop_mode,
                                        int32_t global_loop_n_loops,
                                        int32_t budget_cap_override = 0);

// Deterministic callback engine for captured replay and unit cutwires. Between
// layers the state is carried sequentially (layer 0 then 1 ...); each layer l
// applies `apply` depth[l] times to the incoming state. For Anchored mode,
// after each application the result is blended with that layer's input anchor:
// h <- (1-anchor_weight)*F(h) + anchor_weight*h_anchor. For Banach mode h <- F(h).
using RuntimeApplyFn = int32_t (*)(int32_t layer, int32_t iteration, int32_t mode,
                                   int32_t dim, const double * h_in, double * h_out,
                                   void * ctx);

struct RuntimeExecutionResult {
    Status status = Status::NoDataInvalidConfig;
    std::string reason = "NODATA:invalid-config";
    int32_t n_layer = 0;
    int32_t total_evals = 0;
    int32_t budget_cap = 0;
    std::vector<int32_t> evals_by_layer;
    std::vector<int32_t> depth_by_layer;
    std::vector<double> final_state;
    double final_norm = kNotAvailable;
};

RuntimeExecutionResult execute_runtime_layer_plan(
        const RuntimeLayerPlan & plan,
        const RuntimeGraphConfig & cfg,
        int32_t dim,
        const std::vector<double> & h0,
        RuntimeApplyFn apply,
        void * ctx);

} // namespace loop_alloc
} // namespace cyber_llama
