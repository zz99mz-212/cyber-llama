// R230 clean-room deterministic strategy benchmark harness prototype.
//
// SYNTHETIC benchmark orchestration only: no model inference, GPU, network,
// clock or filesystem access. Grading is delegated to eval_runner; paired
// statistics are delegated to nextgen_eval.

#include "cyber_llama/strategy_bench.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace strategy_bench {

// ---------------------------------------------------------------------------
// Identity / honesty strings

const char * execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * scope_note() noexcept {
    return "Deterministic CPU-only strategy benchmark orchestration over caller-supplied "
           "callbacks and synthetic tasks; grading via eval_runner; paired statistics via "
           "nextgen_eval; no live model inference, GPU, network or clock dependency.";
}

const char * suite_label() noexcept {
    return "SYNTHETIC deterministic strategy benchmark receipts; NOT A LIVE BENCHMARK; "
           "no model inference is performed by this module.";
}

const char * status_name(BenchStatus status) noexcept {
    switch (status) {
        case BenchStatus::Ok: return "Ok";
        case BenchStatus::NoData: return "NoData";
        case BenchStatus::Rejected: return "Rejected";
    }
    return "NoData";
}

const char * strategy_kind_name(StrategyKind kind) noexcept {
    switch (kind) {
        case StrategyKind::AR: return "ar";
        case StrategyKind::CoT: return "cot";
        case StrategyKind::ReAct: return "react";
        case StrategyKind::MultiHop: return "multi_hop";
        case StrategyKind::HopCompiler: return "hop_compiler";
        case StrategyKind::NativeReasoner: return "native_reasoner";
        case StrategyKind::Tool: return "tool";
        case StrategyKind::Web: return "web";
        case StrategyKind::Custom: return "custom";
    }
    return "custom";
}

bool parse_strategy_kind(const std::string & name, StrategyKind & out) noexcept {
    for (size_t i = 0; i < kStrategyKindCount; ++i) {
        const StrategyKind kind = static_cast<StrategyKind>(i);
        if (name == strategy_kind_name(kind)) {
            out = kind;
            return true;
        }
    }
    return false;
}

const char * call_status_name(CallStatus status) noexcept {
    switch (status) {
        case CallStatus::Ok: return "Ok";
        case CallStatus::Failed: return "Failed";
        case CallStatus::NoData: return "NoData";
        case CallStatus::Rejected: return "Rejected";
    }
    return "Failed";
}

std::string sha256_hex(const std::string & bytes) {
    return nextgen_eval::sha256_hex(bytes);
}

bool is_sha256_hex(const std::string & s) noexcept {
    if (s.size() != 64u) {
        return false;
    }
    for (char c : s) {
        const bool digit = c >= '0' && c <= '9';
        const bool lower = c >= 'a' && c <= 'f';
        if (!digit && !lower) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Small deterministic JSON writer helpers

namespace {

void json_escape_into(std::string & out, const std::string & s) {
    out.push_back('"');
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

std::string json_string(const std::string & s) {
    std::string out;
    json_escape_into(out, s);
    return out;
}

std::string json_bool(bool v) {
    return v ? "true" : "false";
}

std::string json_uint(uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%llu", static_cast<unsigned long long>(v));
    return std::string(buf);
}

std::string json_size(size_t v) {
    return json_uint(static_cast<uint64_t>(v));
}

std::string json_number(double v) {
    if (!std::isfinite(v)) {
        return "null";
    }
    if (v == 0.0) {
        return "0";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

std::string json_string_array(const std::vector<std::string> & items) {
    std::string s = "[";
    for (size_t i = 0; i < items.size(); ++i) {
        if (i != 0u) {
            s.push_back(',');
        }
        s += json_string(items[i]);
    }
    s.push_back(']');
    return s;
}

std::string json_config(const std::map<std::string, std::string> & config) {
    std::string s = "{";
    bool first = true;
    for (const auto & kv : config) {
        if (!first) {
            s.push_back(',');
        }
        first = false;
        s += json_string(kv.first);
        s.push_back(':');
        s += json_string(kv.second);
    }
    s.push_back('}');
    return s;
}

bool has_prefix(const std::string & s, const char * prefix) {
    const std::string p(prefix);
    return s.size() >= p.size() && s.compare(0u, p.size(), p) == 0;
}

void append_unique(std::vector<std::string> & items, const std::string & token) {
    if (std::find(items.begin(), items.end(), token) == items.end()) {
        items.push_back(token);
    }
}

std::string lower_ascii(const std::string & s) {
    std::string out = s;
    for (char & c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

bool is_red_token(const std::string & token) {
    return has_prefix(token, "RED:");
}

bool is_nodata_token(const std::string & token) {
    return has_prefix(token, "NODATA:");
}

bool is_failed_token(const std::string & token) {
    return has_prefix(token, "FAILED:");
}

std::string sanitized_status_token(const std::string & raw,
                                   CallStatus status,
                                   const char * fallback) {
    if (status == CallStatus::Ok) {
        return "OK";
    }
    const char * prefix = "FAILED:";
    switch (status) {
        case CallStatus::Ok: return "OK";
        case CallStatus::Failed: prefix = "FAILED:"; break;
        case CallStatus::NoData: prefix = "NODATA:"; break;
        case CallStatus::Rejected: prefix = "RED:"; break;
    }
    const std::string p(prefix);
    if (raw.size() > p.size() && raw.compare(0u, p.size(), p) == 0) {
        return raw;
    }
    return std::string(fallback);
}

bool valid_budget(const StrategyBudget & budget) {
    if (budget.max_tokens == 0u || budget.max_depth == 0u) {
        return false;
    }
    if (!std::isfinite(budget.max_latency_ms) || budget.max_latency_ms < 0.0) {
        return false;
    }
    return true;
}

bool budgets_equal(const StrategyBudget & a, const StrategyBudget & b) {
    return a.max_tokens == b.max_tokens && a.max_depth == b.max_depth &&
           a.max_tool_calls == b.max_tool_calls &&
           a.max_latency_ms == b.max_latency_ms;
}

bool usage_invalid(const StrategyUsage & usage) {
    return !std::isfinite(usage.latency_ms) || usage.latency_ms < 0.0;
}

bool usage_exceeds(const StrategyUsage & usage, const StrategyBudget & budget) {
    if (usage.tokens > static_cast<uint64_t>(budget.max_tokens)) {
        return true;
    }
    if (usage.depth > static_cast<uint64_t>(budget.max_depth)) {
        return true;
    }
    if (usage.tool_calls > static_cast<uint64_t>(budget.max_tool_calls)) {
        return true;
    }
    if (budget.max_latency_ms > 0.0 && usage.latency_ms > budget.max_latency_ms) {
        return true;
    }
    return false;
}

std::string evidence_digest(const std::vector<std::string> & evidence) {
    std::string body = "r230-evidence-v1\n";
    for (const auto & item : evidence) {
        body += json_string(item);
        body.push_back('\n');
    }
    return sha256_hex(body);
}

// ---------------------------------------------------------------------------
// Receipt JSON fragments

std::string budget_json(const StrategyBudget & budget) {
    std::string s = "{\"max_tokens\":" + json_uint(budget.max_tokens);
    s += ",\"max_depth\":" + json_uint(budget.max_depth);
    s += ",\"max_tool_calls\":" + json_uint(budget.max_tool_calls);
    s += ",\"max_latency_ms\":" + json_number(budget.max_latency_ms);
    s.push_back('}');
    return s;
}

std::string metrics_json(const MetricCell & m) {
    std::string s = "{\"rows\":" + json_uint(m.rows);
    s += ",\"graded\":" + json_uint(m.graded);
    s += ",\"passed\":" + json_uint(m.passed);
    s += ",\"failed\":" + json_uint(m.failed);
    s += ",\"failed_runs\":" + json_uint(m.failed_runs);
    s += ",\"nodata_rows\":" + json_uint(m.nodata_rows);
    s += ",\"rejected_rows\":" + json_uint(m.rejected_rows);
    s += ",\"fallback_rows\":" + json_uint(m.fallback_rows);
    s += ",\"tokens\":" + json_uint(m.tokens);
    s += ",\"depth\":" + json_uint(m.depth);
    s += ",\"tool_calls\":" + json_uint(m.tool_calls);
    s += ",\"latency_ms_total\":" + json_number(m.latency_ms_total);
    s += ",\"accuracy_defined\":" + json_bool(m.accuracy_defined);
    s += ",\"accuracy\":" + json_number(m.accuracy);
    s += ",\"mean_tokens\":" + json_number(m.mean_tokens);
    s += ",\"mean_tool_calls\":" + json_number(m.mean_tool_calls);
    s += ",\"mean_latency_ms\":" + json_number(m.mean_latency_ms);
    s += ",\"fallback_rate\":" + json_number(m.fallback_rate);
    s.push_back('}');
    return s;
}

std::string key_metrics_json(const std::vector<KeyMetrics> & rows) {
    std::string s = "[";
    for (size_t i = 0; i < rows.size(); ++i) {
        if (i != 0u) {
            s.push_back(',');
        }
        s += "{\"key\":" + json_string(rows[i].key);
        s += ",\"metrics\":" + metrics_json(rows[i].metrics);
        s.push_back('}');
    }
    s.push_back(']');
    return s;
}

std::string strategy_summary_json(const StrategySummary & row) {
    std::string s = "{\"name\":" + json_string(row.name);
    s += ",\"kind\":" + json_string(strategy_kind_name(row.kind));
    s += ",\"is_control\":" + json_bool(row.is_control);
    s += ",\"budget\":" + budget_json(row.budget);
    s += ",\"config\":" + json_config(row.config);
    s += ",\"overall\":" + metrics_json(row.overall);
    s += ",\"by_family\":" + key_metrics_json(row.by_family);
    s += ",\"by_difficulty\":" + key_metrics_json(row.by_difficulty);
    s += ",\"pareto_efficient\":" + json_bool(row.pareto_efficient);
    s += ",\"dominated_by\":" + json_string_array(row.dominated_by);
    s.push_back('}');
    return s;
}

std::string strategies_json(const std::vector<StrategySummary> & rows) {
    std::string s = "[";
    for (size_t i = 0; i < rows.size(); ++i) {
        if (i != 0u) {
            s.push_back(',');
        }
        s += strategy_summary_json(rows[i]);
    }
    s.push_back(']');
    return s;
}

std::string outcome_json(const OutcomeRow & row) {
    std::string s = "{\"strategy\":" + json_string(row.strategy);
    s += ",\"strategy_kind\":" + json_string(row.strategy_kind);
    s += ",\"task_id\":" + json_string(row.task_id);
    s += ",\"family\":" + json_string(row.family);
    s += ",\"difficulty\":" + json_string(row.difficulty);
    s += ",\"split\":" + json_string(row.split);
    s += ",\"status_token\":" + json_string(row.status_token);
    s += ",\"executed\":" + json_bool(row.executed);
    s += ",\"graded\":" + json_bool(row.graded);
    s += ",\"passed\":" + json_bool(row.passed);
    s += ",\"grade_defined\":" + json_bool(row.grade_defined);
    s += ",\"grade_token\":" + json_string(row.grade_token);
    s += ",\"grade_detail\":" + json_string(row.grade_detail);
    s += ",\"response_sha256\":" + json_string(row.response_sha256);
    s += ",\"evidence_sha256\":" + json_string(row.evidence_sha256);
    s += ",\"evidence_count\":" + json_size(row.evidence_count);
    s += ",\"tokens\":" + json_uint(row.tokens);
    s += ",\"depth\":" + json_uint(row.depth);
    s += ",\"tool_calls\":" + json_uint(row.tool_calls);
    s += ",\"latency_ms\":" + json_number(row.latency_ms);
    s += ",\"fallback_used\":" + json_bool(row.fallback_used);
    s += ",\"detail\":" + json_string(row.detail);
    s.push_back('}');
    return s;
}

std::string outcomes_json(const std::vector<OutcomeRow> & rows) {
    std::string s = "[";
    for (size_t i = 0; i < rows.size(); ++i) {
        if (i != 0u) {
            s.push_back(',');
        }
        s += outcome_json(rows[i]);
    }
    s.push_back(']');
    return s;
}

std::string mcnemar_json(const nextgen_eval::McnemarExactResult & m) {
    std::string s = "{\"defined\":" + json_bool(m.defined);
    s += ",\"gain\":" + json_uint(m.gain);
    s += ",\"loss\":" + json_uint(m.loss);
    s += ",\"discordant\":" + json_uint(m.discordant);
    s += ",\"p_two_sided\":" + json_number(m.p_two_sided);
    s += ",\"p_one_sided_greater\":" + json_number(m.p_one_sided_greater);
    s += ",\"p_one_sided_less\":" + json_number(m.p_one_sided_less);
    s.push_back('}');
    return s;
}

std::string interval_json(const nextgen_eval::IntervalResult & v) {
    std::string s = "{\"defined\":" + json_bool(v.defined);
    s += ",\"successes\":" + json_uint(v.successes);
    s += ",\"n\":" + json_uint(v.n);
    s += ",\"point\":" + json_number(v.point);
    s += ",\"lower\":" + json_number(v.lower);
    s += ",\"upper\":" + json_number(v.upper);
    s += ",\"alpha\":" + json_number(v.alpha);
    s += ",\"nodata\":" + json_string(v.nodata);
    s.push_back('}');
    return s;
}

std::string bootstrap_json(const nextgen_eval::BootstrapResult & b) {
    std::string s = "{\"defined\":" + json_bool(b.defined);
    s += ",\"seed\":" + json_uint(b.seed);
    s += ",\"resamples\":" + json_uint(b.resamples);
    s += ",\"n\":" + json_uint(b.n);
    s += ",\"confidence\":" + json_number(b.confidence);
    s += ",\"point\":" + json_number(b.point);
    s += ",\"lower\":" + json_number(b.lower);
    s += ",\"upper\":" + json_number(b.upper);
    s += ",\"nodata\":" + json_string(b.nodata);
    s.push_back('}');
    return s;
}

std::string comparison_json(const PairedComparison & c) {
    std::string s = "{\"treatment\":" + json_string(c.treatment);
    s += ",\"control\":" + json_string(c.control);
    s += ",\"defined\":" + json_bool(c.defined);
    s += ",\"status_token\":" + json_string(c.status_token);
    s += ",\"paired_count\":" + json_uint(c.paired_count);
    s += ",\"unpaired_treatment\":" + json_uint(c.unpaired_treatment);
    s += ",\"unpaired_control\":" + json_uint(c.unpaired_control);
    s += ",\"n00\":" + json_uint(c.n00);
    s += ",\"n01\":" + json_uint(c.n01);
    s += ",\"n10\":" + json_uint(c.n10);
    s += ",\"n11\":" + json_uint(c.n11);
    s += ",\"control_accuracy\":" + json_number(c.control_accuracy);
    s += ",\"treatment_accuracy\":" + json_number(c.treatment_accuracy);
    s += ",\"risk_difference\":" + json_number(c.risk_difference);
    s += ",\"alpha\":" + json_number(c.alpha);
    s += ",\"mcnemar\":" + mcnemar_json(c.mcnemar);
    s += ",\"control_wilson\":" + interval_json(c.control_wilson);
    s += ",\"treatment_wilson\":" + interval_json(c.treatment_wilson);
    s += ",\"bootstrap_ci\":" + bootstrap_json(c.bootstrap_ci);
    s.push_back('}');
    return s;
}

std::string comparisons_json(const std::vector<PairedComparison> & rows) {
    std::string s = "[";
    for (size_t i = 0; i < rows.size(); ++i) {
        if (i != 0u) {
            s.push_back(',');
        }
        s += comparison_json(rows[i]);
    }
    s.push_back(']');
    return s;
}

// ---------------------------------------------------------------------------
// Aggregation helpers

void accumulate_cell(MetricCell & cell, const OutcomeRow & row) {
    ++cell.rows;
    if (row.graded) {
        ++cell.graded;
        if (row.passed) {
            ++cell.passed;
        } else {
            ++cell.failed;
        }
    }
    if (is_failed_token(row.status_token)) {
        ++cell.failed_runs;
    }
    if (is_nodata_token(row.status_token)) {
        ++cell.nodata_rows;
    }
    if (is_red_token(row.status_token)) {
        ++cell.rejected_rows;
    }
    if (row.fallback_used) {
        ++cell.fallback_rows;
    }
    cell.tokens += row.tokens;
    cell.depth += row.depth;
    cell.tool_calls += row.tool_calls;
    cell.latency_ms_total += row.latency_ms;
}

void finalize_cell(MetricCell & cell) {
    if (cell.graded > 0u) {
        cell.accuracy_defined = true;
        cell.accuracy = static_cast<double>(cell.passed) / static_cast<double>(cell.graded);
    }
    if (cell.rows > 0u) {
        const double n = static_cast<double>(cell.rows);
        cell.mean_tokens = static_cast<double>(cell.tokens) / n;
        cell.mean_tool_calls = static_cast<double>(cell.tool_calls) / n;
        cell.mean_latency_ms = cell.latency_ms_total / n;
        cell.fallback_rate = static_cast<double>(cell.fallback_rows) / n;
    }
}

bool dominates(const StrategySummary & a, const StrategySummary & b) {
    if (!a.overall.accuracy_defined || !b.overall.accuracy_defined) {
        return false;
    }
    if (a.overall.accuracy < b.overall.accuracy) {
        return false;
    }
    if (a.overall.tokens > b.overall.tokens) {
        return false;
    }
    if (a.overall.latency_ms_total > b.overall.latency_ms_total) {
        return false;
    }
    if (a.overall.tool_calls > b.overall.tool_calls) {
        return false;
    }
    return a.overall.accuracy > b.overall.accuracy ||
           a.overall.tokens < b.overall.tokens ||
           a.overall.latency_ms_total < b.overall.latency_ms_total ||
           a.overall.tool_calls < b.overall.tool_calls;
}

std::string dataset_digest(const std::vector<OutcomeRow> & outcomes) {
    std::string body = "r230-strategy-bench-dataset-v1\n";
    for (const auto & row : outcomes) {
        body += row.strategy;
        body.push_back('\x1f');
        body += row.task_id;
        body.push_back('\x1f');
        body += row.status_token;
        body.push_back('\x1f');
        body += row.response_sha256;
        body.push_back('\x1f');
        body += row.grade_token;
        body.push_back('\x1f');
        body += row.passed ? "1" : "0";
        body.push_back('\x1f');
        body += json_uint(row.tokens);
        body.push_back('\x1f');
        body += json_uint(row.depth);
        body.push_back('\x1f');
        body += json_uint(row.tool_calls);
        body.push_back('\x1f');
        body += json_number(row.latency_ms);
        body.push_back('\x1f');
        body += row.fallback_used ? "1" : "0";
        body.push_back('\n');
    }
    return sha256_hex(body);
}

} // namespace

// ---------------------------------------------------------------------------
// Canonical JSON / verification

std::string canonical_json_for(const BenchReceipt & r) {
    std::string s = "{";
    s += "\"schema_version\":" + json_uint(r.schema_version);
    s += ",\"execution_class\":" + json_string(r.execution_class);
    s += ",\"scope_note\":" + json_string(r.scope_note);
    s += ",\"suite_label\":" + json_string(r.suite_label);
    s += ",\"status\":" + json_string(status_name(r.status));
    s += ",\"status_token\":" + json_string(r.status_token);
    s += ",\"protocol_id\":" + json_string(r.protocol_id);
    s += ",\"judge_id\":" + json_string(r.judge_id);
    s += ",\"suite_id\":" + json_string(r.suite_id);
    s += ",\"manifest_id\":" + json_string(r.manifest_id);
    s += ",\"manifest_sha256\":" + json_string(r.manifest_sha256);
    s += ",\"source_manifest_sha256\":" + json_string(r.source_manifest_sha256);
    s += ",\"control_strategy\":" + json_string(r.control_strategy);
    s += ",\"task_count\":" + json_size(r.task_count);
    s += ",\"heldout_task_count\":" + json_size(r.heldout_task_count);
    s += ",\"strategy_count\":" + json_size(r.strategy_count);
    s += ",\"alpha\":" + json_number(r.alpha);
    s += ",\"min_pairs\":" + json_uint(r.min_pairs);
    s += ",\"bootstrap_resamples\":" + json_uint(r.bootstrap_resamples);
    s += ",\"bootstrap_seed\":" + json_uint(r.bootstrap_seed);
    s += ",\"strategies\":" + strategies_json(r.strategies);
    s += ",\"outcomes\":" + outcomes_json(r.outcomes);
    s += ",\"comparisons\":" + comparisons_json(r.comparisons);
    s += ",\"pareto_status\":" + json_string(r.pareto_status);
    s += ",\"pareto_frontier\":" + json_string_array(r.pareto_frontier);
    s += ",\"dataset_sha256\":" + json_string(r.dataset_sha256);
    s += ",\"nodata\":" + json_string_array(r.nodata);
    s += ",\"rejected\":" + json_string_array(r.rejected);
    s.push_back('}');
    return s;
}

bool verify_receipt(const BenchReceipt & receipt) {
    const std::string canonical = canonical_json_for(receipt);
    if (canonical != receipt.canonical_json) {
        return false;
    }
    if (!is_sha256_hex(receipt.receipt_sha256)) {
        return false;
    }
    return sha256_hex(canonical) == receipt.receipt_sha256;
}

// ---------------------------------------------------------------------------
// Benchmark orchestration

BenchReceipt run_strategy_benchmark(const eval_runner::TaskSource & tasks,
                                    const std::vector<StrategyDescriptor> & input_strategies,
                                    const BenchOptions & options) {
    BenchReceipt r;
    r.schema_version = kSchemaVersion;
    r.execution_class = execution_class();
    r.scope_note = scope_note();
    r.suite_label = suite_label();
    r.protocol_id = options.protocol_id.empty() ? "r230-strategy-bench" : options.protocol_id;
    r.judge_id = options.judge_id;
    r.suite_id = tasks.suite_id;
    r.manifest_id = options.manifest_id.empty() ? tasks.suite_id : options.manifest_id;
    if (r.manifest_id.empty()) {
        r.manifest_id = "r230-task-source";
    }
    r.manifest_sha256 = tasks.manifest_sha256;
    r.source_manifest_sha256 = tasks.source_manifest_sha256;
    r.alpha = options.alpha;
    r.min_pairs = options.min_pairs;
    r.bootstrap_resamples = options.bootstrap_resamples;
    r.bootstrap_seed = options.bootstrap_seed;
    r.pareto_status = "NODATA:not-run";

    auto finish = [&](BenchStatus status, const std::string & token) -> BenchReceipt {
        r.status = status;
        r.status_token = token;
        r.canonical_json = canonical_json_for(r);
        r.receipt_sha256 = sha256_hex(r.canonical_json);
        return r;
    };

    // ---- Task source structural checks ------------------------------------
    if (tasks.status != eval_runner::RunStatus::Ok) {
        const BenchStatus status = tasks.status == eval_runner::RunStatus::NoData
                                       ? BenchStatus::NoData
                                       : BenchStatus::Rejected;
        if (status == BenchStatus::NoData) {
            append_unique(r.nodata, tasks.token);
        } else {
            append_unique(r.rejected, tasks.token);
        }
        return finish(status, tasks.token.empty() ? "NODATA:task-source" : tasks.token);
    }
    r.task_count = tasks.tasks.size();
    for (const auto & task : tasks.tasks) {
        if (task.split == "heldout") {
            ++r.heldout_task_count;
        }
    }
    if (tasks.tasks.empty()) {
        append_unique(r.nodata, "NODATA:empty-tasks");
        return finish(BenchStatus::NoData, "NODATA:empty-tasks");
    }
    if (tasks.tasks.size() > kMaxTasks) {
        append_unique(r.rejected, "RED:too-many-tasks");
        return finish(BenchStatus::Rejected, "RED:too-many-tasks");
    }
    if (tasks.manifest_sha256.empty()) {
        append_unique(r.nodata, "NODATA:manifest-unsealed");
        return finish(BenchStatus::NoData, "NODATA:manifest-unsealed");
    }
    if (eval_runner::task_source_seal(tasks.tasks) != tasks.manifest_sha256) {
        append_unique(r.rejected, "RED:manifest-tamper");
        return finish(BenchStatus::Rejected, "RED:manifest-tamper");
    }
    if (!options.expected_manifest_sha256.empty() &&
        options.expected_manifest_sha256 != tasks.manifest_sha256) {
        append_unique(r.rejected, "RED:manifest-tamper");
        return finish(BenchStatus::Rejected, "RED:manifest-tamper");
    }
    if (options.judge_id.empty()) {
        append_unique(r.nodata, "NODATA:missing-judge");
        return finish(BenchStatus::NoData, "NODATA:missing-judge");
    }
    if (!(options.alpha > 0.0 && options.alpha < 1.0) ||
        options.min_pairs == 0u || options.bootstrap_resamples == 0u) {
        append_unique(r.rejected, "RED:invalid-options");
        return finish(BenchStatus::Rejected, "RED:invalid-options");
    }

    // ---- Task validation: held-out isolation, duplicates, contamination ----
    std::set<std::string> contaminated_ids(options.contaminated_task_ids.begin(),
                                           options.contaminated_task_ids.end());
    std::map<std::string, size_t> task_index;
    std::set<std::string> seen_prompts;
    std::set<std::string> seen_specs;
    for (size_t i = 0; i < tasks.tasks.size(); ++i) {
        const eval_runner::TaskSpec & task = tasks.tasks[i];
        if (task.id.empty() || task.family.empty() || task.difficulty.empty() ||
            (task.split != "dev" && task.split != "test" && task.split != "heldout")) {
            append_unique(r.rejected, "RED:malformed-task");
            return finish(BenchStatus::Rejected, "RED:malformed-task");
        }
        if (!task_index.emplace(task.id, i).second) {
            append_unique(r.rejected, "RED:duplicate-task");
            return finish(BenchStatus::Rejected, "RED:duplicate-task");
        }
        if (task.split != "heldout") {
            append_unique(r.rejected, "RED:heldout-leakage");
            return finish(BenchStatus::Rejected, "RED:heldout-leakage");
        }
        if (options.check_contamination) {
            if (contaminated_ids.count(task.id) != 0u) {
                append_unique(r.rejected, "RED:contamination");
                return finish(BenchStatus::Rejected, "RED:contamination");
            }
            const std::string prov = lower_ascii(task.provenance);
            if (prov.find("contaminated") != std::string::npos ||
                prov.find("quarantine") != std::string::npos) {
                append_unique(r.rejected, "RED:contamination");
                return finish(BenchStatus::Rejected, "RED:contamination");
            }
        }
        if (!task.prompt.empty() && !seen_prompts.insert(task.prompt).second) {
            append_unique(r.rejected, "RED:duplicate-task-content");
            return finish(BenchStatus::Rejected, "RED:duplicate-task-content");
        }
        if (!seen_specs.insert(eval_runner::task_spec_sha256(task)).second) {
            append_unique(r.rejected, "RED:duplicate-task-content");
            return finish(BenchStatus::Rejected, "RED:duplicate-task-content");
        }
    }

    // ---- Strategy validation and matched-budget enforcement --------------
    if (input_strategies.empty()) {
        append_unique(r.nodata, "NODATA:no-strategies");
        return finish(BenchStatus::NoData, "NODATA:no-strategies");
    }
    if (input_strategies.size() > kMaxStrategies) {
        append_unique(r.rejected, "RED:too-many-strategies");
        return finish(BenchStatus::Rejected, "RED:too-many-strategies");
    }

    std::vector<StrategyDescriptor> strategies = input_strategies;
    std::set<std::string> strategy_names;
    for (const auto & s : strategies) {
        if (s.name.empty() || !s.run || !valid_budget(s.budget)) {
            append_unique(r.rejected, "RED:invalid-strategy");
            return finish(BenchStatus::Rejected, "RED:invalid-strategy");
        }
        const int kind_raw = static_cast<int>(s.kind);
        if (kind_raw < 0 || kind_raw >= static_cast<int>(kStrategyKindCount)) {
            append_unique(r.rejected, "RED:invalid-strategy");
            return finish(BenchStatus::Rejected, "RED:invalid-strategy");
        }
        if (!strategy_names.insert(s.name).second) {
            append_unique(r.rejected, "RED:duplicate-strategy");
            return finish(BenchStatus::Rejected, "RED:duplicate-strategy");
        }
        if (s.name == options.judge_id) {
            append_unique(r.rejected, "RED:producer-equals-judge");
            return finish(BenchStatus::Rejected, "RED:producer-equals-judge");
        }
    }

    std::string control_name = options.control_strategy;
    if (control_name.empty()) {
        control_name = input_strategies.front().name;
    }
    if (strategy_names.count(control_name) == 0u) {
        append_unique(r.rejected, "RED:missing-control-strategy");
        return finish(BenchStatus::Rejected, "RED:missing-control-strategy");
    }
    const StrategyBudget * control_budget = nullptr;
    for (const auto & s : strategies) {
        if (s.name == control_name) {
            control_budget = &s.budget;
            break;
        }
    }
    if (control_budget == nullptr) {
        append_unique(r.rejected, "RED:missing-control-strategy");
        return finish(BenchStatus::Rejected, "RED:missing-control-strategy");
    }
    for (const auto & s : strategies) {
        if (!budgets_equal(s.budget, *control_budget)) {
            append_unique(r.rejected, "RED:budget-mismatch");
            return finish(BenchStatus::Rejected, "RED:budget-mismatch");
        }
    }

    std::sort(strategies.begin(), strategies.end(),
              [](const StrategyDescriptor & a, const StrategyDescriptor & b) {
                  return a.name < b.name;
              });
    r.strategy_count = strategies.size();
    r.control_strategy = control_name;

    // Deterministic task execution order: sort by task id.
    std::vector<size_t> task_order(tasks.tasks.size());
    for (size_t i = 0; i < task_order.size(); ++i) {
        task_order[i] = i;
    }
    std::sort(task_order.begin(), task_order.end(), [&](size_t a, size_t b) {
        return tasks.tasks[a].id < tasks.tasks[b].id;
    });

    // ---- Execute every strategy over every task ---------------------------
    for (const auto & strategy : strategies) {
        for (size_t task_idx : task_order) {
            const eval_runner::TaskSpec & task = tasks.tasks[task_idx];
            StrategyRequest request;
            request.task = &task;
            request.strategy_name = strategy.name;
            request.budget = strategy.budget;
            request.config = strategy.config;

            StrategyResult result;
            bool threw = false;
            try {
                result = strategy.run(request);
            } catch (const std::exception &) {
                threw = true;
            } catch (...) {
                threw = true;
            }

            OutcomeRow row;
            row.strategy = strategy.name;
            row.strategy_kind = strategy_kind_name(strategy.kind);
            row.task_id = task.id;
            row.family = task.family;
            row.difficulty = task.difficulty;
            row.split = task.split;
            row.executed = true;

            if (threw) {
                row.status_token = "FAILED:exception";
                row.detail = "strategy callback threw an exception";
                row.response_sha256 = sha256_hex(std::string());
                row.evidence_sha256 = evidence_digest({});
                r.outcomes.push_back(std::move(row));
                continue;
            }

            row.tokens = result.usage.tokens;
            row.depth = result.usage.depth;
            row.tool_calls = result.usage.tool_calls;
            row.latency_ms = std::isfinite(result.usage.latency_ms)
                                 ? result.usage.latency_ms
                                 : 0.0;
            row.fallback_used = result.usage.fallback_used;
            row.response_sha256 = sha256_hex(result.response);
            row.evidence_count = result.evidence.size();
            row.evidence_sha256 = evidence_digest(result.evidence);
            row.detail = result.detail;

            const int status_raw = static_cast<int>(result.status);
            if (status_raw < 0 || status_raw > static_cast<int>(CallStatus::Rejected)) {
                row.status_token = "RED:invalid-result-status";
                append_unique(r.rejected, row.status_token);
                r.outcomes.push_back(std::move(row));
                continue;
            }

            if (result.status == CallStatus::Ok && result.response.size() > kMaxResponseBytes) {
                row.status_token = "RED:response-too-large";
                append_unique(r.rejected, row.status_token);
                r.outcomes.push_back(std::move(row));
                continue;
            }
            if (result.evidence.size() > kMaxEvidenceItems) {
                row.status_token = "RED:evidence-too-large";
                append_unique(r.rejected, row.status_token);
                r.outcomes.push_back(std::move(row));
                continue;
            }
            if (usage_invalid(result.usage)) {
                row.status_token = "RED:invalid-usage";
                append_unique(r.rejected, row.status_token);
                r.outcomes.push_back(std::move(row));
                continue;
            }
            if (usage_exceeds(result.usage, strategy.budget)) {
                row.status_token = "RED:budget-exceeded";
                append_unique(r.rejected, row.status_token);
                r.outcomes.push_back(std::move(row));
                continue;
            }

            if (result.status == CallStatus::Ok) {
                row.status_token = "OK";
                const eval_runner::GradeResult grade =
                    eval_runner::grade_response(task, result.response);
                row.grade_token = grade.token;
                row.grade_detail = grade.detail;
                row.grade_defined = grade.defined;
                if (grade.defined) {
                    row.graded = true;
                    row.passed = grade.passed;
                } else if (is_red_token(grade.token)) {
                    row.status_token = grade.token;
                    append_unique(r.rejected, grade.token);
                } else if (is_nodata_token(grade.token)) {
                    row.status_token = grade.token;
                } else {
                    row.status_token = "NODATA:ungraded";
                }
            } else if (result.status == CallStatus::Failed) {
                row.status_token = sanitized_status_token(
                    result.status_token, CallStatus::Failed, "FAILED:strategy-failed");
            } else if (result.status == CallStatus::NoData) {
                row.status_token = sanitized_status_token(
                    result.status_token, CallStatus::NoData, "NODATA:strategy-nodata");
            } else {
                row.status_token = sanitized_status_token(
                    result.status_token, CallStatus::Rejected, "RED:strategy-rejected");
                append_unique(r.rejected, row.status_token);
            }
            r.outcomes.push_back(std::move(row));
        }
    }

    if (!r.rejected.empty()) {
        r.dataset_sha256 = dataset_digest(r.outcomes);
        return finish(BenchStatus::Rejected, r.rejected.front());
    }

    // ---- Aggregate per strategy / family / difficulty ---------------------
    struct Accum {
        MetricCell overall;
        std::map<std::string, MetricCell> by_family;
        std::map<std::string, MetricCell> by_difficulty;
    };
    std::map<std::string, Accum> accum_by_strategy;
    std::map<std::string, const StrategyDescriptor *> descriptor_by_name;
    for (const auto & s : strategies) {
        descriptor_by_name[s.name] = &s;
        accum_by_strategy[s.name] = Accum{};
    }
    for (const auto & row : r.outcomes) {
        auto it = accum_by_strategy.find(row.strategy);
        if (it == accum_by_strategy.end()) {
            continue;
        }
        accumulate_cell(it->second.overall, row);
        accumulate_cell(it->second.by_family[row.family], row);
        accumulate_cell(it->second.by_difficulty[row.difficulty], row);
    }

    uint64_t total_graded = 0u;
    for (const auto & strategy : strategies) {
        Accum & accum = accum_by_strategy[strategy.name];
        finalize_cell(accum.overall);
        total_graded += accum.overall.graded;

        StrategySummary summary;
        summary.name = strategy.name;
        summary.kind = strategy.kind;
        summary.is_control = (strategy.name == control_name);
        summary.budget = strategy.budget;
        summary.config = strategy.config;
        summary.overall = accum.overall;
        for (auto & kv : accum.by_family) {
            finalize_cell(kv.second);
            KeyMetrics km;
            km.key = kv.first;
            km.metrics = kv.second;
            summary.by_family.push_back(std::move(km));
        }
        for (auto & kv : accum.by_difficulty) {
            finalize_cell(kv.second);
            KeyMetrics km;
            km.key = kv.first;
            km.metrics = kv.second;
            summary.by_difficulty.push_back(std::move(km));
        }
        r.strategies.push_back(std::move(summary));
    }

    // ---- Paired comparisons vs control ------------------------------------
    if (options.run_paired_stats) {
        std::map<std::string, std::map<std::string, const OutcomeRow *>> graded_by_strategy;
        for (const auto & row : r.outcomes) {
            if (row.graded) {
                graded_by_strategy[row.strategy][row.task_id] = &row;
            }
        }
        const auto & control_map = graded_by_strategy[control_name];
        for (const auto & strategy : strategies) {
            if (strategy.name == control_name) {
                continue;
            }
            PairedComparison pc;
            pc.treatment = strategy.name;
            pc.control = control_name;
            pc.alpha = options.alpha;
            const auto & treatment_map = graded_by_strategy[strategy.name];

            std::vector<double> paired_diffs;
            for (size_t task_idx : task_order) {
                const std::string & task_id = tasks.tasks[task_idx].id;
                auto tr = treatment_map.find(task_id);
                auto co = control_map.find(task_id);
                const bool has_tr = tr != treatment_map.end();
                const bool has_co = co != control_map.end();
                if (!has_tr && !has_co) {
                    continue;
                }
                if (has_tr && !has_co) {
                    ++pc.unpaired_treatment;
                    continue;
                }
                if (!has_tr && has_co) {
                    ++pc.unpaired_control;
                    continue;
                }
                ++pc.paired_count;
                const bool t_pass = tr->second->passed;
                const bool c_pass = co->second->passed;
                if (!c_pass && !t_pass) {
                    ++pc.n00;
                } else if (!c_pass && t_pass) {
                    ++pc.n01;
                } else if (c_pass && !t_pass) {
                    ++pc.n10;
                } else {
                    ++pc.n11;
                }
                paired_diffs.push_back((t_pass ? 1.0 : 0.0) - (c_pass ? 1.0 : 0.0));
            }

            if (pc.paired_count > 0u) {
                pc.defined = true;
                const double n = static_cast<double>(pc.paired_count);
                pc.control_accuracy =
                    static_cast<double>(pc.n10 + pc.n11) / n;
                pc.treatment_accuracy =
                    static_cast<double>(pc.n01 + pc.n11) / n;
                pc.risk_difference = pc.treatment_accuracy - pc.control_accuracy;

                pc.mcnemar.defined = true;
                pc.mcnemar.gain = pc.n01;
                pc.mcnemar.loss = pc.n10;
                pc.mcnemar.discordant = pc.n01 + pc.n10;
                pc.mcnemar.p_two_sided =
                    nextgen_eval::mcnemar_exact_two_sided(pc.n01, pc.n10);
                pc.mcnemar.p_one_sided_greater =
                    nextgen_eval::mcnemar_exact_one_sided_greater(pc.n01, pc.n10);
                pc.mcnemar.p_one_sided_less =
                    nextgen_eval::mcnemar_exact_one_sided_less(pc.n01, pc.n10);

                pc.control_wilson = nextgen_eval::wilson_interval(
                    pc.n10 + pc.n11, pc.paired_count, options.alpha);
                pc.treatment_wilson = nextgen_eval::wilson_interval(
                    pc.n01 + pc.n11, pc.paired_count, options.alpha);
                pc.bootstrap_ci = nextgen_eval::paired_bootstrap_ci(
                    paired_diffs, options.bootstrap_seed, options.bootstrap_resamples,
                    options.alpha);
                pc.status_token = pc.paired_count >= options.min_pairs
                                      ? "OBSERVED"
                                      : "NODATA:insufficient-pairs";
            } else {
                pc.defined = false;
                pc.status_token = "NODATA:no-pairs";
            }
            r.comparisons.push_back(std::move(pc));
        }
    }

    if (total_graded == 0u) {
        append_unique(r.nodata, "NODATA:no-graded-outcomes");
        r.dataset_sha256 = dataset_digest(r.outcomes);
        return finish(BenchStatus::NoData, "NODATA:no-graded-outcomes");
    }

    // ---- Pareto efficiency (accuracy vs tokens/latency/tool calls) --------
    if (options.compute_pareto) {
        bool any_evaluable = false;
        for (const auto & s : r.strategies) {
            if (s.overall.accuracy_defined) {
                any_evaluable = true;
                break;
            }
        }
        if (!any_evaluable) {
            r.pareto_status = "NODATA:no-evaluable-strategies";
        } else {
            r.pareto_status = "OBSERVED";
            for (size_t i = 0; i < r.strategies.size(); ++i) {
                StrategySummary & s = r.strategies[i];
                if (!s.overall.accuracy_defined) {
                    continue;
                }
                for (size_t j = 0; j < r.strategies.size(); ++j) {
                    if (i == j) {
                        continue;
                    }
                    const StrategySummary & other = r.strategies[j];
                    if (dominates(other, s)) {
                        s.dominated_by.push_back(other.name);
                    }
                }
                std::sort(s.dominated_by.begin(), s.dominated_by.end());
                s.pareto_efficient = s.dominated_by.empty();
                if (s.pareto_efficient) {
                    r.pareto_frontier.push_back(s.name);
                }
            }
        }
    } else {
        r.pareto_status = "NODATA:pareto-not-run";
    }

    r.dataset_sha256 = dataset_digest(r.outcomes);
    return finish(BenchStatus::Ok, "OBSERVED");
}

BenchReceipt run_strategy_benchmark(const eval_tasks::LoadOptions & load_options,
                                    const eval_runner::TaskComposeOptions & compose_options,
                                    const std::vector<StrategyDescriptor> & strategies,
                                    const BenchOptions & options) {
    const eval_runner::TaskSource source =
        eval_runner::load_and_compose_tasks(load_options, compose_options);
    return run_strategy_benchmark(source, strategies, options);
}

} // namespace strategy_bench
} // namespace cyber_llama
