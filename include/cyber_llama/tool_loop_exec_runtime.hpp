// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama R&D lane w13_nextgen_p2t2 addition
// (module tool_loop_exec_runtime; rights MIT-llama-fork; base LICENSE MIT,
// NOTICE.cyber.md).
// Origin: original-invention for deterministic executable tool-loop /
// scratchpad reasoning R&D with genuine calc/calendar/state-stack/workspace
// tools and strict schema validation/retry. No third-party code copied.
#pragma once

// P2-T2 deterministic executable tool-loop runtime. Classical CPU only.
// Mechanism benchmark over a frozen owned-repo source snapshot; NOT a live
// language model claim. Live bounded row is separate and descriptive.

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace tool_loop_exec {

struct Rng {
    uint64_t state = 0;
    explicit Rng(uint64_t seed);
    uint64_t next();
    uint32_t below(uint32_t n);
};

uint64_t fnv1a64(const std::string & s);
uint64_t lexical_token_units(const std::string & text);

struct JsonVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj };
    Type type = Null;
    bool b = false;
    long long num = 0;
    std::string str;
    std::vector<JsonVal> arr;
    std::vector<std::pair<std::string, JsonVal>> obj;

    const JsonVal * find(const std::string & key) const;
};

bool parse_json_value(const std::string & text, JsonVal * out, std::string * err);
std::string json_compact(const JsonVal & v);
std::string json_canonical(const JsonVal & v);

struct ToolCall {
    std::string tool;
    JsonVal args;
};

// Validate strict JSON tool-call schema and per-tool required args/types.
bool validate_tool_call(const std::string & raw, ToolCall * out,
                        std::string * err);

struct ToolResult {
    bool ok = false;
    bool schema_ok = true;
    std::string text;
    std::string error;
    uint64_t ops = 0;
    uint64_t bytes = 0;
};

struct ToolCallRecord {
    std::string raw;
    ToolResult result;
};

// Genuine deterministic executable tools over a frozen text corpus.
class Tools {
public:
    std::map<std::string, std::string> files;
    // identifier -> list of (file, 1-based line)
    std::unordered_map<std::string, std::vector<std::pair<std::string, int>>> index;
    // file -> line text (1-based vector index 0)
    std::unordered_map<std::string, std::vector<std::string>> lines;

    bool load_corpus(const std::string & root, std::string * err);
    static std::string list_files(const std::string & root);

    ToolResult call(const ToolCall & call) const;
    ToolResult calc(const std::string & expr) const;
    ToolResult calendar(const JsonVal & args) const;
    ToolResult stack(const std::vector<std::pair<bool, long long>> & ops) const;
    ToolResult grep(const std::string & symbol) const;
    ToolResult read_line(const std::string & file, long long line) const;

    // Independent verifier helpers (separate algorithm from tool execution).
    bool verify_calc(const std::string & expr, long long answer) const;
    bool verify_calendar_add(const std::string & date, long long days,
                             const std::string & result) const;
    // Parse identifier token / line extraction helpers.
    static bool extract_identifiers(const std::string & line,
                                    std::vector<std::string> & out);
    static bool parse_line_integer_constant(const std::string & line,
                                            std::string * sym,
                                            long long * value);
};

struct CacheState {
    std::unordered_map<std::string, std::string> kv;
    uint64_t hits = 0;
    uint64_t writes = 0;
    uint64_t bytes = 0;
};

struct Cost {
    uint64_t token_units = 0;
    uint64_t trace_bytes = 0;
    uint64_t tool_calls = 0;
    uint64_t tool_ops = 0;
    uint64_t tool_bytes = 0;
    uint64_t dense_flops = 0;
    uint64_t dense_bytes = 0;
    uint64_t cache_writes = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_bytes = 0;
    uint64_t steps = 0;
    uint64_t errors = 0;
    uint64_t schema_failures = 0;
    uint64_t retries = 0;
};

struct Task {
    std::string id;
    std::string split;
    std::string family;
    std::string prompt;
    uint32_t family_index = 0;
    uint32_t pair_id = 0;
    uint32_t variant = 0;
    uint32_t k = 0;
    bool expects_abstain = false;
    bool schema_trap = false;
    std::string expected;

    // family payloads
    std::string expr;
    // calendar
    std::string cal_op;
    std::string cal_date;
    std::string cal_a;
    std::string cal_b;
    long long cal_days = 0;
    // stack
    std::vector<std::pair<bool, long long>> stack_ops; // true=push
    // repo lookup / value chain
    std::string symbol;
    std::string symbol_file;
    int symbol_line = 0;
    long long const_value = 0;
    long long chain_mul = 0;
    long long chain_add = 0;
    long long chain_mod = 0;
    std::string ambig_kind; // unique, multi, missing
    // schema form tool target
    std::string schema_target; // calc or calendar
};

struct ArmResult {
    std::string answer = "ABSTAIN";
    bool abstain = true;
    bool truncated = false;
    bool reference = false;
    bool call_exceeded = false;
    std::string trace;
    Cost cost;
    std::vector<std::string> tool_raws;
};

const std::vector<std::string> & families();
const std::vector<std::string> & arm_names();
bool arm_allowed_for_family(const std::string & family, const std::string & arm);

// Build deterministic task suite from the loaded corpus tools.
std::vector<Task> generate_tasks(const Tools & tools, const std::string & split,
                                 uint64_t seed, std::string * err);

// Reference implementations (also exposed for unit tests).
long long eval_expr_reference(const std::string & expr, bool * ok);
bool date_parse(const std::string & d, int * y, int * m, int * day);
std::string date_add(const std::string & d, long long days, bool * ok);
long long date_diff(const std::string & a, const std::string & b, bool * ok);
std::string date_weekday(const std::string & d, bool * ok);
long long stack_answer(const std::vector<std::pair<bool, long long>> & ops,
                       bool * ok);

// Evaluate one arm on one task under explicit budget.
// `cache` is persistent across tasks in a pass for tool_cached; others ignore.
ArmResult evaluate_arm(const Tools & tools, const Task & task,
                       const std::string & arm, uint32_t token_budget,
                       uint32_t call_budget, CacheState * cache);

// Broad per-row record used by driver.
struct Row {
    std::string split;
    std::string task_id;
    std::string family;
    std::string arm;
    uint32_t token_budget = 0;
    uint32_t call_budget = 0;
    std::string expected;
    std::string answer;
    bool abstain = true;
    bool truncated = false;
    bool reference = false;
    bool call_exceeded = false;
    bool correct = false;
    std::string trace;
    Cost cost;
};

} // namespace tool_loop_exec
} // namespace cyber_llama
