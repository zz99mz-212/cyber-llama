// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama R&D lane w13_nextgen_p2t2 addition
// (test_tool_loop_exec_runtime; rights MIT-llama-fork; original test/cutwire).
#include "cyber_llama/tool_loop_exec_runtime.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

using namespace cyber_llama::tool_loop_exec;

namespace {
int g_pass = 0, g_fail = 0;
void check(bool cond, const std::string & name) {
    if (cond) { ++g_pass; }
    else { ++g_fail; std::cout << "FAIL: " << name << "\n"; }
}

std::string make_temp_corpus(const std::string & root) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root + "/pkg", ec);
    {
        std::ofstream f(root + "/pkg/alpha.hpp");
        f << "// sample corpus file\n"
             "inline constexpr int kAlphaValue = 42;\n"
             "int shared_identifier_name = 7;\n"
             "int unique_alpha_symbol = 1;\n";
    }
    {
        std::ofstream f(root + "/pkg/beta.hpp");
        f << "// second file\n"
             "int shared_identifier_name = 9;\n"
             "int unique_beta_symbol = 2;\n";
    }
    return root;
}

Task base_task(const std::string & family) {
    Task t;
    t.split = "dev";
    t.family = family;
    t.id = "dev-" + family + "-manual";
    t.pair_id = 0;
    t.variant = 0;
    return t;
}

bool correct_row(const Task & t, const ArmResult & r) {
    if (r.truncated) return false;
    if (t.expects_abstain) return r.abstain;
    return !r.abstain && r.answer == t.expected;
}
} // namespace

int main(int argc, char ** argv) {
    // 1. calc
    {
        bool ok = false;
        check(eval_expr_reference("(3*5+2) mod 7", &ok) == 3 && ok, "calc precedence");
        check(eval_expr_reference("(12*3+5) % 17", &ok) == 7 && ok, "calc mod-pct");
        check(eval_expr_reference("(2+3)*4-5", &ok) == 15 && ok, "calc parens");
        long long v = eval_expr_reference("1/0", &ok);
        check(!ok, "calc div0 rejected");
        (void)v;
        Tools tools;
        ToolResult tr = tools.calc("__import__('os')");
        check(!tr.ok && tr.error == "unsafe_expr", "calc injection rejected");
        tr = tools.calc("(3*5+2) mod 7");
        check(tr.ok && tr.text == "3", "calc tool result");
        check(tools.verify_calc("(3*5+2) mod 7", 3), "verify calc true");
        check(!tools.verify_calc("(3*5+2) mod 7", 4), "verify calc cutwire wrong answer");
    }
    // 2. calendar
    {
        bool ok = false;
        check(date_add("2024-02-27", 2, &ok) == "2024-02-29" && ok, "calendar leap add");
        check(date_add("2024-02-29", 1, &ok) == "2024-03-01" && ok, "calendar leap rollover");
        check(date_weekday("1970-01-01", &ok) == "Thursday" && ok, "calendar weekday epoch");
        check(date_diff("2024-01-01", "2024-03-01", &ok) == 60 && ok, "calendar diff leap");
        check(!date_parse("2023-02-29", nullptr, nullptr, nullptr), "calendar invalid leap date");
        Tools tools;
        check(tools.verify_calendar_add("2024-02-27", 2, "2024-02-29"), "verify calendar true");
        check(!tools.verify_calendar_add("2024-02-27", 2, "2024-03-01"), "verify calendar cutwire wrong");
    }
    // 3. stack
    {
        bool ok = false;
        std::vector<std::pair<bool, long long>> ops = {{true,5},{true,3},{false,0},{true,4}};
        // sum_popped=3, depth=2 => (3+14)=17
        check(stack_answer(ops, &ok) == 17 && ok, "stack answer");
        std::vector<std::pair<bool, long long>> bad = {{false,0}};
        stack_answer(bad, &ok);
        check(!ok, "stack underflow");
        Tools tools;
        ToolResult tr = tools.stack(bad);
        check(!tr.ok && tr.error == "stack_underflow", "stack tool underflow");
    }
    // 4. tools load temp corpus + grep/read
    const std::string corpus = make_temp_corpus("/tmp/opencode/w13_nextgen_p2t2/unit_corpus");
    {
        Tools tools;
        std::string err;
        check(tools.load_corpus(corpus, &err), "load temp corpus");
        ToolResult g = tools.grep("kAlphaValue");
        check(g.ok && g.text.rfind("M 1 ", 0) == 0, "grep unique symbol");
        ToolResult g2 = tools.grep("shared_identifier_name");
        check(g2.ok && Tools::parse_line_integer_constant("int x = 4;", nullptr, nullptr), "const parser sanity");
        ToolResult rd = tools.read_line("pkg/alpha.hpp", 2);
        check(rd.ok && rd.text.find("kAlphaValue") != std::string::npos, "read line");
        ToolResult bad = tools.read_line("pkg/alpha.hpp", 99);
        check(!bad.ok, "read out of range");
    }
    // 5. schema validation + retry cutwire
    {
        ToolCall tc;
        std::string err;
        check(validate_tool_call("{\"tool\":\"calc\",\"args\":{\"expr\":\"1+2\"}}", &tc, &err), "schema valid calc");
        check(!validate_tool_call("{\"tool\":\"calc\"}", &tc, &err) && err == "missing_top_field", "schema missing args");
        check(!validate_tool_call("{\"tool\":\"calc\",\"args\":\"bad\"}", &tc, &err), "schema args wrong type");
        check(!validate_tool_call("{\"tool\":\"calc\",\"args\":{\"expr\":\"1+2\"}} trailing", &tc, &err) && err == "trailing_garbage", "schema trailing garbage");
        check(!validate_tool_call("{\"tool\":\"rm\",\"args\":{}}", &tc, &err) && err == "unknown_tool", "schema unknown tool cutwire");
        check(!validate_tool_call("{\"tool\":\"calc\",\"args\":{\"expr\":\"1+2\",\"extra\":1}}", &tc, &err), "schema extra field");

        Tools tools; std::string e;
        tools.load_corpus(corpus, &e);
        Task t = base_task("schema_form");
        t.schema_target = "calc";
        t.expr = "(2+3)*4";
        t.expected = "20";
        t.schema_trap = true;
        t.pair_id = 0;
        ArmResult direct_tool = evaluate_arm(tools, t, "tool_direct", 512, 4, nullptr);
        ArmResult retry = evaluate_arm(tools, t, "tool_schema_retry", 512, 4, nullptr);
        check(direct_tool.abstain && direct_tool.cost.schema_failures == 1 && !correct_row(t, direct_tool), "schema trap fails tool_direct");
        check(correct_row(t, retry) && retry.cost.retries == 1 && retry.cost.schema_failures == 1, "schema retry repairs trap");
        ArmResult ver = evaluate_arm(tools, t, "tool_verifier", 512, 4, nullptr);
        check(correct_row(t, ver), "verifier passes repaired task");
    }
    // 6. cache scenario pair
    {
        Tools tools; std::string e;
        tools.load_corpus(corpus, &e);
        Task t = base_task("arithmetic");
        t.expr = "(7*8+5) mod 19";
        t.expected = std::to_string(eval_expr_reference(t.expr, nullptr));
        Task t_b = t; t_b.variant = 1; t_b.id = "dev-arithmetic-manual-v1";
        CacheState cache;
        ArmResult a = evaluate_arm(tools, t, "tool_cached", 512, 4, &cache);
        ArmResult b = evaluate_arm(tools, t_b, "tool_cached", 512, 4, &cache);
        check(correct_row(t, a) && correct_row(t_b, b), "cached accuracy parity");
        check(a.cost.tool_calls == 1 && a.cost.cache_hits == 0 && a.cost.cache_writes == 1, "cache miss executes");
        check(b.cost.tool_calls == 0 && b.cost.cache_hits == 1, "cache hit skips tool");
        check(b.cost.token_units < a.cost.token_units, "cache hit token reduction");
        check(cache.hits == 1 && cache.writes == 1 && cache.bytes > 0, "cache state counters");
    }
    // 7. multi-call repo_value_chain + call budget
    {
        Tools tools; std::string e;
        tools.load_corpus(corpus, &e);
        Task t = base_task("repo_value_chain");
        t.symbol = "kAlphaValue";
        t.symbol_file = "pkg/alpha.hpp";
        t.symbol_line = 2;
        t.const_value = 42;
        t.chain_mul = 3;
        t.chain_add = 7;
        t.chain_mod = 11;
        t.expected = std::to_string((42LL * 3 + 7) % 11);
        ArmResult ok4 = evaluate_arm(tools, t, "tool_schema_retry", 512, 4, nullptr);
        check(correct_row(t, ok4) && ok4.cost.tool_calls == 3, "value chain 3 calls");
        ArmResult fail2 = evaluate_arm(tools, t, "tool_schema_retry", 512, 2, nullptr);
        check(fail2.abstain && fail2.call_exceeded && !correct_row(t, fail2), "call budget cutwire cap2");
        ArmResult ver = evaluate_arm(tools, t, "tool_verifier", 512, 4, nullptr);
        check(correct_row(t, ver), "value chain verifier");
    }
    // 8. ambiguity false-answer vs verifier abstention
    {
        Tools tools; std::string e;
        tools.load_corpus(corpus, &e);
        Task t = base_task("ambiguity");
        t.symbol = "shared_identifier_name";
        t.ambig_kind = "multi";
        t.expects_abstain = true;
        t.expected = "ABSTAIN";
        ArmResult td = evaluate_arm(tools, t, "tool_direct", 512, 4, nullptr);
        ArmResult tv = evaluate_arm(tools, t, "tool_verifier", 512, 4, nullptr);
        check(!td.abstain && !correct_row(t, td), "ambiguous tool_direct false answer");
        check(tv.abstain && correct_row(t, tv), "ambiguous verifier abstains");
        Task tm = t;
        tm.symbol = "zzmissing_123";
        tm.ambig_kind = "missing";
        ArmResult tvm = evaluate_arm(tools, tm, "tool_verifier", 512, 4, nullptr);
        check(tvm.abstain && correct_row(tm, tvm), "missing verifier abstains");
        Task tu = t;
        tu.symbol = "unique_alpha_symbol";
        tu.ambig_kind = "unique";
        tu.expects_abstain = false;
        tu.expected = "pkg/alpha.hpp";
        ArmResult tvu = evaluate_arm(tools, tu, "tool_verifier", 512, 4, nullptr);
        check(correct_row(tu, tvu) && !tvu.abstain, "unique verifier answers");
    }
    // 9. compressed stack lossy tradeoff + scratchpad exact + token budget
    {
        Task t = base_task("state_stack");
        t.stack_ops = {{true,5},{true,3},{true,4},{false,0},{false,0},{true,9},{false,0}};
        bool ok = false;
        t.expected = std::to_string(stack_answer(t.stack_ops, &ok));
        Tools tools;
        ArmResult sp = evaluate_arm(tools, t, "scratchpad", 512, 4, nullptr);
        check(correct_row(t, sp), "scratchpad stack exact");
        ArmResult comp = evaluate_arm(tools, t, "scratchpad_compressed", 512, 4, nullptr);
        check(!correct_row(t, comp), "compressed bounded-depth loses long stack");
        check(comp.cost.token_units < sp.cost.token_units, "compressed stack fewer tokens");
        ArmResult trunc = evaluate_arm(tools, t, "scratchpad", 8, 4, nullptr);
        check(trunc.truncated && trunc.abstain, "token budget truncates scratchpad");
        check(trunc.cost.token_units == lexical_token_units(trunc.trace) &&
              trunc.cost.trace_bytes == trunc.trace.size(),
              "truncated row cost matches actual partial trace");
        ArmResult trunc_tool = evaluate_arm(tools, t, "tool_direct", 32, 4, nullptr);
        if (trunc_tool.truncated) {
            check(trunc_tool.cost.token_units == lexical_token_units(trunc_tool.trace) &&
                  trunc_tool.cost.trace_bytes == trunc_tool.trace.size(),
                  "truncated tool row cost matches partial trace");
        }
    }
    // 10. determinism repeat + controls
    {
        Tools tools; std::string e;
        tools.load_corpus(corpus, &e);
        Task t = base_task("arithmetic");
        t.expr = "(11*3+2) mod 13";
        t.expected = std::to_string(eval_expr_reference(t.expr, nullptr));
        ArmResult r1 = evaluate_arm(tools, t, "scratchpad", 512, 4, nullptr);
        ArmResult r2 = evaluate_arm(tools, t, "scratchpad", 512, 4, nullptr);
        check(r1.trace == r2.trace && r1.answer == r2.answer && r1.cost.token_units == r2.cost.token_units, "determinism repeat");
        ArmResult dec = evaluate_arm(tools, t, "decoy_control", 512, 4, nullptr);
        check(!correct_row(t, dec), "decoy control wrong");
        ArmResult orc = evaluate_arm(tools, t, "oracle", 512, 4, nullptr);
        check(orc.reference && correct_row(t, orc), "oracle reference correct");
        ArmResult nod = evaluate_arm(tools, t, "direct", 512, 4, nullptr);
        check(nod.cost.dense_flops == 8192 && nod.cost.dense_bytes == 32768, "dense pass accounting");
    }
    // 11. real corpus generation if provided
    if (argc > 1) {
        Tools tools; std::string e;
        std::string root = argv[1];
        check(tools.load_corpus(root, &e), "load real corpus");
        auto tasks = generate_tasks(tools, "dev", 0x51A7D0E2A1B2C3D4ULL, &e);
        check(tasks.size() == 7 * 16 && e.empty(), "real corpus task count");
        auto tasks2 = generate_tasks(tools, "dev", 0x51A7D0E2A1B2C3D4ULL, &e);
        bool same = tasks.size() == tasks2.size();
        if (same) {
            for (size_t i = 0; i < tasks.size(); ++i)
                if (tasks[i].id != tasks2[i].id || tasks[i].expected != tasks2[i].expected || tasks[i].expr != tasks2[i].expr ||
                    tasks[i].symbol != tasks2[i].symbol) { same = false; break; }
        }
        check(same, "task generation deterministic");
        check(tasks.front().family == "arithmetic" && tasks.back().family == "ambiguity", "family order");
        // all oracle rows correct
        bool all_oracle = true;
        for (const auto & t : tasks) {
            ArmResult r = evaluate_arm(tools, t, "oracle", 512, 4, nullptr);
            if (!correct_row(t, r)) all_oracle = false;
        }
        check(all_oracle, "oracle all correct on generated suite");
        // tool_schema_retry accuracy overall should be high; ambiguity/schema traps handled
        int correct = 0, n = 0;
        for (const auto & t : tasks) {
            ArmResult r = evaluate_arm(tools, t, "tool_schema_retry", 512, 4, nullptr);
            n++;
            if (correct_row(t, r)) correct++;
        }
        check(correct >= n * 8 / 10, "tool_schema_retry >=80% on generated suite");
        std::cout << "real corpus tool_schema_retry=" << correct << "/" << n << "\n";
    }
    std::cout << "passed=" << g_pass << " failed=" << g_fail << "\n";
    return g_fail == 0 ? 0 : 1;
}
