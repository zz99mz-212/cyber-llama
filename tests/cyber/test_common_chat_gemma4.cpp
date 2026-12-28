// Clean-room bounded regression test for the Gemma 4 PEG chat parser.
//
// Reproduces the R293/R325 malformed-but-valid-ASCII stream:
//   <|channel>\nswe\n#const{}\n
// which used to throw:
//   Failed to parse input at pos 13: <|channel>\nswe\n#const{}\n
// because a stray <|channel> without the expected "thought" label failed the
// whole parse. Also covers nearby valid content, reasoning, tool-call, UTF-8
// and special-token cases, plus malformed UTF-8 still failing closed.
//
// Standalone compile (private object for common/chat.cpp, no shared build):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Wno-unused-function
//       -Iinclude -Icommon -Ivendor -Iggml/include -Iggml/src
//       tests/cyber/test_common_chat_gemma4.cpp /tmp/opencode/r325/chat_new.o
//       -L/tmp/opencode/r45/build/bin -Wl,-rpath,/tmp/opencode/r45/build/bin
//       -lllama-common -lllama -lggml -lggml-base
//       -o /tmp/opencode/r325/test_common_chat_gemma4
// Run from repository root (or pass the template path as argv[1]):
//   /tmp/opencode/r325/test_common_chat_gemma4

#include "chat.h"
#include "common.h"

#include <nlohmann/json.hpp>

#include <cctype>
#include <cstdio>
#include <fstream>
#include <sstream>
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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))
#define CHECK_EQ(a, b) \
    g_tr.check((a) == (b), #a " == " #b, __FILE__, __LINE__)

std::string read_file(const std::string & path) {
    std::ifstream fs(path, std::ios_base::binary);
    if (!fs.is_open()) {
        throw std::runtime_error("open failed: " + path);
    }
    std::ostringstream ss;
    ss << fs.rdbuf();
    return ss.str();
}

const common_chat_tool k_get_time_tool{
    "get_time",
    "Get the current time in a city",
    R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})",
};

struct Gemma4Fixture {
    common_chat_templates_ptr tmpls;

    explicit Gemma4Fixture(const std::string & template_src)
        : tmpls(common_chat_templates_init(nullptr, template_src)) {
        CHECK(tmpls != nullptr);
    }

    common_chat_params apply(common_reasoning_format rf, bool with_tools,
                             const std::string & json_schema = "") {
        common_chat_templates_inputs inputs;
        inputs.use_jinja = true;
        inputs.add_generation_prompt = true;
        inputs.reasoning_format = rf;
        inputs.enable_thinking = true;
        common_chat_msg user;
        user.role = "user";
        user.content = "Count from one to five.";
        inputs.messages = { user };
        if (with_tools) {
            inputs.tools = { k_get_time_tool };
        }
        if (!json_schema.empty()) {
            inputs.json_schema = json_schema;
        }
        return common_chat_templates_apply(tmpls.get(), inputs);
    }

    common_chat_msg parse(const common_chat_params & params, const std::string & input,
                          bool is_partial = false) {
        common_peg_arena arena;
        arena.load(params.parser);
        common_chat_parser_params pp(params);
        return common_chat_peg_parse(arena, input, is_partial, pp);
    }

    bool parse_throws(const common_chat_params & params, const std::string & input) {
        try {
            parse(params, input, false);
            return false;
        } catch (const std::runtime_error &) {
            return true;
        }
    }
};

void test_stray_channel_reproducer(Gemma4Fixture & fx) {
    const std::string input = "<|channel>\nswe\n#const{}\n";

    auto params = fx.apply(COMMON_REASONING_FORMAT_AUTO, false);
    CHECK_EQ(params.format, COMMON_CHAT_FORMAT_PEG_GEMMA4);
    CHECK_EQ(params.generation_prompt, std::string("<|turn>model\n"));

    bool threw = false;
    common_chat_msg msg;
    try {
        msg = fx.parse(params, input);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    CHECK_MSG(!threw, "stray <|channel> must not throw");
    CHECK_EQ(msg.role, std::string("assistant"));
    CHECK_EQ(msg.content, std::string("\nswe\n#const{}\n"));
    CHECK_EQ(msg.reasoning_content, std::string(""));
    CHECK(msg.tool_calls.empty());

    // reasoning_format=none uses the content-only thought rule; stray marker
    // should still be skipped and the remaining text preserved.
    auto params_none = fx.apply(COMMON_REASONING_FORMAT_NONE, false);
    common_chat_msg msg_none = fx.parse(params_none, input);
    CHECK_EQ(msg_none.content, std::string("\nswe\n#const{}\n"));
    CHECK_EQ(msg_none.reasoning_content, std::string(""));

    // Stray marker in the middle must not truncate the trailing text.
    common_chat_msg mid = fx.parse(params, "Hello<|channel>\nworld");
    CHECK_EQ(mid.content, std::string("Hello\nworld"));

    // Empty channel pair is skipped; following text remains content.
    common_chat_msg pair = fx.parse(params, "<|channel><channel|>Hello");
    CHECK_EQ(pair.content, std::string("Hello"));
}

void test_empty_and_nearby_valid_content(Gemma4Fixture & fx) {
    auto params = fx.apply(COMMON_REASONING_FORMAT_AUTO, false);

    common_chat_msg empty = fx.parse(params, "");
    CHECK_EQ(empty.role, std::string("assistant"));
    CHECK_EQ(empty.content, std::string(""));
    CHECK_EQ(empty.reasoning_content, std::string(""));
    CHECK(empty.tool_calls.empty());

    const std::string plain = "Hello, world!\nWhat's up?";
    common_chat_msg plain_msg = fx.parse(params, plain);
    CHECK_EQ(plain_msg.content, plain);
    CHECK_EQ(plain_msg.reasoning_content, std::string(""));

    const std::string md = "# Title\n\n```cpp\nint main() { return 0; }\n```\n";
    common_chat_msg md_msg = fx.parse(params, md);
    CHECK_EQ(md_msg.content, md);

    // UTF-8 bytes pass through unchanged.
    const std::string utf8 = "H\xC3\xA9llo \xE2\x80\x94 \xE4\xB8\x96\xE7\x95\x8C \xF0\x9F\x9A\x80\n";
    common_chat_msg utf8_msg = fx.parse(params, utf8);
    CHECK_EQ(utf8_msg.content, utf8);
}

void test_valid_reasoning_and_special_tokens(Gemma4Fixture & fx) {
    auto params = fx.apply(COMMON_REASONING_FORMAT_AUTO, false);

    common_chat_msg thought = fx.parse(params, "<|channel>thought\nI'm\nthinking<channel|>Hello, world!");
    CHECK_EQ(thought.reasoning_content, std::string("I'm\nthinking"));
    CHECK_EQ(thought.content, std::string("Hello, world!"));

    common_chat_msg empty_thought = fx.parse(params, "<|channel>thought<channel|>Hello, world!");
    CHECK_EQ(empty_thought.content, std::string("Hello, world!"));
    CHECK_EQ(empty_thought.reasoning_content, std::string(""));

    common_chat_msg trailing = fx.parse(
        params, "<|channel>thought\n<channel|>Hello, world!<|channel>thought\n<channel|>");
    CHECK_EQ(trailing.content, std::string("Hello, world!"));
    CHECK_EQ(trailing.reasoning_content, std::string(""));

    common_chat_msg close_trailing = fx.parse(params, "Hello, world!<channel|>");
    CHECK_EQ(close_trailing.content, std::string("Hello, world!"));

    common_chat_msg leading_close = fx.parse(params, "<channel|>Hello, world!");
    CHECK_EQ(leading_close.content, std::string(""));

    common_chat_msg double_open = fx.parse(params, "<|channel><|channel>thought\n<channel|>Hello, world!");
    CHECK_EQ(double_open.content, std::string("Hello, world!"));
    CHECK_EQ(double_open.reasoning_content, std::string(""));

    // A stray opening marker followed by a valid thought block.
    common_chat_msg stray_then_thought =
        fx.parse(params, "<|channel>\n<|channel>thought\nthink<channel|>Hello");
    CHECK_EQ(stray_then_thought.reasoning_content, std::string("think"));
    CHECK_EQ(stray_then_thought.content, std::string("\nHello"));

    // reasoning_format=none keeps valid thought tokens in content.
    auto params_none = fx.apply(COMMON_REASONING_FORMAT_NONE, false);
    common_chat_msg raw_thought =
        fx.parse(params_none, "<|channel>thought\nI'm thinking<channel|>Hello");
    CHECK_EQ(raw_thought.content, std::string("<|channel>thought\nI'm thinking<channel|>Hello"));
    CHECK_EQ(raw_thought.reasoning_content, std::string(""));
}

void test_tool_calls_preserved(Gemma4Fixture & fx) {
    auto params = fx.apply(COMMON_REASONING_FORMAT_AUTO, true);
    CHECK_EQ(params.format, COMMON_CHAT_FORMAT_PEG_GEMMA4);

    const std::string tool_input =
        "Hello<|tool_call>call:get_time{city:<|\"|>London<|\"|>}<tool_call|>";
    common_chat_msg msg = fx.parse(params, tool_input);
    CHECK_EQ(msg.content, std::string("Hello"));
    CHECK_EQ(msg.tool_calls.size(), 1u);
    if (msg.tool_calls.size() == 1u) {
        CHECK_EQ(msg.tool_calls[0].name, std::string("get_time"));
        CHECK_EQ(nlohmann::json::parse(msg.tool_calls[0].arguments).dump(),
                 std::string(R"({"city":"London"})"));
    }

    const std::string stray_tool_input =
        "<|channel>\nswe\n<|tool_call>call:get_time{city:<|\"|>London<|\"|>}<tool_call|>";
    common_chat_msg stray = fx.parse(params, stray_tool_input);
    CHECK_EQ(stray.content, std::string("\nswe\n"));
    CHECK_EQ(stray.tool_calls.size(), 1u);
    if (stray.tool_calls.size() == 1u) {
        CHECK_EQ(stray.tool_calls[0].name, std::string("get_time"));
    }

    const std::string reasoned_tool_input =
        "<|channel>thought\nthink<channel|>Hello<|tool_call>call:get_time{city:<|\"|>Paris<|\"|>}<tool_call|>";
    common_chat_msg reasoned = fx.parse(params, reasoned_tool_input);
    CHECK_EQ(reasoned.reasoning_content, std::string("think"));
    CHECK_EQ(reasoned.content, std::string("Hello"));
    CHECK_EQ(reasoned.tool_calls.size(), 1u);

    // Grammar constraints still build for tool calling.
    CHECK_MSG(!params.grammar.empty(), "tool grammar should be built");
}

void test_response_format_grammar_and_parse(Gemma4Fixture & fx) {
    const std::string schema =
        R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]})";
    auto params = fx.apply(COMMON_REASONING_FORMAT_AUTO, false, schema);
    CHECK_EQ(params.format, COMMON_CHAT_FORMAT_PEG_GEMMA4);
    CHECK_MSG(!params.grammar.empty(), "response_format grammar should be built");

    common_chat_msg msg = fx.parse(params, "```json\n{\"ok\":true}\n```");
    std::string parsed_json = msg.content;
    while (!parsed_json.empty() && std::isspace(static_cast<unsigned char>(parsed_json.front()))) {
        parsed_json.erase(parsed_json.begin());
    }
    while (!parsed_json.empty() && std::isspace(static_cast<unsigned char>(parsed_json.back()))) {
        parsed_json.pop_back();
    }
    CHECK_EQ(parsed_json, std::string("{\"ok\":true}"));
}

void test_invalid_utf8_still_fails(Gemma4Fixture & fx) {
    auto params = fx.apply(COMMON_REASONING_FORMAT_AUTO, false);
    std::string bad = "Hello\xff";
    CHECK_MSG(fx.parse_throws(params, bad), "invalid UTF-8 must still fail the parser");
}

}  // namespace

int main(int argc, char ** argv) {
    const std::string template_path =
        argc > 1 ? argv[1] : "models/templates/google-gemma-4-31B-it.jinja";
    try {
        Gemma4Fixture fx(read_file(template_path));
        test_stray_channel_reproducer(fx);
        test_empty_and_nearby_valid_content(fx);
        test_valid_reasoning_and_special_tokens(fx);
        test_tool_calls_preserved(fx);
        test_response_format_grammar_and_parse(fx);
        test_invalid_utf8_still_fails(fx);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 2;
    }

    if (g_tr.failed != 0) {
        std::fprintf(stderr, "FAIL: %d checks failed, %d passed\n", g_tr.failed, g_tr.passed);
        return 1;
    }
    std::printf("PASS: %d checks\n", g_tr.passed);
    return 0;
}
