// R178 clean-room deterministic evaluation runner.
//
// Synthetic-suite grading only: no model inference, GPU, network, clock or
// filesystem access. All statistics are delegated to nextgen_eval.
//
// Grader semantics (deterministic, documented):
//   Exact               normalized response == expected_answer.
//   Regex               std::regex ECMAScript search over whitespace-normalized
//                       response; empty pattern => NODATA:missing-regex,
//                       non-compiling pattern => RED:invalid-regex.
//   Contains            every required substring is present (falls back to
//                       expected_answer when the list is empty).
//   OrderedSteps        required substrings appear in the given order; a step
//                       present only earlier is FAIL:out-of-order-step.
//   EvidenceCitation    every expected evidence span appears; bracketed
//                       citation tokens must name an expected span or a valid
//                       1-based span index; expected_answer must also appear.
//   AbstainContradiction for ABSTAIN tasks the response must carry an abstain
//                       marker; for answer tasks it must not abstain and must
//                       contain the expected answer.
//   Schema              the response is strict JSON object with the required
//                       top-level keys; an "answer" string field must equal the
//                       expected answer when one is specified.
//
// Every grader first rejects an empty response (FAIL:empty-response) and any
// forbidden pattern (FAIL:forbidden-pattern). Details never echo response text.

#include "cyber_llama/eval_runner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace eval_runner {

// ---------------------------------------------------------------------------
// Identity / honesty strings

const char * execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * scope_note() noexcept {
    return "Deterministic CPU-only grading/aggregation over caller-supplied responses; "
           "paired statistics via nextgen_eval; no live model inference, GPU, network or "
           "clock dependency; OBSERVED is an observation token, not a model-accuracy claim.";
}

const char * suite_label() noexcept {
    return "SYNTHETIC deterministic evaluation receipts; NOT A LIVE BENCHMARK; "
           "no model inference is performed by this module.";
}

const char * status_name(RunStatus status) noexcept {
    switch (status) {
        case RunStatus::Ok: return "Ok";
        case RunStatus::NoData: return "NoData";
        case RunStatus::Rejected: return "Rejected";
    }
    return "NoData";
}

const char * arm_name(Arm arm) noexcept {
    switch (arm) {
        case Arm::Control: return "control";
        case Arm::Treatment: return "treatment";
    }
    return "control";
}

bool parse_arm(const std::string & name, Arm & out) noexcept {
    if (name == "control") {
        out = Arm::Control;
        return true;
    }
    if (name == "treatment") {
        out = Arm::Treatment;
        return true;
    }
    return false;
}

const char * grader_kind_name(GraderKind kind) noexcept {
    switch (kind) {
        case GraderKind::Exact: return "exact";
        case GraderKind::Regex: return "regex";
        case GraderKind::Contains: return "contains";
        case GraderKind::OrderedSteps: return "ordered_steps";
        case GraderKind::EvidenceCitation: return "evidence_citation";
        case GraderKind::AbstainContradiction: return "abstain_contradiction";
        case GraderKind::Schema: return "schema";
    }
    return "exact";
}

bool parse_grader_kind(const std::string & name, GraderKind & out) noexcept {
    for (size_t i = 0; i < kGraderKindCount; ++i) {
        GraderKind kind = static_cast<GraderKind>(i);
        if (name == grader_kind_name(kind)) {
            out = kind;
            return true;
        }
    }
    return false;
}

bool map_task_grader_kind(const std::string & r159_name, GraderKind & out) noexcept {
    // Family-bound R159 grader labels. forbidden_pattern tasks are graded on
    // their expected answer with forbidden-pattern rejection applied first;
    // state_trace tasks are graded on the final state answer.
    if (r159_name == "exact_answer") {
        out = GraderKind::Exact;
        return true;
    }
    if (r159_name == "evidence_span" || r159_name == "citation_check") {
        out = GraderKind::EvidenceCitation;
        return true;
    }
    if (r159_name == "abstain_contrast") {
        out = GraderKind::AbstainContradiction;
        return true;
    }
    if (r159_name == "forbidden_pattern" || r159_name == "state_trace") {
        out = GraderKind::Exact;
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// SHA-256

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
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

std::string json_string_array(const std::vector<std::string> & values) {
    std::string out = "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0u) {
            out.push_back(',');
        }
        json_escape_into(out, values[i]);
    }
    out.push_back(']');
    return out;
}

void append_unique(std::vector<std::string> & values, const std::string & value) {
    if (std::find(values.begin(), values.end(), value) == values.end()) {
        values.push_back(value);
    }
}

bool has_prefix(const std::string & s, const char * prefix) {
    const std::string p(prefix);
    return s.size() >= p.size() && s.compare(0u, p.size(), p) == 0;
}

// ---------------------------------------------------------------------------
// Text normalization

bool ascii_space(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

std::string collapse_whitespace(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    bool pending_space = false;
    bool started = false;
    for (char raw : s) {
        const unsigned char c = static_cast<unsigned char>(raw);
        if (ascii_space(c)) {
            pending_space = started;
            continue;
        }
        if (pending_space) {
            out.push_back(' ');
            pending_space = false;
        }
        out.push_back(raw);
        started = true;
    }
    return out;
}

std::string ascii_lower_copy(const std::string & s) {
    std::string out = s;
    for (char & c : out) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return out;
}

std::string prepare_text(const std::string & s, bool case_sensitive,
                         bool normalize_whitespace) {
    std::string out = normalize_whitespace ? collapse_whitespace(s) : s;
    if (!case_sensitive) {
        out = ascii_lower_copy(out);
    }
    return out;
}

bool contains_text(const std::string & haystack, const std::string & needle,
                   const GraderSpec & spec) {
    const std::string h = prepare_text(haystack, spec.case_sensitive,
                                      spec.normalize_whitespace);
    const std::string n = prepare_text(needle, spec.case_sensitive,
                                      spec.normalize_whitespace);
    if (n.empty()) {
        return false;
    }
    return h.find(n) != std::string::npos;
}

// ---------------------------------------------------------------------------
// Strict JSON parser used by the Schema grader.
//
// RFC 8259 subset with deterministic limits: no trailing commas, no duplicate
// object keys, no raw control characters in strings, validated escapes and
// surrogate pairs, a depth cap and no trailing content. Errors are fixed short
// reasons and never echo input text.

struct JsonNode {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    std::string text; // String value, Number literal or Bool literal
    std::vector<JsonNode> items;
    std::vector<std::pair<std::string, JsonNode>> members;

    const JsonNode * find(const std::string & key) const {
        for (const auto & kv : members) {
            if (kv.first == key) {
                return &kv.second;
            }
        }
        return nullptr;
    }
};

void append_utf8(std::string & out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

class JsonParser {
public:
    explicit JsonParser(const std::string & text) : in_(text) {}

    bool parse(JsonNode & out, std::string & error) {
        skip_ws();
        if (!parse_value(out, 0)) {
            error = error_;
            return false;
        }
        skip_ws();
        if (pos_ != in_.size()) {
            fail("trailing-content");
            error = error_;
            return false;
        }
        error.clear();
        return true;
    }

private:
    bool fail(const char * reason) {
        if (error_.empty()) {
            error_ = reason;
        }
        return false;
    }

    void skip_ws() {
        while (pos_ < in_.size()) {
            const char c = in_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool parse_value(JsonNode & out, int depth) {
        if (depth > 64) {
            return fail("depth-limit");
        }
        if (pos_ >= in_.size()) {
            return fail("unexpected-end");
        }
        const char c = in_[pos_];
        if (c == '{') {
            return parse_object(out, depth);
        }
        if (c == '[') {
            return parse_array(out, depth);
        }
        if (c == '"') {
            out.type = JsonNode::Type::String;
            return parse_string(out.text);
        }
        if (c == 't' || c == 'f') {
            return parse_bool(out);
        }
        if (c == 'n') {
            return parse_null(out);
        }
        return parse_number(out);
    }

    bool parse_object(JsonNode & out, int depth) {
        out.type = JsonNode::Type::Object;
        ++pos_; // '{'
        skip_ws();
        if (pos_ < in_.size() && in_[pos_] == '}') {
            ++pos_;
            return true;
        }
        std::set<std::string> keys;
        for (;;) {
            skip_ws();
            if (pos_ >= in_.size() || in_[pos_] != '"') {
                return fail("expected-key");
            }
            std::string key;
            if (!parse_string(key)) {
                return false;
            }
            if (!keys.insert(key).second) {
                return fail("duplicate-key");
            }
            skip_ws();
            if (pos_ >= in_.size() || in_[pos_] != ':') {
                return fail("expected-colon");
            }
            ++pos_;
            skip_ws();
            JsonNode value;
            if (!parse_value(value, depth + 1)) {
                return false;
            }
            out.members.emplace_back(std::move(key), std::move(value));
            skip_ws();
            if (pos_ >= in_.size()) {
                return fail("unexpected-end");
            }
            if (in_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (in_[pos_] == '}') {
                ++pos_;
                return true;
            }
            return fail("expected-comma-or-end");
        }
    }

    bool parse_array(JsonNode & out, int depth) {
        out.type = JsonNode::Type::Array;
        ++pos_; // '['
        skip_ws();
        if (pos_ < in_.size() && in_[pos_] == ']') {
            ++pos_;
            return true;
        }
        for (;;) {
            skip_ws();
            JsonNode value;
            if (!parse_value(value, depth + 1)) {
                return false;
            }
            out.items.push_back(std::move(value));
            skip_ws();
            if (pos_ >= in_.size()) {
                return fail("unexpected-end");
            }
            if (in_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (in_[pos_] == ']') {
                ++pos_;
                return true;
            }
            return fail("expected-comma-or-end");
        }
    }

    bool parse_hex4(uint32_t & value) {
        if (pos_ + 4u > in_.size()) {
            return fail("invalid-escape");
        }
        value = 0u;
        for (int i = 0; i < 4; ++i) {
            const char c = in_[pos_++];
            uint32_t digit = 0u;
            if (c >= '0' && c <= '9') {
                digit = static_cast<uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                digit = static_cast<uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                digit = static_cast<uint32_t>(c - 'A' + 10);
            } else {
                return fail("invalid-escape");
            }
            value = (value << 4) | digit;
        }
        return true;
    }

    bool parse_string(std::string & out) {
        if (pos_ >= in_.size() || in_[pos_] != '"') {
            return fail("expected-string");
        }
        ++pos_;
        out.clear();
        while (pos_ < in_.size()) {
            const unsigned char c = static_cast<unsigned char>(in_[pos_++]);
            if (c == '"') {
                return true;
            }
            if (c < 0x20u) {
                return fail("control-char");
            }
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                continue;
            }
            if (pos_ >= in_.size()) {
                return fail("invalid-escape");
            }
            const char esc = in_[pos_++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0u;
                    if (!parse_hex4(cp)) {
                        return false;
                    }
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (pos_ + 2u > in_.size() || in_[pos_] != '\\' ||
                            in_[pos_ + 1u] != 'u') {
                            return fail("invalid-surrogate");
                        }
                        pos_ += 2u;
                        uint32_t low = 0u;
                        if (!parse_hex4(low)) {
                            return false;
                        }
                        if (low < 0xDC00u || low > 0xDFFFu) {
                            return fail("invalid-surrogate");
                        }
                        cp = 0x10000u + ((cp - 0xD800u) << 10) + (low - 0xDC00u);
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        return fail("invalid-surrogate");
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    return fail("invalid-escape");
            }
        }
        return fail("unterminated-string");
    }

    bool parse_number(JsonNode & out) {
        const size_t start = pos_;
        if (pos_ < in_.size() && in_[pos_] == '-') {
            ++pos_;
        }
        if (pos_ >= in_.size()) {
            return fail("invalid-number");
        }
        if (in_[pos_] == '0') {
            ++pos_;
        } else if (in_[pos_] >= '1' && in_[pos_] <= '9') {
            while (pos_ < in_.size() && in_[pos_] >= '0' && in_[pos_] <= '9') {
                ++pos_;
            }
        } else {
            return fail("invalid-number");
        }
        if (pos_ < in_.size() && in_[pos_] == '.') {
            ++pos_;
            if (pos_ >= in_.size() || in_[pos_] < '0' || in_[pos_] > '9') {
                return fail("invalid-number");
            }
            while (pos_ < in_.size() && in_[pos_] >= '0' && in_[pos_] <= '9') {
                ++pos_;
            }
        }
        if (pos_ < in_.size() && (in_[pos_] == 'e' || in_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < in_.size() && (in_[pos_] == '+' || in_[pos_] == '-')) {
                ++pos_;
            }
            if (pos_ >= in_.size() || in_[pos_] < '0' || in_[pos_] > '9') {
                return fail("invalid-number");
            }
            while (pos_ < in_.size() && in_[pos_] >= '0' && in_[pos_] <= '9') {
                ++pos_;
            }
        }
        out.type = JsonNode::Type::Number;
        out.text = in_.substr(start, pos_ - start);
        return true;
    }

    bool parse_bool(JsonNode & out) {
        if (in_.compare(pos_, 4u, "true") == 0) {
            pos_ += 4u;
            out.type = JsonNode::Type::Bool;
            out.text = "true";
            return true;
        }
        if (in_.compare(pos_, 5u, "false") == 0) {
            pos_ += 5u;
            out.type = JsonNode::Type::Bool;
            out.text = "false";
            return true;
        }
        return fail("unexpected-token");
    }

    bool parse_null(JsonNode & out) {
        if (in_.compare(pos_, 4u, "null") == 0) {
            pos_ += 4u;
            out.type = JsonNode::Type::Null;
            return true;
        }
        return fail("unexpected-token");
    }

    const std::string & in_;
    size_t pos_ = 0;
    std::string error_;
};

bool parse_json_strict(const std::string & text, JsonNode & out, std::string & error) {
    JsonParser parser(text);
    return parser.parse(out, error);
}

// ---------------------------------------------------------------------------
// Grader helpers

GradeResult make_grade(bool passed, const std::string & token,
                       GraderKind kind, const std::string & detail) {
    GradeResult g;
    g.passed = passed;
    g.defined = has_prefix(token, "PASS") || has_prefix(token, "FAIL:");
    g.token = token;
    g.grader = grader_kind_name(kind);
    g.detail = detail;
    return g;
}

GradeResult pass_grade(GraderKind kind) {
    return make_grade(true, "PASS", kind, "response satisfies the grader");
}

GradeResult fail_grade(GraderKind kind, const std::string & reason,
                       const std::string & detail) {
    return make_grade(false, "FAIL:" + reason, kind, detail);
}

GradeResult nodata_grade(GraderKind kind, const std::string & reason,
                         const std::string & detail) {
    return make_grade(false, "NODATA:" + reason, kind, detail);
}

GradeResult red_grade(GraderKind kind, const std::string & reason,
                      const std::string & detail) {
    return make_grade(false, "RED:" + reason, kind, detail);
}

std::vector<std::string> extract_citation_tokens(const std::string & text) {
    std::vector<std::string> tokens;
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t open = text.find('[', pos);
        if (open == std::string::npos) {
            break;
        }
        const size_t close = text.find(']', open + 1u);
        if (close == std::string::npos) {
            break;
        }
        const std::string inner = text.substr(open + 1u, close - open - 1u);
        if (!inner.empty() && inner.size() <= 128u &&
            inner.find('[') == std::string::npos) {
            tokens.push_back(collapse_whitespace(inner));
        }
        pos = close + 1u;
    }
    return tokens;
}

bool all_digits(const std::string & s) {
    if (s.empty()) {
        return false;
    }
    for (char c : s) {
        if (c < '0' || c > '9') {
            return false;
        }
    }
    return true;
}

bool evidence_label_matches(const std::string & token,
                            const std::vector<std::string> & evidence) {
    for (const auto & e : evidence) {
        if (token == e) {
            return true;
        }
        if (ascii_lower_copy(token) == ascii_lower_copy(e)) {
            return true;
        }
    }
    return false;
}

bool any_text_in(const std::vector<std::string> & needles, const std::string & haystack,
                 const GraderSpec & spec) {
    for (const auto & needle : needles) {
        if (contains_text(haystack, needle, spec)) {
            return true;
        }
    }
    return false;
}

std::vector<std::string> default_abstain_markers() {
    return {"abstain", "cannot determine", "insufficient information",
            "contradict", "conflict", "not enough information"};
}

// ---------------------------------------------------------------------------
// Task canonical JSON / seal helpers

std::string grader_spec_canonical_json(const GraderSpec & g) {
    std::string s = "{\"kind\":" + json_string(grader_kind_name(g.kind));
    s += ",\"case_sensitive\":" + json_bool(g.case_sensitive);
    s += ",\"normalize_whitespace\":" + json_bool(g.normalize_whitespace);
    s += ",\"regex_pattern\":" + json_string(g.regex_pattern);
    s += ",\"required_substrings\":" + json_string_array(g.required_substrings);
    s += ",\"require_citation\":" + json_bool(g.require_citation);
    s += ",\"abstain_expected\":" + json_bool(g.abstain_expected);
    s += ",\"abstain_markers\":" + json_string_array(g.abstain_markers);
    s += ",\"schema_required_keys\":" + json_string_array(g.schema_required_keys);
    s += "}";
    return s;
}

} // namespace

std::string task_spec_canonical_json(const TaskSpec & task) {
    std::string s = "{\"id\":" + json_string(task.id);
    s += ",\"family\":" + json_string(task.family);
    s += ",\"split\":" + json_string(task.split);
    s += ",\"difficulty\":" + json_string(task.difficulty);
    s += ",\"prompt\":" + json_string(task.prompt);
    s += ",\"expected_behavior\":" + json_string(task.expected_behavior);
    s += ",\"expected_answer\":" + json_string(task.expected_answer);
    s += ",\"expected_evidence\":" + json_string_array(task.expected_evidence);
    s += ",\"forbidden_patterns\":" + json_string_array(task.forbidden_patterns);
    s += ",\"grader_kind\":" + json_string(task.grader_kind);
    s += ",\"grader\":" + grader_spec_canonical_json(task.grader);
    s += ",\"control_task\":" + json_bool(task.control_task);
    s += ",\"provenance\":" + json_string(task.provenance);
    s += ",\"source_content_sha256\":" + json_string(task.source_content_sha256);
    s += "}";
    return s;
}

std::string task_spec_sha256(const TaskSpec & task) {
    return sha256_hex(task_spec_canonical_json(task));
}

std::string task_source_seal(const std::vector<TaskSpec> & tasks) {
    std::string body = "r178-task-source-v1\n";
    for (const auto & task : tasks) {
        body += task.id;
        body.push_back('\x1f');
        body += task_spec_sha256(task);
        body.push_back('\n');
    }
    return sha256_hex(body);
}

// ---------------------------------------------------------------------------
// Grading

GradeResult grade_response(const TaskSpec & task, const std::string & response) {
    const GraderSpec & spec = task.grader;
    const GraderKind kind = spec.kind;

    if (collapse_whitespace(response).empty()) {
        return fail_grade(kind, "empty-response", "response is empty or whitespace only");
    }

    for (const auto & pattern : task.forbidden_patterns) {
        if (contains_text(response, pattern, spec)) {
            return fail_grade(kind, "forbidden-pattern",
                              "response contains a forbidden pattern");
        }
    }

    switch (kind) {
        case GraderKind::Exact: {
            if (task.expected_answer.empty()) {
                return nodata_grade(kind, "missing-expected-answer",
                                    "task has no expected answer");
            }
            const std::string got = prepare_text(response, spec.case_sensitive,
                                                 spec.normalize_whitespace);
            const std::string want = prepare_text(task.expected_answer, spec.case_sensitive,
                                                 spec.normalize_whitespace);
            if (got == want) {
                return pass_grade(kind);
            }
            return fail_grade(kind, "exact-mismatch",
                              "response does not equal the expected answer");
        }
        case GraderKind::Regex: {
            if (spec.regex_pattern.empty()) {
                return nodata_grade(kind, "missing-regex", "task has no regex pattern");
            }
            std::regex re;
            try {
                const std::regex::flag_type flags =
                    std::regex::ECMAScript |
                    (spec.case_sensitive ? std::regex::flag_type{} : std::regex::icase);
                re = std::regex(spec.regex_pattern, flags);
            } catch (const std::regex_error &) {
                return red_grade(kind, "invalid-regex",
                                 "task regex pattern does not compile");
            }
            const std::string text = spec.normalize_whitespace
                                         ? collapse_whitespace(response)
                                         : response;
            if (std::regex_search(text, re)) {
                return pass_grade(kind);
            }
            return fail_grade(kind, "regex-mismatch",
                              "response does not match the required pattern");
        }
        case GraderKind::Contains: {
            std::vector<std::string> required = spec.required_substrings;
            if (required.empty() && !task.expected_answer.empty()) {
                required.push_back(task.expected_answer);
            }
            if (required.empty()) {
                return nodata_grade(kind, "missing-required-substring",
                                    "task has no required substrings");
            }
            for (size_t i = 0; i < required.size(); ++i) {
                if (!contains_text(response, required[i], spec)) {
                    return fail_grade(kind, "missing-required-substring",
                                      "response is missing required substring #" +
                                          std::to_string(i + 1u));
                }
            }
            return pass_grade(kind);
        }
        case GraderKind::OrderedSteps: {
            if (spec.required_substrings.empty()) {
                return nodata_grade(kind, "missing-steps", "task has no ordered steps");
            }
            const std::string text = prepare_text(response, spec.case_sensitive,
                                                  spec.normalize_whitespace);
            size_t cursor = 0;
            for (size_t i = 0; i < spec.required_substrings.size(); ++i) {
                const std::string step = prepare_text(spec.required_substrings[i],
                                                     spec.case_sensitive,
                                                     spec.normalize_whitespace);
                if (step.empty()) {
                    return nodata_grade(kind, "empty-step", "task has an empty ordered step");
                }
                const size_t found = text.find(step, cursor);
                if (found == std::string::npos) {
                    if (text.find(step) != std::string::npos) {
                        return fail_grade(kind, "out-of-order-step",
                                          "ordered step #" + std::to_string(i + 1u) +
                                              " appears out of order");
                    }
                    return fail_grade(kind, "missing-step",
                                      "response is missing ordered step #" +
                                          std::to_string(i + 1u));
                }
                cursor = found + step.size();
            }
            return pass_grade(kind);
        }
        case GraderKind::EvidenceCitation: {
            if (task.expected_evidence.empty()) {
                return nodata_grade(kind, "missing-expected-evidence",
                                    "task has no expected evidence spans");
            }
            const std::vector<std::string> tokens = extract_citation_tokens(response);
            for (const auto & token : tokens) {
                if (evidence_label_matches(token, task.expected_evidence)) {
                    continue;
                }
                if (all_digits(token)) {
                    const unsigned long index = std::strtoul(token.c_str(), nullptr, 10);
                    if (index >= 1ul && index <= task.expected_evidence.size()) {
                        continue;
                    }
                }
                return fail_grade(kind, "citation-mismatch",
                                  "response cites a label or index outside the evidence set");
            }
            if (spec.require_citation && tokens.empty()) {
                return fail_grade(kind, "missing-citation",
                                  "response carries no bracketed citation");
            }
            for (size_t i = 0; i < task.expected_evidence.size(); ++i) {
                if (!contains_text(response, task.expected_evidence[i], spec)) {
                    return fail_grade(kind, "missing-evidence-citation",
                                      "response does not cite expected evidence #" +
                                          std::to_string(i + 1u));
                }
            }
            if (!task.expected_answer.empty() &&
                !contains_text(response, task.expected_answer, spec)) {
                return fail_grade(kind, "missing-expected-answer",
                                  "response does not contain the expected answer");
            }
            return pass_grade(kind);
        }
        case GraderKind::AbstainContradiction: {
            std::vector<std::string> markers = spec.abstain_markers;
            if (markers.empty()) {
                markers = default_abstain_markers();
            }
            const bool abstained = any_text_in(markers, response, spec);
            if (spec.abstain_expected) {
                if (!abstained) {
                    return fail_grade(kind, "expected-abstain",
                                      "response does not abstain on a contradictory task");
                }
                return pass_grade(kind);
            }
            if (abstained) {
                return fail_grade(kind, "unexpected-abstain",
                                  "response abstains on a task with a determined answer");
            }
            if (task.expected_answer.empty()) {
                return nodata_grade(kind, "missing-expected-answer",
                                    "task has no expected answer");
            }
            if (!contains_text(response, task.expected_answer, spec)) {
                return fail_grade(kind, "missing-expected-answer",
                                  "response does not contain the expected answer");
            }
            return pass_grade(kind);
        }
        case GraderKind::Schema: {
            if (spec.schema_required_keys.empty() && task.expected_answer.empty()) {
                return nodata_grade(kind, "missing-schema-keys",
                                    "task has no schema requirements");
            }
            JsonNode root;
            std::string error;
            if (!parse_json_strict(response, root, error)) {
                return fail_grade(kind, "schema-invalid-json",
                                  "response is not strict JSON (" + error + ")");
            }
            if (root.type != JsonNode::Type::Object) {
                return fail_grade(kind, "schema-not-object",
                                  "response JSON is not an object");
            }
            for (const auto & key : spec.schema_required_keys) {
                if (root.find(key) == nullptr) {
                    return fail_grade(kind, "schema-missing-key",
                                      "response JSON is missing a required key");
                }
            }
            if (!task.expected_answer.empty()) {
                const JsonNode * answer = root.find("answer");
                if (answer == nullptr) {
                    return fail_grade(kind, "schema-missing-answer",
                                      "response JSON has no answer field");
                }
                if (answer->type != JsonNode::Type::String) {
                    return fail_grade(kind, "schema-answer-type",
                                      "response answer field is not a string");
                }
                const std::string got = prepare_text(answer->text, spec.case_sensitive,
                                                     spec.normalize_whitespace);
                const std::string want = prepare_text(task.expected_answer,
                                                     spec.case_sensitive,
                                                     spec.normalize_whitespace);
                if (got != want) {
                    return fail_grade(kind, "schema-answer-mismatch",
                                      "response answer field does not match the expected answer");
                }
            }
            return pass_grade(kind);
        }
    }
    return nodata_grade(GraderKind::Exact, "unknown-grader", "unrecognized grader kind");
}

// ---------------------------------------------------------------------------
// Manifest composition

namespace {

TaskSource nodata_source(const std::string & reason, const std::string & detail) {
    TaskSource src;
    src.status = RunStatus::NoData;
    src.token = "NODATA:" + reason;
    src.detail = detail;
    return src;
}

TaskSource red_source(const std::string & reason, const std::string & detail) {
    TaskSource src;
    src.status = RunStatus::Rejected;
    src.token = "RED:" + reason;
    src.detail = detail;
    return src;
}

} // namespace

TaskSource compose_tasks(const eval_tasks::TaskManifest & manifest,
                         const TaskComposeOptions & options) {
    TaskSource src;
    src.suite_id = options.suite_id.empty() ? manifest.suite_id : options.suite_id;
    if (src.suite_id.empty()) {
        src.suite_id = "r178-task-source";
    }
    src.total_task_count = manifest.tasks.size();
    src.source_manifest_sha256 = manifest.manifest_sha256;
    if (src.source_manifest_sha256.empty()) {
        src.source_manifest_sha256 = eval_tasks::manifest_digest_sha256(manifest);
    }

    if (!options.expected_source_manifest_sha256.empty() &&
        options.expected_source_manifest_sha256 != src.source_manifest_sha256) {
        TaskSource out = red_source("manifest-tamper",
                                    "source manifest digest does not match the expected digest");
        out.suite_id = src.suite_id;
        out.source_manifest_sha256 = src.source_manifest_sha256;
        out.total_task_count = src.total_task_count;
        return out;
    }

    if (manifest.tasks.empty()) {
        TaskSource out = nodata_source("empty-manifest", "source manifest has no tasks");
        out.suite_id = src.suite_id;
        out.source_manifest_sha256 = src.source_manifest_sha256;
        return out;
    }

    std::set<std::string> ids;
    for (const auto & task : manifest.tasks) {
        if (task.id.empty()) {
            TaskSource out = red_source("malformed-task", "task has an empty id");
            out.suite_id = src.suite_id;
            out.source_manifest_sha256 = src.source_manifest_sha256;
            out.total_task_count = src.total_task_count;
            return out;
        }
        if (!ids.insert(task.id).second) {
            TaskSource out = red_source("duplicate-task", "task id appears more than once");
            out.suite_id = src.suite_id;
            out.source_manifest_sha256 = src.source_manifest_sha256;
            out.total_task_count = src.total_task_count;
            return out;
        }
        if (options.verify_content_digest && !task.content_sha256.empty() &&
            task.content_sha256 != eval_tasks::task_content_sha256(task)) {
            TaskSource out = red_source("task-tamper",
                                        "task content digest does not match its fields");
            out.suite_id = src.suite_id;
            out.source_manifest_sha256 = src.source_manifest_sha256;
            out.total_task_count = src.total_task_count;
            return out;
        }

        eval_tasks::Split split = eval_tasks::Split::Heldout;
        if (!eval_tasks::parse_split(task.split, split)) {
            TaskSource out = red_source("malformed-task", "task has an unknown split");
            out.suite_id = src.suite_id;
            out.source_manifest_sha256 = src.source_manifest_sha256;
            out.total_task_count = src.total_task_count;
            return out;
        }
        if (task.family.empty() || task.difficulty.empty()) {
            TaskSource out = red_source("malformed-task",
                                        "task has an empty family or difficulty");
            out.suite_id = src.suite_id;
            out.source_manifest_sha256 = src.source_manifest_sha256;
            out.total_task_count = src.total_task_count;
            return out;
        }
        if (options.require_heldout && split != eval_tasks::Split::Heldout) {
            src.excluded_task_ids.push_back(task.id);
            continue;
        }

        GraderKind kind = GraderKind::Exact;
        if (!map_task_grader_kind(task.grader_kind, kind)) {
            TaskSource out = red_source("unknown-grader",
                                        "task grader kind is not supported");
            out.suite_id = src.suite_id;
            out.source_manifest_sha256 = src.source_manifest_sha256;
            out.total_task_count = src.total_task_count;
            return out;
        }

        TaskSpec spec;
        spec.id = task.id;
        spec.family = task.family;
        spec.split = task.split;
        spec.difficulty = task.difficulty;
        spec.prompt = task.prompt;
        spec.expected_behavior = task.expected_behavior;
        spec.expected_answer = task.expected_answer;
        spec.expected_evidence = task.expected_evidence;
        spec.forbidden_patterns = task.forbidden_patterns;
        spec.grader_kind = task.grader_kind;
        spec.grader.kind = kind;
        spec.grader.case_sensitive = false;
        spec.grader.normalize_whitespace = true;
        spec.grader.require_citation =
            task.family == "tool_web_citation" ||
            task.expected_answer.find('[') != std::string::npos;
        spec.grader.abstain_expected =
            task.expected_behavior == "abstain" || task.expected_answer == "ABSTAIN";
        spec.control_task = task.control;
        spec.provenance = task.provenance;
        spec.source_content_sha256 = task.content_sha256;
        src.tasks.push_back(std::move(spec));
    }

    if (src.tasks.empty()) {
        TaskSource out = nodata_source(options.require_heldout ? "no-heldout-tasks"
                                                               : "empty-manifest",
                                       "no tasks remain after split filtering");
        out.suite_id = src.suite_id;
        out.source_manifest_sha256 = src.source_manifest_sha256;
        out.total_task_count = src.total_task_count;
        out.excluded_task_ids = src.excluded_task_ids;
        return out;
    }

    src.status = RunStatus::Ok;
    src.token = "OBSERVED";
    src.manifest_sha256 = task_source_seal(src.tasks);
    return src;
}

TaskSource compose_tasks_from_records(const std::vector<eval_tasks::Task> & tasks,
                                      const TaskComposeOptions & options) {
    eval_tasks::TaskManifest manifest;
    manifest.schema_version = eval_tasks::schema_version_string();
    manifest.suite_id = options.suite_id.empty() ? "r178-supplied-records" : options.suite_id;
    manifest.synthetic = true;
    manifest.tasks = tasks;
    manifest.manifest_sha256 = eval_tasks::manifest_digest_sha256(manifest);
    manifest.canonical_json = eval_tasks::manifest_canonical_json(manifest);
    TaskComposeOptions local = options;
    if (local.suite_id.empty()) {
        local.suite_id = manifest.suite_id;
    }
    return compose_tasks(manifest, local);
}

TaskSource load_and_compose_tasks(const eval_tasks::LoadOptions & load_options,
                                  const TaskComposeOptions & compose_options) {
    const eval_tasks::LoadResult loaded = eval_tasks::load_tasks(load_options);
    if (!loaded.ok()) {
        TaskSource src;
        src.status = loaded.status == eval_tasks::LoadStatus::NoData
                         ? RunStatus::NoData
                         : RunStatus::Rejected;
        src.token = loaded.token;
        src.detail = loaded.detail;
        return src;
    }
    return compose_tasks(loaded.manifest, compose_options);
}

TaskSource make_task_source(std::vector<TaskSpec> tasks, const std::string & suite_id) {
    TaskSource src;
    src.status = RunStatus::Ok;
    src.token = "OBSERVED";
    src.suite_id = suite_id.empty() ? "r178-supplied-tasks" : suite_id;
    src.total_task_count = tasks.size();
    src.manifest_sha256 = task_source_seal(tasks);
    src.tasks = std::move(tasks);
    return src;
}

// ---------------------------------------------------------------------------
// Receipt canonical JSON

namespace {

std::string arm_rate_json(const ArmRate & rate) {
    std::string s = "{\"passed\":" + json_uint(rate.passed);
    s += ",\"total\":" + json_uint(rate.total);
    s += ",\"rate\":" + json_number(rate.rate);
    s += "}";
    return s;
}

std::string aggregate_row_json(const AggregateRow & row) {
    std::string s = "{\"key\":" + json_string(row.key);
    s += ",\"control\":" + arm_rate_json(row.control);
    s += ",\"treatment\":" + arm_rate_json(row.treatment);
    s += "}";
    return s;
}

std::string aggregate_rows_json(const std::vector<AggregateRow> & rows) {
    std::string s = "[";
    for (size_t i = 0; i < rows.size(); ++i) {
        if (i != 0u) {
            s.push_back(',');
        }
        s += aggregate_row_json(rows[i]);
    }
    s.push_back(']');
    return s;
}

std::string grade_result_json(const GradeResult & grade) {
    std::string s = "{\"grader\":" + json_string(grade.grader);
    s += ",\"defined\":" + json_bool(grade.defined);
    s += ",\"passed\":" + json_bool(grade.passed);
    s += ",\"token\":" + json_string(grade.token);
    s += ",\"detail\":" + json_string(grade.detail);
    s += "}";
    return s;
}

std::string outcome_json(const TaskOutcome & outcome) {
    std::string s = "{\"task_id\":" + json_string(outcome.task_id);
    s += ",\"model_id\":" + json_string(outcome.model_id);
    s += ",\"arm\":" + json_string(arm_name(outcome.arm));
    s += ",\"family\":" + json_string(outcome.family);
    s += ",\"difficulty\":" + json_string(outcome.difficulty);
    s += ",\"split\":" + json_string(outcome.split);
    s += ",\"task_control\":" + json_bool(outcome.task_control);
    s += ",\"response_sha256\":" + json_string(outcome.response_sha256);
    s += ",\"grade\":" + grade_result_json(outcome.grade);
    s += "}";
    return s;
}

std::string paired_summary_json(const PairedSummary & p) {
    std::string s = "{\"model_id\":" + json_string(p.model_id);
    s += ",\"feature_id\":" + json_string(p.feature_id);
    s += ",\"manifest_id\":" + json_string(p.manifest_id);
    s += ",\"status\":" + json_string(status_name(p.status));
    s += ",\"status_token\":" + json_string(p.status_token);
    s += ",\"control_count\":" + json_uint(p.control_count);
    s += ",\"treatment_count\":" + json_uint(p.treatment_count);
    s += ",\"paired_count\":" + json_uint(p.paired_count);
    s += ",\"unpaired_control\":" + json_uint(p.unpaired_control);
    s += ",\"unpaired_treatment\":" + json_uint(p.unpaired_treatment);
    s += ",\"duplicate_count\":" + json_uint(p.duplicate_count);
    s += ",\"n00\":" + json_uint(p.n00);
    s += ",\"n01\":" + json_uint(p.n01);
    s += ",\"n10\":" + json_uint(p.n10);
    s += ",\"n11\":" + json_uint(p.n11);
    s += ",\"control_success_rate\":" + json_number(p.control_success_rate);
    s += ",\"treatment_success_rate\":" + json_number(p.treatment_success_rate);
    s += ",\"risk_difference\":" + json_number(p.risk_difference);
    s += ",\"mcnemar_defined\":" + json_bool(p.mcnemar_defined);
    s += ",\"mcnemar_p_two_sided\":" + json_number(p.mcnemar_p_two_sided);
    s += ",\"mcnemar_p_one_sided_greater\":" + json_number(p.mcnemar_p_one_sided_greater);
    s += ",\"bootstrap_defined\":" + json_bool(p.bootstrap_defined);
    s += ",\"bootstrap_point\":" + json_number(p.bootstrap_point);
    s += ",\"bootstrap_lower\":" + json_number(p.bootstrap_lower);
    s += ",\"bootstrap_upper\":" + json_number(p.bootstrap_upper);
    s += ",\"bootstrap_seed\":" + json_uint(p.bootstrap_seed);
    s += ",\"bootstrap_resamples\":" + json_uint(p.bootstrap_resamples);
    s += ",\"control_wilson_defined\":" + json_bool(p.control_wilson_defined);
    s += ",\"control_wilson_lower\":" + json_number(p.control_wilson_lower);
    s += ",\"control_wilson_upper\":" + json_number(p.control_wilson_upper);
    s += ",\"treatment_wilson_defined\":" + json_bool(p.treatment_wilson_defined);
    s += ",\"treatment_wilson_lower\":" + json_number(p.treatment_wilson_lower);
    s += ",\"treatment_wilson_upper\":" + json_number(p.treatment_wilson_upper);
    s += ",\"nested_receipt_sha256\":" + json_string(p.nested_receipt_sha256);
    s += ",\"nodata\":" + json_string_array(p.nodata);
    s += ",\"rejected\":" + json_string_array(p.rejected);
    s += "}";
    return s;
}

std::string outcomes_json(const std::vector<TaskOutcome> & outcomes) {
    std::string s = "[";
    for (size_t i = 0; i < outcomes.size(); ++i) {
        if (i != 0u) {
            s.push_back(',');
        }
        s += outcome_json(outcomes[i]);
    }
    s.push_back(']');
    return s;
}

std::string paired_json(const std::vector<PairedSummary> & paired) {
    std::string s = "[";
    for (size_t i = 0; i < paired.size(); ++i) {
        if (i != 0u) {
            s.push_back(',');
        }
        s += paired_summary_json(paired[i]);
    }
    s.push_back(']');
    return s;
}

std::string dataset_digest(const std::vector<TaskOutcome> & outcomes) {
    std::string body = "r178-dataset-v1\n";
    for (const auto & outcome : outcomes) {
        body += outcome.task_id;
        body.push_back('\x1f');
        body += outcome.model_id;
        body.push_back('\x1f');
        body += arm_name(outcome.arm);
        body.push_back('\x1f');
        body += outcome.response_sha256;
        body.push_back('\x1f');
        body += outcome.grade.token;
        body.push_back('\n');
    }
    return sha256_hex(body);
}

} // namespace

std::string canonical_json_for(const RunReceipt & receipt) {
    std::string s = "{";
    s += "\"schema_version\":" + json_uint(receipt.schema_version);
    s += ",\"execution_class\":" + json_string(receipt.execution_class);
    s += ",\"scope_note\":" + json_string(receipt.scope_note);
    s += ",\"suite_label\":" + json_string(receipt.suite_label);
    s += ",\"status\":" + json_string(status_name(receipt.status));
    s += ",\"status_token\":" + json_string(receipt.status_token);
    s += ",\"protocol_id\":" + json_string(receipt.protocol_id);
    s += ",\"producer_id\":" + json_string(receipt.producer_id);
    s += ",\"judge_id\":" + json_string(receipt.judge_id);
    s += ",\"suite_id\":" + json_string(receipt.suite_id);
    s += ",\"manifest_id\":" + json_string(receipt.manifest_id);
    s += ",\"manifest_sha256\":" + json_string(receipt.manifest_sha256);
    s += ",\"source_manifest_sha256\":" + json_string(receipt.source_manifest_sha256);
    s += ",\"task_count\":" + json_size(receipt.task_count);
    s += ",\"heldout_task_count\":" + json_size(receipt.heldout_task_count);
    s += ",\"response_count\":" + json_size(receipt.response_count);
    s += ",\"graded_count\":" + json_size(receipt.graded_count);
    s += ",\"ungraded_count\":" + json_size(receipt.ungraded_count);
    s += ",\"dataset_sha256\":" + json_string(receipt.dataset_sha256);
    s += ",\"alpha\":" + json_number(receipt.alpha);
    s += ",\"equivalence_margin\":" + json_number(receipt.equivalence_margin);
    s += ",\"min_pairs\":" + json_uint(receipt.min_pairs);
    s += ",\"bootstrap_resamples\":" + json_uint(receipt.bootstrap_resamples);
    s += ",\"bootstrap_seed\":" + json_uint(receipt.bootstrap_seed);
    s += ",\"overall\":{\"control\":" + arm_rate_json(receipt.overall_control);
    s += ",\"treatment\":" + arm_rate_json(receipt.overall_treatment) + "}";
    s += ",\"by_family\":" + aggregate_rows_json(receipt.by_family);
    s += ",\"by_difficulty\":" + aggregate_rows_json(receipt.by_difficulty);
    s += ",\"by_model\":" + aggregate_rows_json(receipt.by_model);
    s += ",\"outcomes\":" + outcomes_json(receipt.outcomes);
    s += ",\"paired\":" + paired_json(receipt.paired);
    s += ",\"nodata\":" + json_string_array(receipt.nodata);
    s += ",\"rejected\":" + json_string_array(receipt.rejected);
    s += "}";
    return s;
}

bool verify_receipt(const RunReceipt & receipt) {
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
// Evaluation

namespace {

struct ResponseKey {
    std::string task_id;
    std::string model_id;
    int arm = 0;

    bool operator<(const ResponseKey & other) const {
        if (task_id != other.task_id) {
            return task_id < other.task_id;
        }
        if (model_id != other.model_id) {
            return model_id < other.model_id;
        }
        return arm < other.arm;
    }
};

ResponseKey response_key(const ResponseRecord & response) {
    ResponseKey key;
    key.task_id = response.task_id;
    key.model_id = response.model_id;
    key.arm = static_cast<int>(response.arm);
    return key;
}

void add_pair_observation(nextgen_eval::EvalRequest & request,
                          const TaskSpec & task,
                          const std::string & suite_id,
                          const std::string & model_id,
                          Arm arm,
                          bool correct) {
    nextgen_eval::PairedObservation obs;
    obs.task_id = suite_id;
    obs.model_id = model_id;
    obs.feature_id = "grader_pass";
    obs.item_id = task.id;
    obs.arm = arm == Arm::Control ? nextgen_eval::Arm::Control
                                 : nextgen_eval::Arm::Treatment;
    obs.kind = nextgen_eval::OutcomeKind::Binary;
    obs.correct = correct;
    obs.item_sha256 = task_spec_sha256(task);
    request.observations.push_back(std::move(obs));
}

RunStatus map_eval_status(nextgen_eval::EvalStatus status) {
    switch (status) {
        case nextgen_eval::EvalStatus::Ok: return RunStatus::Ok;
        case nextgen_eval::EvalStatus::NoData: return RunStatus::NoData;
        case nextgen_eval::EvalStatus::Rejected: return RunStatus::Rejected;
    }
    return RunStatus::NoData;
}

std::string prereg_digest(const RunOptions & options,
                          const std::string & manifest_seal,
                          const std::string & model_id) {
    std::string body = "r178-prereg-v1\n";
    body += "protocol=" + options.protocol_id + "\n";
    body += "manifest=" + manifest_seal + "\n";
    body += "model=" + model_id + "\n";
    body += "alpha=" + json_number(options.alpha) + "\n";
    body += "margin=" + json_number(options.equivalence_margin) + "\n";
    body += "min_pairs=" + json_uint(options.min_pairs) + "\n";
    body += "target_power=" + json_number(options.target_power) + "\n";
    body += "resamples=" + json_uint(options.bootstrap_resamples) + "\n";
    body += "seed=" + json_uint(options.bootstrap_seed) + "\n";
    body += "planned_p01=" + json_number(options.planned_p01) + "\n";
    body += "planned_p10=" + json_number(options.planned_p10) + "\n";
    return sha256_hex(body);
}

void build_paired_analyses(const TaskSource & tasks,
                          const std::vector<TaskOutcome> & outcomes,
                          const RunOptions & options,
                          const std::string & producer_id,
                          const std::string & judge_id,
                          const std::string & manifest_id,
                          std::vector<PairedSummary> & paired,
                          std::vector<std::string> & rejected) {
    std::set<std::string> models;
    for (const auto & outcome : outcomes) {
        models.insert(outcome.model_id);
    }

    std::map<std::string, const TaskSpec *> task_by_id;
    for (const auto & task : tasks.tasks) {
        if (task.split == "heldout") {
            task_by_id[task.id] = &task;
        }
    }
    if (task_by_id.empty()) {
        PairedSummary summary;
        summary.status = RunStatus::NoData;
        summary.status_token = "NODATA:no-heldout-tasks";
        summary.nodata.push_back(summary.status_token);
        paired.push_back(std::move(summary));
        return;
    }

    for (const auto & model_id : models) {
        PairedSummary summary;
        summary.model_id = model_id;
        summary.manifest_id = manifest_id + ":" + model_id;
        const std::string observation_task_id =
            tasks.suite_id.empty() ? std::string("r178-suite") : tasks.suite_id;

        nextgen_eval::EvalRequest request;
        request.prereg.protocol_id = options.protocol_id;
        request.prereg.prereg_sha256 = prereg_digest(options, tasks.manifest_sha256, model_id);
        request.prereg.primary_metric = "grader_pass_binary_accuracy";
        request.prereg.alpha = options.alpha;
        request.prereg.equivalence_margin = options.equivalence_margin;
        request.prereg.min_pairs = options.min_pairs;
        request.prereg.target_power = options.target_power;
        request.prereg.bootstrap_resamples = options.bootstrap_resamples;
        request.prereg.bootstrap_seed = options.bootstrap_seed;
        request.prereg.planned_p01 = options.planned_p01;
        request.prereg.planned_p10 = options.planned_p10;
        request.prereg.planned_continuous_delta = options.planned_continuous_delta;
        request.prereg.planned_continuous_sd = options.planned_continuous_sd;
        request.separation.producer_id = producer_id;
        request.separation.judge_id = judge_id;

        request.manifest.manifest_id = summary.manifest_id;
        for (const auto & kv : task_by_id) {
            nextgen_eval::ManifestEntry entry;
            entry.item_id = kv.first;
            entry.split = "heldout";
            entry.contaminated = false;
            entry.item_sha256 = task_spec_sha256(*kv.second);
            request.manifest.entries.push_back(std::move(entry));
        }
        request.manifest.manifest_sha256 =
            nextgen_eval::manifest_seal_sha256(request.manifest);

        bool has_control = false;
        bool has_treatment = false;
        for (const auto & outcome : outcomes) {
            if (outcome.model_id != model_id || !outcome.grade.defined) {
                continue;
            }
            auto it = task_by_id.find(outcome.task_id);
            if (it == task_by_id.end()) {
                continue;
            }
            if (outcome.arm == Arm::Control) {
                has_control = true;
            } else {
                has_treatment = true;
            }
            add_pair_observation(request, *it->second, observation_task_id, model_id,
                                 outcome.arm, outcome.grade.passed);
        }

        if (!has_control || !has_treatment) {
            summary.status = RunStatus::NoData;
            summary.status_token = "NODATA:missing-arm";
            summary.nodata.push_back(summary.status_token);
            paired.push_back(std::move(summary));
            continue;
        }

        const nextgen_eval::EvalReceipt receipt =
            nextgen_eval::evaluate_paired(request);
        summary.status = map_eval_status(receipt.status);
        summary.status_token = receipt.status_token;
        summary.nodata = receipt.nodata;
        summary.rejected = receipt.rejected;
        summary.nested_receipt_sha256 = receipt.receipt_sha256;
        if (!receipt.comparisons.empty()) {
            const nextgen_eval::ComparisonResult & c = receipt.comparisons.front();
            summary.control_count = c.control_count;
            summary.treatment_count = c.treatment_count;
            summary.paired_count = c.paired_count;
            summary.unpaired_control = c.unpaired_control;
            summary.unpaired_treatment = c.unpaired_treatment;
            summary.duplicate_count = c.duplicate_count;
            summary.n00 = c.n00;
            summary.n01 = c.n01;
            summary.n10 = c.n10;
            summary.n11 = c.n11;
            summary.control_success_rate = c.control_success_rate;
            summary.treatment_success_rate = c.treatment_success_rate;
            summary.risk_difference = c.mean_difference;
            summary.mcnemar_defined = c.mcnemar.defined;
            summary.mcnemar_p_two_sided = c.mcnemar.p_two_sided;
            summary.mcnemar_p_one_sided_greater = c.mcnemar.p_one_sided_greater;
            summary.bootstrap_defined = c.bootstrap_ci.defined;
            summary.bootstrap_point = c.bootstrap_ci.point;
            summary.bootstrap_lower = c.bootstrap_ci.lower;
            summary.bootstrap_upper = c.bootstrap_ci.upper;
            summary.bootstrap_seed = c.bootstrap_ci.seed;
            summary.bootstrap_resamples = c.bootstrap_ci.resamples;
            summary.control_wilson_defined = c.control_wilson.defined;
            summary.control_wilson_lower = c.control_wilson.lower;
            summary.control_wilson_upper = c.control_wilson.upper;
            summary.treatment_wilson_defined = c.treatment_wilson.defined;
            summary.treatment_wilson_lower = c.treatment_wilson.lower;
            summary.treatment_wilson_upper = c.treatment_wilson.upper;
        }
        for (const auto & token : receipt.rejected) {
            append_unique(rejected, token);
        }
        paired.push_back(std::move(summary));
    }
}

void accumulate_rate(ArmRate & rate, bool passed) {
    if (passed) {
        ++rate.passed;
    }
    ++rate.total;
    rate.rate = rate.total == 0u
                    ? 0.0
                    : static_cast<double>(rate.passed) / static_cast<double>(rate.total);
}

void accumulate_row(std::map<std::string, std::pair<ArmRate, ArmRate>> & rows,
                    const std::string & key, Arm arm, bool passed) {
    auto & slot = rows[key];
    if (arm == Arm::Control) {
        accumulate_rate(slot.first, passed);
    } else {
        accumulate_rate(slot.second, passed);
    }
}

std::vector<AggregateRow> rows_to_vector(
    const std::map<std::string, std::pair<ArmRate, ArmRate>> & rows) {
    std::vector<AggregateRow> out;
    out.reserve(rows.size());
    for (const auto & kv : rows) {
        AggregateRow row;
        row.key = kv.first;
        row.control = kv.second.first;
        row.treatment = kv.second.second;
        out.push_back(std::move(row));
    }
    return out;
}

} // namespace

RunReceipt run_evaluation(const TaskSource & tasks,
                          const std::vector<ResponseRecord> & responses,
                          const RunOptions & options) {
    RunReceipt r;
    r.schema_version = kSchemaVersion;
    r.execution_class = execution_class();
    r.scope_note = scope_note();
    r.suite_label = suite_label();
    r.protocol_id = options.protocol_id;
    r.suite_id = tasks.suite_id;
    r.manifest_id = options.manifest_id.empty() ? tasks.suite_id : options.manifest_id;
    if (r.manifest_id.empty()) {
        r.manifest_id = "r178-task-source";
    }
    r.manifest_sha256 = tasks.manifest_sha256;
    r.source_manifest_sha256 = tasks.source_manifest_sha256;
    r.task_count = tasks.tasks.size();
    for (const auto & task : tasks.tasks) {
        if (task.split == "heldout") {
            ++r.heldout_task_count;
        }
    }
    r.response_count = responses.size();
    r.alpha = options.alpha;
    r.equivalence_margin = options.equivalence_margin;
    r.min_pairs = options.min_pairs;
    r.bootstrap_resamples = options.bootstrap_resamples;
    r.bootstrap_seed = options.bootstrap_seed;

    auto finish = [&](RunStatus status, const std::string & token) -> RunReceipt {
        r.status = status;
        r.status_token = token;
        r.canonical_json = canonical_json_for(r);
        r.receipt_sha256 = sha256_hex(r.canonical_json);
        return r;
    };

    if (!tasks.ok()) {
        return finish(tasks.status, tasks.token);
    }
    if (tasks.tasks.empty()) {
        append_unique(r.nodata, "NODATA:empty-manifest");
        return finish(RunStatus::NoData, "NODATA:empty-manifest");
    }
    if (tasks.manifest_sha256.empty()) {
        append_unique(r.nodata, "NODATA:manifest-unsealed");
        return finish(RunStatus::NoData, "NODATA:manifest-unsealed");
    }
    if (task_source_seal(tasks.tasks) != tasks.manifest_sha256) {
        append_unique(r.rejected, "RED:manifest-tamper");
        return finish(RunStatus::Rejected, "RED:manifest-tamper");
    }
    if (!options.expected_manifest_sha256.empty() &&
        options.expected_manifest_sha256 != tasks.manifest_sha256) {
        append_unique(r.rejected, "RED:manifest-tamper");
        return finish(RunStatus::Rejected, "RED:manifest-tamper");
    }

    std::map<std::string, size_t> task_index;
    for (size_t i = 0; i < tasks.tasks.size(); ++i) {
        const TaskSpec & task = tasks.tasks[i];
        if (task.id.empty() || task.family.empty() || task.difficulty.empty() ||
            (task.split != "dev" && task.split != "test" && task.split != "heldout")) {
            append_unique(r.rejected, "RED:malformed-task");
            return finish(RunStatus::Rejected, "RED:malformed-task");
        }
        if (!task_index.emplace(task.id, i).second) {
            append_unique(r.rejected, "RED:duplicate-task");
            return finish(RunStatus::Rejected, "RED:duplicate-task");
        }
    }

    if (!(options.alpha > 0.0 && options.alpha < 1.0) ||
        !(options.target_power > 0.0 && options.target_power < 1.0) ||
        options.equivalence_margin < 0.0 || options.min_pairs == 0u ||
        options.bootstrap_resamples == 0u ||
        !std::isfinite(options.planned_p01) || !std::isfinite(options.planned_p10) ||
        options.planned_p01 < 0.0 || options.planned_p10 < 0.0 ||
        options.planned_p01 > 1.0 || options.planned_p10 > 1.0 ||
        options.planned_p01 + options.planned_p10 > 1.0) {
        append_unique(r.rejected, "RED:invalid-options");
        return finish(RunStatus::Rejected, "RED:invalid-options");
    }

    if (responses.empty()) {
        append_unique(r.nodata, "NODATA:no-responses");
        return finish(RunStatus::NoData, "NODATA:no-responses");
    }
    if (responses.size() > kMaxResponses) {
        append_unique(r.rejected, "RED:too-many-responses");
        return finish(RunStatus::Rejected, "RED:too-many-responses");
    }

    std::vector<const ResponseRecord *> ordered;
    ordered.reserve(responses.size());
    for (const auto & response : responses) {
        ordered.push_back(&response);
    }
    std::stable_sort(ordered.begin(), ordered.end(),
                     [](const ResponseRecord * a, const ResponseRecord * b) {
                         return response_key(*a) < response_key(*b);
                     });

    std::string producer_id = options.producer_id;
    std::string judge_id = options.judge_id;
    bool mixed_producer = false;
    bool mixed_judge = false;
    for (const ResponseRecord * response : ordered) {
        if (!response->producer_id.empty()) {
            if (producer_id.empty()) {
                producer_id = response->producer_id;
            } else if (producer_id != response->producer_id) {
                mixed_producer = true;
            }
        }
        if (!response->judge_id.empty()) {
            if (judge_id.empty()) {
                judge_id = response->judge_id;
            } else if (judge_id != response->judge_id) {
                mixed_judge = true;
            }
        }
    }
    if (mixed_producer) {
        append_unique(r.rejected, "RED:mixed-producer");
        return finish(RunStatus::Rejected, "RED:mixed-producer");
    }
    if (mixed_judge) {
        append_unique(r.rejected, "RED:mixed-judge");
        return finish(RunStatus::Rejected, "RED:mixed-judge");
    }
    if (producer_id.empty() || judge_id.empty()) {
        append_unique(r.nodata, "NODATA:missing-producer-judge");
        return finish(RunStatus::NoData, "NODATA:missing-producer-judge");
    }
    if (producer_id == judge_id) {
        append_unique(r.rejected, "RED:producer-equals-judge");
        return finish(RunStatus::Rejected, "RED:producer-equals-judge");
    }
    r.producer_id = producer_id;
    r.judge_id = judge_id;

    std::set<ResponseKey> seen;
    std::map<std::string, std::vector<const ResponseRecord *>> by_task;
    const std::set<std::string> excluded(tasks.excluded_task_ids.begin(),
                                         tasks.excluded_task_ids.end());
    for (const ResponseRecord * response : ordered) {
        if (response->task_id.empty() || response->model_id.empty() ||
            (response->arm != Arm::Control && response->arm != Arm::Treatment)) {
            append_unique(r.rejected, "RED:malformed-response");
            continue;
        }
        if (response->response.size() > kMaxResponseBytes) {
            append_unique(r.rejected, "RED:response-too-large");
            continue;
        }
        if (!response->response_sha256.empty() &&
            response->response_sha256 != sha256_hex(response->response)) {
            append_unique(r.rejected, "RED:response-digest-mismatch");
            continue;
        }
        auto it = task_index.find(response->task_id);
        if (it == task_index.end()) {
            if (excluded.count(response->task_id) != 0u) {
                append_unique(r.rejected, "RED:heldout-leakage");
            } else {
                append_unique(r.rejected, "RED:unknown-task");
            }
            continue;
        }
        if (tasks.tasks[it->second].split != "heldout") {
            append_unique(r.rejected, "RED:heldout-leakage");
            continue;
        }
        if (!seen.insert(response_key(*response)).second) {
            append_unique(r.rejected, "RED:duplicate-response");
            continue;
        }
        by_task[response->task_id].push_back(response);
    }
    if (!r.rejected.empty()) {
        return finish(RunStatus::Rejected, r.rejected.front());
    }

    for (const auto & task : tasks.tasks) {
        auto bucket = by_task.find(task.id);
        if (bucket == by_task.end() || bucket->second.empty()) {
            append_unique(r.nodata, "NODATA:missing-response:" + task.id);
            continue;
        }
        for (const ResponseRecord * response : bucket->second) {
            TaskOutcome outcome;
            outcome.task_id = task.id;
            outcome.model_id = response->model_id;
            outcome.arm = response->arm;
            outcome.family = task.family;
            outcome.difficulty = task.difficulty;
            outcome.split = task.split;
            outcome.task_control = task.control_task;
            outcome.response_sha256 = sha256_hex(response->response);
            outcome.grade = grade_response(task, response->response);
            if (outcome.grade.defined) {
                ++r.graded_count;
            } else {
                ++r.ungraded_count;
                if (has_prefix(outcome.grade.token, "NODATA:")) {
                    append_unique(r.nodata, outcome.grade.token);
                } else if (has_prefix(outcome.grade.token, "RED:")) {
                    append_unique(r.rejected, outcome.grade.token);
                }
            }
            r.outcomes.push_back(std::move(outcome));
        }
    }
    if (!r.rejected.empty()) {
        return finish(RunStatus::Rejected, r.rejected.front());
    }

    if (options.require_complete_coverage) {
        std::map<std::pair<std::string, int>, std::set<std::string>> covered;
        for (const ResponseRecord * response : ordered) {
            covered[{response->model_id, static_cast<int>(response->arm)}]
                .insert(response->task_id);
        }
        for (const auto & cell : covered) {
            if (cell.second.size() < tasks.tasks.size()) {
                append_unique(r.nodata, "NODATA:incomplete-coverage");
            }
        }
    }

    std::map<std::string, std::pair<ArmRate, ArmRate>> family_rows;
    std::map<std::string, std::pair<ArmRate, ArmRate>> difficulty_rows;
    std::map<std::string, std::pair<ArmRate, ArmRate>> model_rows;
    for (const auto & outcome : r.outcomes) {
        if (!outcome.grade.defined) {
            continue;
        }
        if (outcome.arm == Arm::Control) {
            accumulate_rate(r.overall_control, outcome.grade.passed);
        } else {
            accumulate_rate(r.overall_treatment, outcome.grade.passed);
        }
        accumulate_row(family_rows, outcome.family, outcome.arm, outcome.grade.passed);
        accumulate_row(difficulty_rows, outcome.difficulty, outcome.arm,
                       outcome.grade.passed);
        accumulate_row(model_rows, outcome.model_id, outcome.arm, outcome.grade.passed);
    }
    r.by_family = rows_to_vector(family_rows);
    r.by_difficulty = rows_to_vector(difficulty_rows);
    r.by_model = rows_to_vector(model_rows);

    if (options.run_paired_stats) {
        build_paired_analyses(tasks, r.outcomes, options, producer_id, judge_id,
                              r.manifest_id, r.paired, r.rejected);
    }

    r.dataset_sha256 = dataset_digest(r.outcomes);

    if (!r.rejected.empty()) {
        return finish(RunStatus::Rejected, r.rejected.front());
    }
    if (!r.nodata.empty()) {
        return finish(RunStatus::NoData, r.nodata.front());
    }
    return finish(RunStatus::Ok, "OBSERVED");
}

} // namespace eval_runner
} // namespace cyber_llama
