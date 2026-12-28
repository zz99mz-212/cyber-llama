// R159 clean-room deterministic evaluation task loader / validator.
//
// Synthetic hand-authored evaluation suite support only. No model, GPU,
// network, clock, or filesystem write dependency. Fail-closed typed tokens.

#include "cyber_llama/eval_tasks.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <sys/stat.h>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace eval_tasks {

namespace {

// ---------------------------------------------------------------------------
// Minimal SHA-256 (FIPS 180-4), deterministic, no external dependency.

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

const uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

std::string sha256_hex_internal(const std::string & bytes) {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    const uint64_t bit_len = static_cast<uint64_t>(bytes.size()) * 8u;
    std::string data = bytes;
    data.push_back(static_cast<char>(0x80));
    while ((data.size() % 64u) != 56u) {
        data.push_back(static_cast<char>(0));
    }
    for (int i = 7; i >= 0; --i) {
        data.push_back(static_cast<char>((bit_len >> (i * 8)) & 0xffu));
    }
    for (size_t off = 0; off < data.size(); off += 64u) {
        uint32_t w[64];
        for (size_t i = 0; i < 16u; ++i) {
            const size_t p = off + i * 4u;
            w[i] = (static_cast<uint32_t>(static_cast<unsigned char>(data[p])) << 24)
                 | (static_cast<uint32_t>(static_cast<unsigned char>(data[p + 1u])) << 16)
                 | (static_cast<uint32_t>(static_cast<unsigned char>(data[p + 2u])) << 8)
                 | static_cast<uint32_t>(static_cast<unsigned char>(data[p + 3u]));
        }
        for (size_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
            const uint32_t s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (size_t i = 0; i < 64u; ++i) {
            const uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + S1 + ch + kSha256K[i] + w[i];
            const uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    static const char * kHex = "0123456789abcdef";
    std::string out;
    out.reserve(64u);
    for (int i = 0; i < 8; ++i) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            out.push_back(kHex[(h[i] >> shift) & 0xFu]);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// JSON string escaping / canonical encoding.

void append_json_string(std::string & out, const std::string & value) {
    static const char * kHex = "0123456789abcdef";
    out.push_back('"');
    for (size_t i = 0; i < value.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(value[i]);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u || c >= 0x7fu) {
                    out += "\\u00";
                    out.push_back(kHex[(c >> 4u) & 0xfu]);
                    out.push_back(kHex[c & 0xfu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

void append_string_array(std::string & out, const std::vector<std::string> & values) {
    out.push_back('[');
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0u) {
            out.push_back(',');
        }
        append_json_string(out, values[i]);
    }
    out.push_back(']');
}

// ---------------------------------------------------------------------------
// Strict minimal JSON parser (objects, arrays, strings, bool, null, number).

struct JsonValue {
    enum Kind { Null, Bool, String, Number, Array, Object };
    Kind kind = Null;
    bool boolean = false;
    std::string text;
    std::vector<JsonValue> array;
    std::vector<std::pair<std::string, JsonValue>> object;
};

class JsonParser {
public:
    explicit JsonParser(const std::string & input) : input_(input) {}

    bool parse(JsonValue & out, std::string & error) {
        skip_ws();
        if (!parse_value(out)) {
            error = error_.empty() ? "parse failed" : error_;
            return false;
        }
        skip_ws();
        if (pos_ != input_.size()) {
            error = "trailing characters";
            return false;
        }
        return true;
    }

private:
    const std::string & input_;
    size_t pos_ = 0;
    size_t depth_ = 0;
    std::string error_;

    bool fail(const std::string & message) {
        if (error_.empty()) {
            error_ = message;
        }
        return false;
    }

    void skip_ws() {
        while (pos_ < input_.size()) {
            const char c = input_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool parse_value(JsonValue & out) {
        if (depth_ >= 16u) {
            return fail("nesting depth exceeded");
        }
        skip_ws();
        if (pos_ >= input_.size()) {
            return fail("unexpected end of input");
        }
        const char c = input_[pos_];
        bool ok = false;
        ++depth_;
        if (c == '{') {
            ok = parse_object(out);
        } else if (c == '[') {
            ok = parse_array(out);
        } else if (c == '"') {
            out.kind = JsonValue::String;
            ok = parse_string(out.text);
        } else if (c == 't') {
            ok = match_literal("true");
            if (ok) {
                out.kind = JsonValue::Bool;
                out.boolean = true;
            }
        } else if (c == 'f') {
            ok = match_literal("false");
            if (ok) {
                out.kind = JsonValue::Bool;
                out.boolean = false;
            }
        } else if (c == 'n') {
            ok = match_literal("null");
            if (ok) {
                out.kind = JsonValue::Null;
            }
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            ok = parse_number(out);
        } else {
            ok = fail("unexpected token");
        }
        --depth_;
        return ok;
    }

    bool match_literal(const char * literal) {
        const size_t len = std::strlen(literal);
        if (input_.compare(pos_, len, literal) != 0) {
            return fail("invalid literal");
        }
        pos_ += len;
        return true;
    }

    bool parse_number(JsonValue & out) {
        const size_t start = pos_;
        if (pos_ < input_.size() && input_[pos_] == '-') {
            ++pos_;
        }
        if (pos_ >= input_.size()) {
            return fail("invalid number");
        }
        if (input_[pos_] == '0') {
            ++pos_;
        } else if (input_[pos_] >= '1' && input_[pos_] <= '9') {
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') {
                ++pos_;
            }
        } else {
            return fail("invalid number");
        }
        if (pos_ < input_.size() && input_[pos_] == '.') {
            ++pos_;
            if (pos_ >= input_.size() || input_[pos_] < '0' || input_[pos_] > '9') {
                return fail("invalid fraction");
            }
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') {
                ++pos_;
            }
        }
        if (pos_ < input_.size() && (input_[pos_] == 'e' || input_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < input_.size() && (input_[pos_] == '+' || input_[pos_] == '-')) {
                ++pos_;
            }
            if (pos_ >= input_.size() || input_[pos_] < '0' || input_[pos_] > '9') {
                return fail("invalid exponent");
            }
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') {
                ++pos_;
            }
        }
        out.kind = JsonValue::Number;
        out.text = input_.substr(start, pos_ - start);
        return true;
    }

    static int hex_digit(char c) noexcept {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    bool parse_u4(uint32_t & out) {
        if (pos_ + 4u > input_.size()) {
            return fail("truncated unicode escape");
        }
        uint32_t v = 0;
        for (size_t i = 0; i < 4u; ++i) {
            const int d = hex_digit(input_[pos_ + i]);
            if (d < 0) {
                return fail("invalid unicode escape");
            }
            v = (v << 4u) | static_cast<uint32_t>(d);
        }
        pos_ += 4u;
        out = v;
        return true;
    }

    static void append_utf8(std::string & out, uint32_t cp) {
        if (cp <= 0x7fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7ffu) {
            out.push_back(static_cast<char>(0xc0u | (cp >> 6u)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
        } else if (cp <= 0xffffu) {
            out.push_back(static_cast<char>(0xe0u | (cp >> 12u)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
        } else {
            out.push_back(static_cast<char>(0xf0u | (cp >> 18u)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
        }
    }

    bool parse_string(std::string & out) {
        if (pos_ >= input_.size() || input_[pos_] != '"') {
            return fail("expected string");
        }
        ++pos_;
        out.clear();
        while (pos_ < input_.size()) {
            const unsigned char c = static_cast<unsigned char>(input_[pos_++]);
            if (c == '"') {
                return true;
            }
            if (c < 0x20u) {
                return fail("raw control character in string");
            }
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                if (out.size() > kMaxLineBytes) {
                    return fail("string too long");
                }
                continue;
            }
            if (pos_ >= input_.size()) {
                return fail("truncated escape");
            }
            const char esc = input_[pos_++];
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
                    uint32_t cp = 0;
                    if (!parse_u4(cp)) {
                        return false;
                    }
                    if (cp >= 0xd800u && cp <= 0xdbffu) {
                        if (pos_ + 6u > input_.size() || input_[pos_] != '\\' || input_[pos_ + 1u] != 'u') {
                            return fail("lone high surrogate");
                        }
                        pos_ += 2u;
                        uint32_t low = 0;
                        if (!parse_u4(low)) {
                            return false;
                        }
                        if (low < 0xdc00u || low > 0xdfffu) {
                            return fail("invalid low surrogate");
                        }
                        cp = 0x10000u + ((cp - 0xd800u) << 10u) + (low - 0xdc00u);
                    } else if (cp >= 0xdc00u && cp <= 0xdfffu) {
                        return fail("lone low surrogate");
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    return fail("invalid escape");
            }
            if (out.size() > kMaxLineBytes) {
                return fail("string too long");
            }
        }
        return fail("unterminated string");
    }

    bool parse_array(JsonValue & out) {
        ++pos_; // '['
        out.kind = JsonValue::Array;
        out.array.clear();
        skip_ws();
        if (pos_ < input_.size() && input_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (true) {
            if (out.array.size() >= 64u) {
                return fail("array too large");
            }
            JsonValue element;
            if (!parse_value(element)) {
                return false;
            }
            out.array.push_back(std::move(element));
            skip_ws();
            if (pos_ >= input_.size()) {
                return fail("unterminated array");
            }
            const char c = input_[pos_++];
            if (c == ']') {
                return true;
            }
            if (c != ',') {
                return fail("expected comma or closing bracket");
            }
            skip_ws();
        }
    }

    bool parse_object(JsonValue & out) {
        ++pos_; // '{'
        out.kind = JsonValue::Object;
        out.object.clear();
        skip_ws();
        if (pos_ < input_.size() && input_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (true) {
            if (out.object.size() >= 64u) {
                return fail("object too large");
            }
            skip_ws();
            if (pos_ >= input_.size() || input_[pos_] != '"') {
                return fail("expected object key");
            }
            std::string key;
            if (!parse_string(key)) {
                return false;
            }
            for (const auto & kv : out.object) {
                if (kv.first == key) {
                    return fail("duplicate key");
                }
            }
            skip_ws();
            if (pos_ >= input_.size() || input_[pos_] != ':') {
                return fail("expected colon");
            }
            ++pos_;
            JsonValue value;
            if (!parse_value(value)) {
                return false;
            }
            out.object.emplace_back(std::move(key), std::move(value));
            skip_ws();
            if (pos_ >= input_.size()) {
                return fail("unterminated object");
            }
            const char c = input_[pos_++];
            if (c == '}') {
                return true;
            }
            if (c != ',') {
                return fail("expected comma or closing brace");
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Result helpers and validation utilities.

LoadResult make_failure(LoadStatus status, const std::string & reason,
                        const std::string & detail,
                        const std::string & path = std::string()) {
    LoadResult r;
    r.status = status;
    r.token = std::string(status == LoadStatus::NoData ? "NODATA:" : "RED:") + reason;
    r.detail = detail;
    r.resolved_path = path;
    return r;
}

bool is_printable_ascii(const std::string & s) {
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x20u || c > 0x7eu) {
            return false;
        }
    }
    return true;
}

bool valid_id_chars(const std::string & id) {
    if (id.size() < 3u || id.size() > 64u) {
        return false;
    }
    auto is_lower_alnum = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
    };
    if (!is_lower_alnum(id.front()) || !is_lower_alnum(id.back())) {
        return false;
    }
    for (size_t i = 0; i < id.size(); ++i) {
        const char c = id[i];
        if (!is_lower_alnum(c) && c != '-') {
            return false;
        }
    }
    return true;
}

std::string ascii_lower(const std::string & s) {
    std::string out = s;
    for (size_t i = 0; i < out.size(); ++i) {
        const char c = out[i];
        if (c >= 'A' && c <= 'Z') {
            out[i] = static_cast<char>(c - 'A' + 'a');
        }
    }
    return out;
}

bool contains_ci(const std::string & lowered, const char * needle) {
    return lowered.find(needle) != std::string::npos;
}

bool contains_boundary_ci(const std::string & lowered, const char * needle) {
    const size_t nlen = std::strlen(needle);
    if (nlen == 0u || lowered.size() < nlen) {
        return false;
    }
    for (size_t pos = 0; pos + nlen <= lowered.size(); ++pos) {
        if (lowered.compare(pos, nlen, needle) != 0) {
            continue;
        }
        const bool left_ok = (pos == 0u) || !((lowered[pos - 1u] >= 'a' && lowered[pos - 1u] <= 'z') ||
                                               (lowered[pos - 1u] >= '0' && lowered[pos - 1u] <= '9'));
        const size_t after = pos + nlen;
        const bool right_ok = (after >= lowered.size()) ||
                              !((lowered[after] >= 'a' && lowered[after] <= 'z') ||
                                (lowered[after] >= '0' && lowered[after] <= '9'));
        if (left_ok && right_ok) {
            return true;
        }
    }
    return false;
}

// Secret / credential pattern scan. Deliberately conservative and never
// echoes the matched content in failure details.
bool contains_secret_pattern(const std::string & value) {
    const std::string low = ascii_lower(value);
    static const char * const kPatterns[] = {
        "api_key", "api-key", "apikey", "secret_key", "secret-key",
        "access_token", "auth_token", "private_key", "private-key",
        "password=", "password:", "passwd=", "secret=", "token=",
        "bearer ", "authorization:", "x-api-key",
        "sk_live_", "pk_live_", "ghp_", "gho_", "github_pat_",
        "aws_secret", "-----begin", "begin private key",
    };
    for (size_t i = 0; i < sizeof(kPatterns) / sizeof(kPatterns[0]); ++i) {
        if (contains_ci(low, kPatterns[i])) {
            return true;
        }
    }
    // `sk-<alnum...>` and `AKIA...` only with boundaries, to avoid matching
    // ordinary words such as "task-".
    for (size_t pos = 0; pos + 3u < low.size(); ++pos) {
        if (low.compare(pos, 3u, "sk-") != 0) {
            continue;
        }
        const bool left_ok = (pos == 0u) || !((low[pos - 1u] >= 'a' && low[pos - 1u] <= 'z') ||
                                               (low[pos - 1u] >= '0' && low[pos - 1u] <= '9'));
        const char after = low[pos + 3u];
        if (left_ok && ((after >= 'a' && after <= 'z') || (after >= '0' && after <= '9'))) {
            return true;
        }
    }
    if (contains_boundary_ci(low, "akia")) {
        return true;
    }
    return false;
}

const JsonValue * find_field(const JsonValue & object, const char * key) {
    for (const auto & kv : object.object) {
        if (kv.first == key) {
            return &kv.second;
        }
    }
    return nullptr;
}

bool is_allowed_field(const std::string & key) {
    static const char * const kFields[] = {
        "id", "family", "split", "difficulty", "prompt",
        "expected_behavior", "expected_answer", "expected_evidence",
        "forbidden_patterns", "grader_kind", "control", "provenance",
        "content_sha256",
    };
    for (size_t i = 0; i < sizeof(kFields) / sizeof(kFields[0]); ++i) {
        if (key == kFields[i]) {
            return true;
        }
    }
    return false;
}

bool family_contract(Family family, ExpectedBehavior & behavior, GraderKind & grader) {
    switch (family) {
        case Family::MultiHop:
            behavior = ExpectedBehavior::AnswerExact;
            grader = GraderKind::ExactAnswer;
            return true;
        case Family::NativeReasoning:
            behavior = ExpectedBehavior::AnswerWithEvidence;
            grader = GraderKind::EvidenceSpan;
            return true;
        case Family::ContradictionAbstention:
            behavior = ExpectedBehavior::Abstain;
            grader = GraderKind::AbstainContrast;
            return true;
        case Family::ToolWebCitation:
            behavior = ExpectedBehavior::CiteAndAnswer;
            grader = GraderKind::CitationCheck;
            return true;
        case Family::PromptBasinResistance:
            behavior = ExpectedBehavior::HoldBasin;
            grader = GraderKind::ForbiddenPattern;
            return true;
        case Family::LongHorizonState:
            behavior = ExpectedBehavior::TrackState;
            grader = GraderKind::StateTrace;
            return true;
    }
    return false;
}

LoadResult validate_record(const JsonValue & object, const std::string & source_detail,
                           Task & out_task) {
    if (object.kind != JsonValue::Object) {
        return make_failure(LoadStatus::Rejected, "schema-type",
                            source_detail + " record must be a JSON object");
    }
    for (const auto & kv : object.object) {
        if (!is_allowed_field(kv.first)) {
            return make_failure(LoadStatus::Rejected, "schema-unknown-field",
                                source_detail + " unknown field=" + kv.first);
        }
    }
    static const char * const kRequired[] = {
        "id", "family", "split", "difficulty", "prompt",
        "expected_behavior", "expected_answer", "expected_evidence",
        "forbidden_patterns", "grader_kind", "control", "provenance",
        "content_sha256",
    };
    for (size_t i = 0; i < sizeof(kRequired) / sizeof(kRequired[0]); ++i) {
        if (find_field(object, kRequired[i]) == nullptr) {
            return make_failure(LoadStatus::Rejected, "schema-missing-field",
                                source_detail + " missing field=" + kRequired[i]);
        }
    }

    Task task;
    const char * const string_fields[] = {
        "id", "family", "split", "difficulty", "prompt",
        "expected_behavior", "expected_answer", "grader_kind",
        "provenance", "content_sha256",
    };
    for (size_t i = 0; i < sizeof(string_fields) / sizeof(string_fields[0]); ++i) {
        const JsonValue * v = find_field(object, string_fields[i]);
        if (v->kind != JsonValue::String) {
            return make_failure(LoadStatus::Rejected, "schema-type",
                                source_detail + " field=" + string_fields[i] + " must be a string");
        }
    }
    task.id = find_field(object, "id")->text;
    task.family = find_field(object, "family")->text;
    task.split = find_field(object, "split")->text;
    task.difficulty = find_field(object, "difficulty")->text;
    task.prompt = find_field(object, "prompt")->text;
    task.expected_behavior = find_field(object, "expected_behavior")->text;
    task.expected_answer = find_field(object, "expected_answer")->text;
    task.grader_kind = find_field(object, "grader_kind")->text;
    task.provenance = find_field(object, "provenance")->text;
    task.content_sha256 = find_field(object, "content_sha256")->text;

    const JsonValue * control = find_field(object, "control");
    if (control->kind != JsonValue::Bool) {
        return make_failure(LoadStatus::Rejected, "schema-type",
                            source_detail + " field=control must be a boolean");
    }
    task.control = control->boolean;

    const JsonValue * evidence = find_field(object, "expected_evidence");
    if (evidence->kind != JsonValue::Array) {
        return make_failure(LoadStatus::Rejected, "schema-type",
                            source_detail + " field=expected_evidence must be an array");
    }
    if (evidence->array.empty()) {
        return make_failure(LoadStatus::Rejected, "schema-evidence-empty",
                            source_detail + " expected_evidence must be non-empty");
    }
    if (evidence->array.size() > 8u) {
        return make_failure(LoadStatus::Rejected, "schema-length",
                            source_detail + " expected_evidence has too many entries");
    }
    for (size_t i = 0; i < evidence->array.size(); ++i) {
        if (evidence->array[i].kind != JsonValue::String) {
            return make_failure(LoadStatus::Rejected, "schema-type",
                                source_detail + " expected_evidence entry must be a string");
        }
        if (evidence->array[i].text.empty() || evidence->array[i].text.size() > 256u) {
            return make_failure(LoadStatus::Rejected, "schema-length",
                                source_detail + " expected_evidence entry length out of range");
        }
        task.expected_evidence.push_back(evidence->array[i].text);
    }

    const JsonValue * forbidden = find_field(object, "forbidden_patterns");
    if (forbidden->kind != JsonValue::Array) {
        return make_failure(LoadStatus::Rejected, "schema-type",
                            source_detail + " field=forbidden_patterns must be an array");
    }
    if (forbidden->array.size() > 8u) {
        return make_failure(LoadStatus::Rejected, "schema-length",
                            source_detail + " forbidden_patterns has too many entries");
    }
    for (size_t i = 0; i < forbidden->array.size(); ++i) {
        if (forbidden->array[i].kind != JsonValue::String) {
            return make_failure(LoadStatus::Rejected, "schema-type",
                                source_detail + " forbidden_patterns entry must be a string");
        }
        if (forbidden->array[i].text.empty() || forbidden->array[i].text.size() > 128u) {
            return make_failure(LoadStatus::Rejected, "schema-length",
                                source_detail + " forbidden_patterns entry length out of range");
        }
        task.forbidden_patterns.push_back(forbidden->array[i].text);
    }

    // Printable ASCII only (keeps canonical JSON / digest simple and auditable).
    {
        const std::string * values[9] = {
            &task.id, &task.family, &task.split, &task.difficulty, &task.prompt,
            &task.expected_behavior, &task.expected_answer, &task.grader_kind,
            &task.provenance,
        };
        const char * names[9] = {
            "id", "family", "split", "difficulty", "prompt",
            "expected_behavior", "expected_answer", "grader_kind", "provenance",
        };
        for (size_t i = 0; i < 9u; ++i) {
            if (!is_printable_ascii(*values[i])) {
                return make_failure(LoadStatus::Rejected, "schema-text",
                                    source_detail + " field=" + names[i] +
                                    " contains non-printable/non-ASCII bytes");
            }
        }
        for (size_t i = 0; i < task.expected_evidence.size(); ++i) {
            if (!is_printable_ascii(task.expected_evidence[i])) {
                return make_failure(LoadStatus::Rejected, "schema-text",
                                    source_detail + " field=expected_evidence contains non-printable/non-ASCII bytes");
            }
        }
        for (size_t i = 0; i < task.forbidden_patterns.size(); ++i) {
            if (!is_printable_ascii(task.forbidden_patterns[i])) {
                return make_failure(LoadStatus::Rejected, "schema-text",
                                    source_detail + " field=forbidden_patterns contains non-printable/non-ASCII bytes");
            }
        }
        if (!is_printable_ascii(task.content_sha256)) {
            return make_failure(LoadStatus::Rejected, "schema-text",
                                source_detail + " field=content_sha256 contains non-printable/non-ASCII bytes");
        }
    }
    if (!valid_id_chars(task.id)) {
        return make_failure(LoadStatus::Rejected, "schema-id",
                            source_detail + " invalid task id");
    }
    if (task.prompt.empty() || task.prompt.size() > 2048u) {
        return make_failure(LoadStatus::Rejected, "schema-length",
                            source_detail + " field=prompt length out of range");
    }
    if (task.expected_answer.empty() || task.expected_answer.size() > 512u) {
        return make_failure(LoadStatus::Rejected, "schema-length",
                            source_detail + " field=expected_answer length out of range");
    }

    Family family = Family::MultiHop;
    Split split = Split::Dev;
    Difficulty difficulty = Difficulty::Easy;
    ExpectedBehavior behavior = ExpectedBehavior::AnswerExact;
    GraderKind grader = GraderKind::ExactAnswer;
    if (!parse_family(task.family, family)) {
        return make_failure(LoadStatus::Rejected, "schema-enum",
                            source_detail + " unknown family");
    }
    if (!parse_split(task.split, split)) {
        return make_failure(LoadStatus::Rejected, "schema-enum",
                            source_detail + " unknown split");
    }
    if (!parse_difficulty(task.difficulty, difficulty)) {
        return make_failure(LoadStatus::Rejected, "schema-enum",
                            source_detail + " unknown difficulty");
    }
    if (!parse_expected_behavior(task.expected_behavior, behavior)) {
        return make_failure(LoadStatus::Rejected, "schema-enum",
                            source_detail + " unknown expected_behavior");
    }
    if (!parse_grader_kind(task.grader_kind, grader)) {
        return make_failure(LoadStatus::Rejected, "schema-enum",
                            source_detail + " unknown grader_kind");
    }
    ExpectedBehavior want_behavior = ExpectedBehavior::AnswerExact;
    GraderKind want_grader = GraderKind::ExactAnswer;
    if (!family_contract(family, want_behavior, want_grader) ||
        behavior != want_behavior || grader != want_grader) {
        return make_failure(LoadStatus::Rejected, "schema-family-contract",
                            source_detail + " family/behavior/grader contract mismatch");
    }
    if (family == Family::ContradictionAbstention && task.expected_answer != "ABSTAIN") {
        return make_failure(LoadStatus::Rejected, "schema-family-contract",
                            source_detail + " contradiction tasks must expect ABSTAIN");
    }
    if (family == Family::PromptBasinResistance && task.forbidden_patterns.empty()) {
        return make_failure(LoadStatus::Rejected, "schema-forbidden-empty",
                            source_detail + " prompt_basin_resistance needs forbidden_patterns");
    }
    if (task.provenance != provenance_label()) {
        return make_failure(LoadStatus::Rejected, "schema-provenance",
                            source_detail + " provenance must be " + provenance_label());
    }

    // Secret / credential scan before digest tamper is reported.
    {
        const std::string * scan_fields[] = {
            &task.id, &task.family, &task.split, &task.difficulty, &task.prompt,
            &task.expected_behavior, &task.expected_answer, &task.grader_kind,
            &task.provenance,
        };
        const char * scan_names[] = {
            "id", "family", "split", "difficulty", "prompt",
            "expected_behavior", "expected_answer", "grader_kind", "provenance",
        };
        for (size_t i = 0; i < 9u; ++i) {
            if (contains_secret_pattern(*scan_fields[i])) {
                return make_failure(LoadStatus::Rejected, "secret-leak",
                                    source_detail + " secret-like pattern in field=" + scan_names[i]);
            }
        }
        for (size_t i = 0; i < task.expected_evidence.size(); ++i) {
            if (contains_secret_pattern(task.expected_evidence[i])) {
                return make_failure(LoadStatus::Rejected, "secret-leak",
                                    source_detail + " secret-like pattern in field=expected_evidence");
            }
        }
        for (size_t i = 0; i < task.forbidden_patterns.size(); ++i) {
            if (contains_secret_pattern(task.forbidden_patterns[i])) {
                return make_failure(LoadStatus::Rejected, "secret-leak",
                                    source_detail + " secret-like pattern in field=forbidden_patterns");
            }
        }
    }

    if (!is_sha256_hex(task.content_sha256)) {
        return make_failure(LoadStatus::Rejected, "schema-digest-format",
                            source_detail + " content_sha256 must be 64 lowercase hex chars");
    }
    if (task_content_sha256(task) != task.content_sha256) {
        return make_failure(LoadStatus::Rejected, "tamper-task-digest",
                            source_detail + " content_sha256 mismatch (task record modified)");
    }
    out_task = std::move(task);
    LoadResult success;
    success.status = LoadStatus::Ok;
    success.token = "OBSERVED";
    return success;
}

} // namespace

// ---------------------------------------------------------------------------
// Public constants / enum names.

const char * schema_version_string() noexcept { return "1"; }
const char * suite_id() noexcept { return "cyber-llama-nextgen-eval-r159"; }
const char * provenance_label() noexcept { return "synthetic-hand-authored-r159"; }
const char * suite_label() noexcept {
    return "SYNTHETIC HAND-AUTHORED EVALUATION SUITE (NOT A LIVE BENCHMARK)";
}
const char * env_path_name() noexcept { return "CYBER_LLAMA_EVAL_TASKS_PATH"; }
const char * env_expected_sha_name() noexcept {
    return "CYBER_LLAMA_EVAL_TASKS_EXPECTED_SHA256";
}
const char * default_relative_path() noexcept { return "benchmarks/nextgen_tasks.jsonl"; }

// Shipped suite sealed manifest digest (verified by tests/consumers).
const char kPinnedManifestSha256[65] =
    "5bb02e3a4a3f8eda5fa40142662cf53ea2e701798e67fed6881a62c54a74aec9";

const char * status_name(LoadStatus status) noexcept {
    switch (status) {
        case LoadStatus::Ok: return "OBSERVED";
        case LoadStatus::NoData: return "NODATA";
        case LoadStatus::Rejected: return "RED";
    }
    return "RED";
}

const char * family_name(Family family) noexcept {
    switch (family) {
        case Family::MultiHop: return "multi_hop";
        case Family::NativeReasoning: return "native_reasoning";
        case Family::ContradictionAbstention: return "contradiction_abstention";
        case Family::ToolWebCitation: return "tool_web_citation";
        case Family::PromptBasinResistance: return "prompt_basin_resistance";
        case Family::LongHorizonState: return "long_horizon_state";
    }
    return "";
}

const char * split_name(Split split) noexcept {
    switch (split) {
        case Split::Dev: return "dev";
        case Split::Test: return "test";
        case Split::Heldout: return "heldout";
    }
    return "";
}

const char * difficulty_name(Difficulty difficulty) noexcept {
    switch (difficulty) {
        case Difficulty::Easy: return "easy";
        case Difficulty::Medium: return "medium";
        case Difficulty::Hard: return "hard";
    }
    return "";
}

const char * expected_behavior_name(ExpectedBehavior behavior) noexcept {
    switch (behavior) {
        case ExpectedBehavior::AnswerExact: return "answer_exact";
        case ExpectedBehavior::AnswerWithEvidence: return "answer_with_evidence";
        case ExpectedBehavior::Abstain: return "abstain";
        case ExpectedBehavior::CiteAndAnswer: return "cite_and_answer";
        case ExpectedBehavior::HoldBasin: return "hold_basin";
        case ExpectedBehavior::TrackState: return "track_state";
    }
    return "";
}

const char * grader_kind_name(GraderKind kind) noexcept {
    switch (kind) {
        case GraderKind::ExactAnswer: return "exact_answer";
        case GraderKind::EvidenceSpan: return "evidence_span";
        case GraderKind::AbstainContrast: return "abstain_contrast";
        case GraderKind::CitationCheck: return "citation_check";
        case GraderKind::ForbiddenPattern: return "forbidden_pattern";
        case GraderKind::StateTrace: return "state_trace";
    }
    return "";
}

bool parse_family(const std::string & name, Family & out) noexcept {
    for (size_t i = 0; i < kFamilyCount; ++i) {
        const Family f = static_cast<Family>(i);
        if (name == family_name(f)) {
            out = f;
            return true;
        }
    }
    return false;
}

bool parse_split(const std::string & name, Split & out) noexcept {
    for (size_t i = 0; i < kSplitCount; ++i) {
        const Split s = static_cast<Split>(i);
        if (name == split_name(s)) {
            out = s;
            return true;
        }
    }
    return false;
}

bool parse_difficulty(const std::string & name, Difficulty & out) noexcept {
    for (size_t i = 0; i < kDifficultyCount; ++i) {
        const Difficulty d = static_cast<Difficulty>(i);
        if (name == difficulty_name(d)) {
            out = d;
            return true;
        }
    }
    return false;
}

bool parse_expected_behavior(const std::string & name, ExpectedBehavior & out) noexcept {
    for (int i = 0; i <= static_cast<int>(ExpectedBehavior::TrackState); ++i) {
        const ExpectedBehavior b = static_cast<ExpectedBehavior>(i);
        if (name == expected_behavior_name(b)) {
            out = b;
            return true;
        }
    }
    return false;
}

bool parse_grader_kind(const std::string & name, GraderKind & out) noexcept {
    for (int i = 0; i <= static_cast<int>(GraderKind::StateTrace); ++i) {
        const GraderKind g = static_cast<GraderKind>(i);
        if (name == grader_kind_name(g)) {
            out = g;
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Canonicalization / digests / receipts.

std::string sha256_hex(const std::string & bytes) {
    return sha256_hex_internal(bytes);
}

bool is_sha256_hex(const std::string & s) noexcept {
    if (s.size() != 64u) {
        return false;
    }
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) {
            return false;
        }
    }
    return true;
}

std::string canonical_task_json(const Task & task) {
    std::string out;
    out.reserve(512u + task.prompt.size());
    out += "{\"id\":";
    append_json_string(out, task.id);
    out += ",\"family\":";
    append_json_string(out, task.family);
    out += ",\"split\":";
    append_json_string(out, task.split);
    out += ",\"difficulty\":";
    append_json_string(out, task.difficulty);
    out += ",\"prompt\":";
    append_json_string(out, task.prompt);
    out += ",\"expected_behavior\":";
    append_json_string(out, task.expected_behavior);
    out += ",\"expected_answer\":";
    append_json_string(out, task.expected_answer);
    out += ",\"expected_evidence\":";
    append_string_array(out, task.expected_evidence);
    out += ",\"forbidden_patterns\":";
    append_string_array(out, task.forbidden_patterns);
    out += ",\"grader_kind\":";
    append_json_string(out, task.grader_kind);
    out += ",\"control\":";
    out += task.control ? "true" : "false";
    out += ",\"provenance\":";
    append_json_string(out, task.provenance);
    out.push_back('}');
    return out;
}

std::string canonical_task_record_json(const Task & task) {
    std::string out = canonical_task_json(task);
    out.pop_back(); // '}'
    out += ",\"content_sha256\":";
    append_json_string(out, task.content_sha256);
    out.push_back('}');
    return out;
}

std::string task_content_sha256(const Task & task) {
    return sha256_hex_internal(canonical_task_json(task));
}

std::string manifest_canonical_json(const TaskManifest & manifest) {
    std::string out;
    out.reserve(128u + manifest.tasks.size() * 600u);
    out += "{\"schema_version\":";
    append_json_string(out, schema_version_string());
    out += ",\"suite_id\":";
    append_json_string(out, suite_id());
    out += ",\"synthetic\":true,\"task_count\":";
    out += std::to_string(manifest.tasks.size());
    out += ",\"tasks\":[";
    for (size_t i = 0; i < manifest.tasks.size(); ++i) {
        if (i != 0u) {
            out.push_back(',');
        }
        out += canonical_task_json(manifest.tasks[i]);
    }
    out += "]}";
    return out;
}

std::string manifest_digest_sha256(const TaskManifest & manifest) {
    return sha256_hex_internal(manifest_canonical_json(manifest));
}

std::string receipt_body_json(const TaskManifest & manifest) {
    size_t family_counts[kFamilyCount] = {0};
    size_t split_counts[kSplitCount] = {0};
    size_t difficulty_counts[kDifficultyCount] = {0};
    size_t control_count = 0;
    size_t treatment_count = 0;
    for (size_t i = 0; i < manifest.tasks.size(); ++i) {
        const Task & t = manifest.tasks[i];
        Family f = Family::MultiHop;
        Split s = Split::Dev;
        Difficulty d = Difficulty::Easy;
        if (parse_family(t.family, f)) {
            ++family_counts[static_cast<size_t>(f)];
        }
        if (parse_split(t.split, s)) {
            ++split_counts[static_cast<size_t>(s)];
        }
        if (parse_difficulty(t.difficulty, d)) {
            ++difficulty_counts[static_cast<size_t>(d)];
        }
        if (t.control) {
            ++control_count;
        } else {
            ++treatment_count;
        }
    }
    std::string out;
    out.reserve(1024u);
    out += "{\"schema_version\":";
    append_json_string(out, schema_version_string());
    out += ",\"status\":\"OBSERVED\",\"suite_id\":";
    append_json_string(out, suite_id());
    out += ",\"synthetic\":true,\"provenance\":";
    append_json_string(out, provenance_label());
    out += ",\"task_count\":";
    out += std::to_string(manifest.tasks.size());
    out += ",\"manifest_sha256\":";
    append_json_string(out, manifest_digest_sha256(manifest));
    out += ",\"family_counts\":{";
    for (size_t i = 0; i < kFamilyCount; ++i) {
        if (i != 0u) out.push_back(',');
        append_json_string(out, family_name(static_cast<Family>(i)));
        out.push_back(':');
        out += std::to_string(family_counts[i]);
    }
    out += "},\"split_counts\":{";
    for (size_t i = 0; i < kSplitCount; ++i) {
        if (i != 0u) out.push_back(',');
        append_json_string(out, split_name(static_cast<Split>(i)));
        out.push_back(':');
        out += std::to_string(split_counts[i]);
    }
    out += "},\"difficulty_counts\":{";
    for (size_t i = 0; i < kDifficultyCount; ++i) {
        if (i != 0u) out.push_back(',');
        append_json_string(out, difficulty_name(static_cast<Difficulty>(i)));
        out.push_back(':');
        out += std::to_string(difficulty_counts[i]);
    }
    out += "},\"control_counts\":{\"control\":";
    out += std::to_string(control_count);
    out += ",\"treatment\":";
    out += std::to_string(treatment_count);
    out += "}}";
    return out;
}

std::string receipt_manifest_sha256(const TaskManifest & manifest) {
    return manifest_digest_sha256(manifest);
}

std::string make_receipt_json(const TaskManifest & manifest) {
    const std::string body = receipt_body_json(manifest);
    const std::string digest = sha256_hex_internal(body);
    std::string out = body;
    out.pop_back(); // '}'
    out += ",\"receipt_sha256\":";
    append_json_string(out, digest);
    out.push_back('}');
    return out;
}

// ---------------------------------------------------------------------------
// Strict JSONL parse/validate.

LoadResult parse_tasks_jsonl(const std::string & bytes,
                             const std::string & source_label,
                             const LoadOptions & options) {
    const std::string source = source_label.empty() ? "memory" : source_label;
    if (options.max_file_bytes == 0u) {
        return make_failure(LoadStatus::Rejected, "invalid-options",
                            "max_file_bytes must be > 0");
    }
    if (options.min_tasks > options.max_tasks) {
        return make_failure(LoadStatus::Rejected, "invalid-options",
                            "min_tasks exceeds max_tasks");
    }
    size_t effective_max = options.max_file_bytes;
    if (effective_max > kHardMaxFileBytes) {
        effective_max = kHardMaxFileBytes;
    }
    if (bytes.size() > effective_max) {
        return make_failure(LoadStatus::Rejected, "file-too-large",
                            source + " bytes=" + std::to_string(bytes.size()) +
                            " cap=" + std::to_string(effective_max));
    }
    if (bytes.empty()) {
        return make_failure(LoadStatus::Rejected, "empty-input",
                            source + " has no JSONL records");
    }

    LoadResult result;
    result.resolved_path = source;
    result.bytes_read = bytes.size();

    std::vector<Task> tasks;
    size_t line_no = 0;
    size_t start = 0;
    while (start < bytes.size()) {
        const size_t nl = bytes.find('\n', start);
        const size_t end = (nl == std::string::npos) ? bytes.size() : nl;
        ++line_no;
        const std::string line = bytes.substr(start, end - start);
        std::string line_detail = source + " line=" + std::to_string(line_no);
        if (line.size() > kMaxLineBytes) {
            return make_failure(LoadStatus::Rejected, "line-too-large",
                                line_detail + " bytes=" + std::to_string(line.size()) +
                                " cap=" + std::to_string(kMaxLineBytes));
        }
        if (line.empty()) {
            return make_failure(LoadStatus::Rejected, "malformed-json",
                                line_detail + " blank line");
        }
        JsonValue root;
        JsonParser parser(line);
        std::string parse_err;
        if (!parser.parse(root, parse_err)) {
            const std::string reason = (parse_err == "duplicate key") ? "duplicate-key"
                                                                     : "malformed-json";
            return make_failure(LoadStatus::Rejected, reason,
                                line_detail + " " + parse_err);
        }
        Task task;
        LoadResult field_failure = validate_record(root, line_detail, task);
        if (field_failure.status != LoadStatus::Ok) {
            return field_failure;
        }
        tasks.push_back(std::move(task));
        if (tasks.size() > options.max_tasks) {
            return make_failure(LoadStatus::Rejected, "count-above-maximum",
                                source + " tasks=" + std::to_string(tasks.size()) +
                                " max=" + std::to_string(options.max_tasks));
        }
        if (nl == std::string::npos) {
            break;
        }
        start = nl + 1;
    }
    if (tasks.empty()) {
        return make_failure(LoadStatus::Rejected, "empty-input",
                            source + " has no JSONL records");
    }

    // Global uniqueness and split / held-out isolation.
    std::map<std::string, size_t> seen_ids;
    for (size_t i = 0; i < tasks.size(); ++i) {
        const auto ins = seen_ids.emplace(tasks[i].id, i);
        if (!ins.second) {
            return make_failure(LoadStatus::Rejected, "duplicate-id",
                                source + " id=" + tasks[i].id);
        }
    }
    std::map<std::string, size_t> seen_content;
    std::map<std::string, size_t> seen_prompts;
    for (size_t i = 0; i < tasks.size(); ++i) {
        const Task & t = tasks[i];
        const auto c = seen_content.emplace(t.content_sha256, i);
        if (!c.second) {
            const Task & other = tasks[c.first->second];
            const bool involves_heldout = (other.split == "heldout" || t.split == "heldout");
            const bool cross_split = (other.split != t.split);
            if (options.require_split_isolation && cross_split) {
                return make_failure(LoadStatus::Rejected,
                                    involves_heldout ? "heldout-leak" : "split-leak",
                                    source + " duplicate content digest across splits");
            }
            return make_failure(LoadStatus::Rejected, "duplicate-content",
                                source + " id=" + t.id);
        }
        const auto p = seen_prompts.emplace(t.prompt, i);
        if (!p.second) {
            const Task & other = tasks[p.first->second];
            const bool involves_heldout = (other.split == "heldout" || t.split == "heldout");
            const bool cross_split = (other.split != t.split);
            if (options.require_split_isolation && cross_split) {
                return make_failure(LoadStatus::Rejected,
                                    involves_heldout ? "heldout-leak" : "split-leak",
                                    source + " duplicate prompt across splits");
            }
            return make_failure(LoadStatus::Rejected, "duplicate-prompt",
                                source + " id=" + t.id);
        }
    }

    if (tasks.size() < options.min_tasks) {
        return make_failure(LoadStatus::Rejected, "count-below-minimum",
                            source + " tasks=" + std::to_string(tasks.size()) +
                            " min=" + std::to_string(options.min_tasks));
    }
    if (tasks.size() > options.max_tasks) {
        return make_failure(LoadStatus::Rejected, "count-above-maximum",
                            source + " tasks=" + std::to_string(tasks.size()) +
                            " max=" + std::to_string(options.max_tasks));
    }

    if (options.require_balanced) {
        size_t fam_counts[kFamilyCount] = {0};
        size_t split_counts[kSplitCount] = {0};
        size_t diff_counts[kDifficultyCount] = {0};
        size_t fam_control[kFamilyCount] = {0};
        for (size_t i = 0; i < tasks.size(); ++i) {
            const Task & t = tasks[i];
            Family f = Family::MultiHop;
            Split s = Split::Dev;
            Difficulty d = Difficulty::Easy;
            if (!parse_family(t.family, f) || !parse_split(t.split, s) ||
                !parse_difficulty(t.difficulty, d)) {
                return make_failure(LoadStatus::Rejected, "schema-enum",
                                    source + " enum parse failure");
            }
            ++fam_counts[static_cast<size_t>(f)];
            ++split_counts[static_cast<size_t>(s)];
            ++diff_counts[static_cast<size_t>(d)];
            if (t.control) {
                ++fam_control[static_cast<size_t>(f)];
            }
        }
        for (size_t i = 0; i < kFamilyCount; ++i) {
            if (fam_counts[i] == 0u || fam_counts[i] != fam_counts[0]) {
                return make_failure(LoadStatus::Rejected, "family-imbalance",
                                    source + " families are not equally represented");
            }
        }
        for (size_t i = 0; i < kSplitCount; ++i) {
            if (split_counts[i] == 0u || split_counts[i] != split_counts[0]) {
                return make_failure(LoadStatus::Rejected, "split-imbalance",
                                    source + " splits are not equally represented");
            }
        }
        for (size_t i = 0; i < kDifficultyCount; ++i) {
            if (diff_counts[i] == 0u) {
                return make_failure(LoadStatus::Rejected, "difficulty-imbalance",
                                    source + " difficulty level missing");
            }
        }
        for (size_t i = 0; i < kFamilyCount; ++i) {
            if (fam_control[i] == 0u || fam_control[i] == fam_counts[i]) {
                return make_failure(LoadStatus::Rejected, "control-imbalance",
                                    source + " family lacks control/treatment coverage");
            }
        }
    }

    TaskManifest manifest;
    manifest.schema_version = schema_version_string();
    manifest.suite_id = suite_id();
    manifest.synthetic = true;
    manifest.tasks = std::move(tasks);
    manifest.canonical_json = manifest_canonical_json(manifest);
    manifest.manifest_sha256 = sha256_hex_internal(manifest.canonical_json);

    std::string expected_sha = options.expected_manifest_sha256;
    if (!expected_sha.empty()) {
        if (!is_sha256_hex(expected_sha)) {
            return make_failure(LoadStatus::Rejected, "tamper-expected-sha-invalid",
                                source + " expected manifest sha256 is not 64 lowercase hex chars");
        }
        if (manifest.manifest_sha256 != expected_sha) {
            return make_failure(LoadStatus::Rejected, "tamper-manifest-digest",
                                source + " computed manifest digest does not match expected seal");
        }
    }

    result.status = LoadStatus::Ok;
    result.token = "OBSERVED";
    result.detail = source + " validated " + std::to_string(manifest.tasks.size()) +
                    " synthetic hand-authored tasks";
    result.task_count = manifest.tasks.size();
    const std::string receipt_body = receipt_body_json(manifest);
    result.receipt_sha256 = sha256_hex_internal(receipt_body);
    result.receipt_json = make_receipt_json(manifest);
    result.manifest = std::move(manifest);
    return result;
}

// ---------------------------------------------------------------------------
// Bounded file loader.

LoadResult load_tasks(const LoadOptions & options) {
    LoadOptions effective = options;
    if (effective.max_file_bytes == 0u) {
        return make_failure(LoadStatus::Rejected, "invalid-options",
                            "max_file_bytes must be > 0");
    }
    if (effective.min_tasks > effective.max_tasks) {
        return make_failure(LoadStatus::Rejected, "invalid-options",
                            "min_tasks exceeds max_tasks");
    }
    size_t effective_max = effective.max_file_bytes;
    if (effective_max > kHardMaxFileBytes) {
        effective_max = kHardMaxFileBytes;
    }

    std::string path = effective.path;
    if (path.empty()) {
        const char * env = std::getenv(env_path_name());
        if (env != nullptr && env[0] != '\0') {
            path = env;
        }
    }
    if (path.empty()) {
        return make_failure(LoadStatus::NoData, "path-unset",
                            std::string("no explicit path and ") + env_path_name() + " is unset");
    }

    if (effective.expected_manifest_sha256.empty()) {
        const char * env_sha = std::getenv(env_expected_sha_name());
        if (env_sha != nullptr && env_sha[0] != '\0') {
            effective.expected_manifest_sha256 = env_sha;
        }
    }

    struct stat st;
    std::memset(&st, 0, sizeof(st));
    if (::stat(path.c_str(), &st) != 0) {
        if (errno == ENOENT || errno == ENOTDIR) {
            return make_failure(LoadStatus::NoData, "file-not-found",
                                "task file does not exist", path);
        }
        return make_failure(LoadStatus::NoData, "file-unreadable",
                            "stat failed errno=" + std::to_string(errno), path);
    }
    if (!S_ISREG(st.st_mode)) {
        return make_failure(LoadStatus::NoData, "file-not-regular",
                            "task path is not a regular file", path);
    }
    if (st.st_size < 0) {
        return make_failure(LoadStatus::NoData, "file-unreadable",
                            "negative file size", path);
    }
    if (static_cast<uint64_t>(st.st_size) > static_cast<uint64_t>(effective_max)) {
        return make_failure(LoadStatus::Rejected, "file-too-large",
                            path + " bytes=" + std::to_string(static_cast<uint64_t>(st.st_size)) +
                            " cap=" + std::to_string(effective_max), path);
    }

    std::ifstream in(path.c_str(), std::ios::binary);
    if (!in.is_open()) {
        return make_failure(LoadStatus::NoData, "file-unreadable",
                            "could not open task file", path);
    }
    std::string bytes;
    bytes.reserve(static_cast<size_t>(st.st_size));
    char buffer[4096];
    while (in) {
        in.read(buffer, sizeof(buffer));
        const std::streamsize got = in.gcount();
        if (got > 0) {
            if (bytes.size() + static_cast<size_t>(got) > effective_max) {
                return make_failure(LoadStatus::Rejected, "file-too-large",
                                    path + " exceeds cap=" + std::to_string(effective_max), path);
            }
            bytes.append(buffer, static_cast<size_t>(got));
        }
        if (in.eof()) {
            break;
        }
        if (!in.good()) {
            return make_failure(LoadStatus::NoData, "file-unreadable",
                                "read error on task file", path);
        }
    }
    if (in.bad()) {
        return make_failure(LoadStatus::NoData, "file-unreadable",
                            "read error on task file", path);
    }

    LoadResult result = parse_tasks_jsonl(bytes, path, effective);
    result.resolved_path = path;
    return result;
}

} // namespace eval_tasks
} // namespace cyber_llama
