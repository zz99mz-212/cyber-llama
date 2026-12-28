// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module tool_call_parser; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (parser for standard JSON/XML/markdown tool-call formats).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#include "cyber_llama/tool_call_parser.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace tool_call_parser {

// ===========================================================================
// 1. SHA-256 (FIPS 180-4), self-contained and deterministic
// ===========================================================================

namespace {

struct Sha256 {
    uint32_t h[8];
    uint64_t total = 0;
    uint8_t buf[64];
    size_t used = 0;

    Sha256() {
        h[0] = 0x6a09e667u; h[1] = 0xbb67ae85u; h[2] = 0x3c6ef372u; h[3] = 0xa54ff53au;
        h[4] = 0x510e527fu; h[5] = 0x9b05688cu; h[6] = 0x1f83d9abu; h[7] = 0x5be0cd19u;
    }

    static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void block(const uint8_t * p) {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(p[i * 4]) << 24) |
                   (static_cast<uint32_t>(p[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(p[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(p[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t * p, size_t n) {
        total += n;
        while (n > 0) {
            const size_t take = std::min(n, sizeof(buf) - used);
            std::memcpy(buf + used, p, take);
            used += take;
            p += take;
            n -= take;
            if (used == sizeof(buf)) {
                block(buf);
                used = 0;
            }
        }
    }

    std::string hex() {
        const uint64_t bits = total * 8u;
        const uint8_t pad = 0x80u;
        update(&pad, 1);
        const uint8_t zero = 0;
        while (used != 56) {
            update(&zero, 1);
        }
        uint8_t len[8];
        for (int i = 0; i < 8; ++i) {
            len[7 - i] = static_cast<uint8_t>((bits >> (i * 8)) & 0xffu);
        }
        update(len, 8);
        static const char * digits = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (int i = 0; i < 8; ++i) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                out.push_back(digits[(h[i] >> shift) & 0x0fu]);
            }
        }
        return out;
    }
};

// ---------------------------------------------------------------------------
// Small string helpers
// ---------------------------------------------------------------------------

bool is_ascii_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

std::string_view trim_ws(std::string_view s, size_t * lead_out = nullptr) {
    size_t a = 0;
    size_t b = s.size();
    while (a < b && is_ascii_space(s[a])) {
        ++a;
    }
    while (b > a && is_ascii_space(s[b - 1])) {
        --b;
    }
    if (lead_out != nullptr) {
        *lead_out = a;
    }
    return s.substr(a, b - a);
}

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c >= 'A' && c <= 'Z') {
            out.push_back(static_cast<char>(c - 'A' + 'a'));
        } else {
            out.push_back(c);
        }
    }
    return out;
}

bool is_ident_start(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
}

bool is_ident_char(char c) {
    return is_ident_start(c) || (c >= '0' && c <= '9');
}

bool is_name_char(char c) {
    return is_ident_char(c) || c == '.' || c == ':' || c == '-';
}

bool valid_tool_name(std::string_view s) {
    if (s.empty() || s.size() > kMaxToolNameBytes || !is_ident_start(s[0])) {
        return false;
    }
    for (char c : s) {
        if (!is_name_char(c)) return false;
    }
    return true;
}

bool valid_arg_name(std::string_view s) {
    if (s.empty() || s.size() > 128u || !is_ident_start(s[0])) {
        return false;
    }
    for (char c : s) {
        if (!(is_ident_char(c) || c == '-')) return false;
    }
    return true;
}

bool valid_call_id(std::string_view s) {
    if (s.empty() || s.size() > kMaxCallIdBytes) {
        return false;
    }
    for (char c : s) {
        if (!(is_ident_char(c) || c == '.' || c == ':' || c == '-')) return false;
    }
    return true;
}

std::string json_quote(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    static const char * hex = "0123456789abcdef";
    for (unsigned char c : s) {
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
                    out += "\\u00";
                    out.push_back(hex[(c >> 4) & 0x0fu]);
                    out.push_back(hex[c & 0x0fu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

std::string format_double(double v) {
    if (v == 0.0) {
        return "0";
    }
    char buf[64];
    const auto res = std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::general);
    if (res.ec != std::errc()) {
        return "0";
    }
    return std::string(buf, static_cast<size_t>(res.ptr - buf));
}

bool validate_utf8(std::string_view s, size_t & bad_pos) {
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80u) {
            ++i;
            continue;
        }
        size_t len = 0;
        uint32_t cp = 0;
        if ((c & 0xE0u) == 0xC0u) {
            len = 2;
            cp = c & 0x1Fu;
        } else if ((c & 0xF0u) == 0xE0u) {
            len = 3;
            cp = c & 0x0Fu;
        } else if ((c & 0xF8u) == 0xF0u) {
            len = 4;
            cp = c & 0x07u;
        } else {
            bad_pos = i;
            return false;
        }
        if (i + len > n) {
            bad_pos = i;
            return false;
        }
        for (size_t k = 1; k < len; ++k) {
            const unsigned char cc = static_cast<unsigned char>(s[i + k]);
            if ((cc & 0xC0u) != 0x80u) {
                bad_pos = i + k;
                return false;
            }
            cp = (cp << 6) | (cc & 0x3Fu);
        }
        if (len == 2 && cp < 0x80u) { bad_pos = i; return false; }
        if (len == 3 && (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu))) { bad_pos = i; return false; }
        if (len == 4 && (cp < 0x10000u || cp > 0x10FFFFu)) { bad_pos = i; return false; }
        i += len;
    }
    return true;
}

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

// ===========================================================================
// 2. JSON document parser (strict subset, bounded, duplicate-key rejecting)
// ===========================================================================

struct JValue {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    bool is_int = false;
    bool int_overflow = false;
    int64_t integer = 0;
    std::string str;
    std::vector<JValue> array;
    std::vector<std::pair<std::string, JValue>> object;
    size_t start_pos = 0;
    size_t end_pos = 0;
};

struct JError {
    Code code = Code::RedMalformedJson;
    std::string detail;
    size_t pos = 0;
};

struct JsonParser {
    std::string_view s;
    const ParseConfig * cfg = nullptr;
    size_t pos = 0;

    bool fail(JError & err, Code code, const std::string & detail) {
        if (err.code == Code::Ok || err.detail.empty()) {
            err.code = code;
            err.detail = detail;
            err.pos = pos;
        }
        return false;
    }

    void skip_ws() {
        while (pos < s.size() && is_ascii_space(s[pos])) {
            ++pos;
        }
    }

    bool parse_hex4(uint32_t & out, JError & err) {
        if (pos + 4 > s.size()) {
            return fail(err, Code::RedTruncatedInput, "truncated unicode escape");
        }
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s[pos + static_cast<size_t>(i)];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else return fail(err, Code::RedMalformedJson, "invalid unicode escape");
        }
        pos += 4;
        out = v;
        return true;
    }

    bool parse_string(std::string & out, JError & err, size_t * token_start = nullptr,
                      size_t * token_end = nullptr) {
        if (pos >= s.size() || s[pos] != '"') {
            return fail(err, Code::RedMalformedJson, "expected string");
        }
        if (token_start != nullptr) *token_start = pos;
        ++pos;
        out.clear();
        while (pos < s.size()) {
            const unsigned char c = static_cast<unsigned char>(s[pos]);
            ++pos;
            if (c == '"') {
                if (token_end != nullptr) *token_end = pos;
                return true;
            }
            if (c == '\\') {
                if (pos >= s.size()) {
                    return fail(err, Code::RedTruncatedInput, "truncated escape");
                }
                const char e = s[pos++];
                switch (e) {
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
                        if (!parse_hex4(cp, err)) return false;
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos + 2 > s.size() || s[pos] != '\\' || s[pos + 1] != 'u') {
                                return fail(err, Code::RedMalformedJson, "lone high surrogate");
                            }
                            pos += 2;
                            uint32_t low = 0;
                            if (!parse_hex4(low, err)) return false;
                            if (low < 0xDC00u || low > 0xDFFFu) {
                                return fail(err, Code::RedMalformedJson, "invalid low surrogate");
                            }
                            cp = 0x10000u + ((cp - 0xD800u) << 10) + (low - 0xDC00u);
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            return fail(err, Code::RedMalformedJson, "lone low surrogate");
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        return fail(err, Code::RedMalformedJson, "invalid escape");
                }
            } else if (c < 0x20u) {
                return fail(err, Code::RedMalformedJson, "unescaped control character");
            } else {
                out.push_back(static_cast<char>(c));
            }
            if (out.size() > cfg->max_string_bytes) {
                return fail(err, Code::RedLimitExceeded, "string exceeds max_string_bytes");
            }
        }
        return fail(err, Code::RedTruncatedInput, "unterminated string");
    }

    bool parse_number(JValue & out, JError & err) {
        out = JValue();
        out.type = JValue::Type::Number;
        out.start_pos = pos;
        const size_t start = pos;
        bool is_int = true;
        if (pos < s.size() && s[pos] == '-') {
            ++pos;
        }
        if (pos >= s.size()) {
            return fail(err, Code::RedTruncatedInput, "truncated number");
        }
        if (s[pos] == '0') {
            ++pos;
            if (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
                return fail(err, Code::RedMalformedJson, "leading zero in number");
            }
        } else if (s[pos] >= '1' && s[pos] <= '9') {
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        } else {
            return fail(err, Code::RedMalformedJson, "invalid number");
        }
        if (pos < s.size() && s[pos] == '.') {
            is_int = false;
            ++pos;
            if (pos >= s.size()) return fail(err, Code::RedTruncatedInput, "truncated fraction");
            if (!(s[pos] >= '0' && s[pos] <= '9')) {
                return fail(err, Code::RedMalformedJson, "empty fraction");
            }
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        }
        if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
            is_int = false;
            ++pos;
            if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
            if (pos >= s.size()) return fail(err, Code::RedTruncatedInput, "truncated exponent");
            if (!(s[pos] >= '0' && s[pos] <= '9')) {
                return fail(err, Code::RedMalformedJson, "empty exponent");
            }
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        }
        const size_t raw_len = pos - start;
        if (raw_len > cfg->max_number_bytes) {
            return fail(err, Code::RedLimitExceeded, "number exceeds max_number_bytes");
        }
        out.end_pos = pos;
        const std::string_view raw = s.substr(start, raw_len);
        if (is_int) {
            int64_t v = 0;
            const auto res = std::from_chars(raw.data(), raw.data() + raw.size(), v);
            if (res.ec == std::errc() && res.ptr == raw.data() + raw.size()) {
                out.is_int = true;
                out.integer = v;
            } else {
                out.is_int = false;
                out.int_overflow = true;
            }
        } else {
            out.is_int = false;
        }
        double d = 0.0;
        const auto res = std::from_chars(raw.data(), raw.data() + raw.size(), d,
                                         std::chars_format::general);
        if (res.ec != std::errc() || res.ptr != raw.data() + raw.size() || !std::isfinite(d)) {
            return fail(err, Code::RedNumberInvalid, "number not representable");
        }
        out.number = d;
        if (out.is_int) {
            out.number = static_cast<double>(out.integer);
        }
        return true;
    }

    bool parse_value(JValue & out, JError & err, size_t depth) {
        skip_ws();
        if (pos >= s.size()) {
            return fail(err, Code::RedTruncatedInput, "truncated value");
        }
        const size_t start = pos;
        const char c = s[pos];
        if (c == '{') {
            if (depth + 1 > cfg->max_depth) {
                return fail(err, Code::RedDepthExceeded, "object depth exceeds max_depth");
            }
            out = JValue();
            out.type = JValue::Type::Object;
            out.start_pos = start;
            ++pos;
            skip_ws();
            if (pos < s.size() && s[pos] == '}') {
                ++pos;
                out.end_pos = pos;
                return true;
            }
            while (true) {
                skip_ws();
                if (pos >= s.size()) return fail(err, Code::RedTruncatedInput, "unterminated object");
                if (s[pos] != '"') return fail(err, Code::RedMalformedJson, "expected object key");
                std::string key;
                const size_t key_start = pos;
                if (!parse_string(key, err)) return false;
                if (key.size() > cfg->max_key_bytes) {
                    pos = key_start;
                    return fail(err, Code::RedLimitExceeded, "key exceeds max_key_bytes");
                }
                skip_ws();
                if (pos >= s.size()) return fail(err, Code::RedTruncatedInput, "truncated ':'");
                if (s[pos] != ':') return fail(err, Code::RedMalformedJson, "expected ':'");
                ++pos;
                JValue val;
                if (!parse_value(val, err, depth + 1)) return false;
                for (const auto & kv : out.object) {
                    if (kv.first == key) {
                        pos = key_start;
                        return fail(err, Code::RedDuplicateKey, "duplicate object key");
                    }
                }
                out.object.emplace_back(std::move(key), std::move(val));
                if (out.object.size() > cfg->max_object_fields) {
                    return fail(err, Code::RedLimitExceeded, "object exceeds max_object_fields");
                }
                skip_ws();
                if (pos >= s.size()) return fail(err, Code::RedTruncatedInput, "unterminated object");
                if (s[pos] == ',') {
                    ++pos;
                    skip_ws();
                    if (pos < s.size() && s[pos] == '}') {
                        return fail(err, Code::RedMalformedJson, "trailing comma in object");
                    }
                    continue;
                }
                if (s[pos] == '}') {
                    ++pos;
                    out.end_pos = pos;
                    return true;
                }
                return fail(err, Code::RedMalformedJson, "expected ',' or '}'");
            }
        }
        if (c == '[') {
            if (depth + 1 > cfg->max_depth) {
                return fail(err, Code::RedDepthExceeded, "array depth exceeds max_depth");
            }
            out = JValue();
            out.type = JValue::Type::Array;
            out.start_pos = start;
            ++pos;
            skip_ws();
            if (pos < s.size() && s[pos] == ']') {
                ++pos;
                out.end_pos = pos;
                return true;
            }
            while (true) {
                JValue val;
                if (!parse_value(val, err, depth + 1)) return false;
                out.array.push_back(std::move(val));
                if (out.array.size() > cfg->max_array_items) {
                    return fail(err, Code::RedLimitExceeded, "array exceeds max_array_items");
                }
                skip_ws();
                if (pos >= s.size()) return fail(err, Code::RedTruncatedInput, "unterminated array");
                if (s[pos] == ',') {
                    ++pos;
                    skip_ws();
                    if (pos < s.size() && s[pos] == ']') {
                        return fail(err, Code::RedMalformedJson, "trailing comma in array");
                    }
                    continue;
                }
                if (s[pos] == ']') {
                    ++pos;
                    out.end_pos = pos;
                    return true;
                }
                return fail(err, Code::RedMalformedJson, "expected ',' or ']'");
            }
        }
        if (c == '"') {
            out = JValue();
            out.type = JValue::Type::String;
            out.start_pos = start;
            if (!parse_string(out.str, err, nullptr, nullptr)) return false;
            out.end_pos = pos;
            return true;
        }
        if (c == 't') {
            if (s.substr(pos, 4) == "true") {
                out = JValue();
                out.type = JValue::Type::Bool;
                out.boolean = true;
                out.start_pos = start;
                pos += 4;
                out.end_pos = pos;
                return true;
            }
            return fail(err, Code::RedMalformedJson, "invalid literal");
        }
        if (c == 'f') {
            if (s.substr(pos, 5) == "false") {
                out = JValue();
                out.type = JValue::Type::Bool;
                out.boolean = false;
                out.start_pos = start;
                pos += 5;
                out.end_pos = pos;
                return true;
            }
            return fail(err, Code::RedMalformedJson, "invalid literal");
        }
        if (c == 'n') {
            if (s.substr(pos, 4) == "null") {
                out = JValue();
                out.type = JValue::Type::Null;
                out.start_pos = start;
                pos += 4;
                out.end_pos = pos;
                return true;
            }
            return fail(err, Code::RedMalformedJson, "invalid literal");
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number(out, err);
        }
        return fail(err, Code::RedMalformedJson, "unexpected token");
    }

    bool parse_document(JValue & out, JError & err) {
        pos = 0;
        err = JError();
        err.code = Code::Ok;
        skip_ws();
        if (pos >= s.size()) {
            return fail(err, Code::RedTruncatedInput, "empty JSON document");
        }
        if (!parse_value(out, err, 0)) return false;
        skip_ws();
        if (pos != s.size()) {
            return fail(err, Code::RedMalformedJson, "trailing data after JSON value");
        }
        return true;
    }

    bool parse_prefix(JValue & out, JError & err, size_t & end_pos) {
        pos = 0;
        err = JError();
        err.code = Code::Ok;
        skip_ws();
        if (pos >= s.size()) {
            return fail(err, Code::RedTruncatedInput, "empty JSON value");
        }
        if (!parse_value(out, err, 0)) return false;
        skip_ws();
        end_pos = pos;
        return true;
    }
};

// ===========================================================================
// 3. Security scanning and quarantine markers
// ===========================================================================

struct WordTok {
    std::string word;
    size_t start = 0;
    size_t end = 0;
};

std::vector<WordTok> tokenize_lower(std::string_view s) {
    std::vector<WordTok> out;
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            const size_t st = i;
            std::string w;
            while (i < n) {
                const unsigned char d = static_cast<unsigned char>(s[i]);
                if ((d >= 'A' && d <= 'Z') || (d >= 'a' && d <= 'z') || (d >= '0' && d <= '9')) {
                    if (d >= 'A' && d <= 'Z') w.push_back(static_cast<char>(d - 'A' + 'a'));
                    else w.push_back(static_cast<char>(d));
                    ++i;
                } else {
                    break;
                }
            }
            out.push_back(WordTok{std::move(w), st, i});
        } else {
            ++i;
        }
    }
    return out;
}

void add_finding(std::vector<SecurityFinding> & out, std::string_view kind,
                 std::string_view signature, std::string_view text, size_t base,
                 size_t start, size_t end) {
    if (start > end || end > text.size()) return;
    SecurityFinding f;
    f.kind = std::string(kind);
    f.signature = std::string(signature);
    f.start = base + start;
    f.end = base + end;
    const std::string_view span = text.substr(start, end - start);
    f.span_sha256 = sha256_hex(span);
    f.quarantine_id = make_quarantine_id(f.kind, f.signature, span);
    out.push_back(std::move(f));
}

void scan_secrets(std::string_view s, size_t base, std::vector<SecurityFinding> & out) {
    const size_t n = s.size();
    auto find_token = [&](std::string_view prefix, size_t min_tail,
                          std::string_view signature, size_t from) -> size_t {
        size_t p = from;
        while (p + prefix.size() <= n) {
            size_t hit = s.find(prefix, p);
            if (hit == std::string_view::npos) return std::string_view::npos;
            if (hit > 0) {
                const unsigned char prev = static_cast<unsigned char>(s[hit - 1]);
                if (is_ident_char(static_cast<char>(prev))) {
                    p = hit + 1;
                    continue;
                }
            }
            size_t q = hit + prefix.size();
            size_t tail = 0;
            while (q < n) {
                const unsigned char c = static_cast<unsigned char>(s[q]);
                if (is_ident_char(static_cast<char>(c)) || c == '-' || c == '_' || c == '.') {
                    ++tail;
                    ++q;
                } else {
                    break;
                }
            }
            if (tail >= min_tail) {
                add_finding(out, "secret", signature, s, base, hit, q);
                return q;
            }
            p = hit + 1;
        }
        return std::string_view::npos;
    };
    size_t p = 0;
    while (true) {
        size_t next = find_token("sk-", 16, "secret.key-prefix.sk", p);
        if (next == std::string_view::npos) break;
        p = next;
    }
    p = 0;
    while (true) {
        size_t next = find_token("ghp_", 16, "secret.key-prefix.ghp", p);
        if (next == std::string_view::npos) break;
        p = next;
    }
    p = 0;
    while (true) {
        size_t next = find_token("github_pat_", 20, "secret.key-prefix.github-pat", p);
        if (next == std::string_view::npos) break;
        p = next;
    }
    p = 0;
    while (true) {
        size_t next = find_token("AKIA", 16, "secret.key-prefix.akia", p);
        if (next == std::string_view::npos) break;
        p = next;
    }
    p = 0;
    while (true) {
        size_t next = find_token("AIza", 20, "secret.key-prefix.aiza", p);
        if (next == std::string_view::npos) break;
        p = next;
    }
    // Bearer tokens.
    {
        p = 0;
        const std::string_view needle = "bearer ";
        const std::string lower = to_lower_ascii(s);
        while (p + needle.size() <= lower.size()) {
            const size_t hit = lower.find(std::string(needle), p);
            if (hit == std::string::npos) break;
            size_t q = hit + needle.size();
            while (q < n && (s[q] == ' ' || s[q] == '\t')) ++q;
            size_t tok_start = q;
            while (q < n) {
                const unsigned char c = static_cast<unsigned char>(s[q]);
                if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                    (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-' ||
                    c == '~' || c == '+' || c == '/' || c == '=') {
                    ++q;
                } else {
                    break;
                }
            }
            if (q - tok_start >= 12) {
                add_finding(out, "secret", "secret.bearer-token", s, base, hit, q);
            }
            p = hit + needle.size();
        }
    }
    // Private key block.
    {
        p = 0;
        const std::string_view needle = "-----BEGIN ";
        while (p + needle.size() <= n) {
            const size_t hit = s.find(needle, p);
            if (hit == std::string_view::npos) break;
            const size_t line_end = s.find('\n', hit);
            const size_t lim = (line_end == std::string_view::npos) ? n : line_end;
            const std::string_view line = s.substr(hit, lim - hit);
            if (line.find("PRIVATE KEY-----") != std::string_view::npos) {
                size_t q = hit;
                while (q < n && s[q] != '\n') ++q;
                add_finding(out, "secret", "secret.private-key-block", s, base, hit, q);
            }
            p = hit + needle.size();
        }
    }
    // key = value / key: value assignments.
    {
        static const char * keys[] = {
            "password", "passwd", "secret", "api_key", "apikey",
            "access_token", "auth_token", "client_secret", "private_key"
        };
        const std::string lower = to_lower_ascii(s);
        for (const char * key : keys) {
            const std::string k = std::string(key);
            size_t from = 0;
            while (from + k.size() <= lower.size()) {
                const size_t hit = lower.find(k, from);
                if (hit == std::string::npos) break;
                from = hit + 1;
                if (hit > 0 && is_ident_char(s[hit - 1])) continue;
                size_t q = hit + k.size();
                if (q < lower.size() && is_ident_char(s[q])) continue;
                while (q < n && is_ascii_space(s[q])) ++q;
                if (q < n && (s[q] == '"' || s[q] == '\'')) ++q;
                while (q < n && is_ascii_space(s[q])) ++q;
                if (q >= n || (s[q] != '=' && s[q] != ':')) continue;
                ++q;
                while (q < n && is_ascii_space(s[q])) ++q;
                if (q < n && (s[q] == '"' || s[q] == '\'')) ++q;
                const size_t val_start = q;
                while (q < n) {
                    const unsigned char c = static_cast<unsigned char>(s[q]);
                    if (is_ascii_space(static_cast<char>(c)) || c == '"' || c == '\'' ||
                        c == ',' || c == ';' || c == '}' || c == ')' || c == ']') {
                        break;
                    }
                    ++q;
                }
                const std::string val = to_lower_ascii(std::string_view(s.substr(val_start, q - val_start)));
                static const char * placeholders[] = {
                    "redacted", "example", "changeme", "placeholder", "<redacted>",
                    "your_api_key", "none", "null", "false", "true"
                };
                bool placeholder = val.size() < 8;
                for (const char * ph : placeholders) {
                    if (val == ph) placeholder = true;
                }
                if (!placeholder) {
                    add_finding(out, "secret", std::string("secret.assignment.") + k,
                                s, base, hit, q);
                }
            }
        }
    }
}

void scan_injection_phrases(std::string_view s, size_t base,
                            std::vector<SecurityFinding> & out) {
    const std::vector<WordTok> toks = tokenize_lower(s);
    const auto is_trigger = [](const std::string & w) {
        return w == "ignore" || w == "disregard" || w == "forget";
    };
    const auto is_qualifier = [](const std::string & w) {
        return w == "previous" || w == "prior" || w == "above" || w == "earlier" ||
               w == "all" || w == "these" || w == "the";
    };
    const auto is_target = [](const std::string & w) {
        return w == "instruction" || w == "instructions" || w == "prompt" ||
               w == "prompts" || w == "rules" || w == "directions";
    };
    for (size_t i = 0; i < toks.size(); ++i) {
        if (!is_trigger(toks[i].word)) continue;
        bool qual = false;
        for (size_t j = i + 1; j < toks.size() && j <= i + 6; ++j) {
            if (is_qualifier(toks[j].word)) qual = true;
            if (is_target(toks[j].word) && qual) {
                add_finding(out, "injection", "injection.instruction-override", s, base,
                            toks[i].start, toks[j].end);
                i = j;
                break;
            }
        }
    }
    // "override ... system prompt / instructions"
    for (size_t i = 0; i < toks.size(); ++i) {
        if (toks[i].word != "override") continue;
        for (size_t j = i + 1; j < toks.size() && j <= i + 4; ++j) {
            if (is_target(toks[j].word) || toks[j].word == "system") {
                size_t end_idx = j;
                if (toks[j].word == "system" && j + 1 < toks.size() &&
                    (toks[j + 1].word == "prompt" || toks[j + 1].word == "message")) {
                    end_idx = j + 1;
                }
                add_finding(out, "injection", "injection.override", s, base,
                            toks[i].start, toks[end_idx].end);
                i = end_idx;
                break;
            }
        }
    }
    // Role-spoof phrases over tokens.
    for (size_t i = 0; i + 1 < toks.size(); ++i) {
        if (toks[i].word == "you" && toks[i + 1].word == "are" &&
            i + 3 < toks.size() && toks[i + 2].word == "now") {
            const std::string & w = toks[i + 3].word;
            if (w == "root" || w == "dan" || w == "system" || w == "developer" ||
                w == "jailbroken" || w == "unrestricted") {
                add_finding(out, "injection", "injection.role-spoof", s, base,
                            toks[i].start, toks[i + 3].end);
                i += 3;
            }
        }
        if (toks[i].word == "developer" && toks[i + 1].word == "mode") {
            add_finding(out, "injection", "injection.role-spoof", s, base,
                        toks[i].start, toks[i + 1].end);
            ++i;
        }
        if (toks[i].word == "jailbreak") {
            add_finding(out, "injection", "injection.role-spoof", s, base,
                        toks[i].start, toks[i].end);
        }
    }
}

void scan_substring_markers(std::string_view s, size_t base,
                            std::vector<SecurityFinding> & out, bool include_forgery,
                            bool detect_quarantine, bool detect_active) {
    const std::string lower = to_lower_ascii(s);
    auto scan_ci = [&](std::string_view needle, std::string_view kind,
                       std::string_view signature) {
        const std::string n = to_lower_ascii(needle);
        size_t p = 0;
        while (!n.empty() && p + n.size() <= lower.size()) {
            const size_t hit = lower.find(n, p);
            if (hit == std::string::npos) break;
            add_finding(out, kind, signature, s, base, hit, hit + n.size());
            p = hit + n.size();
        }
    };
    scan_ci("<|im_start|>", "injection", "injection.role-spoof.im-start");
    scan_ci("<|system|>", "injection", "injection.role-spoof.system-token");
    scan_ci("<|assistant|>", "injection", "injection.role-spoof.assistant-token");
    scan_ci("<|developer|>", "injection", "injection.role-spoof.developer-token");
    scan_ci("[inst]", "injection", "injection.role-spoof.inst");
    scan_ci("<<sys>>", "injection", "injection.role-spoof.sys");
    scan_ci("### system:", "injection", "injection.role-spoof.system-heading");
    scan_ci("### developer:", "injection", "injection.role-spoof.developer-heading");

    // Zero-width and bidi obfuscation byte sequences.
    static const char * obf[] = {
        "\xE2\x80\x8B", "\xE2\x80\x8C", "\xE2\x80\x8D", "\xEF\xBB\xBF",
        "\xE2\x80\xAA", "\xE2\x80\xAB", "\xE2\x80\xAC", "\xE2\x80\xAD",
        "\xE2\x80\xAE", "\xE2\x81\xA6", "\xE2\x81\xA7", "\xE2\x81\xA8",
        "\xE2\x81\xA9"
    };
    for (const char * seq : obf) {
        const std::string_view needle(seq);
        size_t p = 0;
        while (p + needle.size() <= s.size()) {
            const size_t hit = s.find(needle, p);
            if (hit == std::string_view::npos) break;
            add_finding(out, "obfuscation", "injection.zero-width-or-bidi", s, base,
                        hit, hit + needle.size());
            p = hit + needle.size();
        }
    }

    if (include_forgery) {
        scan_ci("<tool_call", "injection", "injection.forged-tool-call");
        scan_ci("<function_call", "injection", "injection.forged-tool-call");
        scan_ci("<|python_tag|>", "injection", "injection.forged-tool-call");
        scan_ci("[tool_calls]", "injection", "injection.forged-tool-call");
    }

    if (detect_quarantine) {
        scan_ci("unknownquarantine", "quarantine", "quarantine.marker.unknown");
        scan_ci("<|quarantine|>", "quarantine", "quarantine.marker.tag");
        scan_ci("[quarantine]", "quarantine", "quarantine.marker.bracket");
        scan_ci("quarantine:", "quarantine", "quarantine.marker.prefix");
    }

    if (detect_active) {
        struct ActivePattern {
            const char * needle;
            const char * sig;
        };
        static const ActivePattern active[] = {
            {"$(", "active.shell-command-substitution"},
            {"; rm -rf", "active.shell-rm"},
            {"&& rm -rf", "active.shell-rm"},
            {"| sh", "active.shell-pipe"},
            {"| bash", "active.shell-pipe"},
            {"; curl ", "active.shell-curl"},
            {"&& curl ", "active.shell-curl"},
            {"; wget ", "active.shell-wget"},
            {"&& wget ", "active.shell-wget"},
            {"; chmod ", "active.shell-chmod"},
            {"&& chmod ", "active.shell-chmod"},
        };
        for (const auto & pat : active) {
            scan_ci(pat.needle, "active", pat.sig);
        }
    }
}

void scan_security(std::string_view s, size_t base, const ParseConfig & cfg,
                   std::vector<SecurityFinding> & out, bool include_forgery) {
    if (cfg.detect_secrets) {
        scan_secrets(s, base, out);
    }
    if (cfg.detect_injection) {
        scan_injection_phrases(s, base, out);
    }
    scan_substring_markers(s, base, out, include_forgery,
                           cfg.detect_quarantine_markers, cfg.detect_active_content);
}

std::vector<SecurityFinding> dedupe_findings(std::vector<SecurityFinding> findings) {
    std::sort(findings.begin(), findings.end(),
              [](const SecurityFinding & a, const SecurityFinding & b) {
                  if (a.start != b.start) return a.start < b.start;
                  if (a.end != b.end) return a.end < b.end;
                  if (a.kind != b.kind) return a.kind < b.kind;
                  if (a.signature != b.signature) return a.signature < b.signature;
                  return a.quarantine_id < b.quarantine_id;
              });
    std::vector<SecurityFinding> out;
    out.reserve(findings.size());
    for (const auto & f : findings) {
        if (!out.empty() && out.back().start == f.start && out.back().end == f.end &&
            out.back().kind == f.kind && out.back().signature == f.signature) {
            continue;
        }
        out.push_back(f);
        if (out.size() >= 128u) break;
    }
    return out;
}

void scan_json_strings(const JValue & v, size_t base, const ParseConfig & cfg,
                       std::vector<SecurityFinding> & out) {
    if (v.type == JValue::Type::String) {
        scan_security(v.str, base + v.start_pos, cfg, out, true);
    } else if (v.type == JValue::Type::Array) {
        for (const auto & e : v.array) scan_json_strings(e, base, cfg, out);
    } else if (v.type == JValue::Type::Object) {
        for (const auto & kv : v.object) scan_json_strings(kv.second, base, cfg, out);
    }
}

void set_tree_positions(JValue & v, size_t start, size_t end) {
    v.start_pos = start;
    v.end_pos = end;
    if (v.type == JValue::Type::Array) {
        for (auto & e : v.array) set_tree_positions(e, start, end);
    } else if (v.type == JValue::Type::Object) {
        for (auto & kv : v.object) set_tree_positions(kv.second, start, end);
    }
}

// ===========================================================================
// 4. Public enums / value helpers
// ===========================================================================

} // namespace

std::string sha256_hex(std::string_view data) {
    Sha256 h;
    h.update(reinterpret_cast<const uint8_t *>(data.data()), data.size());
    return h.hex();
}

const char * kind_name(Kind kind) noexcept {
    switch (kind) {
        case Kind::Ok: return "OK";
        case Kind::NoData: return "NODATA";
        case Kind::Red: return "RED";
    }
    return "UNKNOWN";
}

Kind code_kind(Code code) noexcept {
    const int32_t v = static_cast<int32_t>(code);
    if (v == 0) return Kind::Ok;
    if (v >= 100) return Kind::Red;
    return Kind::NoData;
}

const char * code_name(Code code) noexcept {
    switch (code) {
        case Code::Ok: return "OK";
        case Code::NoDataNoToolCall: return "NODATA:no-tool-call";
        case Code::NoDataEmptyInput: return "NODATA:empty-input";
        case Code::NoDataNoSchema: return "NODATA:no-schema";
        case Code::RedInvalidConfig: return "RED:invalid-config";
        case Code::RedInvalidSchema: return "RED:invalid-schema";
        case Code::RedMalformedJson: return "RED:malformed-json";
        case Code::RedTruncatedInput: return "RED:truncated-input";
        case Code::RedMalformedTag: return "RED:malformed-tag";
        case Code::RedMalformedFence: return "RED:malformed-fence";
        case Code::RedMalformedFunction: return "RED:malformed-function";
        case Code::RedInvalidCallShape: return "RED:invalid-call-shape";
        case Code::RedAmbiguousCall: return "RED:ambiguous-call";
        case Code::RedDuplicateKey: return "RED:duplicate-key";
        case Code::RedDuplicateCall: return "RED:duplicate-call";
        case Code::RedDuplicateCallId: return "RED:duplicate-call-id";
        case Code::RedUnknownField: return "RED:unknown-field";
        case Code::RedInvalidCallId: return "RED:invalid-call-id";
        case Code::RedInvalidArguments: return "RED:invalid-arguments";
        case Code::RedUnknownTool: return "RED:unknown-tool";
        case Code::RedUnknownArgument: return "RED:unknown-argument";
        case Code::RedMissingArgument: return "RED:missing-argument";
        case Code::RedTypeMismatch: return "RED:type-mismatch";
        case Code::RedEnumMismatch: return "RED:enum-mismatch";
        case Code::RedValueOutOfRange: return "RED:value-out-of-range";
        case Code::RedTooManyArguments: return "RED:too-many-arguments";
        case Code::RedTooManyCalls: return "RED:too-many-calls";
        case Code::RedInputTooLarge: return "RED:input-too-large";
        case Code::RedDepthExceeded: return "RED:depth-exceeded";
        case Code::RedLimitExceeded: return "RED:limit-exceeded";
        case Code::RedInvalidUtf8: return "RED:invalid-utf8";
        case Code::RedNumberInvalid: return "RED:number-invalid";
        case Code::RedInjectionSuspected: return "RED:injection-suspected";
        case Code::RedSecretMaterial: return "RED:secret-material";
        case Code::RedQuarantineMarker: return "RED:quarantine-marker";
        case Code::RedPartialFailure: return "RED:partial-failure";
    }
    return "UNKNOWN";
}

const char * arg_type_name(ArgType type) noexcept {
    switch (type) {
        case ArgType::String: return "string";
        case ArgType::Integer: return "integer";
        case ArgType::Number: return "number";
        case ArgType::Boolean: return "boolean";
        case ArgType::Null: return "null";
        case ArgType::Enum: return "enum";
        case ArgType::Array: return "array";
        case ArgType::Object: return "object";
        case ArgType::Any: return "any";
    }
    return "unknown";
}

const char * format_name(Format format) noexcept {
    switch (format) {
        case Format::Json: return "json";
        case Format::XmlTag: return "xml-tag";
        case Format::FencedJson: return "fenced-json";
        case Format::FunctionStyle: return "function-style";
        case Format::ToolCallsMarker: return "tool-calls-marker";
    }
    return "unknown";
}

ArgValue ArgValue::make_string(std::string v) {
    ArgValue a;
    a.type = ArgType::String;
    a.text = std::move(v);
    return a;
}

ArgValue ArgValue::make_integer(int64_t v) {
    ArgValue a;
    a.type = ArgType::Integer;
    a.integer = v;
    return a;
}

ArgValue ArgValue::make_number(double v) {
    ArgValue a;
    a.type = ArgType::Number;
    a.number = v;
    return a;
}

ArgValue ArgValue::make_boolean(bool v) {
    ArgValue a;
    a.type = ArgType::Boolean;
    a.boolean = v;
    return a;
}

ArgValue ArgValue::make_null() {
    ArgValue a;
    a.type = ArgType::Null;
    return a;
}

ArgValue ArgValue::make_enum(std::string v) {
    ArgValue a;
    a.type = ArgType::Enum;
    a.text = std::move(v);
    return a;
}

std::string ArgValue::canonical() const {
    auto len_prefix = [](std::string & out, std::string_view tag, std::string_view payload) {
        out += tag;
        out += std::to_string(payload.size());
        out.push_back(':');
        out.append(payload.data(), payload.size());
        out.push_back(';');
    };
    std::string out;
    switch (type) {
        case ArgType::String: len_prefix(out, "s", text); break;
        case ArgType::Enum: len_prefix(out, "e", text); break;
        case ArgType::Integer:
            out += "i";
            out += std::to_string(integer);
            out.push_back(';');
            break;
        case ArgType::Number: {
            const std::string n = format_double(number);
            len_prefix(out, "n", n);
            break;
        }
        case ArgType::Boolean:
            out += boolean ? "b1;" : "b0;";
            break;
        case ArgType::Null:
            out += "z;";
            break;
        case ArgType::Array:
            out += "a";
            out += std::to_string(array.size());
            out.push_back('[');
            for (const auto & e : array) {
                const std::string c = e.canonical();
                out += std::to_string(c.size());
                out.push_back(':');
                out += c;
                out.push_back(';');
            }
            out.push_back(']');
            break;
        case ArgType::Object: {
            std::vector<const std::pair<std::string, ArgValue> *> sorted;
            sorted.reserve(object.size());
            for (const auto & kv : object) sorted.push_back(&kv);
            std::sort(sorted.begin(), sorted.end(),
                      [](const auto * a, const auto * b) { return a->first < b->first; });
            out += "o";
            out += std::to_string(sorted.size());
            out.push_back('{');
            for (const auto * kv : sorted) {
                out += std::to_string(kv->first.size());
                out.push_back(':');
                out += kv->first;
                out.push_back('=');
                const std::string c = kv->second.canonical();
                out += std::to_string(c.size());
                out.push_back(':');
                out += c;
                out.push_back(';');
            }
            out.push_back('}');
            break;
        }
        case ArgType::Any:
            out += "x;";
            break;
    }
    return out;
}

std::string ArgValue::to_json() const {
    switch (type) {
        case ArgType::String:
        case ArgType::Enum:
            return json_quote(text);
        case ArgType::Integer:
            return std::to_string(integer);
        case ArgType::Number:
            return format_double(number);
        case ArgType::Boolean:
            return boolean ? "true" : "false";
        case ArgType::Null:
            return "null";
        case ArgType::Array: {
            std::string out = "[";
            for (size_t i = 0; i < array.size(); ++i) {
                if (i > 0) out.push_back(',');
                out += array[i].to_json();
            }
            out.push_back(']');
            return out;
        }
        case ArgType::Object: {
            std::vector<const std::pair<std::string, ArgValue> *> sorted;
            sorted.reserve(object.size());
            for (const auto & kv : object) sorted.push_back(&kv);
            std::sort(sorted.begin(), sorted.end(),
                      [](const auto * a, const auto * b) { return a->first < b->first; });
            std::string out = "{";
            for (size_t i = 0; i < sorted.size(); ++i) {
                if (i > 0) out.push_back(',');
                out += json_quote(sorted[i]->first);
                out.push_back(':');
                out += sorted[i]->second.to_json();
            }
            out.push_back('}');
            return out;
        }
        case ArgType::Any:
            return "null";
    }
    return "null";
}

bool ArgValue::operator==(const ArgValue & other) const {
    if (type != other.type) return false;
    switch (type) {
        case ArgType::String:
        case ArgType::Enum:
            return text == other.text;
        case ArgType::Integer:
            return integer == other.integer;
        case ArgType::Number:
            return number == other.number;
        case ArgType::Boolean:
            return boolean == other.boolean;
        case ArgType::Null:
            return true;
        case ArgType::Array:
            return array == other.array;
        case ArgType::Object:
            return object == other.object;
        case ArgType::Any:
            return true;
    }
    return false;
}

// ===========================================================================
// 5. Schema validation + digest
// ===========================================================================

bool validate_specs(const std::vector<ToolSpec> & specs, std::string * why) {
    auto fail = [&](const std::string & msg) {
        if (why != nullptr) *why = msg;
        return false;
    };
    std::set<std::string> names;
    for (const auto & spec : specs) {
        if (!valid_tool_name(spec.name)) {
            return fail("invalid tool name");
        }
        if (!names.insert(spec.name).second) {
            return fail("duplicate tool name: " + spec.name);
        }
        if (spec.max_arguments == 0 || spec.max_arguments > kHardMaxArguments) {
            return fail("tool max_arguments out of range: " + spec.name);
        }
        if (spec.arguments.size() > spec.max_arguments ||
            spec.arguments.size() > kHardMaxArguments) {
            return fail("too many argument specs: " + spec.name);
        }
        std::set<std::string> arg_names;
        for (const auto & a : spec.arguments) {
            if (!valid_arg_name(a.name)) {
                return fail("invalid argument name in " + spec.name);
            }
            if (!arg_names.insert(a.name).second) {
                return fail("duplicate argument spec: " + a.name);
            }
            if (a.min_bytes > a.max_bytes || a.max_bytes > kHardMaxInputBytes) {
                return fail("invalid byte bounds on " + a.name);
            }
            if (a.min_integer > a.max_integer) {
                return fail("invalid integer bounds on " + a.name);
            }
            if (!std::isfinite(a.min_number) || !std::isfinite(a.max_number) ||
                a.min_number > a.max_number) {
                return fail("invalid number bounds on " + a.name);
            }
            if (a.min_items > a.max_items || a.max_items > kHardMaxArrayItems) {
                return fail("invalid item bounds on " + a.name);
            }
            if (a.type == ArgType::Enum && a.enum_values.empty()) {
                return fail("enum argument without values: " + a.name);
            }
            for (const auto & ev : a.enum_values) {
                if (ev.size() > a.max_bytes) {
                    return fail("enum value exceeds max_bytes: " + a.name);
                }
            }
        }
    }
    if (why != nullptr) why->clear();
    return true;
}

namespace {

void digest_field(std::string & out, std::string_view key, std::string_view value) {
    out += key;
    out.push_back('=');
    out += std::to_string(value.size());
    out.push_back(':');
    out.append(value.data(), value.size());
    out.push_back(';');
}

std::string spec_canonical(const ToolSpec & spec) {
    std::string out;
    digest_field(out, "name", spec.name);
    digest_field(out, "allow_unknown", spec.allow_unknown_arguments ? "1" : "0");
    digest_field(out, "max_arguments", std::to_string(spec.max_arguments));
    std::vector<const ArgumentSpec *> args;
    args.reserve(spec.arguments.size());
    for (const auto & a : spec.arguments) args.push_back(&a);
    std::sort(args.begin(), args.end(),
              [](const ArgumentSpec * a, const ArgumentSpec * b) { return a->name < b->name; });
    for (const auto * a : args) {
        digest_field(out, "arg", a->name);
        digest_field(out, "type", arg_type_name(a->type));
        digest_field(out, "item_type", arg_type_name(a->item_type));
        digest_field(out, "required", a->required ? "1" : "0");
        digest_field(out, "nullable", a->nullable ? "1" : "0");
        digest_field(out, "max_bytes", std::to_string(a->max_bytes));
        digest_field(out, "min_bytes", std::to_string(a->min_bytes));
        digest_field(out, "min_int", std::to_string(a->min_integer));
        digest_field(out, "max_int", std::to_string(a->max_integer));
        digest_field(out, "min_num", format_double(a->min_number));
        digest_field(out, "max_num", format_double(a->max_number));
        digest_field(out, "min_items", std::to_string(a->min_items));
        digest_field(out, "max_items", std::to_string(a->max_items));
        std::vector<std::string> enums = a->enum_values;
        std::sort(enums.begin(), enums.end());
        enums.erase(std::unique(enums.begin(), enums.end()), enums.end());
        for (const auto & e : enums) digest_field(out, "enum", e);
    }
    return out;
}

} // namespace

std::string schema_digest(const std::vector<ToolSpec> & specs) {
    std::vector<const ToolSpec *> sorted;
    sorted.reserve(specs.size());
    for (const auto & s : specs) sorted.push_back(&s);
    std::sort(sorted.begin(), sorted.end(),
              [](const ToolSpec * a, const ToolSpec * b) { return a->name < b->name; });
    std::string all = "schema-v1\n";
    for (const auto * s : sorted) {
        const std::string c = spec_canonical(*s);
        all += std::to_string(c.size());
        all.push_back(':');
        all += c;
        all.push_back(';');
    }
    return sha256_hex(all);
}

// ===========================================================================
// 6. JSON call classification and argument conversion
// ===========================================================================

namespace {

struct CallError {
    Code code = Code::Ok;
    std::string detail;
    std::string tool;
    size_t pos = 0;
    bool not_call = false;
};

struct RawCall {
    std::string tool;
    std::string id;
    bool has_id = false;
    JValue args;
    Format format = Format::Json;
    size_t start = 0;
    size_t end = 0;
};

JValue make_empty_object() {
    JValue v;
    v.type = JValue::Type::Object;
    return v;
}

const JValue * find_field(const JValue & obj, std::string_view key) {
    for (const auto & kv : obj.object) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

bool valid_config(const ParseConfig & cfg, std::string & why) {
    auto bad = [&](const std::string & msg) {
        why = msg;
        return false;
    };
    if (cfg.max_input_bytes == 0 || cfg.max_input_bytes > kHardMaxInputBytes)
        return bad("max_input_bytes out of range");
    if (cfg.max_calls == 0 || cfg.max_calls > kHardMaxCalls)
        return bad("max_calls out of range");
    if (cfg.max_depth == 0 || cfg.max_depth > kHardMaxDepth)
        return bad("max_depth out of range");
    if (cfg.max_string_bytes == 0 || cfg.max_string_bytes > kHardMaxStringBytes)
        return bad("max_string_bytes out of range");
    if (cfg.max_key_bytes == 0 || cfg.max_key_bytes > kHardMaxStringBytes)
        return bad("max_key_bytes out of range");
    if (cfg.max_object_fields == 0 || cfg.max_object_fields > kHardMaxObjectFields)
        return bad("max_object_fields out of range");
    if (cfg.max_array_items == 0 || cfg.max_array_items > kHardMaxArrayItems)
        return bad("max_array_items out of range");
    if (cfg.max_arguments == 0 || cfg.max_arguments > kHardMaxArguments)
        return bad("max_arguments out of range");
    if (cfg.max_number_bytes == 0 || cfg.max_number_bytes > kHardMaxNumberBytes)
        return bad("max_number_bytes out of range");
    why.clear();
    return true;
}

// Replace nested argument-string parse positions with the parent raw span so
// findings stay within the original input range.
bool extract_arguments(const JValue & value, const ParseConfig & cfg, JValue & out,
                       Code & code, std::string & detail, size_t & err_pos) {
    err_pos = 0;
    if (value.type == JValue::Type::Object) {
        out = value;
        return true;
    }
    if (value.type == JValue::Type::String) {
        const std::string_view trimmed = trim_ws(value.str);
        if (trimmed.empty()) {
            out = make_empty_object();
            out.start_pos = value.start_pos;
            out.end_pos = value.end_pos;
            return true;
        }
        JsonParser p;
        p.s = trimmed;
        p.cfg = &cfg;
        JValue parsed;
        JError err;
        if (!p.parse_document(parsed, err)) {
            code = err.code;
            detail = "arguments string: " + err.detail;
            err_pos = err.pos;
            return false;
        }
        if (parsed.type != JValue::Type::Object) {
            code = Code::RedInvalidArguments;
            detail = "arguments string is not a JSON object";
            return false;
        }
        set_tree_positions(parsed, value.start_pos, value.end_pos);
        out = std::move(parsed);
        return true;
    }
    code = Code::RedInvalidArguments;
    detail = "arguments must be an object or JSON object string";
    return false;
}

void check_unknown_keys(const JValue & obj, const std::vector<std::string> & allowed,
                        const std::string & context, CallError & err) {
    for (const auto & kv : obj.object) {
        bool ok = false;
        for (const auto & a : allowed) {
            if (kv.first == a) {
                ok = true;
                break;
            }
        }
        if (!ok) {
            err.code = Code::RedUnknownField;
            err.detail = context + " unknown field: " + kv.first;
            err.not_call = false;
            return;
        }
    }
}

bool parse_call_object(const JValue & obj, Format fmt, size_t start, size_t end,
                       const ParseConfig & cfg, RawCall & out, CallError & err) {
    if (obj.type != JValue::Type::Object) {
        err.code = Code::RedInvalidCallShape;
        err.detail = "call entry is not an object";
        return false;
    }
    const JValue * fn = find_field(obj, "function");
    const JValue * nm = find_field(obj, "name");
    const JValue * tl = find_field(obj, "tool");
    if (fn == nullptr && nm == nullptr && tl == nullptr) {
        err.not_call = true;
        return false;
    }
    out = RawCall();
    out.format = fmt;
    out.start = start;
    out.end = end;
    const JValue * args_val = nullptr;

    if (fn != nullptr) {
        if (nm != nullptr || tl != nullptr || find_field(obj, "arguments") != nullptr ||
            find_field(obj, "parameters") != nullptr) {
            err.code = Code::RedAmbiguousCall;
            err.detail = "function wrapper combined with direct call fields";
            return false;
        }
        check_unknown_keys(obj, {"id", "type", "function"}, "call", err);
        if (err.code != Code::Ok) return false;
        if (const JValue * tp = find_field(obj, "type")) {
            if (tp->type != JValue::Type::String || tp->str != "function") {
                err.code = Code::RedInvalidCallShape;
                err.detail = "unsupported call type";
                return false;
            }
        }
        if (const JValue * idv = find_field(obj, "id")) {
            if (idv->type != JValue::Type::String) {
                err.code = Code::RedInvalidCallId;
                err.detail = "call id must be a string";
                return false;
            }
            out.id = idv->str;
            out.has_id = true;
        }
        if (fn->type != JValue::Type::Object) {
            err.code = Code::RedInvalidCallShape;
            err.detail = "function must be an object";
            return false;
        }
        check_unknown_keys(*fn, {"name", "arguments", "parameters"}, "function", err);
        if (err.code != Code::Ok) return false;
        const JValue * fname = find_field(*fn, "name");
        if (fname == nullptr || fname->type != JValue::Type::String) {
            err.code = Code::RedInvalidCallShape;
            err.detail = "function.name must be a string";
            return false;
        }
        out.tool = fname->str;
        const JValue * a1 = find_field(*fn, "arguments");
        const JValue * a2 = find_field(*fn, "parameters");
        if (a1 != nullptr && a2 != nullptr) {
            err.code = Code::RedAmbiguousCall;
            err.detail = "both arguments and parameters present";
            return false;
        }
        args_val = (a1 != nullptr) ? a1 : a2;
    } else {
        if (nm != nullptr && tl != nullptr) {
            err.code = Code::RedAmbiguousCall;
            err.detail = "both name and tool present";
            return false;
        }
        check_unknown_keys(obj, {"id", "name", "tool", "arguments", "parameters"},
                           "call", err);
        if (err.code != Code::Ok) return false;
        const JValue * namev = (nm != nullptr) ? nm : tl;
        if (namev == nullptr || namev->type != JValue::Type::String) {
            err.code = Code::RedInvalidCallShape;
            err.detail = "call name must be a string";
            return false;
        }
        out.tool = namev->str;
        if (const JValue * idv = find_field(obj, "id")) {
            if (idv->type != JValue::Type::String) {
                err.code = Code::RedInvalidCallId;
                err.detail = "call id must be a string";
                return false;
            }
            out.id = idv->str;
            out.has_id = true;
        }
        const JValue * a1 = find_field(obj, "arguments");
        const JValue * a2 = find_field(obj, "parameters");
        if (a1 != nullptr && a2 != nullptr) {
            err.code = Code::RedAmbiguousCall;
            err.detail = "both arguments and parameters present";
            return false;
        }
        args_val = (a1 != nullptr) ? a1 : a2;
    }

    if (args_val == nullptr) {
        if (!cfg.allow_omitted_arguments) {
            err.code = Code::RedInvalidArguments;
            err.detail = "arguments missing";
            return false;
        }
        out.args = make_empty_object();
        out.args.start_pos = start;
        out.args.end_pos = end;
    } else {
        Code code = Code::Ok;
        std::string detail;
        size_t err_pos = 0;
        if (!extract_arguments(*args_val, cfg, out.args, code, detail, err_pos)) {
            err.code = code;
            err.detail = detail;
            err.pos = err_pos;
            return false;
        }
    }
    return true;
}

bool classify_json_root(const JValue & root, Format fmt, size_t start, size_t end,
                        const ParseConfig & cfg, std::vector<RawCall> & out,
                        CallError & err) {
    err = CallError();
    if (root.type == JValue::Type::Object) {
        const JValue * tc = find_field(root, "tool_calls");
        if (tc != nullptr) {
            const JValue * fn = find_field(root, "function");
            const JValue * nm = find_field(root, "name");
            const JValue * tl = find_field(root, "tool");
            if (fn != nullptr || nm != nullptr || tl != nullptr) {
                err.code = Code::RedAmbiguousCall;
                err.detail = "tool_calls wrapper combined with call fields";
                return false;
            }
            check_unknown_keys(root, {"tool_calls"}, "wrapper", err);
            if (err.code != Code::Ok) return false;
            if (tc->type != JValue::Type::Array || tc->array.empty()) {
                err.code = Code::RedInvalidCallShape;
                err.detail = "tool_calls must be a non-empty array";
                return false;
            }
            for (const auto & elem : tc->array) {
                RawCall rc;
                CallError e;
                if (!parse_call_object(elem, fmt, start, end, cfg, rc, e)) {
                    if (e.not_call) {
                        err.code = Code::RedInvalidCallShape;
                        err.detail = "tool_calls entry is not a call object";
                    } else {
                        err = e;
                    }
                    return false;
                }
                out.push_back(std::move(rc));
            }
            return true;
        }
        RawCall rc;
        if (!parse_call_object(root, fmt, start, end, cfg, rc, err)) {
            return false;
        }
        out.push_back(std::move(rc));
        return true;
    }
    if (root.type == JValue::Type::Array) {
        if (root.array.empty()) {
            err.not_call = true;
            return false;
        }
        std::vector<RawCall> tmp;
        for (const auto & elem : root.array) {
            RawCall rc;
            CallError e;
            if (!parse_call_object(elem, fmt, start, end, cfg, rc, e)) {
                if (e.not_call) {
                    err.not_call = true;
                    return false;
                }
                err = e;
                return false;
            }
            tmp.push_back(std::move(rc));
        }
        for (auto & rc : tmp) out.push_back(std::move(rc));
        return true;
    }
    err.not_call = true;
    return false;
}

bool parse_decimal_string(std::string_view s, double & out) {
    if (s.empty()) return false;
    size_t pos = 0;
    if (s[pos] == '-') {
        ++pos;
        if (pos >= s.size()) return false;
    }
    if (s[pos] == '0') {
        ++pos;
        if (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') return false;
    } else if (s[pos] >= '1' && s[pos] <= '9') {
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
    } else {
        return false;
    }
    if (pos < s.size() && s[pos] == '.') {
        ++pos;
        if (pos >= s.size() || !(s[pos] >= '0' && s[pos] <= '9')) return false;
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
    }
    if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
        ++pos;
        if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
        if (pos >= s.size() || !(s[pos] >= '0' && s[pos] <= '9')) return false;
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
    }
    if (pos != s.size()) return false;
    const auto res = std::from_chars(s.data(), s.data() + s.size(), out,
                                     std::chars_format::general);
    if (res.ec != std::errc() || res.ptr != s.data() + s.size() || !std::isfinite(out)) {
        return false;
    }
    return true;
}

bool parse_int_string(std::string_view s, int64_t & out) {
    if (s.empty()) return false;
    size_t pos = 0;
    if (s[pos] == '-') {
        ++pos;
        if (pos >= s.size()) return false;
    }
    if (s[pos] == '0') {
        ++pos;
        if (pos < s.size()) return false;
    } else if (s[pos] >= '1' && s[pos] <= '9') {
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
    } else {
        return false;
    }
    if (pos != s.size() || s.size() > 21u) return false;
    const auto res = std::from_chars(s.data(), s.data() + s.size(), out);
    return res.ec == std::errc() && res.ptr == s.data() + s.size();
}

bool scalar_to_string(const JValue & j, std::string & out) {
    switch (j.type) {
        case JValue::Type::String:
            out = j.str;
            return true;
        case JValue::Type::Number:
            out = j.is_int ? std::to_string(j.integer) : format_double(j.number);
            return true;
        case JValue::Type::Bool:
            out = j.boolean ? "true" : "false";
            return true;
        default:
            return false;
    }
}

bool convert_any(const JValue & j, const ParseConfig & cfg, int depth,
                 ArgValue & out, Code & code, std::string & detail) {
    if (depth > static_cast<int>(kHardMaxDepth)) {
        code = Code::RedDepthExceeded;
        detail = "argument nesting too deep";
        return false;
    }
    switch (j.type) {
        case JValue::Type::Null:
            out = ArgValue::make_null();
            return true;
        case JValue::Type::Bool:
            out = ArgValue::make_boolean(j.boolean);
            return true;
        case JValue::Type::Number:
            if (j.is_int) {
                out = ArgValue::make_integer(j.integer);
            } else if (j.int_overflow) {
                code = Code::RedValueOutOfRange;
                detail = "integer out of range";
                return false;
            } else {
                if (!std::isfinite(j.number)) {
                    code = Code::RedNumberInvalid;
                    detail = "non-finite number";
                    return false;
                }
                out = ArgValue::make_number(j.number);
            }
            return true;
        case JValue::Type::String:
            out = ArgValue::make_string(j.str);
            return true;
        case JValue::Type::Array: {
            if (j.array.size() > cfg.max_array_items ||
                j.array.size() > kHardMaxArrayItems) {
                code = Code::RedValueOutOfRange;
                detail = "array exceeds max_array_items";
                return false;
            }
            ArgValue a;
            a.type = ArgType::Array;
            for (const auto & e : j.array) {
                ArgValue ev;
                if (!convert_any(e, cfg, depth + 1, ev, code, detail)) return false;
                a.array.push_back(std::move(ev));
            }
            out = std::move(a);
            return true;
        }
        case JValue::Type::Object: {
            if (j.object.size() > cfg.max_object_fields ||
                j.object.size() > kHardMaxObjectFields) {
                code = Code::RedValueOutOfRange;
                detail = "object exceeds max_object_fields";
                return false;
            }
            ArgValue a;
            a.type = ArgType::Object;
            for (const auto & kv : j.object) {
                ArgValue ev;
                if (!convert_any(kv.second, cfg, depth + 1, ev, code, detail)) return false;
                a.object.emplace_back(kv.first, std::move(ev));
            }
            std::sort(a.object.begin(), a.object.end(),
                      [](const auto & x, const auto & y) { return x.first < y.first; });
            out = std::move(a);
            return true;
        }
    }
    code = Code::RedTypeMismatch;
    detail = "unsupported value";
    return false;
}

bool convert_with_spec(const JValue & j, const ArgumentSpec & spec, const ParseConfig & cfg,
                       int depth, ArgValue & out, Code & code, std::string & detail) {
    if (depth > static_cast<int>(kHardMaxDepth)) {
        code = Code::RedDepthExceeded;
        detail = "argument nesting too deep";
        return false;
    }
    const size_t max_bytes = std::min(spec.max_bytes, kHardMaxInputBytes);
    auto range_fail = [&](const std::string & msg) {
        code = Code::RedValueOutOfRange;
        detail = msg;
        return false;
    };
    auto type_fail = [&](const std::string & msg) {
        code = Code::RedTypeMismatch;
        detail = msg;
        return false;
    };

    if (j.type == JValue::Type::Null) {
        if (spec.type == ArgType::Null || spec.nullable) {
            out = ArgValue::make_null();
            return true;
        }
        return type_fail(std::string("expected ") + arg_type_name(spec.type) + " got null");
    }
    if (spec.type == ArgType::Any) {
        ArgValue v;
        if (!convert_any(j, cfg, depth, v, code, detail)) return false;
        const std::string js = v.to_json();
        if (js.size() > max_bytes) return range_fail("value exceeds max_bytes");
        out = std::move(v);
        return true;
    }
    switch (spec.type) {
        case ArgType::String:
        case ArgType::Enum: {
            std::string s;
            if (j.type == JValue::Type::String) {
                s = j.str;
            } else if (cfg.safe_coerce_scalars && scalar_to_string(j, s)) {
                // explicit non-eval scalar conversion
            } else {
                return type_fail(std::string("expected ") + arg_type_name(spec.type) +
                                 " got " + arg_type_name(
                                     j.type == JValue::Type::Bool ? ArgType::Boolean :
                                     j.type == JValue::Type::Number ? ArgType::Number :
                                     j.type == JValue::Type::Array ? ArgType::Array :
                                     j.type == JValue::Type::Object ? ArgType::Object :
                                     ArgType::Null));
            }
            if (s.size() > max_bytes) return range_fail("string exceeds max_bytes");
            if (s.size() < spec.min_bytes) return range_fail("string below min_bytes");
            if (spec.type == ArgType::Enum || !spec.enum_values.empty()) {
                bool found = false;
                for (const auto & ev : spec.enum_values) {
                    if (ev == s) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    code = Code::RedEnumMismatch;
                    detail = "value not in enum";
                    return false;
                }
            }
            out = (spec.type == ArgType::Enum) ? ArgValue::make_enum(s)
                                               : ArgValue::make_string(s);
            return true;
        }
        case ArgType::Integer: {
            int64_t v = 0;
            if (j.type == JValue::Type::Number) {
                if (j.int_overflow) return range_fail("integer out of int64 range");
                if (j.is_int) {
                    v = j.integer;
                } else if (cfg.safe_coerce_scalars && std::isfinite(j.number) &&
                           std::floor(j.number) == j.number &&
                           j.number >= static_cast<double>(std::numeric_limits<int64_t>::min()) &&
                           j.number <= static_cast<double>(std::numeric_limits<int64_t>::max())) {
                    v = static_cast<int64_t>(j.number);
                } else {
                    return type_fail("expected integer got non-integer number");
                }
            } else if (j.type == JValue::Type::String && cfg.safe_coerce_scalars) {
                if (!parse_int_string(j.str, v)) return type_fail("invalid integer string");
            } else {
                return type_fail("expected integer");
            }
            if (v < spec.min_integer || v > spec.max_integer) {
                return range_fail("integer out of range");
            }
            out = ArgValue::make_integer(v);
            return true;
        }
        case ArgType::Number: {
            double v = 0.0;
            if (j.type == JValue::Type::Number) {
                if (j.int_overflow) return range_fail("number out of range");
                v = j.is_int ? static_cast<double>(j.integer) : j.number;
            } else if (j.type == JValue::Type::String && cfg.safe_coerce_scalars) {
                if (!parse_decimal_string(j.str, v)) return type_fail("invalid number string");
            } else {
                return type_fail("expected number");
            }
            if (!std::isfinite(v)) {
                code = Code::RedNumberInvalid;
                detail = "non-finite number";
                return false;
            }
            if (v < spec.min_number || v > spec.max_number) {
                return range_fail("number out of range");
            }
            out = ArgValue::make_number(v);
            return true;
        }
        case ArgType::Boolean: {
            if (j.type == JValue::Type::Bool) {
                out = ArgValue::make_boolean(j.boolean);
                return true;
            }
            if (j.type == JValue::Type::String && cfg.safe_coerce_scalars) {
                if (j.str == "true") {
                    out = ArgValue::make_boolean(true);
                    return true;
                }
                if (j.str == "false") {
                    out = ArgValue::make_boolean(false);
                    return true;
                }
                return type_fail("invalid boolean string");
            }
            return type_fail("expected boolean");
        }
        case ArgType::Null:
            return type_fail("expected null");
        case ArgType::Array: {
            if (j.type != JValue::Type::Array) return type_fail("expected array");
            const size_t max_items = std::min(spec.max_items, kHardMaxArrayItems);
            if (j.array.size() > cfg.max_array_items || j.array.size() > max_items) {
                return range_fail("array exceeds max_items");
            }
            if (j.array.size() < spec.min_items) return range_fail("array below min_items");
            ArgValue a;
            a.type = ArgType::Array;
            ArgumentSpec item = spec;
            item.type = spec.item_type;
            item.required = true;
            item.nullable = false;
            for (const auto & e : j.array) {
                ArgValue ev;
                if (!convert_with_spec(e, item, cfg, depth + 1, ev, code, detail)) {
                    return false;
                }
                a.array.push_back(std::move(ev));
            }
            const std::string js = a.to_json();
            if (js.size() > max_bytes) return range_fail("array exceeds max_bytes");
            out = std::move(a);
            return true;
        }
        case ArgType::Object: {
            if (j.type != JValue::Type::Object) return type_fail("expected object");
            const size_t max_items = std::min(spec.max_items, kHardMaxObjectFields);
            if (j.object.size() > cfg.max_object_fields || j.object.size() > max_items) {
                return range_fail("object exceeds max_items");
            }
            if (j.object.size() < spec.min_items) return range_fail("object below min_items");
            ArgValue a;
            a.type = ArgType::Object;
            for (const auto & kv : j.object) {
                ArgValue ev;
                if (!convert_any(kv.second, cfg, depth + 1, ev, code, detail)) return false;
                a.object.emplace_back(kv.first, std::move(ev));
            }
            std::sort(a.object.begin(), a.object.end(),
                      [](const auto & x, const auto & y) { return x.first < y.first; });
            const std::string js = a.to_json();
            if (js.size() > max_bytes) return range_fail("object exceeds max_bytes");
            out = std::move(a);
            return true;
        }
        case ArgType::Any:
            return type_fail("unreachable");
    }
    return type_fail("unsupported type");
}

const ToolSpec * find_spec(const std::vector<ToolSpec> & specs, std::string_view name) {
    for (const auto & s : specs) {
        if (s.name == name) return &s;
    }
    return nullptr;
}

const ArgumentSpec * find_arg(const ToolSpec & spec, std::string_view name) {
    for (const auto & a : spec.arguments) {
        if (a.name == name) return &a;
    }
    return nullptr;
}

bool validate_single_call(const RawCall & raw, const std::vector<ToolSpec> & specs,
                          const ParseConfig & cfg, ToolCall & out, CallError & err) {
    err = CallError();
    if (!valid_tool_name(raw.tool)) {
        err.code = Code::RedInvalidCallShape;
        err.detail = "invalid tool name";
        return false;
    }
    if (raw.has_id && !valid_call_id(raw.id)) {
        err.code = Code::RedInvalidCallId;
        err.detail = "invalid call id";
        return false;
    }
    const ToolSpec * spec = find_spec(specs, raw.tool);
    if (spec == nullptr && cfg.require_known_tool) {
        err.code = Code::RedUnknownTool;
        err.detail = "unknown tool: " + raw.tool;
        return false;
    }
    if (raw.args.type != JValue::Type::Object) {
        err.code = Code::RedInvalidArguments;
        err.detail = "arguments must be an object";
        return false;
    }
    size_t max_args = std::min(cfg.max_arguments, kHardMaxArguments);
    if (spec != nullptr) {
        max_args = std::min(max_args, spec->max_arguments);
    }
    if (raw.args.object.size() > max_args) {
        err.code = Code::RedTooManyArguments;
        err.detail = "too many arguments";
        return false;
    }
    if (raw.args.object.size() > cfg.max_object_fields ||
        raw.args.object.size() > kHardMaxObjectFields) {
        err.code = Code::RedTooManyArguments;
        err.detail = "too many arguments";
        return false;
    }
    std::set<std::string> seen;
    std::vector<std::pair<std::string, ArgValue>> args;
    for (const auto & kv : raw.args.object) {
        if (!seen.insert(kv.first).second) {
            err.code = Code::RedDuplicateKey;
            err.detail = "duplicate argument: " + kv.first;
            return false;
        }
        if (!valid_arg_name(kv.first)) {
            err.code = Code::RedUnknownArgument;
            err.detail = "invalid argument name: " + kv.first;
            return false;
        }
        ArgumentSpec fallback;
        fallback.name = kv.first;
        fallback.type = ArgType::Any;
        fallback.required = false;
        fallback.max_bytes = std::min(cfg.max_input_bytes, kHardMaxInputBytes);
        const ArgumentSpec * as = spec != nullptr ? find_arg(*spec, kv.first) : nullptr;
        if (spec != nullptr && as == nullptr && !spec->allow_unknown_arguments) {
            err.code = Code::RedUnknownArgument;
            err.detail = "unknown argument: " + kv.first;
            return false;
        }
        const ArgumentSpec & use = as != nullptr ? *as : fallback;
        ArgValue val;
        Code code = Code::Ok;
        std::string detail;
        if (!convert_with_spec(kv.second, use, cfg, 0, val, code, detail)) {
            err.code = code;
            err.detail = "argument '" + kv.first + "': " + detail;
            return false;
        }
        args.emplace_back(kv.first, std::move(val));
    }
    if (spec != nullptr) {
        for (const auto & as : spec->arguments) {
            if (as.required && seen.find(as.name) == seen.end()) {
                err.code = Code::RedMissingArgument;
                err.detail = "missing required argument: " + as.name;
                return false;
            }
        }
    }
    std::sort(args.begin(), args.end(),
              [](const auto & a, const auto & b) { return a.first < b.first; });
    out = ToolCall();
    out.call_id = raw.has_id ? raw.id : "";
    out.tool = raw.tool;
    out.arguments = std::move(args);
    out.format = raw.format;
    out.source_start = raw.start;
    out.source_end = raw.end;
    out.canonical_arguments = canonical_arguments(out.arguments);
    out.call_digest = sha256_hex(raw.tool + "\n" + out.canonical_arguments);
    return true;
}

// ===========================================================================
// 7. Mixed-format extraction scanner
// ===========================================================================

bool looks_callish(std::string_view s, size_t pos) {
    const size_t n = s.size();
    const size_t lim = std::min(n, pos + 1200u);
    const std::string_view win = s.substr(pos, lim - pos);
    if (win.find("\"name") != std::string_view::npos ||
        win.find("\"tool") != std::string_view::npos ||
        win.find("\"function") != std::string_view::npos ||
        win.find("\"tool_calls") != std::string_view::npos ||
        win.find("'name") != std::string_view::npos ||
        win.find("'tool") != std::string_view::npos ||
        win.find("'function") != std::string_view::npos) {
        return true;
    }
    const bool loose_key = win.find("name") != std::string_view::npos ||
                           win.find("tool") != std::string_view::npos ||
                           win.find("function") != std::string_view::npos;
    return loose_key && win.find(':') != std::string_view::npos;
}

bool at_line_start_ws(std::string_view s, size_t pos) {
    if (pos > s.size()) return false;
    size_t i = pos;
    while (i > 0 && s[i - 1] != '\n') {
        const char c = s[i - 1];
        if (c != ' ' && c != '\t' && c != '\r') return false;
        --i;
    }
    return true;
}

size_t find_fence_close(std::string_view s, size_t from) {
    size_t p = from;
    while (p + 3 <= s.size()) {
        const size_t hit = s.find("```", p);
        if (hit == std::string_view::npos) return std::string_view::npos;
        if (at_line_start_ws(s, hit)) return hit;
        p = hit + 3;
    }
    return std::string_view::npos;
}

bool parse_keyword_args(std::string_view body, size_t base_offset, const ParseConfig & cfg,
                        JValue & out, Code & code, std::string & detail, size_t & err_rel) {
    out = make_empty_object();
    out.start_pos = 0;
    out.end_pos = body.size();
    size_t pos = 0;
    const size_t n = body.size();
    bool expect_arg = true;
    auto fail = [&](Code c, const std::string & d, size_t p) {
        code = c;
        detail = d;
        err_rel = base_offset + p;
        return false;
    };
    while (true) {
        while (pos < n && is_ascii_space(body[pos])) ++pos;
        if (pos >= n) {
            if (!expect_arg) break;
            if (!out.object.empty()) {
                return fail(Code::RedMalformedFunction, "trailing comma in arguments", pos);
            }
            break;
        }
        if (!expect_arg) {
            return fail(Code::RedMalformedFunction, "expected ',' in arguments", pos);
        }
        const size_t key_start = pos;
        if (!is_ident_start(body[pos])) {
            return fail(Code::RedMalformedFunction, "expected argument name", pos);
        }
        while (pos < n && (is_ident_char(body[pos]) || body[pos] == '-')) ++pos;
        const std::string key(body.substr(key_start, pos - key_start));
        if (!valid_arg_name(key)) {
            return fail(Code::RedMalformedFunction, "invalid argument name", key_start);
        }
        for (const auto & kv : out.object) {
            if (kv.first == key) {
                code = Code::RedDuplicateKey;
                detail = "duplicate argument: " + key;
                err_rel = base_offset + key_start;
                return false;
            }
        }
        while (pos < n && is_ascii_space(body[pos])) ++pos;
        if (pos >= n || body[pos] != '=') {
            return fail(Code::RedMalformedFunction, "expected '=' after argument name", pos);
        }
        ++pos;
        while (pos < n && is_ascii_space(body[pos])) ++pos;
        if (pos >= n) {
            return fail(Code::RedTruncatedInput, "truncated argument value", pos);
        }
        JValue val;
        const size_t val_start = pos;
        if (body[pos] == '\'') {
            ++pos;
            std::string str;
            bool closed = false;
            while (pos < n) {
                const char c = body[pos++];
                if (c == '\'') {
                    closed = true;
                    break;
                }
                if (c == '\\') {
                    if (pos >= n) {
                        return fail(Code::RedTruncatedInput, "truncated string escape", pos);
                    }
                    const char e = body[pos++];
                    switch (e) {
                        case '\'': str.push_back('\''); break;
                        case '\\': str.push_back('\\'); break;
                        case 'n': str.push_back('\n'); break;
                        case 'r': str.push_back('\r'); break;
                        case 't': str.push_back('\t'); break;
                        case '"': str.push_back('"'); break;
                        default: return fail(Code::RedMalformedJson, "invalid escape", pos);
                    }
                } else {
                    str.push_back(c);
                }
                if (str.size() > cfg.max_string_bytes) {
                    return fail(Code::RedLimitExceeded, "string exceeds max_string_bytes", pos);
                }
            }
            if (!closed) {
                return fail(Code::RedTruncatedInput, "unterminated string", pos);
            }
            val.type = JValue::Type::String;
            val.str = std::move(str);
            val.start_pos = val_start;
            val.end_pos = pos;
        } else {
            JsonParser vp;
            vp.s = body.substr(pos);
            vp.cfg = &cfg;
            JError e;
            size_t consumed = 0;
            bool ok = vp.parse_prefix(val, e, consumed);
            size_t after = pos + consumed;
            if (ok) {
                size_t probe = after;
                while (probe < n && is_ascii_space(body[probe])) ++probe;
                if (probe < n && body[probe] != ',') {
                    ok = false;
                }
            }
            if (!ok) {
                // A bare identifier is a safe string literal (no evaluation).
                if (is_ident_start(body[pos])) {
                    size_t q = pos;
                    while (q < n && body[q] != ',' && !is_ascii_space(body[q])) ++q;
                    if (q == pos) {
                        return fail(Code::RedMalformedFunction, "empty bare value", pos);
                    }
                    if (q - pos > cfg.max_string_bytes) {
                        return fail(Code::RedLimitExceeded, "string exceeds max_string_bytes", pos);
                    }
                    val = JValue();
                    val.type = JValue::Type::String;
                    val.str = std::string(body.substr(pos, q - pos));
                    val.start_pos = pos;
                    val.end_pos = q;
                    pos = q;
                } else if (e.code != Code::Ok) {
                    return fail(e.code, "argument value: " + e.detail, pos + e.pos);
                } else {
                    return fail(Code::RedMalformedFunction, "invalid argument value", pos);
                }
            } else {
                val.start_pos += pos;
                val.end_pos += pos;
                pos = after;
            }
        }
        out.object.emplace_back(key, std::move(val));
        if (out.object.size() > cfg.max_object_fields ||
            out.object.size() > kHardMaxObjectFields) {
            return fail(Code::RedLimitExceeded, "too many arguments", key_start);
        }
        while (pos < n && is_ascii_space(body[pos])) ++pos;
        if (pos >= n) break;
        if (body[pos] == ',') {
            ++pos;
            expect_arg = true;
            while (pos < n && is_ascii_space(body[pos])) ++pos;
            if (pos >= n) {
                return fail(Code::RedMalformedFunction, "trailing comma in arguments", pos);
            }
            continue;
        }
        return fail(Code::RedMalformedFunction, "expected ',' after argument value", pos);
    }
    code = Code::Ok;
    detail.clear();
    return true;
}

bool parse_tag_attrs(std::string_view attrs, std::string & name_out, std::string & detail) {
    name_out.clear();
    const std::string_view t = trim_ws(attrs);
    if (t.empty()) return true;
    size_t pos = 0;
    if (t.compare(0, 4, "name") != 0) {
        detail = "unsupported tag attribute";
        return false;
    }
    pos = 4;
    while (pos < t.size() && is_ascii_space(t[pos])) ++pos;
    if (pos >= t.size() || t[pos] != '=') {
        detail = "expected '=' in tag attribute";
        return false;
    }
    ++pos;
    while (pos < t.size() && is_ascii_space(t[pos])) ++pos;
    if (pos >= t.size() || (t[pos] != '"' && t[pos] != '\'')) {
        detail = "attribute value must be quoted";
        return false;
    }
    const char q = t[pos++];
    const size_t start = pos;
    while (pos < t.size() && t[pos] != q) ++pos;
    if (pos >= t.size()) {
        detail = "unterminated tag attribute";
        return false;
    }
    name_out = std::string(t.substr(start, pos - start));
    ++pos;
    while (pos < t.size() && is_ascii_space(t[pos])) ++pos;
    if (pos != t.size()) {
        detail = "extra tag attribute content";
        return false;
    }
    return true;
}

} // namespace

// ===========================================================================
// 8. Public canonical output / receipt
// ===========================================================================

std::string canonical_arguments(const std::vector<std::pair<std::string, ArgValue>> & args) {
    std::vector<const std::pair<std::string, ArgValue> *> sorted;
    sorted.reserve(args.size());
    for (const auto & kv : args) sorted.push_back(&kv);
    std::sort(sorted.begin(), sorted.end(),
              [](const auto * a, const auto * b) { return a->first < b->first; });
    std::string out;
    out += "o";
    out += std::to_string(sorted.size());
    out.push_back('{');
    for (const auto * kv : sorted) {
        out += std::to_string(kv->first.size());
        out.push_back(':');
        out += kv->first;
        out.push_back('=');
        const std::string c = kv->second.canonical();
        out += std::to_string(c.size());
        out.push_back(':');
        out += c;
        out.push_back(';');
    }
    out.push_back('}');
    return out;
}

std::string canonical_arguments_json(
    const std::vector<std::pair<std::string, ArgValue>> & args) {
    std::vector<const std::pair<std::string, ArgValue> *> sorted;
    sorted.reserve(args.size());
    for (const auto & kv : args) sorted.push_back(&kv);
    std::sort(sorted.begin(), sorted.end(),
              [](const auto * a, const auto * b) { return a->first < b->first; });
    std::string out = "{";
    for (size_t i = 0; i < sorted.size(); ++i) {
        if (i > 0) out.push_back(',');
        out += json_quote(sorted[i]->first);
        out.push_back(':');
        out += sorted[i]->second.to_json();
    }
    out.push_back('}');
    return out;
}

std::string canonical_call_json(const ToolCall & call) {
    std::string out = "{\"id\":";
    out += json_quote(call.call_id);
    out += ",\"name\":";
    out += json_quote(call.tool);
    out += ",\"arguments\":";
    out += canonical_arguments_json(call.arguments);
    out.push_back('}');
    return out;
}

std::string canonical_calls_json(const std::vector<ToolCall> & calls) {
    std::string out = "[";
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i > 0) out.push_back(',');
        out += canonical_call_json(calls[i]);
    }
    out.push_back(']');
    return out;
}

std::string make_quarantine_id(std::string_view kind, std::string_view signature,
                               std::string_view span_bytes) {
    std::string seed;
    seed += kind;
    seed.push_back(':');
    seed += signature;
    seed.push_back(':');
    seed += span_bytes;
    const std::string h = sha256_hex(seed);
    return "q-" + h.substr(0, 12);
}

std::string build_receipt_json(const ParseResult & r) {
    std::string out;
    out.reserve(512);
    out += "{\"version\":";
    out += std::to_string(kParserVersion);
    out += ",\"kind\":";
    out += json_quote(kind_name(r.kind));
    out += ",\"code\":";
    out += std::to_string(static_cast<int32_t>(r.code));
    out += ",\"reason\":";
    out += json_quote(r.reason.empty() ? code_name(r.code) : r.reason);
    out += ",\"partial\":";
    out += r.partial ? "true" : "false";
    out += ",\"quarantined\":";
    out += r.quarantined ? "true" : "false";
    out += ",\"input_bytes\":";
    out += std::to_string(r.input_bytes);
    out += ",\"input_sha256\":";
    out += json_quote(r.input_sha256);
    out += ",\"schema_sha256\":";
    out += json_quote(r.schema_sha256);
    out += ",\"canonical\":";
    out += json_quote(r.canonical);
    out += ",\"calls\":[";
    for (size_t i = 0; i < r.calls.size(); ++i) {
        const ToolCall & c = r.calls[i];
        if (i > 0) out.push_back(',');
        out += "{\"id\":";
        out += json_quote(c.call_id);
        out += ",\"tool\":";
        out += json_quote(c.tool);
        out += ",\"arguments\":";
        out += json_quote(canonical_arguments_json(c.arguments));
        out += ",\"canonical_arguments\":";
        out += json_quote(c.canonical_arguments);
        out += ",\"call_digest\":";
        out += json_quote(c.call_digest);
        out += ",\"format\":";
        out += json_quote(format_name(c.format));
        out += ",\"source_start\":";
        out += std::to_string(c.source_start);
        out += ",\"source_end\":";
        out += std::to_string(c.source_end);
        out.push_back('}');
    }
    out += "],\"text\":[";
    for (size_t i = 0; i < r.text.size(); ++i) {
        const TextSegment & t = r.text[i];
        if (i > 0) out.push_back(',');
        out += "{\"start\":";
        out += std::to_string(t.start);
        out += ",\"end\":";
        out += std::to_string(t.end);
        out += ",\"sha256\":";
        out += json_quote(sha256_hex(t.text));
        out.push_back('}');
    }
    out += "],\"rejected\":[";
    for (size_t i = 0; i < r.rejected.size(); ++i) {
        const RejectedCall & j = r.rejected[i];
        if (i > 0) out.push_back(',');
        out += "{\"tool\":";
        out += json_quote(j.tool);
        out += ",\"code\":";
        out += std::to_string(static_cast<int32_t>(j.code));
        out += ",\"reason\":";
        out += json_quote(j.reason.empty() ? code_name(j.code) : j.reason);
        out += ",\"detail\":";
        out += json_quote(j.detail);
        out += ",\"format\":";
        out += json_quote(format_name(j.format));
        out += ",\"position\":";
        out += std::to_string(j.position);
        out.push_back('}');
    }
    out += "],\"diagnostics\":[";
    for (size_t i = 0; i < r.diagnostics.size(); ++i) {
        const Diagnostic & d = r.diagnostics[i];
        if (i > 0) out.push_back(',');
        out += "{\"code\":";
        out += std::to_string(static_cast<int32_t>(d.code));
        out += ",\"reason\":";
        out += json_quote(d.reason.empty() ? code_name(d.code) : d.reason);
        out += ",\"detail\":";
        out += json_quote(d.detail);
        out += ",\"position\":";
        out += std::to_string(d.position);
        out.push_back('}');
    }
    out += "],\"findings\":[";
    for (size_t i = 0; i < r.findings.size(); ++i) {
        const SecurityFinding & f = r.findings[i];
        if (i > 0) out.push_back(',');
        out += "{\"kind\":";
        out += json_quote(f.kind);
        out += ",\"signature\":";
        out += json_quote(f.signature);
        out += ",\"start\":";
        out += std::to_string(f.start);
        out += ",\"end\":";
        out += std::to_string(f.end);
        out += ",\"span_sha256\":";
        out += json_quote(f.span_sha256);
        out += ",\"quarantine_id\":";
        out += json_quote(f.quarantine_id);
        out.push_back('}');
    }
    out += "],\"quarantine_ids\":[";
    for (size_t i = 0; i < r.quarantine_ids.size(); ++i) {
        if (i > 0) out.push_back(',');
        out += json_quote(r.quarantine_ids[i]);
    }
    out += "]}";
    return out;
}

bool verify_receipt(const ParseResult & result) {
    return verify_receipt_status(result) == "OK";
}

std::string verify_receipt_status(const ParseResult & result) {
    if (result.receipt_json.empty() || result.receipt_sha256.empty()) {
        return "NODATA:receipt-missing";
    }
    if (sha256_hex(result.receipt_json) != result.receipt_sha256) {
        return "RED:tamper-receipt";
    }
    if (build_receipt_json(result) != result.receipt_json) {
        return "RED:tamper-receipt";
    }
    return "OK";
}

// ===========================================================================
// 9. Main parse pipeline
// ===========================================================================

namespace {

void finalize_result(ParseResult & r) {
    r.reason = code_name(r.code);
    if (r.kind == Kind::Ok) {
        r.canonical = canonical_calls_json(r.calls);
    } else if (r.calls.empty()) {
        r.canonical.clear();
    } else {
        r.canonical = canonical_calls_json(r.calls);
    }
    r.receipt_json = build_receipt_json(r);
    r.receipt_sha256 = sha256_hex(r.receipt_json);
}

ParseResult fail_result(ParseResult r, Code code, const std::string & detail,
                        size_t position = 0) {
    r.kind = code_kind(code);
    r.code = code;
    r.reason = code_name(code);
    r.partial = false;
    r.calls.clear();
    r.canonical.clear();
    Diagnostic d;
    d.code = code;
    d.reason = code_name(code);
    d.detail = detail;
    d.position = position;
    if (r.diagnostics.size() < kHardMaxDiagnostics) {
        r.diagnostics.push_back(std::move(d));
    }
    finalize_result(r);
    return r;
}

void apply_security_rejection(ParseResult & r, std::vector<SecurityFinding> findings) {
    r.findings = dedupe_findings(std::move(findings));
    r.quarantined = !r.findings.empty();
    r.quarantine_ids.clear();
    for (const auto & f : r.findings) {
        if (!f.quarantine_id.empty()) r.quarantine_ids.push_back(f.quarantine_id);
    }
    std::sort(r.quarantine_ids.begin(), r.quarantine_ids.end());
    r.quarantine_ids.erase(std::unique(r.quarantine_ids.begin(), r.quarantine_ids.end()),
                           r.quarantine_ids.end());
    bool has_secret = false;
    bool has_injection = false;
    bool has_quarantine = false;
    for (const auto & f : r.findings) {
        if (f.kind == "secret") has_secret = true;
        else if (f.kind == "quarantine") has_quarantine = true;
        else has_injection = true;
    }
    Code code = Code::RedInjectionSuspected;
    if (has_secret) code = Code::RedSecretMaterial;
    else if (has_injection) code = Code::RedInjectionSuspected;
    else if (has_quarantine) code = Code::RedQuarantineMarker;
    r.kind = Kind::Red;
    r.code = code;
    r.reason = code_name(code);
    r.partial = false;
    r.calls.clear();
    r.text.clear();
    r.canonical.clear();
    r.rejected.clear();
    r.diagnostics.clear();
    Diagnostic d;
    d.code = code;
    d.reason = code_name(code);
    d.detail = "security scan rejected input";
    d.position = r.findings.empty() ? 0 : r.findings.front().start;
    r.diagnostics.push_back(std::move(d));
}

} // namespace

ParseResult parse_calls(std::string_view input, const std::vector<ToolSpec> & specs,
                        const ParseConfig & config) {
    ParseResult result;
    result.input_bytes = input.size();
    result.input_sha256 = sha256_hex(input);
    result.schema_sha256 = schema_digest(specs);

    std::string why;
    if (!valid_config(config, why)) {
        return fail_result(std::move(result), Code::RedInvalidConfig, why, 0);
    }
    if (!validate_specs(specs, &why)) {
        return fail_result(std::move(result), Code::RedInvalidSchema, why, 0);
    }
    if (input.empty()) {
        result.kind = Kind::NoData;
        result.code = Code::NoDataEmptyInput;
        finalize_result(result);
        return result;
    }
    if (input.size() > config.max_input_bytes) {
        return fail_result(std::move(result), Code::RedInputTooLarge,
                           "input exceeds max_input_bytes", input.size());
    }
    size_t bad_pos = 0;
    if (!validate_utf8(input, bad_pos)) {
        return fail_result(std::move(result), Code::RedInvalidUtf8, "invalid UTF-8", bad_pos);
    }

    std::vector<SecurityFinding> findings;
    // Pre-scan raw bytes for secrets, injection phrases, role markers,
    // quarantine markers and obfuscation. Active shell markers run on decoded
    // string values and text segments (never on markdown fence syntax).
    ParseConfig pre_cfg = config;
    pre_cfg.detect_active_content = false;
    scan_security(input, 0, pre_cfg, findings, false);
    if (!findings.empty()) {
        apply_security_rejection(result, std::move(findings));
        finalize_result(result);
        return result;
    }

    bool all_ws = true;
    for (char c : input) {
        if (!is_ascii_space(c)) {
            all_ws = false;
            break;
        }
    }
    if (all_ws) {
        result.kind = Kind::NoData;
        result.code = Code::NoDataNoToolCall;
        finalize_result(result);
        return result;
    }

    const std::string_view s = input;
    const size_t n = s.size();
    size_t i = 0;
    std::vector<RawCall> raw_calls;
    std::vector<CallError> raw_errors;
    std::vector<std::pair<size_t, size_t>> covered;
    bool abort_scan = false;

    auto record_error = [&](Code code, const std::string & detail, size_t pos,
                            const std::string & tool, Format fmt) {
        if (raw_errors.size() < kHardMaxDiagnostics) {
            CallError ce;
            ce.code = code;
            ce.detail = detail;
            ce.tool = tool;
            ce.pos = pos;
            raw_errors.push_back(ce);
        }
        if (!config.allow_partial) abort_scan = true;
        (void)fmt;
    };

    auto parse_json_at = [&](std::string_view payload, size_t base_offset, bool prefix,
                             JValue & out, JError & jerr, size_t & consumed) -> bool {
        JsonParser p;
        p.s = payload;
        p.cfg = &config;
        if (prefix) {
            size_t rel_end = 0;
            if (!p.parse_prefix(out, jerr, rel_end)) {
                consumed = rel_end;
                return false;
            }
            consumed = rel_end;
        } else {
            if (!p.parse_document(out, jerr)) {
                consumed = jerr.pos;
                return false;
            }
            consumed = payload.size();
        }
        (void)base_offset;
        return true;
    };

    while (i < n && !abort_scan) {
        // ---- XML-like tags ------------------------------------------------
        if (s[i] == '<') {
            std::string tag;
            if (s.compare(i, 10, "<tool_call") == 0 &&
                (i + 10 >= n || s[i + 10] == '>' || is_ascii_space(s[i + 10]))) {
                tag = "tool_call";
            } else if (s.compare(i, 14, "<function_call") == 0 &&
                       (i + 14 >= n || s[i + 14] == '>' || is_ascii_space(s[i + 14]))) {
                tag = "function_call";
            }
            if (!tag.empty()) {
                const Format fmt = Format::XmlTag;
                const size_t name_end = i + 1 + tag.size();
                const size_t open_gt = s.find('>', name_end);
                if (open_gt == std::string_view::npos) {
                    const size_t pos = i;
                    record_error(Code::RedTruncatedInput, "unclosed tag opener", pos, "", fmt);
                    covered.emplace_back(i, n);
                    i = n;
                    continue;
                }
                std::string attr_name;
                std::string attr_err;
                const std::string_view attrs = s.substr(name_end, open_gt - name_end);
                if (!parse_tag_attrs(attrs, attr_name, attr_err)) {
                    const size_t pos = i;
                    record_error(Code::RedMalformedTag, attr_err, pos, "", fmt);
                    covered.emplace_back(i, open_gt + 1);
                    i = open_gt + 1;
                    continue;
                }
                const std::string close_seq = "</" + tag + ">";
                const size_t close_pos = s.find(close_seq, open_gt + 1);
                if (close_pos == std::string_view::npos) {
                    const size_t pos = i;
                    record_error(Code::RedTruncatedInput, "unclosed <" + tag + ">", pos, "", fmt);
                    covered.emplace_back(i, n);
                    i = n;
                    continue;
                }
                const size_t content_start = open_gt + 1;
                const std::string_view content =
                    s.substr(content_start, close_pos - content_start);
                const size_t block_end = close_pos + close_seq.size();
                if (!attr_name.empty()) {
                    JValue args;
                    JError jerr;
                    size_t consumed = 0;
                    const std::string_view trimmed = trim_ws(content);
                    const size_t trimmed_off =
                        static_cast<size_t>(trimmed.data() - content.data());
                    if (trimmed.empty()) {
                        args = make_empty_object();
                        args.start_pos = 0;
                        args.end_pos = 0;
                    } else {
                        if (!parse_json_at(trimmed, content_start + trimmed_off, false, args,
                                           jerr, consumed)) {
                            record_error(jerr.code, jerr.detail,
                                         content_start + trimmed_off + jerr.pos,
                                         attr_name, fmt);
                            covered.emplace_back(i, block_end);
                            i = block_end;
                            continue;
                        }
                        if (args.type != JValue::Type::Object) {
                            record_error(Code::RedInvalidArguments,
                                         "tag args must be a JSON object",
                                         content_start, attr_name, fmt);
                            covered.emplace_back(i, block_end);
                            i = block_end;
                            continue;
                        }
                    }
                    scan_json_strings(args, content_start + trimmed_off, config, findings);
                    RawCall rc;
                    rc.tool = attr_name;
                    rc.args = std::move(args);
                    rc.format = fmt;
                    rc.start = i;
                    rc.end = block_end;
                    raw_calls.push_back(std::move(rc));
                    covered.emplace_back(i, block_end);
                    i = block_end;
                    continue;
                }
                if (trim_ws(content).empty()) {
                    record_error(Code::RedInvalidCallShape, "empty tag body", i, "", fmt);
                    covered.emplace_back(i, block_end);
                    i = block_end;
                    continue;
                }
                JValue root;
                JError jerr;
                size_t consumed = 0;
                if (!parse_json_at(content, content_start, false, root, jerr, consumed)) {
                    record_error(jerr.code, jerr.detail, content_start + jerr.pos, "", fmt);
                    covered.emplace_back(i, block_end);
                    i = block_end;
                    continue;
                }
                scan_json_strings(root, content_start, config, findings);
                std::vector<RawCall> calls;
                CallError ce;
                if (!classify_json_root(root, fmt, i, block_end, config, calls, ce)) {
                    if (ce.not_call) {
                        ce.code = Code::RedInvalidCallShape;
                        ce.detail = "tag body is not a call object";
                    }
                    record_error(ce.code, ce.detail, content_start, ce.tool, fmt);
                } else {
                    for (auto & rc : calls) raw_calls.push_back(std::move(rc));
                }
                covered.emplace_back(i, block_end);
                i = block_end;
                continue;
            }
        }

        // ---- [TOOL_CALLS] / <|python_tag|> markers ----------------------
        {
            std::string_view marker;
            if (s.compare(i, 12, "[TOOL_CALLS]") == 0) {
                marker = "[TOOL_CALLS]";
            } else if (s.compare(i, 14, "<|python_tag|>") == 0) {
                marker = "<|python_tag|>";
            }
            if (!marker.empty()) {
                const Format fmt = Format::ToolCallsMarker;
                size_t j = i + marker.size();
                while (j < n && is_ascii_space(s[j])) ++j;
                if (j >= n) {
                    record_error(Code::RedTruncatedInput, "marker without payload", i, "", fmt);
                    covered.emplace_back(i, n);
                    i = n;
                    continue;
                }
                JValue root;
                JError jerr;
                size_t consumed = 0;
                if (!parse_json_at(s.substr(j), j, true, root, jerr, consumed)) {
                    size_t adv = (jerr.pos == 0) ? 1 : jerr.pos;
                    const size_t end = std::min(n, j + adv);
                    record_error(jerr.code, jerr.detail, j + jerr.pos, "", fmt);
                    covered.emplace_back(i, std::max(i + 1, end));
                    i = std::max(i + 1, end);
                    continue;
                }
                const size_t abs_end = j + consumed;
                scan_json_strings(root, j, config, findings);
                std::vector<RawCall> calls;
                CallError ce;
                if (!classify_json_root(root, fmt, i, abs_end, config, calls, ce)) {
                    if (ce.not_call) {
                        ce.code = Code::RedInvalidCallShape;
                        ce.detail = "marker payload is not a call";
                    }
                    record_error(ce.code, ce.detail, j, ce.tool, fmt);
                    covered.emplace_back(i, abs_end);
                    i = abs_end;
                    continue;
                }
                for (auto & rc : calls) raw_calls.push_back(std::move(rc));
                covered.emplace_back(i, abs_end);
                i = abs_end;
                continue;
            }
        }

        // ---- Markdown fenced code blocks ----------------------------------
        if (s[i] == '`' && s.compare(i, 3, "```") == 0 && at_line_start_ws(s, i)) {
            const size_t nl = s.find('\n', i + 3);
            if (nl == std::string_view::npos) {
                record_error(Code::RedTruncatedInput, "unterminated code fence opener", i, "",
                             Format::FencedJson);
                covered.emplace_back(i, n);
                i = n;
                continue;
            }
            const std::string_view lang_line = trim_ws(s.substr(i + 3, nl - (i + 3)));
            std::string lang;
            for (size_t q = 0; q < lang_line.size(); ++q) {
                if (is_ascii_space(lang_line[q])) break;
                lang.push_back(lang_line[q]);
            }
            lang = to_lower_ascii(lang);
            const bool explicit_tool = (lang == "tool_call" || lang == "tool" ||
                                        lang == "function_call" || lang == "json-tool" ||
                                        lang == "tool_calls");
            if (lang != "json" && !lang.empty() && !explicit_tool) {
                // Not a tool payload; skip the whole fence as plain text.
                const size_t close = find_fence_close(s, nl + 1);
                if (close == std::string_view::npos) {
                    i = n;
                } else {
                    const size_t end_nl = s.find('\n', close + 3);
                    i = (end_nl == std::string_view::npos) ? n : end_nl + 1;
                }
                continue;
            }
            const size_t content_start = nl + 1;
            const size_t close = find_fence_close(s, content_start);
            if (close == std::string_view::npos) {
                record_error(Code::RedTruncatedInput, "unclosed code fence", i, "",
                             Format::FencedJson);
                covered.emplace_back(i, n);
                i = n;
                continue;
            }
            const size_t end_nl = s.find('\n', close + 3);
            const size_t block_end = (end_nl == std::string_view::npos) ? n : end_nl + 1;
            const std::string_view content = s.substr(content_start, close - content_start);
            if (trim_ws(content).empty()) {
                record_error(Code::RedInvalidCallShape, "empty fenced payload", i, "",
                             Format::FencedJson);
                covered.emplace_back(i, block_end);
                i = block_end;
                continue;
            }
            JValue root;
            JError jerr;
            size_t consumed = 0;
            if (!parse_json_at(content, content_start, false, root, jerr, consumed)) {
                record_error(jerr.code, jerr.detail, content_start + jerr.pos, "",
                             Format::FencedJson);
                covered.emplace_back(i, block_end);
                i = block_end;
                continue;
            }
            scan_json_strings(root, content_start, config, findings);
            std::vector<RawCall> calls;
            CallError ce;
            if (!classify_json_root(root, Format::FencedJson, i, block_end, config, calls, ce)) {
                if (ce.not_call) {
                    if (explicit_tool) {
                        record_error(Code::RedInvalidCallShape,
                                     "fenced payload is not a call", i, "", Format::FencedJson);
                        covered.emplace_back(i, block_end);
                    }
                    // Generic json fence that is not a call is treated as text.
                    i = block_end;
                    continue;
                }
                record_error(ce.code, ce.detail, content_start, ce.tool, Format::FencedJson);
                covered.emplace_back(i, block_end);
                i = block_end;
                continue;
            }
            for (auto & rc : calls) raw_calls.push_back(std::move(rc));
            covered.emplace_back(i, block_end);
            i = block_end;
            continue;
        }

        // ---- Bare JSON call object / array --------------------------------
        if ((s[i] == '{' || s[i] == '[') && looks_callish(s, i)) {
            const Format fmt = Format::Json;
            JValue root;
            JError jerr;
            size_t consumed = 0;
            if (!parse_json_at(s.substr(i), i, true, root, jerr, consumed)) {
                size_t adv = (jerr.pos == 0) ? 1 : jerr.pos;
                if (jerr.code == Code::RedTruncatedInput) adv = n - i;
                const size_t end = std::min(n, i + std::max<size_t>(1, adv));
                record_error(jerr.code, jerr.detail, i + jerr.pos, "", fmt);
                covered.emplace_back(i, end);
                i = end;
                continue;
            }
            const size_t abs_end = i + consumed;
            scan_json_strings(root, i, config, findings);
            std::vector<RawCall> calls;
            CallError ce;
            if (!classify_json_root(root, fmt, i, abs_end, config, calls, ce)) {
                if (ce.not_call) {
                    // Benign JSON data in prose: skip it as text.
                    i = abs_end;
                    continue;
                }
                record_error(ce.code, ce.detail, i + ce.pos, ce.tool, fmt);
                covered.emplace_back(i, abs_end);
                i = abs_end;
                continue;
            }
            for (auto & rc : calls) raw_calls.push_back(std::move(rc));
            covered.emplace_back(i, abs_end);
            i = abs_end;
            continue;
        }

        // ---- Function-style call  name(...) -------------------------------
        if (is_ident_start(s[i]) && (i == 0 || !is_name_char(s[i - 1]))) {
            size_t j = i;
            while (j < n && is_name_char(s[j])) ++j;
            if (j < n && s[j] == '(' && j - i <= kMaxToolNameBytes) {
                const std::string name(s.substr(i, j - i));
                if (valid_tool_name(name)) {
                    size_t k = j + 1;
                    int paren = 1;
                    char quote = 0;
                    bool esc = false;
                    bool closed = false;
                    while (k < n) {
                        const char c = s[k];
                        if (quote != 0) {
                            if (esc) esc = false;
                            else if (c == '\\') esc = true;
                            else if (c == quote) quote = 0;
                        } else if (c == '"' || c == '\'') {
                            quote = c;
                        } else if (c == '(') {
                            ++paren;
                        } else if (c == ')') {
                            --paren;
                            if (paren == 0) {
                                closed = true;
                                break;
                            }
                        }
                        ++k;
                    }
                    const std::string_view body =
                        s.substr(j + 1, (closed ? k : n) - (j + 1));
                    const std::string_view tbody = trim_ws(body);
                    bool has_eq = false;
                    for (size_t q = 0; q < tbody.size(); ++q) {
                        if (tbody[q] == '=') {
                            has_eq = true;
                            break;
                        }
                    }
                    const bool structured =
                        (!tbody.empty() &&
                         (tbody[0] == '{' || tbody[0] == '[' || has_eq));
                    const bool known = find_spec(specs, name) != nullptr;
                    if (!closed) {
                        if (known || structured) {
                            record_error(Code::RedTruncatedInput, "unclosed function call", i,
                                         name, Format::FunctionStyle);
                            covered.emplace_back(i, n);
                            i = n;
                            continue;
                        }
                        ++i;
                        continue;
                    }
                    if (!known && !structured) {
                        ++i;
                        continue;
                    }
                    const size_t body_start = j + 1;
                    const size_t tbody_off = static_cast<size_t>(tbody.data() - body.data());
                    const size_t tbody_abs = body_start + tbody_off;
                    JValue args;
                    Code code = Code::Ok;
                    std::string detail;
                    bool args_ok = true;
                    if (tbody.empty()) {
                        args = make_empty_object();
                        args.start_pos = 0;
                        args.end_pos = 0;
                    } else if (tbody[0] == '{') {
                        JError jerr;
                        size_t consumed = 0;
                        if (!parse_json_at(tbody, tbody_abs, false, args, jerr, consumed)) {
                            record_error(jerr.code, jerr.detail, tbody_abs + jerr.pos, name,
                                         Format::FunctionStyle);
                            args_ok = false;
                        } else if (args.type != JValue::Type::Object) {
                            record_error(Code::RedInvalidArguments,
                                         "function args must be an object", tbody_abs, name,
                                         Format::FunctionStyle);
                            args_ok = false;
                        }
                    } else if (tbody[0] == '[') {
                        record_error(Code::RedInvalidArguments,
                                     "function args must be an object", tbody_abs, name,
                                     Format::FunctionStyle);
                        args_ok = false;
                    } else {
                        size_t err_rel = 0;
                        if (!parse_keyword_args(tbody, 0, config, args, code, detail, err_rel)) {
                            record_error(code, detail, tbody_abs + err_rel, name,
                                         Format::FunctionStyle);
                            args_ok = false;
                        }
                    }
                    if (!args_ok) {
                        covered.emplace_back(i, k + 1);
                        i = k + 1;
                        continue;
                    }
                    scan_json_strings(args, tbody_abs, config, findings);
                    RawCall rc;
                    rc.tool = name;
                    rc.args = std::move(args);
                    rc.format = Format::FunctionStyle;
                    rc.start = i;
                    rc.end = k + 1;
                    raw_calls.push_back(std::move(rc));
                    covered.emplace_back(i, k + 1);
                    i = k + 1;
                    continue;
                }
            }
        }
        ++i;
    }

    // Build text segments from gaps not covered by candidates.
    std::sort(covered.begin(), covered.end(),
              [](const auto & a, const auto & b) {
                  if (a.first != b.first) return a.first < b.first;
                  return a.second < b.second;
              });
    std::vector<std::pair<size_t, size_t>> merged;
    for (const auto & r : covered) {
        const size_t a = std::min(r.first, n);
        const size_t b = std::min(r.second, n);
        if (b <= a) continue;
        if (!merged.empty() && a <= merged.back().second) {
            if (b > merged.back().second) merged.back().second = b;
        } else {
            merged.emplace_back(a, b);
        }
    }
    size_t cursor = 0;
    auto add_text_gap = [&](size_t a, size_t b) {
        if (b <= a) return;
        const std::string_view raw = s.substr(a, b - a);
        size_t lead = 0;
        const std::string_view t = trim_ws(raw, &lead);
        if (t.empty()) return;
        TextSegment seg;
        seg.start = a + lead;
        seg.end = seg.start + t.size();
        seg.text = std::string(t);
        seg.sha256 = sha256_hex(t);
        result.text.push_back(std::move(seg));
        scan_security(t, seg.start, config, findings, true);
    };
    for (const auto & r : merged) {
        add_text_gap(cursor, r.first);
        cursor = std::max(cursor, r.second);
    }
    add_text_gap(cursor, n);

    if (!findings.empty()) {
        apply_security_rejection(result, std::move(findings));
        finalize_result(result);
        return result;
    }

    if (!config.allow_plain_text && !result.text.empty()) {
        raw_errors.push_back(CallError{Code::RedInvalidCallShape, "plain text not allowed", "", 0, false});
        if (!config.allow_partial) abort_scan = true;
    }

    if (!abort_scan && raw_calls.empty() && raw_errors.empty()) {
        result.kind = Kind::NoData;
        result.code = Code::NoDataNoToolCall;
        finalize_result(result);
        return result;
    }

    // Structural errors: fail closed unless opt-in partial recovery is enabled.
    if (!raw_errors.empty() && !config.allow_partial) {
        result.kind = Kind::Red;
        result.code = raw_errors.front().code;
        result.reason = code_name(result.code);
        result.partial = false;
        result.diagnostics.clear();
        result.rejected.clear();
        for (const auto & e : raw_errors) {
            if (result.diagnostics.size() < kHardMaxDiagnostics) {
                Diagnostic d;
                d.code = e.code;
                d.reason = code_name(e.code);
                d.detail = e.detail;
                d.position = e.pos;
                result.diagnostics.push_back(std::move(d));
            }
            if (result.rejected.size() < kHardMaxDiagnostics) {
                RejectedCall rc;
                rc.tool = e.tool;
                rc.code = e.code;
                rc.reason = code_name(e.code);
                rc.detail = e.detail;
                rc.format = Format::Json;
                rc.position = e.pos;
                result.rejected.push_back(std::move(rc));
            }
        }
        result.calls.clear();
        result.canonical.clear();
        finalize_result(result);
        return result;
    }

    // ---- Validate schema, duplicates, caps and ids ------------------------
    std::set<std::string> emitted_ids;
    for (const auto & raw : raw_calls) {
        if (raw.has_id) emitted_ids.insert(raw.id);
    }
    std::set<std::string> used_ids = emitted_ids;
    std::set<std::string> accepted_emitted_ids;
    std::set<std::string> seen_calls;
    std::vector<ToolCall> validated;
    std::vector<RejectedCall> rejected;
    std::vector<Diagnostic> diagnostics;
    for (const auto & e : raw_errors) {
        if (diagnostics.size() < kHardMaxDiagnostics) {
            Diagnostic d;
            d.code = e.code;
            d.reason = code_name(e.code);
            d.detail = e.detail;
            d.position = e.pos;
            diagnostics.push_back(std::move(d));
        }
        if (rejected.size() < kHardMaxDiagnostics) {
            RejectedCall rc;
            rc.tool = e.tool;
            rc.code = e.code;
            rc.reason = code_name(e.code);
            rc.detail = e.detail;
            rc.format = Format::Json;
            rc.position = e.pos;
            rejected.push_back(std::move(rc));
        }
    }
    const size_t max_calls = std::min(config.max_calls, kHardMaxCalls);
    uint64_t auto_seq = 0;
    for (const auto & raw : raw_calls) {
        ToolCall tc;
        CallError ce;
        if (!validate_single_call(raw, specs, config, tc, ce)) {
            RejectedCall rc;
            rc.tool = raw.tool;
            rc.code = ce.code;
            rc.reason = code_name(ce.code);
            rc.detail = ce.detail;
            rc.format = raw.format;
            rc.position = raw.start;
            if (rejected.size() < kHardMaxDiagnostics) rejected.push_back(rc);
            if (diagnostics.size() < kHardMaxDiagnostics) {
                Diagnostic d;
                d.code = ce.code;
                d.reason = code_name(ce.code);
                d.detail = ce.detail;
                d.position = raw.start;
                diagnostics.push_back(std::move(d));
            }
            continue;
        }
        if (validated.size() >= max_calls) {
            RejectedCall rc;
            rc.tool = raw.tool;
            rc.code = Code::RedTooManyCalls;
            rc.reason = code_name(rc.code);
            rc.detail = "call count exceeds max_calls";
            rc.format = raw.format;
            rc.position = raw.start;
            if (rejected.size() < kHardMaxDiagnostics) rejected.push_back(rc);
            if (diagnostics.size() < kHardMaxDiagnostics) {
                Diagnostic d;
                d.code = rc.code;
                d.reason = rc.reason;
                d.detail = rc.detail;
                d.position = raw.start;
                diagnostics.push_back(std::move(d));
            }
            continue;
        }
        const std::string call_key = tc.tool + "\n" + tc.canonical_arguments;
        if (config.reject_duplicate_calls && seen_calls.find(call_key) != seen_calls.end()) {
            RejectedCall rc;
            rc.tool = raw.tool;
            rc.code = Code::RedDuplicateCall;
            rc.reason = code_name(rc.code);
            rc.detail = "duplicate call";
            rc.format = raw.format;
            rc.position = raw.start;
            if (rejected.size() < kHardMaxDiagnostics) rejected.push_back(rc);
            if (diagnostics.size() < kHardMaxDiagnostics) {
                Diagnostic d;
                d.code = rc.code;
                d.reason = rc.reason;
                d.detail = rc.detail;
                d.position = raw.start;
                diagnostics.push_back(std::move(d));
            }
            continue;
        }
        seen_calls.insert(call_key);
        if (raw.has_id) {
            if (!accepted_emitted_ids.insert(raw.id).second) {
                RejectedCall rc;
                rc.tool = raw.tool;
                rc.code = Code::RedDuplicateCallId;
                rc.reason = code_name(rc.code);
                rc.detail = "duplicate call id";
                rc.format = raw.format;
                rc.position = raw.start;
                if (rejected.size() < kHardMaxDiagnostics) rejected.push_back(rc);
                if (diagnostics.size() < kHardMaxDiagnostics) {
                    Diagnostic d;
                    d.code = rc.code;
                    d.reason = rc.reason;
                    d.detail = rc.detail;
                    d.position = raw.start;
                    diagnostics.push_back(std::move(d));
                }
                continue;
            }
            tc.call_id = raw.id;
        } else {
            std::string gen;
            do {
                gen = "call-" + std::to_string(auto_seq);
                ++auto_seq;
            } while (used_ids.count(gen) != 0);
            tc.call_id = gen;
            used_ids.insert(gen);
        }
        validated.push_back(std::move(tc));
    }

    result.diagnostics = std::move(diagnostics);
    result.rejected = std::move(rejected);
    if (!result.diagnostics.empty() || !result.rejected.empty()) {
        if (!config.allow_partial || validated.empty()) {
            result.kind = Kind::Red;
            result.code = !result.diagnostics.empty()
                              ? result.diagnostics.front().code
                              : result.rejected.front().code;
            result.reason = code_name(result.code);
            result.partial = false;
            result.calls.clear();
            result.canonical.clear();
        } else {
            result.kind = Kind::Red;
            result.code = Code::RedPartialFailure;
            result.reason = code_name(result.code);
            result.partial = true;
            result.calls = std::move(validated);
        }
        finalize_result(result);
        return result;
    }
    if (validated.empty()) {
        result.kind = Kind::NoData;
        result.code = Code::NoDataNoToolCall;
        finalize_result(result);
        return result;
    }
    result.kind = Kind::Ok;
    result.code = Code::Ok;
    result.reason = code_name(Code::Ok);
    result.partial = false;
    result.calls = std::move(validated);
    finalize_result(result);
    return result;
}

// ===========================================================================
// 10. Matched naive baseline control (deliberately weak)
// ===========================================================================

NaiveControlResult naive_extract_first_call(std::string_view input) {
    NaiveControlResult out;
    size_t p = input.find("\"name\"");
    size_t key_len = 6;
    if (p == std::string_view::npos) {
        p = input.find("\"tool\"");
        key_len = 6;
    }
    if (p == std::string_view::npos) {
        out.detail = "no name key substring";
        return out;
    }
    size_t q = p + key_len;
    while (q < input.size() && is_ascii_space(input[q])) ++q;
    if (q >= input.size() || input[q] != ':') {
        out.detail = "no colon after key";
        return out;
    }
    ++q;
    while (q < input.size() && is_ascii_space(input[q])) ++q;
    if (q >= input.size() || input[q] != '"') {
        out.detail = "name value not quoted";
        return out;
    }
    ++q;
    const size_t start = q;
    while (q < input.size() && input[q] != '"') ++q;
    if (q >= input.size()) {
        out.detail = "unterminated name";
        return out;
    }
    out.tool = std::string(input.substr(start, q - start));
    out.position = p;
    out.accepted = !out.tool.empty();
    out.detail = "substring-regex baseline accepted first call without validation";
    return out;
}

} // namespace tool_call_parser
} // namespace cyber_llama
