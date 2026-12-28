// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module session_snapshot; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#include "cyber_llama/session_snapshot.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace session_snapshot {

// ---------------------------------------------------------------------------
// Self-contained SHA-256 (FIPS 180-4)
// ---------------------------------------------------------------------------

namespace {

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

void sha256_compress(uint32_t state[8], const uint8_t block[64]) noexcept {
    static constexpr uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
        0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
        0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
        0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
        0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
        0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
        0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
        0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
        0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
        0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        const size_t o = static_cast<size_t>(i) * 4u;
        w[i] = (static_cast<uint32_t>(block[o]) << 24) |
               (static_cast<uint32_t>(block[o + 1]) << 16) |
               (static_cast<uint32_t>(block[o + 2]) << 8) |
               static_cast<uint32_t>(block[o + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 =
            rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 =
            rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state[0];
    uint32_t b = state[1];
    uint32_t c = state[2];
    uint32_t d = state[3];
    uint32_t e = state[4];
    uint32_t f = state[5];
    uint32_t g = state[6];
    uint32_t h = state[7];

    for (int i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + s1 + ch + k[i] + w[i];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = s0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

std::string sha256_hex_impl(std::string_view data) {
    uint32_t state[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                         0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};

    size_t pos = 0;
    while (data.size() - pos >= 64u) {
        const uint8_t *ptr = reinterpret_cast<const uint8_t *>(data.data() + pos);
        sha256_compress(state, ptr);
        pos += 64u;
    }

    std::array<uint8_t, 128> tail{};
    const size_t rem = data.size() - pos;
    for (size_t i = 0; i < rem; ++i) {
        tail[i] = static_cast<uint8_t>(data[pos + i]);
    }
    tail[rem] = 0x80u;
    const size_t tail_len = (rem + 1u + 8u <= 64u) ? 64u : 128u;
    const uint64_t bit_len = static_cast<uint64_t>(data.size()) * 8ull;
    for (int i = 0; i < 8; ++i) {
        tail[tail_len - 1u - static_cast<size_t>(i)] =
            static_cast<uint8_t>((bit_len >> (8u * static_cast<uint32_t>(i))) & 0xffu);
    }
    sha256_compress(state, tail.data());
    if (tail_len == 128u) {
        sha256_compress(state, tail.data() + 64u);
    }

    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(64u);
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            const uint32_t nibble = (state[i] >> (28u - 4u * static_cast<uint32_t>(j))) & 0xfu;
            out[static_cast<size_t>(i) * 8u + static_cast<size_t>(j)] = kHex[nibble];
        }
    }
    return out;
}

inline bool is_ascii_alpha_num(unsigned char c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

bool is_token_char(unsigned char c) noexcept {
    return is_ascii_alpha_num(c) || c == '-' || c == '_' || c == '.';
}

bool is_atom(std::string_view v) noexcept {
    if (v.empty()) {
        return false;
    }
    for (const char ch : v) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (!(is_ascii_alpha_num(c) || c == '_' || c == '-' || c == '.')) {
            return false;
        }
    }
    return true;
}

bool is_printable_ascii(std::string_view v) noexcept {
    for (const char ch : v) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (c < 0x20u || c > 0x7eu) {
            return false;
        }
    }
    return true;
}

char ascii_lower(char c) noexcept {
    if (c >= 'A' && c <= 'Z') {
        return static_cast<char>(c - 'A' + 'a');
    }
    return c;
}

bool contains_ci(std::string_view haystack, std::string_view needle) noexcept {
    if (needle.empty() || haystack.size() < needle.size()) {
        return false;
    }
    for (size_t i = 0; i + needle.size() <= haystack.size(); ++i) {
        bool match = true;
        for (size_t j = 0; j < needle.size(); ++j) {
            if (ascii_lower(haystack[i + j]) != ascii_lower(needle[j])) {
                match = false;
                break;
            }
        }
        if (match) {
            return true;
        }
    }
    return false;
}

bool has_token_run(std::string_view text, size_t start, size_t min_len) noexcept {
    size_t n = 0;
    for (size_t i = start; i < text.size(); ++i) {
        if (!is_token_char(static_cast<unsigned char>(text[i]))) {
            break;
        }
        ++n;
        if (n >= min_len) {
            return true;
        }
    }
    return false;
}

bool keyword_has_assignment(std::string_view text, std::string_view keyword) noexcept {
    if (keyword.empty() || text.size() < keyword.size()) {
        return false;
    }
    for (size_t i = 0; i + keyword.size() <= text.size(); ++i) {
        bool match = true;
        for (size_t j = 0; j < keyword.size(); ++j) {
            if (ascii_lower(text[i + j]) != ascii_lower(keyword[j])) {
                match = false;
                break;
            }
        }
        if (!match) {
            continue;
        }
        size_t p = i + keyword.size();
        while (p < text.size() && (text[p] == ' ' || text[p] == '\t')) {
            ++p;
        }
        if (p < text.size() && (text[p] == '=' || text[p] == ':')) {
            ++p;
            while (p < text.size() && (text[p] == ' ' || text[p] == '\t')) {
                ++p;
            }
            if (p >= text.size()) {
                return false;
            }
            const char v = text[p];
            if (v == ',' || v == '}' || v == ']') {
                return false;
            }
            if (v == '"' || v == '\'') {
                // Quoted value: non-empty and not whitespace-only.
                if (p + 1u < text.size() && text[p + 1u] != v &&
                    text[p + 1u] != ' ' && text[p + 1u] != '\t') {
                    return true;
                }
                return false;
            }
            return true;
        }
    }
    return false;
}

// --- JSON DOM ---------------------------------------------------------------

struct JsonValue {
    enum class Kind { Null, Bool, Uint, Int, String, Array, Object };

    Kind kind = Kind::Null;
    bool boolean = false;
    uint64_t u = 0;
    int64_t i = 0;
    std::string str;
    std::vector<JsonValue> arr;
    std::vector<std::pair<std::string, JsonValue>> obj;

    static JsonValue make_null() {
        JsonValue v;
        v.kind = Kind::Null;
        return v;
    }
    static JsonValue make_bool(bool b) {
        JsonValue v;
        v.kind = Kind::Bool;
        v.boolean = b;
        return v;
    }
    static JsonValue make_uint(uint64_t n) {
        JsonValue v;
        v.kind = Kind::Uint;
        v.u = n;
        return v;
    }
    static JsonValue make_int(int64_t n) {
        JsonValue v;
        v.kind = Kind::Int;
        v.i = n;
        return v;
    }
    static JsonValue make_string(std::string s) {
        JsonValue v;
        v.kind = Kind::String;
        v.str = std::move(s);
        return v;
    }
    static JsonValue make_array() {
        JsonValue v;
        v.kind = Kind::Array;
        return v;
    }
    static JsonValue make_object() {
        JsonValue v;
        v.kind = Kind::Object;
        return v;
    }
};

void object_add(JsonValue & obj, std::string key, JsonValue value) {
    obj.obj.emplace_back(std::move(key), std::move(value));
}

const JsonValue * find_member(const JsonValue & obj, std::string_view key) {
    for (const auto & kv : obj.obj) {
        if (kv.first == key) {
            return &kv.second;
        }
    }
    return nullptr;
}

// --- bounded strict JSON parser --------------------------------------------

class JsonParser {
public:
    JsonParser(std::string_view input, const Limits & limits)
        : in_(input), limits_(limits) {}

    bool parse(JsonValue & out, Status & status, std::string & detail) {
        skip_ws();
        if (pos_ >= in_.size()) {
            status = Status::RedTruncated;
            detail = "value";
            return false;
        }
        if (!parse_value(out, 1u)) {
            status = err_;
            detail = detail_;
            return false;
        }
        skip_ws();
        if (pos_ != in_.size()) {
            status = Status::RedMalformed;
            detail = "trailing";
            return false;
        }
        status = Status::Ok;
        detail.clear();
        return true;
    }

private:
    bool fail(Status s, std::string d) {
        if (err_ == Status::Ok) {
            err_ = s;
            detail_ = std::move(d);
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

    bool parse_value(JsonValue & out, uint32_t depth) {
        if (depth > limits_.max_depth) {
            return fail(Status::RedDepth, "json-depth");
        }
        if (pos_ >= in_.size()) {
            return fail(Status::RedTruncated, "value");
        }
        const char c = in_[pos_];
        if (c == '{') {
            return parse_object(out, depth);
        }
        if (c == '[') {
            return parse_array(out, depth);
        }
        if (c == '"') {
            out = JsonValue::make_string(std::string());
            return parse_string(out.str);
        }
        if (c == 't') {
            if (!consume_literal("true")) {
                return false;
            }
            out = JsonValue::make_bool(true);
            return true;
        }
        if (c == 'f') {
            if (!consume_literal("false")) {
                return false;
            }
            out = JsonValue::make_bool(false);
            return true;
        }
        if (c == 'n') {
            if (!consume_literal("null")) {
                return false;
            }
            out = JsonValue::make_null();
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number(out);
        }
        return fail(Status::RedMalformed, "value-token");
    }

    bool consume_literal(std::string_view lit) {
        const size_t remaining = in_.size() - pos_;
        if (remaining >= lit.size()) {
            if (in_.substr(pos_, lit.size()) == lit) {
                pos_ += lit.size();
                return true;
            }
            return fail(Status::RedMalformed, "literal");
        }
        if (lit.substr(0, remaining) == in_.substr(pos_)) {
            return fail(Status::RedTruncated, "literal");
        }
        return fail(Status::RedMalformed, "literal");
    }

    bool parse_object(JsonValue & out, uint32_t depth) {
        out = JsonValue::make_object();
        ++pos_; // '{'
        skip_ws();
        if (pos_ >= in_.size()) {
            return fail(Status::RedTruncated, "object");
        }
        if (in_[pos_] == '}') {
            ++pos_;
            return true;
        }
        for (;;) {
            skip_ws();
            if (pos_ >= in_.size()) {
                return fail(Status::RedTruncated, "object-key");
            }
            if (in_[pos_] != '"') {
                return fail(Status::RedMalformed, "object-key");
            }
            std::string key;
            if (!parse_string(key)) {
                return false;
            }
            skip_ws();
            if (pos_ >= in_.size()) {
                return fail(Status::RedTruncated, "object-colon");
            }
            if (in_[pos_] != ':') {
                return fail(Status::RedMalformed, "object-colon");
            }
            ++pos_;
            if (out.obj.size() >= limits_.max_keys_per_object) {
                return fail(Status::RedLimit, "object-keys");
            }
            for (const auto & kv : out.obj) {
                if (kv.first == key) {
                    return fail(Status::RedSchema, "duplicate-key:" + key);
                }
            }
            JsonValue value;
            if (!parse_value(value, depth + 1u)) {
                return false;
            }
            out.obj.emplace_back(std::move(key), std::move(value));
            skip_ws();
            if (pos_ >= in_.size()) {
                return fail(Status::RedTruncated, "object-end");
            }
            if (in_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (in_[pos_] == '}') {
                ++pos_;
                return true;
            }
            return fail(Status::RedMalformed, "object-separator");
        }
    }

    bool parse_array(JsonValue & out, uint32_t depth) {
        out = JsonValue::make_array();
        ++pos_; // '['
        skip_ws();
        if (pos_ >= in_.size()) {
            return fail(Status::RedTruncated, "array");
        }
        if (in_[pos_] == ']') {
            ++pos_;
            return true;
        }
        for (;;) {
            if (out.arr.size() >= limits_.max_array_items) {
                return fail(Status::RedLimit, "array-items");
            }
            JsonValue value;
            if (!parse_value(value, depth + 1u)) {
                return false;
            }
            out.arr.push_back(std::move(value));
            skip_ws();
            if (pos_ >= in_.size()) {
                return fail(Status::RedTruncated, "array-end");
            }
            if (in_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (in_[pos_] == ']') {
                ++pos_;
                return true;
            }
            return fail(Status::RedMalformed, "array-separator");
        }
    }

    static int hex_digit(char c) noexcept {
        if (c >= '0' && c <= '9') {
            return c - '0';
        }
        if (c >= 'a' && c <= 'f') {
            return c - 'a' + 10;
        }
        if (c >= 'A' && c <= 'F') {
            return c - 'A' + 10;
        }
        return -1;
    }

    bool parse_string(std::string & out) {
        out.clear();
        ++pos_; // opening quote
        for (;;) {
            if (pos_ >= in_.size()) {
                return fail(Status::RedTruncated, "string");
            }
            const unsigned char c = static_cast<unsigned char>(in_[pos_++]);
            if (c == '"') {
                return true;
            }
            if (c < 0x20u) {
                return fail(Status::RedMalformed, "string-control");
            }
            if (c >= 0x80u) {
                return fail(Status::RedMalformed, "non-ascii");
            }
            if (c == '\\') {
                if (pos_ >= in_.size()) {
                    return fail(Status::RedTruncated, "escape");
                }
                const char e = in_[pos_++];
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
                    if (in_.size() - pos_ < 4u) {
                        return fail(Status::RedTruncated, "unicode-escape");
                    }
                    uint32_t cp = 0;
                    for (int i = 0; i < 4; ++i) {
                        const int d = hex_digit(in_[pos_++]);
                        if (d < 0) {
                            return fail(Status::RedMalformed, "unicode-escape");
                        }
                        cp = (cp << 4) | static_cast<uint32_t>(d);
                    }
                    if (cp > 0x7fu) {
                        return fail(Status::RedMalformed, "non-ascii");
                    }
                    out.push_back(static_cast<char>(cp));
                    break;
                }
                default:
                    return fail(Status::RedMalformed, "escape");
                }
            } else {
                out.push_back(static_cast<char>(c));
            }
            if (out.size() > limits_.max_string_bytes) {
                return fail(Status::RedLimit, "string");
            }
        }
    }

    bool parse_number(JsonValue & out) {
        bool negative = false;
        if (in_[pos_] == '-') {
            negative = true;
            ++pos_;
            if (pos_ >= in_.size()) {
                return fail(Status::RedMalformed, "number");
            }
        }
        if (in_[pos_] < '0' || in_[pos_] > '9') {
            return fail(Status::RedMalformed, "number");
        }
        if (in_[pos_] == '0' && pos_ + 1u < in_.size() && in_[pos_ + 1u] >= '0' &&
            in_[pos_ + 1u] <= '9') {
            return fail(Status::RedMalformed, "number-leading-zero");
        }
        uint64_t magnitude = 0;
        while (pos_ < in_.size() && in_[pos_] >= '0' && in_[pos_] <= '9') {
            const uint64_t digit = static_cast<uint64_t>(in_[pos_] - '0');
            if (magnitude > (std::numeric_limits<uint64_t>::max() - digit) / 10ull) {
                return fail(Status::RedLimit, "number-overflow");
            }
            magnitude = magnitude * 10ull + digit;
            ++pos_;
        }
        if (pos_ < in_.size() &&
            (in_[pos_] == '.' || in_[pos_] == 'e' || in_[pos_] == 'E')) {
            return fail(Status::RedMalformed, "non-integer");
        }
        if (negative) {
            if (magnitude == 0ull) {
                return fail(Status::RedMalformed, "negative-zero");
            }
            const uint64_t int64_min_mag = 1ull << 63;
            if (magnitude > int64_min_mag) {
                return fail(Status::RedLimit, "number-overflow");
            }
            int64_t value = 0;
            if (magnitude == int64_min_mag) {
                value = std::numeric_limits<int64_t>::min();
            } else {
                value = -static_cast<int64_t>(magnitude);
            }
            out = JsonValue::make_int(value);
            return true;
        }
        out = JsonValue::make_uint(magnitude);
        return true;
    }

    std::string_view in_;
    const Limits & limits_;
    size_t pos_ = 0;
    Status err_ = Status::Ok;
    std::string detail_;
};

// --- canonical JSON writer --------------------------------------------------

class CanonicalWriter {
public:
    CanonicalWriter(size_t max_bytes, uint32_t max_depth)
        : max_bytes_(max_bytes), max_depth_(max_depth) {}

    bool write(const JsonValue & value) {
        out_.clear();
        err_ = Status::Ok;
        detail_.clear();
        return write_value(value, 1u);
    }

    const std::string & str() const noexcept { return out_; }
    Status status() const noexcept { return err_; }
    const std::string & detail() const noexcept { return detail_; }

private:
    bool fail(Status s, std::string d) {
        if (err_ == Status::Ok) {
            err_ = s;
            detail_ = std::move(d);
        }
        return false;
    }

    bool append(std::string_view s) {
        if (s.size() > max_bytes_ - std::min(out_.size(), max_bytes_)) {
            return fail(Status::RedLimit, "json-bytes");
        }
        out_.append(s.data(), s.size());
        return true;
    }

    bool append_char(char c) {
        if (out_.size() >= max_bytes_) {
            return fail(Status::RedLimit, "json-bytes");
        }
        out_.push_back(c);
        return true;
    }

    bool write_string(const std::string & s) {
        static constexpr char kHex[] = "0123456789abcdef";
        if (!append_char('"')) {
            return false;
        }
        for (const char ch : s) {
            const unsigned char c = static_cast<unsigned char>(ch);
            if (c == '"') {
                if (!append("\\\"")) return false;
            } else if (c == '\\') {
                if (!append("\\\\")) return false;
            } else if (c < 0x20u || c > 0x7eu) {
                char buf[6] = {'\\', 'u', '0', '0', kHex[(c >> 4) & 0xfu],
                               kHex[c & 0xfu]};
                if (!append(std::string_view(buf, 6u))) return false;
            } else {
                if (!append_char(static_cast<char>(c))) return false;
            }
        }
        return append_char('"');
    }

    bool write_value(const JsonValue & v, uint32_t depth) {
        if (depth > max_depth_) {
            return fail(Status::RedDepth, "json-depth");
        }
        switch (v.kind) {
        case JsonValue::Kind::Null:
            return append("null");
        case JsonValue::Kind::Bool:
            return append(v.boolean ? "true" : "false");
        case JsonValue::Kind::Uint:
            return append(std::to_string(v.u));
        case JsonValue::Kind::Int:
            return append(std::to_string(v.i));
        case JsonValue::Kind::String:
            return write_string(v.str);
        case JsonValue::Kind::Array: {
            if (!append_char('[')) return false;
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i != 0 && !append_char(',')) return false;
                if (!write_value(v.arr[i], depth + 1u)) return false;
            }
            return append_char(']');
        }
        case JsonValue::Kind::Object: {
            std::vector<const std::pair<std::string, JsonValue> *> entries;
            entries.reserve(v.obj.size());
            for (const auto & kv : v.obj) {
                entries.push_back(&kv);
            }
            std::sort(entries.begin(), entries.end(),
                      [](const auto * a, const auto * b) {
                          return a->first < b->first;
                      });
            if (!append_char('{')) return false;
            for (size_t i = 0; i < entries.size(); ++i) {
                if (i != 0 && !append_char(',')) return false;
                if (!write_string(entries[i]->first)) return false;
                if (!append_char(':')) return false;
                if (!write_value(entries[i]->second, depth + 1u)) return false;
            }
            return append_char('}');
        }
        }
        return fail(Status::RedMalformed, "json-kind");
    }

    size_t max_bytes_;
    uint32_t max_depth_;
    std::string out_;
    Status err_ = Status::Ok;
    std::string detail_;
};

// --- validation helpers -----------------------------------------------------

struct Err {
    Status status = Status::Ok;
    std::string detail;
};

bool set_err(Err & e, Status s, std::string d) {
    if (e.status == Status::Ok) {
        e.status = s;
        e.detail = std::move(d);
    }
    return false;
}

bool check_string(const std::string & v, const Limits & limits,
                  const char * path, Err & e) {
    if (v.size() > limits.max_string_bytes) {
        return set_err(e, Status::RedLimit, path);
    }
    if (!is_printable_ascii(v)) {
        return set_err(e, Status::RedSchema, path);
    }
    if (contains_secret(v)) {
        return set_err(e, Status::RedSecret, std::string(path) + ":secret");
    }
    return true;
}

bool check_atom(const std::string & v, const Limits & limits,
                const char * path, Err & e) {
    if (!check_string(v, limits, path, e)) {
        return false;
    }
    if (v.empty() || v.size() > 128u || !is_atom(v)) {
        return set_err(e, Status::RedSchema, path);
    }
    return true;
}

bool check_sha(const std::string & v, const char * path, Err & e) {
    if (!is_hex_sha256(v)) {
        return set_err(e, Status::RedSchema, path);
    }
    return true;
}

bool check_unique_id(const std::vector<std::string> & ids, const std::string & id,
                     const char * path, Err & e) {
    for (const auto & existing : ids) {
        if (existing == id) {
            return set_err(e, Status::RedSchema, std::string(path) + ":duplicate");
        }
    }
    return true;
}

bool id_in(const std::vector<std::string> & ids, const std::string & id) {
    for (const auto & existing : ids) {
        if (existing == id) {
            return true;
        }
    }
    return false;
}

bool allowed_anchor_kind(std::string_view kind) noexcept {
    return kind == "system" || kind == "anchor" || kind == "history" ||
           kind == "evidence" || kind == "tool" || kind == "scratch";
}

bool allowed_evidence_kind(std::string_view kind) noexcept {
    return kind == "anchor" || kind == "retrieval" || kind == "tool" ||
           kind == "synthetic";
}

ValidationResult validate_impl(const Snapshot & s, const Limits & limits) {
    auto fail = [](Status status, const std::string & detail) {
        ValidationResult r;
        r.status = status;
        r.reason = status_token(status);
        r.detail = detail;
        return r;
    };

    if (limits.max_depth < 6u) {
        return fail(Status::RedDepth, "schema-depth");
    }

    Err e;
    // Identity
    if (!check_atom(s.identity.tenant_id, limits, "identity.tenant_id", e) ||
        !check_atom(s.identity.session_id, limits, "identity.session_id", e) ||
        !check_atom(s.identity.owner_token, limits, "identity.owner_token", e)) {
        return fail(e.status, e.detail);
    }

    // Version vector
    if (!check_atom(s.versions.model_id, limits, "versions.model_id", e) ||
        !check_atom(s.versions.model_version, limits, "versions.model_version", e) ||
        !check_atom(s.versions.feature_version, limits, "versions.feature_version", e) ||
        !check_atom(s.versions.config_version, limits, "versions.config_version", e)) {
        return fail(e.status, e.detail);
    }

    // Turn state
    switch (s.turn.phase) {
    case TurnPhase::Idle:
    case TurnPhase::Generating:
    case TurnPhase::ToolPending:
    case TurnPhase::Completed:
    case TurnPhase::Failed:
        break;
    default:
        return fail(Status::RedSchema, "turn.state");
    }
    if (!check_string(s.turn.summary, limits, "turn.summary", e)) {
        return fail(e.status, e.detail);
    }

    // Context anchors + unique ids
    if (s.anchors.size() > limits.max_anchors) {
        return fail(Status::RedLimit, "anchors");
    }
    std::vector<std::string> anchor_ids;
    anchor_ids.reserve(s.anchors.size());
    for (size_t i = 0; i < s.anchors.size(); ++i) {
        const ContextAnchor & a = s.anchors[i];
        if (!check_atom(a.id, limits, "anchors.id", e) ||
            !check_string(a.kind, limits, "anchors.kind", e) ||
            !check_sha(a.content_sha256, "anchors.content_sha256", e)) {
            return fail(e.status, e.detail);
        }
        if (!allowed_anchor_kind(a.kind)) {
            return fail(Status::RedSchema, "anchors.kind");
        }
        if (!check_unique_id(anchor_ids, a.id, "anchors.id", e)) {
            return fail(e.status, e.detail);
        }
        anchor_ids.push_back(a.id);
    }

    // KV / prefix references and ownership
    if (!check_string(s.kv.owner, limits, "kv.owner", e)) {
        return fail(e.status, e.detail);
    }
    if (s.kv.owner.empty()) {
        return fail(Status::RedSchema, "kv.owner");
    }
    if (s.kv.owner != canonical_owner(s.identity)) {
        return fail(Status::RedCrossSession, "kv.owner");
    }
    if (s.kv.block_count > limits.max_blocks ||
        s.kv.block_hashes.size() > limits.max_blocks) {
        return fail(Status::RedLimit, "kv.block_hashes");
    }
    if (s.kv.block_count != s.kv.block_hashes.size()) {
        return fail(Status::RedSchema, "kv.block_count");
    }
    if (s.kv.block_count == 0u) {
        if (!s.kv.prefix_id.empty() || !s.kv.prefix_sha256.empty()) {
            return fail(Status::RedSchema, "kv.prefix");
        }
    } else {
        if (!check_atom(s.kv.prefix_id, limits, "kv.prefix_id", e) ||
            !check_sha(s.kv.prefix_sha256, "kv.prefix_sha256", e)) {
            return fail(e.status, e.detail);
        }
        for (const auto & h : s.kv.block_hashes) {
            if (!is_hex_sha256(h)) {
                return fail(Status::RedSchema, "kv.block_hashes");
            }
        }
        if (kv_prefix_digest(s.kv.prefix_id, s.kv.block_hashes) != s.kv.prefix_sha256) {
            return fail(Status::RedUnresolvedRef, "kv.prefix_sha256");
        }
    }

    // Hop / halt
    if (s.control.hop.max_hops == 0u || s.control.hop.max_hops > 65535u) {
        return fail(Status::RedSchema, "control.hop.max_hops");
    }
    if (s.control.hop.hop_index > s.control.hop.max_hops) {
        return fail(Status::RedSchema, "control.hop.hop_index");
    }
    if (!check_atom(s.control.hop.halt_reason, limits, "control.hop.halt_reason", e)) {
        if (s.control.hop.halt_reason.empty()) {
            e = Err{};
        } else {
            return fail(e.status, e.detail);
        }
    }
    if (s.control.hop.halted) {
        if (s.control.hop.halt_reason.empty()) {
            return fail(Status::RedSchema, "control.hop.halt_reason");
        }
    } else if (!s.control.hop.halt_reason.empty()) {
        return fail(Status::RedSchema, "control.hop.halt_reason");
    }

    // Steering
    if (s.control.steering.mode != "none" && s.control.steering.mode != "additive") {
        return fail(Status::RedSchema, "control.steering.mode");
    }
    if (s.control.steering.entries.size() > limits.max_steering) {
        return fail(Status::RedLimit, "control.steering.entries");
    }
    if (s.control.steering.mode == "none" && !s.control.steering.entries.empty()) {
        return fail(Status::RedSchema, "control.steering.entries");
    }
    for (size_t i = 0; i < s.control.steering.entries.size(); ++i) {
        const SteeringEntry & entry = s.control.steering.entries[i];
        if (!check_atom(entry.name, limits, "control.steering.name", e)) {
            return fail(e.status, e.detail);
        }
        if (entry.weight_milli < -1000 || entry.weight_milli > 1000) {
            return fail(Status::RedSchema, "control.steering.weight_milli");
        }
        if (i > 0u && !(s.control.steering.entries[i - 1u].name < entry.name)) {
            return fail(Status::RedSchema, "control.steering.order");
        }
    }

    // Evidence
    if (s.evidence.size() > limits.max_evidence) {
        return fail(Status::RedLimit, "evidence");
    }
    std::vector<std::string> evidence_ids;
    evidence_ids.reserve(s.evidence.size());
    for (const EvidenceRecord & ev : s.evidence) {
        if (!check_atom(ev.id, limits, "evidence.id", e) ||
            !check_string(ev.kind, limits, "evidence.kind", e) ||
            !check_sha(ev.source_sha256, "evidence.source_sha256", e)) {
            return fail(e.status, e.detail);
        }
        if (!allowed_evidence_kind(ev.kind)) {
            return fail(Status::RedSchema, "evidence.kind");
        }
        if (!check_unique_id(evidence_ids, ev.id, "evidence.id", e)) {
            return fail(e.status, e.detail);
        }
        evidence_ids.push_back(ev.id);
        if (!ev.anchor_id.empty()) {
            if (!check_atom(ev.anchor_id, limits, "evidence.anchor_id", e)) {
                return fail(e.status, e.detail);
            }
            if (!id_in(anchor_ids, ev.anchor_id)) {
                return fail(Status::RedUnresolvedRef, "evidence.anchor_id");
            }
        }
    }

    // Citations
    if (s.citations.size() > limits.max_citations) {
        return fail(Status::RedLimit, "citations");
    }
    std::vector<std::string> citation_ids;
    citation_ids.reserve(s.citations.size());
    for (const CitationRecord & c : s.citations) {
        if (!check_atom(c.id, limits, "citations.id", e) ||
            !check_atom(c.evidence_id, limits, "citations.evidence_id", e) ||
            !check_sha(c.quote_sha256, "citations.quote_sha256", e)) {
            return fail(e.status, e.detail);
        }
        if (!check_unique_id(citation_ids, c.id, "citations.id", e)) {
            return fail(e.status, e.detail);
        }
        citation_ids.push_back(c.id);
        if (!id_in(evidence_ids, c.evidence_id)) {
            return fail(Status::RedUnresolvedRef, "citations.evidence_id");
        }
        if (!c.anchor_id.empty()) {
            if (!check_atom(c.anchor_id, limits, "citations.anchor_id", e)) {
                return fail(e.status, e.detail);
            }
            if (!id_in(anchor_ids, c.anchor_id)) {
                return fail(Status::RedUnresolvedRef, "citations.anchor_id");
            }
        }
        if (c.end_byte < c.start_byte) {
            return fail(Status::RedSchema, "citations.range");
        }
    }

    // Tools / budgets
    if (s.tools.policy != "deny-all" && s.tools.policy != "allow-list") {
        return fail(Status::RedSchema, "tools.policy");
    }
    if (s.tools.allowed_tools.size() > limits.max_tools) {
        return fail(Status::RedLimit, "tools.allowed_tools");
    }
    for (size_t i = 0; i < s.tools.allowed_tools.size(); ++i) {
        if (!check_atom(s.tools.allowed_tools[i], limits, "tools.allowed_tools", e)) {
            return fail(e.status, e.detail);
        }
        if (i > 0u && !(s.tools.allowed_tools[i - 1u] < s.tools.allowed_tools[i])) {
            return fail(Status::RedSchema, "tools.order");
        }
    }
    if (s.tools.policy == "deny-all") {
        if (!s.tools.allowed_tools.empty()) {
            return fail(Status::RedSchema, "tools.allowed_tools");
        }
        if (s.tools.calls_used != 0u || s.tools.bytes_used != 0u) {
            return fail(Status::RedBudget, "tools.usage");
        }
    } else {
        if (s.tools.allowed_tools.empty()) {
            return fail(Status::RedSchema, "tools.allowed_tools");
        }
        if (s.tools.calls_used > s.tools.max_calls) {
            return fail(Status::RedBudget, "tools.calls");
        }
        if (s.tools.bytes_used > s.tools.max_bytes) {
            return fail(Status::RedBudget, "tools.bytes");
        }
    }

    // Redaction hygiene
    if (s.redaction.policy != "strict") {
        return fail(Status::RedSchema, "redaction.policy");
    }
    if (s.redaction.quarantine) {
        return fail(Status::RedSecret, "redaction.quarantine");
    }

    // Expiry consistency
    if (s.expiry.ttl_ticks == 0u) {
        if (s.expiry.expires_tick != 0u) {
            return fail(Status::RedSchema, "expiry.expires_tick");
        }
    } else {
        if (s.expiry.issued_tick >
            std::numeric_limits<uint64_t>::max() - s.expiry.ttl_ticks) {
            return fail(Status::RedSchema, "expiry.overflow");
        }
        if (s.expiry.expires_tick != s.expiry.issued_tick + s.expiry.ttl_ticks) {
            return fail(Status::RedSchema, "expiry.expires_tick");
        }
    }

    ValidationResult ok;
    ok.status = Status::Ok;
    ok.reason = "OK";
    return ok;
}

// --- schema extraction ------------------------------------------------------

struct ExtractCtx {
    const Limits & limits;
    Err err;

    bool fail(Status s, std::string d) { return set_err(err, s, std::move(d)); }
};

bool expect_object(const JsonValue & v, const char * path, ExtractCtx & ctx) {
    if (v.kind != JsonValue::Kind::Object) {
        return ctx.fail(Status::RedSchema, path);
    }
    return true;
}

bool check_keys(const JsonValue & obj, std::initializer_list<std::string_view> allowed,
                const char * path, ExtractCtx & ctx) {
    if (!expect_object(obj, path, ctx)) {
        return false;
    }
    for (const auto & kv : obj.obj) {
        bool found = false;
        for (const std::string_view key : allowed) {
            if (kv.first == key) {
                found = true;
                break;
            }
        }
        if (!found) {
            return ctx.fail(Status::RedSchema, std::string(path) + ".unknown:" + kv.first);
        }
    }
    return true;
}

bool get_string_member(const JsonValue & obj, const char * key, const char * path,
                       ExtractCtx & ctx, std::string & out) {
    const JsonValue * v = find_member(obj, key);
    if (v == nullptr) {
        return ctx.fail(Status::NoDataMissing, std::string(path) + "." + key);
    }
    if (v->kind != JsonValue::Kind::String) {
        return ctx.fail(Status::RedSchema, std::string(path) + "." + key);
    }
    out = v->str;
    return true;
}

bool get_uint_member(const JsonValue & obj, const char * key, const char * path,
                     ExtractCtx & ctx, uint64_t & out) {
    const JsonValue * v = find_member(obj, key);
    if (v == nullptr) {
        return ctx.fail(Status::NoDataMissing, std::string(path) + "." + key);
    }
    if (v->kind != JsonValue::Kind::Uint) {
        return ctx.fail(Status::RedSchema, std::string(path) + "." + key);
    }
    out = v->u;
    return true;
}

bool get_uint32_member(const JsonValue & obj, const char * key, const char * path,
                       ExtractCtx & ctx, uint32_t & out) {
    uint64_t value = 0;
    if (!get_uint_member(obj, key, path, ctx, value)) {
        return false;
    }
    if (value > std::numeric_limits<uint32_t>::max()) {
        return ctx.fail(Status::RedSchema, std::string(path) + "." + key);
    }
    out = static_cast<uint32_t>(value);
    return true;
}

bool get_int32_member(const JsonValue & obj, const char * key, const char * path,
                      ExtractCtx & ctx, int32_t & out) {
    const JsonValue * v = find_member(obj, key);
    if (v == nullptr) {
        return ctx.fail(Status::NoDataMissing, std::string(path) + "." + key);
    }
    int64_t value = 0;
    if (v->kind == JsonValue::Kind::Int) {
        value = v->i;
    } else if (v->kind == JsonValue::Kind::Uint) {
        if (v->u > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            return ctx.fail(Status::RedSchema, std::string(path) + "." + key);
        }
        value = static_cast<int64_t>(v->u);
    } else {
        return ctx.fail(Status::RedSchema, std::string(path) + "." + key);
    }
    if (value < std::numeric_limits<int32_t>::min() ||
        value > std::numeric_limits<int32_t>::max()) {
        return ctx.fail(Status::RedSchema, std::string(path) + "." + key);
    }
    out = static_cast<int32_t>(value);
    return true;
}

bool get_bool_member(const JsonValue & obj, const char * key, const char * path,
                     ExtractCtx & ctx, bool & out) {
    const JsonValue * v = find_member(obj, key);
    if (v == nullptr) {
        return ctx.fail(Status::NoDataMissing, std::string(path) + "." + key);
    }
    if (v->kind != JsonValue::Kind::Bool) {
        return ctx.fail(Status::RedSchema, std::string(path) + "." + key);
    }
    out = v->boolean;
    return true;
}

bool get_string_array_member(const JsonValue & obj, const char * key, const char * path,
                             ExtractCtx & ctx, size_t max_items,
                             std::vector<std::string> & out) {
    const JsonValue * v = find_member(obj, key);
    if (v == nullptr) {
        return ctx.fail(Status::NoDataMissing, std::string(path) + "." + key);
    }
    if (v->kind != JsonValue::Kind::Array) {
        return ctx.fail(Status::RedSchema, std::string(path) + "." + key);
    }
    if (v->arr.size() > max_items) {
        return ctx.fail(Status::RedLimit, std::string(path) + "." + key);
    }
    out.clear();
    out.reserve(v->arr.size());
    for (const JsonValue & item : v->arr) {
        if (item.kind != JsonValue::Kind::String) {
            return ctx.fail(Status::RedSchema, std::string(path) + "." + key);
        }
        out.push_back(item.str);
    }
    return true;
}

bool extract_identity(const JsonValue & root, ExtractCtx & ctx, SessionIdentity & out) {
    const JsonValue * v = find_member(root, "identity");
    if (v == nullptr) {
        return ctx.fail(Status::NoDataMissing, "identity");
    }
    if (!check_keys(*v, {"owner_token", "session_id", "tenant_id"}, "identity", ctx)) {
        return false;
    }
    return get_string_member(*v, "tenant_id", "identity", ctx, out.tenant_id) &&
           get_string_member(*v, "session_id", "identity", ctx, out.session_id) &&
           get_string_member(*v, "owner_token", "identity", ctx, out.owner_token);
}

bool extract_versions(const JsonValue & root, ExtractCtx & ctx, VersionVector & out) {
    const JsonValue * v = find_member(root, "versions");
    if (v == nullptr) {
        return ctx.fail(Status::NoDataMissing, "versions");
    }
    if (!check_keys(*v, {"config_version", "feature_version", "model_id", "model_version"},
                    "versions", ctx)) {
        return false;
    }
    return get_string_member(*v, "model_id", "versions", ctx, out.model_id) &&
           get_string_member(*v, "model_version", "versions", ctx, out.model_version) &&
           get_string_member(*v, "feature_version", "versions", ctx, out.feature_version) &&
           get_string_member(*v, "config_version", "versions", ctx, out.config_version);
}

bool extract_turn(const JsonValue & root, ExtractCtx & ctx, TurnState & out) {
    const JsonValue * v = find_member(root, "turn");
    if (v == nullptr) {
        return ctx.fail(Status::NoDataMissing, "turn");
    }
    if (!check_keys(*v, {"assistant_turns", "last_event_seq", "state", "summary",
                         "tool_turns", "turn_index", "user_turns"},
                    "turn", ctx)) {
        return false;
    }
    std::string state_name;
    if (!get_uint_member(*v, "turn_index", "turn", ctx, out.turn_index) ||
        !get_string_member(*v, "state", "turn", ctx, state_name) ||
        !get_string_member(*v, "summary", "turn", ctx, out.summary) ||
        !get_uint_member(*v, "user_turns", "turn", ctx, out.user_turns) ||
        !get_uint_member(*v, "assistant_turns", "turn", ctx, out.assistant_turns) ||
        !get_uint_member(*v, "tool_turns", "turn", ctx, out.tool_turns) ||
        !get_uint_member(*v, "last_event_seq", "turn", ctx, out.last_event_seq)) {
        return false;
    }
    if (!parse_turn_phase(state_name, &out.phase)) {
        return ctx.fail(Status::RedSchema, "turn.state");
    }
    return true;
}

bool extract_anchors(const JsonValue & root, ExtractCtx & ctx,
                     std::vector<ContextAnchor> & out) {
    const JsonValue * v = find_member(root, "anchors");
    if (v == nullptr) {
        return ctx.fail(Status::NoDataMissing, "anchors");
    }
    if (v->kind != JsonValue::Kind::Array) {
        return ctx.fail(Status::RedSchema, "anchors");
    }
    if (v->arr.size() > ctx.limits.max_anchors) {
        return ctx.fail(Status::RedLimit, "anchors");
    }
    out.clear();
    out.reserve(v->arr.size());
    for (const JsonValue & item : v->arr) {
        if (!check_keys(item, {"content_sha256", "id", "kind", "pinned", "redacted",
                               "seq", "tokens"},
                        "anchors", ctx)) {
            return false;
        }
        ContextAnchor a;
        if (!get_string_member(item, "id", "anchors", ctx, a.id) ||
            !get_string_member(item, "kind", "anchors", ctx, a.kind) ||
            !get_string_member(item, "content_sha256", "anchors", ctx, a.content_sha256) ||
            !get_uint_member(item, "seq", "anchors", ctx, a.seq) ||
            !get_uint_member(item, "tokens", "anchors", ctx, a.tokens) ||
            !get_bool_member(item, "pinned", "anchors", ctx, a.pinned) ||
            !get_bool_member(item, "redacted", "anchors", ctx, a.redacted)) {
            return false;
        }
        out.push_back(std::move(a));
    }
    return true;
}

bool extract_kv(const JsonValue & root, ExtractCtx & ctx, KvState & out) {
    const JsonValue * v = find_member(root, "kv");
    if (v == nullptr) {
        return ctx.fail(Status::NoDataMissing, "kv");
    }
    if (!check_keys(*v, {"block_count", "block_hashes", "generation", "owner",
                         "prefix_id", "prefix_sha256"},
                    "kv", ctx)) {
        return false;
    }
    return get_string_member(*v, "owner", "kv", ctx, out.owner) &&
           get_string_member(*v, "prefix_id", "kv", ctx, out.prefix_id) &&
           get_string_member(*v, "prefix_sha256", "kv", ctx, out.prefix_sha256) &&
           get_uint_member(*v, "generation", "kv", ctx, out.generation) &&
           get_uint_member(*v, "block_count", "kv", ctx, out.block_count) &&
           get_string_array_member(*v, "block_hashes", "kv", ctx,
                                   ctx.limits.max_blocks, out.block_hashes);
}

bool extract_control(const JsonValue & root, ExtractCtx & ctx, ControlState & out) {
    const JsonValue * v = find_member(root, "control");
    if (v == nullptr) {
        return ctx.fail(Status::NoDataMissing, "control");
    }
    if (!check_keys(*v, {"hop", "steering"}, "control", ctx)) {
        return false;
    }

    const JsonValue * hop = find_member(*v, "hop");
    if (hop == nullptr) {
        return ctx.fail(Status::NoDataMissing, "control.hop");
    }
    if (!check_keys(*hop, {"halt_reason", "halted", "hop_index", "max_hops"},
                    "control.hop", ctx)) {
        return false;
    }
    if (!get_uint32_member(*hop, "hop_index", "control.hop", ctx, out.hop.hop_index) ||
        !get_uint32_member(*hop, "max_hops", "control.hop", ctx, out.hop.max_hops) ||
        !get_bool_member(*hop, "halted", "control.hop", ctx, out.hop.halted) ||
        !get_string_member(*hop, "halt_reason", "control.hop", ctx,
                           out.hop.halt_reason)) {
        return false;
    }

    const JsonValue * steering = find_member(*v, "steering");
    if (steering == nullptr) {
        return ctx.fail(Status::NoDataMissing, "control.steering");
    }
    if (!check_keys(*steering, {"entries", "mode"}, "control.steering", ctx)) {
        return false;
    }
    if (!get_string_member(*steering, "mode", "control.steering", ctx,
                           out.steering.mode)) {
        return false;
    }
    const JsonValue * entries = find_member(*steering, "entries");
    if (entries == nullptr) {
        return ctx.fail(Status::NoDataMissing, "control.steering.entries");
    }
    if (entries->kind != JsonValue::Kind::Array) {
        return ctx.fail(Status::RedSchema, "control.steering.entries");
    }
    if (entries->arr.size() > ctx.limits.max_steering) {
        return ctx.fail(Status::RedLimit, "control.steering.entries");
    }
    out.steering.entries.clear();
    out.steering.entries.reserve(entries->arr.size());
    for (const JsonValue & item : entries->arr) {
        if (!check_keys(item, {"name", "weight_milli"}, "control.steering.entries",
                        ctx)) {
            return false;
        }
        SteeringEntry entry;
        if (!get_string_member(item, "name", "control.steering.entries", ctx,
                               entry.name) ||
            !get_int32_member(item, "weight_milli", "control.steering.entries", ctx,
                              entry.weight_milli)) {
            return false;
        }
        out.steering.entries.push_back(std::move(entry));
    }
    return true;
}

bool extract_evidence(const JsonValue & root, ExtractCtx & ctx,
                      std::vector<EvidenceRecord> & out) {
    const JsonValue * v = find_member(root, "evidence");
    if (v == nullptr) {
        return ctx.fail(Status::NoDataMissing, "evidence");
    }
    if (v->kind != JsonValue::Kind::Array) {
        return ctx.fail(Status::RedSchema, "evidence");
    }
    if (v->arr.size() > ctx.limits.max_evidence) {
        return ctx.fail(Status::RedLimit, "evidence");
    }
    out.clear();
    out.reserve(v->arr.size());
    for (const JsonValue & item : v->arr) {
        if (!check_keys(item, {"anchor_id", "id", "kind", "rank", "source_sha256"},
                        "evidence", ctx)) {
            return false;
        }
        EvidenceRecord ev;
        if (!get_string_member(item, "id", "evidence", ctx, ev.id) ||
            !get_string_member(item, "kind", "evidence", ctx, ev.kind) ||
            !get_string_member(item, "source_sha256", "evidence", ctx,
                               ev.source_sha256) ||
            !get_string_member(item, "anchor_id", "evidence", ctx, ev.anchor_id) ||
            !get_uint_member(item, "rank", "evidence", ctx, ev.rank)) {
            return false;
        }
        out.push_back(std::move(ev));
    }
    return true;
}

bool extract_citations(const JsonValue & root, ExtractCtx & ctx,
                       std::vector<CitationRecord> & out) {
    const JsonValue * v = find_member(root, "citations");
    if (v == nullptr) {
        return ctx.fail(Status::NoDataMissing, "citations");
    }
    if (v->kind != JsonValue::Kind::Array) {
        return ctx.fail(Status::RedSchema, "citations");
    }
    if (v->arr.size() > ctx.limits.max_citations) {
        return ctx.fail(Status::RedLimit, "citations");
    }
    out.clear();
    out.reserve(v->arr.size());
    for (const JsonValue & item : v->arr) {
        if (!check_keys(item, {"anchor_id", "end_byte", "evidence_id", "id",
                               "quote_sha256", "start_byte"},
                        "citations", ctx)) {
            return false;
        }
        CitationRecord c;
        if (!get_string_member(item, "id", "citations", ctx, c.id) ||
            !get_string_member(item, "evidence_id", "citations", ctx,
                               c.evidence_id) ||
            !get_string_member(item, "anchor_id", "citations", ctx, c.anchor_id) ||
            !get_uint_member(item, "start_byte", "citations", ctx, c.start_byte) ||
            !get_uint_member(item, "end_byte", "citations", ctx, c.end_byte) ||
            !get_string_member(item, "quote_sha256", "citations", ctx,
                               c.quote_sha256)) {
            return false;
        }
        out.push_back(std::move(c));
    }
    return true;
}

bool extract_tools(const JsonValue & root, ExtractCtx & ctx, ToolBudgetState & out) {
    const JsonValue * v = find_member(root, "tools");
    if (v == nullptr) {
        return ctx.fail(Status::NoDataMissing, "tools");
    }
    if (!check_keys(*v, {"allowed_tools", "bytes_used", "calls_used", "max_bytes",
                         "max_calls", "policy"},
                    "tools", ctx)) {
        return false;
    }
    return get_string_member(*v, "policy", "tools", ctx, out.policy) &&
           get_string_array_member(*v, "allowed_tools", "tools", ctx,
                                   ctx.limits.max_tools, out.allowed_tools) &&
           get_uint_member(*v, "max_calls", "tools", ctx, out.max_calls) &&
           get_uint_member(*v, "calls_used", "tools", ctx, out.calls_used) &&
           get_uint_member(*v, "max_bytes", "tools", ctx, out.max_bytes) &&
           get_uint_member(*v, "bytes_used", "tools", ctx, out.bytes_used);
}

bool extract_redaction(const JsonValue & root, ExtractCtx & ctx, RedactionState & out) {
    const JsonValue * v = find_member(root, "redaction");
    if (v == nullptr) {
        return ctx.fail(Status::NoDataMissing, "redaction");
    }
    if (!check_keys(*v, {"policy", "quarantine", "redacted_fields"}, "redaction",
                    ctx)) {
        return false;
    }
    return get_string_member(*v, "policy", "redaction", ctx, out.policy) &&
           get_uint_member(*v, "redacted_fields", "redaction", ctx,
                           out.redacted_fields) &&
           get_bool_member(*v, "quarantine", "redaction", ctx, out.quarantine);
}

bool extract_expiry(const JsonValue & root, ExtractCtx & ctx, ExpiryState & out) {
    const JsonValue * v = find_member(root, "expiry");
    if (v == nullptr) {
        return ctx.fail(Status::NoDataMissing, "expiry");
    }
    if (!check_keys(*v, {"expires_tick", "issued_tick", "ttl_ticks"}, "expiry",
                    ctx)) {
        return false;
    }
    return get_uint_member(*v, "issued_tick", "expiry", ctx, out.issued_tick) &&
           get_uint_member(*v, "ttl_ticks", "expiry", ctx, out.ttl_ticks) &&
           get_uint_member(*v, "expires_tick", "expiry", ctx, out.expires_tick);
}

bool extract_snapshot(const JsonValue & root, uint32_t version, ExtractCtx & ctx,
                      Snapshot & out, bool & migrated) {
    if (!expect_object(root, "snapshot", ctx)) {
        return false;
    }
    if (version == 1u) {
        if (!check_keys(root,
                        {"anchors", "checksum", "control", "evidence", "identity",
                         "kv", "redaction", "schema", "tools", "turn", "versions"},
                        "snapshot", ctx)) {
            return false;
        }
    } else {
        if (!check_keys(root,
                        {"anchors", "checksum_sha256", "citations", "control",
                         "evidence", "expiry", "identity", "kv", "redaction",
                         "schema", "tools", "turn", "versions"},
                        "snapshot", ctx)) {
            return false;
        }
    }
    if (!extract_identity(root, ctx, out.identity) ||
        !extract_versions(root, ctx, out.versions) ||
        !extract_turn(root, ctx, out.turn) ||
        !extract_anchors(root, ctx, out.anchors) ||
        !extract_kv(root, ctx, out.kv) ||
        !extract_control(root, ctx, out.control) ||
        !extract_evidence(root, ctx, out.evidence) ||
        !extract_tools(root, ctx, out.tools) ||
        !extract_redaction(root, ctx, out.redaction)) {
        return false;
    }
    if (version == 1u) {
        out.citations.clear();
        out.expiry = ExpiryState{};
        migrated = true;
    } else {
        if (!extract_citations(root, ctx, out.citations) ||
            !extract_expiry(root, ctx, out.expiry)) {
            return false;
        }
        migrated = false;
    }
    return true;
}

// --- DOM construction for export -------------------------------------------

JsonValue build_identity_dom(const SessionIdentity & id) {
    JsonValue obj = JsonValue::make_object();
    object_add(obj, "owner_token", JsonValue::make_string(id.owner_token));
    object_add(obj, "session_id", JsonValue::make_string(id.session_id));
    object_add(obj, "tenant_id", JsonValue::make_string(id.tenant_id));
    return obj;
}

JsonValue build_versions_dom(const VersionVector & versions) {
    JsonValue obj = JsonValue::make_object();
    object_add(obj, "config_version", JsonValue::make_string(versions.config_version));
    object_add(obj, "feature_version", JsonValue::make_string(versions.feature_version));
    object_add(obj, "model_id", JsonValue::make_string(versions.model_id));
    object_add(obj, "model_version", JsonValue::make_string(versions.model_version));
    return obj;
}

JsonValue build_turn_dom(const TurnState & turn) {
    JsonValue obj = JsonValue::make_object();
    object_add(obj, "assistant_turns", JsonValue::make_uint(turn.assistant_turns));
    object_add(obj, "last_event_seq", JsonValue::make_uint(turn.last_event_seq));
    object_add(obj, "state", JsonValue::make_string(turn_phase_name(turn.phase)));
    object_add(obj, "summary", JsonValue::make_string(turn.summary));
    object_add(obj, "tool_turns", JsonValue::make_uint(turn.tool_turns));
    object_add(obj, "turn_index", JsonValue::make_uint(turn.turn_index));
    object_add(obj, "user_turns", JsonValue::make_uint(turn.user_turns));
    return obj;
}

JsonValue build_anchors_dom(const std::vector<ContextAnchor> & anchors) {
    JsonValue arr = JsonValue::make_array();
    for (const ContextAnchor & a : anchors) {
        JsonValue obj = JsonValue::make_object();
        object_add(obj, "content_sha256", JsonValue::make_string(a.content_sha256));
        object_add(obj, "id", JsonValue::make_string(a.id));
        object_add(obj, "kind", JsonValue::make_string(a.kind));
        object_add(obj, "pinned", JsonValue::make_bool(a.pinned));
        object_add(obj, "redacted", JsonValue::make_bool(a.redacted));
        object_add(obj, "seq", JsonValue::make_uint(a.seq));
        object_add(obj, "tokens", JsonValue::make_uint(a.tokens));
        arr.arr.push_back(std::move(obj));
    }
    return arr;
}

JsonValue build_kv_dom(const KvState & kv) {
    JsonValue obj = JsonValue::make_object();
    object_add(obj, "block_count", JsonValue::make_uint(kv.block_count));
    JsonValue hashes = JsonValue::make_array();
    for (const std::string & h : kv.block_hashes) {
        hashes.arr.push_back(JsonValue::make_string(h));
    }
    object_add(obj, "block_hashes", std::move(hashes));
    object_add(obj, "generation", JsonValue::make_uint(kv.generation));
    object_add(obj, "owner", JsonValue::make_string(kv.owner));
    object_add(obj, "prefix_id", JsonValue::make_string(kv.prefix_id));
    object_add(obj, "prefix_sha256", JsonValue::make_string(kv.prefix_sha256));
    return obj;
}

JsonValue build_control_dom(const ControlState & control) {
    JsonValue obj = JsonValue::make_object();
    JsonValue hop = JsonValue::make_object();
    object_add(hop, "halt_reason", JsonValue::make_string(control.hop.halt_reason));
    object_add(hop, "halted", JsonValue::make_bool(control.hop.halted));
    object_add(hop, "hop_index", JsonValue::make_uint(control.hop.hop_index));
    object_add(hop, "max_hops", JsonValue::make_uint(control.hop.max_hops));
    object_add(obj, "hop", std::move(hop));

    JsonValue steering = JsonValue::make_object();
    JsonValue entries = JsonValue::make_array();
    for (const SteeringEntry & entry : control.steering.entries) {
        JsonValue item = JsonValue::make_object();
        object_add(item, "name", JsonValue::make_string(entry.name));
        object_add(item, "weight_milli",
                   JsonValue::make_int(static_cast<int64_t>(entry.weight_milli)));
        entries.arr.push_back(std::move(item));
    }
    object_add(steering, "entries", std::move(entries));
    object_add(steering, "mode", JsonValue::make_string(control.steering.mode));
    object_add(obj, "steering", std::move(steering));
    return obj;
}

JsonValue build_evidence_dom(const std::vector<EvidenceRecord> & evidence) {
    JsonValue arr = JsonValue::make_array();
    for (const EvidenceRecord & ev : evidence) {
        JsonValue obj = JsonValue::make_object();
        object_add(obj, "anchor_id", JsonValue::make_string(ev.anchor_id));
        object_add(obj, "id", JsonValue::make_string(ev.id));
        object_add(obj, "kind", JsonValue::make_string(ev.kind));
        object_add(obj, "rank", JsonValue::make_uint(ev.rank));
        object_add(obj, "source_sha256", JsonValue::make_string(ev.source_sha256));
        arr.arr.push_back(std::move(obj));
    }
    return arr;
}

JsonValue build_citations_dom(const std::vector<CitationRecord> & citations) {
    JsonValue arr = JsonValue::make_array();
    for (const CitationRecord & c : citations) {
        JsonValue obj = JsonValue::make_object();
        object_add(obj, "anchor_id", JsonValue::make_string(c.anchor_id));
        object_add(obj, "end_byte", JsonValue::make_uint(c.end_byte));
        object_add(obj, "evidence_id", JsonValue::make_string(c.evidence_id));
        object_add(obj, "id", JsonValue::make_string(c.id));
        object_add(obj, "quote_sha256", JsonValue::make_string(c.quote_sha256));
        object_add(obj, "start_byte", JsonValue::make_uint(c.start_byte));
        arr.arr.push_back(std::move(obj));
    }
    return arr;
}

JsonValue build_tools_dom(const ToolBudgetState & tools) {
    JsonValue obj = JsonValue::make_object();
    JsonValue allowed = JsonValue::make_array();
    for (const std::string & name : tools.allowed_tools) {
        allowed.arr.push_back(JsonValue::make_string(name));
    }
    object_add(obj, "allowed_tools", std::move(allowed));
    object_add(obj, "bytes_used", JsonValue::make_uint(tools.bytes_used));
    object_add(obj, "calls_used", JsonValue::make_uint(tools.calls_used));
    object_add(obj, "max_bytes", JsonValue::make_uint(tools.max_bytes));
    object_add(obj, "max_calls", JsonValue::make_uint(tools.max_calls));
    object_add(obj, "policy", JsonValue::make_string(tools.policy));
    return obj;
}

JsonValue build_redaction_dom(const RedactionState & redaction) {
    JsonValue obj = JsonValue::make_object();
    object_add(obj, "policy", JsonValue::make_string(redaction.policy));
    object_add(obj, "quarantine", JsonValue::make_bool(redaction.quarantine));
    object_add(obj, "redacted_fields", JsonValue::make_uint(redaction.redacted_fields));
    return obj;
}

JsonValue build_expiry_dom(const ExpiryState & expiry) {
    JsonValue obj = JsonValue::make_object();
    object_add(obj, "expires_tick", JsonValue::make_uint(expiry.expires_tick));
    object_add(obj, "issued_tick", JsonValue::make_uint(expiry.issued_tick));
    object_add(obj, "ttl_ticks", JsonValue::make_uint(expiry.ttl_ticks));
    return obj;
}

JsonValue build_dom(const Snapshot & s, uint32_t version) {
    JsonValue root = JsonValue::make_object();
    object_add(root, "anchors", build_anchors_dom(s.anchors));
    object_add(root, "control", build_control_dom(s.control));
    object_add(root, "evidence", build_evidence_dom(s.evidence));
    object_add(root, "identity", build_identity_dom(s.identity));
    object_add(root, "kv", build_kv_dom(s.kv));
    object_add(root, "redaction", build_redaction_dom(s.redaction));
    object_add(root, "schema",
               JsonValue::make_string(std::string(version == 1u ? kSchemaIdV1
                                                                : kSchemaIdV2)));
    object_add(root, "tools", build_tools_dom(s.tools));
    object_add(root, "turn", build_turn_dom(s.turn));
    object_add(root, "versions", build_versions_dom(s.versions));
    if (version == 2u) {
        object_add(root, "citations", build_citations_dom(s.citations));
        object_add(root, "expiry", build_expiry_dom(s.expiry));
    }
    return root;
}

// --- resume helpers ---------------------------------------------------------

ResumeResult resume_validated(const Snapshot & snapshot,
                              const ResumeExpectation & expected) {
    ResumeResult r;
    r.checks.references_ok = true;
    r.checks.redaction_ok = true;
    auto finish = [&r](Status status, const std::string & detail) {
        r.status = status;
        r.reason = status_token(status);
        r.detail = detail;
        r.checks.detail = detail;
        r.snapshot = Snapshot{};
        return r;
    };

    // Missing current server context is typed absence, never a guess.
    if (expected.identity.tenant_id.empty()) {
        return finish(Status::NoDataMissing, "expected.identity.tenant_id");
    }
    if (expected.identity.session_id.empty()) {
        return finish(Status::NoDataMissing, "expected.identity.session_id");
    }
    if (expected.identity.owner_token.empty()) {
        return finish(Status::NoDataMissing, "expected.identity.owner_token");
    }
    if (expected.versions.model_id.empty()) {
        return finish(Status::NoDataMissing, "expected.model_id");
    }
    if (expected.versions.model_version.empty()) {
        return finish(Status::NoDataMissing, "expected.model_version");
    }
    if (expected.versions.feature_version.empty()) {
        return finish(Status::NoDataMissing, "expected.feature_version");
    }
    if (expected.versions.config_version.empty()) {
        return finish(Status::NoDataMissing, "expected.config_version");
    }

    // Ownership: exact tenant/session/owner-token binding.
    if (snapshot.identity != expected.identity) {
        r.checks.ownership_ok = false;
        std::string detail = "identity";
        if (snapshot.identity.tenant_id != expected.identity.tenant_id) {
            detail = "tenant_id";
        } else if (snapshot.identity.session_id != expected.identity.session_id) {
            detail = "session_id";
        } else if (snapshot.identity.owner_token != expected.identity.owner_token) {
            detail = "owner_token";
        }
        return finish(Status::RedCrossSession, detail);
    }
    r.checks.ownership_ok = true;

    // Model id + model version.
    if (snapshot.versions.model_id != expected.versions.model_id) {
        return finish(Status::RedIncompatible, "model");
    }
    {
        const int cmp = compare_versions(snapshot.versions.model_version,
                                         expected.versions.model_version);
        if (cmp < 0) {
            return finish(Status::NoDataStale, "model");
        }
        if (cmp > 0) {
            return finish(Status::RedIncompatible, "model");
        }
    }
    r.checks.model_ok = true;

    // Feature version.
    {
        const int cmp = compare_versions(snapshot.versions.feature_version,
                                         expected.versions.feature_version);
        if (cmp < 0) {
            return finish(Status::NoDataStale, "feature");
        }
        if (cmp > 0) {
            return finish(Status::RedIncompatible, "feature");
        }
    }
    r.checks.feature_ok = true;

    // Config version.
    {
        const int cmp = compare_versions(snapshot.versions.config_version,
                                         expected.versions.config_version);
        if (cmp < 0) {
            return finish(Status::NoDataStale, "config");
        }
        if (cmp > 0) {
            return finish(Status::RedIncompatible, "config");
        }
    }
    r.checks.config_ok = true;

    // TTL expiry against the caller's logical tick (no wall clock).
    if (snapshot.expiry.ttl_ticks > 0u &&
        expected.now_tick >= snapshot.expiry.expires_tick) {
        return finish(Status::NoDataExpired, "ttl");
    }
    r.checks.expiry_ok = true;

    r.status = Status::Ok;
    r.reason = "OK";
    r.detail.clear();
    r.checks.detail.clear();
    r.snapshot = snapshot;
    return r;
}

} // namespace

// ---------------------------------------------------------------------------
// Public helpers
// ---------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "synthetic clean-room metadata prototype; classical scalar CPU only; "
           "no quantum/plasma/physical-spacetime claim; no live model call path";
}

const char * status_name(Status status) noexcept {
    switch (status) {
    case Status::Ok: return "Ok";
    case Status::NoDataMissing: return "NoDataMissing";
    case Status::NoDataExpired: return "NoDataExpired";
    case Status::NoDataStale: return "NoDataStale";
    case Status::NoDataVersion: return "NoDataVersion";
    case Status::RedMalformed: return "RedMalformed";
    case Status::RedSchema: return "RedSchema";
    case Status::RedChecksum: return "RedChecksum";
    case Status::RedTamper: return "RedTamper";
    case Status::RedTruncated: return "RedTruncated";
    case Status::RedLimit: return "RedLimit";
    case Status::RedDepth: return "RedDepth";
    case Status::RedUnresolvedRef: return "RedUnresolvedRef";
    case Status::RedCrossSession: return "RedCrossSession";
    case Status::RedSecret: return "RedSecret";
    case Status::RedIncompatible: return "RedIncompatible";
    case Status::RedBudget: return "RedBudget";
    }
    return "Unknown";
}

const char * status_token(Status status) noexcept {
    switch (status) {
    case Status::Ok: return "OK";
    case Status::NoDataMissing: return "NODATA:missing";
    case Status::NoDataExpired: return "NODATA:expired";
    case Status::NoDataStale: return "NODATA:stale";
    case Status::NoDataVersion: return "NODATA:unsupported-version";
    case Status::RedMalformed: return "RED:malformed";
    case Status::RedSchema: return "RED:schema";
    case Status::RedChecksum: return "RED:checksum";
    case Status::RedTamper: return "RED:tamper";
    case Status::RedTruncated: return "RED:truncated";
    case Status::RedLimit: return "RED:limit";
    case Status::RedDepth: return "RED:depth";
    case Status::RedUnresolvedRef: return "RED:unresolved-reference";
    case Status::RedCrossSession: return "RED:cross-session-leak";
    case Status::RedSecret: return "RED:secret-detected";
    case Status::RedIncompatible: return "RED:incompatible";
    case Status::RedBudget: return "RED:invalid-budget";
    }
    return "RED:unknown";
}

bool status_is_ok(Status status) noexcept { return status == Status::Ok; }

bool status_is_nodata(Status status) noexcept {
    return static_cast<int32_t>(status) < 0 &&
           static_cast<int32_t>(status) > -10;
}

bool status_is_red(Status status) noexcept {
    return static_cast<int32_t>(status) <= -10;
}

const char * turn_phase_name(TurnPhase phase) noexcept {
    switch (phase) {
    case TurnPhase::Idle: return "idle";
    case TurnPhase::Generating: return "generating";
    case TurnPhase::ToolPending: return "tool-pending";
    case TurnPhase::Completed: return "completed";
    case TurnPhase::Failed: return "failed";
    }
    return "invalid";
}

bool parse_turn_phase(std::string_view name, TurnPhase * out) noexcept {
    if (out == nullptr) {
        return false;
    }
    if (name == "idle") {
        *out = TurnPhase::Idle;
    } else if (name == "generating") {
        *out = TurnPhase::Generating;
    } else if (name == "tool-pending") {
        *out = TurnPhase::ToolPending;
    } else if (name == "completed") {
        *out = TurnPhase::Completed;
    } else if (name == "failed") {
        *out = TurnPhase::Failed;
    } else {
        return false;
    }
    return true;
}

bool is_hex_sha256(std::string_view value) noexcept {
    if (value.size() != kSha256HexBytes) {
        return false;
    }
    for (const char ch : value) {
        if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))) {
            return false;
        }
    }
    return true;
}

std::string sha256_hex(std::string_view data) { return sha256_hex_impl(data); }

std::string canonical_owner(const SessionIdentity & identity) {
    return identity.tenant_id + "/" + identity.session_id;
}

std::string kv_prefix_digest(std::string_view prefix_id,
                             const std::vector<std::string> & block_hashes) {
    std::string preimage = "cyber-llama-kv-prefix/1\n";
    preimage.append(prefix_id.data(), prefix_id.size());
    preimage.push_back('\n');
    for (const std::string & h : block_hashes) {
        preimage.append(h);
        preimage.push_back('\n');
    }
    return sha256_hex_impl(preimage);
}

int compare_versions(std::string_view a, std::string_view b) noexcept {
    auto segment_end = [](std::string_view s, size_t start) {
        size_t p = start;
        while (p < s.size() && s[p] != '.') {
            ++p;
        }
        return p;
    };
    auto numeric = [](std::string_view s) {
        if (s.empty()) {
            return false;
        }
        for (const char c : s) {
            if (c < '0' || c > '9') {
                return false;
            }
        }
        return true;
    };
    auto compare_seg = [&](std::string_view x, std::string_view y) {
        const bool xn = numeric(x);
        const bool yn = numeric(y);
        if (xn && yn) {
            size_t xs = 0;
            while (xs + 1u < x.size() && x[xs] == '0') {
                ++xs;
            }
            size_t ys = 0;
            while (ys + 1u < y.size() && y[ys] == '0') {
                ++ys;
            }
            const std::string_view xd = x.substr(xs);
            const std::string_view yd = y.substr(ys);
            if (xd.size() != yd.size()) {
                return xd.size() < yd.size() ? -1 : 1;
            }
            if (xd == yd) {
                return 0;
            }
            return xd < yd ? -1 : 1;
        }
        if (x == y) {
            return 0;
        }
        return x < y ? -1 : 1;
    };

    size_t pa = 0;
    size_t pb = 0;
    for (;;) {
        const bool a_done = pa > a.size();
        const bool b_done = pb > b.size();
        if (a_done && b_done) {
            return 0;
        }
        if (a_done) {
            return -1;
        }
        if (b_done) {
            return 1;
        }
        const size_t ea = segment_end(a, pa);
        const size_t eb = segment_end(b, pb);
        const std::string_view sa = a.substr(pa, ea - pa);
        const std::string_view sb = b.substr(pb, eb - pb);
        const int cmp = compare_seg(sa, sb);
        if (cmp != 0) {
            return cmp;
        }
        if (ea == a.size() && eb == b.size()) {
            return 0;
        }
        pa = (ea == a.size()) ? a.size() + 1u : ea + 1u;
        pb = (eb == b.size()) ? b.size() + 1u : eb + 1u;
    }
}

bool contains_secret(std::string_view text) noexcept {
    if (text.empty()) {
        return false;
    }
    // PEM private-key headers.
    if (contains_ci(text, "-----begin ") &&
        contains_ci(text, "private key-----")) {
        return true;
    }
    // Authorization / bearer tokens.
    if (contains_ci(text, "authorization:")) {
        return true;
    }
    {
        const std::string_view needle = "bearer ";
        for (size_t i = 0; i + needle.size() <= text.size(); ++i) {
            bool match = true;
            for (size_t j = 0; j < needle.size(); ++j) {
                if (ascii_lower(text[i + j]) != needle[j]) {
                    match = false;
                    break;
                }
            }
            if (match && has_token_run(text, i + needle.size(), 8u)) {
                return true;
            }
        }
    }
    // Keyword assignments such as password=..., api_key: ..., token=...
    static constexpr std::string_view kKeywords[] = {
        "password", "passwd", "api_key", "apikey", "secret", "access_token",
        "auth_token", "token"};
    for (const std::string_view kw : kKeywords) {
        if (keyword_has_assignment(text, kw)) {
            return true;
        }
    }
    // API-key-like token prefixes with a word boundary before the prefix.
    static constexpr std::string_view kPrefixes[] = {
        "sk-", "sk_live_", "sk_test_", "rk-", "rk_live_", "ghp_", "gho_",
        "xoxb-", "github_pat_"};
    for (size_t i = 0; i < text.size(); ++i) {
        const bool boundary =
            (i == 0u) || !(is_ascii_alpha_num(static_cast<unsigned char>(text[i - 1u])) ||
                           text[i - 1u] == '_');
        if (!boundary) {
            continue;
        }
        for (const std::string_view prefix : kPrefixes) {
            if (i + prefix.size() >= text.size()) {
                continue;
            }
            bool match = true;
            for (size_t j = 0; j < prefix.size(); ++j) {
                if (ascii_lower(text[i + j]) != prefix[j]) {
                    match = false;
                    break;
                }
            }
            if (match && has_token_run(text, i + prefix.size(), 8u)) {
                return true;
            }
        }
        if (i + 4u <= text.size() && text.substr(i, 4u) == "AKIA") {
            if (has_token_run(text, i + 4u, 16u)) {
                return true;
            }
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Validation / export / import / resume
// ---------------------------------------------------------------------------

ValidationResult validate_snapshot(const Snapshot & snapshot,
                                   const Limits & limits) {
    return validate_impl(snapshot, limits);
}

ExportResult export_json(const Snapshot & snapshot,
                         const ExportOptions & options) {
    ExportResult r;
    auto assign = [&r](Status status, std::string detail) {
        r.status = status;
        r.reason = status_token(status);
        r.detail = std::move(detail);
        r.json.clear();
        r.checksum_sha256.clear();
        r.bytes = 0;
        return r;
    };

    if (options.schema_version != 1u && options.schema_version != 2u) {
        return assign(Status::NoDataVersion, "schema_version");
    }
    const ValidationResult validation = validate_snapshot(snapshot, options.limits);
    if (!validation.ok()) {
        return assign(validation.status, validation.detail);
    }

    JsonValue root = build_dom(snapshot, options.schema_version);

    CanonicalWriter body_writer(options.limits.max_json_bytes,
                                options.limits.max_depth);
    if (!body_writer.write(root)) {
        return assign(body_writer.status(), body_writer.detail());
    }
    const std::string checksum = sha256_hex_impl(body_writer.str());

    object_add(root, options.schema_version == 1u ? "checksum" : "checksum_sha256",
               JsonValue::make_string(checksum));

    CanonicalWriter full_writer(options.limits.max_json_bytes,
                                options.limits.max_depth);
    if (!full_writer.write(root)) {
        return assign(full_writer.status(), full_writer.detail());
    }
    std::string full = full_writer.str();
    if (full.size() > options.limits.max_json_bytes) {
        return assign(Status::RedLimit, "json-bytes");
    }
    if (contains_secret(full)) {
        return assign(Status::RedSecret, "export");
    }

    r.status = Status::Ok;
    r.reason = "OK";
    r.detail.clear();
    r.checksum_sha256 = checksum;
    r.bytes = full.size();
    r.json = std::move(full);
    return r;
}

ImportResult import_json(std::string_view json, const Limits & limits) {
    ImportResult r;
    auto assign = [&r](Status status, std::string detail) {
        r.status = status;
        r.reason = status_token(status);
        r.detail = std::move(detail);
        r.snapshot = Snapshot{};
        r.source_schema_version = 0;
        r.migrated = false;
        r.checksum_sha256.clear();
        return r;
    };

    if (json.size() > limits.max_json_bytes) {
        return assign(Status::RedLimit, "json-bytes");
    }
    bool all_ws = true;
    for (const char c : json) {
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
            all_ws = false;
            break;
        }
    }
    if (all_ws) {
        return assign(Status::NoDataMissing, "snapshot");
    }
    if (contains_secret(json)) {
        return assign(Status::RedSecret, "raw-input");
    }

    JsonValue root;
    {
        JsonParser parser(json, limits);
        Status parse_status = Status::Ok;
        std::string parse_detail;
        if (!parser.parse(root, parse_status, parse_detail)) {
            return assign(parse_status, parse_detail);
        }
    }
    if (root.kind != JsonValue::Kind::Object) {
        return assign(Status::RedSchema, "root");
    }

    const JsonValue * schema = find_member(root, "schema");
    if (schema == nullptr) {
        return assign(Status::NoDataMissing, "schema");
    }
    if (schema->kind != JsonValue::Kind::String) {
        return assign(Status::RedSchema, "schema");
    }
    uint32_t version = 0;
    if (schema->str == kSchemaIdV1) {
        version = 1u;
    } else if (schema->str == kSchemaIdV2) {
        version = 2u;
    } else if (schema->str.rfind("cyber-llama-session-snapshot/", 0) == 0) {
        return assign(Status::NoDataVersion, "schema");
    } else {
        return assign(Status::RedSchema, "schema");
    }

    Snapshot snapshot;
    bool migrated = false;
    ExtractCtx ctx{limits, Err{}};
    if (!extract_snapshot(root, version, ctx, snapshot, migrated)) {
        return assign(ctx.err.status, ctx.err.detail);
    }

    const char * checksum_key = (version == 1u) ? "checksum" : "checksum_sha256";
    const JsonValue * checksum_value = find_member(root, checksum_key);
    if (checksum_value == nullptr) {
        return assign(Status::NoDataMissing, checksum_key);
    }
    if (checksum_value->kind != JsonValue::Kind::String) {
        return assign(Status::RedSchema, checksum_key);
    }
    if (!is_hex_sha256(checksum_value->str)) {
        return assign(Status::RedChecksum, "format");
    }

    JsonValue body = root;
    body.obj.erase(
        std::remove_if(body.obj.begin(), body.obj.end(),
                       [checksum_key](const auto & kv) {
                           return kv.first == checksum_key;
                       }),
        body.obj.end());
    CanonicalWriter body_writer(limits.max_json_bytes, limits.max_depth);
    if (!body_writer.write(body)) {
        return assign(body_writer.status(), body_writer.detail());
    }
    const std::string computed = sha256_hex_impl(body_writer.str());
    if (computed != checksum_value->str) {
        return assign(Status::RedChecksum, "mismatch");
    }

    CanonicalWriter full_writer(limits.max_json_bytes, limits.max_depth);
    if (!full_writer.write(root)) {
        return assign(full_writer.status(), full_writer.detail());
    }
    if (full_writer.str() != json) {
        return assign(Status::RedTamper, "non-canonical");
    }

    const ValidationResult validation = validate_snapshot(snapshot, limits);
    if (!validation.ok()) {
        return assign(validation.status, validation.detail);
    }

    r.status = Status::Ok;
    r.reason = "OK";
    r.detail.clear();
    r.snapshot = std::move(snapshot);
    r.source_schema_version = version;
    r.migrated = migrated;
    r.checksum_sha256 = checksum_value->str;
    return r;
}

ResumeResult resume_json(std::string_view json,
                         const ResumeExpectation & expected) {
    ImportResult imported = import_json(json, expected.limits);
    if (!imported.ok()) {
        ResumeResult r;
        r.status = imported.status;
        r.reason = imported.reason;
        r.detail = imported.detail;
        r.checks.detail = imported.detail;
        return r;
    }
    ResumeResult r = resume_validated(imported.snapshot, expected);
    r.checks.imported = true;
    r.checks.references_ok = true;
    r.checks.redaction_ok = true;
    if (!r.ok()) {
        r.snapshot = Snapshot{};
    }
    return r;
}

ResumeResult resume_snapshot(const Snapshot & snapshot,
                             const ResumeExpectation & expected) {
    const ValidationResult validation = validate_snapshot(snapshot, expected.limits);
    if (!validation.ok()) {
        ResumeResult r;
        r.status = validation.status;
        r.reason = validation.reason;
        r.detail = validation.detail;
        r.checks.detail = validation.detail;
        return r;
    }
    return resume_validated(snapshot, expected);
}

Snapshot make_fresh_snapshot(const SessionIdentity & identity,
                             const VersionVector & versions,
                             uint64_t issued_tick, uint64_t ttl_ticks) {
    Snapshot s;
    s.identity = identity;
    s.versions = versions;
    s.turn = TurnState{};
    s.kv.owner = canonical_owner(identity);
    s.control.hop = HopHaltState{};
    s.control.steering = SteeringState{};
    s.tools = ToolBudgetState{};
    s.redaction = RedactionState{};
    s.expiry.issued_tick = issued_tick;
    s.expiry.ttl_ticks = ttl_ticks;
    if (ttl_ticks == 0u) {
        s.expiry.expires_tick = 0u;
    } else if (issued_tick > std::numeric_limits<uint64_t>::max() - ttl_ticks) {
        s.expiry.expires_tick = 0u; // validation rejects the inconsistent result
    } else {
        s.expiry.expires_tick = issued_tick + ttl_ticks;
    }
    return s;
}

} // namespace session_snapshot
} // namespace cyber_llama
