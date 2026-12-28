#include "cyber_llama/reasoning_protocol.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace reasoning_protocol {

namespace {

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

bool starts_with(const std::string & s, const char * prefix) {
    const size_t n = std::strlen(prefix);
    return s.size() >= n && std::memcmp(s.data(), prefix, n) == 0;
}

bool is_hex_lower(const std::string & s, size_t expected_len) {
    if (s.size() != expected_len) {
        return false;
    }
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

bool is_token(const std::string & s, size_t max_len) {
    if (s.empty() || s.size() > max_len) {
        return false;
    }
    for (unsigned char c : s) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '-' ||
                        c == '.' || c == ':';
        if (!ok) {
            return false;
        }
    }
    return true;
}

bool is_valid_uri(const std::string & s) {
    if (s.empty() || s.size() > kMaxUriBytes) {
        return false;
    }
    const size_t sep = s.find("://");
    if (sep == std::string::npos || sep == 0) {
        return false;
    }
    const unsigned char first = static_cast<unsigned char>(s[0]);
    if (!((first >= 'a' && first <= 'z') ||
          (first >= 'A' && first <= 'Z'))) {
        return false;
    }
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c <= 0x20 || c >= 0x7f) {
            return false;
        }
    }
    for (size_t i = 0; i < sep; ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '+' || c == '-' ||
                        c == '.';
        if (!ok) {
            return false;
        }
    }
    return true;
}

bool valid_utf8(const std::string & s) {
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        size_t extra = 0;
        uint32_t cp = 0;
        if (c < 0x80) {
            i += 1;
            continue;
        } else if ((c & 0xE0) == 0xC0) {
            extra = 1;
            cp = c & 0x1F;
            if (cp < 2) {
                return false;
            }
        } else if ((c & 0xF0) == 0xE0) {
            extra = 2;
            cp = c & 0x0F;
        } else if ((c & 0xF8) == 0xF0) {
            extra = 3;
            cp = c & 0x07;
            if (cp > 4) {
                return false;
            }
        } else {
            return false;
        }
        if (i + extra >= s.size()) {
            return false;
        }
        for (size_t k = 1; k <= extra; ++k) {
            const unsigned char cc = static_cast<unsigned char>(s[i + k]);
            if ((cc & 0xC0) != 0x80) {
                return false;
            }
            cp = (cp << 6) | (cc & 0x3F);
        }
        if (extra == 2 && (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF))) {
            return false;
        }
        if (extra == 3 && (cp < 0x10000 || cp > 0x10FFFF)) {
            return false;
        }
        i += extra + 1;
    }
    return true;
}

bool check_text_chars(const std::string & s) {
    if (!valid_utf8(s)) {
        return false;
    }
    for (unsigned char c : s) {
        if (c == 0) {
            return false;
        }
        if (c < 0x20 && c != '\n' && c != '\r' && c != '\t') {
            return false;
        }
    }
    return true;
}

std::string ascii_lower(std::string s) {
    for (char & c : s) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (u >= 'A' && u <= 'Z') {
            c = static_cast<char>(u - 'A' + 'a');
        }
    }
    return s;
}

bool is_alnum_byte(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9');
}

bool looks_like_credential_prefix(const std::string & s, const char * prefix,
                                  size_t min_tail) {
    const size_t n = std::strlen(prefix);
    size_t pos = 0;
    while ((pos = s.find(prefix, pos)) != std::string::npos) {
        const bool boundary =
            (pos == 0) || !is_alnum_byte(static_cast<unsigned char>(s[pos - 1]));
        if (boundary) {
            size_t tail = 0;
            size_t j = pos + n;
            while (j < s.size()) {
                const unsigned char c = static_cast<unsigned char>(s[j]);
                if (!(is_alnum_byte(c) || c == '_' || c == '-')) {
                    break;
                }
                ++tail;
                ++j;
            }
            if (tail >= min_tail) {
                return true;
            }
        }
        pos += n;
    }
    return false;
}

bool looks_like_secret_value(const std::string & s) {
    if (s.size() < 8) {
        return false;
    }
    const std::string low = ascii_lower(s);
    if (low.find("bearer ") != std::string::npos) {
        return true;
    }
    if (low.find("-----begin ") != std::string::npos &&
        low.find("private key-----") != std::string::npos) {
        return true;
    }
    if (low.find("api_key=") != std::string::npos ||
        low.find("apikey=") != std::string::npos ||
        low.find("access_token=") != std::string::npos ||
        low.find("auth_token=") != std::string::npos ||
        low.find("password=") != std::string::npos ||
        low.find("secret=") != std::string::npos) {
        return true;
    }
    if (looks_like_credential_prefix(s, "sk-", 12) ||
        looks_like_credential_prefix(s, "sk_live_", 12) ||
        looks_like_credential_prefix(s, "ghp_", 16) ||
        looks_like_credential_prefix(s, "github_pat_", 16) ||
        looks_like_credential_prefix(s, "xoxb-", 12)) {
        return true;
    }
    const size_t akia = s.find("AKIA");
    if (akia != std::string::npos && akia + 20 <= s.size()) {
        bool ok = true;
        for (size_t i = akia + 4; i < akia + 20; ++i) {
            const unsigned char c = static_cast<unsigned char>(s[i]);
            if (!((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9'))) {
                ok = false;
                break;
            }
        }
        if (ok) {
            return true;
        }
    }
    return false;
}

bool is_secret_key(const std::string & key) {
    const std::string k = ascii_lower(key);
    static const char * const kExact[] = {
        "api_key", "api-key", "apikey", "secret", "client_secret",
        "password", "passwd", "authorization", "auth_token", "access_token",
        "token", "bearer", "credential", "credentials", "private_key",
        "session_token", "refresh_token", "x_api_key",
    };
    for (const char * e : kExact) {
        if (k == e) {
            return true;
        }
    }
    const char * suffixes[] = {"_secret", "_password", "_api_key",
                               "_access_token", "_auth_token",
                               "_private_key"};
    for (const char * suffix : suffixes) {
        const size_t n = std::strlen(suffix);
        if (k.size() >= n && k.compare(k.size() - n, n, suffix) == 0) {
            return true;
        }
    }
    return false;
}

bool contains_secret(const std::string & s) {
    return looks_like_secret_value(s);
}

// ---------------------------------------------------------------------------
// Self-contained SHA-256
// ---------------------------------------------------------------------------

struct Sha256 {
    uint32_t h[8];
    uint8_t block[64];
    size_t block_len;
    uint64_t total_len;

    Sha256() { reset(); }

    void reset() {
        h[0] = 0x6a09e667u; h[1] = 0xbb67ae85u;
        h[2] = 0x3c6ef372u; h[3] = 0xa54ff53au;
        h[4] = 0x510e527fu; h[5] = 0x9b05688cu;
        h[6] = 0x1f83d9abu; h[7] = 0x5be0cd19u;
        block_len = 0;
        total_len = 0;
    }

    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t * p) {
        static const uint32_t k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,
            0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,
            0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,
            0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,
            0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,
            0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,
            0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,
            0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,
            0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(p[i * 4]) << 24) |
                   (static_cast<uint32_t>(p[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(p[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(p[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^
                                (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^
                                (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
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

    void update(const void * data, size_t len) {
        const uint8_t * p = static_cast<const uint8_t *>(data);
        total_len += static_cast<uint64_t>(len);
        while (len > 0) {
            const size_t take = std::min<size_t>(len, 64 - block_len);
            std::memcpy(block + block_len, p, take);
            block_len += take;
            p += take;
            len -= take;
            if (block_len == 64) {
                transform(block);
                block_len = 0;
            }
        }
    }

    void update(const std::string & s) {
        if (!s.empty()) {
            update(s.data(), s.size());
        }
    }

    std::string final_hex() {
        const uint64_t bits = total_len * 8u;
        const uint8_t pad = 0x80u;
        update(&pad, 1);
        const uint8_t zero = 0x00u;
        while (block_len != 56) {
            update(&zero, 1);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((bits >> (56 - 8 * i)) & 0xFFu);
        }
        update(len_be, 8);
        static const char * hex = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (int i = 0; i < 8; ++i) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                out.push_back(hex[(h[i] >> shift) & 0xFu]);
            }
        }
        return out;
    }

    std::string hex() const {
        Sha256 copy = *this;
        return copy.final_hex();
    }
};

// ---------------------------------------------------------------------------
// Minimal strict JSON value / parser / canonical serializer
// ---------------------------------------------------------------------------

struct Json {
    enum class Kind { Null, Bool, Int, String, Array, Object };
    Kind kind = Kind::Null;
    bool boolean = false;
    int64_t integer = 0;
    std::string string;
    std::vector<Json> array;
    std::map<std::string, Json> object;

    static Json null() { return Json(); }
    static Json make_bool(bool b) {
        Json j;
        j.kind = Kind::Bool;
        j.boolean = b;
        return j;
    }
    static Json make_int(int64_t v) {
        Json j;
        j.kind = Kind::Int;
        j.integer = v;
        return j;
    }
    static Json make_string(const std::string & s) {
        Json j;
        j.kind = Kind::String;
        j.string = s;
        return j;
    }
    static Json make_array() {
        Json j;
        j.kind = Kind::Array;
        return j;
    }
    static Json make_object() {
        Json j;
        j.kind = Kind::Object;
        return j;
    }
};

void put(Json & obj, const char * key, Json value) {
    obj.object.emplace(key, std::move(value));
}

void put_str(Json & obj, const char * key, const std::string & value) {
    put(obj, key, Json::make_string(value));
}

void put_int(Json & obj, const char * key, int64_t value) {
    put(obj, key, Json::make_int(value));
}

void put_bool(Json & obj, const char * key, bool value) {
    put(obj, key, Json::make_bool(value));
}

void emit_json_string(const std::string & s, std::string & out) {
    static const char * hex = "0123456789abcdef";
    out.push_back('"');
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
                if (c < 0x20) {
                    out += "\\u00";
                    out.push_back(hex[(c >> 4) & 0xFu]);
                    out.push_back(hex[c & 0xFu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

void emit_json(const Json & j, std::string & out) {
    switch (j.kind) {
        case Json::Kind::Null:
            out += "null";
            break;
        case Json::Kind::Bool:
            out += j.boolean ? "true" : "false";
            break;
        case Json::Kind::Int:
            out += std::to_string(j.integer);
            break;
        case Json::Kind::String:
            emit_json_string(j.string, out);
            break;
        case Json::Kind::Array: {
            out.push_back('[');
            for (size_t i = 0; i < j.array.size(); ++i) {
                if (i != 0) {
                    out.push_back(',');
                }
                emit_json(j.array[i], out);
            }
            out.push_back(']');
            break;
        }
        case Json::Kind::Object: {
            out.push_back('{');
            bool first = true;
            for (const auto & kv : j.object) {
                if (!first) {
                    out.push_back(',');
                }
                first = false;
                emit_json_string(kv.first, out);
                out.push_back(':');
                emit_json(kv.second, out);
            }
            out.push_back('}');
            break;
        }
    }
}

std::string render_json(const Json & j) {
    std::string out;
    emit_json(j, out);
    return out;
}

void append_utf8(uint32_t cp, std::string & out) {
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
    JsonParser(const std::string & text, uint32_t max_depth)
        : text_(text), max_depth_(max_depth) {}

    ProtocolError parse(Json & out) {
        skip_ws();
        if (!parse_value(out, 0)) {
            return error_;
        }
        skip_ws();
        if (pos_ != text_.size()) {
            error_ = ProtocolError::InvalidJson;
            return error_;
        }
        return ProtocolError::Ok;
    }

private:
    void skip_ws() {
        while (pos_ < text_.size()) {
            const char c = text_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool fail(ProtocolError e) {
        error_ = e;
        return false;
    }

    bool parse_value(Json & out, uint32_t depth) {
        if (depth > max_depth_) {
            return fail(ProtocolError::DepthExceeded);
        }
        if (pos_ >= text_.size()) {
            return fail(ProtocolError::InvalidJson);
        }
        const char c = text_[pos_];
        if (c == '{') {
            return parse_object(out, depth);
        }
        if (c == '[') {
            return parse_array(out, depth);
        }
        if (c == '"') {
            std::string s;
            if (!parse_string(s)) {
                return false;
            }
            out = Json::make_string(s);
            return true;
        }
        if (c == 't') {
            if (text_.compare(pos_, 4, "true") == 0) {
                pos_ += 4;
                out = Json::make_bool(true);
                return true;
            }
            return fail(ProtocolError::InvalidJson);
        }
        if (c == 'f') {
            if (text_.compare(pos_, 5, "false") == 0) {
                pos_ += 5;
                out = Json::make_bool(false);
                return true;
            }
            return fail(ProtocolError::InvalidJson);
        }
        if (c == 'n') {
            if (text_.compare(pos_, 4, "null") == 0) {
                pos_ += 4;
                out = Json::null();
                return true;
            }
            return fail(ProtocolError::InvalidJson);
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_int(out);
        }
        return fail(ProtocolError::InvalidJson);
    }

    bool parse_object(Json & out, uint32_t depth) {
        ++pos_; // '{'
        out = Json::make_object();
        skip_ws();
        if (pos_ < text_.size() && text_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (true) {
            skip_ws();
            if (pos_ >= text_.size() || text_[pos_] != '"') {
                return fail(ProtocolError::InvalidJson);
            }
            std::string key;
            if (!parse_string(key)) {
                return false;
            }
            skip_ws();
            if (pos_ >= text_.size() || text_[pos_] != ':') {
                return fail(ProtocolError::InvalidJson);
            }
            ++pos_;
            skip_ws();
            Json value;
            if (!parse_value(value, depth + 1)) {
                return false;
            }
            if (out.object.find(key) != out.object.end()) {
                return fail(ProtocolError::DuplicateKey);
            }
            out.object.emplace(std::move(key), std::move(value));
            skip_ws();
            if (pos_ >= text_.size()) {
                return fail(ProtocolError::InvalidJson);
            }
            if (text_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (text_[pos_] == '}') {
                ++pos_;
                return true;
            }
            return fail(ProtocolError::InvalidJson);
        }
    }

    bool parse_array(Json & out, uint32_t depth) {
        ++pos_; // '['
        out = Json::make_array();
        skip_ws();
        if (pos_ < text_.size() && text_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (true) {
            skip_ws();
            Json value;
            if (!parse_value(value, depth + 1)) {
                return false;
            }
            out.array.push_back(std::move(value));
            skip_ws();
            if (pos_ >= text_.size()) {
                return fail(ProtocolError::InvalidJson);
            }
            if (text_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (text_[pos_] == ']') {
                ++pos_;
                return true;
            }
            return fail(ProtocolError::InvalidJson);
        }
    }

    bool parse_hex4(uint32_t & value) {
        if (pos_ + 4 > text_.size()) {
            return fail(ProtocolError::InvalidJson);
        }
        value = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = text_[pos_ + static_cast<size_t>(i)];
            uint32_t d = 0;
            if (c >= '0' && c <= '9') {
                d = static_cast<uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                d = static_cast<uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                d = static_cast<uint32_t>(c - 'A' + 10);
            } else {
                return fail(ProtocolError::InvalidJson);
            }
            value = (value << 4) | d;
        }
        pos_ += 4;
        return true;
    }

    bool parse_string(std::string & out) {
        ++pos_; // opening quote
        out.clear();
        while (pos_ < text_.size()) {
            const unsigned char c = static_cast<unsigned char>(text_[pos_]);
            if (c == '"') {
                ++pos_;
                return valid_utf8(out)
                           ? true
                           : fail(ProtocolError::InvalidUtf8);
            }
            if (c == '\\') {
                ++pos_;
                if (pos_ >= text_.size()) {
                    return fail(ProtocolError::InvalidJson);
                }
                const char e = text_[pos_++];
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
                        if (!parse_hex4(cp)) {
                            return false;
                        }
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos_ + 2 > text_.size() ||
                                text_[pos_] != '\\' ||
                                text_[pos_ + 1] != 'u') {
                                return fail(ProtocolError::InvalidJson);
                            }
                            pos_ += 2;
                            uint32_t low = 0;
                            if (!parse_hex4(low)) {
                                return false;
                            }
                            if (low < 0xDC00u || low > 0xDFFFu) {
                                return fail(ProtocolError::InvalidJson);
                            }
                            cp = 0x10000u + ((cp - 0xD800u) << 10) +
                                 (low - 0xDC00u);
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            return fail(ProtocolError::InvalidJson);
                        }
                        if (cp == 0) {
                            return fail(ProtocolError::InvalidJson);
                        }
                        append_utf8(cp, out);
                        break;
                    }
                    default:
                        return fail(ProtocolError::InvalidJson);
                }
                continue;
            }
            if (c < 0x20) {
                return fail(ProtocolError::InvalidJson);
            }
            if (c < 0x80) {
                out.push_back(static_cast<char>(c));
                ++pos_;
                continue;
            }
            // Copy one validated UTF-8 sequence.
            size_t len = 0;
            if ((c & 0xE0) == 0xC0) {
                len = 2;
            } else if ((c & 0xF0) == 0xE0) {
                len = 3;
            } else if ((c & 0xF8) == 0xF0) {
                len = 4;
            } else {
                return fail(ProtocolError::InvalidUtf8);
            }
            if (pos_ + len > text_.size()) {
                return fail(ProtocolError::InvalidUtf8);
            }
            out.append(text_, pos_, len);
            pos_ += len;
        }
        return fail(ProtocolError::InvalidJson);
    }

    bool parse_int(Json & out) {
        const size_t start = pos_;
        bool neg = false;
        if (text_[pos_] == '-') {
            neg = true;
            ++pos_;
        }
        if (pos_ >= text_.size()) {
            return fail(ProtocolError::InvalidJson);
        }
        if (text_[pos_] == '0') {
            ++pos_;
            if (pos_ < text_.size() && text_[pos_] >= '0' &&
                text_[pos_] <= '9') {
                return fail(ProtocolError::InvalidJson);
            }
        } else if (text_[pos_] >= '1' && text_[pos_] <= '9') {
            while (pos_ < text_.size() && text_[pos_] >= '0' &&
                   text_[pos_] <= '9') {
                ++pos_;
            }
        } else {
            return fail(ProtocolError::InvalidJson);
        }
        if (pos_ < text_.size() &&
            (text_[pos_] == '.' || text_[pos_] == 'e' ||
             text_[pos_] == 'E')) {
            return fail(ProtocolError::InvalidJson);
        }
        const size_t digits_start = start + (neg ? 1 : 0);
        uint64_t u = 0;
        for (size_t i = digits_start; i < pos_; ++i) {
            const uint64_t d = static_cast<uint64_t>(text_[i] - '0');
            if (u > (std::numeric_limits<uint64_t>::max() - d) / 10u) {
                return fail(ProtocolError::InvalidJson);
            }
            u = u * 10u + d;
        }
        if (neg) {
            const uint64_t lim =
                static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) +
                1u;
            if (u > lim) {
                return fail(ProtocolError::InvalidJson);
            }
            if (u == lim) {
                out = Json::make_int(std::numeric_limits<int64_t>::min());
            } else {
                out = Json::make_int(-static_cast<int64_t>(u));
            }
        } else {
            if (u > static_cast<uint64_t>(
                        std::numeric_limits<int64_t>::max())) {
                return fail(ProtocolError::InvalidJson);
            }
            out = Json::make_int(static_cast<int64_t>(u));
        }
        return true;
    }

    const std::string & text_;
    size_t pos_ = 0;
    uint32_t max_depth_;
    ProtocolError error_ = ProtocolError::InvalidJson;
};

ProtocolError parse_canonical_json(const std::string & text, uint32_t max_depth,
                                   Json & out, std::string * detail) {
    JsonParser parser(text, max_depth);
    const ProtocolError e = parser.parse(out);
    if (e != ProtocolError::Ok) {
        if (detail) {
            *detail = "json parse error";
        }
        return e;
    }
    std::string canon;
    emit_json(out, canon);
    if (canon != text) {
        if (detail) {
            *detail = "non-canonical json";
        }
        return ProtocolError::NonCanonical;
    }
    return ProtocolError::Ok;
}

// ---------------------------------------------------------------------------
// JSON field helpers + secret scan
// ---------------------------------------------------------------------------

ProtocolError check_object_keys(
    const Json & j, std::initializer_list<const char *> allowed) {
    if (j.kind != Json::Kind::Object) {
        return ProtocolError::TypeMismatch;
    }
    for (const auto & kv : j.object) {
        bool found = false;
        for (const char * a : allowed) {
            if (kv.first == a) {
                found = true;
                break;
            }
        }
        if (!found) {
            if (is_secret_key(kv.first)) {
                return ProtocolError::SecretDetected;
            }
            return ProtocolError::UnknownField;
        }
    }
    return ProtocolError::Ok;
}

ProtocolError scan_json_secrets(const Json & j, const std::string & path,
                                std::string & detail) {
    if (j.kind == Json::Kind::String) {
        if (looks_like_secret_value(j.string)) {
            detail = path + ": secret-like value redacted";
            return ProtocolError::SecretDetected;
        }
        return ProtocolError::Ok;
    }
    if (j.kind == Json::Kind::Array) {
        for (size_t i = 0; i < j.array.size(); ++i) {
            const ProtocolError e =
                scan_json_secrets(j.array[i], path + "[]", detail);
            if (e != ProtocolError::Ok) {
                return e;
            }
        }
        return ProtocolError::Ok;
    }
    if (j.kind == Json::Kind::Object) {
        for (const auto & kv : j.object) {
            if (is_secret_key(kv.first)) {
                detail = path + "." + kv.first + ": forbidden secret field";
                return ProtocolError::SecretDetected;
            }
            const ProtocolError e =
                scan_json_secrets(kv.second, path + "." + kv.first, detail);
            if (e != ProtocolError::Ok) {
                return e;
            }
        }
    }
    return ProtocolError::Ok;
}

ProtocolError get_string(const Json & obj, const char * key, std::string & out) {
    if (obj.kind != Json::Kind::Object) {
        return ProtocolError::TypeMismatch;
    }
    const auto it = obj.object.find(key);
    if (it == obj.object.end()) {
        return ProtocolError::MissingField;
    }
    if (it->second.kind != Json::Kind::String) {
        return ProtocolError::TypeMismatch;
    }
    out = it->second.string;
    return ProtocolError::Ok;
}

ProtocolError get_bool(const Json & obj, const char * key, bool & out) {
    if (obj.kind != Json::Kind::Object) {
        return ProtocolError::TypeMismatch;
    }
    const auto it = obj.object.find(key);
    if (it == obj.object.end()) {
        return ProtocolError::MissingField;
    }
    if (it->second.kind != Json::Kind::Bool) {
        return ProtocolError::TypeMismatch;
    }
    out = it->second.boolean;
    return ProtocolError::Ok;
}

ProtocolError get_uint(const Json & obj, const char * key, uint64_t & out) {
    if (obj.kind != Json::Kind::Object) {
        return ProtocolError::TypeMismatch;
    }
    const auto it = obj.object.find(key);
    if (it == obj.object.end()) {
        return ProtocolError::MissingField;
    }
    if (it->second.kind != Json::Kind::Int) {
        return ProtocolError::TypeMismatch;
    }
    if (it->second.integer < 0) {
        return ProtocolError::InvalidField;
    }
    out = static_cast<uint64_t>(it->second.integer);
    return ProtocolError::Ok;
}

ProtocolError get_u32(const Json & obj, const char * key, uint32_t & out) {
    uint64_t v = 0;
    const ProtocolError e = get_uint(obj, key, v);
    if (e != ProtocolError::Ok) {
        return e;
    }
    if (v > std::numeric_limits<uint32_t>::max()) {
        return ProtocolError::InvalidField;
    }
    out = static_cast<uint32_t>(v);
    return ProtocolError::Ok;
}

ProtocolError get_string_array(const Json & obj, const char * key,
                               std::vector<std::string> & out) {
    if (obj.kind != Json::Kind::Object) {
        return ProtocolError::TypeMismatch;
    }
    const auto it = obj.object.find(key);
    if (it == obj.object.end()) {
        return ProtocolError::MissingField;
    }
    if (it->second.kind != Json::Kind::Array) {
        return ProtocolError::TypeMismatch;
    }
    out.clear();
    for (const Json & v : it->second.array) {
        if (v.kind != Json::Kind::String) {
            return ProtocolError::TypeMismatch;
        }
        out.push_back(v.string);
    }
    return ProtocolError::Ok;
}

Json string_array_json(const std::vector<std::string> & items) {
    Json a = Json::make_array();
    for (const std::string & s : items) {
        a.array.push_back(Json::make_string(s));
    }
    return a;
}

// ---------------------------------------------------------------------------
// Validation helpers for semantic fields
// ---------------------------------------------------------------------------

ProtocolError validate_text_field(const std::string & s, size_t max_len,
                                  bool allow_empty, bool allow_secret_check) {
    if (s.empty()) {
        return allow_empty ? ProtocolError::Ok : ProtocolError::InvalidField;
    }
    if (s.size() > max_len) {
        return ProtocolError::InvalidField;
    }
    if (!check_text_chars(s)) {
        return ProtocolError::InvalidUtf8;
    }
    if (allow_secret_check && contains_secret(s)) {
        return ProtocolError::SecretDetected;
    }
    return ProtocolError::Ok;
}

ProtocolError validate_token_field(const std::string & s, size_t max_len) {
    if (!is_token(s, max_len)) {
        return ProtocolError::InvalidField;
    }
    if (contains_secret(s)) {
        return ProtocolError::SecretDetected;
    }
    return ProtocolError::Ok;
}

ProtocolError validate_id_list(const std::vector<std::string> & ids,
                               bool allow_empty, size_t max_count) {
    if (ids.empty()) {
        return allow_empty ? ProtocolError::Ok : ProtocolError::InvalidField;
    }
    if (ids.size() > max_count) {
        return ProtocolError::InvalidField;
    }
    std::set<std::string> seen;
    for (const std::string & id : ids) {
        const ProtocolError e = validate_token_field(id, kMaxIdBytes);
        if (e != ProtocolError::Ok) {
            return e;
        }
        if (!seen.insert(id).second) {
            return ProtocolError::InvalidField;
        }
    }
    return ProtocolError::Ok;
}

bool is_typed_reason(const std::string & reason, const char * prefix) {
    if (!starts_with(reason, prefix)) {
        return false;
    }
    const size_t n = std::strlen(prefix);
    if (reason.size() <= n || reason.size() > n + kMaxIdBytes) {
        return false;
    }
    return is_token(reason.substr(n), kMaxIdBytes);
}

std::string event_body_key(EventType type) {
    return event_type_name(type);
}

// ---------------------------------------------------------------------------
// Request <-> JSON
// ---------------------------------------------------------------------------

Json request_to_json(const Request & r) {
    Json root = Json::make_object();
    put_int(root, "protocol_version", static_cast<int64_t>(r.protocol_version));
    put_str(root, "session_id", r.session_id);
    put_str(root, "task", r.task);

    Json budget = Json::make_object();
    put_int(budget, "max_tokens", static_cast<int64_t>(r.budget.max_tokens));
    put_int(budget, "max_evidence_requests",
            static_cast<int64_t>(r.budget.max_evidence_requests));
    put_int(budget, "max_frames", static_cast<int64_t>(r.budget.max_frames));
    put(root, "budget", budget);

    put(root, "allowed_tools", string_array_json(r.allowed_tools));
    put_bool(root, "allow_web", r.allow_web);

    Json hops = Json::make_object();
    put_int(hops, "max_hops", static_cast<int64_t>(r.hop_limits.max_hops));
    put_int(hops, "max_claims", static_cast<int64_t>(r.hop_limits.max_claims));
    put_int(hops, "max_citations",
            static_cast<int64_t>(r.hop_limits.max_citations));
    put(root, "hop_limits", hops);

    Json policy = Json::make_object();
    put_bool(policy, "require_independent_judge",
             r.verifier_policy.require_independent_judge);
    put_bool(policy, "require_distinct_verifier",
             r.verifier_policy.require_distinct_verifier);
    put(root, "verifier_policy", policy);

    put_int(root, "timeout_ticks", static_cast<int64_t>(r.timeout_ticks));
    return root;
}

// ---------------------------------------------------------------------------
// Event <-> JSON
// ---------------------------------------------------------------------------

Json payload_to_json(const EventPayload & payload) {
    Json b = Json::make_object();
    if (const auto * p = std::get_if<HopStart>(&payload)) {
        put_int(b, "hop", static_cast<int64_t>(p->hop));
        put_str(b, "producer_plane", p->producer_plane);
        put_int(b, "token_budget_hint",
                static_cast<int64_t>(p->token_budget_hint));
    } else if (const auto * p = std::get_if<HopEnd>(&payload)) {
        put_int(b, "hop", static_cast<int64_t>(p->hop));
        put_str(b, "producer_plane", p->producer_plane);
        put_str(b, "status", p->status);
        put_int(b, "tokens_used", static_cast<int64_t>(p->tokens_used));
        put_int(b, "evidence_used", static_cast<int64_t>(p->evidence_used));
        put_int(b, "duration_ticks", static_cast<int64_t>(p->duration_ticks));
    } else if (const auto * p = std::get_if<EvidenceRequest>(&payload)) {
        put_int(b, "hop", static_cast<int64_t>(p->hop));
        put_str(b, "producer_plane", p->producer_plane);
        put_str(b, "request_id", p->request_id);
        put_str(b, "kind", p->kind);
        put_str(b, "tool", p->tool);
        put_str(b, "query", p->query);
        put_int(b, "max_results", static_cast<int64_t>(p->max_results));
    } else if (const auto * p = std::get_if<EvidenceResponse>(&payload)) {
        put_int(b, "hop", static_cast<int64_t>(p->hop));
        put_str(b, "producer_plane", p->producer_plane);
        put_str(b, "request_id", p->request_id);
        put_str(b, "evidence_id", p->evidence_id);
        put_str(b, "source_uri", p->source_uri);
        put_str(b, "anchor", p->anchor);
        put_str(b, "quote", p->quote);
        put_int(b, "retrieved_tick", static_cast<int64_t>(p->retrieved_tick));
    } else if (const auto * p = std::get_if<Claim>(&payload)) {
        put_int(b, "hop", static_cast<int64_t>(p->hop));
        put_str(b, "producer_plane", p->producer_plane);
        put_str(b, "claim_id", p->claim_id);
        put_str(b, "text", p->text);
        put(b, "evidence_ids", string_array_json(p->evidence_ids));
    } else if (const auto * p = std::get_if<Verification>(&payload)) {
        put_str(b, "claim_id", p->claim_id);
        put_str(b, "producer_plane", p->producer_plane);
        put_str(b, "verifier_plane", p->verifier_plane);
        put_str(b, "judge_plane", p->judge_plane);
        put_str(b, "verdict", p->verdict);
        put(b, "evidence_ids", string_array_json(p->evidence_ids));
        put_str(b, "rationale", p->rationale);
    } else if (const auto * p = std::get_if<Citation>(&payload)) {
        put_str(b, "citation_id", p->citation_id);
        put_str(b, "claim_id", p->claim_id);
        put_str(b, "evidence_id", p->evidence_id);
        put_str(b, "producer_plane", p->producer_plane);
        put_str(b, "source_uri", p->source_uri);
        put_str(b, "quote_sha256", p->quote_sha256);
    } else if (const auto * p = std::get_if<FinalAnswer>(&payload)) {
        put_str(b, "status", p->status);
        put_str(b, "answer", p->answer);
        put_str(b, "reason", p->reason);
        put(b, "claim_ids", string_array_json(p->claim_ids));
        put(b, "citation_ids", string_array_json(p->citation_ids));
        put_str(b, "producer_plane", p->producer_plane);
        put_str(b, "judge_plane", p->judge_plane);
    } else if (const auto * p = std::get_if<Cancel>(&payload)) {
        put_str(b, "reason", p->reason);
        put_str(b, "by_plane", p->by_plane);
    } else if (const auto * p = std::get_if<Backpressure>(&payload)) {
        put_bool(b, "active", p->active);
        put_int(b, "queue_depth", static_cast<int64_t>(p->queue_depth));
        put_int(b, "retry_after_ticks",
                static_cast<int64_t>(p->retry_after_ticks));
        put_str(b, "producer_plane", p->producer_plane);
    }
    return b;
}

ProtocolError event_to_json(const Event & event, Json & out) {
    const EventType type = event_type_of(event.payload);
    out = Json::make_object();
    put_int(out, "protocol_version",
            static_cast<int64_t>(event.protocol_version));
    put_str(out, "session_id", event.session_id);
    put_int(out, "seq", static_cast<int64_t>(event.seq));
    put_int(out, "tick", static_cast<int64_t>(event.tick));
    put_str(out, "type", event_body_key(type));
    put(out, "body", payload_to_json(event.payload));
    return ProtocolError::Ok;
}

} // namespace

// ---------------------------------------------------------------------------
// Public name helpers
// ---------------------------------------------------------------------------

const char * protocol_error_name(ProtocolError error) {
    switch (error) {
        case ProtocolError::Ok: return "ok";
        case ProtocolError::InvalidArgument: return "invalid-argument";
        case ProtocolError::InvalidLimits: return "invalid-limits";
        case ProtocolError::InvalidJson: return "invalid-json";
        case ProtocolError::NonCanonical: return "non-canonical";
        case ProtocolError::DuplicateKey: return "duplicate-key";
        case ProtocolError::InvalidUtf8: return "invalid-utf8";
        case ProtocolError::DepthExceeded: return "depth-exceeded";
        case ProtocolError::UnsupportedVersion: return "unsupported-version";
        case ProtocolError::UnknownFrameType: return "unknown-frame-type";
        case ProtocolError::UnknownField: return "unknown-field";
        case ProtocolError::MissingField: return "missing-field";
        case ProtocolError::TypeMismatch: return "type-mismatch";
        case ProtocolError::InvalidField: return "invalid-field";
        case ProtocolError::SecretDetected: return "secret-detected";
        case ProtocolError::BatchNotAllowed: return "batch-not-allowed";
        case ProtocolError::FrameTooLarge: return "frame-too-large";
        case ProtocolError::TooManyFrames: return "too-many-frames";
        case ProtocolError::IncompleteFrame: return "incomplete-frame";
        case ProtocolError::DecoderPoisoned: return "decoder-poisoned";
        case ProtocolError::InvalidSession: return "invalid-session";
        case ProtocolError::InvalidSequence: return "invalid-sequence";
        case ProtocolError::InvalidTick: return "invalid-tick";
        case ProtocolError::InvalidState: return "invalid-state";
        case ProtocolError::SessionClosed: return "session-closed";
        case ProtocolError::Cancelled: return "cancelled";
        case ProtocolError::Timeout: return "timeout";
        case ProtocolError::Backpressure: return "backpressure";
        case ProtocolError::BudgetExceeded: return "budget-exceeded";
        case ProtocolError::HopLimitExceeded: return "hop-limit-exceeded";
        case ProtocolError::ClaimLimitExceeded: return "claim-limit-exceeded";
        case ProtocolError::CitationLimitExceeded:
            return "citation-limit-exceeded";
        case ProtocolError::PolicyViolation: return "policy-violation";
        case ProtocolError::JudgeNotIndependent:
            return "judge-not-independent";
        case ProtocolError::UnknownReference: return "unknown-reference";
        case ProtocolError::UngroundedClaim: return "ungrounded-claim";
        case ProtocolError::FabricatedCitation:
            return "fabricated-citation";
        case ProtocolError::TypedReasonRequired: return "typed-reason-required";
        case ProtocolError::ReceiptDigestMismatch:
            return "receipt-digest-mismatch";
    }
    return "unknown-error";
}

const char * session_state_name(SessionState state) {
    switch (state) {
        case SessionState::Idle: return "idle";
        case SessionState::Active: return "active";
        case SessionState::Completed: return "completed";
        case SessionState::Cancelled: return "cancelled";
        case SessionState::TimedOut: return "timed_out";
        case SessionState::Failed: return "failed";
    }
    return "unknown";
}

const char * event_type_name(EventType type) {
    switch (type) {
        case EventType::HopStart: return "hop_start";
        case EventType::HopEnd: return "hop_end";
        case EventType::EvidenceRequest: return "evidence_request";
        case EventType::EvidenceResponse: return "evidence_response";
        case EventType::Claim: return "claim";
        case EventType::Verification: return "verification";
        case EventType::Citation: return "citation";
        case EventType::FinalAnswer: return "final_answer";
        case EventType::Cancel: return "cancel";
        case EventType::Backpressure: return "backpressure";
    }
    return "unknown";
}

EventType event_type_of(const EventPayload & payload) {
    return static_cast<EventType>(payload.index());
}

// ---------------------------------------------------------------------------
// Request validation / serialization / parsing
// ---------------------------------------------------------------------------

ProtocolError validate_limits(const ProtocolLimits & limits) {
    if (limits.max_frame_bytes < 128u ||
        limits.max_frame_bytes > kHardMaxFrameBytes) {
        return ProtocolError::InvalidLimits;
    }
    if (limits.max_frames < 1u || limits.max_frames > kHardMaxFrames) {
        return ProtocolError::InvalidLimits;
    }
    if (limits.max_json_depth < 2u ||
        limits.max_json_depth > kHardMaxJsonDepth) {
        return ProtocolError::InvalidLimits;
    }
    return ProtocolError::Ok;
}

ProtocolError validate_request(const Request & r) {
    if (r.protocol_version != kProtocolVersion) {
        return ProtocolError::UnsupportedVersion;
    }
    ProtocolError e = validate_token_field(r.session_id, kMaxIdBytes);
    if (e != ProtocolError::Ok) {
        return e;
    }
    e = validate_text_field(r.task, kMaxTaskBytes, false, true);
    if (e != ProtocolError::Ok) {
        return e;
    }
    if (r.budget.max_tokens == 0u ||
        r.budget.max_tokens > kMaxTokensPerSession) {
        return ProtocolError::InvalidField;
    }
    if (r.budget.max_evidence_requests > kMaxRequestsPerSession) {
        return ProtocolError::InvalidField;
    }
    if (r.budget.max_frames == 0u || r.budget.max_frames > kHardMaxFrames) {
        return ProtocolError::InvalidField;
    }
    if (r.allowed_tools.size() > kMaxTools) {
        return ProtocolError::InvalidField;
    }
    std::string previous;
    bool has_previous = false;
    for (const std::string & tool : r.allowed_tools) {
        e = validate_token_field(tool, kMaxIdBytes);
        if (e != ProtocolError::Ok) {
            return e;
        }
        if (has_previous && tool <= previous) {
            return ProtocolError::InvalidField; // sorted + unique canonical
        }
        previous = tool;
        has_previous = true;
    }
    if (r.hop_limits.max_hops == 0u ||
        r.hop_limits.max_hops > kMaxHopsPerSession) {
        return ProtocolError::InvalidField;
    }
    if (r.hop_limits.max_claims == 0u ||
        r.hop_limits.max_claims > kMaxClaimsPerSession) {
        return ProtocolError::InvalidField;
    }
    if (r.hop_limits.max_citations == 0u ||
        r.hop_limits.max_citations > kMaxCitationsPerSession) {
        return ProtocolError::InvalidField;
    }
    if (!r.verifier_policy.require_independent_judge) {
        return ProtocolError::PolicyViolation;
    }
    if (r.timeout_ticks == 0u || r.timeout_ticks > kMaxTimeoutTicks) {
        return ProtocolError::InvalidField;
    }
    return ProtocolError::Ok;
}

ProtocolError validate_request(const Request & r,
                               const ProtocolLimits & limits) {
    const ProtocolError le = validate_limits(limits);
    if (le != ProtocolError::Ok) {
        return le;
    }
    const ProtocolError re = validate_request(r);
    if (re != ProtocolError::Ok) {
        return re;
    }
    if (r.budget.max_frames > limits.max_frames) {
        return ProtocolError::InvalidArgument;
    }
    return ProtocolError::Ok;
}

ProtocolError serialize_request(const Request & r, std::string & out) {
    const ProtocolError e = validate_request(r);
    if (e != ProtocolError::Ok) {
        return e;
    }
    out = render_json(request_to_json(r));
    return ProtocolError::Ok;
}

ProtocolError parse_request(const std::string & text, Request & out) {
    if (text.size() > kHardMaxFrameBytes) {
        return ProtocolError::FrameTooLarge;
    }
    Json root;
    std::string detail;
    ProtocolError e =
        parse_canonical_json(text, kDefaultJsonDepth, root, &detail);
    if (e != ProtocolError::Ok) {
        return e;
    }
    if (root.kind == Json::Kind::Array) {
        return ProtocolError::BatchNotAllowed;
    }
    if (root.kind != Json::Kind::Object) {
        return ProtocolError::TypeMismatch;
    }
    e = scan_json_secrets(root, "request", detail);
    if (e != ProtocolError::Ok) {
        return e;
    }
    e = check_object_keys(root,
                          {"protocol_version", "session_id", "task", "budget",
                           "allowed_tools", "allow_web", "hop_limits",
                           "verifier_policy", "timeout_ticks"});
    if (e != ProtocolError::Ok) {
        return e;
    }
    Request r;
    e = get_u32(root, "protocol_version", r.protocol_version);
    if (e != ProtocolError::Ok) return e;
    e = get_string(root, "session_id", r.session_id);
    if (e != ProtocolError::Ok) return e;
    e = get_string(root, "task", r.task);
    if (e != ProtocolError::Ok) return e;

    const auto bit = root.object.find("budget");
    if (bit == root.object.end()) return ProtocolError::MissingField;
    if (bit->second.kind != Json::Kind::Object) return ProtocolError::TypeMismatch;
    if (const ProtocolError ke = check_object_keys(
            bit->second, {"max_tokens", "max_evidence_requests", "max_frames"});
        ke != ProtocolError::Ok) {
        return ke;
    }
    e = get_u32(bit->second, "max_tokens", r.budget.max_tokens);
    if (e != ProtocolError::Ok) return e;
    e = get_u32(bit->second, "max_evidence_requests",
                r.budget.max_evidence_requests);
    if (e != ProtocolError::Ok) return e;
    e = get_u32(bit->second, "max_frames", r.budget.max_frames);
    if (e != ProtocolError::Ok) return e;

    e = get_string_array(root, "allowed_tools", r.allowed_tools);
    if (e != ProtocolError::Ok) return e;
    e = get_bool(root, "allow_web", r.allow_web);
    if (e != ProtocolError::Ok) return e;

    const auto hit = root.object.find("hop_limits");
    if (hit == root.object.end()) return ProtocolError::MissingField;
    if (hit->second.kind != Json::Kind::Object) return ProtocolError::TypeMismatch;
    if (const ProtocolError ke = check_object_keys(
            hit->second, {"max_hops", "max_claims", "max_citations"});
        ke != ProtocolError::Ok) {
        return ke;
    }
    e = get_u32(hit->second, "max_hops", r.hop_limits.max_hops);
    if (e != ProtocolError::Ok) return e;
    e = get_u32(hit->second, "max_claims", r.hop_limits.max_claims);
    if (e != ProtocolError::Ok) return e;
    e = get_u32(hit->second, "max_citations", r.hop_limits.max_citations);
    if (e != ProtocolError::Ok) return e;

    const auto pit = root.object.find("verifier_policy");
    if (pit == root.object.end()) return ProtocolError::MissingField;
    if (pit->second.kind != Json::Kind::Object) return ProtocolError::TypeMismatch;
    if (const ProtocolError ke = check_object_keys(
            pit->second,
            {"require_independent_judge", "require_distinct_verifier"});
        ke != ProtocolError::Ok) {
        return ke;
    }
    e = get_bool(pit->second, "require_independent_judge",
                 r.verifier_policy.require_independent_judge);
    if (e != ProtocolError::Ok) return e;
    e = get_bool(pit->second, "require_distinct_verifier",
                 r.verifier_policy.require_distinct_verifier);
    if (e != ProtocolError::Ok) return e;

    e = get_u32(root, "timeout_ticks", r.timeout_ticks);
    if (e != ProtocolError::Ok) return e;

    e = validate_request(r);
    if (e != ProtocolError::Ok) return e;
    out = std::move(r);
    return ProtocolError::Ok;
}

// ---------------------------------------------------------------------------
// Event validation / serialization / parsing
// ---------------------------------------------------------------------------

ProtocolError validate_event(const Event & event) {
    if (event.protocol_version != kProtocolVersion) {
        return ProtocolError::UnsupportedVersion;
    }
    const uint64_t kI64Max = static_cast<uint64_t>(
        std::numeric_limits<int64_t>::max());
    if (event.seq > kI64Max || event.tick > kI64Max) {
        return ProtocolError::InvalidField;
    }
    ProtocolError e = validate_token_field(event.session_id, kMaxIdBytes);
    if (e != ProtocolError::Ok) {
        return e;
    }
    const EventPayload & payload = event.payload;
    if (const auto * p = std::get_if<HopStart>(&payload)) {
        e = validate_token_field(p->producer_plane, kMaxPlaneBytes);
        if (e != ProtocolError::Ok) return e;
        if (p->token_budget_hint > kMaxTokensPerSession) {
            return ProtocolError::InvalidField;
        }
        return ProtocolError::Ok;
    }
    if (const auto * p = std::get_if<HopEnd>(&payload)) {
        e = validate_token_field(p->producer_plane, kMaxPlaneBytes);
        if (e != ProtocolError::Ok) return e;
        if (p->status != "ok" && p->status != "nodata" &&
            p->status != "red") {
            return ProtocolError::InvalidField;
        }
        if (p->tokens_used > kMaxTokensPerSession ||
            p->evidence_used > kMaxRequestsPerSession ||
            p->duration_ticks > kI64Max) {
            return ProtocolError::InvalidField;
        }
        return ProtocolError::Ok;
    }
    if (const auto * p = std::get_if<EvidenceRequest>(&payload)) {
        e = validate_token_field(p->producer_plane, kMaxPlaneBytes);
        if (e != ProtocolError::Ok) return e;
        e = validate_token_field(p->request_id, kMaxIdBytes);
        if (e != ProtocolError::Ok) return e;
        if (p->kind != "local" && p->kind != "tool" && p->kind != "web") {
            return ProtocolError::InvalidField;
        }
        if (p->kind == "tool") {
            e = validate_token_field(p->tool, kMaxIdBytes);
            if (e != ProtocolError::Ok) return e;
        } else if (!p->tool.empty()) {
            return ProtocolError::InvalidField;
        }
        e = validate_text_field(p->query, kMaxQueryBytes, false, true);
        if (e != ProtocolError::Ok) return e;
        if (p->max_results == 0u || p->max_results > 16u) {
            return ProtocolError::InvalidField;
        }
        return ProtocolError::Ok;
    }
    if (const auto * p = std::get_if<EvidenceResponse>(&payload)) {
        e = validate_token_field(p->producer_plane, kMaxPlaneBytes);
        if (e != ProtocolError::Ok) return e;
        e = validate_token_field(p->request_id, kMaxIdBytes);
        if (e != ProtocolError::Ok) return e;
        e = validate_token_field(p->evidence_id, kMaxIdBytes);
        if (e != ProtocolError::Ok) return e;
        if (!is_valid_uri(p->source_uri)) {
            return ProtocolError::InvalidField;
        }
        if (contains_secret(p->source_uri)) {
            return ProtocolError::SecretDetected;
        }
        e = validate_token_field(p->anchor, kMaxIdBytes);
        if (e != ProtocolError::Ok) return e;
        e = validate_text_field(p->quote, kMaxQuoteBytes, false, true);
        if (e != ProtocolError::Ok) return e;
        if (p->retrieved_tick > kI64Max) {
            return ProtocolError::InvalidField;
        }
        return ProtocolError::Ok;
    }
    if (const auto * p = std::get_if<Claim>(&payload)) {
        e = validate_token_field(p->producer_plane, kMaxPlaneBytes);
        if (e != ProtocolError::Ok) return e;
        e = validate_token_field(p->claim_id, kMaxIdBytes);
        if (e != ProtocolError::Ok) return e;
        e = validate_text_field(p->text, kMaxClaimTextBytes, false, true);
        if (e != ProtocolError::Ok) return e;
        return validate_id_list(p->evidence_ids, false, 32u);
    }
    if (const auto * p = std::get_if<Verification>(&payload)) {
        e = validate_token_field(p->claim_id, kMaxIdBytes);
        if (e != ProtocolError::Ok) return e;
        e = validate_token_field(p->producer_plane, kMaxPlaneBytes);
        if (e != ProtocolError::Ok) return e;
        e = validate_token_field(p->verifier_plane, kMaxPlaneBytes);
        if (e != ProtocolError::Ok) return e;
        e = validate_token_field(p->judge_plane, kMaxPlaneBytes);
        if (e != ProtocolError::Ok) return e;
        if (p->producer_plane == p->judge_plane) {
            return ProtocolError::JudgeNotIndependent;
        }
        if (p->verdict != "supports" && p->verdict != "contradicts" &&
            p->verdict != "insufficient") {
            return ProtocolError::InvalidField;
        }
        e = validate_id_list(p->evidence_ids, false, 32u);
        if (e != ProtocolError::Ok) return e;
        e = validate_text_field(p->rationale, kMaxRationaleBytes, true,
                                true);
        if (e != ProtocolError::Ok) return e;
        return ProtocolError::Ok;
    }
    if (const auto * p = std::get_if<Citation>(&payload)) {
        e = validate_token_field(p->citation_id, kMaxIdBytes);
        if (e != ProtocolError::Ok) return e;
        e = validate_token_field(p->claim_id, kMaxIdBytes);
        if (e != ProtocolError::Ok) return e;
        e = validate_token_field(p->evidence_id, kMaxIdBytes);
        if (e != ProtocolError::Ok) return e;
        e = validate_token_field(p->producer_plane, kMaxPlaneBytes);
        if (e != ProtocolError::Ok) return e;
        if (!is_valid_uri(p->source_uri)) {
            return ProtocolError::InvalidField;
        }
        if (contains_secret(p->source_uri)) {
            return ProtocolError::SecretDetected;
        }
        if (!is_hex_lower(p->quote_sha256, 64u)) {
            return ProtocolError::InvalidField;
        }
        return ProtocolError::Ok;
    }
    if (const auto * p = std::get_if<FinalAnswer>(&payload)) {
        if (p->status != "ok" && p->status != "nodata" &&
            p->status != "red") {
            return ProtocolError::InvalidField;
        }
        e = validate_text_field(p->answer, kMaxAnswerBytes, true, true);
        if (e != ProtocolError::Ok) return e;
        e = validate_text_field(p->reason, 128u, true, true);
        if (e != ProtocolError::Ok) return e;
        e = validate_id_list(p->claim_ids, true, kMaxClaimsPerSession);
        if (e != ProtocolError::Ok) return e;
        e = validate_id_list(p->citation_ids, true, kMaxCitationsPerSession);
        if (e != ProtocolError::Ok) return e;
        e = validate_token_field(p->producer_plane, kMaxPlaneBytes);
        if (e != ProtocolError::Ok) return e;
        e = validate_token_field(p->judge_plane, kMaxPlaneBytes);
        if (e != ProtocolError::Ok) return e;
        if (p->producer_plane == p->judge_plane) {
            return ProtocolError::JudgeNotIndependent;
        }
        if (p->status == "ok") {
            if (p->answer.empty() || !p->reason.empty() ||
                p->claim_ids.empty() || p->citation_ids.empty()) {
                return ProtocolError::InvalidField;
            }
        } else {
            const char * prefix =
                (p->status == "nodata") ? "NODATA:" : "RED:";
            if (!is_typed_reason(p->reason, prefix)) {
                return ProtocolError::TypedReasonRequired;
            }
            if (!p->answer.empty() || !p->claim_ids.empty() ||
                !p->citation_ids.empty()) {
                return ProtocolError::InvalidField;
            }
        }
        return ProtocolError::Ok;
    }
    if (const auto * p = std::get_if<Cancel>(&payload)) {
        if (p->reason != "client_cancel" && p->reason != "timeout" &&
            p->reason != "policy" && p->reason != "shutdown") {
            return ProtocolError::InvalidField;
        }
        return validate_token_field(p->by_plane, kMaxPlaneBytes);
    }
    if (const auto * p = std::get_if<Backpressure>(&payload)) {
        if (p->queue_depth > 1024u || p->retry_after_ticks > kMaxTimeoutTicks) {
            return ProtocolError::InvalidField;
        }
        return validate_token_field(p->producer_plane, kMaxPlaneBytes);
    }
    return ProtocolError::InvalidField;
}

ProtocolError serialize_event(const Event & event, std::string & out) {
    const ProtocolError e = validate_event(event);
    if (e != ProtocolError::Ok) {
        return e;
    }
    Json j;
    event_to_json(event, j);
    out = render_json(j);
    return ProtocolError::Ok;
}

ProtocolError encode_event_frame(const Event & event, std::string & out) {
    std::string body;
    const ProtocolError e = serialize_event(event, body);
    if (e != ProtocolError::Ok) {
        return e;
    }
    out = body;
    out.push_back('\n');
    return ProtocolError::Ok;
}

namespace {

ProtocolError parse_payload(const Json & body, EventType type,
                            EventPayload & out) {
    ProtocolError e = ProtocolError::Ok;
    switch (type) {
        case EventType::HopStart: {
            if ((e = check_object_keys(
                     body, {"hop", "producer_plane", "token_budget_hint"})) !=
                ProtocolError::Ok) return e;
            HopStart p;
            if ((e = get_u32(body, "hop", p.hop)) != ProtocolError::Ok) return e;
            if ((e = get_string(body, "producer_plane", p.producer_plane)) !=
                ProtocolError::Ok) return e;
            if ((e = get_u32(body, "token_budget_hint", p.token_budget_hint)) !=
                ProtocolError::Ok) return e;
            out = p;
            return ProtocolError::Ok;
        }
        case EventType::HopEnd: {
            if ((e = check_object_keys(body, {"hop", "producer_plane",
                                              "status", "tokens_used",
                                              "evidence_used",
                                              "duration_ticks"})) !=
                ProtocolError::Ok) return e;
            HopEnd p;
            if ((e = get_u32(body, "hop", p.hop)) != ProtocolError::Ok) return e;
            if ((e = get_string(body, "producer_plane", p.producer_plane)) !=
                ProtocolError::Ok) return e;
            if ((e = get_string(body, "status", p.status)) != ProtocolError::Ok)
                return e;
            if ((e = get_u32(body, "tokens_used", p.tokens_used)) !=
                ProtocolError::Ok) return e;
            if ((e = get_u32(body, "evidence_used", p.evidence_used)) !=
                ProtocolError::Ok) return e;
            if ((e = get_uint(body, "duration_ticks", p.duration_ticks)) !=
                ProtocolError::Ok) return e;
            out = p;
            return ProtocolError::Ok;
        }
        case EventType::EvidenceRequest: {
            if ((e = check_object_keys(body, {"hop", "producer_plane",
                                              "request_id", "kind", "tool",
                                              "query", "max_results"})) !=
                ProtocolError::Ok) return e;
            EvidenceRequest p;
            if ((e = get_u32(body, "hop", p.hop)) != ProtocolError::Ok) return e;
            if ((e = get_string(body, "producer_plane", p.producer_plane)) !=
                ProtocolError::Ok) return e;
            if ((e = get_string(body, "request_id", p.request_id)) !=
                ProtocolError::Ok) return e;
            if ((e = get_string(body, "kind", p.kind)) != ProtocolError::Ok)
                return e;
            if ((e = get_string(body, "tool", p.tool)) != ProtocolError::Ok)
                return e;
            if ((e = get_string(body, "query", p.query)) != ProtocolError::Ok)
                return e;
            if ((e = get_u32(body, "max_results", p.max_results)) !=
                ProtocolError::Ok) return e;
            out = p;
            return ProtocolError::Ok;
        }
        case EventType::EvidenceResponse: {
            if ((e = check_object_keys(body, {"hop", "producer_plane",
                                              "request_id", "evidence_id",
                                              "source_uri", "anchor", "quote",
                                              "retrieved_tick"})) !=
                ProtocolError::Ok) return e;
            EvidenceResponse p;
            if ((e = get_u32(body, "hop", p.hop)) != ProtocolError::Ok) return e;
            if ((e = get_string(body, "producer_plane", p.producer_plane)) !=
                ProtocolError::Ok) return e;
            if ((e = get_string(body, "request_id", p.request_id)) !=
                ProtocolError::Ok) return e;
            if ((e = get_string(body, "evidence_id", p.evidence_id)) !=
                ProtocolError::Ok) return e;
            if ((e = get_string(body, "source_uri", p.source_uri)) !=
                ProtocolError::Ok) return e;
            if ((e = get_string(body, "anchor", p.anchor)) != ProtocolError::Ok)
                return e;
            if ((e = get_string(body, "quote", p.quote)) != ProtocolError::Ok)
                return e;
            if ((e = get_uint(body, "retrieved_tick", p.retrieved_tick)) !=
                ProtocolError::Ok) return e;
            out = p;
            return ProtocolError::Ok;
        }
        case EventType::Claim: {
            if ((e = check_object_keys(body, {"hop", "producer_plane",
                                              "claim_id", "text",
                                              "evidence_ids"})) !=
                ProtocolError::Ok) return e;
            Claim p;
            if ((e = get_u32(body, "hop", p.hop)) != ProtocolError::Ok) return e;
            if ((e = get_string(body, "producer_plane", p.producer_plane)) !=
                ProtocolError::Ok) return e;
            if ((e = get_string(body, "claim_id", p.claim_id)) !=
                ProtocolError::Ok) return e;
            if ((e = get_string(body, "text", p.text)) != ProtocolError::Ok)
                return e;
            if ((e = get_string_array(body, "evidence_ids", p.evidence_ids)) !=
                ProtocolError::Ok) return e;
            out = p;
            return ProtocolError::Ok;
        }
        case EventType::Verification: {
            if ((e = check_object_keys(body, {"claim_id", "producer_plane",
                                              "verifier_plane", "judge_plane",
                                              "verdict", "evidence_ids",
                                              "rationale"})) !=
                ProtocolError::Ok) return e;
            Verification p;
            if ((e = get_string(body, "claim_id", p.claim_id)) !=
                ProtocolError::Ok) return e;
            if ((e = get_string(body, "producer_plane", p.producer_plane)) !=
                ProtocolError::Ok) return e;
            if ((e = get_string(body, "verifier_plane", p.verifier_plane)) !=
                ProtocolError::Ok) return e;
            if ((e = get_string(body, "judge_plane", p.judge_plane)) !=
                ProtocolError::Ok) return e;
            if ((e = get_string(body, "verdict", p.verdict)) != ProtocolError::Ok)
                return e;
            if ((e = get_string_array(body, "evidence_ids", p.evidence_ids)) !=
                ProtocolError::Ok) return e;
            if ((e = get_string(body, "rationale", p.rationale)) !=
                ProtocolError::Ok) return e;
            out = p;
            return ProtocolError::Ok;
        }
        case EventType::Citation: {
            if ((e = check_object_keys(body, {"citation_id", "claim_id",
                                              "evidence_id", "producer_plane",
                                              "source_uri",
                                              "quote_sha256"})) !=
                ProtocolError::Ok) return e;
            Citation p;
            if ((e = get_string(body, "citation_id", p.citation_id)) !=
                ProtocolError::Ok) return e;
            if ((e = get_string(body, "claim_id", p.claim_id)) !=
                ProtocolError::Ok) return e;
            if ((e = get_string(body, "evidence_id", p.evidence_id)) !=
                ProtocolError::Ok) return e;
            if ((e = get_string(body, "producer_plane", p.producer_plane)) !=
                ProtocolError::Ok) return e;
            if ((e = get_string(body, "source_uri", p.source_uri)) !=
                ProtocolError::Ok) return e;
            if ((e = get_string(body, "quote_sha256", p.quote_sha256)) !=
                ProtocolError::Ok) return e;
            out = p;
            return ProtocolError::Ok;
        }
        case EventType::FinalAnswer: {
            if ((e = check_object_keys(body, {"status", "answer", "reason",
                                              "claim_ids", "citation_ids",
                                              "producer_plane",
                                              "judge_plane"})) !=
                ProtocolError::Ok) return e;
            FinalAnswer p;
            if ((e = get_string(body, "status", p.status)) != ProtocolError::Ok)
                return e;
            if ((e = get_string(body, "answer", p.answer)) != ProtocolError::Ok)
                return e;
            if ((e = get_string(body, "reason", p.reason)) != ProtocolError::Ok)
                return e;
            if ((e = get_string_array(body, "claim_ids", p.claim_ids)) !=
                ProtocolError::Ok) return e;
            if ((e = get_string_array(body, "citation_ids", p.citation_ids)) !=
                ProtocolError::Ok) return e;
            if ((e = get_string(body, "producer_plane", p.producer_plane)) !=
                ProtocolError::Ok) return e;
            if ((e = get_string(body, "judge_plane", p.judge_plane)) !=
                ProtocolError::Ok) return e;
            out = p;
            return ProtocolError::Ok;
        }
        case EventType::Cancel: {
            if ((e = check_object_keys(body, {"reason", "by_plane"})) !=
                ProtocolError::Ok) return e;
            Cancel p;
            if ((e = get_string(body, "reason", p.reason)) != ProtocolError::Ok)
                return e;
            if ((e = get_string(body, "by_plane", p.by_plane)) !=
                ProtocolError::Ok) return e;
            out = p;
            return ProtocolError::Ok;
        }
        case EventType::Backpressure: {
            if ((e = check_object_keys(body, {"active", "queue_depth",
                                              "retry_after_ticks",
                                              "producer_plane"})) !=
                ProtocolError::Ok) return e;
            Backpressure p;
            if ((e = get_bool(body, "active", p.active)) != ProtocolError::Ok)
                return e;
            if ((e = get_u32(body, "queue_depth", p.queue_depth)) !=
                ProtocolError::Ok) return e;
            if ((e = get_u32(body, "retry_after_ticks",
                             p.retry_after_ticks)) != ProtocolError::Ok)
                return e;
            if ((e = get_string(body, "producer_plane", p.producer_plane)) !=
                ProtocolError::Ok) return e;
            out = p;
            return ProtocolError::Ok;
        }
    }
    return ProtocolError::UnknownFrameType;
}

} // namespace

static ProtocolError parse_event_depth(const std::string & text,
                                       uint32_t max_depth, Event & out) {
    if (text.size() > kHardMaxFrameBytes) {
        return ProtocolError::FrameTooLarge;
    }
    if (!text.empty() && text[0] == '[') {
        return ProtocolError::BatchNotAllowed;
    }
    Json root;
    std::string detail;
    ProtocolError e = parse_canonical_json(text, max_depth, root, &detail);
    if (e != ProtocolError::Ok) {
        return e;
    }
    if (root.kind == Json::Kind::Array) {
        return ProtocolError::BatchNotAllowed;
    }
    if (root.kind != Json::Kind::Object) {
        return ProtocolError::TypeMismatch;
    }
    e = scan_json_secrets(root, "event", detail);
    if (e != ProtocolError::Ok) {
        return e;
    }
    e = check_object_keys(root, {"protocol_version", "session_id", "seq",
                                 "tick", "type", "body"});
    if (e != ProtocolError::Ok) {
        return e;
    }
    Event ev;
    e = get_u32(root, "protocol_version", ev.protocol_version);
    if (e != ProtocolError::Ok) return e;
    e = get_string(root, "session_id", ev.session_id);
    if (e != ProtocolError::Ok) return e;
    e = get_uint(root, "seq", ev.seq);
    if (e != ProtocolError::Ok) return e;
    e = get_uint(root, "tick", ev.tick);
    if (e != ProtocolError::Ok) return e;
    std::string type_name;
    e = get_string(root, "type", type_name);
    if (e != ProtocolError::Ok) return e;

    EventType type = EventType::HopStart;
    bool known = false;
    for (int i = 0; i <= static_cast<int>(EventType::Backpressure); ++i) {
        const EventType candidate = static_cast<EventType>(i);
        if (type_name == event_type_name(candidate)) {
            type = candidate;
            known = true;
            break;
        }
    }
    if (!known) {
        return ProtocolError::UnknownFrameType;
    }
    const auto bit = root.object.find("body");
    if (bit == root.object.end()) return ProtocolError::MissingField;
    if (bit->second.kind != Json::Kind::Object) {
        return ProtocolError::TypeMismatch;
    }
    // Secret scan on body first so forbidden secret fields/values are typed
    // as SecretDetected rather than merely UnknownField.
    e = scan_json_secrets(bit->second, "event.body", detail);
    if (e != ProtocolError::Ok) return e;
    EventPayload payload;
    e = parse_payload(bit->second, type, payload);
    if (e != ProtocolError::Ok) return e;
    ev.payload = std::move(payload);
    e = validate_event(ev);
    if (e != ProtocolError::Ok) return e;
    out = std::move(ev);
    return ProtocolError::Ok;
}

ProtocolError parse_event(const std::string & text, Event & out) {
    return parse_event_depth(text, kDefaultJsonDepth, out);
}

// ---------------------------------------------------------------------------
// StreamDecoder
// ---------------------------------------------------------------------------

StreamDecoder::StreamDecoder(ProtocolLimits limits) : limits_(limits) {
    if (validate_limits(limits) != ProtocolError::Ok) {
        limits_valid_ = false;
        failed_ = true;
        fail_error_ = ProtocolError::InvalidLimits;
    }
}

ProtocolError StreamDecoder::fail(ProtocolError error, const char * detail) {
    failed_ = true;
    fail_error_ = error;
    if (detail != nullptr) {
        // detail is a caller-provided out pointer only via feed/finish; this
        // overload stores no text.
    }
    return error;
}

ProtocolError StreamDecoder::process_line(std::vector<Event> & out,
                                          std::string * detail) {
    if (frames_emitted_ >= limits_.max_frames) {
        if (detail) *detail = "frame count limit exceeded";
        return fail(ProtocolError::TooManyFrames, nullptr);
    }
    const std::string line = buffer_;
    buffer_.clear();
    if (line.empty()) {
        if (detail) *detail = "empty frame";
        return fail(ProtocolError::InvalidJson, nullptr);
    }
    Event ev;
    const ProtocolError pe =
        parse_event_depth(line, limits_.max_json_depth, ev);
    if (pe != ProtocolError::Ok) {
        if (detail) *detail = protocol_error_name(pe);
        return fail(pe, nullptr);
    }
    ++frames_emitted_;
    out.push_back(std::move(ev));
    return ProtocolError::Ok;
}

ProtocolError StreamDecoder::feed(const char * data, size_t len,
                                  std::vector<Event> & out,
                                  std::string * detail) {
    if (!limits_valid_) {
        return ProtocolError::InvalidLimits;
    }
    if (failed_) {
        if (detail) *detail = "decoder poisoned by an earlier frame";
        return ProtocolError::DecoderPoisoned;
    }
    if (data == nullptr && len > 0) {
        if (detail) *detail = "null data with non-zero length";
        return fail(ProtocolError::InvalidArgument, nullptr);
    }
    size_t pos = 0;
    while (pos < len) {
        const char * base = data + pos;
        const size_t remain = len - pos;
        const void * found = std::memchr(base, '\n', remain);
        if (found == nullptr) {
            if (buffer_.size() + remain >
                static_cast<size_t>(limits_.max_frame_bytes)) {
                if (detail) *detail = "buffered frame exceeds max_frame_bytes";
                return fail(ProtocolError::FrameTooLarge, nullptr);
            }
            buffer_.append(base, remain);
            break;
        }
        const size_t chunk_len =
            static_cast<size_t>(static_cast<const char *>(found) - base);
        if (buffer_.size() + chunk_len >
            static_cast<size_t>(limits_.max_frame_bytes)) {
            if (detail) *detail = "frame exceeds max_frame_bytes";
            return fail(ProtocolError::FrameTooLarge, nullptr);
        }
        buffer_.append(base, chunk_len);
        const ProtocolError e = process_line(out, detail);
        if (e != ProtocolError::Ok) {
            return e;
        }
        pos += chunk_len + 1;
    }
    return ProtocolError::Ok;
}

ProtocolError StreamDecoder::feed(const std::string & chunk,
                                  std::vector<Event> & out,
                                  std::string * detail) {
    return feed(chunk.data(), chunk.size(), out, detail);
}

ProtocolError StreamDecoder::finish(std::vector<Event> & out,
                                    std::string * detail) {
    (void)out;
    if (!limits_valid_) {
        return ProtocolError::InvalidLimits;
    }
    if (failed_) {
        if (detail) *detail = "decoder poisoned by an earlier frame";
        return ProtocolError::DecoderPoisoned;
    }
    if (!buffer_.empty()) {
        if (detail) *detail = "unterminated frame (missing newline)";
        return fail(ProtocolError::IncompleteFrame, nullptr);
    }
    return ProtocolError::Ok;
}

void StreamDecoder::reset() {
    buffer_.clear();
    failed_ = false;
    fail_error_ = ProtocolError::Ok;
    frames_emitted_ = 0;
    limits_valid_ = validate_limits(limits_) == ProtocolError::Ok;
}

size_t StreamDecoder::buffered_bytes() const { return buffer_.size(); }

bool StreamDecoder::failed() const { return failed_; }

const ProtocolLimits & StreamDecoder::limits() const { return limits_; }

// ---------------------------------------------------------------------------
// SHA helpers + receipts
// ---------------------------------------------------------------------------

std::string sha256_hex(const std::string & data) {
    Sha256 h;
    h.update(data);
    return h.final_hex();
}

std::string quote_sha256_hex(const std::string & quote) {
    return sha256_hex(quote);
}

namespace {

Json receipt_to_json(const Receipt & r, bool include_digest) {
    Json root = Json::make_object();
    put_int(root, "protocol_version",
            static_cast<int64_t>(r.protocol_version));
    put_str(root, "session_id", r.session_id);
    put_str(root, "outcome", r.outcome);
    put_str(root, "request_sha256", r.request_sha256);
    put_str(root, "event_chain_sha256", r.event_chain_sha256);
    put_str(root, "final_frame_sha256", r.final_frame_sha256);
    put_int(root, "frames_accepted", static_cast<int64_t>(r.frames_accepted));
    put_int(root, "frames_rejected", static_cast<int64_t>(r.frames_rejected));
    put_int(root, "last_seq", static_cast<int64_t>(r.last_seq));
    put_int(root, "last_tick", static_cast<int64_t>(r.last_tick));
    put_int(root, "hops_started", static_cast<int64_t>(r.hops_started));
    put_int(root, "hops_completed", static_cast<int64_t>(r.hops_completed));
    put_int(root, "evidence_units", static_cast<int64_t>(r.evidence_units));
    put_int(root, "verified_claims", static_cast<int64_t>(r.verified_claims));
    if (include_digest) {
        put_str(root, "digest", r.digest);
    }
    return root;
}

ProtocolError validate_receipt_fields(const Receipt & r) {
    if (r.protocol_version != kProtocolVersion) {
        return ProtocolError::UnsupportedVersion;
    }
    ProtocolError e = validate_token_field(r.session_id, kMaxIdBytes);
    if (e != ProtocolError::Ok) return e;
    if (r.outcome != "idle" && r.outcome != "active" &&
        r.outcome != "completed" && r.outcome != "cancelled" &&
        r.outcome != "timed_out" && r.outcome != "failed") {
        return ProtocolError::InvalidField;
    }
    if (!r.request_sha256.empty() && !is_hex_lower(r.request_sha256, 64u)) {
        return ProtocolError::InvalidField;
    }
    if (!is_hex_lower(r.event_chain_sha256, 64u)) {
        return ProtocolError::InvalidField;
    }
    if (!r.final_frame_sha256.empty() &&
        !is_hex_lower(r.final_frame_sha256, 64u)) {
        return ProtocolError::InvalidField;
    }
    if (r.hops_completed > r.hops_started) {
        return ProtocolError::InvalidField;
    }
    return ProtocolError::Ok;
}

} // namespace

std::string receipt_sha256(const Receipt & r) {
    const std::string canon = render_json(receipt_to_json(r, false));
    return sha256_hex(canon);
}

ProtocolError seal_receipt(Receipt & r) {
    ProtocolError e = validate_receipt_fields(r);
    if (e != ProtocolError::Ok) {
        return e;
    }
    r.digest = receipt_sha256(r);
    return ProtocolError::Ok;
}

bool verify_receipt(const Receipt & r) {
    if (validate_receipt_fields(r) != ProtocolError::Ok) {
        return false;
    }
    if (!is_hex_lower(r.digest, 64u)) {
        return false;
    }
    return r.digest == receipt_sha256(r);
}

ProtocolError serialize_receipt(const Receipt & r, std::string & out) {
    ProtocolError e = validate_receipt_fields(r);
    if (e != ProtocolError::Ok) {
        return e;
    }
    if (!is_hex_lower(r.digest, 64u)) {
        return ProtocolError::InvalidField;
    }
    if (r.digest != receipt_sha256(r)) {
        return ProtocolError::ReceiptDigestMismatch;
    }
    out = render_json(receipt_to_json(r, true));
    return ProtocolError::Ok;
}

ProtocolError parse_receipt(const std::string & text, Receipt & out) {
    if (text.size() > kHardMaxFrameBytes) {
        return ProtocolError::FrameTooLarge;
    }
    Json root;
    std::string detail;
    ProtocolError e =
        parse_canonical_json(text, kDefaultJsonDepth, root, &detail);
    if (e != ProtocolError::Ok) return e;
    if (root.kind == Json::Kind::Array) {
        return ProtocolError::BatchNotAllowed;
    }
    if (root.kind != Json::Kind::Object) {
        return ProtocolError::TypeMismatch;
    }
    e = check_object_keys(
        root,
        {"protocol_version", "session_id", "outcome", "request_sha256",
         "event_chain_sha256", "final_frame_sha256", "frames_accepted",
         "frames_rejected", "last_seq", "last_tick", "hops_started",
         "hops_completed", "evidence_units", "verified_claims", "digest"});
    if (e != ProtocolError::Ok) return e;
    Receipt r;
    e = get_u32(root, "protocol_version", r.protocol_version);
    if (e != ProtocolError::Ok) return e;
    e = get_string(root, "session_id", r.session_id);
    if (e != ProtocolError::Ok) return e;
    e = get_string(root, "outcome", r.outcome);
    if (e != ProtocolError::Ok) return e;
    e = get_string(root, "request_sha256", r.request_sha256);
    if (e != ProtocolError::Ok) return e;
    e = get_string(root, "event_chain_sha256", r.event_chain_sha256);
    if (e != ProtocolError::Ok) return e;
    e = get_string(root, "final_frame_sha256", r.final_frame_sha256);
    if (e != ProtocolError::Ok) return e;
    e = get_u32(root, "frames_accepted", r.frames_accepted);
    if (e != ProtocolError::Ok) return e;
    e = get_u32(root, "frames_rejected", r.frames_rejected);
    if (e != ProtocolError::Ok) return e;
    e = get_uint(root, "last_seq", r.last_seq);
    if (e != ProtocolError::Ok) return e;
    e = get_uint(root, "last_tick", r.last_tick);
    if (e != ProtocolError::Ok) return e;
    e = get_u32(root, "hops_started", r.hops_started);
    if (e != ProtocolError::Ok) return e;
    e = get_u32(root, "hops_completed", r.hops_completed);
    if (e != ProtocolError::Ok) return e;
    e = get_u32(root, "evidence_units", r.evidence_units);
    if (e != ProtocolError::Ok) return e;
    e = get_u32(root, "verified_claims", r.verified_claims);
    if (e != ProtocolError::Ok) return e;
    e = get_string(root, "digest", r.digest);
    if (e != ProtocolError::Ok) return e;
    e = validate_receipt_fields(r);
    if (e != ProtocolError::Ok) return e;
    if (!is_hex_lower(r.digest, 64u) || r.digest != receipt_sha256(r)) {
        return ProtocolError::ReceiptDigestMismatch;
    }
    out = std::move(r);
    return ProtocolError::Ok;
}

// ---------------------------------------------------------------------------
// SessionController
// ---------------------------------------------------------------------------

struct SessionController::Impl {
    struct EvidenceRec {
        uint32_t hop = 0;
        std::string request_id;
        std::string source_uri;
        std::string anchor;
        std::string quote;
        std::string quote_sha256;
        std::string producer_plane;
    };
    struct PendingReq {
        uint32_t hop = 0;
        std::string kind;
        std::string tool;
    };
    struct ClaimRec {
        uint32_t hop = 0;
        std::string producer_plane;
        std::vector<std::string> evidence_ids;
        bool has_verification = false;
        bool verified = false;
        std::string judge_plane;
    };
    struct CitationRec {
        std::string claim_id;
        std::string evidence_id;
        std::string source_uri;
        std::string quote_sha256;
        std::string producer_plane;
    };

    Request req;
    ProtocolLimits limits;
    SessionState state = SessionState::Idle;
    ProtocolError fail_reason = ProtocolError::Ok;
    uint64_t next_seq = 0;
    uint64_t last_tick = 0;
    uint32_t frames_accepted = 0;
    uint32_t frames_rejected = 0;
    uint32_t hops_started = 0;
    uint32_t hops_completed = 0;
    bool hop_open = false;
    uint32_t open_hop = 0;
    std::string open_hop_producer;
    uint64_t open_hop_start_tick = 0;
    uint32_t open_hop_evidence = 0;
    uint64_t tokens_used_total = 0;
    uint32_t evidence_requests_total = 0;
    uint32_t claims_total = 0;
    uint32_t citations_total = 0;
    uint32_t evidence_units = 0;
    uint32_t verified_claims = 0;
    bool backpressure_active = false;
    std::string request_sha256;
    std::string final_frame_sha256;
    Sha256 transcript;
    std::map<std::string, PendingReq> pending;
    std::set<std::string> used_evidence_request_ids;
    std::map<std::string, EvidenceRec> evidence;
    std::map<std::string, ClaimRec> claims;
    std::map<std::string, CitationRec> citations;

    Impl(const Request & r, const ProtocolLimits & l) : req(r), limits(l) {
        transcript.update("CYBER-LLAMA-REASONING-TRANSCRIPT-V1\n");
    }

    void set_detail(std::string * detail, const char * msg) const {
        if (detail) {
            *detail = msg;
        }
    }

    ProtocolError state_error() const {
        switch (state) {
            case SessionState::Idle: return ProtocolError::InvalidState;
            case SessionState::Active: return ProtocolError::Ok;
            case SessionState::Completed: return ProtocolError::SessionClosed;
            case SessionState::Cancelled: return ProtocolError::Cancelled;
            case SessionState::TimedOut: return ProtocolError::Timeout;
            case SessionState::Failed: return ProtocolError::InvalidState;
        }
        return ProtocolError::InvalidState;
    }

    ProtocolError fail_session(ProtocolError e, std::string * detail,
                               const char * msg) {
        ++frames_rejected;
        state = SessionState::Failed;
        fail_reason = e;
        if (detail != nullptr && detail->empty()) {
            *detail = msg;
        }
        return e;
    }

    ProtocolError start() {
        if (state != SessionState::Idle) {
            return ProtocolError::InvalidState;
        }
        std::string canon;
        ProtocolError e = validate_request(req, limits);
        if (e != ProtocolError::Ok) {
            state = SessionState::Failed;
            fail_reason = e;
            return e;
        }
        e = serialize_request(req, canon);
        if (e != ProtocolError::Ok) {
            state = SessionState::Failed;
            fail_reason = e;
            return e;
        }
        request_sha256 = sha256_hex(canon);
        state = SessionState::Active;
        return ProtocolError::Ok;
    }

    bool tool_allowed(const std::string & tool) const {
        return std::find(req.allowed_tools.begin(), req.allowed_tools.end(),
                         tool) != req.allowed_tools.end();
    }

    ProtocolError check_timeout(uint64_t now_tick, std::string * detail) {
        if (state != SessionState::Active) {
            const ProtocolError e = state_error();
            if (state == SessionState::TimedOut) {
                set_detail(detail, "deadline exceeded");
            }
            return e;
        }
        if (now_tick < last_tick) {
            return fail_session(ProtocolError::InvalidTick, detail,
                                "logical clock moved backwards");
        }
        if (now_tick > req.timeout_ticks) {
            state = SessionState::TimedOut;
            fail_reason = ProtocolError::Timeout;
            set_detail(detail, "logical deadline exceeded");
            return ProtocolError::Timeout;
        }
        return ProtocolError::Ok;
    }

    ProtocolError submit(const Event & event, std::string * detail) {
        if (detail != nullptr) {
            detail->clear();
        }
        if (state != SessionState::Active) {
            if (state == SessionState::Cancelled) {
                ++frames_rejected;
                set_detail(detail, "session cancelled");
                return ProtocolError::Cancelled;
            }
            if (state == SessionState::TimedOut) {
                ++frames_rejected;
                set_detail(detail, "session timed out");
                return ProtocolError::Timeout;
            }
            const ProtocolError e = state_error();
            ++frames_rejected;
            set_detail(detail,
                       state == SessionState::Completed
                           ? "session already completed"
                           : "session is not active");
            return e;
        }
        ProtocolError e = validate_event(event);
        if (e != ProtocolError::Ok) {
            return fail_session(e, detail, "invalid event frame");
        }
        std::string canonical;
        e = serialize_event(event, canonical);
        if (e != ProtocolError::Ok) {
            return fail_session(e, detail, "event serialization failed");
        }
        if (event.session_id != req.session_id) {
            return fail_session(ProtocolError::InvalidSession, detail,
                                "session id mismatch");
        }
        if (event.seq != next_seq) {
            return fail_session(ProtocolError::InvalidSequence, detail,
                                "non-consecutive event sequence");
        }
        if (event.tick < last_tick) {
            return fail_session(ProtocolError::InvalidTick, detail,
                                "non-monotonic event tick");
        }
        if (event.tick > req.timeout_ticks) {
            ++frames_rejected;
            state = SessionState::TimedOut;
            fail_reason = ProtocolError::Timeout;
            set_detail(detail, "logical deadline exceeded");
            return ProtocolError::Timeout;
        }
        if (frames_accepted >= req.budget.max_frames ||
            frames_accepted >= limits.max_frames) {
            return fail_session(ProtocolError::TooManyFrames, detail,
                                "frame budget exceeded");
        }
        if (backpressure_active && !std::holds_alternative<Cancel>(event.payload) &&
            !std::holds_alternative<Backpressure>(event.payload)) {
            ++frames_rejected;
            set_detail(detail, "backpressure active: slow down");
            return ProtocolError::Backpressure;
        }
        e = apply(event, detail);
        if (e != ProtocolError::Ok) {
            return fail_session(e, detail, "event rejected by session policy");
        }
        ++frames_accepted;
        next_seq = event.seq + 1;
        last_tick = event.tick;
        transcript.update(canonical);
        transcript.update("\n");
        if (std::holds_alternative<FinalAnswer>(event.payload)) {
            final_frame_sha256 = sha256_hex(canonical);
        }
        return ProtocolError::Ok;
    }

    ProtocolError apply(const Event & event, std::string * detail) {
        const uint64_t tick = event.tick;
        if (const auto * p = std::get_if<HopStart>(&event.payload)) {
            if (hop_open) {
                return ProtocolError::InvalidState;
            }
            if (p->hop != hops_started) {
                return ProtocolError::InvalidSequence;
            }
            if (hops_started >= req.hop_limits.max_hops) {
                return ProtocolError::HopLimitExceeded;
            }
            const uint64_t remaining = req.budget.max_tokens - tokens_used_total;
            if (p->token_budget_hint > remaining) {
                return ProtocolError::BudgetExceeded;
            }
            hop_open = true;
            open_hop = p->hop;
            open_hop_producer = p->producer_plane;
            open_hop_start_tick = tick;
            open_hop_evidence = 0;
            ++hops_started;
            return ProtocolError::Ok;
        }
        if (const auto * p = std::get_if<HopEnd>(&event.payload)) {
            if (!hop_open) {
                return ProtocolError::InvalidState;
            }
            if (p->hop != open_hop) {
                return ProtocolError::InvalidSequence;
            }
            if (p->producer_plane != open_hop_producer) {
                return ProtocolError::PolicyViolation;
            }
            if (tokens_used_total + p->tokens_used > req.budget.max_tokens) {
                return ProtocolError::BudgetExceeded;
            }
            if (p->evidence_used != open_hop_evidence) {
                return ProtocolError::InvalidField;
            }
            if (tick < open_hop_start_tick ||
                tick - open_hop_start_tick < p->duration_ticks) {
                return ProtocolError::InvalidTick;
            }
            tokens_used_total += p->tokens_used;
            hop_open = false;
            ++hops_completed;
            return ProtocolError::Ok;
        }
        if (const auto * p = std::get_if<EvidenceRequest>(&event.payload)) {
            if (!hop_open || p->hop != open_hop) {
                return ProtocolError::InvalidState;
            }
            if (p->producer_plane != open_hop_producer) {
                return ProtocolError::PolicyViolation;
            }
            if (p->kind == "tool") {
                if (!tool_allowed(p->tool)) {
                    set_detail(detail, "tool not allowed by request");
                    return ProtocolError::PolicyViolation;
                }
            } else if (p->kind == "web") {
                if (!req.allow_web) {
                    set_detail(detail, "web access not allowed by request");
                    return ProtocolError::PolicyViolation;
                }
            }
            if (used_evidence_request_ids.count(p->request_id) != 0u) {
                return ProtocolError::InvalidSequence;
            }
            if (evidence_requests_total >= req.budget.max_evidence_requests) {
                return ProtocolError::BudgetExceeded;
            }
            pending[p->request_id] = PendingReq{p->hop, p->kind, p->tool};
            used_evidence_request_ids.insert(p->request_id);
            ++evidence_requests_total;
            return ProtocolError::Ok;
        }
        if (const auto * p = std::get_if<EvidenceResponse>(&event.payload)) {
            if (!hop_open || p->hop != open_hop) {
                return ProtocolError::InvalidState;
            }
            const auto pit = pending.find(p->request_id);
            if (pit == pending.end()) {
                return ProtocolError::UnknownReference;
            }
            if (pit->second.hop != p->hop) {
                return ProtocolError::InvalidState;
            }
            if (evidence.count(p->evidence_id) != 0u) {
                return ProtocolError::InvalidSequence;
            }
            if (p->retrieved_tick > tick) {
                return ProtocolError::InvalidTick;
            }
            const std::string & kind = pit->second.kind;
            bool uri_ok = false;
            if (kind == "web") {
                uri_ok = starts_with(p->source_uri, "https://");
            } else if (kind == "tool") {
                uri_ok = starts_with(p->source_uri, "tool://");
            } else {
                uri_ok = starts_with(p->source_uri, "local://") ||
                         starts_with(p->source_uri, "file://");
            }
            if (!uri_ok) {
                set_detail(detail,
                           "source uri scheme does not match request kind");
                return ProtocolError::PolicyViolation;
            }
            EvidenceRec rec;
            rec.hop = p->hop;
            rec.request_id = p->request_id;
            rec.source_uri = p->source_uri;
            rec.anchor = p->anchor;
            rec.quote = p->quote;
            rec.quote_sha256 = quote_sha256_hex(p->quote);
            rec.producer_plane = p->producer_plane;
            evidence[p->evidence_id] = std::move(rec);
            pending.erase(pit);
            ++open_hop_evidence;
            ++evidence_units;
            return ProtocolError::Ok;
        }
        if (const auto * p = std::get_if<Claim>(&event.payload)) {
            if (!hop_open || p->hop != open_hop) {
                return ProtocolError::InvalidState;
            }
            if (p->producer_plane != open_hop_producer) {
                return ProtocolError::PolicyViolation;
            }
            if (claims.count(p->claim_id) != 0u) {
                return ProtocolError::InvalidSequence;
            }
            if (claims_total >= req.hop_limits.max_claims) {
                return ProtocolError::ClaimLimitExceeded;
            }
            for (const std::string & eid : p->evidence_ids) {
                if (evidence.count(eid) == 0u) {
                    set_detail(detail, "claim references unknown evidence");
                    return ProtocolError::UngroundedClaim;
                }
            }
            ClaimRec rec;
            rec.hop = p->hop;
            rec.producer_plane = p->producer_plane;
            rec.evidence_ids = p->evidence_ids;
            claims[p->claim_id] = std::move(rec);
            ++claims_total;
            return ProtocolError::Ok;
        }
        if (const auto * p = std::get_if<Verification>(&event.payload)) {
            const auto cit = claims.find(p->claim_id);
            if (cit == claims.end()) {
                return ProtocolError::UnknownReference;
            }
            ClaimRec & claim = cit->second;
            if (claim.has_verification) {
                return ProtocolError::InvalidState;
            }
            if (p->producer_plane != claim.producer_plane) {
                return ProtocolError::PolicyViolation;
            }
            if (p->producer_plane == p->judge_plane) {
                return ProtocolError::JudgeNotIndependent;
            }
            if (req.verifier_policy.require_distinct_verifier) {
                if (p->verifier_plane == p->producer_plane ||
                    p->verifier_plane == p->judge_plane) {
                    return ProtocolError::JudgeNotIndependent;
                }
            } else if (p->verifier_plane == p->judge_plane) {
                return ProtocolError::JudgeNotIndependent;
            }
            for (const std::string & eid : p->evidence_ids) {
                if (evidence.count(eid) == 0u) {
                    return ProtocolError::UnknownReference;
                }
                if (std::find(claim.evidence_ids.begin(),
                              claim.evidence_ids.end(),
                              eid) == claim.evidence_ids.end()) {
                    set_detail(detail,
                               "verification cites evidence outside claim");
                    return ProtocolError::UngroundedClaim;
                }
            }
            claim.has_verification = true;
            claim.verified = (p->verdict == "supports");
            claim.judge_plane = p->judge_plane;
            if (claim.verified) {
                ++verified_claims;
            }
            return ProtocolError::Ok;
        }
        if (const auto * p = std::get_if<Citation>(&event.payload)) {
            const auto cit = claims.find(p->claim_id);
            if (cit == claims.end()) {
                return ProtocolError::UnknownReference;
            }
            const ClaimRec & claim = cit->second;
            const auto eit = evidence.find(p->evidence_id);
            if (eit == evidence.end()) {
                set_detail(detail, "citation references unknown evidence");
                return ProtocolError::FabricatedCitation;
            }
            if (std::find(claim.evidence_ids.begin(), claim.evidence_ids.end(),
                          p->evidence_id) == claim.evidence_ids.end()) {
                set_detail(detail, "citation evidence not grounded in claim");
                return ProtocolError::FabricatedCitation;
            }
            if (citations.count(p->citation_id) != 0u) {
                return ProtocolError::InvalidSequence;
            }
            if (citations_total >= req.hop_limits.max_citations) {
                return ProtocolError::CitationLimitExceeded;
            }
            if (p->producer_plane != claim.producer_plane) {
                return ProtocolError::PolicyViolation;
            }
            const EvidenceRec & ev = eit->second;
            if (p->source_uri != ev.source_uri ||
                p->quote_sha256 != ev.quote_sha256) {
                set_detail(detail,
                           "citation does not match evidence source/quote");
                return ProtocolError::FabricatedCitation;
            }
            CitationRec rec;
            rec.claim_id = p->claim_id;
            rec.evidence_id = p->evidence_id;
            rec.source_uri = p->source_uri;
            rec.quote_sha256 = p->quote_sha256;
            rec.producer_plane = p->producer_plane;
            citations[p->citation_id] = std::move(rec);
            ++citations_total;
            return ProtocolError::Ok;
        }
        if (const auto * p = std::get_if<FinalAnswer>(&event.payload)) {
            if (hop_open) {
                return ProtocolError::InvalidState;
            }
            if (hops_started == 0u || hops_completed == 0u ||
                hops_started != hops_completed) {
                return ProtocolError::InvalidState;
            }
            if (!pending.empty()) {
                set_detail(detail, "unresolved evidence requests");
                return ProtocolError::InvalidState;
            }
            if (p->producer_plane == p->judge_plane) {
                return ProtocolError::JudgeNotIndependent;
            }
            if (p->status == "ok") {
                std::set<std::string> final_claims;
                for (const std::string & cid : p->claim_ids) {
                    const auto cit = claims.find(cid);
                    if (cit == claims.end()) {
                        set_detail(detail, "final answer references unknown claim");
                        return ProtocolError::UnknownReference;
                    }
                    if (!cit->second.has_verification ||
                        !cit->second.verified) {
                        set_detail(detail,
                                   "final answer cites unverified claim");
                        return ProtocolError::UngroundedClaim;
                    }
                    if (cit->second.judge_plane != p->judge_plane) {
                        set_detail(detail,
                                   "final judge differs from claim judge");
                        return ProtocolError::JudgeNotIndependent;
                    }
                    final_claims.insert(cid);
                }
                std::map<std::string, uint32_t> cited_per_claim;
                for (const std::string & cid : p->citation_ids) {
                    const auto cit = citations.find(cid);
                    if (cit == citations.end()) {
                        set_detail(detail,
                                   "final answer references unknown citation");
                        return ProtocolError::FabricatedCitation;
                    }
                    if (final_claims.count(cit->second.claim_id) == 0u) {
                        set_detail(detail,
                                   "citation is outside final claim set");
                        return ProtocolError::FabricatedCitation;
                    }
                    ++cited_per_claim[cit->second.claim_id];
                }
                for (const std::string & cid : p->claim_ids) {
                    if (cited_per_claim[cid] == 0u) {
                        set_detail(detail,
                                   "final claim has no grounded citation");
                        return ProtocolError::UngroundedClaim;
                    }
                }
            }
            state = SessionState::Completed;
            return ProtocolError::Ok;
        }
        if (const auto * p = std::get_if<Cancel>(&event.payload)) {
            if (p->reason == "timeout") {
                state = SessionState::TimedOut;
                fail_reason = ProtocolError::Timeout;
            } else {
                state = SessionState::Cancelled;
                fail_reason = ProtocolError::Cancelled;
            }
            return ProtocolError::Ok;
        }
        if (const auto * p = std::get_if<Backpressure>(&event.payload)) {
            backpressure_active = p->active;
            return ProtocolError::Ok;
        }
        return ProtocolError::InvalidField;
    }

    Receipt make_receipt() const {
        Receipt r;
        r.protocol_version = kProtocolVersion;
        r.session_id = req.session_id;
        r.outcome = session_state_name(state);
        r.request_sha256 = request_sha256;
        r.event_chain_sha256 = transcript.hex();
        r.final_frame_sha256 = final_frame_sha256;
        r.frames_accepted = frames_accepted;
        r.frames_rejected = frames_rejected;
        r.last_seq = next_seq == 0u ? 0u : next_seq - 1u;
        r.last_tick = last_tick;
        r.hops_started = hops_started;
        r.hops_completed = hops_completed;
        r.evidence_units = evidence_units;
        r.verified_claims = verified_claims;
        (void)seal_receipt(r);
        return r;
    }
};

SessionController::SessionController(const Request & request,
                                     ProtocolLimits limits)
    : impl_(new Impl(request, limits)) {}

SessionController::~SessionController() = default;

ProtocolError SessionController::start() { return impl_->start(); }

ProtocolError SessionController::submit(const Event & event,
                                        std::string * detail) {
    return impl_->submit(event, detail);
}

ProtocolError SessionController::check_timeout(uint64_t now_tick,
                                               std::string * detail) {
    return impl_->check_timeout(now_tick, detail);
}

SessionState SessionController::state() const { return impl_->state; }

bool SessionController::is_active() const {
    return impl_->state == SessionState::Active;
}

const Request & SessionController::request() const { return impl_->req; }

const ProtocolLimits & SessionController::limits() const {
    return impl_->limits;
}

uint32_t SessionController::frames_accepted() const {
    return impl_->frames_accepted;
}

uint32_t SessionController::frames_rejected() const {
    return impl_->frames_rejected;
}

uint64_t SessionController::last_tick() const { return impl_->last_tick; }

Receipt SessionController::receipt() const { return impl_->make_receipt(); }

} // namespace reasoning_protocol
} // namespace cyber_llama
